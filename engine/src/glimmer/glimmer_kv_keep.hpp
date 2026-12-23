#pragma once
// KV copies in host RAM for an engine that serves one conversation at a time: going back in a conversation, or on with another one, without reading the
// whole prompt again.
//
// The global layers keep every row, but the sliding-window layers and the drafter only keep the last few thousand in rings, and another conversation
// overwrites all of them. KvKeeper makes two kinds of copies:
//   checkpoints  the rings of the live conversation at places a prompt comes back to: the end of the last prompts, the start of the last user turns and
//                the end of the system prompt
//   parked       all rows of a conversation that another one displaced, for example a title request or a sub-agent. A new conversation with the same
//                system prompt only borrows the start of a parked one, which stays. When a whole one has to go, it is the shortest of these and the one
//                not used for longest
// A missing copy only costs the time it would have saved, but a wrong row would be a wrong answer. So everything that decides which rows may be read is
// in this file, without any device code, and glimmer_kv_sim_tests drives the same class with caches that know which token each of their rows belongs to.

#include "glimmer_protocol.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#endif

namespace strata::glimmer {

// Rows of one sliding-window KV ring. Row p lives in slot p % cap; rows below `oldest` were overwritten or never written.
// cap <= 0: a linear cache, every row stays.
struct SwaRing {
    int window = 0;
    int cap = 0;
    int64_t oldest = 0;
};

// Can a pass that starts at `pos` read every row it needs? (It writes row `pos` itself.) A resume before a full window needs row 0, so it is refused as
// soon as the ring has wrapped once.
inline bool swa_can_resume(const SwaRing& r, int64_t pos) {
    if (r.cap <= 0 || r.oldest <= 0) return true;
    return std::max<int64_t>(0, pos + 1 - r.window) >= r.oldest;
}

enum class CheckpointKind : uint8_t { PromptEnd, UserTurn, Head };

// A copy of the target's rings (and the drafter's) made when tokens [0, pos) were in the caches.
// Invariant: tokens [0, pos) are the same as in the token list it belongs to, so the global layers hold rows [0, pos).
struct KvCheckpoint {
    int64_t pos = 0;
    int64_t target_oldest = 0;   // first valid target row in the copy
    int64_t draft_floor = 0;     // first valid drafter row in the copy; pos when the drafter's ring was left out
    CheckpointKind kind = CheckpointKind::PromptEnd;
    std::shared_ptr<void> rings; // the bytes; conversations with a common start share them
    size_t bytes = 0;
    int64_t turn = -1;           // the lowest mark below pos that this copy serves, too: when the copy made there is given up, this one stands in for it
};

constexpr int kResumeCold = -2;
constexpr int kResumeLive = -1;

struct ResumePlan {
    int cached = 0;            // tokens to keep; reading starts here
    int source = kResumeCold;  // kResumeLive: the rings are usable as they are; >= 0: copy that checkpoint back first
    int64_t target_oldest = 0; // ring state to start from (after the copy)
    int64_t draft_floor = 0;
};

// Where can the prompt go on? matched = tokens it shares with the token list, at most prompt - 1 (what match_prefix_ids counts before its checks).
// The live rings cost no copy: a checkpoint has to save at least `min_gain` tokens more.
inline ResumePlan plan_resume(int matched, const SwaRing& live, int64_t live_draft_floor, const std::vector<KvCheckpoint>& checkpoints,
                              const std::function<int(int)>& clamp_fn, int min_gain = 1) {
    ResumePlan best;
    int floor = 0;
    auto consider = [&](int64_t limit, int64_t oldest, int64_t draft_floor, int source) {
        int r = static_cast<int>(std::min<int64_t>(matched, limit));
        if (r > 0 && clamp_fn) r = clamp_fn(r);                          // may move back to an image's first row ...
        if (r < floor || r < best.cached || r == 0) return;
        if (r == best.cached && (best.source < 0 || draft_floor >= best.draft_floor)) return; // a tie between two copies: more drafter rows
        if (!swa_can_resume({live.window, live.cap, oldest}, r)) return; // ... so the ring is checked after it
        best = {r, source, oldest, draft_floor_after_rewind(r, draft_floor, 0)};
    };
    consider(matched, live.oldest, live_draft_floor, kResumeLive);
    floor = best.cached + std::max(1, min_gain);
    for (size_t i = 0; i < checkpoints.size(); ++i)
        consider(checkpoints[i].pos, checkpoints[i].target_oldest, checkpoints[i].draft_floor, static_cast<int>(i));
    return best;
}

// The caches are about to be cut back to `rows` rows and written from there on. A checkpoint that reaches further is cut back, too, while its ring still
// covers that window, and dropped otherwise.
inline void trim_checkpoints(std::vector<KvCheckpoint>& list, int64_t rows, int window, int cap) {
    std::vector<KvCheckpoint> kept;
    for (KvCheckpoint c : list) {
        if (c.pos > rows) {
            if (rows <= 0 || !swa_can_resume({window, cap, c.target_oldest}, rows)) continue;
            c.pos = rows;
            c.draft_floor = std::min(c.draft_floor, rows);
            if (c.turn >= rows) c.turn = -1;
        }
        if (!kept.empty() && kept.back().pos == c.pos) { // two copies cut back to the same place: one is enough
            c.kind = kept.back().kind = std::max(c.kind, kept.back().kind);
            if (c.draft_floor >= kept.back().draft_floor) continue; // the older one reaches further back
            kept.pop_back();
        }
        kept.push_back(std::move(c));
    }
    list.swap(kept);
}

struct CheckpointMark {
    int pos = 0;
    CheckpointKind kind = CheckpointKind::UserTurn;
};

// Places a later prompt is likely to come back to: the end of the first message (system prompt and tools) and the start of the last `max_turns` user
// messages after it.
inline std::vector<CheckpointMark> checkpoint_marks(const std::vector<int32_t>& ids, int32_t start_id, int32_t user_id, int32_t end_of_turn_id,
                                                    size_t max_turns = std::numeric_limits<size_t>::max()) {
    std::vector<CheckpointMark> marks;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (marks.empty()) {
            if (ids[i] == end_of_turn_id) marks.push_back({static_cast<int>(i) + 1, CheckpointKind::Head});
        } else if (ids[i] == start_id && i + 1 < ids.size() && ids[i + 1] == user_id && static_cast<int>(i) > marks.front().pos) {
            marks.push_back({static_cast<int>(i), CheckpointKind::UserTurn});
        }
    }
    if (!marks.empty() && marks.size() - 1 > max_turns)
        marks.erase(marks.begin() + 1, marks.end() - static_cast<std::ptrdiff_t>(max_turns));
    return marks;
}

// Copy the rings after the chunk [begin, end)? The ring holds `slack` rows more than a window, at least one chunk, so a copy made at the end of the
// chunk that contains a mark still serves the mark: chunks need not be split. For the same reason the copy at the end of the prompt serves the marks in
// its last `slack` tokens.
inline bool want_checkpoint(int begin, int end, int n_prompt, int slack, const std::vector<CheckpointMark>& marks, CheckpointKind& kind) {
    bool want = end >= n_prompt;
    kind = CheckpointKind::PromptEnd;
    for (const CheckpointMark& m : marks) {
        const bool at_end = slack > 0 && m.pos >= n_prompt - slack;
        if (!(at_end ? end >= n_prompt : (m.pos > begin && m.pos <= end))) continue;
        want = true;
        kind = std::max(kind, m.kind);
    }
    return want;
}

// The checkpoint that is cheapest to lose. The head, the last `keep_turns` user turns and the `keep_recent` highest positions stay. Of the others, copies
// at older user turns go last, because an edited message comes back there; otherwise it is the one closest to the checkpoint below it, i.e. the fewest
// tokens to read again. -1: none. `list` is in ascending order of pos.
inline int checkpoint_to_drop(const std::vector<KvCheckpoint>& list, int keep_recent, int keep_turns) {
    int best = -1;
    bool best_turn = false;
    int64_t best_gap = 0;
    for (int i = static_cast<int>(list.size()) - 1; i >= 0; --i) {
        const KvCheckpoint& c = list[static_cast<size_t>(i)];
        const bool turn = c.kind == CheckpointKind::UserTurn;
        const bool stays = (turn && keep_turns-- > 0) || c.kind == CheckpointKind::Head;
        if (keep_recent-- > 0 || stays) continue;
        const int64_t gap = c.pos - (i > 0 ? list[static_cast<size_t>(i - 1)].pos : 0);
        if (best < 0 || turn < best_turn || (turn == best_turn && gap <= best_gap)) {
            best = i;
            best_turn = turn;
            best_gap = gap;
        }
    }
    return best;
}

// How many tokens have to be read again when checkpoint i is gone and a prompt comes back to its place: those from the checkpoint below it on. None if the
// one above it covers that place, too, or `rings`, those of the conversation itself. `turns`: the same for the start of the user turn that it stands in for.
// The rings move on with every step of a turn, so without that the copies near its start would go one after the other, each for the one that follows.
inline int64_t tokens_saved(const std::vector<KvCheckpoint>& list, size_t i, const SwaRing& rings, bool turns) {
    const KvCheckpoint& c = list[i];
    const int64_t below = i > 0 ? list[i - 1].pos : 0;
    auto served = [&](int64_t pos) {
        return swa_can_resume(rings, pos) || (i + 1 < list.size() && swa_can_resume({rings.window, rings.cap, list[i + 1].target_oldest}, pos));
    };
    if (!served(c.pos)) return c.pos - below;
    return turns && c.turn >= 0 && !served(c.turn) ? std::max<int64_t>(0, c.turn - below) : 0;
}

// A whole conversation in host RAM.
struct ParkedConversation {
    std::vector<int32_t> ids;
    int64_t target_oldest = 0;
    int64_t draft_floor = 0;
    std::vector<KvCheckpoint> checkpoints; // moved along: they are in host RAM already
    std::shared_ptr<void> rows;            // rows [0, ids.size()) of the global layers, and all rings
    size_t row_bytes = 0;
    int last_prompt = 0;                   // tokens of its last prompt; the rest is a reply
    bool borrowed = false;                 // a new conversation has taken over its start: this one may have ended, like a sub-agent before the next one
};

inline int shared_prefix(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    const size_t lim = std::min(a.size(), b.size());
    size_t n = 0;
    while (n < lim && a[n] == b[n]) ++n;
    return static_cast<int>(n);
}

// Is the live conversation worth a copy before a prompt that keeps `stays` of its `held` tokens? The tokens after the last prompt are a reply. A prompt
// that leaves (part of) it out - asked again, stopped, thinking removed, last message edited - does not come back to it, so then only the rows of the
// last prompt count. Another conversation, which shares less than half of that prompt, may well be followed by the next turn of this one.
inline bool worth_parking(int held, int last_prompt, int stays, int min_loss) {
    const bool other = stays < last_prompt / 2;
    return (other ? held : std::min(held, last_prompt)) - stays >= min_loss;
}

// The parked conversation that saves at least `min_gain` tokens compared with going on from the live one; -1: none. `plan`: how to go on from it.
inline int choose_parked(const std::vector<int32_t>& prompt, int live_cached, const std::vector<ParkedConversation>& parked, int window, int cap,
                         int min_gain, const std::function<int(int)>& clamp_fn, ResumePlan* plan = nullptr) {
    int best = -1, best_cached = live_cached + std::max(1, min_gain) - 1;
    for (size_t i = 0; i < parked.size(); ++i) {
        const int matched = std::min(shared_prefix(prompt, parked[i].ids), static_cast<int>(prompt.size()) - 1);
        const ResumePlan r = plan_resume(matched, {window, cap, parked[i].target_oldest}, parked[i].draft_floor, parked[i].checkpoints, clamp_fn, min_gain);
        if (r.cached <= best_cached) continue;
        best = static_cast<int>(i);
        best_cached = r.cached;
        if (plan) *plan = r;
    }
    return best;
}

// What KvKeeper::prepare() did.
struct KvPrepared {
    ResumePlan plan;
    int matched = 0;      // tokens the prompt shares with the live conversation, after a fetch with the fetched one
    int parked = 0;       // tokens of the conversation that was copied to host RAM
    int fetched = 0;      // tokens of the parked conversation that was copied back
    int64_t copy = -1;    // position of the ring copy that was loaded
};

// `Cache` is the engine. It owns the caches and their bookkeeping,
//     std::vector<int32_t> cached_prompt;  int kv_valid_end;  bool kv_corrupted;
//     int target_sw_win, target_swa_ring_cap;  int64_t target_swa_oldest, draft_kv_oldest, draft_kv_valid_from;
// and moves rows [0, rows) of the target's rings, with global = true also of the global layers, with draft = true also of the drafter:
//     size_t kv_range_bytes(int64_t rows, bool global, bool draft);
//     std::shared_ptr<void> save_kv(int64_t rows, bool global, bool draft);   // nullptr: no room in host RAM
//     void load_kv(const void* copy);
class KvKeeper {
public:
    size_t budget = 2048ull << 20;           // for all copies together; 0 = off
    int max_checkpoints = 4, keep_recent = 2, keep_turns = 1;
    int min_loss = 1024;                     // park only if this many tokens would have to be read again ...
    int min_gain = 256;                      // ... and copy back only if it saves this many
    int32_t start_id = kGlimmerStartId, user_id = kGlimmerUserId, end_id = -1;  // "<|start|>user" begins a user turn, end_id ends a message
    std::vector<KvCheckpoint> checkpoints;   // of the live conversation, ascending positions
    std::vector<ParkedConversation> parked;  // the one not used for longest first

    // match_prefix_ids() with the copies: cuts the caches back to the longest start of `ids` whose rows are all there, in the caches or in a copy.
    // plan.cached is its length. Call it once per request, after everything that can refuse the request, and report the rest of the prompt with
    // rows_done(). If it throws, the caches hold a mixture and have to be invalidated.
    template <class Cache>
    KvPrepared prepare(Cache& c, const std::vector<int32_t>& ids, bool reuse, const std::function<int(int)>& clamp_fn) {
        KvPrepared r;
        reuse = reuse && !ids.empty();                            // an empty prompt has nothing in common with any other
        auto plan_live = [&] {
            r.matched = (c.kv_corrupted || !reuse) ? 0 : std::min(shared_prefix(c.cached_prompt, ids), static_cast<int>(ids.size()) - 1);
            r.plan = plan_resume(r.matched, {c.target_sw_win, c.target_swa_ring_cap, c.target_swa_oldest},
                                 std::max(c.draft_kv_oldest, c.draft_kv_valid_from), checkpoints, clamp_fn, min_gain);
        };
        plan_live();
        ResumePlan there;
        int k = reuse ? choose_parked(ids, r.plan.cached, parked, c.target_sw_win, c.target_swa_ring_cap, min_gain, clamp_fn, &there) : -1;
        const int from_copy = k >= 0 ? there.source : r.plan.source;
        needed_ = from_copy < 0 ? KvCheckpoint{} : (k >= 0 ? parked[static_cast<size_t>(k)].checkpoints : checkpoints)[static_cast<size_t>(from_copy)];
        const int held = c.kv_corrupted ? 0 : static_cast<int>(c.cached_prompt.size());
        const int stays = k >= 0 ? shared_prefix(c.cached_prompt, parked[static_cast<size_t>(k)].ids) : r.plan.cached;
        if (worth_parking(held, last_prompt_, stays, min_loss) && park(c, k)) r.parked = held;
        needed_ = {};
        if (k >= 0) {
            // A new conversation with the same system prompt uses only the start of the parked one. That one may go on later, so it stays where it is.
            const int all = static_cast<int>(parked[static_cast<size_t>(k)].ids.size());
            r.fetched = fetch(c, k, there.cached < all / 2 && all - there.cached >= min_loss);
        }
        plan_live();                                              // another conversation, or fewer checkpoints than before
        if (r.plan.source >= 0) {
            const KvCheckpoint& from = checkpoints[static_cast<size_t>(r.plan.source)];
            c.load_kv(from.rings.get());
            r.copy = from.pos;
        }
        const bool any = r.plan.cached > 0;
        const int reply = static_cast<int>(c.cached_prompt.size()) - last_prompt_;       // below 1: the last prompt was not read to its end
        trim_checkpoints(checkpoints, r.plan.cached >= min_gain ? r.plan.cached : 0, c.target_sw_win, c.target_swa_ring_cap);
        c.target_swa_oldest = any ? r.plan.target_oldest : 0;
        c.draft_kv_oldest = c.draft_kv_valid_from = any ? r.plan.draft_floor : 0;
        c.cached_prompt.resize(static_cast<size_t>(r.plan.cached));
        c.kv_valid_end = r.plan.cached;
        const int before = last_prompt_;                          // of the conversation that is live now
        prompt_len_ = last_prompt_ = static_cast<int>(ids.size());
        // a copy of an older user turn would be dropped again before the end of the prompt
        marks_ = checkpoint_marks(ids, start_id, user_id, end_id, static_cast<size_t>(std::max(0, max_checkpoints - 2)));
        if (reply > 0 && r.matched < before - 1) {                // back to an earlier place
            // Another conversation behind the same system prompt says nothing. The same one also shares the first message after it, up to the next start.
            const int first = marks_.empty() ? r.matched : marks_.front().pos + 1;
            const auto shared = ids.begin() + r.matched;
            if (first < r.matched && std::find(ids.begin() + first, shared, start_id) != shared) comes_back_ = true;
        } else if (reply > 0) {                                   // the whole last prompt is there
            const bool new_message = !marks_.empty() && marks_.back().kind == CheckpointKind::UserTurn && marks_.back().pos >= r.matched;
            const bool there = 2 * (r.matched - before) >= reply;  // and most of the reply
            // A new message without the reply says nothing: a longer turn would have gone back to its start, this one had only one step. A tool result without
            // it: this client never sends its reasoning back, so its prompts always go on at the end of the last one.
            if (new_message ? there : !there && r.matched + 1 < static_cast<int>(ids.size())) comes_back_ = false;
        }
        return r;
    }

    // Rows [begin, end) of the prompt given to prepare() are in all caches. The drafter only reads the end of a prompt.
    template <class Cache>
    void rows_done(Cache& c, int begin, int end) {
        if (prompt_len_ <= 0 || c.target_swa_ring_cap <= 0) return;
        CheckpointKind kind{};
        if (want_checkpoint(begin, end, prompt_len_, c.target_swa_ring_cap - c.target_sw_win, marks_, kind)) take(c, end, kind, end >= prompt_len_);
    }

    bool tracking() const { return prompt_len_ > 0; }
    bool comes_back() const { return comes_back_; }
    void end_prompt() { prompt_len_ = 0; }                       // rows written from now on do not belong to the prompt
    void forget_live() {                                         // the caches do not hold the live conversation any more; the parked ones stay
        checkpoints.clear();
        needed_ = {};                                            // prepare() may have been left by an exception
        prompt_len_ = 0;
    }

    size_t bytes() const {                                       // conversations with a common start share checkpoints
        std::vector<const void*> seen;
        size_t n = 0;
        auto add = [&](const std::vector<KvCheckpoint>& list) {
            for (const KvCheckpoint& c : list) {
                if (std::find(seen.begin(), seen.end(), c.rings.get()) != seen.end()) continue;
                seen.push_back(c.rings.get());
                n += c.bytes;
            }
        };
        add(checkpoints);
        for (const ParkedConversation& e : parked) {
            n += e.row_bytes;
            add(e.checkpoints);
        }
        return n;
    }

private:
    int prompt_len_ = 0;    // of the prompt that is being read; 0: rows come from calls with an explicit position, their tokens are unknown
    int last_prompt_ = 0;   // of the last prompt; what follows it in the caches is a reply
    // Do prompts come back to the start of a user turn? They do with a client that leaves out the reasoning of the turn before, or when a message is edited.
    // With one that sends everything back, or no reasoning at all, every prompt goes on at the end, and the host RAM is better used for other conversations.
    // Learned from the prompts.
    bool comes_back_ = true;
    std::vector<CheckpointMark> marks_;
    KvCheckpoint needed_;   // while prepare() makes room: the copy it goes on from

    // Makes room for `need` more bytes. A checkpoint takes as much host RAM as the rows of a conversation of 40,000 tokens, so what goes first is
    // whatever saves the least reading per byte: a checkpoint of any conversation, or one parked conversation. That is the one not used for longest or one
    // whose start was borrowed: a sub-agent that has ended, but maybe also the main conversation next to a second one. Nobody knows which of them comes back,
    // so it is the shortest, which costs the least reading. It may never come back, so its tokens count half. The start of a user turn counts while prompts
    // come back to one. parked[keep] is about to be fetched and stays, and so does needed_; when both fit next to `need`, so does the result. `live`: the
    // rings of the live conversation as they are now, which the new copy is made from.
    void make_room(size_t need, int& keep, const SwaRing& live) {
        while (bytes() + need > budget) {
            std::vector<KvCheckpoint>* from = nullptr;
            size_t at = 0;
            double least = std::numeric_limits<double>::infinity();
            auto look = [&](std::vector<KvCheckpoint>& list, int64_t oldest) {
                for (size_t i = 0; i < list.size(); ++i) {
                    if (list[i].rings == needed_.rings) continue;
                    const int64_t saved = tokens_saved(list, i, {live.window, live.cap, oldest}, comes_back_);
                    const double worth = static_cast<double>(saved) / static_cast<double>(list[i].bytes);
                    if (worth < least) { least = worth; from = &list; at = i; }
                }
            };
            for (ParkedConversation& e : parked) look(e.checkpoints, e.target_oldest);
            look(checkpoints, live.oldest);
            size_t old = keep == 0 ? 1 : 0;
            for (size_t i = parked.size(); i-- > 0;) {           // from the newest one on: of two borrowed ones of the same length the older one goes
                if (parked[i].borrowed && static_cast<int>(i) != keep && parked[i].ids.size() <= parked[old].ids.size()) old = i;
            }
            if (old < parked.size()) {
                size_t all = parked[old].row_bytes;
                for (const KvCheckpoint& k : parked[old].checkpoints) all += k.bytes;
                if (0.5 * static_cast<double>(parked[old].ids.size()) / static_cast<double>(all) <= least) {
                    parked.erase(parked.begin() + static_cast<std::ptrdiff_t>(old));
                    if (keep > static_cast<int>(old)) --keep;
                    continue;
                }
            }
            if (!from) return;
            from->erase(from->begin() + static_cast<std::ptrdiff_t>(at));
        }
    }

    template <class Cache>
    void take(Cache& c, int pos, CheckpointKind kind, bool with_draft) {
        if (pos < min_gain) return;
        std::vector<KvCheckpoint> kept = checkpoints;     // what stays next to the new copy; nothing is given up for one that does not fit
        while (!kept.empty() && kept.back().pos >= pos) {  // the same place again: the new copy replaces it
            kind = std::max(kind, kept.back().kind);
            kept.pop_back();
        }
        if (kind == CheckpointKind::Head) {      // the one below it was the head of the conversation before, cut back to what both share
            for (KvCheckpoint& k : kept) k.kind = CheckpointKind::PromptEnd;
        }
        KvCheckpoint n;
        n.pos = pos;
        n.kind = kind;
        n.target_oldest = c.target_swa_oldest;
        n.draft_floor = with_draft ? std::max(c.draft_kv_oldest, c.draft_kv_valid_from) : pos;
        n.bytes = c.kv_range_bytes(pos, false, with_draft);
        for (const CheckpointMark& m : marks_) {
            if (m.pos >= pos || !swa_can_resume({c.target_sw_win, c.target_swa_ring_cap, n.target_oldest}, m.pos)) continue;
            n.turn = m.pos;                      // the marks are in ascending order
            break;
        }
        kept.push_back(n);                       // first make room among the copies of this conversation ...
        auto live = [&] {
            size_t b = 0;
            for (const KvCheckpoint& k : kept) b += k.bytes;
            return b;
        };
        int recent = std::max(1, keep_recent), turns = keep_turns;    // the new copy is the last one of the list: it is not up for a choice
        while (static_cast<int>(kept.size()) > max_checkpoints || live() > budget) {
            const int d = checkpoint_to_drop(kept, recent, turns);
            if (d >= 0) kept.erase(kept.begin() + d);
            else if (recent > 1) --recent;       // a small budget: the newest copy is worth more than the older ones
            else if (turns > 0) --turns;
            else break;
        }
        if (live() > budget) return;
        kept.pop_back();
        checkpoints.swap(kept);
        kept.clear();                            // gives the memory of the copies above back before the new one is made
        int none = -1;
        make_room(n.bytes, none, {c.target_sw_win, c.target_swa_ring_cap, c.target_swa_oldest});     // ... then among all of them
        n.rings = c.save_kv(pos, false, with_draft);
        if (n.rings) checkpoints.push_back(std::move(n));   // else the host has no RAM left: what was given up above stays given up
    }

    // Copies the live conversation to host RAM. `keep` is the parked one that is about to be fetched, or -1.
    template <class Cache>
    bool park(Cache& c, int& keep) {
        if (c.kv_corrupted || c.cached_prompt.empty()) return false;
        auto drop = [&](int i) {
            parked.erase(parked.begin() + i);
            if (keep > i) --keep;
        };
        ParkedConversation e;
        e.ids = c.cached_prompt;
        e.last_prompt = last_prompt_;
        e.target_oldest = c.target_swa_oldest;
        e.draft_floor = std::max(c.draft_kv_oldest, c.draft_kv_valid_from);
        const int64_t rows = static_cast<int64_t>(e.ids.size());
        e.row_bytes = c.kv_range_bytes(rows, true, true);
        const size_t stays = needed_.bytes + (keep >= 0 ? parked[static_cast<size_t>(keep)].row_bytes : 0);
        if (stays + e.row_bytes > budget) return false;                   // then an older state of it is still worth keeping
        for (int i = static_cast<int>(parked.size()) - 1; i >= 0; --i) {  // an older state of the same conversation adds (almost) nothing
            const std::vector<int32_t>& ids = parked[static_cast<size_t>(i)].ids;
            if (i != keep && static_cast<int>(ids.size()) - shared_prefix(ids, e.ids) < min_loss) drop(i);
        }
        make_room(e.row_bytes, keep, {c.target_sw_win, c.target_swa_ring_cap, c.target_swa_oldest});
        e.checkpoints = checkpoints;
        e.rows = c.save_kv(rows, true, true);
        if (!e.rows) return false;
        parked.push_back(std::move(e));
        return true;
    }

    // Copies parked[k] back to the caches. `stays`: it also stays parked, and both share its checkpoints.
    template <class Cache>
    int fetch(Cache& c, int k, bool stays) {
        ParkedConversation e = parked[static_cast<size_t>(k)];
        if (stays) parked[static_cast<size_t>(k)].borrowed = true;
        else parked.erase(parked.begin() + k);
        c.load_kv(e.rows.get());
        c.cached_prompt = std::move(e.ids);
        c.kv_valid_end = static_cast<int>(c.cached_prompt.size());
        c.kv_corrupted = false;
        c.target_swa_oldest = e.target_oldest;
        c.draft_kv_oldest = c.draft_kv_valid_from = e.draft_floor;
        checkpoints = std::move(e.checkpoints);
        last_prompt_ = e.last_prompt;
        return c.kv_valid_end;
    }
};

// Host RAM straight from the system. From malloc a block of this size may stay in the process after it is freed (glibc keeps it for the next one).
struct HostPages {
    static void* map(size_t bytes) noexcept {       // nullptr: no memory
#ifdef _WIN32
        return ::VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
        void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) return nullptr;
#ifdef MADV_NOHUGEPAGE
        // Ordinary pages only: these blocks never ask for large pages. When none are free, Linux may move memory to make some, and while memory that
        // is registered with the card moves, the driver stops the card. A kernel without large pages refuses this call; then nothing needs to be forbidden.
        (void)::madvise(p, bytes, MADV_NOHUGEPAGE);
#endif
        return p;
#endif
    }
    static void unmap(void* p, [[maybe_unused]] size_t bytes) noexcept {
#ifdef _WIN32
        ::VirtualFree(p, 0, MEM_RELEASE);
#else
        ::munmap(p, bytes);
#endif
    }
};

// The host RAM of the copies, in blocks of one size that a dropped copy leaves to the next one. With new memory for every copy (158 MiB per prompt) Linux
// has to make room all the time, and while it swaps out or moves memory that is registered with the card, the driver stops the card.
// KvKeeper drops copies before it makes a new one, so there are never more blocks than its budget allows. Not for use by two threads at a time.
template <class Memory>
class BlockPool {
public:
    struct Unmap {
        size_t bytes = 0;
        void operator()(uint8_t* p) const noexcept { Memory::unmap(p, bytes); }
    };
    using Blocks = std::vector<std::unique_ptr<uint8_t[], Unmap>>;
    const size_t block;                              // bytes

    explicit BlockPool(size_t block_bytes) : block(block_bytes) {}

    size_t count(size_t bytes) const { return (bytes + block - 1) / block; }
    size_t total() const { return total_; }          // blocks that exist, in use or spare
    size_t missing(size_t n) const { return n > spare_.size() ? n - spare_.size() : 0; }  // blocks take(n) has to ask the system for

    // Adds n blocks to `to`. false: the system has no memory left. Then `to` is as before, and the pool has given back what nobody uses.
    bool take(size_t n, Blocks& to) {
        const size_t before = to.size();
        spare_.reserve(total_ + missing(n));         // so give() never needs memory
        for (; n > 0 && !spare_.empty(); --n) {
            to.push_back(std::move(spare_.back()));
            spare_.pop_back();
        }
        for (; n > 0; --n) {
            auto* p = static_cast<uint8_t*>(Memory::map(block));
            if (!p) {
                for (; to.size() > before; to.pop_back()) spare_.push_back(std::move(to.back()));
                release();
                return false;
            }
            to.push_back(typename Blocks::value_type(p, Unmap{block}));
            ++total_;
        }
        return true;
    }

    void give(Blocks& from) noexcept {
        for (auto& b : from) spare_.push_back(std::move(b));
        from.clear();
    }

    void release() noexcept {                        // spare blocks go back to the system
        total_ -= spare_.size();
        spare_.clear();
    }

private:
    Blocks spare_;
    size_t total_ = 0;
};
using KvBlockPool = BlockPool<HostPages>;

// One long copy between `ranges` on the card, one after the other, and host RAM, through a small pinned buffer: `stage` has two halves of `half` bytes, and
// the card works on one while the host works on the other.
//     host(size_t i)                                 where bytes [i * half, (i + 1) * half) of the copy are in host RAM
//     card(void* at, uint8_t* stage, size_t bytes)   starts a copy between the card and the stage without waiting for it
//     mark(int h)                                    called when all copies of half h have been started
//     wait(int h)                                    returns when the copies before the last mark(h) are done
// The last copies to the card may still run when this returns.
struct CardRange {
    void* at = nullptr;
    size_t bytes = 0;
};

template <class Host, class Card, class Mark, class Wait>
void copy_through_stage(const std::vector<CardRange>& ranges, Host&& host, bool to_card, uint8_t* stage, size_t half, Card&& card, Mark&& mark, Wait&& wait) {
    size_t total = 0, range = 0, done = 0;  // the card's side has been started up to byte `done` of ranges[range]
    for (const CardRange& r : ranges) total += r.bytes;
    const size_t parts = (total + half - 1) / half;
    auto size = [&](size_t part) { return std::min(half, total - part * half); };
    auto start = [&](size_t part) {
        uint8_t* at = stage + (part & 1) * half;
        for (size_t left = size(part); left > 0;) {
            const size_t n = std::min(left, ranges[range].bytes - done);
            if (n > 0) card(static_cast<uint8_t*>(ranges[range].at) + done, at, n);
            at += n;
            left -= n;
            done += n;
            if (done == ranges[range].bytes) ++range, done = 0;
        }
        mark(static_cast<int>(part & 1));
    };
    if (to_card) {
        for (size_t part = 0; part < parts; ++part) {
            if (part >= 2) wait(static_cast<int>(part & 1));
            std::memcpy(stage + (part & 1) * half, host(part), size(part));
            start(part);
        }
        return;
    }
    for (size_t part = 0; part <= parts; ++part) {  // the card fills one half while the host empties the one before
        if (part < parts) start(part);
        if (part == 0) continue;
        wait(static_cast<int>((part - 1) & 1));
        std::memcpy(host(part - 1), stage + ((part - 1) & 1) * half, size(part - 1));
    }
}

} // namespace strata::glimmer
