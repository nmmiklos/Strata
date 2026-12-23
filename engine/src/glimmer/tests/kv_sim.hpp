#pragma once
// kv_sim.hpp - a ring-exact model of the engine's KV caches for the retention rules in glimmer_protocol.hpp.
//
// Every cache row carries (position, hash of all tokens up to it).  Before a pass the model checks every row that pass
// would read, so a wrong reuse decision, a stale checkpoint or a ring overwrite is an error, not a silent difference.
// Host only.  It mirrors GlimmerEngine::generate() and the multimodal path in glimmer_main.cpp: match, prefill in chunks
// (image spans as passes of their own), tap window, drafting rounds of block_size rows, rejected drafts left in the rings,
// cached_prompt = prompt + generated[:-1].

#include "../glimmer_protocol.hpp"

#include <random>
#include <set>
#include <string>
#include <utility>

namespace kvsim {

using namespace strata::glimmer;

struct Shape {
    int window = 2048, chunk = 1024, cap = 3072;   // target sliding-window layers
    int dwindow = 2048, dcap = 2080, block = 16;   // drafter
    int max_ctx = 131072;
    bool dflash = true;
    int32_t start_id = 200022, user_id = -7, eot_id = 200008;
    size_t target_ring_bytes = 122683392, draft_ring_bytes = 42598400, global_row_bytes = 4160;
};

struct Policy {
    bool a = false;    // keep the target's cache when only the drafter's ring is short
    bool a2 = false;   // keep the finished chunks when a prefill is cancelled
    bool b = false;    // ring checkpoints
    bool c = false;    // parked conversations
    int min_gap = 8192, keep_recent = 3, keep_turns = 2, max_checkpoints = 8;
    int min_loss = 256, min_gain = 256;            // park / fetch only for that many tokens
    size_t park_budget = size_t(4) << 30;
    bool verify_best = false;                      // compare every plan with an exhaustive search by row contents
    // deliberate mistakes, to prove that the checks can fail
    bool bug_no_trim = false, bug_slack = false, bug_clamp_after = false, bug_floor = false;
};

struct Request {
    std::vector<int32_t> prompt, gen;
    int cancel_at = -1;                            // hang up once this many prompt tokens are read
    int max_new = 0;                               // 0: gen.size()
    std::vector<std::pair<int, int>> images;       // [first, last) spans that must not be split
};

struct Outcome {
    int prompt = 0, held = 0, matched = 0, cached = 0, read = 0;
    int source = kResumeCold;
    bool refused = false, cancelled = false, parked_in = false, parked_out = false;
    int draft_missing = 0;                         // drafter rows missing at the first draft
    int checkpoints = 0, parked = 0;
    size_t copied_in = 0, copied_out = 0, ram = 0;
};

struct Cell { int64_t pos = -1; uint64_t hash = 0; };
constexpr uint64_t kJunk = 0xBADull;               // a row of a rejected draft, or of the drafter's own guess

struct Rings { std::vector<Cell> target, draft; }; // draft empty: not copied
struct Rows { std::vector<uint64_t> global; Rings rings; };

class Engine {
public:
    Shape s;
    Policy p;
    int errors = 0;
    std::string first_error;

    // the engine's fields
    std::vector<int32_t> cached_prompt;
    int kv_valid_end = 0;
    bool kv_corrupted = false;
    int64_t target_swa_oldest = 0, draft_kv_oldest = 0, draft_kv_valid_from = 0;
    std::vector<KvCheckpoint> checkpoints;
    std::vector<ParkedConversation> parked;

    Engine(Shape shape, Policy policy, uint32_t seed = 1)
        : s(shape), p(policy), global_(static_cast<size_t>(shape.max_ctx), 0),
          rings_{std::vector<Cell>(static_cast<size_t>(shape.cap)), std::vector<Cell>(static_cast<size_t>(shape.dcap))},
          rng_(seed) {}

    Outcome run(const Request& q) {
        Outcome o;
        const int n = static_cast<int>(q.prompt.size());
        o.prompt = n;
        o.held = kv_corrupted ? 0 : static_cast<int>(cached_prompt.size());
        const int max_new = q.max_new > 0 ? q.max_new : static_cast<int>(q.gen.size());
        if (n <= 0 || static_cast<int64_t>(n) + max_new > s.max_ctx) {      // refused before anything is touched
            o.refused = true;
            return finish(o);
        }
        const std::vector<uint64_t> h = prefix_hashes(q);
        const MultimodalPlan mm = segments(q);
        std::function<int(int)> clamp;
        if (!q.images.empty()) clamp = [&mm](int m) { return clamp_multimodal_prefix_reuse(mm, m); };

        const int best = p.a && p.verify_best ? best_by_content(q, h, clamp) : -1;
        std::string before;                                                  // for the message below
        if (best >= 0) {
            before = "; live 0.." + std::to_string(o.held) + " from row " + std::to_string(target_swa_oldest) + ", copies";
            for (const auto& c : checkpoints) before += " " + std::to_string(c.pos) + "(" + std::to_string(c.target_oldest) + ")";
            for (const auto& im : q.images) before += " image " + std::to_string(im.first) + ".." + std::to_string(im.second);
            before += ", shared " + std::to_string(kv_corrupted ? 0 : shared_prefix(cached_prompt, q.prompt)) + " of " + std::to_string(n);
        }
        const ResumePlan plan = p.a ? prepare_retained(q, clamp, o) : prepare_today(q, clamp, o);
        if (best >= 0 && plan.cached != best)
            fail("resumed at " + std::to_string(plan.cached) + ", possible was " + std::to_string(best) + before);
        o.source = plan.source;
        o.cached = plan.cached;
        o.read = n - plan.cached;
        target_swa_oldest = plan.cached > 0 ? plan.target_oldest : 0;
        kv_valid_end = plan.cached;
        kv_corrupted = false;
        for (int i = 0; i < plan.cached; ++i)
            if (global_[static_cast<size_t>(i)] != h[static_cast<size_t>(i)]) {
                fail("global row " + std::to_string(i) + " is not the prompt's");
                break;
            }

        // ---- read the rest of the prompt
        const int tap_start = s.dflash && s.dwindow > 0 ? std::max(0, n - s.dwindow) : 0;
        std::vector<CheckpointMark> marks;
        if (p.b) marks = checkpoint_marks(q.prompt, s.start_id, s.user_id, s.eot_id);
        int pos = plan.cached;
        for (const MultimodalSegment& seg : mm.segments) {
            if (seg.end_pos <= pos) continue;
            const bool tail = seg.end_pos == n;
            const char* why = validate_explicit_continuation(
                pos, seg.end_pos, kv_corrupted, kv_valid_end, s.window, s.cap, target_swa_oldest, s.dflash, s.dwindow, s.block,
                draft_kv_oldest, draft_kv_valid_from, tail, p.a);
            if (why) fail("position " + std::to_string(pos) + ": " + why);
            while (pos < seg.end_pos) {
                const int m = std::min(s.chunk, seg.end_pos - pos);
                const bool taps = s.dflash && pos + m > tap_start;
                if (s.dflash && !taps) draft_kv_valid_from = std::max<int64_t>(draft_kv_valid_from, pos + m);
                target_pass(pos, m, h, m);
                if (taps) draft_write(pos, m, &h);
                CheckpointKind kind{};
                if (p.b && want_checkpoint(pos, pos + m, n, checkpoints.empty() ? 0 : checkpoints.back().pos, p.min_gap, marks, kind, s.cap - s.window))
                    take_checkpoint(pos + m, kind, pos + m >= n, o);
                pos += m;
                kv_valid_end = pos;
                if (q.cancel_at >= 0 && pos >= q.cancel_at) {
                    o.cancelled = true;
                    if (p.a2) cached_prompt.assign(q.prompt.begin(), q.prompt.begin() + pos);
                    else invalidate();
                    return finish(o);
                }
            }
        }

        // ---- decode: token gen[i] is fed at position n + i
        const int g = static_cast<int>(q.gen.size());
        int fed = 0;
        while (fed + 1 < g) {
            const int at = n + fed;
            const int w = s.dflash ? std::min(s.block, s.max_ctx - at) : 1;
            if (s.dflash) propose(at, h, fed == 0 ? &o.draft_missing : nullptr);
            int accepted = 0;
            while (accepted + 1 < w && rng_() % 5 < 3) ++accepted;
            const int commit = std::min(accepted + 1, g - 1 - fed);
            target_pass(at, w, h, commit);
            if (s.dflash) draft_write(at, commit, &h);
            fed += commit;
        }
        cached_prompt = q.prompt;
        if (g > 1) cached_prompt.insert(cached_prompt.end(), q.gen.begin(), q.gen.end() - 1);
        kv_valid_end = static_cast<int>(cached_prompt.size());
        return finish(o);
    }

    void invalidate() {
        cached_prompt.clear();
        checkpoints.clear();
        target_swa_oldest = draft_kv_oldest = draft_kv_valid_from = 0;
        kv_valid_end = 0;
        kv_corrupted = true;
    }

private:
    std::vector<uint64_t> global_;
    Rings rings_;
    std::mt19937 rng_;
    uint64_t clock_ = 0;

    void fail(const std::string& why) {
        ++errors;
        if (first_error.empty()) first_error = why;
    }

    static std::vector<uint64_t> prefix_hashes(const Request& q) {
        std::vector<uint64_t> h(q.prompt.size() + q.gen.size());
        uint64_t x = 1469598103934665603ull;
        for (size_t i = 0; i < h.size(); ++i) {
            x = (x ^ static_cast<uint32_t>(i < q.prompt.size() ? q.prompt[i] : q.gen[i - q.prompt.size()])) * 1099511628211ull;
            x ^= x >> 29;
            h[i] = x == kJunk ? x + 1 : x;
        }
        return h;
    }

    static MultimodalPlan segments(const Request& q) {
        MultimodalPlan mm;
        mm.total_tokens = static_cast<int>(q.prompt.size());
        auto add = [&mm](bool image, int from, int to) {
            MultimodalSegment seg;
            seg.is_image = image;
            seg.start_pos = from;
            seg.end_pos = to;
            mm.segments.push_back(seg);
        };
        int at = 0;
        for (const auto& im : q.images) {
            if (im.first > at) add(false, at, im.first);
            add(true, im.first, im.second);
            at = im.second;
        }
        if (at < mm.total_tokens) add(false, at, mm.total_tokens);
        return mm;
    }

    // ---- which rows stay
    ResumePlan prepare_today(const Request& q, const std::function<int(int)>& clamp, Outcome& o) {
        ResumePlan r;
        o.matched = kv_corrupted ? 0 : std::min(shared_prefix(cached_prompt, q.prompt), static_cast<int>(q.prompt.size()) - 1);
        r.cached = match_prefix_ids(cached_prompt, q.prompt, !kv_corrupted, clamp, s.window, s.cap, target_swa_oldest,
                                    s.dflash, s.dwindow, s.block, draft_kv_oldest, draft_kv_valid_from);
        r.source = r.cached > 0 ? kResumeLive : kResumeCold;
        r.target_oldest = target_swa_oldest;
        if (r.cached == 0) draft_kv_oldest = draft_kv_valid_from = 0;
        return r;
    }

    ResumePlan prepare_retained(const Request& q, const std::function<int(int)>& clamp, Outcome& o) {
        ResumePlan r = plan_live(q, clamp, o.matched);
        if (p.c) {
            int k = choose_parked(q.prompt, r.cached, parked, s.window, s.cap, p.min_gain, clamp);
            const int stays = k >= 0 ? shared_prefix(cached_prompt, parked[static_cast<size_t>(k)].ids) : r.cached;
            if (o.held - stays >= p.min_loss) o.parked_out = park(k, o);
            if (k >= 0) {
                unpark(k, o);
                r = plan_live(q, clamp, o.matched);
                o.parked_in = true;
            }
        }
        if (r.source >= 0) {
            const auto rings = std::static_pointer_cast<Rings>(checkpoints[static_cast<size_t>(r.source)].rings);
            rings_.target = rings->target;
            if (!rings->draft.empty()) rings_.draft = rings->draft;
            o.copied_in += bytes_of(*rings);
        }
        if (!p.bug_no_trim) trim_checkpoints(checkpoints, r.cached > 0 ? o.matched : 0, s.window, s.cap);
        draft_kv_oldest = draft_kv_valid_from = r.cached > 0 ? r.draft_floor : 0;
        return r;
    }

    ResumePlan plan_live(const Request& q, const std::function<int(int)>& clamp, int& matched) {
        matched = kv_corrupted ? 0 : std::min(shared_prefix(cached_prompt, q.prompt), static_cast<int>(q.prompt.size()) - 1);
        SwaRing ring{s.window, s.cap, target_swa_oldest};
        std::vector<KvCheckpoint> list = checkpoints;
        const int64_t off = p.bug_slack ? 1 : 0;
        ring.oldest -= off;
        for (auto& c : list) c.target_oldest -= off;
        ResumePlan r = plan_resume(matched, ring, std::max(draft_kv_oldest, draft_kv_valid_from), list,
                                   p.bug_clamp_after ? std::function<int(int)>{} : clamp);
        if (r.cached > 0) r.target_oldest += off;
        if (p.bug_clamp_after && clamp && r.cached > 0) {
            r.cached = clamp(r.cached);
            r.draft_floor = std::min<int64_t>(r.draft_floor, r.cached);
        }
        if (p.bug_floor) r.draft_floor = std::max<int64_t>(0, r.draft_floor - 1);
        return r;
    }

    // The highest position from which every needed row is somewhere, found by looking at the rows themselves.  A copy counts
    // up to its own position: rows beyond it are leftovers of another branch, right only by accident.
    int best_by_content(const Request& q, const std::vector<uint64_t>& h, const std::function<int(int)>& clamp) const {
        int best = 0;
        auto look = [&](const std::vector<int32_t>& ids, const std::vector<Cell>& ring, int64_t limit) {
            const int m = std::min(shared_prefix(ids, q.prompt), static_cast<int>(q.prompt.size()) - 1);
            for (int r = static_cast<int>(std::min<int64_t>(m, limit)); r > best; --r) {
                if (clamp && clamp(r) != r) continue;
                bool ok = true;
                for (int64_t row = std::max(0, r + 1 - s.window); ok && row < r; ++row) {
                    const Cell& c = ring[static_cast<size_t>(row % s.cap)];
                    ok = c.pos == row && c.hash == h[static_cast<size_t>(row)];
                }
                if (ok) { best = r; return; }
            }
        };
        if (!kv_corrupted) {
            look(cached_prompt, rings_.target, INT32_MAX);
            for (const auto& c : checkpoints) look(cached_prompt, std::static_pointer_cast<Rings>(c.rings)->target, c.pos);
        }
        for (const auto& e : parked) {
            look(e.ids, std::static_pointer_cast<Rows>(e.rows)->rings.target, INT32_MAX);
            for (const auto& c : e.checkpoints) look(e.ids, std::static_pointer_cast<Rings>(c.rings)->target, c.pos);
        }
        return best;
    }

    // ---- passes
    void check_ring(const std::vector<Cell>& ring, int cap, int64_t from, int64_t to, const std::vector<uint64_t>& h, const char* who) {
        for (int64_t r = from; r < to; ++r) {
            const Cell& c = ring[static_cast<size_t>(r % cap)];
            if (c.pos != r || c.hash != h[static_cast<size_t>(r)]) {
                fail(std::string(who) + " row " + std::to_string(r) + ": the slot holds row " + std::to_string(c.pos) +
                     (c.pos == r ? " of another branch" : ""));
                return;
            }
        }
    }

    // One target pass over rows [pos, pos + w); the first `good` rows carry tokens that stay.  All rows are written before
    // the first is read, as in the engine, so this also checks that a pass does not overwrite its own window.
    void target_pass(int pos, int w, const std::vector<uint64_t>& h, int good) {
        for (int i = 0; i < w; ++i) {
            const uint64_t v = i < good ? h[static_cast<size_t>(pos + i)] : kJunk;
            global_[static_cast<size_t>(pos + i)] = v;
            rings_.target[static_cast<size_t>((pos + i) % s.cap)] = {pos + i, v};
        }
        target_swa_oldest = std::max<int64_t>(target_swa_oldest, static_cast<int64_t>(pos) + w - s.cap);
        check_ring(rings_.target, s.cap, std::max(0, pos + 1 - s.window), pos + good, h, "target");
    }

    void draft_write(int pos, int w, const std::vector<uint64_t>* h) {
        for (int i = 0; i < w; ++i)
            rings_.draft[static_cast<size_t>((pos + i) % s.dcap)] = {pos + i, h ? (*h)[static_cast<size_t>(pos + i)] : kJunk};
        draft_kv_oldest = std::max<int64_t>(draft_kv_oldest, static_cast<int64_t>(pos) + w - s.dcap);
    }

    // One draft: block rows are written at pos, then the window that ends at pos + block is read, from the floor on.
    void propose(int pos, const std::vector<uint64_t>& h, int* missing) {
        draft_write(pos, s.block, nullptr);
        const int64_t from = std::max<int64_t>(0, static_cast<int64_t>(pos) + s.block - s.dwindow);
        const int64_t floor = p.a ? std::max(draft_kv_oldest, draft_kv_valid_from) : 0;
        if (missing) *missing = static_cast<int>(std::max<int64_t>(0, std::min<int64_t>(pos, floor) - from));
        check_ring(rings_.draft, s.dcap, std::max(from, floor), pos, h, "drafter");
    }

    // ---- copies
    size_t bytes_of(const Rings& r) const { return s.target_ring_bytes + (r.draft.empty() ? 0 : s.draft_ring_bytes); }
    size_t bytes_of(const std::vector<int32_t>& ids) const {
        return s.target_ring_bytes + (s.dflash ? s.draft_ring_bytes : 0) + ids.size() * s.global_row_bytes;
    }

    void take_checkpoint(int pos, CheckpointKind kind, bool with_draft, Outcome& o) {
        while (!checkpoints.empty() && checkpoints.back().pos >= pos) {     // the same place again: the new copy replaces it
            kind = std::max(kind, checkpoints.back().kind);
            checkpoints.pop_back();
        }
        auto rings = std::make_shared<Rings>();
        rings->target = rings_.target;
        if (with_draft && s.dflash) rings->draft = rings_.draft;
        KvCheckpoint c;
        c.pos = pos;
        c.target_oldest = target_swa_oldest;
        c.draft_floor = rings->draft.empty() ? pos : std::max(draft_kv_oldest, draft_kv_valid_from);
        c.kind = kind;
        c.rings = rings;
        o.copied_out += bytes_of(*rings);
        checkpoints.push_back(std::move(c));
        while (static_cast<int>(checkpoints.size()) > p.max_checkpoints) {
            const int d = checkpoint_to_drop(checkpoints, p.keep_recent, p.keep_turns);
            if (d < 0) break;
            checkpoints.erase(checkpoints.begin() + d);
        }
    }

    bool park(int& keep, Outcome& o) {
        if (kv_corrupted || cached_prompt.empty()) return false;
        ParkedConversation c;
        c.ids = cached_prompt;
        c.target_oldest = target_swa_oldest;
        c.draft_floor = std::max(draft_kv_oldest, draft_kv_valid_from);
        c.last_use = ++clock_;
        for (const auto& k : checkpoints)
            if (k.kind != CheckpointKind::Spaced || p.verify_best) c.checkpoints.push_back(k);
        c.bytes = bytes_of(c.ids);
        for (const auto& k : c.checkpoints) c.bytes += bytes_of(*std::static_pointer_cast<Rings>(k.rings));
        for (int i = static_cast<int>(parked.size()) - 1; i >= 0; --i) {    // an older state of the same conversation adds nothing
            const auto& e = parked[static_cast<size_t>(i)];
            if (i != keep && !p.verify_best && shared_prefix(e.ids, c.ids) == static_cast<int>(e.ids.size())) drop_parked(i, keep);
        }
        bool fits = false;
        std::vector<int> out = parked_to_evict(parked, c.bytes, p.park_budget, keep, fits);
        if (!fits) return false;
        std::sort(out.rbegin(), out.rend());
        for (int i : out) drop_parked(i, keep);
        auto rows = std::make_shared<Rows>();
        rows->global.assign(global_.begin(), global_.begin() + static_cast<std::ptrdiff_t>(c.ids.size()));
        rows->rings = rings_;
        c.rows = rows;
        o.copied_out += bytes_of(c.ids);
        parked.push_back(std::move(c));
        return true;
    }
    void drop_parked(int i, int& keep) {
        parked.erase(parked.begin() + i);
        if (keep > i) --keep;
    }
    void unpark(int k, Outcome& o) {
        const ParkedConversation c = parked[static_cast<size_t>(k)];
        const auto rows = std::static_pointer_cast<Rows>(c.rows);
        std::copy(rows->global.begin(), rows->global.end(), global_.begin());
        rings_ = rows->rings;
        cached_prompt = c.ids;
        checkpoints = c.checkpoints;
        kv_valid_end = static_cast<int>(c.ids.size());
        kv_corrupted = false;
        target_swa_oldest = c.target_oldest;
        draft_kv_oldest = draft_kv_valid_from = c.draft_floor;
        o.copied_in += bytes_of(c.ids);
        parked.erase(parked.begin() + k);
    }

    Outcome finish(Outcome o) {
        o.checkpoints = static_cast<int>(checkpoints.size());
        o.parked = static_cast<int>(parked.size());
        std::set<const void*> seen;
        auto add = [&](const std::vector<KvCheckpoint>& list) {
            for (const auto& c : list)
                if (seen.insert(c.rings.get()).second) o.ram += bytes_of(*std::static_pointer_cast<Rings>(c.rings));
        };
        add(checkpoints);
        for (const auto& c : parked) {
            add(c.checkpoints);
            o.ram += bytes_of(c.ids);
        }
        return o;
    }
};

} // namespace kvsim
