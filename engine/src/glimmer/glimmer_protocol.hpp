#pragma once
// engine/src/glimmer/glimmer_protocol.hpp - Serve line-protocol policy & multimodal prefix-cache helpers

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::glimmer {

constexpr int32_t kGlimmerImgStartId = 200080;
constexpr int32_t kGlimmerImgEndId   = 200081;
constexpr int32_t kGlimmerImgId      = 200090;
constexpr int32_t kGlimmerPatchId    = 200092;
// "<|start|>" and the word "user" after it begin a user turn. Only used to choose where the KV rings are copied.
constexpr int32_t kGlimmerStartId    = 200022;
constexpr int32_t kGlimmerUserId     = 1556;

// A single image may use the documented head fallback when the template has no placeholder,
// but any other count mismatch must fail before the first KV write.
inline const char* image_placeholder_error(size_t placeholders, size_t images) {
    if (placeholders == 0 && images > 1) return "multiple images need matching placeholders";
    if (placeholders > 0 && placeholders != images) return "image placeholder count does not match images";
    return nullptr;
}

// Mix vision encoder geometry into an image's content hash so prefix identity also reflects
// preprocessing/projector configuration.
inline uint64_t mix_vision_config_hash(uint64_t content_hash, int image_size, int patch_size,
                                       int merge_size, int proj_dim) {
    uint64_t x = content_hash;
    const uint64_t cfg = (static_cast<uint64_t>(static_cast<uint32_t>(image_size)) << 32) ^
                         (static_cast<uint64_t>(static_cast<uint32_t>(patch_size)) << 16) ^
                         (static_cast<uint64_t>(static_cast<uint32_t>(merge_size)) << 8) ^
                         static_cast<uint64_t>(static_cast<uint32_t>(proj_dim));
    x ^= cfg * 0x9E3779B97F4A7C15ull;
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27; x *= 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

inline std::vector<uint16_t> pack_f32_to_bf16_rne(const std::vector<float>& src) {
    std::vector<uint16_t> out(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, &src[i], sizeof(float));
        out[i] = static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
    }
    return out;
}

inline std::vector<float> unpack_bf16_to_f32(const std::vector<uint16_t>& src) {
    std::vector<float> out(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        const uint32_t bits = static_cast<uint32_t>(src[i]) << 16;
        std::memcpy(&out[i], &bits, sizeof(float));
    }
    return out;
}

// Read one immutable byte snapshot from disk so hashing and decoding observe identical bytes.
inline bool read_file_bytes(const std::string& path, std::vector<uint8_t>& out, std::string& err) {
    out.clear();
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        err = "failed to open image: " + path;
        return false;
    }
    const std::streamoff sz = f.tellg();
    if (sz < 0) {
        err = "failed to stat image: " + path;
        return false;
    }
    if (sz == 0) {
        err = "empty image file: " + path;
        return false;
    }
    if (sz > static_cast<std::streamoff>(std::numeric_limits<int>::max())) {
        err = "image file too large: " + path;
        return false;
    }
    f.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz));
    if (!f.read(reinterpret_cast<char*>(out.data()), sz)) {
        out.clear();
        err = "failed to read image: " + path;
        return false;
    }
    return true;
}

// 64-bit FNV-1a mixed with length; matches nc_bytes_hash / nc_file_hash byte-for-byte.
inline uint64_t hash_image_bytes(const uint8_t* data, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 1099511628211ull;
    }
    return h ^ (static_cast<uint64_t>(n) * 0x9E3779B97F4A7C15ull);
}

// Content-addressed synthetic prefix ID for vision token `j` of an image with 64-bit hash `h`.
// Strictly >= vocab_size (disjoint from all real token IDs in [0, vocab_size)) and < INT32_MAX,
// matching nc_image_id() so prefix matching sees exact image identity and patch position.
inline int32_t glimmer_image_prefix_id(uint64_t h, int j, int vocab_size) {
    uint64_t x = h ^ (static_cast<uint64_t>(j + 1) * 0x9E3779B97F4A7C15ull);
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27; x *= 0x94D049BB133111EBull;
    x ^= x >> 31;
    return vocab_size + static_cast<int32_t>(x & 0x3FFFFFFFull);
}

struct MultimodalSegment {
    bool is_image = false;
    int start_pos = 0;               // expanded KV position (inclusive)
    int end_pos = 0;                 // expanded KV position (exclusive)
    size_t image_idx = 0;            // index into request images when is_image == true
    std::vector<int32_t> tokens;     // text token IDs when is_image == false
};

struct MultimodalPlan {
    std::vector<MultimodalSegment> segments;
    std::vector<int32_t> expanded_ids; // text token IDs + synthetic glimmer_image_prefix_id() for image tokens
    int total_tokens = 0;
};

// Expand a multimodal request into ordered text/image KV segments plus content-addressed expanded_ids.
// Precondition: image_placeholder_error(placeholders, image_hashes.size()) == nullptr,
//               image_hashes.size() == image_token_counts.size() > 0, and every count > 0.
inline MultimodalPlan build_multimodal_plan(const std::vector<int32_t>& ids,
                                            const std::vector<uint64_t>& image_hashes,
                                            const std::vector<int>& image_token_counts,
                                            int vocab_size,
                                            int req_pos0 = 0) {
    MultimodalPlan plan;
    int64_t cur_pos = static_cast<int64_t>(req_pos0);
    size_t img_idx = 0;
    std::vector<int32_t> seg;

    auto advance_checked = [&](int64_t delta) -> int {
        if (delta < 0 || cur_pos > static_cast<int64_t>(std::numeric_limits<int>::max()) - delta) {
            throw std::overflow_error("multimodal plan position exceeds int32 range");
        }
        cur_pos += delta;
        return static_cast<int>(cur_pos);
    };

    auto flush_text = [&]() {
        if (seg.empty()) return;
        MultimodalSegment s;
        s.is_image = false;
        s.start_pos = static_cast<int>(cur_pos);
        s.end_pos = advance_checked(static_cast<int64_t>(seg.size()));
        plan.expanded_ids.insert(plan.expanded_ids.end(), seg.begin(), seg.end());
        s.tokens = std::move(seg);
        seg.clear();
        plan.segments.push_back(std::move(s));
    };

    auto emit_image = [&](size_t idx) {
        const int n_img = image_token_counts[idx];
        MultimodalSegment s;
        s.is_image = true;
        s.start_pos = static_cast<int>(cur_pos);
        s.end_pos = advance_checked(static_cast<int64_t>(n_img));
        s.image_idx = idx;
        for (int j = 0; j < n_img; ++j) {
            plan.expanded_ids.push_back(glimmer_image_prefix_id(image_hashes[idx], j, vocab_size));
        }
        plan.segments.push_back(std::move(s));
    };

    for (size_t i = 0; i < ids.size(); ++i) {
        if ((ids[i] == kGlimmerPatchId || ids[i] == kGlimmerImgId) && img_idx < image_hashes.size()) {
            if (seg.empty() || seg.back() != kGlimmerImgStartId) {
                seg.push_back(kGlimmerImgStartId);
            }
            flush_text();
            emit_image(img_idx++);
            if (i + 1 >= ids.size() || ids[i + 1] != kGlimmerImgEndId) {
                seg.push_back(kGlimmerImgEndId);
            }
        } else {
            seg.push_back(ids[i]);
        }
    }

    if (img_idx == 0 && !image_hashes.empty()) {
        // Head-fallback mode: no placeholder in prompt, prepend <|image_start|> + image + <|image_end|>.
        std::vector<int32_t> rest = std::move(seg);
        seg.clear();
        seg.push_back(kGlimmerImgStartId);
        flush_text();
        emit_image(0);
        seg.push_back(kGlimmerImgEndId);
        seg.insert(seg.end(), rest.begin(), rest.end());
    }

    flush_text();
    plan.total_tokens = static_cast<int>(plan.expanded_ids.size());
    return plan;
}

// Clamp a raw longest-common-prefix match so multimodal reuse never splits inside an image span
// and always leaves at least 1 trailing text token for generate() to compute logits on.
inline int clamp_multimodal_prefix_reuse(const MultimodalPlan& plan, int matched_tokens) {
    if (matched_tokens <= 0 || plan.total_tokens <= 1 || plan.segments.empty()) return 0;
    if (plan.segments.back().is_image) return 0;
    int reused = std::min(matched_tokens, plan.total_tokens - 1);
    for (const auto& seg : plan.segments) {
        if (seg.is_image && seg.start_pos < reused && reused < seg.end_pos) {
            reused = seg.start_pos;
            break;
        }
    }
    return std::max(0, reused);
}

// Validate a candidate reused prefix length against the live target SWA ring and DFlash-2 KV ring.
// draft_may_be_partial: missing drafter rows do not refuse the reuse.  They only cost accepted drafts, because the
// target checks every drafted token; the backend must then keep the drafter off rows below draft_floor_after_rewind().
inline int validate_prefix_reuse(int cached, int total_prompt_tokens,
                                 int target_sw_win, int target_swa_ring_cap, int64_t target_swa_oldest,
                                 bool use_dflash, int draft_sw_win, int draft_block_size,
                                 int64_t draft_kv_oldest, int64_t draft_kv_valid_from,
                                 bool draft_may_be_partial = false) {
    if (cached <= 0) return 0;
    if (target_swa_ring_cap > 0 && target_swa_oldest > 0) {
        const int64_t earliest_target = std::max<int64_t>(
            0, static_cast<int64_t>(cached) + 1 - target_sw_win);
        if (earliest_target < target_swa_oldest) return 0;
    }
    if (use_dflash && !draft_may_be_partial) {
        const int64_t earliest_df = (draft_sw_win > 0)
            ? std::max<int64_t>(
                  0, static_cast<int64_t>(total_prompt_tokens) + draft_block_size - draft_sw_win)
            : 0;
        const int64_t df_floor = std::max(draft_kv_oldest, draft_kv_valid_from);
        if (earliest_df < df_floor) return 0;
    }
    return cached;
}

// Longest-common-prefix match + optional boundary clamp + SWA/DFlash-2 ring validation.
inline int match_prefix_ids(const std::vector<int32_t>& cached_prompt,
                            const std::vector<int32_t>& expanded_ids,
                            bool can_reuse,
                            const std::function<int(int)>& clamp_fn,
                            int target_sw_win, int target_swa_ring_cap, int64_t target_swa_oldest,
                            bool use_dflash, int draft_sw_win, int draft_block_size,
                            int64_t draft_kv_oldest, int64_t draft_kv_valid_from,
                            bool draft_may_be_partial = false) {
    const int n_prompt = static_cast<int>(expanded_ids.size());
    if (!can_reuse || cached_prompt.empty() || n_prompt <= 1) return 0;
    int cached = 0;
    const int lim = std::min(n_prompt - 1, static_cast<int>(cached_prompt.size()));
    while (cached < lim &&
           cached_prompt[static_cast<size_t>(cached)] == expanded_ids[static_cast<size_t>(cached)]) {
        ++cached;
    }
    if (cached > 0 && clamp_fn) cached = clamp_fn(cached);
    return validate_prefix_reuse(
        cached, n_prompt,
        target_sw_win, target_swa_ring_cap, target_swa_oldest,
        use_dflash, draft_sw_win, draft_block_size,
        draft_kv_oldest, draft_kv_valid_from, draft_may_be_partial);
}

// Validate explicit pos0 > 0 continuation against KV corruption, initialized extent, target SWA ring,
// and (when check_draft_floor is true at generate()) DFlash-2 draft KV ring bounds.
// Uses 64-bit position arithmetic so callers never overflow pos0 + T before capacity checks.
inline const char* validate_explicit_continuation(
    int64_t pos0, int64_t total_end_pos, bool kv_corrupted, int kv_valid_end,
    int target_sw_win, int target_swa_ring_cap, int64_t target_swa_oldest,
    bool use_dflash, int draft_sw_win, int draft_block_size,
    int64_t draft_kv_oldest, int64_t draft_kv_valid_from,
    bool check_draft_floor, bool draft_may_be_partial = false) {
    if (pos0 <= 0) return nullptr;
    if (kv_corrupted) {
        return "KV cache invalidated by previous cancellation; start from pos0=0";
    }
    if (pos0 > static_cast<int64_t>(kv_valid_end)) {
        return "Explicit pos0 exceeds initialized KV extent";
    }
    if (target_swa_ring_cap > 0 && target_swa_oldest > 0) {
        const int64_t earliest_target = std::max<int64_t>(0, pos0 + 1 - target_sw_win);
        if (earliest_target < target_swa_oldest) {
            return "Explicit pos0 needs SWA keys older than the live ring";
        }
    }
    if (check_draft_floor && use_dflash && !draft_may_be_partial) {
        const int64_t earliest_df = (draft_sw_win > 0)
            ? std::max<int64_t>(0, total_end_pos + draft_block_size - draft_sw_win)
            : 0;
        const int64_t df_floor = std::max(draft_kv_oldest, draft_kv_valid_from);
        if (earliest_df < df_floor) {
            return "Explicit pos0 needs DFlash-2 draft keys older than the live ring";
        }
    }
    return nullptr;
}

// First drafter row that belongs to the prompt once `cached` tokens are kept.  Rows from `cached` on are written again,
// so the gap ends there at the latest.  Assign the result to both draft_kv_oldest and draft_kv_valid_from.
inline int64_t draft_floor_after_rewind(int cached, int64_t draft_kv_oldest, int64_t draft_kv_valid_from) {
    return std::max<int64_t>(0, std::min<int64_t>(cached, std::max(draft_kv_oldest, draft_kv_valid_from)));
}

// The RDNA4 split-key attention (glimmer_hip_decode_attn.cuh) reads blocks of 16 keys. A block may wrap around the end of a ring once, so a ring has to
// hold at least one block.
constexpr bool split_keys_fit(int rows, int max_rows, int kv_cap) {
    return rows >= 1 && rows <= max_rows && (kv_cap <= 0 || kv_cap >= 16);
}

// ---- KV retention: ring checkpoints and parked conversations in host RAM -------------------------------------------------
// Pure bookkeeping: the caller moves the bytes, everything here decides which rows may be read.

// Rows of one sliding-window KV ring.  Row p lives in slot p % cap; rows below `oldest` were overwritten or never written.
// cap <= 0: a linear cache, every row stays.
struct SwaRing {
    int window = 0;
    int cap = 0;
    int64_t oldest = 0;
};

// Can a pass that starts at `pos` read every row it needs?  (It writes row `pos` itself.)  A resume before a full window
// needs row 0, so it is refused as soon as the ring has wrapped once.
inline bool swa_can_resume(const SwaRing& r, int64_t pos) {
    if (r.cap <= 0 || r.oldest <= 0) return true;
    return std::max<int64_t>(0, pos + 1 - r.window) >= r.oldest;
}

enum class CheckpointKind : uint8_t { Spaced, PromptEnd, UserTurn, Head };

// A copy of the SWA ring (and the drafter's ring) made when tokens [0, pos) were in the caches.
// Invariant: tokens [0, pos) are the same as in the token list it belongs to, so the global layers hold rows [0, pos).
struct KvCheckpoint {
    int64_t pos = 0;
    int64_t target_oldest = 0;   // first valid target row in the copy
    int64_t draft_floor = 0;     // first valid drafter row in the copy; pos when the drafter's ring was left out
    CheckpointKind kind = CheckpointKind::Spaced;
    std::shared_ptr<void> rings; // the bytes; conversations with a common start share them
};

constexpr int kResumeCold = -2;
constexpr int kResumeLive = -1;

struct ResumePlan {
    int cached = 0;            // tokens to keep; reading starts here
    int source = kResumeCold;  // kResumeLive: the rings are usable as they are; >= 0: copy that checkpoint back first
    int64_t target_oldest = 0; // ring state to start from (after the copy)
    int64_t draft_floor = 0;
};

// Where can the prompt go on?  matched = tokens it shares with the token list, at most prompt - 1 (what match_prefix_ids
// counts before its checks).  The live rings cost no copy: a checkpoint has to save at least `min_gain` tokens more.
inline ResumePlan plan_resume(int matched, const SwaRing& live, int64_t live_draft_floor,
                              const std::vector<KvCheckpoint>& checkpoints,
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

// The token list is about to change from `matched` on.  A checkpoint that reaches further is cut back to `matched` while
// its ring still covers that window, and dropped otherwise.  Call it with the unclamped match, before the first new row
// is written.
inline void trim_checkpoints(std::vector<KvCheckpoint>& list, int64_t matched, int window, int cap) {
    std::vector<KvCheckpoint> kept;
    for (KvCheckpoint c : list) {
        if (c.pos > matched) {
            if (matched <= 0 || !swa_can_resume({window, cap, c.target_oldest}, matched)) continue;
            c.pos = matched;
            c.draft_floor = std::min(c.draft_floor, matched);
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

// Places a later prompt is likely to come back to: the end of the first message (system prompt and tools) and the start of
// the last `max_turns` user messages after it.
inline std::vector<CheckpointMark> checkpoint_marks(const std::vector<int32_t>& ids, int32_t start_id, int32_t user_id,
                                                    int32_t end_of_turn_id,
                                                    size_t max_turns = std::numeric_limits<size_t>::max()) {
    std::vector<CheckpointMark> marks;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (marks.empty()) {
            if (ids[i] == end_of_turn_id) marks.push_back({static_cast<int>(i) + 1, CheckpointKind::Head});
        } else if (ids[i] == start_id && i + 1 < ids.size() && ids[i + 1] == user_id &&
                   static_cast<int>(i) > marks.front().pos) {
            marks.push_back({static_cast<int>(i), CheckpointKind::UserTurn});
        }
    }
    if (!marks.empty() && marks.size() - 1 > max_turns)
        marks.erase(marks.begin() + 1, marks.end() - static_cast<std::ptrdiff_t>(max_turns));
    return marks;
}

// Copy the rings after the chunk [begin, end)?  The ring holds `slack` rows more than a window, at least one chunk, so a copy
// made at the end of the chunk that contains a mark still serves the mark: chunks need not be split.  For the same reason
// the copy at the end of the prompt serves the marks in its last `slack` tokens.
inline bool want_checkpoint(int begin, int end, int n_prompt, int64_t newest_pos, int min_gap,
                            const std::vector<CheckpointMark>& marks, CheckpointKind& kind, int slack = 0) {
    bool want = false;
    auto take = [&](CheckpointKind k) { kind = want ? std::max(kind, k) : k; want = true; };
    for (const CheckpointMark& m : marks) {
        const bool at_end = slack > 0 && m.pos >= n_prompt - slack;
        if (at_end ? end >= n_prompt : (m.pos > begin && m.pos <= end)) take(m.kind);
    }
    if (end >= n_prompt) take(CheckpointKind::PromptEnd);
    if (min_gap > 0 && end - std::max<int64_t>(0, newest_pos) >= min_gap) take(CheckpointKind::Spaced);
    return want;
}

// The checkpoint that is cheapest to lose: the one closest to the checkpoint below it, i.e. the fewest tokens to read again.
// The head, the last `keep_turns` user turns (an edited message comes back there) and the `keep_recent` highest positions
// stay.  -1: none.  `list` is in ascending order of pos.
inline int checkpoint_to_drop(const std::vector<KvCheckpoint>& list, int keep_recent, int keep_turns) {
    int best = -1;
    int64_t best_gap = 0;
    for (int i = static_cast<int>(list.size()) - 1; i >= 0; --i) {
        const KvCheckpoint& c = list[static_cast<size_t>(i)];
        const bool turn = c.kind == CheckpointKind::UserTurn && keep_turns-- > 0;
        if (keep_recent-- > 0 || turn || c.kind == CheckpointKind::Head) continue;
        const int64_t gap = c.pos - (i > 0 ? list[static_cast<size_t>(i - 1)].pos : 0);
        if (best < 0 || gap <= best_gap) { best = i; best_gap = gap; }
    }
    return best;
}

// A whole conversation in host RAM.
struct ParkedConversation {
    std::vector<int32_t> ids;
    int64_t target_oldest = 0;
    int64_t draft_floor = 0;
    std::vector<KvCheckpoint> checkpoints; // moved along: they are in host RAM already
    std::shared_ptr<void> rows;            // rows [0, ids.size()) of the global layers, and both rings
    size_t bytes = 0;
    uint64_t last_use = 0;
};

inline int shared_prefix(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    const size_t lim = std::min(a.size(), b.size());
    size_t n = 0;
    while (n < lim && a[n] == b[n]) ++n;
    return static_cast<int>(n);
}

// Is the live conversation worth a copy before a prompt that keeps `stays` of its `held` tokens?  The tokens after the last prompt are a reply.  A prompt
// that leaves (part of) it out - asked again, stopped, thinking removed, last message edited - does not come back to it, so then only the rows of the
// last prompt count.  Another conversation, which shares less than half of that prompt, may well be followed by the next turn of this one.
inline bool worth_parking(int held, int last_prompt, int stays, int min_loss) {
    const bool other = stays < last_prompt / 2;
    return (other ? held : std::min(held, last_prompt)) - stays >= min_loss;
}

// The parked conversation that saves at least `min_gain` tokens compared with going on from the live one; -1: none.
inline int choose_parked(const std::vector<int32_t>& prompt, int live_cached, const std::vector<ParkedConversation>& parked,
                         int window, int cap, int min_gain, const std::function<int(int)>& clamp_fn) {
    int best = -1, best_cached = live_cached + std::max(1, min_gain) - 1;
    for (size_t i = 0; i < parked.size(); ++i) {
        const int matched = std::min(shared_prefix(prompt, parked[i].ids), static_cast<int>(prompt.size()) - 1);
        const int cached = plan_resume(matched, {window, cap, parked[i].target_oldest}, parked[i].draft_floor,
                                       parked[i].checkpoints, clamp_fn, min_gain).cached;
        if (cached > best_cached) { best = static_cast<int>(i); best_cached = cached; }
    }
    return best;
}

// Parked conversations to give up, least recently used first, so that `need` more bytes fit into `budget`.  `keep` (an
// index, or -1) is about to be restored and stays.  fits == false: do not park, nothing is given up.
inline std::vector<int> parked_to_evict(const std::vector<ParkedConversation>& parked, size_t need, size_t budget, int keep,
                                        bool& fits) {
    std::vector<int> order, out;
    size_t used = 0;
    for (size_t i = 0; i < parked.size(); ++i) {
        used += parked[i].bytes;
        if (static_cast<int>(i) != keep) order.push_back(static_cast<int>(i));
    }
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return parked[static_cast<size_t>(a)].last_use < parked[static_cast<size_t>(b)].last_use;
    });
    for (size_t k = 0; k < order.size() && used + need > budget; ++k) {
        out.push_back(order[k]);
        used -= parked[static_cast<size_t>(order[k])].bytes;
    }
    fits = used + need <= budget;
    if (!fits) out.clear();
    return out;
}

} // namespace strata::glimmer
