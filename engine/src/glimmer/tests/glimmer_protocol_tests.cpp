// engine/src/glimmer/tests/glimmer_protocol_tests.cpp
// Host-runnable deterministic regression tests for Muse-Glimmer multimodal prefix caching.
// Covers all 15 prefix-reuse, invalidation, SWA, DFlash-2, cancellation, and longevity cases
// with zero GPU requirement.

#include "../glimmer_kv_keep.hpp"
#include "../glimmer_protocol.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace strata::glimmer;

struct TestFailure : std::runtime_error {
    using std::runtime_error::runtime_error;
};

#define CHECK_TRUE(cond, msg)                                                                  \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::ostringstream oss_;                                                           \
            oss_ << "FAIL [" << __FILE__ << ":" << __LINE__ << "] " << (msg);                  \
            throw TestFailure(oss_.str());                                                     \
        }                                                                                      \
    } while (0)

#define CHECK_EQ(a, b, msg)                                                                    \
    do {                                                                                       \
        const auto va_ = (a);                                                                  \
        const auto vb_ = (b);                                                                  \
        if (!(va_ == vb_)) {                                                                   \
            std::ostringstream oss_;                                                           \
            oss_ << "FAIL [" << __FILE__ << ":" << __LINE__ << "] " << (msg)                   \
                 << " (got " << va_ << ", expected " << vb_ << ")";                            \
            throw TestFailure(oss_.str());                                                     \
        }                                                                                      \
    } while (0)

struct TurnResult {
    int total_prompt_tokens = 0;
    int reused_tokens = 0;
    int fresh_text_tokens = 0;
    int fresh_image_tokens = 0;
    int images_ingested = 0;
    bool cancelled = false;
    std::vector<int32_t> final_kv_prefix; // KV contents [0..total_prompt_tokens) after prefill
};

// Faithful state-machine model of GlimmerEngine's solo KV prefix tracker + glimmer_main.cpp's
// multimodal execution path, used to verify prefix reuse and exact KV equivalence vs uncached cold runs.
struct MockGlimmerEngine {
    static constexpr int kVocab = 201088;
    int target_sw_win = 2048;
    int target_swa_ring_cap = 3072;
    bool use_dflash = true;
    int draft_sw_win = 2048;
    int draft_ring_cap = 2080;
    int draft_block_size = 16;

    std::vector<int32_t> cached_prompt;
    std::vector<int32_t> kv_cells; // exact expanded token/vision IDs currently stored in KV slots
    int64_t target_swa_oldest = 0;
    int64_t draft_kv_oldest = 0;
    int64_t draft_kv_valid_from = 0;
    bool kv_corrupted = false;

    void invalidate_cache() {
        cached_prompt.clear();
        target_swa_oldest = 0;
        draft_kv_oldest = 0;
        draft_kv_valid_from = 0;
        kv_corrupted = true;
    }

    void note_writes(int pos0, int n, bool wrote_draft_taps) {
        if (n <= 0) return;
        const int64_t end_pos = static_cast<int64_t>(pos0) + n;
        if (target_swa_ring_cap > 0 && end_pos > target_swa_ring_cap) {
            target_swa_oldest = std::max(target_swa_oldest, end_pos - target_swa_ring_cap);
        }
        if (use_dflash) {
            if (wrote_draft_taps) {
                if (draft_ring_cap > 0 && end_pos > draft_ring_cap) {
                    draft_kv_oldest = std::max(draft_kv_oldest, end_pos - draft_ring_cap);
                }
            } else {
                draft_kv_valid_from = std::max(draft_kv_valid_from, end_pos);
            }
        }
    }

    void write_kv(int pos0, const std::vector<int32_t>& vals) {
        if (pos0 == 0) {
            target_swa_oldest = 0;
            draft_kv_oldest = 0;
            draft_kv_valid_from = 0;
            kv_corrupted = false;
        }
        if (static_cast<int>(kv_cells.size()) < pos0 + static_cast<int>(vals.size())) {
            kv_cells.resize(static_cast<size_t>(pos0) + vals.size(), -1);
        }
        for (size_t i = 0; i < vals.size(); ++i) {
            kv_cells[static_cast<size_t>(pos0) + i] = vals[i];
        }
    }

    int match_cached_prefix(const std::vector<int32_t>& expanded_ids, bool reuse_prefix,
                            const std::function<int(int)>& clamp_fn = nullptr) const {
        return match_prefix_ids(
            cached_prompt, expanded_ids, !kv_corrupted && reuse_prefix, clamp_fn,
            target_sw_win, target_swa_ring_cap, target_swa_oldest,
            use_dflash, draft_sw_win, draft_block_size,
            draft_kv_oldest, draft_kv_valid_from);
    }

    // Mirrors glimmer_main.cpp + GlimmerEngine::generate for text-only and multimodal requests.
    TurnResult run_turn(const std::vector<int32_t>& req_ids,
                        const std::vector<uint64_t>& img_hashes,
                        const std::vector<int>& img_counts,
                        bool cache_prompt,
                        const std::vector<int32_t>& generated_tokens = {42, 43},
                        bool cancel_during_prefill = false,
                        bool cancel_after_first_tok = false) {
        TurnResult res;
        if (img_hashes.empty()) {
            const int reused = match_cached_prefix(req_ids, cache_prompt);
            res.total_prompt_tokens = static_cast<int>(req_ids.size());
            res.reused_tokens = reused;
            if (reused == 0) {
                target_swa_oldest = 0;
                draft_kv_oldest = 0;
                draft_kv_valid_from = 0;
                kv_corrupted = false;
            }
            if (cancel_during_prefill) {
                invalidate_cache();
                res.cancelled = true;
                return res;
            }
            const int fresh = res.total_prompt_tokens - reused;
            res.fresh_text_tokens = fresh;
            std::vector<int32_t> slice(req_ids.begin() + reused, req_ids.end());
            write_kv(reused, slice);
            const int tap_start = (use_dflash && draft_sw_win > 0)
                ? std::max(0, res.total_prompt_tokens - draft_sw_win) : 0;
            if (reused < tap_start) {
                note_writes(reused, tap_start - reused, false);
                note_writes(tap_start, res.total_prompt_tokens - tap_start, true);
            } else {
                note_writes(reused, fresh, true);
            }
            res.final_kv_prefix.assign(kv_cells.begin(), kv_cells.begin() + res.total_prompt_tokens);
            cached_prompt = req_ids;
            if (!cancel_after_first_tok && generated_tokens.size() > 1) {
                std::vector<int32_t> dec(generated_tokens.begin(), generated_tokens.end() - 1);
                write_kv(res.total_prompt_tokens, dec);
                note_writes(res.total_prompt_tokens, static_cast<int>(dec.size()), true);
                cached_prompt.insert(cached_prompt.end(), dec.begin(), dec.end());
            }
            res.cancelled = cancel_after_first_tok;
            return res;
        }

        const MultimodalPlan plan = build_multimodal_plan(req_ids, img_hashes, img_counts, kVocab, 0);
        res.total_prompt_tokens = plan.total_tokens;
        const int mm_reused = match_cached_prefix(
            plan.expanded_ids, cache_prompt,
            [&](int raw) { return clamp_multimodal_prefix_reuse(plan, raw); });
        res.reused_tokens = mm_reused;

        int prior_pp_done = mm_reused;
        const size_t last_idx = plan.segments.size() - 1;
        for (size_t s_idx = 0; s_idx < last_idx; ++s_idx) {
            const auto& seg = plan.segments[s_idx];
            if (seg.end_pos <= prior_pp_done) continue;
            if (cancel_during_prefill) {
                invalidate_cache();
                res.cancelled = true;
                return res;
            }
            cached_prompt.clear(); // prefill_tokens / ingest_embeddings clear cached_prompt
            if (!seg.is_image) {
                const int skip = std::max(0, prior_pp_done - seg.start_pos);
                const int seg_n = static_cast<int>(seg.tokens.size()) - skip;
                if (seg_n > 0) {
                    std::vector<int32_t> slice(seg.tokens.begin() + skip, seg.tokens.end());
                    write_kv(seg.start_pos + skip, slice);
                    note_writes(seg.start_pos + skip, seg_n, true);
                    res.fresh_text_tokens += seg_n;
                    prior_pp_done += seg_n;
                }
            } else {
                const int n_img = seg.end_pos - seg.start_pos;
                std::vector<int32_t> img_ids(
                    plan.expanded_ids.begin() + seg.start_pos,
                    plan.expanded_ids.begin() + seg.end_pos);
                write_kv(seg.start_pos, img_ids);
                note_writes(seg.start_pos, n_img, true);
                res.fresh_image_tokens += n_img;
                res.images_ingested += 1;
                prior_pp_done += n_img;
            }
        }

        if (cancel_during_prefill) {
            invalidate_cache();
            res.cancelled = true;
            return res;
        }

        const auto& tail = plan.segments[last_idx];
        const int tail_skip = std::max(0, prior_pp_done - tail.start_pos);
        const int tail_n = static_cast<int>(tail.tokens.size()) - tail_skip;
        const int tail_pos0 = tail.start_pos + tail_skip;
        CHECK_TRUE(tail_n >= 1, "tail segment must keep >= 1 token for generate()");
        std::vector<int32_t> tail_slice(tail.tokens.begin() + tail_skip, tail.tokens.end());
        write_kv(tail_pos0, tail_slice);
        const int tap_start = (use_dflash && draft_sw_win > 0)
            ? std::max(0, plan.total_tokens - draft_sw_win) : 0;
        if (tail_pos0 < tap_start) {
            note_writes(tail_pos0, tap_start - tail_pos0, false);
            note_writes(tap_start, plan.total_tokens - tap_start, true);
        } else {
            note_writes(tail_pos0, tail_n, true);
        }
        res.fresh_text_tokens += tail_n;
        res.final_kv_prefix.assign(kv_cells.begin(), kv_cells.begin() + plan.total_tokens);

        cached_prompt = plan.expanded_ids;
        if (!cancel_after_first_tok && generated_tokens.size() > 1) {
            std::vector<int32_t> dec(generated_tokens.begin(), generated_tokens.end() - 1);
            write_kv(plan.total_tokens, dec);
            note_writes(plan.total_tokens, static_cast<int>(dec.size()), true);
            cached_prompt.insert(cached_prompt.end(), dec.begin(), dec.end());
        }
        res.cancelled = cancel_after_first_tok;
        return res;
    }
};

static std::vector<int32_t> make_tokens(int count, int32_t start_id = 100) {
    std::vector<int32_t> out;
    out.reserve(static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) out.push_back(start_id + (i % 50000));
    return out;
}

// Verify cached execution produces the exact same KV sequence as a fresh uncached reference run.
static void assert_kv_matches_uncached_ref(const TurnResult& cached_res,
                                           const std::vector<int32_t>& req_ids,
                                           const std::vector<uint64_t>& img_hashes,
                                           const std::vector<int>& img_counts,
                                           const char* label) {
    MockGlimmerEngine ref;
    const TurnResult ref_res = ref.run_turn(req_ids, img_hashes, img_counts, /*cache_prompt=*/false);
    CHECK_EQ(ref_res.reused_tokens, 0, std::string(label) + ": uncached ref must reuse 0");
    CHECK_EQ(cached_res.total_prompt_tokens, ref_res.total_prompt_tokens,
             std::string(label) + ": total prompt tokens mismatch vs uncached ref");
    CHECK_TRUE(cached_res.final_kv_prefix == ref_res.final_kv_prefix,
               std::string(label) + ": KV state diverged from deterministic uncached reference");
}

static void test_ids_and_helpers() {
    CHECK_TRUE(image_placeholder_error(0, 0) == nullptr, "0,0 ok");
    CHECK_TRUE(image_placeholder_error(0, 1) == nullptr, "0,1 head fallback ok");
    CHECK_TRUE(image_placeholder_error(1, 1) == nullptr, "1,1 ok");
    CHECK_TRUE(image_placeholder_error(2, 2) == nullptr, "2,2 ok");
    CHECK_TRUE(image_placeholder_error(0, 2) != nullptr, "0,2 fail");
    CHECK_TRUE(image_placeholder_error(1, 2) != nullptr, "1,2 fail");

    constexpr int vocab = MockGlimmerEngine::kVocab;
    const uint64_t h1 = mix_vision_config_hash(0x214ec08cf4176983ULL, 896, 14, 2, 6656);
    const uint64_t h2 = mix_vision_config_hash(0x214ec08cf4176983ULL, 448, 14, 2, 6656);
    CHECK_TRUE(h1 != h2, "vision geometry change must alter prefix hash");
    for (int j = 0; j < 256; ++j) {
        const int32_t id = glimmer_image_prefix_id(h1, j, vocab);
        CHECK_TRUE(id >= vocab && id < std::numeric_limits<int32_t>::max(),
                   "synthetic image ID must stay strictly above vocab and below INT32_MAX");
    }
    CHECK_TRUE(glimmer_image_prefix_id(h1, 0, vocab) != glimmer_image_prefix_id(h1, 1, vocab),
               "distinct patch positions must map to distinct synthetic IDs");

    const std::vector<float> f32 = {0.0f, 1.0f, -2.5f, 3.1415926f, 65.000999f};
    const auto bf16 = pack_f32_to_bf16_rne(f32);
    CHECK_EQ(bf16.size(), f32.size(), "bf16 length");
    CHECK_EQ(bf16[1], static_cast<uint16_t>(0x3F80), "1.0f -> 0x3F80");
    // M1: canonical BF16 round-trip must be idempotent across miss & cache-hit paths
    const auto unpacked1 = unpack_bf16_to_f32(bf16);
    const auto unpacked2 = unpack_bf16_to_f32(pack_f32_to_bf16_rne(unpacked1));
    CHECK_TRUE(unpacked1 == unpacked2, "canonical BF16 unpack/repack must be bit-identical");

    // H3: uniform explicit continuation checks (corruption, extent gap, SWA floor, DFlash-2 floor)
    CHECK_TRUE(validate_explicit_continuation(0, 100, true, 0, 2048, 3072, 0, true, 2048, 16, 0, 0, true) == nullptr,
               "pos0=0 always allowed");
    CHECK_TRUE(validate_explicit_continuation(10, 50, true, 100, 2048, 3072, 0, true, 2048, 16, 0, 0, true) != nullptr,
               "corrupted KV must reject pos0>0");
    CHECK_TRUE(validate_explicit_continuation(120, 150, false, 100, 2048, 3072, 0, true, 2048, 16, 0, 0, true) != nullptr,
               "pos0 beyond kv_valid_end must be rejected");
    CHECK_TRUE(validate_explicit_continuation(2500, 2600, false, 4500, 2048, 3072, 1428, false, 2048, 16, 0, 0, true) != nullptr,
               "pos0 below target SWA ring floor must be rejected");
    CHECK_TRUE(validate_explicit_continuation(3900, 3950, false, 4500, 2048, 3072, 1428, true, 2048, 16, 2420, 0, true) != nullptr,
               "pos0 below DFlash-2 draft ring floor must be rejected at generate()");
    CHECK_TRUE(validate_explicit_continuation(3900, 3950, false, 4500, 2048, 3072, 1428, true, 2048, 16, 2420, 0, false) == nullptr,
               "prefill check_draft_floor=false permits valid target SWA continuation");
    CHECK_TRUE(validate_explicit_continuation(4400, 4500, false, 4500, 2048, 3072, 1428, true, 2048, 16, 2420, 2450, true) == nullptr,
               "valid explicit continuation within both target and draft rings must pass");

    // N1 & N2: paged slot-0 handoff invalidates extent, and paged SWA ring (batch_swa_cap=2304) enforces exact floor
    {
        const int batch_swa_cap = 2304;
        const int target_sw_win = 2048;
        // Write 4096 positions through paged slot 0 -> oldest live SWA position is 4096 - 2304 = 1792.
        const int64_t paged_oldest = 4096 - batch_swa_cap;
        CHECK_EQ(paged_oldest, 1792, "paged SWA oldest floor");
        CHECK_TRUE(validate_explicit_continuation(2000, 2001, false, 4096, target_sw_win, batch_swa_cap, paged_oldest,
                                                  false, 0, 16, 0, 0, true) != nullptr,
                   "N2: paged rewind to 2000 needs keys from 0 < 1792 and must fail");
        CHECK_TRUE(validate_explicit_continuation(3838, 3839, false, 4096, target_sw_win, batch_swa_cap, paged_oldest,
                                                  false, 0, 16, 0, 0, true) != nullptr,
                   "N2: one position below exact paged oldest boundary (earliest=1791 < 1792) must fail");
        CHECK_TRUE(validate_explicit_continuation(3839, 3840, false, 4096, target_sw_win, batch_swa_cap, paged_oldest,
                                                  false, 0, 16, 0, 0, true) == nullptr,
                   "N2: exact paged oldest boundary (earliest=1792 == 1792) must pass");
        // N1: after slot-0 batch admission invalidates solo state (kv_valid_end=0, kv_corrupted=true), pos0=8 must fail
        CHECK_TRUE(validate_explicit_continuation(8, 9, true, 0, target_sw_win, batch_swa_cap, 0,
                                                  false, 0, 16, 0, 0, false) != nullptr,
                   "N1: pos0>0 after slot-0 batch handoff must fail");
        // N6: 64-bit end calculation does not wrap on large inputs
        CHECK_TRUE(validate_explicit_continuation(1, static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 100,
                                                  false, 100, target_sw_win, 3072, 0,
                                                  true, 2048, 16, 0, 0, true) == nullptr,
                   "N6: 64-bit end arithmetic handles >INT32_MAX without signed overflow");
        bool threw_overflow = false;
        try {
            (void)build_multimodal_plan({1, kGlimmerPatchId, 2}, {0x1234ULL}, {16},
                                        MockGlimmerEngine::kVocab, std::numeric_limits<int>::max() - 1);
        } catch (const std::overflow_error&) {
            threw_overflow = true;
        }
        CHECK_TRUE(threw_overflow, "N6: build_multimodal_plan throws cleanly instead of signed overflow near INT_MAX");
    }

    // H1: single immutable byte snapshot helper read_file_bytes + hash_image_bytes
    {
        const std::string tmp_path = "/tmp/glimmer_proto_h1_test.bin";
        {
            std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
            out.write("IMG_A_BYTES_12345", 17);
        }
        std::vector<uint8_t> snap_a;
        std::string err;
        CHECK_TRUE(read_file_bytes(tmp_path, snap_a, err), "read_file_bytes A");
        const uint64_t ha = hash_image_bytes(snap_a.data(), snap_a.size());
        // Overwrite file on disk after snapshot: snapshot hash & bytes remain immutable
        {
            std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
            out.write("IMG_B_BYTES_99999", 17);
        }
        std::vector<uint8_t> snap_b;
        CHECK_TRUE(read_file_bytes(tmp_path, snap_b, err), "read_file_bytes B");
        const uint64_t hb = hash_image_bytes(snap_b.data(), snap_b.size());
        CHECK_TRUE(ha != hb, "distinct equal-length image files must hash distinctly");
        CHECK_EQ(hash_image_bytes(snap_a.data(), snap_a.size()), ha, "immutable snapshot A unchanged after disk swap");
        std::remove(tmp_path.c_str());
    }
    std::printf("[PASS] test_ids_and_helpers (incl. H1 snapshot, H3 continuation, M1 canonical BF16)\n");
}

static void test_matrix_15_cases() {
    const uint64_t imgA = mix_vision_config_hash(0x1111111111111111ULL, 896, 14, 2, 6656);
    const uint64_t imgB = mix_vision_config_hash(0x2222222222222222ULL, 896, 14, 2, 6656);
    const uint64_t imgA_alt_cfg = mix_vision_config_hash(0x1111111111111111ULL, 672, 14, 2, 6656);

    // Case 1: Text-only append
    {
        MockGlimmerEngine eng;
        auto t1 = make_tokens(200, 100);
        auto r1 = eng.run_turn(t1, {}, {}, true, {901, 902});
        CHECK_EQ(r1.reused_tokens, 0, "case1 cold");
        auto t2 = t1;
        t2.push_back(901);
        t2.push_back(902);
        auto extra = make_tokens(30, 5000);
        t2.insert(t2.end(), extra.begin(), extra.end());
        auto r2 = eng.run_turn(t2, {}, {}, true);
        CHECK_EQ(r2.reused_tokens, 201, "case1 text-only append reuse");
        assert_kv_matches_uncached_ref(r2, t2, {}, {}, "case1");
        std::printf("[PASS] Case 01: text-only append (reused=%d/%d)\n", r2.reused_tokens, r2.total_prompt_tokens);
    }

    // Case 2 & 3: Identical historical image + Identical image with appended text
    {
        MockGlimmerEngine eng;
        auto p1 = make_tokens(120, 10);
        p1.push_back(kGlimmerImgStartId);
        p1.push_back(kGlimmerPatchId);
        p1.push_back(kGlimmerImgEndId);
        auto tail1 = make_tokens(80, 1000);
        p1.insert(p1.end(), tail1.begin(), tail1.end());

        auto r1 = eng.run_turn(p1, {imgA}, {144}, true, {700, 701, 702});
        CHECK_EQ(r1.reused_tokens, 0, "case2 cold");
        CHECK_EQ(r1.images_ingested, 1, "case2 cold ingests image");
        CHECK_EQ(r1.total_prompt_tokens, 120 + 1 + 144 + 1 + 80, "case2 expanded total");

        // Case 2: exact repeat of identical multimodal prompt
        auto r2 = eng.run_turn(p1, {imgA}, {144}, true, {700, 701, 702});
        CHECK_EQ(r2.reused_tokens, r1.total_prompt_tokens - 1, "case2 identical image reuses N-1");
        CHECK_EQ(r2.images_ingested, 0, "case2 skips cached image");
        assert_kv_matches_uncached_ref(r2, p1, {imgA}, {144}, "case2");

        // Case 3: append generated reply + new user turn
        auto p3 = p1;
        p3.push_back(700);
        p3.push_back(701);
        p3.push_back(702);
        auto follow = make_tokens(40, 2000);
        p3.insert(p3.end(), follow.begin(), follow.end());
        auto r3 = eng.run_turn(p3, {imgA}, {144}, true);
        CHECK_EQ(r3.reused_tokens, r1.total_prompt_tokens + 2, "case3 reuses image + prior text + gen[:-1]");
        CHECK_EQ(r3.images_ingested, 0, "case3 skips cached image");
        CHECK_EQ(r3.fresh_text_tokens, 41, "case3 processes only fresh tail");
        assert_kv_matches_uncached_ref(r3, p3, {imgA}, {144}, "case3");
        std::printf("[PASS] Case 02/03: identical image + appended text (reused=%d/%d)\n",
                    r3.reused_tokens, r3.total_prompt_tokens);
    }

    // Case 4: Changed image (content change + vision config change)
    {
        MockGlimmerEngine eng;
        auto p = make_tokens(100, 10);
        p.push_back(kGlimmerImgStartId);
        p.push_back(kGlimmerPatchId);
        p.push_back(kGlimmerImgEndId);
        auto tail = make_tokens(50, 1000);
        p.insert(p.end(), tail.begin(), tail.end());

        eng.run_turn(p, {imgA}, {144}, true);
        auto r_changed = eng.run_turn(p, {imgB}, {144}, true);
        CHECK_EQ(r_changed.reused_tokens, 101, "case4 invalidates at changed image start_pos (keeps text before)");
        CHECK_EQ(r_changed.images_ingested, 1, "case4 re-ingests changed image");
        assert_kv_matches_uncached_ref(r_changed, p, {imgB}, {144}, "case4-content");

        eng.run_turn(p, {imgA}, {144}, true);
        auto r_cfg = eng.run_turn(p, {imgA_alt_cfg}, {144}, true);
        CHECK_EQ(r_cfg.reused_tokens, 101, "case4 vision config change invalidates at image start_pos");
        assert_kv_matches_uncached_ref(r_cfg, p, {imgA_alt_cfg}, {144}, "case4-cfg");
        std::printf("[PASS] Case 04: changed image / vision config invalidation (reused=%d)\n",
                    r_changed.reused_tokens);
    }

    // Case 5: Added second image
    {
        MockGlimmerEngine eng;
        auto p1 = make_tokens(100, 10);
        p1.push_back(kGlimmerImgStartId);
        p1.push_back(kGlimmerPatchId);
        p1.push_back(kGlimmerImgEndId);
        auto mid = make_tokens(60, 500);
        p1.insert(p1.end(), mid.begin(), mid.end());
        auto r1 = eng.run_turn(p1, {imgA}, {144}, true, {800, 801});

        auto p2 = p1;
        p2.push_back(800);
        p2.push_back(801);
        p2.push_back(kGlimmerImgStartId);
        p2.push_back(kGlimmerPatchId);
        p2.push_back(kGlimmerImgEndId);
        auto tail2 = make_tokens(30, 900);
        p2.insert(p2.end(), tail2.begin(), tail2.end());
        auto r2 = eng.run_turn(p2, {imgA, imgB}, {144, 196}, true);
        CHECK_EQ(r2.reused_tokens, r1.total_prompt_tokens + 1, "case5 preserves full prefix including imgA");
        CHECK_EQ(r2.images_ingested, 1, "case5 ingests only imgB");
        CHECK_EQ(r2.fresh_image_tokens, 196, "case5 fresh image tokens == imgB");
        assert_kv_matches_uncached_ref(r2, p2, {imgA, imgB}, {144, 196}, "case5");
        std::printf("[PASS] Case 05: added second image (reused=%d/%d, ingested=%d)\n",
                    r2.reused_tokens, r2.total_prompt_tokens, r2.images_ingested);
    }

    // Case 6: Removed image (multimodal -> text-only)
    {
        MockGlimmerEngine eng;
        auto p1 = make_tokens(80, 10);
        p1.push_back(kGlimmerImgStartId);
        p1.push_back(kGlimmerPatchId);
        p1.push_back(kGlimmerImgEndId);
        auto tail = make_tokens(40, 500);
        p1.insert(p1.end(), tail.begin(), tail.end());
        eng.run_turn(p1, {imgA}, {144}, true);

        auto p_text = make_tokens(80, 10);
        p_text.insert(p_text.end(), tail.begin(), tail.end());
        auto r2 = eng.run_turn(p_text, {}, {}, true);
        CHECK_EQ(r2.reused_tokens, 80, "case6 removed image invalidates at image boundary");
        assert_kv_matches_uncached_ref(r2, p_text, {}, {}, "case6");
        std::printf("[PASS] Case 06: removed image (reused=%d/%d)\n", r2.reused_tokens, r2.total_prompt_tokens);
    }

    // Case 7: Reordered images ([imgA, imgB] -> [imgB, imgA])
    {
        MockGlimmerEngine eng;
        auto p = make_tokens(50, 10);
        p.push_back(kGlimmerImgStartId); p.push_back(kGlimmerPatchId); p.push_back(kGlimmerImgEndId);
        auto mid = make_tokens(20, 300);
        p.insert(p.end(), mid.begin(), mid.end());
        p.push_back(kGlimmerImgStartId); p.push_back(kGlimmerPatchId); p.push_back(kGlimmerImgEndId);
        auto tail = make_tokens(20, 600);
        p.insert(p.end(), tail.begin(), tail.end());

        eng.run_turn(p, {imgA, imgB}, {144, 144}, true);
        auto r2 = eng.run_turn(p, {imgB, imgA}, {144, 144}, true);
        CHECK_EQ(r2.reused_tokens, 51, "case7 reordered images invalidated at first image");
        CHECK_EQ(r2.images_ingested, 2, "case7 re-ingests both reordered images");
        assert_kv_matches_uncached_ref(r2, p, {imgB, imgA}, {144, 144}, "case7");
        std::printf("[PASS] Case 07: reordered images (reused=%d, ingested=%d)\n",
                    r2.reused_tokens, r2.images_ingested);
    }

    // Case 8: Modified earlier text before image
    {
        MockGlimmerEngine eng;
        auto p1 = make_tokens(100, 10);
        p1.push_back(kGlimmerImgStartId); p1.push_back(kGlimmerPatchId); p1.push_back(kGlimmerImgEndId);
        auto tail = make_tokens(40, 500);
        p1.insert(p1.end(), tail.begin(), tail.end());
        eng.run_turn(p1, {imgA}, {144}, true);

        auto p2 = p1;
        p2[37] = 99999; // edit before image
        auto r2 = eng.run_turn(p2, {imgA}, {144}, true);
        CHECK_EQ(r2.reused_tokens, 37, "case8 invalidates at exact edited text token");
        CHECK_EQ(r2.images_ingested, 1, "case8 re-ingests image after edited text");
        assert_kv_matches_uncached_ref(r2, p2, {imgA}, {144}, "case8");
        std::printf("[PASS] Case 08: modified earlier text (reused=%d)\n", r2.reused_tokens);
    }

    // Case 9: Independent conversations (zero cross-session contamination)
    {
        MockGlimmerEngine eng;
        auto convA = make_tokens(90, 100);
        convA.push_back(kGlimmerImgStartId); convA.push_back(kGlimmerPatchId); convA.push_back(kGlimmerImgEndId);
        auto tA = make_tokens(30, 500);
        convA.insert(convA.end(), tA.begin(), tA.end());
        eng.run_turn(convA, {imgA}, {144}, true);

        auto convB = make_tokens(70, 8000);
        convB.push_back(kGlimmerImgStartId); convB.push_back(kGlimmerPatchId); convB.push_back(kGlimmerImgEndId);
        auto tB = make_tokens(25, 9000);
        convB.insert(convB.end(), tB.begin(), tB.end());
        auto rB = eng.run_turn(convB, {imgB}, {144}, true);
        CHECK_EQ(rB.reused_tokens, 0, "case9 independent conversation reuses 0");
        assert_kv_matches_uncached_ref(rB, convB, {imgB}, {144}, "case9");
        std::printf("[PASS] Case 09: independent conversations (reused=%d)\n", rB.reused_tokens);
    }

    // Case 10: Request cancellation (mid-prefill invalidates; mid-decode preserves valid prefix)
    {
        MockGlimmerEngine eng;
        auto p1 = make_tokens(80, 10);
        p1.push_back(kGlimmerImgStartId); p1.push_back(kGlimmerPatchId); p1.push_back(kGlimmerImgEndId);
        auto tail = make_tokens(40, 500);
        p1.insert(p1.end(), tail.begin(), tail.end());
        eng.run_turn(p1, {imgA}, {144}, true);

        // Cancel during prefill of follow-up
        auto p2 = p1;
        p2.push_back(555);
        auto rc = eng.run_turn(p2, {imgA}, {144}, true, {700}, /*cancel_during_prefill=*/true);
        CHECK_TRUE(rc.cancelled && eng.kv_corrupted, "case10 mid-prefill cancel marks kv_corrupted");

        // Subsequent request must recover cleanly with 0 reuse
        auto r_rec = eng.run_turn(p2, {imgA}, {144}, true, {700, 701});
        CHECK_EQ(r_rec.reused_tokens, 0, "case10 post-cancel request starts cold");
        CHECK_TRUE(!eng.kv_corrupted, "case10 kv_corrupted cleared after cold start");
        assert_kv_matches_uncached_ref(r_rec, p2, {imgA}, {144}, "case10-recover");

        // Cancel after first token emitted -> valid prompt prefix preserved
        auto p3 = p2;
        p3.push_back(700);
        p3.push_back(701);
        auto rc2 = eng.run_turn(p3, {imgA}, {144}, true, {800}, false, /*cancel_after_first_tok=*/true);
        CHECK_TRUE(rc2.cancelled && !eng.kv_corrupted, "case10 mid-decode cancel keeps valid KV");
        auto p4 = p3;
        p4.push_back(800);
        auto r4 = eng.run_turn(p4, {imgA}, {144}, true);
        CHECK_EQ(r4.reused_tokens, r_rec.total_prompt_tokens + 2, "case10 follow-up after mid-decode cancel reuses");
        assert_kv_matches_uncached_ref(r4, p4, {imgA}, {144}, "case10-after-decode-cancel");
        std::printf("[PASS] Case 10: request cancellation (prefill invalidate + decode preserve)\n");
    }

    // Case 11, 12, 13: SWA boundary, DFlash-2 enabled, DFlash-2 disabled
    {
        // Build a long multimodal conversation past SWA ring cap (3072) and draft ring cap (2080)
        MockGlimmerEngine eng_df;
        eng_df.use_dflash = true;
        auto p_long = make_tokens(200, 10);
        p_long.push_back(kGlimmerImgStartId); p_long.push_back(kGlimmerPatchId); p_long.push_back(kGlimmerImgEndId);
        auto body = make_tokens(4000, 1000);
        p_long.insert(p_long.end(), body.begin(), body.end());
        auto r1 = eng_df.run_turn(p_long, {imgA}, {144}, true, {900, 901});
        // Total ~4346 -> target_swa_oldest = 4347 - 3072 = 1275, draft_kv_oldest = 4347 - 2080 = 2267
        CHECK_TRUE(eng_df.target_swa_oldest > 0 && eng_df.draft_kv_oldest > 0, "ring wrapped");

        // Case 12: DFlash-2 enabled + append-only follow-up past SWA ring -> full reuse!
        auto p_app = p_long;
        p_app.push_back(900);
        p_app.push_back(901);
        auto extra = make_tokens(40, 7000);
        p_app.insert(p_app.end(), extra.begin(), extra.end());
        auto r_app = eng_df.run_turn(p_app, {imgA}, {144}, true);
        CHECK_EQ(r_app.reused_tokens, r1.total_prompt_tokens + 1, "case12 DFlash-2 append reuses past SWA wrap");
        CHECK_EQ(r_app.images_ingested, 0, "case12 skips image");
        assert_kv_matches_uncached_ref(r_app, p_app, {imgA}, {144}, "case12");

        // Case 11: Deep rewind past target SWA ring floor -> rejected safely (reused == 0)
        auto p_deep_rewind = make_tokens(200, 10);
        p_deep_rewind.push_back(kGlimmerImgStartId); p_deep_rewind.push_back(kGlimmerPatchId); p_deep_rewind.push_back(kGlimmerImgEndId);
        auto body_short = make_tokens(2500, 1000); // matches ~2846 -> earliest_target = 2847-2048=799 < target_swa_oldest (~1315)
        body_short.push_back(88888);
        p_deep_rewind.insert(p_deep_rewind.end(), body_short.begin(), body_short.end());
        auto r_swa_rej = eng_df.run_turn(p_deep_rewind, {imgA}, {144}, true);
        CHECK_EQ(r_swa_rej.reused_tokens, 0, "case11 SWA ring eviction rejects stale rewind");
        assert_kv_matches_uncached_ref(r_swa_rej, p_deep_rewind, {imgA}, {144}, "case11");

        // Case 12 vs 13: Rewind that fits inside target SWA slack (1024) but falls below DFlash-2 ring slack (32)
        MockGlimmerEngine eng_with_df, eng_no_df;
        eng_with_df.use_dflash = true;
        eng_no_df.use_dflash = false;
        eng_with_df.run_turn(p_long, {imgA}, {144}, true, {900, 901});
        eng_no_df.run_turn(p_long, {imgA}, {144}, true, {900, 901});
        // Diverge 400 tokens before end: target SWA slack (1024) allows it, DFlash-2 slack (32) rejects it
        auto p_mid_rewind = make_tokens(200, 10);
        p_mid_rewind.push_back(kGlimmerImgStartId); p_mid_rewind.push_back(kGlimmerPatchId); p_mid_rewind.push_back(kGlimmerImgEndId);
        auto body_3600 = make_tokens(3600, 1000);
        body_3600.push_back(77777);
        p_mid_rewind.insert(p_mid_rewind.end(), body_3600.begin(), body_3600.end());
        auto r_df_rej = eng_with_df.run_turn(p_mid_rewind, {imgA}, {144}, true);
        auto r_nodf_ok = eng_no_df.run_turn(p_mid_rewind, {imgA}, {144}, true);
        CHECK_EQ(r_df_rej.reused_tokens, 0, "case12 DFlash-2 rejects rewind below draft ring floor");
        CHECK_TRUE(r_nodf_ok.reused_tokens > 3900, "case13 DFlash-2 disabled allows rewind within target SWA slack");
        assert_kv_matches_uncached_ref(r_df_rej, p_mid_rewind, {imgA}, {144}, "case12-rewind");
        assert_kv_matches_uncached_ref(r_nodf_ok, p_mid_rewind, {imgA}, {144}, "case13-rewind");
        std::printf("[PASS] Case 11/12/13: SWA boundary + DFlash-2 enabled/disabled (df=%d, nodf=%d)\n",
                    r_df_rej.reused_tokens, r_nodf_ok.reused_tokens);
    }

    // Case 14: Cache disabled (cache_prompt=false)
    {
        MockGlimmerEngine eng;
        auto p = make_tokens(100, 10);
        p.push_back(kGlimmerImgStartId); p.push_back(kGlimmerPatchId); p.push_back(kGlimmerImgEndId);
        auto tail = make_tokens(40, 500);
        p.insert(p.end(), tail.begin(), tail.end());
        eng.run_turn(p, {imgA}, {144}, true);
        auto r_nocache = eng.run_turn(p, {imgA}, {144}, /*cache_prompt=*/false);
        CHECK_EQ(r_nocache.reused_tokens, 0, "case14 cache_prompt=false reuses 0");
        CHECK_EQ(r_nocache.images_ingested, 1, "case14 cold re-ingests image");
        assert_kv_matches_uncached_ref(r_nocache, p, {imgA}, {144}, "case14");
        std::printf("[PASS] Case 14: cache disabled reference behavior\n");
    }

    // Case 15: Long-running session (500 turns, no progressive leak, >98% reuse on long turns)
    {
        MockGlimmerEngine eng;
        auto prompt = make_tokens(200, 10);
        prompt.push_back(kGlimmerImgStartId); prompt.push_back(kGlimmerPatchId); prompt.push_back(kGlimmerImgEndId);
        auto init_tail = make_tokens(100, 500);
        prompt.insert(prompt.end(), init_tail.begin(), init_tail.end());
        auto r0 = eng.run_turn(prompt, {imgA}, {144}, true, {600, 601});
        CHECK_EQ(r0.reused_tokens, 0, "case15 turn 0 cold");
        int last_reused = 0;
        int last_total = 0;
        for (int turn = 1; turn <= 500; ++turn) {
            prompt.push_back(600);
            prompt.push_back(601);
            for (int k = 0; k < 20; ++k) prompt.push_back(10000 + ((turn * 31 + k) % 40000));
            auto rt = eng.run_turn(prompt, {imgA}, {144}, true, {600, 601});
            CHECK_TRUE(rt.reused_tokens > 0, "case15 every follow-up turn reuses prefix");
            CHECK_EQ(rt.images_ingested, 0, "case15 image never re-ingested on append-only turns");
            CHECK_EQ(static_cast<int>(eng.cached_prompt.size()), rt.total_prompt_tokens + 1,
                     "case15 cached_prompt size bounded exactly to live KV extent");
            last_reused = rt.reused_tokens;
            last_total = rt.total_prompt_tokens;
        }
        const double reuse_pct = 100.0 * static_cast<double>(last_reused) / static_cast<double>(last_total);
        CHECK_TRUE(reuse_pct > 99.0, "case15 final reuse > 99%");
        assert_kv_matches_uncached_ref(
            eng.run_turn(prompt, {imgA}, {144}, true, {600, 601}), prompt, {imgA}, {144}, "case15-final");
        std::printf("[PASS] Case 15: 500-turn long-running session (final reuse=%d/%d = %.2f%%)\n",
                    last_reused, last_total, reuse_pct);
    }

    // Bonus: head-fallback mode (0 placeholders + 1 image) and partial-image clamp
    {
        MockGlimmerEngine eng;
        auto p = make_tokens(60, 10);
        auto r1 = eng.run_turn(p, {imgA}, {144}, true, {700, 701});
        auto p2 = p;
        p2.push_back(700); p2.push_back(701); p2.push_back(702);
        auto r2 = eng.run_turn(p2, {imgA}, {144}, true);
        CHECK_EQ(r2.reused_tokens, r1.total_prompt_tokens + 1, "head-fallback append reuse");
        CHECK_EQ(r2.images_ingested, 0, "head-fallback skips image");
        assert_kv_matches_uncached_ref(r2, p2, {imgA}, {144}, "head-fallback");

        // Verify clamp never splits inside an image span
        const MultimodalPlan plan = build_multimodal_plan(p, {imgA}, {144}, MockGlimmerEngine::kVocab, 0);
        CHECK_EQ(clamp_multimodal_prefix_reuse(plan, 50), 1, "mid-image clamp rounds down to image start_pos");
        CHECK_EQ(clamp_multimodal_prefix_reuse(plan, 145), 145, "exact image end_pos allowed");
        std::printf("[PASS] Bonus: head-fallback + mid-image boundary clamp\n");
    }
}

// A rewind that only the drafter's ring cannot serve.  Numbers are the 9070 XT build's: window 2048, chunk 1024, ring 3072;
// drafter window 2048, block 16, ring 2080.
static void test_short_draft_ring() {
    const int win = 2048, cap = 3072;
    // Case 16: missing drafter rows do not refuse a reuse (opt-in), the target's own limit stays
    {
        // a background summary: the main loop held 78,041 tokens, the summary shares 77,225 of them and ends at 77,792
        const auto held = make_tokens(78041);
        auto next = std::vector<int32_t>(held.begin(), held.begin() + 77225);
        const auto question = make_tokens(567, 60000);
        next.insert(next.end(), question.begin(), question.end());
        const int64_t swa_oldest = 78041 + 15 - cap, draft_oldest = 78041 + 16 - 2080;
        auto match = [&](const std::vector<int32_t>& ids, bool dflash, bool partial) {
            return match_prefix_ids(held, ids, true, nullptr, win, cap, swa_oldest, dflash, 2048, 16, draft_oldest, 0, partial);
        };
        CHECK_EQ(match(next, true, false), 0, "case16 default: a short drafter ring refuses the reuse");
        CHECK_EQ(match(next, true, true), 77225, "case16 opt-in: the target's cache is kept");
        CHECK_EQ(match(next, false, false), 77225, "case16 without a drafter the flag changes nothing");
        CHECK_EQ(match(next, false, true), 77225, "case16 without a drafter the flag changes nothing");
        auto far = std::vector<int32_t>(held.begin(), held.begin() + 77000);
        far.push_back(60000);
        CHECK_EQ(match(far, true, true), 0, "case16 the target's ring still refuses a rewind of 1,041 tokens");
        CHECK_TRUE(validate_explicit_continuation(77225, 77792, false, 78041, win, cap, swa_oldest, true, 2048, 16,
                                                  draft_oldest, 0, true) != nullptr, "case16 explicit pos0, default");
        CHECK_TRUE(validate_explicit_continuation(77225, 77792, false, 78041, win, cap, swa_oldest, true, 2048, 16,
                                                  draft_oldest, 0, true, true) == nullptr, "case16 explicit pos0, opt-in");
        CHECK_TRUE(validate_explicit_continuation(77000, 77001, false, 78041, win, cap, swa_oldest, true, 2048, 16,
                                                  draft_oldest, 0, true, true) != nullptr, "case16 explicit pos0 below the target's ring");
        CHECK_TRUE(validate_explicit_continuation(77225, 77792, true, 78041, win, cap, swa_oldest, true, 2048, 16,
                                                  draft_oldest, 0, true, true) != nullptr, "case16 explicit pos0 on an invalidated cache");
        // the drafter then reads from the first row that is still the prompt's, never from beyond the kept part
        CHECK_EQ(draft_floor_after_rewind(77225, draft_oldest, 0), draft_oldest, "case16 floor = oldest live row");
        CHECK_EQ(draft_floor_after_rewind(77225, draft_oldest, 76500), 76500, "case16 floor = first row with taps");
        CHECK_EQ(draft_floor_after_rewind(500, draft_oldest, 0), 500, "case16 floor never above the kept part");
        CHECK_EQ(draft_floor_after_rewind(0, draft_oldest, 0), 0, "case16 cold start");
        CHECK_EQ(draft_floor_after_rewind(500, 0, 0), 0, "case16 nothing lost");
        std::printf("[PASS] Case 16: short drafter ring keeps the target's cache\n");
    }
}

// Ring checkpoints and parked conversations, same numbers.
static KvCheckpoint checkpoint(int64_t pos, CheckpointKind kind = CheckpointKind::PromptEnd, bool with_draft = true) {
    KvCheckpoint c;
    c.pos = pos;
    c.target_oldest = std::max<int64_t>(0, pos - 3072);
    c.draft_floor = with_draft ? std::max<int64_t>(0, pos - 2080) : pos;
    c.kind = kind;
    c.rings = std::make_shared<int>(static_cast<int>(pos));
    return c;
}

static void test_kv_retention() {
    const int win = 2048, cap = 3072;

    // Case 17: ring arithmetic - never wrapped, wrapped by one row, exact limit, prefix shorter than the window, linear cache
    {
        CHECK_TRUE(swa_can_resume({win, cap, 0}, 1), "case17 a ring that never wrapped serves every position");
        CHECK_TRUE(!swa_can_resume({win, cap, 1}, 1), "case17 one lost row: a short prefix needs row 0");
        CHECK_TRUE(!swa_can_resume({win, cap, 1}, 2047), "case17 position 2047 still needs row 0");
        CHECK_TRUE(swa_can_resume({win, cap, 1}, 2048), "case17 position 2048 needs rows from 1 on");
        const int64_t end = 50000, oldest = end - cap;
        CHECK_TRUE(swa_can_resume({win, cap, oldest}, end - 1025), "case17 exact limit: one chunk and one token back");
        CHECK_TRUE(!swa_can_resume({win, cap, oldest}, end - 1026), "case17 one row beyond the limit");
        CHECK_TRUE(swa_can_resume({win, 0, 999999}, 5), "case17 a linear cache has no limit");
        // the same rule as the check in use today
        for (int64_t pos = end - 1030; pos <= end; ++pos)
            CHECK_EQ(swa_can_resume({win, cap, oldest}, pos),
                     validate_prefix_reuse(static_cast<int>(pos), 60000, win, cap, oldest, false, 0, 16, 0, 0) == pos,
                     "case17 agrees with validate_prefix_reuse");
        std::printf("[PASS] Case 17: ring limits\n");
    }

    // Case 18: choosing where to go on
    {
        const SwaRing live{win, cap, 83400 - cap}; // the live list ends at about 83,400
        std::vector<KvCheckpoint> cps = {checkpoint(8503, CheckpointKind::Head, false), checkpoint(60716, CheckpointKind::UserTurn, false),
                                         checkpoint(77226)};
        ResumePlan r = plan_resume(83000, live, 81400, cps, nullptr);
        CHECK_EQ(r.source, kResumeLive, "case18 short rewind: live rings");
        CHECK_EQ(r.cached, 83000, "case18 short rewind keeps everything shared");
        CHECK_EQ(r.draft_floor, 81400, "case18 the drafter's floor stays");
        r = plan_resume(77225, live, 81400, cps, nullptr);
        CHECK_EQ(r.source, 2, "case18 rewind beyond the ring: the prompt-end copy");
        CHECK_EQ(r.cached, 77225, "case18 a copy also serves positions before its own");
        CHECK_EQ(r.target_oldest, 77226 - 3072, "case18 ring state comes from the copy");
        CHECK_EQ(r.draft_floor, 77226 - 2080, "case18 drafter state comes from the copy");
        r = plan_resume(76201, live, 81400, cps, nullptr);
        CHECK_EQ(r.cached, 76201, "case18 last position the copy serves");
        r = plan_resume(76200, live, 81400, cps, nullptr);
        CHECK_EQ(r.cached, 60716, "case18 one further back: the copy below");
        CHECK_EQ(r.draft_floor, 60716, "case18 that copy holds no drafter rows");
        r = plan_resume(5000, live, 81400, cps, nullptr);
        CHECK_EQ(r.source, kResumeCold, "case18 below every copy: start over");
        CHECK_EQ(r.cached, 0, "case18 cold start keeps nothing");
        CHECK_EQ(plan_resume(0, live, 0, cps, nullptr).source, kResumeCold, "case18 nothing shared");
        CHECK_EQ(plan_resume(83400, live, 81400, {checkpoint(83400)}, nullptr).source, kResumeLive, "case18 the live rings win a tie");
        {
            KvCheckpoint without = checkpoint(6217, CheckpointKind::UserTurn, false), with = checkpoint(6218);
            const SwaRing far{live.window, live.cap, 6218 + 1200 - live.cap};
            CHECK_EQ(plan_resume(6217, far, 0, {without, with}, nullptr).source, 1, "case18 a tie between two copies: the one with the drafter's rows");
            CHECK_EQ(plan_resume(6217, far, 0, {with, without}, nullptr).source, 0, "case18 in either order");
        }
        CHECK_EQ(plan_resume(255, live, 0, {checkpoint(1024)}, nullptr, 256).cached, 0, "case18 a copy that saves too little is not worth loading");
        CHECK_EQ(plan_resume(256, live, 0, {checkpoint(1024)}, nullptr, 256).cached, 256, "case18 a copy that saves enough");
        CHECK_EQ(plan_resume(5300, live, 0, {checkpoint(5000), checkpoint(5300)}, nullptr, 256).cached, 5300,
                 "case18 the best of two copies, however close they are");
        std::printf("[PASS] Case 18: resume planning\n");
    }

    // Case 19: an image span moves the resume point back, and the ring is checked after that
    {
        const uint64_t img = 0x214ec08cf4176983ULL;
        auto ids = make_tokens(10000);
        ids.push_back(kGlimmerImgStartId); ids.push_back(kGlimmerPatchId); ids.push_back(kGlimmerImgEndId);
        const auto tail = make_tokens(300, 60000);
        ids.insert(ids.end(), tail.begin(), tail.end());
        const MultimodalPlan plan = build_multimodal_plan(ids, {img}, {900}, MockGlimmerEngine::kVocab, 0);
        auto clamp = [&](int m) { return clamp_multimodal_prefix_reuse(plan, m); };
        const int first = 10001;                                       // the image's first row
        const SwaRing live{win, cap, 10800 + 1025 - cap};              // serves 10,800 and later
        ResumePlan r = plan_resume(10850, live, 0, {}, clamp);
        CHECK_EQ(r.cached, 0, "case19 the clamped position is no longer in the live ring");
        r = plan_resume(10850, live, 0, {checkpoint(9216, CheckpointKind::PromptEnd, false), checkpoint(10240, CheckpointKind::PromptEnd, false)}, clamp);
        CHECK_EQ(r.source, 1, "case19 a copy made inside the image");
        CHECK_EQ(r.cached, first, "case19 serves the image's first row");
        CHECK_EQ(r.draft_floor, first, "case19 the floor follows the clamp");
        r = plan_resume(10850, live, 0, {checkpoint(9216, CheckpointKind::PromptEnd, false)}, clamp);
        CHECK_EQ(r.cached, 9216, "case19 a copy before the image is used as it is");
        std::printf("[PASS] Case 19: multimodal clamp before the ring check\n");
    }

    // Case 20: copies follow the token list
    {
        std::vector<KvCheckpoint> cps = {checkpoint(8503, CheckpointKind::Head), checkpoint(60716, CheckpointKind::UserTurn), checkpoint(77226)};
        const std::shared_ptr<void> last = cps[2].rings;
        trim_checkpoints(cps, 80000, win, cap);
        CHECK_EQ(cps.size(), size_t(3), "case20 an append drops nothing");
        trim_checkpoints(cps, 76900, win, cap);
        CHECK_EQ(cps.size(), size_t(3), "case20 cut back");
        CHECK_EQ(cps[2].pos, 76900, "case20 the copy now ends where the lists part");
        CHECK_EQ(plan_resume(77000, {win, cap, 90000 - cap}, 0, cps, nullptr).cached, 76900, "case20 and serves no row of the old branch");
        trim_checkpoints(cps, 70000, win, cap);
        CHECK_EQ(cps.size(), size_t(2), "case20 a copy older than its own ring allows is dropped");
        CHECK_EQ(last.use_count(), 1L, "case20 its memory is free");
        trim_checkpoints(cps, 0, win, cap);
        CHECK_TRUE(cps.empty(), "case20 nothing shared: nothing kept");
        cps = {checkpoint(5000), checkpoint(5001)};
        trim_checkpoints(cps, 4999, win, cap);
        CHECK_EQ(cps.size(), size_t(1), "case20 two copies of one place become one");
        CHECK_EQ(cps[0].target_oldest, 5000 - 3072, "case20 the one that reaches further back stays");
        cps = {checkpoint(5000, CheckpointKind::PromptEnd, false), checkpoint(5001, CheckpointKind::Head, false)};
        trim_checkpoints(cps, 4999, win, cap);
        CHECK_EQ(cps.size(), size_t(1), "case20 one is left");
        CHECK_EQ(cps[0].draft_floor, 4999, "case20 a copy without drafter rows has none after the cut either");
        CHECK_TRUE(cps[0].kind == CheckpointKind::Head, "case20 and it is kept like the more valuable of the two");
        for (const int64_t rows : {4501, 4500}) {
            cps = {checkpoint(5000)};
            cps[0].turn = 4500;                    // it stands in for the start of a user turn
            trim_checkpoints(cps, rows, win, cap);
            CHECK_EQ(cps[0].turn, rows > 4500 ? int64_t(4500) : int64_t(-1), "case20 only as long as that place is below its end");
        }
        std::printf("[PASS] Case 20: copies follow the token list\n");
    }

    // Case 21: where copies are made, and which one is given up
    {
        const int32_t start = 200022, user = 1556, eot = 200008;
        std::vector<int32_t> ids = {start, 15651, 1, 2, eot, start, user, 3, eot, start, 140680, 4, eot, start, user, 5, eot, start};
        const auto marks = checkpoint_marks(ids, start, user, eot);
        CHECK_EQ(marks.size(), size_t(2), "case21 head and the second user turn (the first one starts at the head's end)");
        CHECK_EQ(marks[0].pos, 5, "case21 head end");
        CHECK_TRUE(marks[0].kind == CheckpointKind::Head, "case21 head kind");
        CHECK_EQ(marks[1].pos, 13, "case21 second user turn");
        CHECK_TRUE(checkpoint_marks({start, user}, start, user, eot).empty(), "case21 no complete message: no mark");
        {
            std::vector<int32_t> chat = {start, 7, eot};
            for (int i = 0; i < 5; ++i) chat.insert(chat.end(), {start, user, 8, eot, start, 9, 8, eot});
            const auto all = checkpoint_marks(chat, start, user, eot), last = checkpoint_marks(chat, start, user, eot, 2);
            CHECK_EQ(all.size(), size_t(5), "case21 head and four later user turns");
            CHECK_TRUE(last.size() == 3 && last[0].pos == all[0].pos && last[1].pos == all[3].pos && last[2].pos == all[4].pos,
                       "case21 only the head and the last two user turns");
        }

        CheckpointKind k{};
        const std::vector<CheckpointMark> m = {{8475, CheckpointKind::Head}, {60703, CheckpointKind::UserTurn}};
        CHECK_TRUE(!want_checkpoint(0, 1024, 77226, 0, m, k), "case21 an ordinary chunk");
        CHECK_TRUE(want_checkpoint(8192, 9216, 77226, 0, m, k) && k == CheckpointKind::Head, "case21 the chunk with the head's end");
        CHECK_TRUE(want_checkpoint(60416, 61440, 77226, 0, m, k) && k == CheckpointKind::UserTurn, "case21 the chunk with a user turn");
        CHECK_TRUE(want_checkpoint(76800, 77226, 77226, 0, m, k) && k == CheckpointKind::PromptEnd, "case21 the last chunk");
        CHECK_TRUE(want_checkpoint(7451, 8475, 77226, 0, m, k) && k == CheckpointKind::Head, "case21 a mark at the end of a chunk belongs to it");
        CHECK_TRUE(!want_checkpoint(8475, 9499, 77226, 0, m, k), "case21 and not to the chunk that starts there");
        CHECK_TRUE(want_checkpoint(60416, 60720, 60720, 0, m, k) && k == CheckpointKind::UserTurn, "case21 a user turn in the last chunk");
        CHECK_TRUE(!want_checkpoint(60416, 61440, 61727, 1024, m, k), "case21 the copy at the end of the prompt serves this user turn");
        CHECK_TRUE(want_checkpoint(61440, 61727, 61727, 1024, m, k) && k == CheckpointKind::UserTurn, "case21 and is kept as one");
        CHECK_TRUE(want_checkpoint(60416, 61440, 61728, 1024, m, k) && k == CheckpointKind::UserTurn, "case21 one token further away it needs its own");

        std::vector<KvCheckpoint> cps = {checkpoint(8503, CheckpointKind::Head), checkpoint(22000), checkpoint(22700), checkpoint(60716, CheckpointKind::UserTurn),
                                         checkpoint(60900), checkpoint(77226), checkpoint(77900)};
        CHECK_EQ(checkpoint_to_drop(cps, 2, 1), 4, "case21 smallest gap goes first");
        cps.erase(cps.begin() + 4);
        CHECK_EQ(checkpoint_to_drop(cps, 2, 1), 2, "case21 then the next smallest");
        cps.erase(cps.begin() + 2);
        CHECK_EQ(checkpoint_to_drop(cps, 2, 1), 1, "case21 the user turn stays");
        cps.erase(cps.begin() + 1);
        CHECK_EQ(checkpoint_to_drop(cps, 2, 1), -1, "case21 only protected ones left");
        CHECK_EQ(checkpoint_to_drop(cps, 2, 0), 1, "case21 unless user turns are not protected");
        CHECK_EQ(checkpoint_to_drop({}, 2, 1), -1, "case21 empty list");
        cps = {checkpoint(48000), checkpoint(77000, CheckpointKind::UserTurn), checkpoint(77581, CheckpointKind::UserTurn),
               checkpoint(78162, CheckpointKind::UserTurn), checkpoint(78743, CheckpointKind::UserTurn)};
        CHECK_EQ(checkpoint_to_drop(cps, 2, 1), 0, "case21 an older user turn outlives the copy with the larger gap");
        cps.erase(cps.begin());
        CHECK_EQ(checkpoint_to_drop(cps, 2, 1), 1, "case21 among user turns the smallest gap goes first");
        std::printf("[PASS] Case 21: placing and dropping copies\n");
    }

    // Case 22: parked conversations
    {
        auto parked = [](std::vector<int32_t> ids) {
            ParkedConversation c;
            c.target_oldest = std::max<int64_t>(0, static_cast<int64_t>(ids.size()) - 3072);
            c.draft_floor = std::max<int64_t>(0, static_cast<int64_t>(ids.size()) - 2080);
            c.ids = std::move(ids);
            return c;
        };
        std::vector<ParkedConversation> list = {parked(make_tokens(20000)), parked(make_tokens(9000, 70000))};
        auto prompt = make_tokens(20500);
        CHECK_EQ(choose_parked(prompt, 0, list, win, cap, 256, nullptr), 0, "case22 the conversation this prompt continues");
        CHECK_EQ(choose_parked(prompt, 19900, list, win, cap, 256, nullptr), -1, "case22 not worth a copy for 100 tokens");
        CHECK_EQ(choose_parked(make_tokens(500, 90000), 0, list, win, cap, 256, nullptr), -1, "case22 an unrelated prompt");
        const std::vector<int32_t> whole = list[0].ids;
        CHECK_EQ(choose_parked(whole, static_cast<int>(whole.size()) - 1, list, win, cap, 1, nullptr), -1, "case22 the last token is read in any case: no gain");
        auto edited = std::vector<int32_t>(prompt.begin(), prompt.begin() + 12000);
        edited.push_back(1);
        CHECK_EQ(choose_parked(edited, 0, list, win, cap, 256, nullptr), -1, "case22 a rewind its rings cannot serve");
        list[0].checkpoints = {checkpoint(11500)};
        ResumePlan plan;
        CHECK_EQ(choose_parked(edited, 0, list, win, cap, 256, nullptr, &plan), 0, "case22 its own checkpoint can");
        CHECK_TRUE(plan.source == 0 && plan.cached == 11500, "case22 and the plan says so");

        // what a checkpoint is worth: the tokens down to the one below it, nothing if the one above it or the rings of the conversation serve its place, too
        for (const bool turns : {false, true}) {
            const std::vector<KvCheckpoint> cps = {checkpoint(9000, CheckpointKind::Head), checkpoint(30000), checkpoint(50000), checkpoint(51000), checkpoint(53000)};
            const SwaRing rings{win, cap, 54000 - cap};
            CHECK_EQ(tokens_saved(cps, 0, rings, turns), 9000, "case22 the lowest one saves everything below it");
            CHECK_EQ(tokens_saved(cps, 1, rings, turns), 21000, "case22 one in the middle, the tokens since the one before");
            CHECK_EQ(tokens_saved(cps, 2, rings, turns), 0, "case22 1,000 tokens below the next one: that one serves both places");
            CHECK_EQ(tokens_saved(cps, 3, rings, turns), 1000, "case22 2,000 tokens below the next one");
            CHECK_EQ(tokens_saved(cps, 4, rings, turns), 0, "case22 the rings of the conversation itself still reach this place");
            CHECK_EQ(tokens_saved(cps, 4, {win, cap, 55000 - cap}, turns), 2000, "case22 1,000 tokens later they do not");
            // to the row: a copy at 50,000 and rings that end there serve a place 1,025 tokens back, but not one 1,026 tokens back (case 17)
            for (const int back : {1025, 1026}) {
                const KvCheckpoint low = checkpoint(50000 - back);
                const int64_t worth = back == 1026 ? low.pos : 0;
                CHECK_EQ(tokens_saved({low}, 0, {win, cap, 50000 - cap}, turns), worth, "case22 the last place the rings serve");
                CHECK_EQ(tokens_saved({low, checkpoint(50000)}, 0, {win, cap, 90000 - cap}, turns), worth, "case22 the last place the copy above serves");
            }
            // The turn began at 90,965. The rings reach the copy made one step later, but not that start any more, and the copy made there is gone: this one stands in for it.
            KvCheckpoint step = checkpoint(91550), next = checkpoint(92500);
            step.turn = 90965;
            const KvCheckpoint head = checkpoint(9000, CheckpointKind::Head);
            const SwaRing later{win, cap, 92514 - cap};
            CHECK_EQ(tokens_saved({head, step}, 1, later, turns), turns ? 81965 : 0, "case22 the start of the turn, if prompts come back to it");
            CHECK_EQ(tokens_saved({head, step}, 1, {win, cap, 91990 - cap}, turns), 0, "case22 the rings still serve it");
            CHECK_EQ(tokens_saved({head, step}, 1, {win, cap, 91991 - cap}, turns), turns ? 81965 : 0, "case22 one token later they do not");
            CHECK_EQ(tokens_saved({head, step, next}, 1, later, turns), turns ? 81965 : 0, "case22 the copy above does not serve it either");
            CHECK_EQ(tokens_saved({head, step, checkpoint(91900)}, 1, later, turns), 0, "case22 one that does");
            CHECK_EQ(tokens_saved({head, checkpoint(90965, CheckpointKind::UserTurn), step}, 2, later, turns), 0, "case22 the copy made there still exists");
            CHECK_EQ(tokens_saved({head, checkpoint(91200), step}, 2, later, turns), 0, "case22 the copy below reaches further than that place");
            CHECK_EQ(tokens_saved({head, step}, 1, {win, cap, 95000 - cap}, turns), 82550, "case22 far from the end it counts for its own place");
        }

        CHECK_TRUE(!worth_parking(77000 + 3000, 77000, 76999, 1024), "case22 the same prompt again: the discarded reply is not kept");
        CHECK_TRUE(!worth_parking(77000 + 3000, 77000, 76900, 1024), "case22 the last message edited");
        CHECK_TRUE(worth_parking(77000 + 3000, 77000, 60000, 1024), "case22 a branch far back");
        CHECK_TRUE(worth_parking(77000 + 100, 77000, 44, 1024), "case22 another conversation");
        CHECK_TRUE(worth_parking(800 + 3000, 800, 44, 1024) && !worth_parking(800 + 100, 800, 44, 1024), "case22 a short prompt counts with its reply");
        std::printf("[PASS] Case 22: parked conversations\n");
    }
}

static void test_split_keys_fit() {
    CHECK_TRUE(split_keys_fit(1, 512, 0) && split_keys_fit(512, 512, 0), "case23 a linear cache takes every width");
    CHECK_TRUE(!split_keys_fit(0, 512, 0) && !split_keys_fit(513, 512, 0) && !split_keys_fit(17, 16, 0), "case23 widths outside the limit");
    CHECK_TRUE(split_keys_fit(1, 512, 3072) && split_keys_fit(1, 512, 16), "case23 rings that hold a block of 16 keys");
    // cap 4, one query at position 15: keys 0..15 would wrap three times, the kernel subtracts the capacity once
    for (int cap = 1; cap < 16; ++cap) CHECK_TRUE(!split_keys_fit(1, 512, cap) && !split_keys_fit(3, 512, cap), "case23 rings that do not");
    std::printf("[PASS] Case 23: which passes may split their keys\n");
}

} // namespace

int main() {
    try {
        test_ids_and_helpers();
        test_matrix_15_cases();
        test_short_draft_ring();
        test_kv_retention();
        test_split_keys_fit();
        std::printf("[glimmer_protocol_tests] ALL 15+ MULTIMODAL PREFIX CACHE TESTS PASSED\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[glimmer_protocol_tests] %s\n", e.what());
        return 1;
    }
}
