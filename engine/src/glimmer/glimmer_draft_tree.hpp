#pragma once
// Draft trees for sampled replies.
//
// A verify pass has 16 rows. A chain spends them on one guess of 15 tokens, and most rounds end after a few. A tree spends them where the text may branch.
//
// The target draws its token with an exponential race: argmin E(seed, position, token) / p(token) with E ~ Exp(1) (k_verify_exp_race, arXiv 2612.25280). That is an
// exact draw from p, and E does not depend on any draft. So the drafter may look at E: a candidate with a small E / q probably wins. Which token is drawn does not depend
// on the tree, except through rounding: p differs a little with the layout of the pass, so equal seeds give equal texts for about 100 tokens, with chains as with trees.
//
// Row 0 is the last token of the text, a parent comes before its children. Row r goes to cache row pos + r and stands at position pos + depth[r].

#include "glimmer_cpu_selector.hpp"
#include "glimmer_suffix.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace strata::glimmer {

struct DraftTree {
    static constexpr int kRows = 16;
    std::array<int32_t, kRows> id{}, parent{};
    std::array<int32_t, kRows> depth{};   // depth and mask are what the GPU needs (k_gqa_split_wmma_wn, k_qk_norm_rope_kv_stacked, k_verify_exp_race)
    std::array<uint32_t, kRows> mask{};   // bit i: row i is this row or one of its ancestors
    int n = 0;                            // rows in use; the others repeat row 0 and are never accepted

    int add(int32_t token, int from) {
        const size_t r = static_cast<size_t>(n);
        id[r] = token;
        parent[r] = from;
        depth[r] = from < 0 ? 0 : depth[static_cast<size_t>(from)] + 1;
        mask[r] = (from < 0 ? 0u : mask[static_cast<size_t>(from)]) | (1u << n);
        return n++;
    }
    void fill() {
        for (size_t r = static_cast<size_t>(n); r < kRows; ++r) {
            id[r] = id[0];
            parent[r] = -1;
            depth[r] = 0;
            mask[r] = 1u << r;
        }
    }
    // choice[r]: the token the target draws after row r. Fills rows[] with the accepted path and returns its length, the number of cache rows that stay.
    // The text goes on with the tokens of rows[1..] and then choice[rows[length - 1]].
    int accepted(const int32_t* choice, int32_t* rows) const {
        int len = 1;
        rows[0] = 0;
        for (int r = 1; r < n; ++r) {
            const int32_t end = rows[len - 1];
            if (parent[static_cast<size_t>(r)] == end && id[static_cast<size_t>(r)] == choice[end]) rows[len++] = r;
        }
        return len;
    }
};

// Odds that a candidate wins the race after its parent: exp(score x s + race x g), with s = its score below the best one, over the temperature, and
// g = -log E(position, token). A token outside the candidates has the odds exp(none + flat x log(sum of exp(s))): flat scores mean an unsure drafter.
// Fitted on logged replies (the simulation gives 4.2 tokens per pass; a chain drawn from the same scores 3.4).
struct RaceModel {
    float score = 0.59f, race = 0.37f, none = -2.2f, flat = 3.2f;
};

// The 15 most probable nodes, best first. cand: [15, 16] candidates of the drafter, cand_cnt: valid ones per step, gate: [15, rank]; pred, succ: [vocab, rank] as BF16.
template <typename CandT>
DraftTree race_draft_tree(const CandT* cand, const uint8_t* cand_cnt, const float* gate, const uint16_t* pred, const uint16_t* succ, int rank, int vocab,
                          int32_t anchor, uint64_t seed, uint64_t pos, float temperature) {
    constexpr RaceModel m{};
    const bool race = temperature > 0.0f;   // otherwise the target takes its best token, and E does not matter
    struct Node { float p; int parent; int32_t id; };
    std::array<Node, 16 * 16> open;
    size_t n_open = 0;
    const auto worse = [](const Node& x, const Node& y) { return x.p < y.p; };
    std::array<float, DraftTree::kRows> reach{};      // probability that the text gets to this row
    DraftTree t;
    auto expand = [&](int row) {
        const int step = t.depth[static_cast<size_t>(row)];
        if (step >= 15) return;
        const int32_t from = t.id[static_cast<size_t>(row)];
        const int cnt = std::min<int>(cand_cnt ? cand_cnt[step] : 16, 16);
        const uint16_t* pr = pred && from >= 0 && from < vocab ? pred + static_cast<size_t>(from) * static_cast<size_t>(rank) : nullptr;
        float x[16], top = -INFINITY, sum = 0.0f, best = -INFINITY;
        for (int c = 0; c < cnt; ++c) {
            const CandT& k = cand[step * 16 + c];
            const bool ok = k.id >= 0 && k.id < vocab && !std::isnan(k.score);
            x[c] = !ok ? -INFINITY : k.score + (succ ? cpu_dflash_bilinear_dot32(pr, succ + static_cast<size_t>(k.id) * static_cast<size_t>(rank), gate + static_cast<size_t>(step) * static_cast<size_t>(rank), rank) : 0.0f);
            if (std::isnan(x[c])) x[c] = -INFINITY;
            top = std::max(top, x[c]);
        }
        if (!std::isfinite(top)) return;
        for (int c = 0; c < cnt; ++c) {
            const float s = race ? (x[c] - top) / std::max(temperature, 1e-5f) : x[c] - top;
            const double e = race ? -std::log(exp_race_u(seed, pos + static_cast<uint64_t>(step), static_cast<uint32_t>(cand[step * 16 + c].id))) : 1.0;
            sum += std::exp(s);
            x[c] = std::isfinite(s) ? m.score * s - m.race * static_cast<float>(std::log(std::max(e, 1e-300))) : -INFINITY;
            best = std::max(best, x[c]);
        }
        const float none = m.none + m.flat * std::log(sum);
        best = std::max(best, none);
        float total = std::exp(none - best);
        for (int c = 0; c < cnt; ++c) total += std::exp(x[c] - best);
        for (int c = 0; c < cnt; ++c) {
            const float p = reach[static_cast<size_t>(row)] * std::exp(x[c] - best) / total;
            if (p < 1e-4f || n_open == open.size()) continue;
            open[n_open++] = {p, row, cand[step * 16 + c].id};
            std::push_heap(open.begin(), open.begin() + static_cast<std::ptrdiff_t>(n_open), worse);
        }
    };
    t.add(anchor, -1);
    reach[0] = 1.0f;
    expand(0);
    while (t.n < DraftTree::kRows && n_open > 0) {
        std::pop_heap(open.begin(), open.begin() + static_cast<std::ptrdiff_t>(n_open), worse);
        const Node node = open[--n_open];
        const int row = t.add(node.id, node.parent);
        reach[static_cast<size_t>(row)] = node.p;
        if (t.n < DraftTree::kRows) expand(row);
    }
    t.fill();
    return t;
}

}  // namespace strata::glimmer
