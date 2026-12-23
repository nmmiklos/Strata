// engine/src/glimmer/tests/glimmer_draft_tree_tests.cpp
// Host tests of the draft trees in glimmer_draft_tree.hpp. No GPU needed.
//
// The target draws every token with a race that knows nothing of the drafts. So a tree may only change how many tokens a pass gives, never which.

#include "../glimmer_draft_tree.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <utility>
#include <vector>

namespace {

using strata::glimmer::DraftTree;
constexpr int kVocab = 40, kRank = 32, kSteps = 15, kCands = 16, kRows = DraftTree::kRows;

struct Cand {
    float score;
    int32_t id;
};

int failures = 0;
void check(bool ok, const char* what) {
    if (ok) return;
    if (++failures <= 10) std::printf("FAILED: %s\n", what);
}

// A small language model (next token given the last one) and a drafter that knows it only roughly.
struct Fixture {
    std::mt19937_64 rng{11};
    std::normal_distribution<float> normal;
    std::vector<float> target = std::vector<float>(kVocab * kVocab);
    std::vector<uint16_t> pred, succ;
    std::vector<Cand> cand = std::vector<Cand>(kSteps * kCands);
    std::vector<float> gate = std::vector<float>(kSteps * kRank);
    std::vector<uint8_t> count = std::vector<uint8_t>(kSteps, kCands);

    Fixture() {
        for (auto& x : target) x = 2.5f * normal(rng);
        for (auto* table : {&pred, &succ}) {
            table->resize(kVocab * kRank);
            for (auto& x : *table) {
                const float f = 0.4f * normal(rng);
                uint32_t bits;
                std::memcpy(&bits, &f, 4);
                x = static_cast<uint16_t>(bits >> 16);
            }
        }
    }
    void draft(int32_t anchor) {   // candidates per step: the target's likely tokens along its own most likely text, with noise
        int32_t at = anchor;
        for (int r = 0; r < kSteps; ++r) {
            std::vector<std::pair<float, int32_t>> best;
            for (int v = 0; v < kVocab; ++v) best.push_back({-target[static_cast<size_t>(at * kVocab + v)] + 0.5f * normal(rng), v});
            std::sort(best.begin(), best.end());
            for (int c = 0; c < kCands; ++c) cand[static_cast<size_t>(r * kCands + c)] = {-best[static_cast<size_t>(c)].first, best[static_cast<size_t>(c)].second};
            count[static_cast<size_t>(r)] = static_cast<uint8_t>(6 + rng() % 11);
            at = best[0].second;
        }
        for (auto& x : gate) x = 0.3f * normal(rng);
    }
    DraftTree tree(int32_t anchor, uint64_t seed, uint64_t pos, float temperature = 1.0f) {
        return strata::glimmer::race_draft_tree(cand.data(), count.data(), gate.data(), pred.data(), succ.data(), kRank, kVocab, anchor, seed, pos, temperature);
    }
    // What the GPU does for one row: an exact draw from the target after `last`, at this position of the text. Without a temperature the best token.
    int32_t choose(int32_t last, uint64_t seed, uint64_t pos, float temperature = 1.0f) const {
        const auto row = target.begin() + last * kVocab;
        if (temperature <= 0.0f) return static_cast<int32_t>(std::max_element(row, row + kVocab) - row);
        std::vector<std::pair<int32_t, float>> law;
        double sum = 0.0;
        for (int v = 0; v < kVocab; ++v) sum += std::exp(static_cast<double>(target[static_cast<size_t>(last * kVocab + v)]));
        for (int v = 0; v < kVocab; ++v) law.push_back({v, static_cast<float>(std::exp(static_cast<double>(target[static_cast<size_t>(last * kVocab + v)])) / sum)});
        return strata::glimmer::exp_race_draw(law, seed, pos);
    }
};

void test_every_tree_is_well_formed(Fixture& f) {
    for (int round = 0; round < 2000; ++round) {
        const auto anchor = static_cast<int32_t>(f.rng() % kVocab);
        f.draft(anchor);
        const DraftTree t = f.tree(anchor, 5, static_cast<uint64_t>(round));
        check(t.n >= 1 && t.n <= kRows && t.id[0] == anchor && t.parent[0] == -1 && t.depth[0] == 0 && t.mask[0] == 1u, "row 0 is the last token of the text");
        std::set<std::pair<int, int32_t>> seen;
        for (int r = 1; r < t.n; ++r) {
            const auto i = static_cast<size_t>(r), up = static_cast<size_t>(t.parent[i]);
            check(t.parent[i] >= 0 && t.parent[i] < r, "a parent comes before its children");
            check(t.depth[i] == t.depth[up] + 1 && t.depth[i] <= kSteps, "a child is one token further");
            check(t.mask[i] == (t.mask[up] | (1u << r)), "a row sees itself and what its parent sees");
            check(seen.insert({t.parent[i], t.id[i]}).second, "no token twice under one parent");
            bool offered = false;
            for (int c = 0; c < f.count[static_cast<size_t>(t.depth[up])]; ++c) offered |= f.cand[static_cast<size_t>(t.depth[up] * kCands + c)].id == t.id[i];
            check(offered, "drafts are candidates of their step");
        }
        for (int r = t.n; r < kRows; ++r) check(t.mask[static_cast<size_t>(r)] == 1u << r && t.parent[static_cast<size_t>(r)] == -1, "a spare row sees only itself and cannot be reached");
    }
}

// The walk against a slow search over all paths.
void test_the_walk_finds_the_longest_path(Fixture& f) {
    for (int round = 0; round < 3000; ++round) {
        DraftTree t;
        t.add(0, -1);
        while (t.n < 4 + static_cast<int>(f.rng() % 13)) t.add(static_cast<int32_t>(f.rng() % 3), static_cast<int>(f.rng() % static_cast<uint64_t>(t.n)));
        t.fill();
        int32_t choice[kRows], rows[kRows];
        for (auto& c : choice) c = static_cast<int32_t>(f.rng() % 3);
        const int len = t.accepted(choice, rows);
        check(rows[0] == 0, "the path starts at row 0");
        for (int i = 1; i < len; ++i) {
            const auto r = static_cast<size_t>(rows[i]);
            check(rows[i] > rows[i - 1] && t.parent[r] == rows[i - 1] && t.id[r] == choice[rows[i - 1]], "every step goes to the child with the chosen token");
        }
        for (int r = 1; r < t.n; ++r) check(!(t.parent[static_cast<size_t>(r)] == rows[len - 1] && t.id[static_cast<size_t>(r)] == choice[rows[len - 1]]), "the walk goes on as long as it can");
    }
}

// The text written with trees is the text written one token at a time, whatever the drafter says.
// With a temperature a tree also gives more of it per pass than the most likely chain. (Without one, the best chain of this toy is nearly always right.)
void test_the_text_does_not_depend_on_the_tree(Fixture& f, float temperature) {
    long tokens = 0, passes = 0, chain_tokens = 0;
    for (uint64_t seed = 1; seed <= 60; ++seed) {
        std::vector<int32_t> plain{static_cast<int32_t>(seed % kVocab)}, text = plain;
        while (plain.size() < 200) plain.push_back(f.choose(plain.back(), seed, 1000 + plain.size() - 1, temperature));
        while (text.size() < 200) {
            const uint64_t pos = 1000 + text.size() - 1;
            f.draft(text.back());
            const DraftTree t = f.tree(text.back(), seed, pos, temperature);
            int32_t choice[kRows], rows[kRows];
            for (int r = 0; r < kRows; ++r) choice[r] = f.choose(t.id[static_cast<size_t>(r)], seed, pos + static_cast<uint64_t>(t.depth[static_cast<size_t>(r)]), temperature);
            const int len = t.accepted(choice, rows);
            for (int i = 1; i < len; ++i) text.push_back(t.id[static_cast<size_t>(rows[i])]);
            text.push_back(choice[rows[len - 1]]);
            tokens += len;
            ++passes;
            int32_t chain[kSteps + 1];
            strata::glimmer::cpu_dflash_selector_chain15(f.pred.data(), f.succ.data(), f.cand.data(), f.gate.data(), chain, nullptr, chain[0] = t.id[0], kRank, kVocab, f.count.data());
            int same = 0;
            while (same < kSteps && chain[same + 1] == f.choose(chain[same], seed, pos + static_cast<uint64_t>(same), temperature)) ++same;
            chain_tokens += same + 1;
        }
        text.resize(200);
        check(text == plain, "the same text with and without trees");
    }
    const double rate = static_cast<double>(tokens) / static_cast<double>(passes), chain = static_cast<double>(chain_tokens) / static_cast<double>(passes);
    std::printf("temperature %.0f: %.2f tokens per pass, a chain %.2f\n", static_cast<double>(temperature), rate, chain);
    check(temperature <= 0.0f || rate > 1.2 * chain, "a tree gives more tokens per pass than a chain");
}

// A drafter with few candidates leaves rows over. They repeat row 0, see only themselves and are never part of the text.
void test_spare_rows_repeat_row_0(Fixture& f) {
    for (int round = 0; round < 400; ++round) {
        const auto anchor = static_cast<int32_t>(f.rng() % kVocab);
        f.draft(anchor);
        for (int r = 0; r < kSteps; ++r) f.count[static_cast<size_t>(r)] = static_cast<uint8_t>(r < round % 4 ? 1 + f.rng() % 2 : 0);   // at most 2 + 4 + 8 drafts
        const DraftTree t = f.tree(anchor, 5, static_cast<uint64_t>(round));
        check(t.n < kRows && (round % 4 == 0) == (t.n == 1), "few candidates leave spare rows");
        int32_t choice[kRows], rows[kRows];
        for (int r = 0; r < kRows; ++r) choice[r] = t.id[0];   // the target repeats the last token: a spare row would fit
        for (int r = t.n; r < kRows; ++r) {
            const auto i = static_cast<size_t>(r);
            check(t.id[i] == t.id[0] && t.depth[i] == 0, "a spare row repeats row 0 at its position");
            check(t.mask[i] == 1u << r && t.parent[i] == -1, "a spare row sees only itself and cannot be reached");
        }
        const int len = t.accepted(choice, rows);
        for (int i = 0; i < len; ++i) check(rows[i] < t.n, "a spare row is never accepted");
    }
}

// The odds of RaceModel written out once more, in double: p[c] = odds that candidate c of this row's step comes after the row.
int odds_after(const Fixture& f, const DraftTree& t, int row, uint64_t seed, uint64_t pos, float temperature, double* p) {
    const int step = t.depth[static_cast<size_t>(row)];
    if (step >= kSteps) return 0;
    const int cnt = f.count[static_cast<size_t>(step)];
    double x[kCands], top = -INFINITY, sum = 0.0, total = 0.0;
    for (int c = 0; c < cnt; ++c) {
        const Cand& k = f.cand[static_cast<size_t>(step * kCands + c)];
        x[c] = static_cast<double>(k.score + strata::glimmer::cpu_dflash_bilinear_dot32(f.pred.data() + static_cast<size_t>(t.id[static_cast<size_t>(row)]) * kRank,
                                                                                         f.succ.data() + static_cast<size_t>(k.id) * kRank, f.gate.data() + static_cast<size_t>(step) * kRank, kRank));
        top = std::max(top, x[c]);
    }
    for (int c = 0; c < cnt; ++c) {
        const Cand& k = f.cand[static_cast<size_t>(step * kCands + c)];
        const double s = temperature > 0.0f ? (x[c] - top) / static_cast<double>(temperature) : x[c] - top;
        // E ~ Exp(1) of the token at the position after this row; without a temperature the target does not race
        const double e = -std::log(strata::glimmer::exp_race_u(seed, pos + static_cast<uint64_t>(step), static_cast<uint32_t>(k.id)));
        sum += std::exp(s);
        p[c] = std::exp(0.59 * s + (temperature > 0.0f ? 0.37 * -std::log(e) : 0.0));
        total += p[c];
    }
    if (cnt > 0) total += std::exp(-2.2 + 3.2 * std::log(sum));
    for (int c = 0; c < cnt; ++c) p[c] /= total;
    return cnt;
}

// The tree holds the most probable nodes of that model, best first: the order of the rows and what is left out pin the whole scoring
// (scores over the temperature, E of the right position and token, the tables of the row's own token and step, "none of them", the product along the path).
void test_the_tree_holds_the_most_probable_nodes(Fixture& f, float temperature) {
    constexpr double slack = 1.002;
    for (int round = 0; round < 1500; ++round) {
        const auto anchor = static_cast<int32_t>(f.rng() % kVocab);
        const uint64_t seed = 1 + f.rng() % 1000, pos = f.rng() % 100000;
        f.draft(anchor);
        const DraftTree t = f.tree(anchor, seed, pos, temperature);
        double reach[kRows] = {1.0}, p[kRows][kCands];
        int cnt[kRows];
        bool in_tree[kRows][kCands] = {};
        for (int r = 0; r < t.n; ++r) {
            const auto i = static_cast<size_t>(r);
            if (r > 0) {
                const int up = t.parent[i], step = t.depth[static_cast<size_t>(up)];
                int c = 0;
                while (c < cnt[up] && f.cand[static_cast<size_t>(step * kCands + c)].id != t.id[i]) ++c;
                check(c < cnt[up], "drafts are candidates of their step");
                if (c == cnt[up]) return;
                in_tree[up][c] = true;
                reach[r] = reach[up] * p[up][c];
                check(r == 1 || reach[r] <= reach[r - 1] * slack, "the more probable node comes first");
            }
            cnt[r] = odds_after(f, t, r, seed, pos, temperature, p[r]);
        }
        const double last = t.n == kRows ? reach[kRows - 1] : 0.0;   // a tree with spare rows left nothing out but nodes below 1e-4
        for (int r = 0; r < t.n; ++r)
            for (int c = 0; c < cnt[r]; ++c)
                check(in_tree[r][c] || reach[r] * p[r][c] <= std::max(last, 1e-4) * slack, "no better node is left out");
    }
}

// Broken input must not reach the model: no candidates, NaN scores, tokens outside the vocabulary.
void test_bad_candidates_are_left_out(Fixture& f) {
    f.draft(3);
    f.cand[0].score = NAN;
    f.cand[1].id = -1;
    f.cand[2].id = kVocab;
    f.count[2] = 0;
    const int32_t nan_id = f.cand[0].id;
    for (uint64_t pos = 0; pos < 500; ++pos) {
        const DraftTree t = f.tree(3, 9, pos);
        for (int r = 1; r < t.n; ++r) {
            const auto i = static_cast<size_t>(r);
            check(t.id[i] >= 0 && t.id[i] < kVocab, "tokens are inside the vocabulary");
            check(t.depth[i] <= 2, "nothing after a step without candidates");
            check(t.parent[i] != 0 || t.id[i] != nan_id, "a candidate without a score is left out");
        }
    }
    for (auto& c : f.count) c = 0;
    const DraftTree t = f.tree(3, 9, 1);
    check(t.n == 1, "no candidates, no drafts");
}

// The same without the tables of the selector: then only the check of the id stands between a bad token and the tree.
void test_bad_tokens_are_left_out_without_tables() {
    std::vector<Cand> cand(kSteps * kCands);
    for (int r = 0; r < kSteps; ++r)
        for (int c = 0; c < kCands; ++c) cand[static_cast<size_t>(r * kCands + c)] = {-0.1f * static_cast<float>(c), c == 0 ? (r % 2 ? -1 : kVocab) : c == 1 ? kVocab + 7 : c};
    for (uint64_t pos = 0; pos < 300; ++pos) {
        const DraftTree t = strata::glimmer::race_draft_tree(cand.data(), nullptr, nullptr, nullptr, nullptr, 0, kVocab, 3, 9, pos, pos % 2 ? 1.0f : 0.0f);
        check(t.n == kRows, "the good candidates still fill the tree");
        for (int r = 1; r < t.n; ++r) check(t.id[static_cast<size_t>(r)] >= 2 && t.id[static_cast<size_t>(r)] < kVocab, "tokens are inside the vocabulary, with and without tables");
    }
}

}  // namespace

int main() {
    Fixture f;
    test_every_tree_is_well_formed(f);
    test_the_walk_finds_the_longest_path(f);
    test_the_text_does_not_depend_on_the_tree(f, 1.0f);
    test_the_text_does_not_depend_on_the_tree(f, 0.0f);
    test_bad_candidates_are_left_out(f);
    test_bad_tokens_are_left_out_without_tables();
    test_spare_rows_repeat_row_0(f);
    for (const float temperature : {1.0f, 0.6f, 1.7f, 0.0f}) test_the_tree_holds_the_most_probable_nodes(f, temperature);
    std::printf(failures ? "%d checks failed\n" : "all draft tree tests passed\n", failures);
    return failures ? 1 : 0;
}
