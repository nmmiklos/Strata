// engine/src/glimmer/tests/glimmer_selector_tests.cpp
// Host tests of the sampled drafts in glimmer_cpu_selector.hpp. No GPU needed.
//
// A sampled draft may only change how many tokens are accepted, never which text comes out. That holds if the selector returns exactly the
// probabilities it draws from, because the verifier accepts with min(1, p/q) and otherwise draws from max(0, p - q).

#include "../glimmer_cpu_selector.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int kVocab = 500, kRank = 32, kSteps = 15, kCands = 16;

struct Cand {
    float score;
    int32_t id;
};

int failures = 0;
void check(bool ok, const char* what) {
    if (ok) return;
    if (++failures <= 10) std::printf("FAILED: %s\n", what);
}

struct Fixture {
    std::mt19937_64 rng{7};
    std::normal_distribution<float> normal;
    std::vector<uint16_t> pred, succ;
    strata::glimmer::HostDFlashSelector sel;
    std::vector<Cand> cand = std::vector<Cand>(kSteps * kCands);
    std::vector<float> gate = std::vector<float>(kSteps * kRank);
    std::vector<uint8_t> count = std::vector<uint8_t>(kSteps);

    Fixture() {
        for (auto* table : {&pred, &succ}) {
            table->resize(kVocab * kRank);
            for (auto& x : *table) {
                const float f = 0.3f * normal(rng);
                uint32_t bits;
                std::memcpy(&bits, &f, 4);
                x = static_cast<uint16_t>(bits >> 16);
            }
        }
        sel.bind(pred.data(), succ.data(), kRank, kVocab);
    }

    void new_round() {  // 4 to 16 different candidates per step
        for (int r = 0; r < kSteps; ++r) {
            count[r] = static_cast<uint8_t>(4 + rng() % 13);
            const int base = static_cast<int>(rng() % kVocab);
            for (int c = 0; c < kCands; ++c) cand[r * kCands + c] = {-0.5f * c + 0.3f * normal(rng), (base + 29 * c) % kVocab};
        }
        for (auto& x : gate) x = normal(rng);
    }

    void draft(int anchor, float temp, std::vector<int32_t>& ids, std::vector<float>& q) {
        ids.assign(kSteps + 1, -1);
        q.assign(kSteps * kCands, -1.0f);
        sel.select_chain15(cand.data(), gate.data(), ids.data(), q.data(), anchor, count.data(), temp, &rng);
    }
};

// Pearson's statistic should be near its degrees of freedom; 5 standard deviations never happen by chance.
bool follows(const std::vector<long>& seen, const std::vector<double>& p, long n) {
    double chi = 0.0;
    int df = -1;
    for (size_t i = 0; i < p.size(); ++i) {
        const double expected = p[i] * static_cast<double>(n);
        if (expected < 5.0) continue;
        chi += (seen[i] - expected) * (seen[i] - expected) / expected;
        ++df;
    }
    return chi < df + 5.0 * std::sqrt(2.0 * df);
}

void test_probabilities_belong_to_the_draft(Fixture& f) {
    std::vector<int32_t> ids, cold_ids, max_ids;
    std::vector<float> q, cold_q, max_q;
    for (int round = 0; round < 3000; ++round) {
        f.new_round();
        const int anchor = static_cast<int>(f.rng() % kVocab);
        f.draft(anchor, 1.0f, ids, q);
        for (int r = 0; r < kSteps; ++r) {
            float sum = 0.0f, drafted = 0.0f;
            for (int c = 0; c < kCands; ++c) {
                sum += q[r * kCands + c];
                const float grid = q[r * kCands + c] * 0x1p24f;
                check(grid == std::floor(grid), "a probability is not a whole number of the random number's 2^24 values");
                if (c >= f.count[r]) check(q[r * kCands + c] == 0.0f, "a candidate beyond the count has a probability");
                else if (f.cand[r * kCands + c].id == ids[r + 1]) drafted = q[r * kCands + c];
            }
            check(sum == 1.0f, "the probabilities of a step do not add up to exactly 1");
            check(drafted > 0.0f, "the drafted token has no probability");
        }
        f.draft(anchor, 0.0f, max_ids, max_q);      // arg-max drafts
        f.draft(anchor, 1e-5f, cold_ids, cold_q);   // a temperature near 0 drafts the same tokens until two scores are nearly equal
        for (int r = 0; r < kSteps; ++r) {
            float top = 0.0f;
            for (int c = 0; c < kCands; ++c) top = std::max(top, cold_q[r * kCands + c]);
            if (top < 0.999f) break;
            check(cold_ids[r + 1] == max_ids[r + 1], "a temperature near 0 does not give the arg-max draft");
        }
    }
}

void test_the_temperature_divides_the_scores() {
    Fixture f;
    f.count[0] = 2;                                 // the first step without the tables: only the drafter's scores count
    f.cand[0] = {0.0f, 1};
    f.cand[1] = {0.5f * std::log(3.0f), 2};
    std::fill(f.gate.begin(), f.gate.end(), 0.0f);
    std::vector<int32_t> ids;
    std::vector<float> q;
    f.draft(0, 0.5f, ids, q);
    check(std::abs(q[0] - 0.25f) < 1e-6f && std::abs(q[1] - 0.75f) < 1e-6f, "scores 0 and log(3)/2 at temperature 0.5 do not give 1/4 and 3/4");
}

void test_tokens_follow_the_probabilities(Fixture& f) {
    constexpr long kDraws = 100000;
    f.new_round();
    std::vector<int32_t> ids;
    std::vector<float> q;
    std::vector<long> seen(kCands, 0);
    for (long i = 0; i < kDraws; ++i) {             // the first step has the same context in every draw
        f.draft(3, 0.7f, ids, q);
        for (int c = 0; c < f.count[0]; ++c) seen[c] += f.cand[c].id == ids[1];
    }
    check(follows(seen, std::vector<double>(q.begin(), q.begin() + kCands), kDraws), "drafted tokens do not follow their probabilities");
}

// Two equal candidates share the 2^24 random numbers. The first and the last number of each half are rare, so look for them in a generator's stream.
void test_every_random_number_belongs_to_one_candidate() {
    Fixture f;
    f.count[0] = 2;
    f.cand[0] = {0.0f, 1};
    f.cand[1] = {0.0f, 2};
    std::fill(f.gate.begin(), f.gate.end(), 0.0f);
    std::vector<int32_t> ids;
    std::vector<float> q;
    constexpr uint32_t kHalf = 1u << 23;
    constexpr uint64_t kSeed = 54;                  // all four are among its first 4.4 million numbers
    std::mt19937_64 stream(kSeed);
    int found = 0;
    for (unsigned long long i = 0; found != 15 && i < 5000000; ++i) {
        const uint32_t u = static_cast<uint32_t>(stream() >> 40);
        const int which = u == 0 ? 1 : u == kHalf - 1 ? 2 : u == kHalf ? 4 : u == 2 * kHalf - 1 ? 8 : 0;
        if (which == 0) continue;
        found |= which;
        f.rng.seed(kSeed);
        f.rng.discard(i);                           // the draft of the first step takes this number
        f.draft(0, 1.0f, ids, q);
        check(q[0] == 0.5f && q[1] == 0.5f, "two equal candidates do not get half of the numbers each");
        check(ids[1] == (u < kHalf ? 1 : 2), "a random number at a limit goes to the wrong candidate");
    }
    check(found == 15, "the four limits were not found");
}

void test_verified_tokens_follow_the_model(Fixture& f) {
    constexpr long kDraws = 60000;
    f.new_round();
    // The model's distribution: the candidates and a few tokens that the drafter does not know.
    std::vector<double> p(kVocab, 0.0);
    double z = 0.0;
    for (int c = 0; c < kCands; ++c) z += p[f.cand[c].id] = std::exp(0.6 * f.normal(f.rng));
    for (int i = 0; i < 10; ++i) {
        double& x = p[f.rng() % kVocab];
        if (x == 0.0) z += x = 0.8;
    }
    for (double& x : p) x /= z;
    std::uniform_real_distribution<double> uniform;
    std::vector<int32_t> ids;
    std::vector<float> q;
    std::vector<long> seen(kVocab, 0);
    long accepted = 0;
    for (long i = 0; i < kDraws; ++i) {
        f.draft(3, 0.7f, ids, q);
        std::vector<double> qv(kVocab, 0.0);
        for (int c = 0; c < f.count[0]; ++c) qv[f.cand[c].id] = q[c];
        int token = ids[1];
        if (uniform(f.rng) * qv[token] < p[token]) {
            ++accepted;
        } else {
            double rest = 0.0;
            for (int t = 0; t < kVocab; ++t) rest += std::max(0.0, p[t] - qv[t]);
            double u = uniform(f.rng) * rest;
            for (int t = 0; t < kVocab; ++t) {
                const double w = std::max(0.0, p[t] - qv[t]);
                if (w <= 0.0) continue;
                token = t;
                if (u < w) break;
                u -= w;
            }
        }
        ++seen[token];
    }
    check(follows(seen, p, kDraws), "verified tokens do not follow the model");
    check(accepted > kDraws / 10 && accepted < kDraws, "the test needs accepted and rejected drafts");
}

}  // namespace

int main() {
    Fixture f;
    test_probabilities_belong_to_the_draft(f);
    test_the_temperature_divides_the_scores();
    test_tokens_follow_the_probabilities(f);
    test_verified_tokens_follow_the_model(f);
    test_every_random_number_belongs_to_one_candidate();
    std::printf(failures ? "%d checks failed\n" : "all selector tests passed\n", failures);
    return failures ? 1 : 0;
}
