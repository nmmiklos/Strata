// engine/src/glimmer/tests/glimmer_vision_cpu_tests.cpp
// Host tests of the blocked kernels in glimmer_vision_cpu.hpp against a plain double precision calculation. No GPU and no model needed.
//
// Every code path this CPU can run is tested: portable, AVX2, AVX-512. The shapes put a remainder at every blocking step: tokens per tile, tokens
// per task, 32 columns per panel, 256 inputs per block, 8 values per GELU vector, 24 queries per attention task.

#include "../glimmer_vision_cpu.hpp"

#include <cstdio>
#include <random>

namespace {
strata::glimmer::CpuSimdLevel level = strata::glimmer::CpuSimdLevel::Base;
}
// This program does not link glimmer_cpu_ffn_base.cpp: it chooses the code path itself.
strata::glimmer::CpuSimdLevel strata::glimmer::cpu_ffn_detect_simd() noexcept { return level; }

namespace {

using namespace strata::glimmer;
using namespace strata::glimmer::vision_cpu;

int failures = 0;
void check(bool ok, const char* what, int a = 0, int b = 0, int c = 0) {
    if (ok) return;
    if (++failures <= 20) std::printf("FAILED: %s (%d %d %d), path %d\n", what, a, b, c, static_cast<int>(level));
}

bool host_can(CpuSimdLevel l) {
    if (l == CpuSimdLevel::Base) return true;
#if defined(GLIMMER_VISION_X64) && (defined(__GNUC__) || defined(__clang__))
    if (l == CpuSimdLevel::Avx2) return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx2");
#else
    return false;
#endif
}

// Values with a canary on both sides, so that a store outside the row shows.
struct Values {
    std::vector<float> v;
    explicit Values(size_t n, uint32_t seed = 0) : v(n + 2, -12345.0f) {
        std::mt19937 rng(seed);
        for (size_t i = 0; i < n; ++i) v[i + 1] = seed ? static_cast<float>(static_cast<int>(rng() % 2001) - 1000) * 1e-3f : 0.0f;
    }
    float* p() { return v.data() + 1; }
    bool intact() const { return v.front() == -12345.0f && v.back() == -12345.0f; }
};

// Weight rows of any format the encoder reads, and the same values as floats.
struct Weights {
    std::vector<uint8_t> bytes;
    std::vector<float> values;
    CpuMatrixView view;
    Weights(int qtype, int n_out, int n_in, uint32_t seed) : values(static_cast<size_t>(n_out) * n_in) {
        const size_t row = qtype_row_bytes(qtype, n_in);
        bytes.resize(row * n_out);
        std::mt19937 rng(seed);
        if (qtype == kQTypeF32) {
            for (int i = 0; i < n_out * n_in; ++i) values[static_cast<size_t>(i)] = static_cast<float>(static_cast<int>(rng() % 2001) - 1000) * 1e-3f;
            std::memcpy(bytes.data(), values.data(), bytes.size());
        } else {
            for (int r = 0; r < n_out; ++r) {
                uint8_t* at = bytes.data() + r * row;
                for (size_t i = 0; i < row; ++i) at[i] = static_cast<uint8_t>(rng());
                const size_t step = qtype == kQTypeQ8_0 ? 34 : 2;     // the scale of a block (0.004 to 0.008), or every value (below 2)
                for (size_t i = 0; i < row; i += step) at[i + 1] = qtype == kQTypeQ8_0 ? static_cast<uint8_t>(0x1C + rng() % 4) : static_cast<uint8_t>(0x38 + rng() % 8);
                dequant_row(qtype, at, values.data() + static_cast<size_t>(r) * n_in, n_in);
            }
        }
        view = {bytes.data(), qtype, n_in, n_out, row};
    }
};

std::vector<float> linear(VisionCpu& cpu, int qtype, int T, int N, int K) {
    Weights w(qtype, N, K, 100u + N);
    Values x(static_cast<size_t>(T) * K, 1), y(static_cast<size_t>(T) * N), bias(N, 2);
    std::vector<float> all;
    for (int pass = 0; pass < 4; ++pass) {
        const bool gelu = pass & 1;
        const float* b = pass < 2 ? bias.p() : nullptr;           // the patch embedding and the projector have no bias
        cpu.linear(w.view, b, x.p(), y.p(), T, gelu);
        for (int t = 0; t < T; ++t) {
            for (int n = 0; n < N; ++n) {
                double s = b ? b[n] : 0.0, size = std::fabs(s);
                for (int k = 0; k < K; ++k) {
                    const double v = static_cast<double>(x.p()[static_cast<size_t>(t) * K + k]) * w.values[static_cast<size_t>(n) * K + k];
                    s += v;
                    size += std::fabs(v);
                }
                if (gelu) s *= 0.5 * (1.0 + std::erf(s / std::sqrt(2.0)));
                check(std::fabs(y.p()[static_cast<size_t>(t) * N + n] - s) <= 1e-6 * (1.0 + size),
                      b ? (gelu ? "linear + GELU" : "linear") : (gelu ? "linear + GELU, no bias" : "linear, no bias"), T, N, K);
            }
        }
        all.insert(all.end(), y.p(), y.p() + static_cast<size_t>(T) * N);
    }
    x.p()[K - 1] = std::numeric_limits<float>::quiet_NaN();      // must reach every output of token 0 and no other token
    cpu.linear(w.view, nullptr, x.p(), y.p(), T, false);
    for (int i = 0; i < T * N; ++i) check(std::isnan(y.p()[i]) == (i < N), "linear: a NaN in token 0", T, N, K);
    check(x.intact() && y.intact() && bias.intact(), "linear: wrote outside its rows", T, N, K);
    return all;
}

std::vector<float> attention(VisionCpu& cpu, int T, int heads, int D) {
    const int H = heads * D;
    const size_t n = static_cast<size_t>(T) * H, np = panel_floats(T, heads, D);
    Values q(n, 1), k(n, 2), v(n, 3), out(n), kp(np), vp(np);
    const float scale = 0.7f;
    cpu.attention(q.p(), k.p(), v.p(), out.p(), kp.p(), vp.p(), T, static_cast<size_t>(H), heads, scale);
    std::vector<double> weight(static_cast<size_t>(T));
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < heads; ++h) {
            double sum = 0;
            for (int j = 0; j < T; ++j) {
                double dot = 0;
                for (int d = h * D; d < (h + 1) * D; ++d) dot += static_cast<double>(q.p()[t * H + d]) * k.p()[j * H + d];
                sum += weight[static_cast<size_t>(j)] = std::exp(dot * scale);
            }
            for (int d = h * D; d < (h + 1) * D; ++d) {
                double want = 0;
                for (int j = 0; j < T; ++j) want += weight[static_cast<size_t>(j)] * v.p()[j * H + d];
                check(std::fabs(out.p()[t * H + d] - want / sum) <= 5e-6, "attention", T, heads, D);
            }
        }
    }
    std::vector<float> all(out.p(), out.p() + n);
    q.p()[D] = std::numeric_limits<float>::quiet_NaN();           // token 0, the second head
    cpu.attention(q.p(), k.p(), v.p(), out.p(), kp.p(), vp.p(), T, static_cast<size_t>(H), heads, scale);
    for (int i = 0; i < static_cast<int>(n); ++i) check(std::isnan(out.p()[i]) == (i >= D && i < 2 * D), "attention: a NaN in one query", T, heads, D);
    check(q.intact() && k.intact() && v.intact() && out.intact() && kp.intact() && vp.intact(), "attention: wrote outside its rows", T, heads, D);
    return all;
}

// GELU itself, closer than the linear layers can check it (their tolerance grows with the size of the sum).
std::vector<float> gelu_alone(VisionCpu& cpu, int T, int N) {
    Values y(static_cast<size_t>(T) * N);
    std::vector<double> x(static_cast<size_t>(T) * N);
    for (size_t i = 0; i < x.size(); ++i) {
        y.p()[i] = static_cast<float>(-12.0 + 24.0 * static_cast<double>((i * 7919) % 4801) / 4800.0);
        x[i] = y.p()[i];
    }
    cpu.gelu(y.p(), T, N);
    for (size_t i = 0; i < x.size(); ++i) {
        const double want = 0.5 * x[i] * std::erfc(-x[i] / std::sqrt(2.0));
        check(std::fabs(y.p()[i] - want) <= 4e-7 * (1.0 + std::fabs(x[i])), "gelu()", T, N, static_cast<int>(i));
    }
    check(y.intact(), "gelu(): wrote outside its rows", T, N);
    return {y.p(), y.p() + x.size()};
}

// Attention with chosen scores: key `at` scores `gap` more than every other key, in every query. scale is 1, so the scores are exact.
std::vector<float> attention_scores(VisionCpu& cpu, int T, int at, float gap, bool big_wins) {
    const int D = 8;
    const size_t n = static_cast<size_t>(T) * D, np = panel_floats(T, 1, D);
    Values q(n), k(n), v(n), out(n), kp(np), vp(np);
    for (int t = 0; t < T; ++t) {
        q.p()[t * D] = 1.0f;
        for (int d = 0; d < D; ++d) v.p()[t * D + d] = t == at ? (big_wins ? 0.5f : 0.0f) : 1.0f;
    }
    k.p()[at * D] = gap;
    cpu.attention(q.p(), k.p(), v.p(), out.p(), kp.p(), vp.p(), T, static_cast<size_t>(D), 1, 1.0f);
    // big_wins: the answer is the value of the key with the large score, however large it is (exp must not overflow).
    // Otherwise that key has value 0 and the others, all with weight e^-gap, give the answer: small weights must not get lost.
    const double others = (T - 1) * std::exp(-static_cast<double>(gap));
    const double want = big_wins ? (0.5 + others) / (1.0 + others) : others / (1.0 + others);
    for (size_t i = 0; i < n; ++i) {
        check(std::fabs(out.p()[i] - want) <= 2e-5 * want, big_wins ? "attention: one large score" : "attention: small weights", T, at, static_cast<int>(gap));
    }
    check(out.intact() && kp.intact() && vp.intact(), "attention: wrote outside its rows", T, at);
    return {out.p(), out.p() + n};
}

// A NaN in one key must reach every query of its head and no other head.
void attention_nan_key(VisionCpu& cpu, int T) {
    const int heads = 2, D = 8, H = heads * D;
    const size_t n = static_cast<size_t>(T) * H, np = panel_floats(T, heads, D);
    Values q(n, 1), k(n, 2), v(n, 3), out(n), kp(np), vp(np);
    k.p()[(T / 2) * H + D + 3] = std::numeric_limits<float>::quiet_NaN();     // the second head
    cpu.attention(q.p(), k.p(), v.p(), out.p(), kp.p(), vp.p(), T, static_cast<size_t>(H), heads, 0.7f);
    for (int i = 0; i < static_cast<int>(n); ++i) check(std::isnan(out.p()[i]) == (i % H >= D), "attention: a NaN in one key", T, i);
}

std::vector<float> everything(int threads) {
    VisionCpu cpu(threads, 600, 65);
    std::vector<float> all;
    auto add = [&all](const std::vector<float>& v) { all.insert(all.end(), v.begin(), v.end()); };
    for (int T = 1; T <= 26; ++T) add(linear(cpu, kQTypeF32, T, 31 + T % 4, 255 + T % 5));
    for (int T : {95, 97, 193, 1151, 1153}) add(linear(cpu, kQTypeF32, T, 3, 33));
    for (int N : {1, 7, 8, 9, 64, 65}) add(linear(cpu, kQTypeF32, 13, N, 40));
    for (int qtype : {kQTypeF16, kQTypeQ8_0, kQTypeBF16}) {
        add(linear(cpu, qtype, 13, 33, 288));
        add(linear(cpu, qtype, 5, 70, 512));
    }
    for (int T : {1, 7, 23, 24, 25, 31, 33, 255, 256, 257, 513}) add(attention(cpu, T, 2, 33));
    for (int D : {1, 7, 8, 31, 32, 63, 64, 65}) add(attention(cpu, 27, 3, D));
    for (int N : {1, 7, 8, 9, 33}) add(gelu_alone(cpu, 5, N));
    for (int T : {2, 13, 513}) {
        for (int at : {0, 5, T - 4}) {
            if (at < 0 || at >= T) continue;
            for (float gap : {100.0f, 200.0f, 2000.0f}) add(attention_scores(cpu, T, at, gap, true));
            for (float gap : {0.34375f, 1.0f, 13.0f, 30.0f, 60.0f}) add(attention_scores(cpu, T, at, gap, false));
        }
        attention_nan_key(cpu, T);
    }
    {
        // As the encoder makes it for a large image: here the attention, not the linear layers, decides the size of the scratch.
        VisionCpu large(threads, 1825, 65);
        add(attention(large, 1825, 1, 65));
    }
    for (int n : {0, 1, 7, 1023}) {
        std::vector<std::atomic<int>> hits(static_cast<size_t>(n));
        cpu.parallel_for(n, [&](int i, int) { hits[static_cast<size_t>(i)]++; });
        for (auto& h : hits) check(h.load() == 1, "parallel_for: every task once", n);
    }
    return all;
}

} // namespace

int main() {
    std::vector<float> avx2;
    int paths = 0;
    for (CpuSimdLevel l : {CpuSimdLevel::Base, CpuSimdLevel::Avx2, CpuSimdLevel::Avx512Vnni}) {
        if (!host_can(l)) continue;
        level = l;
        ++paths;
        const std::vector<float> one = everything(1);
        check(one == everything(3), "the results depend on the thread count");
        if (l == CpuSimdLevel::Avx2) avx2 = one;
        if (l == CpuSimdLevel::Avx512Vnni) check(one == avx2, "AVX-512 and AVX2 differ");
    }
    std::printf(failures ? "[glimmer_vision_cpu_tests] %d FAILED, %d code paths\n" : "[glimmer_vision_cpu_tests] ALL PASSED (%d), %d code paths\n", failures, paths);
    return failures ? 1 : 0;
}
