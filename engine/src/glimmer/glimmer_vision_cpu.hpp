#pragma once
// engine/src/glimmer/glimmer_vision_cpu.hpp - Blocked FP32 CPU kernels for the Muse-Glimmer vision encoder.
//
// Linear layers, Q*K^T and softmax*V all run through one register-blocked tile:
//     C[m][0..32) (+)= sum_k X[m][k] * P[k][0..32)
// P is a packed panel: 32 weight rows (or keys, or value columns) interleaved per k. Each 32 x 256 block of weights is
// dequantised once into a panel in the worker's scratch and multiplied with hundreds of tokens; the weights themselves
// stay in the mmap. Tiles are 12 tokens high with AVX-512, 6 with AVX2 + FMA (chosen at run time), 4 in portable C++.
//
// Every output is one fixed chain of FP32 operations, so results do not depend on the thread count, and AVX-512 and
// AVX2 give the same bits. The portable tile differs only by rounding (no FMA).

#include "glimmer_cpu_ffn.hpp"
#include "glimmer_gguf.hpp"
#include "glimmer_host_dequant.hpp"
#include "glimmer_host_pool.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

// Apple builds do not link cpu_ffn_detect_simd() and always use the portable code.
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__APPLE__)
#define GLIMMER_VISION_X64 1
#include <immintrin.h>
#if defined(__GNUC__) || defined(__clang__)
#define GLIMMER_VISION_AVX2 __attribute__((target("avx2,fma,f16c")))
#define GLIMMER_VISION_AVX512 __attribute__((target("avx512f")))
#else // MSVC compiles these intrinsics without a per-function target
#define GLIMMER_VISION_AVX2
#define GLIMMER_VISION_AVX512
#endif
#endif

namespace strata::glimmer::vision_cpu {

inline constexpr int kPanel = 32;              // columns of one panel
inline constexpr int kDepth = 256;             // k-block; a multiple of every GGUF block size, so any format can start there
inline constexpr int kTaskTokens = 1152;       // most tokens per task of a linear layer; tasks hold whole tiles
inline constexpr int kTaskFloats = 2 << 20;    // most input floats per task: 8 MB, which all workers share in the L3 cache
inline constexpr int kTaskQueries = 24;        // attention queries per task

inline constexpr int round_up(int n, int m) noexcept { return (n + m - 1) / m * m; }

// ---- C[M][32] = (add ? C : 0) + X[M][kc] * P[kc][32] ----
using Tile = void (*)(const float* x, size_t ldx, const float* p, int kc, float* c, size_t ldc, bool add) noexcept;

template <int M>
void tile_portable(const float* x, size_t ldx, const float* p, int kc, float* c, size_t ldc, bool add) noexcept {
    for (int j = 0; j < kPanel; j += 8) {
        float acc[M][8] = {};
        for (int k = 0; k < kc; ++k) {
            const float* pk = p + static_cast<size_t>(k) * kPanel + j;
            for (int m = 0; m < M; ++m) {
                const float v = x[static_cast<size_t>(m) * ldx + k];
                for (int i = 0; i < 8; ++i) acc[m][i] += v * pk[i];
            }
        }
        for (int m = 0; m < M; ++m) {
            float* cm = c + static_cast<size_t>(m) * ldc + j;
            for (int i = 0; i < 8; ++i) cm[i] = add ? cm[i] + acc[m][i] : acc[m][i];
        }
    }
}

#if defined(GLIMMER_VISION_X64)
// Accumulators are named variables: with a vector array, GCC may spill every one of them in each iteration.
#define GLIMMER_VISION_ROWS6(F) F(0) F(1) F(2) F(3) F(4) F(5)
#define GLIMMER_VISION_ROWS12(F) GLIMMER_VISION_ROWS6(F) F(6) F(7) F(8) F(9) F(10) F(11)

template <int M>
GLIMMER_VISION_AVX2 void tile_avx2(const float* x, size_t ldx, const float* p, int kc,
                                   float* c, size_t ldc, bool add) noexcept {
    for (int j = 0; j < kPanel; j += 16) {
#define GLIMMER_VISION_ROW(i) [[maybe_unused]] __m256 a##i = _mm256_setzero_ps(), b##i = _mm256_setzero_ps();
        GLIMMER_VISION_ROWS6(GLIMMER_VISION_ROW)
#undef GLIMMER_VISION_ROW
        const float* pk = p + j;
        for (int k = 0; k < kc; ++k, pk += kPanel) {
            const __m256 p0 = _mm256_loadu_ps(pk), p1 = _mm256_loadu_ps(pk + 8);
#define GLIMMER_VISION_ROW(i)                                       \
            if constexpr (i < M) {                                  \
                const __m256 v = _mm256_set1_ps(x[i * ldx + k]);    \
                a##i = _mm256_fmadd_ps(v, p0, a##i);                \
                b##i = _mm256_fmadd_ps(v, p1, b##i);                \
            }
            GLIMMER_VISION_ROWS6(GLIMMER_VISION_ROW)
#undef GLIMMER_VISION_ROW
        }
#define GLIMMER_VISION_ROW(i)                                       \
        if constexpr (i < M) {                                      \
            float* ci = c + i * ldc + j;                            \
            if (add) {                                              \
                a##i = _mm256_add_ps(_mm256_loadu_ps(ci), a##i);    \
                b##i = _mm256_add_ps(_mm256_loadu_ps(ci + 8), b##i); \
            }                                                       \
            _mm256_storeu_ps(ci, a##i);                             \
            _mm256_storeu_ps(ci + 8, b##i);                         \
        }
        GLIMMER_VISION_ROWS6(GLIMMER_VISION_ROW)
#undef GLIMMER_VISION_ROW
    }
}

template <int M>
GLIMMER_VISION_AVX512 void tile_avx512(const float* x, size_t ldx, const float* p, int kc,
                                       float* c, size_t ldc, bool add) noexcept {
#define GLIMMER_VISION_ROW(i) [[maybe_unused]] __m512 a##i = _mm512_setzero_ps(), b##i = _mm512_setzero_ps();
    GLIMMER_VISION_ROWS12(GLIMMER_VISION_ROW)
#undef GLIMMER_VISION_ROW
    for (int k = 0; k < kc; ++k, p += kPanel) {
        const __m512 p0 = _mm512_loadu_ps(p), p1 = _mm512_loadu_ps(p + 16);
#define GLIMMER_VISION_ROW(i)                                       \
        if constexpr (i < M) {                                      \
            const __m512 v = _mm512_set1_ps(x[i * ldx + k]);        \
            a##i = _mm512_fmadd_ps(v, p0, a##i);                    \
            b##i = _mm512_fmadd_ps(v, p1, b##i);                    \
        }
        GLIMMER_VISION_ROWS12(GLIMMER_VISION_ROW)
#undef GLIMMER_VISION_ROW
    }
#define GLIMMER_VISION_ROW(i)                                       \
    if constexpr (i < M) {                                          \
        float* ci = c + i * ldc;                                    \
        if (add) {                                                  \
            a##i = _mm512_add_ps(_mm512_loadu_ps(ci), a##i);        \
            b##i = _mm512_add_ps(_mm512_loadu_ps(ci + 16), b##i);   \
        }                                                           \
        _mm512_storeu_ps(ci, a##i);                                 \
        _mm512_storeu_ps(ci + 16, b##i);                            \
    }
    GLIMMER_VISION_ROWS12(GLIMMER_VISION_ROW)
#undef GLIMMER_VISION_ROW
}
#undef GLIMMER_VISION_ROWS12
#undef GLIMMER_VISION_ROWS6

// exp(x) for x <= 0 to about 1 ulp; NaN stays NaN. Results under e^-64 = 1.6e-28 become 0: next to a largest softmax
// weight of 1 they vanish in FP32 anyway, and tiny factors would make the following products denormal and slow.
GLIMMER_VISION_AVX2 inline __m256 exp_avx2(__m256 x) noexcept {
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504f)),
                                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0x1.62e43p-1f), x); // ln 2 = 0x1.62e43p-1 - 0x1.05c61p-29
    r = _mm256_fmadd_ps(n, _mm256_set1_ps(0x1.05c61p-29f), r);
    __m256 y = _mm256_set1_ps(1.0f / 5040.0f);                        // Taylor series on |r| <= ln(2) / 2
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.0f / 720.0f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.0f / 120.0f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.0f / 24.0f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.0f / 6.0f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(0.5f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.0f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.0f));
    const __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
    return _mm256_and_ps(_mm256_mul_ps(y, _mm256_castsi256_ps(e)),
                         _mm256_cmp_ps(x, _mm256_set1_ps(-64.0f), _CMP_NLT_UQ));
}

// gelu(x) = max(x, 0) - |x| * exp(-x^2 / 2) * R(t) with t = 1 / (1 + 0.38 |x|) and R = erfc(|x| / sqrt 2) * exp(x^2 / 2) / 2,
// a minimax polynomial fitted for this file (absolute error of the fit: 1.6e-9). n is a multiple of 8.
GLIMMER_VISION_AVX2 inline void gelu_avx2(float* v, int n) noexcept {
    for (int i = 0; i < n; i += 8) {
        const __m256 x = _mm256_loadu_ps(v + i);
        const __m256 u = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), x);
        const __m256 one = _mm256_set1_ps(1.0f);
        const __m256 t = _mm256_div_ps(one, _mm256_fmadd_ps(u, _mm256_set1_ps(0.38f), one));
        __m256 r = _mm256_set1_ps(5.868908029e-02f);
        r = _mm256_fmadd_ps(r, t, _mm256_set1_ps(-2.965284052e-01f));
        r = _mm256_fmadd_ps(r, t, _mm256_set1_ps(4.811318582e-01f));
        r = _mm256_fmadd_ps(r, t, _mm256_set1_ps(-1.208550562e-01f));
        r = _mm256_fmadd_ps(r, t, _mm256_set1_ps(2.423222765e-01f));
        r = _mm256_fmadd_ps(r, t, _mm256_set1_ps(1.337558884e-01f));
        r = _mm256_fmadd_ps(r, t, _mm256_set1_ps(1.484473657e-03f));
        const __m256 e = exp_avx2(_mm256_mul_ps(_mm256_mul_ps(u, u), _mm256_set1_ps(-0.5f)));
        _mm256_storeu_ps(v + i, _mm256_fnmadd_ps(_mm256_mul_ps(u, e), r, _mm256_max_ps(x, _mm256_setzero_ps())));
    }
}

// s[0..n) -> exp(scale * s - max); returns the sum. s has room for n rounded up to 8.
GLIMMER_VISION_AVX2 inline float softmax_avx2(float* s, int n, float scale) noexcept {
    std::fill(s + n, s + round_up(n, 8), -std::numeric_limits<float>::infinity());
    alignas(32) float lane[8];
    __m256 mx = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
    for (int i = 0; i < n; i += 8) {
        const __m256 v = _mm256_mul_ps(_mm256_loadu_ps(s + i), _mm256_set1_ps(scale));
        _mm256_storeu_ps(s + i, v);
        mx = _mm256_max_ps(v, mx);
    }
    _mm256_store_ps(lane, mx);
    mx = _mm256_set1_ps(*std::max_element(lane, lane + 8));
    __m256 sum = _mm256_setzero_ps();
    for (int i = 0; i < n; i += 8) {
        const __m256 e = exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(s + i), mx));
        _mm256_storeu_ps(s + i, e);
        sum = _mm256_add_ps(sum, e);
    }
    _mm256_store_ps(lane, sum);
    return ((lane[0] + lane[1]) + (lane[2] + lane[3])) + ((lane[4] + lane[5]) + (lane[6] + lane[7]));
}

// dst[k * 32 + i] = src[i * ld + k] for i in [0, 8): eight rows become eight panel columns.
GLIMMER_VISION_AVX2 inline void interleave8_avx2(const float* src, size_t ld, int kc, float* dst) noexcept {
    int k = 0;
    for (; k + 4 <= kc; k += 4, dst += 4 * kPanel) {
        const float* s = src + k;
        const __m256 r0 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(s)), _mm_loadu_ps(s + 4 * ld), 1);
        const __m256 r1 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(s + ld)), _mm_loadu_ps(s + 5 * ld), 1);
        const __m256 r2 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(s + 2 * ld)), _mm_loadu_ps(s + 6 * ld), 1);
        const __m256 r3 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(s + 3 * ld)), _mm_loadu_ps(s + 7 * ld), 1);
        const __m256 t0 = _mm256_unpacklo_ps(r0, r1), t1 = _mm256_unpackhi_ps(r0, r1);
        const __m256 t2 = _mm256_unpacklo_ps(r2, r3), t3 = _mm256_unpackhi_ps(r2, r3);
        _mm256_storeu_ps(dst, _mm256_shuffle_ps(t0, t2, 0x44));
        _mm256_storeu_ps(dst + kPanel, _mm256_shuffle_ps(t0, t2, 0xEE));
        _mm256_storeu_ps(dst + 2 * kPanel, _mm256_shuffle_ps(t1, t3, 0x44));
        _mm256_storeu_ps(dst + 3 * kPanel, _mm256_shuffle_ps(t1, t3, 0xEE));
    }
    for (; k < kc; ++k, dst += kPanel) {
        for (int i = 0; i < 8; ++i) dst[i] = src[static_cast<size_t>(i) * ld + k];
    }
}

GLIMMER_VISION_AVX2 inline void dequant_avx2(int qtype, const uint8_t* src, float* dst, int n) noexcept {
    int i = 0;
    if (qtype == kQTypeQ8_0) {
        for (; i + 32 <= n; i += 32, src += 34) {
            const __m256 d = _mm256_set1_ps(fp16_bits_to_f32(rd_u16_le(src)));
            for (int j = 0; j < 32; j += 8) {
                const __m128i q = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + 2 + j));
                _mm256_storeu_ps(dst + i + j, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q)), d));
            }
        }
    } else if (qtype == kQTypeF16) {
        for (; i + 8 <= n; i += 8, src += 16) {
            _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src))));
        }
    }
    dequant_row(qtype, src, dst + i, n - i);
}

inline constexpr Tile kTilesAvx2[] = {tile_avx2<1>, tile_avx2<2>, tile_avx2<3>, tile_avx2<4>, tile_avx2<5>, tile_avx2<6>};
inline constexpr Tile kTilesAvx512[] = {tile_avx512<1>, tile_avx512<2>,  tile_avx512<3>,  tile_avx512<4>,
                                        tile_avx512<5>, tile_avx512<6>,  tile_avx512<7>,  tile_avx512<8>,
                                        tile_avx512<9>, tile_avx512<10>, tile_avx512<11>, tile_avx512<12>};
#endif
inline constexpr Tile kTilesPortable[] = {tile_portable<1>, tile_portable<2>, tile_portable<3>, tile_portable<4>};

// Floats needed for the packed keys (or values) of one attention call.
inline size_t panel_floats(int T, int n_head, int head_dim) noexcept {
    return static_cast<size_t>(n_head) * round_up(T, kPanel) * round_up(head_dim, kPanel);
}

// Worker threads plus per-worker scratch for one encode. Calls must come from one thread at a time.
class VisionCpu {
public:
    // n_threads includes the caller; max_tokens and head_dim bound the attention scratch.
    VisionCpu(int n_threads, int max_tokens, int head_dim)
        : pool_(n_threads, /*pin_threads=*/false),
          stride_(round_up(std::max(kPanel * (kDepth + kTaskTokens),
                                    kTaskQueries * (round_up(max_tokens, kPanel) + round_up(head_dim, kPanel))), 16)),
          scratch_(stride_ * pool_.num_workers() + 15) {
#if defined(GLIMMER_VISION_X64)
        const CpuSimdLevel simd = cpu_ffn_detect_simd();
        avx2_ = simd != CpuSimdLevel::Base;
        if (simd == CpuSimdLevel::Avx512Vnni) {
            tiles_ = kTilesAvx512;
            tile_rows_ = 12;
        } else if (avx2_) {
            tiles_ = kTilesAvx2;
            tile_rows_ = 6;
        }
#endif
    }

    // Calls fn(i, worker) for every i in [0, n); a free worker takes the next i. fn must not throw.
    template <class Fn>
    void parallel_for(int n, const Fn& fn) {
        std::atomic<int> next{0};
        pool_.dispatch(HostJobTag{}, [&](int worker, int) {
            for (int i; (i = next.fetch_add(1, std::memory_order_relaxed)) < n;) fn(i, worker);
        });
    }

    // y[T][n_out] = x[T][n_in] * W^T + bias, optionally followed by GELU.
    void linear(const CpuMatrixView& w, const float* bias, const float* x, float* y, int T, bool gelu) {
        const size_t K = w.n_in, N = w.n_out;
        check_format(w);
        // One task multiplies one panel of weights with a block of tokens. Large blocks spread the cost of dequantising
        // (it should serve about 100 tokens or more), but the cache and about four tasks per worker limit them.
        const int panels = (w.n_out + kPanel - 1) / kPanel;
        const int most = std::clamp(kTaskFloats / w.n_in / 12 * 12, 12, kTaskTokens);
        const int balanced = (4 * pool_.num_workers() + panels - 1) / panels;
        const int splits = std::max({1, (T + most - 1) / most, std::min(balanced, T / 96)});
        const int tokens = round_up((T + splits - 1) / splits, 12), blocks = (T + tokens - 1) / tokens;
        parallel_for(panels * blocks, [&](int task, int worker) {
            float* panel = scratch(worker);
            float* acc = panel + kPanel * kDepth;
            const int n0 = task % panels * kPanel, nr = std::min(kPanel, w.n_out - n0);
            const int t0 = task / panels * tokens, nt = std::min(tokens, T - t0);
            for (int k0 = 0; k0 < w.n_in; k0 += kDepth) {
                const int kc = std::min(kDepth, w.n_in - k0);
                pack_weights(w, n0, nr, k0, kc, panel);
                for (int t = 0; t < nt; t += tile_rows_) {
                    tile(nt - t)(x + (t0 + t) * K + k0, K, panel, kc, acc + t * kPanel, kPanel, k0 > 0);
                }
            }
            for (int t = 0; t < nt; ++t) {
                float* a = acc + t * kPanel;
                if (bias) {
                    for (int i = 0; i < nr; ++i) a[i] += bias[n0 + i];
                }
                if (gelu) gelu_row(a, nr);
                std::memcpy(y + (t0 + t) * N + n0, a, nr * sizeof(float));
            }
        });
    }

    void gelu(float* y, int T, int N) {
        parallel_for(T, [&](int t, int) { gelu_row(y + static_cast<size_t>(t) * N, N); });
    }

    // Bidirectional multi-head attention: out = softmax(scale * q * k^T) * v for each head of D = H / n_head columns;
    // q, k, v and out are [T][H]. k_panels and v_panels hold packed copies of k and v, panel_floats(T, n_head, D) each.
    void attention(const float* q, const float* k, const float* v, float* out, float* k_panels, float* v_panels,
                   int T, size_t H, int n_head, float scale) {
        const int D = static_cast<int>(H) / n_head;
        const size_t head_floats = panel_floats(T, 1, D), lds = round_up(T, kPanel), ldo = round_up(D, kPanel);
        parallel_for(n_head, [&](int h, int) {
            const float *kh = k + h * D, *vh = v + h * D;
            float *kp = k_panels + h * head_floats, *vp = v_panels + h * head_floats;
            for (int j = 0; j < T; j += kPanel) pack_rows(kh + j * H, H, std::min(kPanel, T - j), D, kp + static_cast<size_t>(j) * D);
            for (int d = 0; d < D; d += kPanel) {
                const int nd = std::min(kPanel, D - d);
                for (int j = 0; j < T; ++j, vp += kPanel) {
                    std::memcpy(vp, vh + j * H + d, nd * sizeof(float));
                    std::fill(vp + nd, vp + kPanel, 0.0f);
                }
            }
        });
        const int query_blocks = (T + kTaskQueries - 1) / kTaskQueries;
        parallel_for(n_head * query_blocks, [&](int task, int worker) {
            const int h = task / query_blocks, t0 = task % query_blocks * kTaskQueries, nt = std::min(kTaskQueries, T - t0);
            const float* qh = q + t0 * H + h * D;
            const float *kp = k_panels + h * head_floats, *vp = v_panels + h * head_floats;
            float* s = scratch(worker);            // [nt][lds] scores, then unnormalised weights
            float* o = s + kTaskQueries * lds;     // [nt][ldo] weights * values
            float inv_sum[kTaskQueries];
            for (int j = 0; j < T; j += kPanel) {
                for (int t = 0; t < nt; t += tile_rows_) {
                    tile(nt - t)(qh + t * H, H, kp + static_cast<size_t>(j) * D, D, s + t * lds + j, lds, false);
                }
            }
            for (int t = 0; t < nt; ++t) inv_sum[t] = 1.0f / softmax_row(s + t * lds, T, scale);
            for (int j = 0; j < T; j += kDepth) {
                for (int d = 0; d < D; d += kPanel) {
                    const float* p = vp + static_cast<size_t>(d) * T + static_cast<size_t>(j) * kPanel;
                    for (int t = 0; t < nt; t += tile_rows_) {
                        tile(nt - t)(s + t * lds + j, lds, p, std::min(kDepth, T - j), o + t * ldo + d, ldo, j > 0);
                    }
                }
            }
            for (int t = 0; t < nt; ++t) {
                float* dst = out + (t0 + t) * H + h * D;
                for (int d = 0; d < D; ++d) dst[d] = o[t * ldo + d] * inv_sum[t];
            }
        });
    }

private:
    Tile tile(int rows_left) const noexcept { return tiles_[std::min(tile_rows_, rows_left) - 1]; }

    float* scratch(int worker) noexcept {
        const auto base = (reinterpret_cast<uintptr_t>(scratch_.data()) + 63) & ~static_cast<uintptr_t>(63);
        return reinterpret_cast<float*>(base) + worker * stride_;
    }

    // Workers must not throw, so anything dequant_row cannot read is refused here.
    static void check_format(const CpuMatrixView& w) {
        int elems = 0, bytes = 0;
        const uint8_t block[512] = {};
        float out[256];
        if (!qtype_block_geometry(w.qtype, elems, bytes) || kDepth % elems != 0 || w.n_in % elems != 0 ||
            !dequant_row(w.qtype, block, out, elems)) {
            throw std::runtime_error("Unsupported vision weight qtype: " + std::to_string(w.qtype));
        }
    }

    // Interleaves nr <= 32 rows of kc floats into one panel; missing rows become zero columns.
    void pack_rows(const float* src, size_t ld, int nr, int kc, float* panel) const noexcept {
        int r = 0;
#if defined(GLIMMER_VISION_X64)
        if (avx2_) {
            for (; r + 8 <= nr; r += 8) interleave8_avx2(src + r * ld, ld, kc, panel + r);
        }
#endif
        for (; r < kPanel; ++r) {
            for (int k = 0; k < kc; ++k) panel[k * kPanel + r] = r < nr ? src[r * ld + k] : 0.0f;
        }
    }

    // Dequantises W[n0 .. n0 + nr)[k0 .. k0 + kc) into one panel.
    void pack_weights(const CpuMatrixView& w, int n0, int nr, int k0, int kc, float* panel) const noexcept {
        alignas(64) float rows[kPanel * kDepth];
        const uint8_t* src = static_cast<const uint8_t*>(w.data) + n0 * w.row_bytes + qtype_row_bytes(w.qtype, k0);
        for (int r = 0; r < nr; ++r, src += w.row_bytes) {
#if defined(GLIMMER_VISION_X64)
            if (avx2_) {
                dequant_avx2(w.qtype, src, rows + r * kDepth, kc);
                continue;
            }
#endif
            dequant_row(w.qtype, src, rows + r * kDepth, kc);
        }
        pack_rows(rows, kDepth, nr, kc, panel);
    }

    void gelu_row(float* v, int n) const noexcept {
#if defined(GLIMMER_VISION_X64)
        if (avx2_) {
            const int whole = n / 8 * 8;
            gelu_avx2(v, whole);
            if (whole < n) {
                float tail[8] = {};
                std::memcpy(tail, v + whole, (n - whole) * sizeof(float));
                gelu_avx2(tail, 8);
                std::memcpy(v + whole, tail, (n - whole) * sizeof(float));
            }
            return;
        }
#endif
        for (int i = 0; i < n; ++i) v[i] = 0.5f * v[i] * (1.0f + std::erff(v[i] * 0.70710678118654752440f));
    }

    // s -> exp(scale * s - max); returns the sum.
    float softmax_row(float* s, int n, float scale) const noexcept {
#if defined(GLIMMER_VISION_X64)
        if (avx2_) return softmax_avx2(s, n, scale);
#endif
        float mx = -std::numeric_limits<float>::infinity(), sum = 0.0f;
        for (int i = 0; i < n; ++i) mx = std::max(mx, s[i] *= scale);
        for (int i = 0; i < n; ++i) sum += s[i] = std::exp(s[i] - mx);
        return sum;
    }

    HostFfnPool pool_;
    const Tile* tiles_ = kTilesPortable;
    int tile_rows_ = 4;
    [[maybe_unused]] bool avx2_ = false;
    size_t stride_; // floats per worker
    std::vector<float> scratch_;
};

} // namespace strata::glimmer::vision_cpu
