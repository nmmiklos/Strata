#pragma once
// Two or three weight matrices with the same input in one kernel launch, for decode and verify (T = 4..16) on RDNA4: Q + (K+V) + gate, FFN gate + up,
// and Q + K + V of the drafter.
//
// With a launch per matrix, Q, K+V and gate each need a second one (split of K plus reduce) to fill the GPU.  Together they fill it without a
// split: 64 + 16 + 64 work-groups of 4 waves for a 6,656-wide model with 32 heads.  All work-groups run the same number of steps.
//
//   - The format is chosen per work-group.  The evaluators are the ones of glimmer_hip_wmma.cuh, called in the same order, so the results of all
//     formats except Q8_0 are bit-identical to k_hip_wmma_q256 / k_hip_wmma_q64 without split-K.
//   - Weights and input of the next step are loaded while the current one is evaluated.  k_hip_wmma_q256 loads the input after the barrier and
//     waits for it in every step; the Q8_0 and Q2_0 kernels load both that way.
//   - Q8_0 has twice the bytes per weight, so a pair of waves shares 16 rows and each wave takes 128 of the 256 columns of a step.
//
// Formats: 8 (Q8_0), 10 (Q2_K), 11 (Q3_K), 12 (Q4_K), 23 (IQ4_XS), 42 (Q2_0), 50..53 (repacked IQ).  For anything else launch() returns false and
// the caller uses its separate launches.

#include "glimmer_hip_wmma.cuh"

namespace strata::glimmer::hip_fused {

namespace hw = ::strata::glimmer::hip_wmma::detail;

struct Mat {
    const void* w = nullptr;  // weights, n rows
    float* y = nullptr;       // output, T x n
    int qtype = 0;
    int n = 0;
};

// Bytes per row that one wave stages in one step, and what the evaluator needs besides the int8 input and its scale.
template <int QT> struct Fmt {
    static constexpr int kBytes = hw::Quant256Traits<QT>::kBlockBytes, kStep = kBytes;
    static constexpr bool kXs32 = hw::Quant256Traits<QT>::kNeedsXs32, kXs16 = hw::Quant256Traits<QT>::kNeedsXs16, kPairs = false;
};
template <> struct Fmt<42> { static constexpr int kBytes = 72, kStep = 72; static constexpr bool kXs32 = false, kXs16 = false, kPairs = false; };
template <> struct Fmt<8> { static constexpr int kBytes = 136, kStep = 272; static constexpr bool kXs32 = false, kXs16 = false, kPairs = true; };

constexpr int kStrideWords = 37;  // the largest row in group memory: Q4_K, 144 B, odd number of words

#if GLIMMER_HIP_IS_GFX12
struct XBuf { uint32_t ds, q[8]; };  // one block of 32 columns: {fp16 scale, fp16 sum}, 32 x int8

// Marks the whole register as used here. Without it LLVM puts other values into the unused half of `v` while its load is still running, and that
// makes the wave wait for the load before the evaluation instead of after it.
__device__ __forceinline__ void keep_whole(uint32_t& v) {
    __asm__ volatile("" : "+v"(v));
}

template <int QT>
__device__ __forceinline__ void eval_step(const uint8_t* row, hw::f32x8_t (&acc)[1], const int8_t (&s_xq)[16][hw::kXqRowBytes], const float (&s_dx)[8][16],
                                          const float (&s_xs32)[8][16], const float (&s_xs16)[16][16], int l16, int hi, int half) {
    if constexpr (QT == 8) {
        const int off = hi * 8;
#pragma nounroll
        for (int sb = 0; sb < 4; ++sb) {
            const uint8_t* p = row + sb * 34;
            hw::accum_sub32<1, false>(acc, s_xq, s_dx, s_xs32, half * 4 + sb, l16, hi,
                hw::WmmaS8::pack2(static_cast<int>(hw::lds_u32_a2(p + 2 + off)), static_cast<int>(hw::lds_u32_a2(p + 6 + off))),
                hw::WmmaS8::pack2(static_cast<int>(hw::lds_u32_a2(p + 18 + off)), static_cast<int>(hw::lds_u32_a2(p + 22 + off))),
                hw::lds_f16(p), 0.0f);
        }
    } else if constexpr (QT == 42) {
#pragma nounroll
        for (int sb = 0; sb < 8; ++sb) {
            const uint8_t* p = row + (sb >> 1) * 18;
            const uint32_t a = hw::lds_u32_a2(p + 2 + (sb & 1) * 8) >> (hi * 16), b = hw::lds_u32_a2(p + 6 + (sb & 1) * 8) >> (hi * 16);
            hw::accum_sub32<1, false>(acc, s_xq, s_dx, s_xs32, sb, l16, hi,
                hw::WmmaS8::pack2(hw::unpack_q2_0_4(static_cast<uint8_t>(a & 0xFFu)), hw::unpack_q2_0_4(static_cast<uint8_t>((a >> 8) & 0xFFu))),
                hw::WmmaS8::pack2(hw::unpack_q2_0_4(static_cast<uint8_t>(b & 0xFFu)), hw::unpack_q2_0_4(static_cast<uint8_t>((b >> 8) & 0xFFu))),
                hw::lds_f16(p), 0.0f);
        }
    } else {
        hw::eval_sb256_lds<QT, 1>(row, acc, s_xq, s_dx, s_xs32, s_xs16, l16, hi);
    }
}

template <int QT>
__device__ __forceinline__ void run(const uint8_t* weights, float* y, int N, int block, const hw::Q81Block* xq, int K, int T,
                                    int8_t (&s_xq)[16][hw::kXqRowBytes], float (&s_dx)[8][16], float (&s_xs32)[8][16], float (&s_xs16)[16][16],
                                    uint32_t* s_w_all) {
    using F = Fmt<QT>;
    constexpr int kWords = ((F::kBytes + 3) / 4) | 1;
    static_assert(kWords <= kStrideWords);
    const int tid = static_cast<int>(threadIdx.x), wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int group = F::kPairs ? (wave >> 1) : wave, half = F::kPairs ? (wave & 1) : 0;
    const int n0 = block * (F::kPairs ? 32 : 64) + group * 16, row = n0 + l16;
    const int steps = K >> 8, nb32 = K >> 5;

    // Each lane stages one 4-byte column of 8 rows per 64-byte pass.  In the last, partial pass the lanes without a column of their own repeat the
    // last word (same cache line, same value), so there is no branch.  Offsets are 32-bit and constant; only the uniform base moves with the step.
    constexpr int kFull = F::kBytes / 64, kRem = F::kBytes - kFull * 64, kLast = (kRem + 3) / 4 - 1;
    static_assert(kFull >= 1 && kRem >= 4);
    const int col = lane & 15;
    const uint32_t row_bytes = static_cast<uint32_t>(steps) * F::kStep;
    uint32_t off_full[8], off_tail[8];
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const uint32_t r = static_cast<uint32_t>(min(n0 + p * 2 + hi, N - 1)) * row_bytes + static_cast<uint32_t>(half * F::kBytes);
        off_full[p] = r + static_cast<uint32_t>(col * 4);
        off_tail[p] = r + static_cast<uint32_t>(min(col * 4, kRem - 4));
    }
    uint32_t* const s_full = s_w_all + (wave * 16 + hi) * kWords + col;
    uint32_t* const s_tail = s_w_all + (wave * 16 + hi) * kWords + kFull * 16 + min(col, kLast);
    const uint32_t* const s_row = s_w_all + (wave * 16 + l16) * kWords;

    // 128 lanes = 16 tokens x 8 blocks of 32 columns.  Tokens past T read the last valid one and get scale 0.
    const int tk = tid >> 3, b32 = tid & 7;
    const float tk_on = tk < T ? 1.0f : 0.0f;  // a factor, not a branch: every loaded word must be consumed in every step
    const uint32_t off_x = static_cast<uint32_t>(min(tk, T - 1) * nb32 + b32) * static_cast<uint32_t>(sizeof(hw::Q81Block));

    uint32_t wfull[8][kFull], wtail[8];
    XBuf xbuf;
    auto prefetch = [&](int s) {
        const uint8_t* const base = weights + static_cast<size_t>(s) * F::kStep;
#pragma unroll
        for (int f = 0; f < kFull; ++f)
#pragma unroll
            for (int p = 0; p < 8; ++p) wfull[p][f] = hw::ld_g_u32_a2(base + off_full[p] + f * 64);
#pragma unroll
        for (int p = 0; p < 8; ++p) wtail[p] = hw::ld_g_u32_a2(base + off_tail[p] + kFull * 64);
        const uint8_t* const xb = reinterpret_cast<const uint8_t*>(xq + static_cast<size_t>(s) * 8);
        const uint32_t* const q = reinterpret_cast<const uint32_t*>(xb + off_x);
        xbuf.ds = __ldg(q);
#pragma unroll
        for (int i = 0; i < 8; ++i) xbuf.q[i] = __ldg(q + 1 + i);
    };
    auto commit = [&]() {
#pragma unroll
        for (int p = 0; p < 8; ++p) {
#pragma unroll
            for (int f = 0; f < kFull; ++f) s_full[p * 2 * kWords + f * 16] = wfull[p][f];
            // A row of 4n + 2 bytes: its last word was loaded together with the 2 bytes before it.
            s_tail[p * 2 * kWords] = (kRem & 3) == 2 && col >= kLast ? wtail[p] >> 16 : wtail[p];
        }
        keep_whole(xbuf.ds);
        const float dx = tk_on * __half2float(__ushort_as_half(static_cast<unsigned short>(xbuf.ds & 0xFFFFu)));
        s_dx[b32][tk] = dx;
        if constexpr (F::kXs32) s_xs32[b32][tk] = tk_on * __half2float(__ushort_as_half(static_cast<unsigned short>(xbuf.ds >> 16)));
        uint2* dst = reinterpret_cast<uint2*>(&s_xq[tk][b32 * 32]);
#pragma unroll
        for (int i = 0; i < 4; ++i) dst[i] = make_uint2(xbuf.q[2 * i], xbuf.q[2 * i + 1]);
        if constexpr (F::kXs16) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                int sum = 0;
#pragma unroll
                for (int i = 0; i < 4; ++i) sum = hip_dev::dp4a(0x01010101, static_cast<int>(xbuf.q[4 * h + i]), sum);
                s_xs16[2 * b32 + h][tk] = dx * static_cast<float>(sum);
            }
        }
    };

    hw::f32x8_t acc[1] = {hw::f32x8_t{0, 0, 0, 0, 0, 0, 0, 0}};
    auto eval = [&]() { eval_step<QT>(reinterpret_cast<const uint8_t*>(s_row), acc, s_xq, s_dx, s_xs32, s_xs16, l16, hi, half); };

    prefetch(0);
    commit();
    hip_dev::lds_barrier();
    // One condition per step, and the last evaluation on its own: with "if (more)" around both the prefetch and the commit, LLVM assumes that a load
    // can still be running when the next prefetch starts, and waits for it.
    for (int s = 1; s < steps; ++s) {
        prefetch(s);
        eval();
        hip_dev::lds_barrier();
        commit();
        hip_dev::lds_barrier();
    }
    eval();
    if constexpr (F::kPairs) {
        // Both waves of a pair hold the same rows and tokens in the same lanes: add the two column halves.
        hw::f32x8_t* part = reinterpret_cast<hw::f32x8_t*>(&s_xq[0][0]) + group * 32 + lane;
        hip_dev::lds_barrier();
        if (half == 1) *part = acc[0];
        hip_dev::lds_barrier();
        if (half == 1) return;
        acc[0] += *part;
    }
    if (row < N) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = hi * 8 + i;
            if (t < T) y[static_cast<size_t>(t) * N + row] = acc[0][i];
        }
    }
}
#endif  // GLIMMER_HIP_IS_GFX12

// Work-groups [0, end0) belong to matrix 0, [end0, end1) to matrix 1 and the rest to matrix 2.
__global__ void __launch_bounds__(128) k_hip_wmma_fused(
    const uint8_t* __restrict__ w0, float* __restrict__ y0, int qt0, int n0, const uint8_t* __restrict__ w1, float* __restrict__ y1, int qt1, int n1,
    const uint8_t* __restrict__ w2, float* __restrict__ y2, int qt2, int n2, int end0, int end1, const hw::Q81Block* __restrict__ xq, int K, int T) {
#if GLIMMER_HIP_IS_GFX12
    __shared__ __align__(16) int8_t s_xq[16][hw::kXqRowBytes];
    __shared__ float s_dx[8][16];
    __shared__ float s_xs32[8][16];
    __shared__ float s_xs16[16][16];
    __shared__ __align__(4) uint32_t s_w[4 * 16 * kStrideWords];
    int b = static_cast<int>(blockIdx.x), qt = qt0, n = n0;
    const uint8_t* w = w0;
    float* y = y0;
    if (b >= end1) { b -= end1; w = w2; y = y2; qt = qt2; n = n2; }
    else if (b >= end0) { b -= end0; w = w1; y = y1; qt = qt1; n = n1; }
#define GLIMMER_FUSED_CASE(Q) case Q: run<Q>(w, y, n, b, xq, K, T, s_xq, s_dx, s_xs32, s_xs16, s_w); break;
    switch (qt) {
        GLIMMER_FUSED_CASE(8)
        GLIMMER_FUSED_CASE(10)
        GLIMMER_FUSED_CASE(11)
        GLIMMER_FUSED_CASE(12)
        GLIMMER_FUSED_CASE(23)
        GLIMMER_FUSED_CASE(42)
        GLIMMER_FUSED_CASE(50)
        GLIMMER_FUSED_CASE(51)
        GLIMMER_FUSED_CASE(52)
        GLIMMER_FUSED_CASE(53)
        default: break;
    }
#undef GLIMMER_FUSED_CASE
#else  // other GPUs: never launched
    (void)w0; (void)y0; (void)qt0; (void)n0; (void)w1; (void)y1; (void)qt1; (void)n1; (void)w2; (void)y2; (void)qt2; (void)n2;
    (void)end0; (void)end1; (void)xq; (void)K; (void)T;
#endif
}

inline bool g_enabled = true;  // GLIMMER_FUSED_PROJ=0 keeps one launch per matrix

inline bool supports(int qtype) {
    switch (qtype) {
        case 8: case 10: case 11: case 12: case 23: case 42: case 50: case 51: case 52: case 53: return true;
        default: return false;
    }
}
inline int blocks_of(const Mat& m) { return m.w == nullptr ? 0 : m.qtype == 8 ? (m.n + 31) / 32 : (m.n + 63) / 64; }

// Leave `c` empty for two matrices.  False: nothing was launched.  RDNA4 only: the caller checks the device.
inline bool launch(const Mat& a, const Mat& b, const Mat& c, const void* x_q8_1, int K, int T, hipStream_t stream) {
    if (x_q8_1 == nullptr || a.w == nullptr || K < 256 || (K & 255) != 0 || T < 1 || T > 16) return false;
    for (const Mat* m : {&a, &b, &c}) {
        if (m->w == nullptr) continue;
        if (m->y == nullptr || m->n <= 0 || !supports(m->qtype)) return false;
        if (static_cast<size_t>(m->n) * static_cast<size_t>(K >> 8) * 272 > 0xFFFFFFFFull) return false;  // offsets are 32-bit
    }
    const int end0 = blocks_of(a), end1 = end0 + blocks_of(b), total = end1 + blocks_of(c);
    const auto u8 = [](const void* p) { return static_cast<const uint8_t*>(p); };
    k_hip_wmma_fused<<<dim3(static_cast<unsigned>(total)), 128, 0, stream>>>(
        u8(a.w), a.y, a.qtype, a.n, u8(b.w), b.y, b.qtype, b.n, u8(c.w), c.y, c.qtype, c.n, end0, end1, static_cast<const hw::Q81Block*>(x_q8_1), K, T);
    return hipGetLastError() == hipSuccess;
}

}  // namespace strata::glimmer::hip_fused
