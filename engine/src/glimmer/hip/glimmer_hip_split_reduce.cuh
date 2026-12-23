#pragma once
// glimmer_hip_split_reduce.cuh -- stage 2 of the split-KV attention for wave32 GPUs. Same partials as k_gqa_split_reduce and, bit for bit, the same
// output. Not covered: external partials (ext_o, ext_m, ext_l); no HIP call site uses them.
//
// k_gqa_split_reduce gives every head a work-group of 128 threads. One thread computes the weights of all splits one after the other, then the threads
// read one split per memory round trip. Here:
//   - One wave handles one head (two waves above 32 splits), without group memory or a barrier. Up to 8 waves share a work-group.
//   - All partial results are requested at once; the weights are computed while they arrive.
//   - Lane s computes the weight of split s. The sums still run over the splits in ascending order, which keeps every rounding step the same.
#include "glimmer_hip_compat.hpp"

namespace strata::glimmer::hip_da {
namespace prim {
#if GLIMMER_HIP_IS_RDNA_W32
// The value of one lane as a scalar that all lanes share.
__device__ __forceinline__ float readlane(float v, int lane) {
    return __int_as_float(static_cast<int>(__builtin_amdgcn_readlane(static_cast<unsigned>(__float_as_int(v)), static_cast<unsigned>(lane))));
}
__device__ __forceinline__ float lane_max(float v) {
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false)));
    return fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false)));
}
// x is computed up to this point, and no instruction is scheduled across it.
__device__ __forceinline__ void finish_here(float& x) { __asm__ volatile("" : "+v"(x)); __builtin_amdgcn_sched_barrier(0); }
#else  // host pass and wave64 chips: compiled, never launched
__device__ __forceinline__ float readlane(float v, int) { return v; }
__device__ __forceinline__ float lane_max(float v) { return v; }
__device__ __forceinline__ void finish_here(float&) {}
#endif
}  // namespace prim

// NS = number of splits, exactly.  Grid: (n_head * waves per head / waves per work-group, T).  Block: 32 * waves per work-group.
template <int NS>
__global__ void __launch_bounds__(256) k_gqa_split_reduce_wave(
    const float* __restrict__ part_o,  // [T, n_head, split_stride, 128]
    const float* __restrict__ part_m,  // [T, n_head, split_stride], natural log; -inf = empty split
    const float* __restrict__ part_l,  // [T, n_head, split_stride]
    float* __restrict__ out,           // [T, n_head, 128]
    int n_head, int split_stride) {
    static_assert(NS >= 1 && NS <= 64 && (NS & (NS - 1)) == 0);
    constexpr int kWaves = NS > 32 ? 2 : 1;  // waves per head
    constexpr int kVals  = 4 / kWaves;       // output values per lane
    using vec = float __attribute__((ext_vector_type(kVals)));
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int wave = static_cast<int>(blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5));
    const int d0   = ((wave % kWaves) * 32 + lane) * kVals;
    const size_t rh = static_cast<size_t>(blockIdx.y) * n_head + wave / kWaves;
    const size_t base = rh * static_cast<size_t>(split_stride);

    // All loads first. Below 32 splits several lanes read the same split; that does no harm to the maximum, and the sums ask lanes 0 .. NS - 1 only.
    float m[kWaves], l[kWaves];
#pragma unroll
    for (int i = 0; i < kWaves; ++i) {
        const size_t s = base + (lane & (NS - 1)) + 32 * i;
        m[i] = part_m[s];
        l[i] = part_l[s];
    }
    vec p[NS];
#pragma unroll
    for (int s = 0; s < NS; ++s) p[s] = *reinterpret_cast<const vec*>(part_o + base * 128 + d0 + s * 128);

    bool ok[kWaves];
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < kWaves; ++i) {
        ok[i] = m[i] > -INFINITY && !isnan(m[i]) && l[i] > 0.0f;
        mx = fmaxf(mx, ok[i] ? m[i] : -INFINITY);
    }
    mx = prim::lane_max(mx);
    float w[kWaves];
#pragma unroll
    for (int i = 0; i < kWaves; ++i) w[i] = ok[i] ? expf(m[i] - mx) : 0.0f;

    vec v = 0.0f;
    float denom = 0.0f;
#pragma unroll
    for (int s = 0; s < NS; ++s) {
        const float ws = prim::readlane(w[s >> 5], s & 31);
        denom = fmaf(prim::readlane(l[s >> 5], s & 31), ws, denom);
        // An empty split leaves its part_o unwritten, so it must not enter the sum even with a factor of zero.
#pragma unroll
        for (int j = 0; j < kVals; ++j) v[j] = (ws != 0.0f) ? fmaf(p[s][j], ws, v[j]) : v[j];
        if (s % 16 == 15) prim::finish_here(denom);  // else LLVM moves the sum of denom to the end and 64 splits run out of scalar registers
    }
    const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    *reinterpret_cast<vec*>(out + rh * 128 + d0) = v * inv;
}

inline bool g_reduce_wave = true;  // GLIMMER_KV_REDUCE_WAVE=0 returns to k_gqa_split_reduce

// Wave32 GPUs only (the caller checks). Returns false if the shape is not covered; then launch kernels::launch_gqa_split_reduce instead.
inline bool launch_split_reduce_wave(
    const float* part_o, const float* part_m, const float* part_l, float* out, int T, int n_head, int head_dim,
    int n_splits, int split_stride, hipStream_t stream) {
    if (!g_reduce_wave || T <= 0 || head_dim != 128 || n_head <= 0 || (n_head & 7) != 0) return false;
    const int stride = split_stride > 0 ? split_stride : n_splits;
    const int per_head = n_splits > 32 ? 2 : 1;
    int w = 1;   // waves per work-group: as few as possible while there are at most 64 work-groups
    while (w < 8 && T * n_head * per_head > 64 * w) w *= 2;
    const dim3 g(static_cast<unsigned>(n_head * per_head / w), static_cast<unsigned>(T));
    switch (n_splits) {
        case 1:  k_gqa_split_reduce_wave<1><<<g, 32 * w, 0, stream>>>(part_o, part_m, part_l, out, n_head, stride); break;
        case 2:  k_gqa_split_reduce_wave<2><<<g, 32 * w, 0, stream>>>(part_o, part_m, part_l, out, n_head, stride); break;
        case 4:  k_gqa_split_reduce_wave<4><<<g, 32 * w, 0, stream>>>(part_o, part_m, part_l, out, n_head, stride); break;
        case 8:  k_gqa_split_reduce_wave<8><<<g, 32 * w, 0, stream>>>(part_o, part_m, part_l, out, n_head, stride); break;
        case 16: k_gqa_split_reduce_wave<16><<<g, 32 * w, 0, stream>>>(part_o, part_m, part_l, out, n_head, stride); break;
        case 32: k_gqa_split_reduce_wave<32><<<g, 32 * w, 0, stream>>>(part_o, part_m, part_l, out, n_head, stride); break;
        case 64: k_gqa_split_reduce_wave<64><<<g, 32 * w, 0, stream>>>(part_o, part_m, part_l, out, n_head, stride); break;
        default: return false;
    }
    return hipGetLastError() == hipSuccess;
}

}  // namespace strata::glimmer::hip_da
