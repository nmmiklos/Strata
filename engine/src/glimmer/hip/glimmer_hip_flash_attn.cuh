#pragma once
// engine/src/glimmer/hip/glimmer_hip_flash_attn.cuh
// Cleanroom AMD Wave32 FP16 WMMA FlashAttention-2 Prefill for Muse-Glimmer 1.5 (GQA 16:1, head_dim=128).
//
// Strict LDS safety: total static LDS = 13.6 KiB (<< 64 KiB RDNA2/3/3.5/4 hardware ceiling, 0 WDDM TDR risk).
// Supports FP16 (0), Q8_0 (1), Q5_0 (2), Q4_0 (3), Q4_1 (4) KV caches + compact modulo SWA rings.
// Compiles cleanly across gfx103x/gfx11xx/gfx12xx; runtime-dispatched on WMMA-capable RDNA3/3.5/4.

#include "glimmer_hip_compat.hpp"
#include "glimmer_hip_wmma.cuh"

#include <cstdint>

namespace strata::glimmer::hip_fa {

namespace detail {

namespace hip_dev = strata::glimmer::hip_dev;
using WmmaF16 = strata::glimmer::hip_wmma::detail::WmmaWave32<_Float16>;
using f16_frag_t = typename WmmaF16::frag_t;
using f32x8_t = strata::glimmer::hip_wmma::detail::f32x8_t;

__device__ __forceinline__ int fa_sw_slot(int abs_pos, int ring_cap, int sw_mask) {
    if (ring_cap <= 0) return abs_pos;
    if (sw_mask > 0) return abs_pos & sw_mask;
    if (ring_cap == 1) return 0;
    return static_cast<int>(static_cast<uint32_t>(abs_pos) % static_cast<uint32_t>(ring_cap));
}

// 16-lane half-wave DPP max/sum (lanes 0..15 reduce independently of lanes 16..31).
__device__ __forceinline__ float dpp16_max(float v) {
#if GLIMMER_HIP_IS_RDNA_W32
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, false)));
    return v;
#else
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 16));
    return v;
#endif
}

__device__ __forceinline__ float dpp16_sum(float v) {
#if GLIMMER_HIP_IS_RDNA_W32
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, false));
    return v;
#else
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) v += __shfl_xor(v, o, 16);
    return v;
#endif
}

// Dequantize one KV element (kv_h, d in 0..127) at physical slot `slot` into float.
template <int KV_FMT>
__device__ __forceinline__ float load_kv_elem(
    const void* __restrict__ cache, int slot, int kv_h, int d, int n_kv) {
    constexpr int D = 128;
    const int elem_off = kv_h * D + d;
    if constexpr (KV_FMT == 0) {
        // FP16
        const auto* p = static_cast<const __half*>(cache);
        return __half2float(__ldg(p + static_cast<size_t>(slot) * (n_kv * D) + elem_off));
    } else if constexpr (KV_FMT == 1) {
        // Q8_0: [n_kv*D int8 qs][n_kv*D/32 fp16 scales]
        const int stride = n_kv * D + (n_kv * D / 32) * 2;
        const uint8_t* row = static_cast<const uint8_t*>(cache) + static_cast<size_t>(slot) * stride;
        const int8_t q = static_cast<int8_t>(__ldg(row + elem_off));
        const int grp = elem_off >> 5;
        const uint16_t sb = __ldg(reinterpret_cast<const uint16_t*>(row + n_kv * D + grp * 2));
        return static_cast<float>(q) * __half2float(__ushort_as_half(sb));
    } else if constexpr (KV_FMT == 2) {
        // Q5_0: per 32-elem block (22 B: fp16 d, 4 B qh, 16 B qs)
        const int stride = (n_kv * D / 32) * 22;
        const uint8_t* row = static_cast<const uint8_t*>(cache) + static_cast<size_t>(slot) * stride;
        const int grp = elem_off >> 5;
        const int loc = elem_off & 31;
        const uint8_t* blk = row + grp * 22;
        const float sc = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk))));
        const uint32_t qh = hip_dev::ld_u32_a2(blk + 2);
        const int j = loc & 15;
        const uint8_t qb = __ldg(blk + 6 + j);
        const uint32_t nib = (loc < 16) ? (qb & 0x0Fu) : (qb >> 4);
        const uint32_t hb = ((qh >> loc) & 1u) << 4;
        return static_cast<float>(static_cast<int>(nib | hb) - 16) * sc;
    } else if constexpr (KV_FMT == 3) {
        // Q4_0: per 32-elem block (18 B: fp16 d, 16 B qs)
        const int stride = (n_kv * D / 32) * 18;
        const uint8_t* row = static_cast<const uint8_t*>(cache) + static_cast<size_t>(slot) * stride;
        const int grp = elem_off >> 5;
        const int loc = elem_off & 31;
        const uint8_t* blk = row + grp * 18;
        const float sc = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk))));
        const uint8_t qb = __ldg(blk + 2 + (loc & 15));
        const int nib = (loc < 16) ? static_cast<int>(qb & 0x0Fu) : static_cast<int>(qb >> 4);
        return static_cast<float>(nib - 8) * sc;
    } else {
        // Q4_1 (KV_FMT == 4): per 32-elem block (20 B: fp16 d, fp16 m, 16 B qs)
        const int stride = (n_kv * D / 32) * 20;
        const uint8_t* row = static_cast<const uint8_t*>(cache) + static_cast<size_t>(slot) * stride;
        const int grp = elem_off >> 5;
        const int loc = elem_off & 31;
        const uint8_t* blk = row + grp * 20;
        const float sc = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk))));
        const float mn = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk + 2))));
        const uint8_t qb = __ldg(blk + 4 + (loc & 15));
        const int nib = (loc < 16) ? static_cast<int>(qb & 0x0Fu) : static_cast<int>(qb >> 4);
        return static_cast<float>(nib) * sc + mn;
    }
}

// KV tile loader for FP16 (0) and Q4_1 (4): 16 keys x 128 dims of K and V, split into the global loads (issue) and the decode into LDS (store).
// A lane issues all of its loads at once, and issue() for tile n + 1 can run before the math of tile n, so the memory latency is hidden. The generic
// loader above reads one element of K and V per lane and step: 16 dependent round trips per tile, each with its own slot, scale and minimum.
// Lanes 0..63 take K (one 32-dim block of one key each), lanes 64..127 take V (4 keys x 8 dims each, stored transposed).
// The decoded values are the same bit for bit: nibble * scale + min in FP32, rounded once to FP16.
struct KvTileLoads {
    typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
    u32x4 a[4];      // Q4_1: K lane a[0] = 32 nibbles, V lane a[j].xy = 16 nibbles of key j.  FP16: 8 values each.
    u32x4 h;         // Q4_1 block headers: FP16 scale | FP16 min << 16.  A vector, not an array, so that it stays in registers.
};

__device__ __forceinline__ int kv_ring_wrap(int s, int cap) { return (cap > 0 && s >= cap) ? s - cap : s; }

// k0 = first key of the tile, s0 = its ring slot, cap = ring capacity (0: no ring), k_last = last key any row of the group needs.
// Keys past k_last re-read key k_last: their weights are masked to 0 anyway, and unlike an unwritten slot its values are finite.
template <int KV_FMT>
__device__ __forceinline__ void kv_tile_issue(
    KvTileLoads& r, const void* __restrict__ ck, const void* __restrict__ cv,
    int tid, int kv_h, int n_kv, int k0, int s0, int cap, int k_last) {
    static_assert(KV_FMT == 0 || KV_FMT == 4, "FP16 and Q4_1 only");
    constexpr int D = 128;
    using u32x4 = KvTileLoads::u32x4;
    typedef uint32_t u32x2_a4 __attribute__((ext_vector_type(2), aligned(4)));   // the blocks are 20 bytes, so 4-byte aligned
    typedef uint32_t u32x4_a4 __attribute__((ext_vector_type(4), aligned(4)));
    const size_t row_bytes = static_cast<size_t>((KV_FMT == 0) ? n_kv * D * 2 : n_kv * (D / 32) * 20);
    const int n_ok = k_last - k0;   // highest usable key index in this tile
    if (tid < 64) {
        const int kt = tid & 15, blk = tid >> 4;
        const uint8_t* row = static_cast<const uint8_t*>(ck) + static_cast<size_t>(kv_ring_wrap(s0 + min(kt, n_ok), cap)) * row_bytes;
        if constexpr (KV_FMT == 4) {
            const uint8_t* p = row + (kv_h * 4 + blk) * 20;
            r.h[0] = *reinterpret_cast<const uint32_t*>(p);
            r.a[0] = *reinterpret_cast<const u32x4_a4*>(p + 4);
        } else {
            const uint8_t* p = row + (kv_h * D + blk * 32) * 2;
#pragma unroll
            for (int i = 0; i < 4; ++i) r.a[i] = *reinterpret_cast<const u32x4*>(p + 16 * i);
        }
    } else {
        const int kg = (tid & 3) * 4, dg = (tid >> 2) & 15;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint8_t* row = static_cast<const uint8_t*>(cv) + static_cast<size_t>(kv_ring_wrap(s0 + min(kg + j, n_ok), cap)) * row_bytes;
            if constexpr (KV_FMT == 4) {
                const uint8_t* p = row + (kv_h * 4 + (dg >> 2)) * 20;
                r.h[j] = *reinterpret_cast<const uint32_t*>(p);
                r.a[j].xy = *reinterpret_cast<const u32x2_a4*>(p + 4 + (dg & 1) * 8);
            } else {
                r.a[j] = *reinterpret_cast<const u32x4*>(row + (kv_h * D + dg * 8) * 2);
            }
        }
    }
}

// Nibble number `byte` of a word that holds one nibble per byte, times the block's scale plus its minimum.
__device__ __forceinline__ _Float16 kv_q4_1_decode(uint32_t nibs, int byte, uint32_t hdr) {
    const float sc = static_cast<float>(__builtin_bit_cast(_Float16, static_cast<uint16_t>(hdr & 0xffffu)));
    const float mn = static_cast<float>(__builtin_bit_cast(_Float16, static_cast<uint16_t>(hdr >> 16)));
    return static_cast<_Float16>(static_cast<float>((nibs >> (8 * byte)) & 0xffu) * sc + mn);
}

// Hides the nibble mask from the optimizer, which would otherwise extract every nibble with its own instruction before the conversion.
__device__ __forceinline__ uint32_t kv_opaque(uint32_t x) {
#if defined(__HIP_DEVICE_COMPILE__)
    asm("" : "+v"(x));
#endif
    return x;
}

template <int KV_FMT, int SK, int SV>
__device__ __forceinline__ void kv_tile_store(const KvTileLoads& r, int tid, _Float16 (*s_k)[SK], _Float16 (*s_vt)[SV]) {
    using h4 = _Float16 __attribute__((ext_vector_type(4)));
    using h8 = _Float16 __attribute__((ext_vector_type(8)));
    constexpr uint32_t M = 0x0f0f0f0fu;
    if (tid < 64) {
        _Float16* dst = &s_k[tid & 15][(tid >> 4) * 32];
#pragma unroll
        for (int i = 0; i < 4; ++i) {   // dims 8i..8i+7; the low nibbles hold dims 0..15 of the block, the high nibbles 16..31
            if constexpr (KV_FMT == 4) {
                const int sh = (i >> 1) * 4;
                const uint32_t w0 = kv_opaque((((i & 1) ? r.a[0].z : r.a[0].x) >> sh) & M);
                const uint32_t w1 = kv_opaque((((i & 1) ? r.a[0].w : r.a[0].y) >> sh) & M);
                h8 v;
#pragma unroll
                for (int b = 0; b < 4; ++b) { v[b] = kv_q4_1_decode(w0, b, r.h[0]); v[b + 4] = kv_q4_1_decode(w1, b, r.h[0]); }
                *reinterpret_cast<h8*>(dst + 8 * i) = v;
            } else {
                *reinterpret_cast<KvTileLoads::u32x4*>(dst + 8 * i) = r.a[i];
            }
        }
    } else {
        const int kg = (tid & 3) * 4, dg = (tid >> 2) & 15;
        const int sh = (dg & 2) * 2;
        h8 e[4];                        // e[key][dim]
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if constexpr (KV_FMT == 4) {
                const uint32_t w0 = kv_opaque((r.a[j].x >> sh) & M), w1 = kv_opaque((r.a[j].y >> sh) & M);
#pragma unroll
                for (int b = 0; b < 4; ++b) { e[j][b] = kv_q4_1_decode(w0, b, r.h[j]); e[j][b + 4] = kv_q4_1_decode(w1, b, r.h[j]); }
            } else {
                e[j] = __builtin_bit_cast(h8, r.a[j]);
            }
        }
#pragma unroll
        for (int d = 0; d < 8; ++d) *reinterpret_cast<h4*>(&s_vt[dg * 8 + d][kg]) = h4{e[0][d], e[1][d], e[2][d], e[3][d]};
    }
}

// Wave32 FP16 WMMA FlashAttention-2 Prefill:
//   Grid: ((T + 3) / 4, n_kv), Block: 128 threads (4 waves = 4 query tokens x 16 Q heads each).
//   Static LDS: s_k[16][136] (4.35 KiB) + s_vt[128][24] (6.14 KiB) + s_p[4][16][24] (3.07 KiB) = 13.6 KiB!
//   PREFETCH: KV tiles through kv_tile_issue / kv_tile_store, one tile ahead (FP16 and Q4_1, ring capacity 0 or >= 16).
template <int KV_FMT, bool PREFETCH = false>
__global__ void __launch_bounds__(128) k_hip_flash_prefill_gqa16_wmma(
    const float* __restrict__ q,
    const void* __restrict__ cache_k,
    const void* __restrict__ cache_v,
    float* __restrict__ out,
    const int* __restrict__ d_pos,
    int T, int n_head, int n_kv, int sw_win, int kv_cap, int sw_mask, float scale) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int D = 128;
    constexpr int GQA = 16;
    constexpr int Q_WAVES = 4;
    constexpr int K_TILE = 16;

    const int pos0 = *d_pos;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int k_sub = strata::glimmer::hip_wmma::detail::wmma_k_offset(hi);

    const int row_base = static_cast<int>(blockIdx.x) * Q_WAVES;
    const int row = row_base + wave;
    const bool row_ok = (row < T);
    const int kv_h = static_cast<int>(blockIdx.y);
    const int h_base = kv_h * GQA;

    // Shared KV tiles + per-wave probability staging (13.6 KiB total LDS << 64 KiB!)
    __shared__ alignas(16) _Float16 s_k[K_TILE][D + 8];
    __shared__ alignas(16) _Float16 s_vt[D][K_TILE + 8];
    __shared__ alignas(16) _Float16 s_p[Q_WAVES][GQA][K_TILE + 8];

    // Load Q[row, h_base + l16, 0..127] into FP16 WMMA fragments (8 fragments per lane, zero LDS!)
    f16_frag_t q_frag[8];
    if (row_ok) {
        const float* qr = q + (static_cast<size_t>(row) * static_cast<size_t>(n_head) +
                               static_cast<size_t>(h_base + l16)) * D;
#pragma unroll
        for (int dk = 0; dk < 8; ++dk) {
            const int d0 = dk * 16 + k_sub;
#if GLIMMER_HIP_IS_GFX12
            f16_frag_t qf;
#pragma unroll
            for (int j = 0; j < 8; ++j) qf[j] = static_cast<_Float16>(__ldg(qr + d0 + j) * scale);
            q_frag[dk] = qf;
#else
            f16_frag_t qf;
#pragma unroll
            for (int j = 0; j < 16; ++j) qf[j] = static_cast<_Float16>(__ldg(qr + d0 + j) * scale);
            q_frag[dk] = qf;
#endif
        }
    } else {
#pragma unroll
        for (int dk = 0; dk < 8; ++dk) q_frag[dk] = WmmaF16::zero_frag();
    }

    // Online softmax state for the 8 heads owned by this lane half (h = wmma_d_row(i, hi)).
    float m_max[8];
    float l_sum[8];
    f32x8_t o_acc[8];  // 8 tiles of 16 output dims -> full 128 head_dim!
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        m_max[i] = -1e30f;
        l_sum[i] = 0.0f;
        o_acc[i] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    }

    const int my_abs = pos0 + row;
    const int min_k_block = (sw_win > 0) ? max(0, (pos0 + row_base) - sw_win + 1) : 0;
    const int max_k_block = pos0 + min(T - 1, row_base + Q_WAVES - 1);
    const int my_k_start  = (sw_win > 0) ? max(0, my_abs - sw_win + 1) : 0;

    [[maybe_unused]] KvTileLoads next;
    [[maybe_unused]] const int ring = (kv_cap > 1) ? kv_cap : 0;
    [[maybe_unused]] int s0 = 0;
    if constexpr (PREFETCH) {
        s0 = fa_sw_slot(min_k_block, kv_cap, sw_mask);   // the only modulo; later tiles wrap by comparison
        kv_tile_issue<KV_FMT>(next, cache_k, cache_v, tid, kv_h, n_kv, min_k_block, s0, ring, max_k_block);
    }

    for (int k0 = min_k_block; k0 <= max_k_block; k0 += K_TILE) {
        if constexpr (PREFETCH) {
            kv_tile_store<KV_FMT>(next, tid, s_k, s_vt);   // waits for the loads issued one tile earlier
            s0 = kv_ring_wrap(s0 + K_TILE, ring);
            if (k0 + K_TILE <= max_k_block)
                kv_tile_issue<KV_FMT>(next, cache_k, cache_v, tid, kv_h, n_kv, k0 + K_TILE, s0, ring, max_k_block);
        } else {
            // Cooperatively load K_TILE x 128 K and transposed V into LDS (128 threads -> 16 elems/thread).
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int idx = tid + i * 128;  // 0..2047
                const int kt = idx >> 7;        // 0..15
                const int d  = idx & 127;       // 0..127
                const int kp = k0 + kt;
                if (kp <= max_k_block) {
                    const int slot = fa_sw_slot(kp, kv_cap, sw_mask);
                    s_k[kt][d]  = static_cast<_Float16>(load_kv_elem<KV_FMT>(cache_k, slot, kv_h, d, n_kv));
                    s_vt[d][kt] = static_cast<_Float16>(load_kv_elem<KV_FMT>(cache_v, slot, kv_h, d, n_kv));
                } else {
                    s_k[kt][d]  = static_cast<_Float16>(0.0f);
                    s_vt[d][kt] = static_cast<_Float16>(0.0f);
                }
            }
        }
        hip_dev::lds_barrier();   // orders LDS only: loads of the next tile stay in flight

        if (row_ok && k0 <= my_abs) {
            // 1. QK^T via 8 FP16 WMMA ops: S[h = wmma_d_row(i, hi), k = l16]
            f32x8_t s_vec = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int dk = 0; dk < 8; ++dk) {
                const f16_frag_t kf = WmmaF16::load_frag(&s_k[l16][dk * 16 + k_sub]);
                s_vec = WmmaF16::mma(q_frag[dk], kf, s_vec);
            }

            // 2. Causal + SWA mask & 16-lane DPP online softmax -> stage P into s_p[wave][h][l16]
            const int kp_lane = k0 + l16;
            const bool k_valid = (kp_lane >= my_k_start) && (kp_lane <= my_abs);
            float sc[8], new_m[8], alpha[8];
            bool moved = false;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                sc[i] = k_valid ? s_vec[i] : -1e30f;
                new_m[i] = fmaxf(m_max[i], dpp16_max(sc[i]));
                alpha[i] = 1.0f;
                moved |= (new_m[i] != m_max[i]);
            }
            if (moved) {
                // Rescale the output accumulators. Most tiles raise no maximum, and then every factor is expf(0) = 1.
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    alpha[i] = (m_max[i] > -1e29f) ? expf(m_max[i] - new_m[i]) : 0.0f;
#pragma unroll
                    for (int dt = 0; dt < 8; ++dt) o_acc[dt][i] *= alpha[i];
                    m_max[i] = new_m[i];
                }
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float p_val = k_valid ? expf(sc[i] - m_max[i]) : 0.0f;
                l_sum[i] = l_sum[i] * alpha[i] + dpp16_sum(p_val);
                s_p[wave][strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi)][l16] = static_cast<_Float16>(p_val);
            }

            // Wave-local LDS fence so s_p writes are visible before PV WMMA reads.
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");

            // 3. PV via 8 FP16 WMMA ops: O[h = wmma_d_row(i, hi), d = dt*16 + l16] += P[h, 0..15] * V[0..15, d]
            const f16_frag_t pf = WmmaF16::load_frag(&s_p[wave][l16][k_sub]);
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const f16_frag_t vf = WmmaF16::load_frag(&s_vt[dt * 16 + l16][k_sub]);
                o_acc[dt] = WmmaF16::mma(pf, vf, o_acc[dt]);
            }
        }
        hip_dev::lds_barrier();
    }

    // Write normalized output O[row, h_base + h, d] in FP32.
    if (row_ok) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
            const float inv_l = (l_sum[i] > 0.0f) ? (1.0f / l_sum[i]) : 0.0f;
            float* out_r = out + (static_cast<size_t>(row) * static_cast<size_t>(n_head) +
                                  static_cast<size_t>(h_base + h)) * D;
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                out_r[dt * 16 + l16] = o_acc[dt][i] * inv_l;
            }
        }
    }
#else
    (void)q; (void)cache_k; (void)cache_v; (void)out; (void)d_pos;
    (void)T; (void)n_head; (void)n_kv; (void)sw_win; (void)kv_cap; (void)sw_mask; (void)scale;
#endif
}

// Lane i reads lane i ^ 16.
__device__ __forceinline__ float swap_half_f(float v) {
#if GLIMMER_HIP_IS_GFX12
    const uint32_t u = __builtin_bit_cast(uint32_t, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false));
#else
    return v;
#endif
}

// expf(x) for x <= 0 without its range checks: the instructions LLVM emits for expf, so the same bits. Where expf returns 0 (x < -103.3) this
// returns at most 2^-149, which vanishes in the sum (>= 1) and in the FP16 weight.
__device__ __forceinline__ float exp_nonpos(float x) {
#if GLIMMER_HIP_IS_GFX12
#pragma clang fp contract(off)
    constexpr float kHi = 0x1.715476p+0f, kLo = 0x1.4ae0bep-26f;   // log2(e) in two parts
    const float t = x * kHi;
    const float r = __builtin_fmaf(x, kLo, __builtin_fmaf(x, kHi, -t));
    const float n = __builtin_roundevenf(t);
    return __builtin_ldexpf(__builtin_amdgcn_exp2f((t - n) + r), static_cast<int>(n));
#else
    return expf(x);
#endif
}

// The same prefill for RDNA4 and the FP16 (0) and Q4_1 (4) caches: same tiles, same arithmetic, same order of every sum, hence the same output bit for
// bit. What changes is the orientation. K is matrix A and Q^T matrix B, so a lane owns one head and holds the scores of 8 keys. The maximum and the sum
// over a tile take one cross-lane operation instead of 4 per head, and P already has the layout of the B operand of V^T P^T: it stays in registers.
//   Grid: (ceil(T / QW), n_kv), Block: 32 * QW threads = QW query rows, QW / 4 tiles per step (128 threads load one tile).
//   QW = 8 unpacks each tile for twice as many rows. It gives the same tiles as QW = 4 only without a window, where every row starts at key 0.
template <int KV_FMT, int QW>
__global__ void __launch_bounds__(QW * 32) k_hip_flash_prefill_gqa16_rdna4(
    const float* __restrict__ q,
    const void* __restrict__ cache_k,
    const void* __restrict__ cache_v,
    float* __restrict__ out,
    const int* __restrict__ d_pos,
    int T, int n_head, int n_kv, int sw_win, int kv_cap, int sw_mask, float scale) {
#if GLIMMER_HIP_IS_GFX12
    static_assert(QW == 4 || QW == 8);
    constexpr int D = 128, K_TILE = 16, NB = QW / 4;
    typedef float f32x8_a4 __attribute__((ext_vector_type(8), aligned(4)));

    const int pos0 = *d_pos;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi8 = (lane >> 4) * 8;
    const int tb   = tid >> 7, t128 = tid & 127;   // which tile of a step this thread loads
    const int row_base = static_cast<int>(blockIdx.x) * QW;
    const int row = row_base + wave;
    const bool row_ok = (row < T);
    const int kv_h = static_cast<int>(blockIdx.y);
    const size_t head = static_cast<size_t>(row) * static_cast<size_t>(n_head) + static_cast<size_t>(kv_h * 16 + l16);

    __shared__ alignas(16) _Float16 s_k[NB][K_TILE][D + 8];    // 4.25 KiB per tile
    __shared__ alignas(16) _Float16 s_vt[NB][D][K_TILE + 8];   // 6 KiB per tile

    f16_frag_t q_frag[8];
#pragma unroll
    for (int dk = 0; dk < 8; ++dk) q_frag[dk] = WmmaF16::zero_frag();
    if (row_ok) {
#pragma unroll
        for (int dk = 0; dk < 8; ++dk) {
            const f32x8_a4 v = *reinterpret_cast<const f32x8_a4*>(q + head * D + dk * 16 + hi8);
#pragma unroll
            for (int j = 0; j < 8; ++j) q_frag[dk][j] = static_cast<_Float16>(v[j] * scale);
        }
    }

    // Online softmax state of this lane's head.
    float m_max = -1e30f, l_sum = 0.0f;
    f32x8_t o_acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) o_acc[i] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    const int my_abs = pos0 + row;
    const int min_k_block = (sw_win > 0) ? max(0, (pos0 + row_base) - sw_win + 1) : 0;
    const int max_k_block = pos0 + min(T - 1, row_base + QW - 1);
    const int my_k_start  = (sw_win > 0) ? max(0, my_abs - sw_win + 1) : 0;
    const int ring = (kv_cap > 1) ? kv_cap : 0;

    KvTileLoads next;
    int s0 = kv_ring_wrap(fa_sw_slot(min_k_block, kv_cap, sw_mask) + tb * K_TILE, ring);
    kv_tile_issue<KV_FMT>(next, cache_k, cache_v, t128, kv_h, n_kv, min_k_block + tb * K_TILE, s0, ring, max_k_block);

    for (int k0 = min_k_block; k0 <= max_k_block; k0 += NB * K_TILE) {
        kv_tile_store<KV_FMT>(next, t128, s_k[tb], s_vt[tb]);   // waits for the loads issued one step earlier
        s0 = kv_ring_wrap(s0 + NB * K_TILE, ring);
        if (k0 + NB * K_TILE <= max_k_block)
            kv_tile_issue<KV_FMT>(next, cache_k, cache_v, t128, kv_h, n_kv, k0 + (NB + tb) * K_TILE, s0, ring, max_k_block);
        hip_dev::lds_barrier();   // orders LDS only: loads of the next step stay in flight

        if (row_ok) {
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                const int kb = k0 + b * K_TILE;
                if (kb > my_abs || kb + K_TILE <= my_k_start) continue;
                const bool whole = kb >= my_k_start && kb + K_TILE - 1 <= my_abs;   // no key of this tile is masked
                auto masked = [&](int e) { const int kp = kb + hi8 + e; return kp < my_k_start || kp > my_abs; };

                // 1. K Q^T: S[key = hi8 + e, head = l16]
                f16_frag_t frag[8];
#pragma unroll
                for (int dk = 0; dk < 8; ++dk) frag[dk] = WmmaF16::load_frag(&s_k[b][l16][dk * 16 + hi8]);
                __builtin_amdgcn_sched_barrier(0);   // all loads first, else LLVM waits for each one separately
                f32x8_t s = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                for (int dk = 0; dk < 8; ++dk) s = WmmaF16::mma(frag[dk], q_frag[dk], s);
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) frag[dt] = WmmaF16::load_frag(&s_vt[b][dt * 16 + l16][hi8]);
                __builtin_amdgcn_sched_barrier(0);

                // 2. Online softmax over the 16 keys: 8 in this lane, 8 in the lane of the other half
                if (!whole) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) s[e] = masked(e) ? -1e30f : s[e];
                }
                float m = s[0];
#pragma unroll
                for (int e = 1; e < 8; ++e) m = fmaxf(m, s[e]);
                m = fmaxf(m, swap_half_f(m));
                float alpha = 1.0f;
                if (m > m_max) {   // rare: rescale what has been summed up so far
                    alpha = (m_max > -1e29f) ? expf(m_max - m) : 0.0f;
#pragma unroll
                    for (int dt = 0; dt < 8; ++dt) o_acc[dt] *= alpha;
                    m_max = m;
                }
                float p[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) p[e] = exp_nonpos(s[e] - m_max);
                if (!whole) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) p[e] = masked(e) ? 0.0f : p[e];
                }
                const float half = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
                l_sum = fmaf(l_sum, alpha, half + swap_half_f(half));
                f16_frag_t pf;
#pragma unroll
                for (int e = 0; e < 8; ++e) pf[e] = static_cast<_Float16>(p[e]);

                // 3. V^T P^T: O[dim = dt * 16 + hi8 + e, head = l16]
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) o_acc[dt] = WmmaF16::mma(frag[dt], pf, o_acc[dt]);
            }
        }
        hip_dev::lds_barrier();
    }

    if (row_ok) {
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) *reinterpret_cast<f32x8_a4*>(out + head * D + dt * 16 + hi8) = o_acc[dt] * inv_l;
    }
#else
    (void)q; (void)cache_k; (void)cache_v; (void)out; (void)d_pos;
    (void)T; (void)n_head; (void)n_kv; (void)sw_win; (void)kv_cap; (void)sw_mask; (void)scale;
#endif
}

}  // namespace detail

inline bool g_kv_prefetch = true;   // GLIMMER_KV_PREFETCH=0 returns to the element-wise tile loader for every KV format
inline bool g_prefill_rdna4 = true; // GLIMMER_PREFILL_ATTN=0 keeps k_hip_flash_prefill_gqa16_wmma on RDNA4

// Dispatch Wave32 FP16 WMMA FlashAttention-2 Prefill for GQA 16:1 (head_dim=128).
// Returns false on RDNA2 (no WMMA) or unsupported shapes so caller uses scalar Wave32 FlashPrefill.
inline bool launch_flash_prefill_wmma(
    int kv_fmt, const float* q, const void* cache_k, const void* cache_v, float* out,
    const int* d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, float scale, hipStream_t stream, bool is_rdna4 = false) {
    if (!strata::glimmer::hip_wmma::device_has_wmma() ||
        head_dim != 128 || n_kv <= 0 || (n_head / n_kv) != 16 || (n_head % n_kv) != 0 || T < 16) {
        return false;
    }
    const int sw_mask = (kv_cap <= 0) ? -1 : (((kv_cap & (kv_cap - 1)) == 0) ? (kv_cap - 1) : 0);
    const dim3 grid(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(n_kv));
    const bool prefetch = g_kv_prefetch && (kv_cap <= 0 || kv_cap >= 16);
    if (is_rdna4 && g_prefill_rdna4 && prefetch && (kv_fmt == 0 || kv_fmt == 4)) {
        // 8 rows per group need a cache without window and ring: the second tile of a step may start past the last key.
        const bool wide = sw_win <= 0 && kv_cap <= 0;
        const int rows = wide ? 8 : 4;
        const dim3 g(static_cast<unsigned>((T + rows - 1) / rows), static_cast<unsigned>(n_kv));
        const auto k = kv_fmt == 0 ? (wide ? detail::k_hip_flash_prefill_gqa16_rdna4<0, 8> : detail::k_hip_flash_prefill_gqa16_rdna4<0, 4>)
                                   : (wide ? detail::k_hip_flash_prefill_gqa16_rdna4<4, 8> : detail::k_hip_flash_prefill_gqa16_rdna4<4, 4>);
        k<<<g, static_cast<unsigned>(rows * 32), 0, stream>>>(
            q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale);
        return hipGetLastError() == hipSuccess;
    }
    switch (kv_fmt) {
        case 0:
            (prefetch ? detail::k_hip_flash_prefill_gqa16_wmma<0, true> : detail::k_hip_flash_prefill_gqa16_wmma<0, false>)<<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale);
            return hipGetLastError() == hipSuccess;
        case 1:
            detail::k_hip_flash_prefill_gqa16_wmma<1><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale);
            return hipGetLastError() == hipSuccess;
        case 2:
            detail::k_hip_flash_prefill_gqa16_wmma<2><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale);
            return hipGetLastError() == hipSuccess;
        case 3:
            detail::k_hip_flash_prefill_gqa16_wmma<3><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale);
            return hipGetLastError() == hipSuccess;
        case 4:
            (prefetch ? detail::k_hip_flash_prefill_gqa16_wmma<4, true> : detail::k_hip_flash_prefill_gqa16_wmma<4, false>)<<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale);
            return hipGetLastError() == hipSuccess;
        default:
            return false;
    }
}

}  // namespace strata::glimmer::hip_fa
