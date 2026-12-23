#pragma once
// Split-KV attention, stage 1, for decode, verify and short prompts (T = 1..512) on RDNA4 with FP16 matrix instructions. GQA 16:1, head_dim 128, wave32,
// KV cache in Q4_1 or FP16. Takes the same arguments and writes the same partials (part_o, part_m, part_l) as k_gqa_attention_q4_1_split_s1 and
// k_gqa_attention_fp16_split_s1, so k_gqa_split_reduce follows either of them.
//
// The FP32 kernels compute one key and two heads per wave and step. Here one step is 16 keys x 16 heads:
//   - The operands are swapped (A = 16 keys, B = Q^T), so every lane owns one head and has the scores of a tile's keys in registers. The softmax then
//     needs one cross-lane operation per tile, and its weights are already in the layout that the product with V takes.
//   - Tiles start at multiples of 16 keys. Causal ends and window starts are masked inside the first and last tile only.
//   - Weights are FP16, relative to a running maximum with 5 binades of headroom; the FP32 accumulators are rescaled only when a tile exceeds it.
// Q, K, V and the weights are rounded to FP16 as in the prefill kernel (glimmer_hip_flash_attn.cuh); sums are FP32. What follows from that:
//   - |Q| * scale * log2(e) has to stay below 65504, the largest FP16 value.
//   - Weights carry 11 bits, so the error of an output is about 2^-11 of the largest |V| it sums. It is not relative to an output that is small because
//     its terms cancel.
//
//   k_gqa_split_wmma_w1<Fmt>  one wave = one row, no group memory             grid (n_kv, T, splits),            32 threads
//   k_gqa_split_wmma_wn<Fmt>  8 waves = 8 rows share each dequantised tile    grid (n_kv, ceil(T / 8), splits), 256 threads
//
// A ring has to hold at least one tile of 16 keys; the caller checks that with split_keys_fit().
//
// Matrix layout (RDNA4 ISA guide, 7.12.2): A(M x K): lane l16 = m.  B(K x N): lane l16 = n.  D(M x N): lane l16 = n, element j = m - 8*hi.
// A and B use the same K permutation, so "slot (hi, j) holds k = 8*hi + j" is valid for every product that is summed over k.

#include "glimmer_hip_compat.hpp"

#include <cstdint>

namespace strata::glimmer::hip_da {

using f16x2 = _Float16 __attribute__((ext_vector_type(2)));
using f16x8 = _Float16 __attribute__((ext_vector_type(8)));
using f32x8 = float __attribute__((ext_vector_type(8)));

constexpr float kLog2e = 1.4426950408889634074f;
constexpr float kLn2   = 0.6931471805599453094f;
constexpr float kEmpty = -1.0e30f;  // "no valid key yet"; finite on purpose, so that -inf scores never meet -inf references
constexpr float kBias  = 10.0f;     // P = 2^(s - ref + kBias): the reference key maps to 1024
constexpr float kHead  = 5.0f;      // rescale only if a tile beats the reference by more than 2^kHead (P <= 2^15 < 65504)

// ---------------------------------------------------------------------------------------------------- primitives
namespace prim {
// Launched on RDNA4 only (run_solo_attention); the other branch keeps builds for several architectures compiling.
#if GLIMMER_HIP_IS_GFX12
__device__ __forceinline__ f32x8 mma32(f16x8 a, f16x8 b, f32x8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c); }
__device__ __forceinline__ f16x8 mma16(f16x8 a, f16x8 b, f16x8 c) { return __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(a, b, c); }
// lane i reads lane i ^ 16
__device__ __forceinline__ uint32_t swap_half(uint32_t v) {
    return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
}
__device__ __forceinline__ uint32_t perm(uint32_t s0, uint32_t s1, uint32_t sel) { return __builtin_amdgcn_perm(s0, s1, sel); }
__device__ __forceinline__ float exp2_raw(float x) { return __builtin_amdgcn_exp2f(x); }  // v_exp_f32 without the denormal fix-up
// Nothing is scheduled across this point. Without it LLVM sinks every group-memory load down to its use and waits for each one separately.
__device__ __forceinline__ void keep_order() { __builtin_amdgcn_sched_barrier(0); }
#else
__device__ __forceinline__ f32x8 mma32(f16x8, f16x8, f32x8 c) { return c; }
__device__ __forceinline__ f16x8 mma16(f16x8, f16x8, f16x8 c) { return c; }
__device__ __forceinline__ uint32_t swap_half(uint32_t v) { return v; }
__device__ __forceinline__ uint32_t perm(uint32_t s0, uint32_t, uint32_t) { return s0; }
__device__ __forceinline__ float exp2_raw(float x) { return x; }
__device__ __forceinline__ void keep_order() {}
#endif
__device__ __forceinline__ void  lds_barrier() { ::strata::glimmer::hip_dev::lds_barrier(); }
__device__ __forceinline__ f16x2 fma2(f16x2 a, f16x2 b, f16x2 c) { return __builtin_elementwise_fma(a, b, c); }
__device__ __forceinline__ float swap_half_f(float v) {
    return __builtin_bit_cast(float, swap_half(__builtin_bit_cast(uint32_t, v)));
}
}  // namespace prim

// ---------------------------------------------------------------------------------------------------- KV formats
// Every fragment below is an "A" fragment with lane l16 = key and slot (hi, j) = dim dt*16 + hi*8 + j.

// Q4_1: 32 values = fp16 d, fp16 m, 16 bytes; byte i holds value i (low nibble) and value i + 16 (high nibble).  Block = 20 B.
struct FmtQ41 {
    using elem = uint8_t;
    struct Raw { uint32_t w0, w1, w2; };             // hi = 0: dm, qs[0], qs[1]     hi = 1: qs[1] (unused), qs[2], qs[3]
    struct Block { Raw r; };                         // what one wave needs for one dt block
    struct Tile { Raw k[4], v[4]; };                 // what one wave needs for all 128 dims of 16 keys

    __device__ static __forceinline__ const elem* key_row(const elem* cache, int slot, int kvh, int n_kv, int hi) {
        return cache + static_cast<size_t>(slot) * static_cast<size_t>(n_kv * 80) + kvh * 80 + hi * 8;
    }
    __device__ static __forceinline__ Raw load_group(const elem* row, int g) {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(row + g * 20);
        return Raw{p[0], p[1], p[2]};
    }
    __device__ static __forceinline__ uint32_t dm_of(const Raw& r, int hi) {
        const uint32_t other = prim::swap_half(r.w0);  // must run on all lanes: do not fold into the select
        return hi ? other : r.w0;
    }
    // nib: four nibbles in four bytes -> four FP16 values d * nib + m, one rounding each
    __device__ static __forceinline__ void nib4(uint32_t nib, f16x2 d, f16x2 m, f16x8& f, int at) {
        constexpr f16x2 k1024 = {static_cast<_Float16>(1024.0f), static_cast<_Float16>(1024.0f)};
        const f16x2 a = __builtin_bit_cast(f16x2, prim::perm(0x64646464u, nib, 0x04010400u)) - k1024;  // 0x64nn = 1024 + nn
        const f16x2 b = __builtin_bit_cast(f16x2, prim::perm(0x64646464u, nib, 0x04030402u)) - k1024;
        const f16x2 x = prim::fma2(a, d, m), y = prim::fma2(b, d, m);
        f[at] = x[0]; f[at + 1] = x[1]; f[at + 2] = y[0]; f[at + 3] = y[1];
    }
    __device__ static __forceinline__ f16x8 half_block(const Raw& r, uint32_t dm, int shift) {
        const _Float16 d1 = __builtin_bit_cast(_Float16, static_cast<uint16_t>(dm & 0xffffu));
        const _Float16 m1 = __builtin_bit_cast(_Float16, static_cast<uint16_t>(dm >> 16));
        const f16x2 d = {d1, d1}, m = {m1, m1};
        f16x8 f;
        nib4((r.w1 >> shift) & 0x0f0f0f0fu, d, m, f, 0);
        nib4((r.w2 >> shift) & 0x0f0f0f0fu, d, m, f, 4);
        return f;
    }
    __device__ static __forceinline__ Tile load_tile(const elem* krow, const elem* vrow) {
        Tile t;
#pragma unroll
        for (int g = 0; g < 4; ++g) t.k[g] = load_group(krow, g);
#pragma unroll
        for (int g = 0; g < 4; ++g) t.v[g] = load_group(vrow, g);
        return t;
    }
    template <typename Fn>
    __device__ static __forceinline__ void each_dt(const Raw (&r)[4], int hi, Fn&& fn) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t dm = dm_of(r[g], hi);
            fn(2 * g, half_block(r[g], dm, 0));
            fn(2 * g + 1, half_block(r[g], dm, 4));
        }
    }
    __device__ static __forceinline__ Block load_block(const elem* row, int dt) { return Block{load_group(row, dt >> 1)}; }
    __device__ static __forceinline__ f16x8 block_frag(const Block& b, int hi, int dt) {
        return half_block(b.r, dm_of(b.r, hi), (dt & 1) * 4);
    }
};

struct FmtF16 {
    using elem = __half;
    struct Block { f16x8 f; };
    struct Tile { f16x8 k[8], v[8]; };
    __device__ static __forceinline__ const elem* key_row(const elem* cache, int slot, int kvh, int n_kv, int hi) {
        return cache + (static_cast<size_t>(slot) * static_cast<size_t>(n_kv) + kvh) * 128 + hi * 8;
    }
    __device__ static __forceinline__ Block load_block(const elem* row, int dt) {
        return Block{*reinterpret_cast<const f16x8*>(row + dt * 16)};
    }
    __device__ static __forceinline__ f16x8 block_frag(const Block& b, int, int) { return b.f; }
    __device__ static __forceinline__ Tile load_tile(const elem* krow, const elem* vrow) {
        Tile t;
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) t.k[dt] = load_block(krow, dt).f;
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) t.v[dt] = load_block(vrow, dt).f;
        return t;
    }
    template <typename Fn>
    __device__ static __forceinline__ void each_dt(const f16x8 (&r)[8], int, Fn&& fn) {
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) fn(dt, r[dt]);
    }
};

// ---------------------------------------------------------------------------------------------------- shared pieces
// Cache rows [lo, end) that a row may look at. The rows from `tree` on are those of a draft tree: tree + i only counts if bit i of `mask` is set.
struct KeyRange { int lo, end, tree; uint32_t mask; };

// d_tree: nullptr, or depth[16] and mask[16] of a draft tree (glimmer_draft_tree.hpp). Its row r is stored at pos0 + r and stands at pos0 + depth[r] in the text.
__device__ __forceinline__ KeyRange key_range(int pos0, int row, int sw_win, bool causal, const int* d_tree = nullptr) {
    const int end = causal ? (pos0 + row + 1) : pos0;
    const int next = d_tree ? (pos0 + d_tree[row] + 1) : end;
    return KeyRange{(sw_win > 0 && next > sw_win) ? (next - sw_win) : 0, end, d_tree ? pos0 : end, d_tree ? static_cast<uint32_t>(d_tree[16 + row]) : ~0u};
}

// Physical slot of this lane's key.  Keys outside [lo, end) are clamped onto a valid key, so masked lanes never touch memory
// that is not mapped yet (the global cache grows page by page).  One modulo per tile, on the scalar unit.
__device__ __forceinline__ int lane_slot(int tile, int l16, int lo, int end, int kv_cap) {
    const int key = min(max(tile * 16 + l16, lo), end - 1);
    if (kv_cap <= 0) return key;
    const int base = tile * 16;
    int c = static_cast<int>(static_cast<uint32_t>(base) % static_cast<uint32_t>(kv_cap)) + (key - base);
    c = (c >= kv_cap) ? (c - kv_cap) : c;
    return (c < 0) ? (c + kv_cap) : c;
}

struct HeadState {
    float ref = kEmpty;   // log2 reference of the running softmax for this lane's head
    float l = 0.0f;       // sum of P over the 8 keys of this half lane (halves are joined at the end)
    f32x8 o[8];           // o[dt][j] = sum P * V[dim dt*16 + hi*8 + j]
};

// S (lane = head, element j = key 8*hi + j) -> FP16 P in the layout of a B fragment.  One cross-lane op.
__device__ __forceinline__ f16x8 softmax_tile(f32x8 s, int tile, int hi, KeyRange r, HeadState& st) {
    const int base = tile * 16;
    if (base < r.lo || base + 16 > r.tree) {  // edge tile: uniform branch
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int a = base + hi * 8 + j;
            const bool seen = a >= r.lo && a < r.end && (a < r.tree || ((r.mask >> ((a - r.tree) & 31)) & 1u) != 0u);
            s[j] = seen ? s[j] : -INFINITY;
        }
    }
    float tm = s[0];
#pragma unroll
    for (int j = 1; j < 8; ++j) tm = fmaxf(tm, s[j]);
    tm = fmaxf(tm, prim::swap_half_f(tm));
    if (tm > st.ref + kHead) {
        const float alpha = prim::exp2_raw(st.ref - tm);  // 0 for the first valid tile
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) st.o[dt] *= alpha;
        st.l *= alpha;
        st.ref = tm;
    }
    const float off = kBias - st.ref;
    f16x8 p;
    float l = st.l;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        p[j] = static_cast<_Float16>(prim::exp2_raw(s[j] + off));
        l += static_cast<float>(p[j]);  // normalise with the rounded weights that PV uses
    }
    st.l = l;
    return p;
}

__device__ __forceinline__ f16x8 identity_frag(int l16, int hi) {
    f16x8 e;
#pragma unroll
    for (int j = 0; j < 8; ++j) e[j] = static_cast<_Float16>((hi * 8 + j == l16) ? 1.0f : 0.0f);
    return e;
}

// Q^T as B fragments: lane l16 = head, slot (hi, j) = dim dt*16 + hi*8 + j, already in log2 units.
__device__ __forceinline__ void load_q(const float* qh, int hi, float scale2, f16x8 (&qf)[8]) {
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        const f32x8 v = *reinterpret_cast<const f32x8*>(qh + dt * 16 + hi * 8);
        qf[dt] = __builtin_convertvector(v * scale2, f16x8);
    }
}

__device__ __forceinline__ void store_partials(HeadState& st, int hi, size_t ml, float* po, float* pm, float* pl) {
    const float l = st.l + prim::swap_half_f(st.l);
    if (hi == 0) {
        pm[ml] = (st.ref > kEmpty) ? (st.ref - kBias) * kLn2 : -INFINITY;
        pl[ml] = l;
    }
    float* o = po + ml * 128 + hi * 8;
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) *reinterpret_cast<f32x8*>(o + dt * 16) = st.o[dt];
}

struct SplitTiles { int t0, t1; };
__device__ __forceinline__ SplitTiles split_tiles(int lo, int end, int sp, int num_splits) {
    const int a = lo >> 4, b = (end + 15) >> 4;
    const int per = (max(0, b - a) + num_splits - 1) / num_splits;
    const int t0 = a + sp * per;
    return SplitTiles{t0, min(t0 + per, b)};
}

// ---------------------------------------------------------------------------------------------------- T = 1 (or any T, one row per wave)
template <typename Fmt>
__global__ void __launch_bounds__(32) k_gqa_split_wmma_w1(
    const float* __restrict__ q,
    const typename Fmt::elem* __restrict__ cache_k, const typename Fmt::elem* __restrict__ cache_v,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, bool causal, float scale, int num_splits,
    int split_stride = 0) {
    (void)T; (void)head_dim;
    const int lane = static_cast<int>(threadIdx.x), l16 = lane & 15, hi = lane >> 4;
    const int kvh = static_cast<int>(blockIdx.x), row = static_cast<int>(blockIdx.y), sp = static_cast<int>(blockIdx.z);
    const int stride = (split_stride > 0) ? split_stride : num_splits;
    const int h = kvh * 16 + l16;
    const size_t rh = static_cast<size_t>(row) * n_head + h;
    const size_t ml = rh * stride + sp;

    const KeyRange r = key_range(*d_pos, row, sw_win, causal);
    const SplitTiles tl = split_tiles(r.lo, r.end, sp, num_splits);
    if (tl.t0 >= tl.t1) {
        if (hi == 0) { part_m[ml] = -INFINITY; part_l[ml] = 0.0f; }
        return;
    }

    f16x8 qf[8];
    load_q(q + rh * 128, hi, scale * kLog2e, qf);
    const f16x8 ident = identity_frag(l16, hi);
    const f16x8 zero16 = {0, 0, 0, 0, 0, 0, 0, 0};
    HeadState st;
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) st.o[dt] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};

    auto fetch = [&](int t) {
        const int c = lane_slot(t, l16, r.lo, r.end, kv_cap);
        return Fmt::load_tile(Fmt::key_row(cache_k, c, kvh, n_kv, hi), Fmt::key_row(cache_v, c, kvh, n_kv, hi));
    };
    auto step = [&](const typename Fmt::Tile& tile, int t) {
        f32x8 s = {0, 0, 0, 0, 0, 0, 0, 0};
        Fmt::each_dt(tile.k, hi, [&](int dt, f16x8 kf) { s = prim::mma32(kf, qf[dt], s); });
        const f16x8 p = softmax_tile(s, t, hi, r, st);
        // V arrives as keys x dims; the PV product needs dims x keys.  Multiplying by I transposes it in registers.
        Fmt::each_dt(tile.v, hi, [&](int dt, f16x8 vf) { st.o[dt] = prim::mma32(prim::mma16(vf, ident, zero16), p, st.o[dt]); });
    };

    if constexpr (sizeof(typename Fmt::Tile) <= 96) {
        // Q4_1: 24 VGPRs per raw tile.  Three rotating buffers keep two tiles in flight, so VRAM latency hides behind two steps.
        // b and c start uninitialised on purpose: a copy of a would mark their registers as pending, and LLVM would wait for the previous tile in
        // front of every prefetch. A buffer is only read after the fetch for its tile index.
        typename Fmt::Tile a = fetch(tl.t0), b, c;
        if (tl.t0 + 1 < tl.t1) b = fetch(tl.t0 + 1);
        int t = tl.t0;
        for (;;) {
            if (t + 2 < tl.t1) c = fetch(t + 2);
            step(a, t); if (++t >= tl.t1) break;
            if (t + 2 < tl.t1) a = fetch(t + 2);
            step(b, t); if (++t >= tl.t1) break;
            if (t + 2 < tl.t1) b = fetch(t + 2);
            step(c, t); if (++t >= tl.t1) break;
        }
    } else {
        // FP16: 64 VGPRs per tile, and the window gives each split only a few tiles.  All 16 loads of a tile go out together.
        for (int t = tl.t0; t < tl.t1; ++t) step(fetch(t), t);
    }
    store_partials(st, hi, ml, part_o, part_m, part_l);
}

// ---------------------------------------------------------------------------------------------------- T = 2..512, 8 rows share a tile
template <typename Fmt, int kRows = 8>
__global__ void __launch_bounds__(kRows * 32) k_gqa_split_wmma_wn(
    const float* __restrict__ q,
    const typename Fmt::elem* __restrict__ cache_k, const typename Fmt::elem* __restrict__ cache_v,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, bool causal, float scale, int num_splits,
    int split_stride = 0, const int* __restrict__ d_tree = nullptr) {
    static_assert(kRows == 8, "wave w dequantises dt block w");
    (void)head_dim;
    const int tid = static_cast<int>(threadIdx.x), wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int kvh = static_cast<int>(blockIdx.x), row0 = static_cast<int>(blockIdx.y) * kRows, sp = static_cast<int>(blockIdx.z);
    const int n_rows = min(kRows, T - row0);
    const int row = row0 + min(wave, n_rows - 1);
    const bool active = wave < n_rows;
    const int stride = (split_stride > 0) ? split_stride : num_splits;
    const int h = kvh * 16 + l16;
    const size_t rh = static_cast<size_t>(row) * n_head + h;
    const size_t ml = rh * stride + sp;

    const int pos0 = *d_pos;
    KeyRange first = key_range(pos0, row0, sw_win, causal, d_tree);
    const KeyRange last = key_range(pos0, row0 + n_rows - 1, sw_win, causal, d_tree), mine = key_range(pos0, row, sw_win, causal, d_tree);
    if (d_tree) {   // depths do not have to grow with the row
        for (int i = 1; i < n_rows; ++i) first.lo = min(first.lo, key_range(pos0, row0 + i, sw_win, causal, d_tree).lo);
    }
    const SplitTiles tl = split_tiles(first.lo, last.end, sp, num_splits);
    if (tl.t0 >= tl.t1) {
        if (active && hi == 0) { part_m[ml] = -INFINITY; part_l[ml] = 0.0f; }
        return;
    }

    // Two tiles: one is read while the next one is written.  Row strides 136 and 24 keep the 128-bit accesses of a wave off each other's banks.
    __shared__ __align__(16) _Float16 s_k[2][16][136];
    __shared__ __align__(16) _Float16 s_vt[2][128][24];

    const f16x8 ident = identity_frag(l16, hi);
    const f16x8 zero16 = {0, 0, 0, 0, 0, 0, 0, 0};
    const int dt_own = wave;
    struct Pair { typename Fmt::Block k, v; };
    auto fetch = [&](int t) {
        const int c = lane_slot(t, l16, first.lo, last.end, kv_cap);
        return Pair{Fmt::load_block(Fmt::key_row(cache_k, c, kvh, n_kv, hi), dt_own),
                    Fmt::load_block(Fmt::key_row(cache_v, c, kvh, n_kv, hi), dt_own)};
    };
    auto stage = [&](const Pair& raw, int b) {
        *reinterpret_cast<f16x8*>(&s_k[b][l16][dt_own * 16 + hi * 8]) = Fmt::block_frag(raw.k, hi, dt_own);
        *reinterpret_cast<f16x8*>(&s_vt[b][dt_own * 16 + l16][hi * 8]) = prim::mma16(Fmt::block_frag(raw.v, hi, dt_own), ident, zero16);
    };

    f16x8 qf[8];
    HeadState st;
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) st.o[dt] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    load_q(q + rh * 128, hi, scale * kLog2e, qf);

    Pair raw = fetch(tl.t0);
    stage(raw, 0);
    prim::lds_barrier();
    int b = 0;
    for (int t = tl.t0; t < tl.t1; ++t) {
        const bool more = t + 1 < tl.t1;
        if (more) raw = fetch(t + 1);
        if (active) {
            // One group-memory round trip for all K fragments; the V loads overlap with the QK products and reuse their registers.
            f16x8 f[8];
            f32x8 s = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) f[dt] = *reinterpret_cast<const f16x8*>(&s_k[b][l16][dt * 16 + hi * 8]);
            prim::keep_order();
#pragma unroll
            for (int part = 0; part < 2; ++part) {
#pragma unroll
                for (int dt = part * 4; dt < part * 4 + 4; ++dt) s = prim::mma32(f[dt], qf[dt], s);
                prim::keep_order();
#pragma unroll
                for (int dt = part * 4; dt < part * 4 + 4; ++dt) f[dt] = *reinterpret_cast<const f16x8*>(&s_vt[b][dt * 16 + l16][hi * 8]);
                prim::keep_order();
            }
            const f16x8 p = softmax_tile(s, t, hi, mine, st);
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) st.o[dt] = prim::mma32(f[dt], p, st.o[dt]);
        }
        if (more) {
            stage(raw, b ^ 1);
            // One barrier per tile: everybody has finished reading buffer b, and buffer b ^ 1 is complete.
            prim::lds_barrier();
        }
        b ^= 1;
    }
    if (active) store_partials(st, hi, ml, part_o, part_m, part_l);
}

// Split counts. The reduce step takes at most 64 splits, the partial buffers hold rows x splits <= 1,024.
//   global layers:   64 up to T = 8, 32 up to 16, then 16 up to 64 rows and 1,024 / T above
//   windowed layers: about 129 tiles per KV head -> 32 at T = 1, 16 up to 16, then 256 / T, but at least 2
__host__ __device__ __forceinline__ int gqa_split_wmma_splits(int T, int sw_win) {
    const bool window = sw_win > 0 && sw_win <= 2048;
    if (T <= 16) return window ? (T == 1 ? 32 : 16) : (T <= 8 ? 64 : 32);
    int s = window ? 8 : 16;
    while (s > 2 && s * T > (window ? 256 : 1024)) s /= 2;
    return s;
}

// Stage 1 for the q4_1 / fp16 branches of run_solo_attention (T = 1..512, n_head = 16 * n_kv, head_dim = 128).
// Returns the number of splits: pass it to launch_gqa_split_reduce as n_gpu_splits and as split_stride. d_tree: see key_range(); only with T = 16.
template <typename Fmt>
inline int launch_gqa_split_wmma(
    const float* q, const typename Fmt::elem* cache_k, const typename Fmt::elem* cache_v,
    float* part_o, float* part_m, float* part_l, const int* d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, bool causal, float scale, hipStream_t stream, const int* d_tree = nullptr) {
    const int splits = gqa_split_wmma_splits(T, sw_win);
    if (T == 1) {
        k_gqa_split_wmma_w1<Fmt><<<dim3(n_kv, T, splits), 32, 0, stream>>>(
            q, cache_k, cache_v, part_o, part_m, part_l, d_pos, T, n_head, n_kv, head_dim, sw_win, kv_cap, causal, scale, splits);
    } else {
        k_gqa_split_wmma_wn<Fmt><<<dim3(n_kv, (T + 7) / 8, splits), 256, 0, stream>>>(
            q, cache_k, cache_v, part_o, part_m, part_l, d_pos, T, n_head, n_kv, head_dim, sw_win, kv_cap, causal, scale, splits, 0, d_tree);
    }
    return splits;
}

// ---------------------------------------------------------------------------------------------------- draft trees
// A pass with a draft tree writes row r of the tree to cache row pos0 + r. Afterwards the accepted rows move together, to pos0, pos0 + 1, ...
struct RowCache { uint32_t* rows; int words, ring; };  // words per row; ring: rows after which the cache starts again, 0 = never
struct KeptRows { int n, row[16]; };                   // ascending and row[0] = 0, so a row is read before anything is written over it

__global__ void __launch_bounds__(256) k_keep_rows(const RowCache* __restrict__ caches, KeptRows keep, int pos0) {
    const RowCache c = caches[blockIdx.x];
    const int word = static_cast<int>(blockIdx.y * 256 + threadIdx.x);
    if (word >= c.words) return;
    const auto at = [&](int r) { return c.rows + static_cast<size_t>(c.ring > 0 ? (pos0 + r) % c.ring : pos0 + r) * c.words + word; };
#pragma unroll 1
    for (int i = 1; i < keep.n; ++i) {
        if (keep.row[i] != i) *at(i) = *at(keep.row[i]);
    }
}

}  // namespace strata::glimmer::hip_da
