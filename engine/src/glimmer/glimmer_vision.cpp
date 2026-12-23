// engine/src/glimmer/glimmer_vision.cpp - Native CPU/RAM vision encoder for Muse-Glimmer 1.5 mmproj GGUF

#include "glimmer_vision.hpp"
#include "glimmer_protocol.hpp"
#include "glimmer_gguf.hpp"
#include "glimmer_host_dequant.hpp"
#include "glimmer_vision_cpu.hpp"
#if defined(STRATA_VISION_CUDA)
#include "glimmer_vision_cuda.hpp"
#endif

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_ONLY_BMP
#include "stb_image.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

namespace strata::glimmer {

namespace {

struct RawTensor {
    const uint8_t* data = nullptr;
    int qtype = 0;
    int n_in = 0;
    int n_out = 0;
    size_t row_bytes = 0;
};

struct LayerWeights {
    RawTensor ln1_w, ln1_b, ln2_w, ln2_b;
    RawTensor q_w, q_b, k_w, k_b, v_w, v_b, out_w, out_b;
    RawTensor ffn_up_w, ffn_up_b, ffn_down_w, ffn_down_b;
};

#if defined(STRATA_VISION_CUDA)
inline bool vision_cuda_env_allowed() noexcept {
    static const bool ok = []() {
        const char* e = std::getenv("MUSE_VISION_CPU");
        return !(e && *e && *e != '0');
    }();
    return ok;
}

inline uint16_t f32_to_bf16_rne_host(float v) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(float));
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    const uint32_t rounding_bias = 0x00007FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}
#endif

// y[T, n_out] = x[T, n_in] * W^T + bias, optionally followed by GELU.
void linear_batch(vision_cpu::VisionCpu& cpu, const RawTensor& w, const float* bias, const float* x, float* y, int T,
                  bool use_gpu = false, bool x_staged = false, bool gelu = false) {
    const int N = w.n_out;
    const int K = w.n_in;
    if (T <= 0 || N <= 0) return;
    (void)use_gpu;
    (void)x_staged;
#if defined(STRATA_VISION_CUDA)
    if (use_gpu && vision_cuda_env_allowed() && w.data != nullptr) {
        bool gpu_ok = false;
        if (vision_cuda::has_cached_weight(w.data)) {
            gpu_ok = vision_cuda::linear_bf16(w.data, nullptr, K, N, x, y, T, x_staged);
        } else if (w.qtype == 30 && w.row_bytes == static_cast<size_t>(K) * 2u) {
            gpu_ok = vision_cuda::linear_bf16(
                w.data, reinterpret_cast<const uint16_t*>(w.data), K, N, x, y, T, x_staged);
        } else {
            // One-time host dequant to BF16 for Q8_0/F32/F16/Q4_* mmproj weights, then cached on GPU.
            std::vector<uint16_t> w_bf16(static_cast<size_t>(N) * static_cast<size_t>(K));
            std::vector<float> tmp_row(static_cast<size_t>(K));
            bool deq_ok = true;
            for (int n = 0; n < N; ++n) {
                const uint8_t* wrow = w.data + static_cast<size_t>(n) * w.row_bytes;
                if (!dequant_row(w.qtype, wrow, tmp_row.data(), K)) {
                    deq_ok = false;
                    break;
                }
                uint16_t* dst = w_bf16.data() + static_cast<size_t>(n) * static_cast<size_t>(K);
                for (int k = 0; k < K; ++k) dst[k] = f32_to_bf16_rne_host(tmp_row[static_cast<size_t>(k)]);
            }
            if (deq_ok) {
                gpu_ok = vision_cuda::linear_bf16(w.data, w_bf16.data(), K, N, x, y, T, x_staged);
            }
        }
        if (gpu_ok) {
            if (bias) {
                for (int t = 0; t < T; ++t) {
                    float* yt = y + static_cast<size_t>(t) * static_cast<size_t>(N);
                    for (int n = 0; n < N; ++n) yt[n] += bias[n];
                }
            }
            if (gelu) cpu.gelu(y, T, N);
            return;
        }
    }
#endif
    cpu.linear(CpuMatrixView{w.data, w.qtype, K, N, w.row_bytes}, bias, x, y, T, gelu);
}

void layer_norm_batch(vision_cpu::VisionCpu& cpu, const float* x, const float* w, const float* b, float* y,
                      int T, int H, float eps) {
    cpu.parallel_for(T, [&](int t, int) {
        const float* xr = x + static_cast<size_t>(t) * H;
        float* yr = y + static_cast<size_t>(t) * H;
        double mean = 0.0;
        for (int i = 0; i < H; ++i) mean += xr[i];
        mean /= static_cast<double>(H);
        double var = 0.0;
        for (int i = 0; i < H; ++i) {
            const double d = xr[i] - mean;
            var += d * d;
        }
        const float inv = 1.0f / std::sqrt(static_cast<float>(var / static_cast<double>(H)) + eps);
        for (int i = 0; i < H; ++i) {
            yr[i] = (xr[i] - static_cast<float>(mean)) * inv * w[i] + (b ? b[i] : 0.0f);
        }
    });
}

void add_batch(vision_cpu::VisionCpu& cpu, float* x, const float* y, int T, int H) {
    cpu.parallel_for(T, [&](int t, int) {
        const size_t row = static_cast<size_t>(t) * H;
        for (int i = 0; i < H; ++i) x[row + i] += y[row + i];
    });
}

void rms_norm_inplace_no_weight(vision_cpu::VisionCpu& cpu, float* x, int T, int H, float eps) {
    cpu.parallel_for(T, [&](int t, int) {
        float* row = x + static_cast<size_t>(t) * H;
        double sum_sq = 0.0;
        for (int i = 0; i < H; ++i) {
            const double v = static_cast<double>(row[i]);
            sum_sq += v * v;
        }
        const float inv = 1.0f / std::sqrt(static_cast<float>(sum_sq / static_cast<double>(H)) + eps);
        for (int i = 0; i < H; ++i) {
            row[i] *= inv;
        }
    });
}

} // namespace

struct GlimmerVision::Impl {
    GgufReader reader;
    mutable std::vector<std::vector<uint8_t>> owned_bufs;

    int image_size = 896;
    int patch_size = 14;
    int merge_size = 2;
    int n_embd = 1536;
    int n_ff = 8960;
    int n_layers = 50;
    int n_head = 16;
    int proj_dim = 6656;
    float eps = 1e-5f;
    float mean[3] = {0.5f, 0.5f, 0.5f};
    float std_v[3] = {0.5f, 0.5f, 0.5f};

    RawTensor patch_w0, patch_w1, pos_embd;
    RawTensor pre_ln_w, pre_ln_b, post_ln_w, post_ln_b;
    RawTensor mm0, mm1, mm2;
    std::vector<LayerWeights> layers;

    RawTensor get_tensor(const std::string& name, bool required = true) {
        size_t sidx = 0;
        const GgufTensorInfo* ti = reader.find_tensor(name, &sidx);
        if (!ti) {
            if (required) throw std::runtime_error("mmproj missing tensor: " + name);
            return RawTensor{};
        }
        if (!reader.tensor_in_bounds(*ti, sidx)) {
            throw std::runtime_error("mmproj tensor out of bounds: " + name);
        }
        RawTensor r;
        r.qtype = ti->qtype;
        constexpr uint64_t kMaxInt = static_cast<uint64_t>(std::numeric_limits<int>::max());
        if (ti->dims.size() == 1) {
            if (ti->dims[0] == 0 || ti->dims[0] > kMaxInt) {
                throw std::runtime_error("mmproj tensor has invalid shape: " + name);
            }
            r.n_in = static_cast<int>(ti->dims[0]);
            r.n_out = 1;
        } else if (ti->dims.size() >= 2) {
            if (ti->dims[0] == 0 || ti->dims[0] > kMaxInt ||
                ti->dims[1] == 0 || ti->dims[1] > kMaxInt) {
                throw std::runtime_error("mmproj tensor has invalid shape: " + name);
            }
            r.n_in = static_cast<int>(ti->dims[0]);
            r.n_out = static_cast<int>(ti->dims[1]);
        }
        r.row_bytes = qtype_row_bytes(r.qtype, r.n_in);
        if (r.n_in <= 0 || r.n_out <= 0 || r.row_bytes == 0) {
            throw std::runtime_error("mmproj tensor has invalid shape or qtype: " + name);
        }
        if (ti->dims.size() > 2) {
            const uint64_t max_rows = std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(r.row_bytes);
            uint64_t n_rows = 1;
            for (size_t d = 1; d < ti->dims.size(); ++d) {
                if (ti->dims[d] == 0 || ti->dims[d] > max_rows / n_rows) {
                    throw std::runtime_error("mmproj tensor exceeds bounds: " + name);
                }
                n_rows *= ti->dims[d];
            }
        }
        const uint8_t* ptr = reader.shard(sidx).tensor_ptr(*ti);
        if (!ptr) {
            std::vector<uint8_t> buf;
            reader.read_tensor_bytes(name, buf);
            owned_bufs.push_back(std::move(buf));
            ptr = owned_bufs.back().data();
        }
        r.data = ptr;
        return r;
    }

    static const float* as_f32(const RawTensor& t, const std::string& label) {
        if (!t.data || t.qtype != 0) {
            throw std::runtime_error("mmproj expected F32 tensor for " + label +
                                     " (got qtype " + std::to_string(t.qtype) + ")");
        }
        return reinterpret_cast<const float*>(t.data);
    }
};

GlimmerVision::GlimmerVision() : impl_(std::make_unique<Impl>()) {}
GlimmerVision::~GlimmerVision() {
    release_gpu_cache();
}

void GlimmerVision::set_use_gpu(bool enable) {
    if (use_gpu_ && !enable) {
        release_gpu_cache();
    }
    use_gpu_ = enable;
}

void GlimmerVision::release_gpu_cache() {
#if defined(STRATA_VISION_CUDA)
    vision_cuda::clear_cache();
#endif
}

bool GlimmerVision::load(const std::string& mmproj_gguf, std::string& err) {
    release_gpu_cache();
    try {
        impl_->owned_bufs.clear();
        impl_->reader = GgufReader::open(mmproj_gguf, /*use_mmap=*/true);

        impl_->proj_dim   = impl_->reader.get_i32("clip.vision.projection_dim", impl_->proj_dim);
        impl_->image_size = impl_->reader.get_i32("clip.vision.image_size", impl_->image_size);
        impl_->patch_size = impl_->reader.get_i32("clip.vision.patch_size", impl_->patch_size);
        impl_->n_embd     = impl_->reader.get_i32("clip.vision.embedding_length", impl_->n_embd);
        impl_->n_ff       = impl_->reader.get_i32("clip.vision.feed_forward_length", impl_->n_ff);
        impl_->n_layers   = impl_->reader.get_i32("clip.vision.block_count", impl_->n_layers);
        impl_->n_head     = impl_->reader.get_i32("clip.vision.attention.head_count", impl_->n_head);
        impl_->merge_size = impl_->reader.get_i32("clip.vision.spatial_merge_size", impl_->merge_size);
        impl_->eps        = impl_->reader.get_f32("clip.vision.attention.layer_norm_epsilon", impl_->eps);

        const auto mean_arr = impl_->reader.get_f32_array("clip.vision.image_mean");
        if (mean_arr.size() == 3) std::memcpy(impl_->mean, mean_arr.data(), 12);
        const auto std_arr = impl_->reader.get_f32_array("clip.vision.image_std");
        if (std_arr.size() == 3) std::memcpy(impl_->std_v, std_arr.data(), 12);

        impl_->patch_w0 = impl_->get_tensor("v.patch_embd.weight");
        impl_->patch_w1 = impl_->get_tensor("v.patch_embd.weight.1", false);
        impl_->pos_embd = impl_->get_tensor("v.position_embd.weight");
        impl_->pre_ln_w = impl_->get_tensor("v.pre_ln.weight");
        impl_->pre_ln_b = impl_->get_tensor("v.pre_ln.bias");
        impl_->post_ln_w = impl_->get_tensor("v.post_ln.weight");
        impl_->post_ln_b = impl_->get_tensor("v.post_ln.bias");
        impl_->mm0 = impl_->get_tensor("mm.0.weight");
        impl_->mm1 = impl_->get_tensor("mm.1.weight");
        impl_->mm2 = impl_->get_tensor("mm.2.weight");
        impl_->layers.resize(static_cast<size_t>(impl_->n_layers));
        for (int l = 0; l < impl_->n_layers; ++l) {
            const std::string pfx = "v.blk." + std::to_string(l) + ".";
            auto& lw = impl_->layers[l];
            lw.ln1_w = impl_->get_tensor(pfx + "ln1.weight");
            lw.ln1_b = impl_->get_tensor(pfx + "ln1.bias");
            lw.ln2_w = impl_->get_tensor(pfx + "ln2.weight");
            lw.ln2_b = impl_->get_tensor(pfx + "ln2.bias");
            lw.q_w = impl_->get_tensor(pfx + "attn_q.weight");
            lw.q_b = impl_->get_tensor(pfx + "attn_q.bias");
            lw.k_w = impl_->get_tensor(pfx + "attn_k.weight");
            lw.k_b = impl_->get_tensor(pfx + "attn_k.bias");
            lw.v_w = impl_->get_tensor(pfx + "attn_v.weight");
            lw.v_b = impl_->get_tensor(pfx + "attn_v.bias");
            lw.out_w = impl_->get_tensor(pfx + "attn_out.weight");
            lw.out_b = impl_->get_tensor(pfx + "attn_out.bias");
            lw.ffn_up_w = impl_->get_tensor(pfx + "ffn_up.weight");
            lw.ffn_up_b = impl_->get_tensor(pfx + "ffn_up.bias");
            lw.ffn_down_w = impl_->get_tensor(pfx + "ffn_down.weight");
            lw.ffn_down_b = impl_->get_tensor(pfx + "ffn_down.bias");
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }

    proj_dim_ = impl_->proj_dim;
    image_size_ = impl_->image_size;
    patch_size_ = impl_->patch_size;
    merge_size_ = impl_->merge_size;
    loaded_ = true;
    return true;
}

bool GlimmerVision::encode_image_file(const std::string& image_path, VisionImageResult& out, std::string& err) const {
    if (!loaded_) { err = "vision encoder not loaded"; return false; }
    std::vector<uint8_t> bytes;
    if (!read_file_bytes(image_path, bytes, err)) return false;
    return encode_image_bytes(bytes.data(), bytes.size(), out, err);
}

bool GlimmerVision::encode_image_bytes(const uint8_t* data, size_t size, VisionImageResult& out, std::string& err) const {
    if (!loaded_) { err = "vision encoder not loaded"; return false; }
    if (!data || size == 0 || size > static_cast<size_t>(std::numeric_limits<int>::max())) {
        err = "failed to decode image: invalid buffer";
        return false;
    }

    int img_w = 0, img_h = 0, img_c = 0;
    unsigned char* raw = stbi_load_from_memory(data, static_cast<int>(size), &img_w, &img_h, &img_c, 3);
    if (!raw) { err = "failed to decode image bytes"; return false; }
    std::unique_ptr<unsigned char, decltype(&stbi_image_free)> raw_guard(raw, &stbi_image_free);

    const int P = impl_->patch_size;
    const int H = impl_->n_embd;
    const int I = impl_->n_ff;
    const int n_head = impl_->n_head;
    const int head_dim = H / n_head;
    const int M = impl_->merge_size;
    const int align = P * M;
    const int req = std::max(img_w, img_h);
    const int S = std::max(align * 8, std::min(impl_->image_size, ((req + align - 1) / align) * align));
    const int grid = S / P;
    const int n_patches = grid * grid;
    int n_threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    if (const char* lim = std::getenv("NCXV_THREADS")) {
        char* end = nullptr;
        const long v = std::strtol(lim, &end, 10);
        if (end == lim || *end != '\0' || v <= 0) {
            err = "NCXV_THREADS must be a positive integer";
            return false;
        }
        const long max_i = static_cast<long>(std::numeric_limits<int>::max());
        n_threads = std::min(n_threads, static_cast<int>(std::min(v, max_i)));
    }

    // Bilinear resize to S x S and normalize with (x/255 - mean) / std
    std::vector<float> pix(static_cast<size_t>(3) * S * S);
    for (int y = 0; y < S; ++y) {
        const float sy = (static_cast<float>(y) + 0.5f) * static_cast<float>(img_h) / static_cast<float>(S) - 0.5f;
        const int y0 = std::max(0, std::min(img_h - 1, static_cast<int>(std::floor(sy))));
        const int y1 = std::min(img_h - 1, y0 + 1);
        const float fy = std::max(0.0f, std::min(1.0f, sy - static_cast<float>(y0)));
        for (int x = 0; x < S; ++x) {
            const float sx = (static_cast<float>(x) + 0.5f) * static_cast<float>(img_w) / static_cast<float>(S) - 0.5f;
            const int x0 = std::max(0, std::min(img_w - 1, static_cast<int>(std::floor(sx))));
            const int x1 = std::min(img_w - 1, x0 + 1);
            const float fx = std::max(0.0f, std::min(1.0f, sx - static_cast<float>(x0)));
            for (int c = 0; c < 3; ++c) {
                const float v00 = raw[(y0 * img_w + x0) * 3 + c];
                const float v01 = raw[(y0 * img_w + x1) * 3 + c];
                const float v10 = raw[(y1 * img_w + x0) * 3 + c];
                const float v11 = raw[(y1 * img_w + x1) * 3 + c];
                const float v0 = v00 + (v01 - v00) * fx;
                const float v1 = v10 + (v11 - v10) * fx;
                const float v = (v0 + (v1 - v0) * fy) / 255.0f;
                pix[(static_cast<size_t>(c) * S + y) * S + x] = (v - impl_->mean[c]) / impl_->std_v[c];
            }
        }
    }
    raw_guard.reset();

    vision_cpu::VisionCpu cpu(n_threads, n_patches, head_dim);
    std::vector<float> x(static_cast<size_t>(n_patches) * H);
    std::vector<float> norm(static_cast<size_t>(n_patches) * H);

    // Patch embedding: [n_patches, H]. A still image feeds the same pixels to both temporal kernels.
    {
        const int patch_k = 3 * P * P;
        std::vector<float> patches(static_cast<size_t>(n_patches) * patch_k);
        for (int pid = 0; pid < n_patches; ++pid) {
            const int py = pid / grid, px = pid % grid;
            float* dst = patches.data() + static_cast<size_t>(pid) * patch_k;
            for (int c = 0; c < 3; ++c) {
                for (int dy = 0; dy < P; ++dy) {
                    const size_t src = (static_cast<size_t>(c) * S + (py * P + dy)) * S + (px * P);
                    std::memcpy(dst + (c * P + dy) * P, pix.data() + src, P * sizeof(float));
                }
            }
        }
        const auto embed = [&](const RawTensor& w, const char* label, float* dst) {
            const RawTensor flat{reinterpret_cast<const uint8_t*>(Impl::as_f32(w, label)), kQTypeF32, patch_k, H,
                                 static_cast<size_t>(patch_k) * sizeof(float)};
            linear_batch(cpu, flat, nullptr, patches.data(), dst, n_patches);
        };
        embed(impl_->patch_w0, "patch_w0", x.data());
        if (impl_->patch_w1.data) {
            embed(impl_->patch_w1, "patch_w1", norm.data());
            add_batch(cpu, x.data(), norm.data(), n_patches, H);
        }
    }

    // Add learned position embeddings (bilinearly interpolated from 32x32 if grid != 32)
    const int pos_n = impl_->pos_embd.n_out;
    const int pos_g = static_cast<int>(std::round(std::sqrt(static_cast<double>(pos_n))));
    const float* pe = Impl::as_f32(impl_->pos_embd, "pos_embd");
    for (int py = 0; py < grid; ++py) {
        const float sy = (static_cast<float>(py) + 0.5f) * static_cast<float>(pos_g) / static_cast<float>(grid) - 0.5f;
        const int y0 = std::max(0, std::min(pos_g - 1, static_cast<int>(std::floor(sy))));
        const int y1 = std::min(pos_g - 1, y0 + 1);
        const float fy = std::max(0.0f, std::min(1.0f, sy - static_cast<float>(y0)));
        for (int px = 0; px < grid; ++px) {
            const float sx = (static_cast<float>(px) + 0.5f) * static_cast<float>(pos_g) / static_cast<float>(grid) - 0.5f;
            const int x0 = std::max(0, std::min(pos_g - 1, static_cast<int>(std::floor(sx))));
            const int x1 = std::min(pos_g - 1, x0 + 1);
            const float fx = std::max(0.0f, std::min(1.0f, sx - static_cast<float>(x0)));
            const float* p00 = pe + static_cast<size_t>(y0 * pos_g + x0) * H;
            const float* p01 = pe + static_cast<size_t>(y0 * pos_g + x1) * H;
            const float* p10 = pe + static_cast<size_t>(y1 * pos_g + x0) * H;
            const float* p11 = pe + static_cast<size_t>(y1 * pos_g + x1) * H;
            float* dst = x.data() + static_cast<size_t>(py * grid + px) * H;
            for (int h = 0; h < H; ++h) {
                const float v0 = p00[h] + (p01[h] - p00[h]) * fx;
                const float v1 = p10[h] + (p11[h] - p10[h]) * fx;
                dst[h] += v0 + (v1 - v0) * fy;
            }
        }
    }

    // Pre-LN
    std::vector<float> q(static_cast<size_t>(n_patches) * H);
    std::vector<float> k(static_cast<size_t>(n_patches) * H);
    std::vector<float> v(static_cast<size_t>(n_patches) * H);
    std::vector<float> attn_out(static_cast<size_t>(n_patches) * H);
    std::vector<float> branch(static_cast<size_t>(n_patches) * H);
    // Attention borrows the FFN buffer for its packed keys and values.
    const size_t kv_floats = vision_cpu::panel_floats(n_patches, n_head, head_dim);
    std::vector<float> ffn(std::max(static_cast<size_t>(n_patches) * I, 2 * kv_floats));

    layer_norm_batch(cpu, x.data(), Impl::as_f32(impl_->pre_ln_w, "pre_ln_w"),
                     Impl::as_f32(impl_->pre_ln_b, "pre_ln_b"),
                     x.data(), n_patches, H, impl_->eps);

    // 2D RoPE (rope_base=10000): first half of head_dim uses 1-indexed width pos, second half uses height pos.
    const int half_d = head_dim >> 1;
    const int qtr_d = half_d >> 1;
    std::vector<float> rope_cos(static_cast<size_t>(grid) * qtr_d), rope_sin(static_cast<size_t>(grid) * qtr_d);
    for (int pos = 0; pos < grid; ++pos) {
        for (int i = 0; i < qtr_d; ++i) {
            const float freq = std::pow(10000.0f, -static_cast<float>(2 * i) / static_cast<float>(half_d));
            const float a = static_cast<float>(pos + 1) * freq;
            rope_cos[static_cast<size_t>(pos) * qtr_d + i] = std::cos(a);
            rope_sin[static_cast<size_t>(pos) * qtr_d + i] = std::sin(a);
        }
    }
    const auto apply_rope_2d = [&](float* buf) {
        cpu.parallel_for(n_patches, [&](int t, int) {
            const size_t pos_w = static_cast<size_t>(t % grid) * qtr_d, pos_h = static_cast<size_t>(t / grid) * qtr_d;
            const float *cw = rope_cos.data() + pos_w, *sw = rope_sin.data() + pos_w;
            const float *ch = rope_cos.data() + pos_h, *sh = rope_sin.data() + pos_h;
            for (int hd = 0; hd < n_head; ++hd) {
                float* vptr = buf + static_cast<size_t>(t) * H + hd * head_dim;
                for (int i = 0; i < qtr_d; ++i) {
                    const float x0 = vptr[2 * i], x1 = vptr[2 * i + 1];
                    vptr[2 * i]     = x0 * cw[i] - x1 * sw[i];
                    vptr[2 * i + 1] = x0 * sw[i] + x1 * cw[i];
                    const float y0 = vptr[half_d + 2 * i], y1 = vptr[half_d + 2 * i + 1];
                    vptr[half_d + 2 * i]     = y0 * ch[i] - y1 * sh[i];
                    vptr[half_d + 2 * i + 1] = y0 * sh[i] + y1 * ch[i];
                }
            }
        });
    };

    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    for (int l = 0; l < impl_->n_layers; ++l) {
        const auto& lw = impl_->layers[l];
        layer_norm_batch(cpu, x.data(), Impl::as_f32(lw.ln1_w, "ln1_w"),
                         Impl::as_f32(lw.ln1_b, "ln1_b"),
                         norm.data(), n_patches, H, impl_->eps);
        const bool gpu_on = use_gpu_;
        linear_batch(cpu, lw.q_w, Impl::as_f32(lw.q_b, "q_b"), norm.data(), q.data(), n_patches, gpu_on, false);
        linear_batch(cpu, lw.k_w, Impl::as_f32(lw.k_b, "k_b"), norm.data(), k.data(), n_patches, gpu_on, true);
        linear_batch(cpu, lw.v_w, Impl::as_f32(lw.v_b, "v_b"), norm.data(), v.data(), n_patches, gpu_on, true);

        apply_rope_2d(q.data());
        apply_rope_2d(k.data());

        // Multi-head bidirectional self-attention: GPU path when gated on VisionDeviceMode::Gpu, CPU fallback otherwise.
        bool attn_done = false;
#if defined(STRATA_VISION_CUDA)
        if (gpu_on && vision_cuda_env_allowed()) {
            attn_done = vision_cuda::attention_heads(
                q.data(), k.data(), v.data(), attn_out.data(),
                n_patches, H, head_dim, n_head, attn_scale);
        }
#endif
        if (!attn_done) {
            cpu.attention(q.data(), k.data(), v.data(), attn_out.data(), ffn.data(), ffn.data() + kv_floats,
                          n_patches, H, n_head, attn_scale);
        }

        linear_batch(cpu, lw.out_w, Impl::as_f32(lw.out_b, "out_b"), attn_out.data(), branch.data(), n_patches, gpu_on);
        add_batch(cpu, x.data(), branch.data(), n_patches, H);

        layer_norm_batch(cpu, x.data(), Impl::as_f32(lw.ln2_w, "ln2_w"),
                         Impl::as_f32(lw.ln2_b, "ln2_b"),
                         norm.data(), n_patches, H, impl_->eps);
        linear_batch(cpu, lw.ffn_up_w, Impl::as_f32(lw.ffn_up_b, "ffn_up_b"), norm.data(), ffn.data(), n_patches, gpu_on,
                     /*x_staged=*/false, /*gelu=*/true);
        linear_batch(cpu, lw.ffn_down_w, Impl::as_f32(lw.ffn_down_b, "ffn_down_b"), ffn.data(), branch.data(), n_patches, gpu_on);
        add_batch(cpu, x.data(), branch.data(), n_patches, H);
    }

    // Post-LN
    layer_norm_batch(cpu, x.data(), Impl::as_f32(impl_->post_ln_w, "post_ln_w"),
                     Impl::as_f32(impl_->post_ln_b, "post_ln_b"),
                     x.data(), n_patches, H, impl_->eps);

    // 2x2 pixel-shuffle downsample -> [nx * ny, H * 4] channel-outer: out[c*(ds*ds)+s]
    const int nx = grid / M;
    const int ny = grid / M;
    const int n_tok = nx * ny;
    const int mm = M * M;
    const int merged_dim = mm * H;
    std::vector<float> merged(static_cast<size_t>(n_tok) * merged_dim);
    for (int my = 0; my < ny; ++my) {
        for (int mx = 0; mx < nx; ++mx) {
            float* dst = merged.data() + static_cast<size_t>(my * nx + mx) * merged_dim;
            int s = 0;
            for (int dy = 0; dy < M; ++dy) {
                for (int dx = 0; dx < M; ++dx) {
                    const float* src = x.data() + static_cast<size_t>((my * M + dy) * grid + (mx * M + dx)) * H;
                    for (int c = 0; c < H; ++c) {
                        dst[c * mm + s] = src[c];
                    }
                    ++s;
                }
            }
        }
    }

    // Projector: mm.0 (GELU) -> mm.1 (GELU) -> mm.2 -> perception_emb_norm (weight-less RMSNorm, eps=1e-5)
    std::vector<float> h0(static_cast<size_t>(n_tok) * impl_->mm0.n_out);
    std::vector<float> h1(static_cast<size_t>(n_tok) * impl_->mm1.n_out);
    out.n_tokens = n_tok;
    out.nx = nx;
    out.ny = ny;
    out.proj_dim = impl_->mm2.n_out;
    out.emb.resize(static_cast<size_t>(n_tok) * out.proj_dim);

    linear_batch(cpu, impl_->mm0, nullptr, merged.data(), h0.data(), n_tok, use_gpu_, false, /*gelu=*/true);
    linear_batch(cpu, impl_->mm1, nullptr, h0.data(), h1.data(), n_tok, use_gpu_, false, /*gelu=*/true);
    linear_batch(cpu, impl_->mm2, nullptr, h1.data(), out.emb.data(), n_tok, use_gpu_);

    constexpr float kPerceptionEmbNormEps = 1e-5f;
    rms_norm_inplace_no_weight(cpu, out.emb.data(), n_tok, out.proj_dim, kPerceptionEmbNormEps);
    return true;
}

} // namespace strata::glimmer
