#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "ternary/transformer_block.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace ternary {

namespace {

struct alignas(16) BlockOpParamsGPU {
    uint32_t M;
    uint32_t D;
    float    eps;
    uint32_t pad;
};

struct alignas(16) RopeParamsGPU {
    uint32_t M;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t pos_offset;
    float    theta;
    uint32_t pad0;
    uint32_t pad1;
};

struct alignas(16) AttnParamsGPU {
    uint32_t M;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t pos_offset;
    uint32_t max_seq;
    float    scale;
    uint32_t pad;
};

struct alignas(16) FfnParamsGPU {
    uint32_t M;
    uint32_t D_ff;
    uint32_t act_mode;
    uint32_t pad;
};

double median_of(std::vector<double>& v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const std::size_t mid = v.size() / 2;
    return (v.size() % 2 == 1) ? v[mid] : 0.5 * (v[mid - 1] + v[mid]);
}

std::vector<uint16_t> make_norm_weights(std::size_t dim, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> dist(0.8f, 1.2f);
    std::vector<uint16_t> w(dim);
    for (std::size_t i = 0; i < dim; ++i) w[i] = float_to_fp16(dist(rng));
    return w;
}

PackedWeights make_packed_proj(std::size_t N, std::size_t K, uint64_t seed, bool per_channel_scales) {
    auto sw = generate_synthetic_weights(N, K, seed);
    if (per_channel_scales) {
        for (std::size_t n = 0; n < N; ++n) {
            const uint16_t s0 = sw.scales_fp16[n * sw.num_k_blocks];
            for (std::size_t b = 1; b < sw.num_k_blocks; ++b) {
                sw.scales_fp16[n * sw.num_k_blocks + b] = s0;
            }
        }
    }
    return pack_all_layouts(sw.trits.data(), sw.scales_fp16.data(), N, K);
}

inline void encode_rmsnorm(
    id<MTLComputeCommandEncoder> enc,
    MetalContext&                ctx,
    const BufferView&            X,
    const BufferView&            W,
    const BufferView&            Y,
    std::size_t                  M,
    std::size_t                  D,
    float                        eps
) {
    BlockOpParamsGPU p{static_cast<uint32_t>(M), static_cast<uint32_t>(D), eps, 0u};
    id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)ctx.get_pipeline("rmsnorm_f16");
    [enc setComputePipelineState:pso];
    [enc setBuffer:(__bridge id<MTLBuffer>)X.mtl_buffer offset:X.offset atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)W.mtl_buffer offset:W.offset atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)Y.mtl_buffer offset:Y.offset atIndex:2];
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

inline void encode_gs_g128(
    id<MTLComputeCommandEncoder> enc,
    MetalContext&                ctx,
    const BufferView&            X,
    const BufferView&            gs,
    std::size_t                  M,
    std::size_t                  K
) {
    BlockOpParamsGPU p{static_cast<uint32_t>(M), static_cast<uint32_t>(K), 0.0f, 0u};
    const uint32_t ng = static_cast<uint32_t>(K >> 7);
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx.get_pipeline("gs_g128_f16")];
    [enc setBuffer:(__bridge id<MTLBuffer>)X.mtl_buffer offset:X.offset atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)gs.mtl_buffer offset:gs.offset atIndex:1];
    [enc setBytes:&p length:sizeof(p) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(ng, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

inline void encode_rmsnorm_quant_i8(
    id<MTLComputeCommandEncoder> enc,
    MetalContext&                ctx,
    const BufferView&            X,
    const BufferView&            W,
    const BufferView&            X_q,
    const BufferView&            x_scale,
    std::size_t                  M,
    std::size_t                  D,
    float                        eps
) {
    BlockOpParamsGPU p{static_cast<uint32_t>(M), static_cast<uint32_t>(D), eps, 0u};
    id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)ctx.get_pipeline("rmsnorm_quantize_int8");
    [enc setComputePipelineState:pso];
    [enc setBuffer:(__bridge id<MTLBuffer>)X.mtl_buffer offset:X.offset atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)W.mtl_buffer offset:W.offset atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)X_q.mtl_buffer offset:X_q.offset atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)x_scale.mtl_buffer offset:x_scale.offset atIndex:3];
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

inline void encode_residual_add(
    id<MTLComputeCommandEncoder> enc,
    MetalContext&                ctx,
    const BufferView&            X,
    const BufferView&            R,
    std::size_t                  count
) {
    const uint32_t cnt = static_cast<uint32_t>(count);
    id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)ctx.get_pipeline("residual_add_f16");
    [enc setComputePipelineState:pso];
    [enc setBuffer:(__bridge id<MTLBuffer>)X.mtl_buffer offset:X.offset atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)R.mtl_buffer offset:R.offset atIndex:1];
    [enc setBytes:&cnt length:sizeof(cnt) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((cnt + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

} // namespace

TransformerBlockConfig TransformerBlockConfig::bitnet_2b_4t(std::size_t max_seq, std::size_t max_m) {
    TransformerBlockConfig c;
    c.hidden_size       = 2560;
    c.num_heads         = 20;
    c.num_kv_heads      = 5;
    c.head_dim          = 128;
    c.intermediate_size = 6912;
    c.max_seq_len       = max_seq;
    c.max_batch_m       = max_m;
    c.rms_norm_eps      = 1e-5f;
    c.rope_theta        = 500000.0f;
    c.ffn_act           = FFNActivation::ReLU2;
    c.has_subln         = true;
    return c;
}

TransformerBlockConfig TransformerBlockConfig::llama3_8b_ternary(std::size_t max_seq, std::size_t max_m) {
    TransformerBlockConfig c;
    c.hidden_size       = 4096;
    c.num_heads         = 32;
    c.num_kv_heads      = 8;
    c.head_dim          = 128;
    c.intermediate_size = 14336;
    c.max_seq_len       = max_seq;
    c.max_batch_m       = max_m;
    c.rms_norm_eps      = 1e-5f;
    c.rope_theta        = 500000.0f;
    c.ffn_act           = FFNActivation::SwiGLU;
    c.has_subln         = false;
    return c;
}

BlockWeights generate_synthetic_block_weights(
    const TransformerBlockConfig& cfg,
    uint64_t                      seed,
    bool                          per_channel_scales
) {
    BlockWeights bw;
    const std::size_t D = cfg.hidden_size;
    bw.w_qkv     = make_packed_proj(cfg.qkv_dim(), D, seed + 1, per_channel_scales);
    bw.w_o       = make_packed_proj(D, cfg.q_dim(), seed + 2, per_channel_scales);
    bw.w_gate_up = make_packed_proj(2 * cfg.intermediate_size, D, seed + 3, per_channel_scales);
    bw.w_down    = make_packed_proj(D, cfg.intermediate_size, seed + 4, per_channel_scales);
    bw.attn_norm = make_norm_weights(D, seed + 11);
    bw.ffn_norm  = make_norm_weights(D, seed + 12);
    if (cfg.has_subln) {
        bw.attn_sub_norm = make_norm_weights(cfg.q_dim(), seed + 13);
        bw.ffn_sub_norm  = make_norm_weights(cfg.intermediate_size, seed + 14);
    }
    return bw;
}

BlockWorkspace BlockWorkspace::allocate(MetalContext& ctx, const TransformerBlockConfig& cfg) {
    BlockWorkspace ws;
    const std::size_t M    = cfg.max_batch_m;
    const std::size_t D    = cfg.hidden_size;
    const std::size_t D_ff = cfg.intermediate_size;
    const std::size_t max_d = std::max(D, D_ff);
    ws.norm_out     = ctx.allocate_buffer(M * max_d * sizeof(uint16_t));
    ws.qkv_out      = ctx.allocate_buffer(M * cfg.qkv_dim() * sizeof(uint16_t));
    ws.attn_out     = ctx.allocate_buffer(M * cfg.q_dim() * sizeof(uint16_t));
    ws.proj_out     = ctx.allocate_buffer(M * D * sizeof(uint16_t));
    ws.gate_up_out  = ctx.allocate_buffer(M * 2 * D_ff * sizeof(uint16_t));
    ws.ffn_act_out  = ctx.allocate_buffer(M * D_ff * sizeof(uint16_t));
    ws.k_cache      = ctx.allocate_buffer(cfg.max_seq_len * cfg.kv_dim() * sizeof(uint16_t));
    ws.v_cache      = ctx.allocate_buffer(cfg.max_seq_len * cfg.kv_dim() * sizeof(uint16_t));
    ws.q_scratch_i8 = ctx.allocate_buffer(M * max_d * sizeof(int8_t));
    ws.q_scale_f16  = ctx.allocate_buffer(M * sizeof(uint16_t));
    ws.q_split      = ctx.allocate_buffer(M * cfg.q_dim() * sizeof(uint16_t));
    ws.k_split      = ctx.allocate_buffer(M * cfg.kv_dim() * sizeof(uint16_t));
    ws.v_split      = ctx.allocate_buffer(M * cfg.kv_dim() * sizeof(uint16_t));
    ws.aux_buf      = ctx.allocate_buffer(256 * sizeof(float));
    ws.split_kv_buf = ctx.allocate_buffer(32 * 8 * 130 * sizeof(float));
    const std::size_t gs_groups = std::max(max_d, cfg.q_dim()) / 128 + 2;
    ws.gs_buf       = ctx.allocate_buffer(M * gs_groups * sizeof(float));
    return ws;
}

TernaryTransformerBlock::TernaryTransformerBlock(
    MetalContext&                 ctx,
    const TransformerBlockConfig& cfg,
    const BlockWeights&           weights,
    PrefillLayout                 prefill_layout,
    std::size_t                   m_crossover,
    KernelKind                    decode_kernel,
    LayoutMode                    layout_mode
)
    : ctx_(&ctx),
      cfg_(cfg),
      proj_qkv_(ctx, weights.w_qkv, prefill_layout, m_crossover, decode_kernel, layout_mode),
      proj_o_(ctx, weights.w_o, prefill_layout, m_crossover, decode_kernel, layout_mode),
      proj_gate_up_(ctx, weights.w_gate_up, prefill_layout, m_crossover, decode_kernel, layout_mode),
      proj_down_(ctx, weights.w_down, prefill_layout, m_crossover, decode_kernel, layout_mode) {
    attn_norm_buf_ = ctx.allocate_buffer(weights.attn_norm.size() * sizeof(uint16_t), weights.attn_norm.data());
    ffn_norm_buf_  = ctx.allocate_buffer(weights.ffn_norm.size() * sizeof(uint16_t), weights.ffn_norm.data());
    if (cfg_.has_subln) {
        attn_sub_norm_buf_ = ctx.allocate_buffer(weights.attn_sub_norm.size() * sizeof(uint16_t), weights.attn_sub_norm.data());
        ffn_sub_norm_buf_  = ctx.allocate_buffer(weights.ffn_sub_norm.size() * sizeof(uint16_t), weights.ffn_sub_norm.data());
    }
    pso_copy_          = ctx.get_pipeline("copy_f16");
    pso_rmsnorm_       = ctx.get_pipeline("rmsnorm_f16");
    pso_rmsnorm_m1_    = ctx.get_pipeline("rmsnorm_m1_f16");
    pso_fused_add_     = ctx.get_pipeline("fused_add_rmsnorm_f16");
    pso_fused_add_m1_  = ctx.get_pipeline("fused_add_rmsnorm_m1");
    pso_split_qkv_     = ctx.get_pipeline("split_qkv_f16");
    pso_rope_kv_       = ctx.get_pipeline("rope_kv_append_f16");
    pso_rope_gqa1_     = ctx.get_pipeline("fused_rope_kv_gqa_m1");
    pso_rope_gqa_sub1_ = ctx.get_pipeline("fused_rope_kv_gqa_subln_m1");
    pso_attn_          = ctx.get_pipeline("gqa_causal_attn_f16");
    pso_ffn_sub_       = ctx.get_pipeline("ffn_act_subnorm_f16");
    pso_ffn_sub_m1_    = ctx.get_pipeline("ffn_act_subnorm_m1");
    pso_ffn_act_       = ctx.get_pipeline("ffn_act_mul_f16");
    pso_res_add_       = ctx.get_pipeline("residual_add_f16");
}

TernaryTransformerBlock::TernaryTransformerBlock(
    MetalContext&                 ctx,
    const TransformerBlockConfig& cfg,
    const G128BlockWeights&       weights,
    std::size_t                   m_crossover
)
    : ctx_(&ctx),
      cfg_(cfg),
      proj_qkv_(ctx, weights.w_qkv.N, weights.w_qkv.K, weights.w_qkv.w_2bit_swar.data(), weights.w_qkv.scales.data(), m_crossover),
      proj_o_(ctx, weights.w_o.N, weights.w_o.K, weights.w_o.w_2bit_swar.data(), weights.w_o.scales.data(), m_crossover),
      proj_gate_up_(ctx, weights.w_gate_up.N, weights.w_gate_up.K, weights.w_gate_up.w_2bit_swar.data(), weights.w_gate_up.scales.data(), m_crossover),
      proj_down_(ctx, weights.w_down.N, weights.w_down.K, weights.w_down.w_2bit_swar.data(), weights.w_down.scales.data(), m_crossover) {
    attn_norm_buf_     = ctx.allocate_buffer(weights.attn_norm.size() * sizeof(uint16_t), weights.attn_norm.data());
    ffn_norm_buf_      = ctx.allocate_buffer(weights.ffn_norm.size() * sizeof(uint16_t), weights.ffn_norm.data());
    q_norm_buf_        = ctx.allocate_buffer(weights.q_norm.size() * sizeof(uint16_t), weights.q_norm.data());
    k_norm_buf_        = ctx.allocate_buffer(weights.k_norm.size() * sizeof(uint16_t), weights.k_norm.data());
    rope_inv_freq_buf_ = ctx.allocate_buffer(weights.rope_inv_freq.size() * sizeof(float), weights.rope_inv_freq.data());
    pso_copy_          = ctx.get_pipeline("copy_f16");
    pso_rmsnorm_       = ctx.get_pipeline("rmsnorm_f16");
    pso_rmsnorm_m1_    = ctx.get_pipeline("rmsnorm_m1_f16");
    pso_fused_add_     = ctx.get_pipeline("fused_add_rmsnorm_f16");
    pso_fused_add_m1_  = ctx.get_pipeline("fused_add_rmsnorm_m1");
    pso_split_qkv_     = ctx.get_pipeline("split_qkv_f16");
    pso_rope_kv_       = ctx.get_pipeline("rope_kv_append_f16");
    pso_rope_gqa1_     = ctx.get_pipeline("fused_rope_kv_gqa_m1");
    pso_rope_gqa_sub1_ = ctx.get_pipeline("fused_rope_kv_gqa_subln_m1");
    pso_qknorm_rope_   = ctx.get_pipeline("qknorm_rope_kv_append_f16");
    pso_qknorm_gqa1_   = ctx.get_pipeline("fused_qknorm_rope_kv_gqa_m1");
    pso_attn_          = ctx.get_pipeline("gqa_causal_attn_f16");
    pso_ffn_sub_       = ctx.get_pipeline("ffn_act_subnorm_f16");
    pso_ffn_sub_m1_    = ctx.get_pipeline("ffn_act_subnorm_m1");
    pso_ffn_act_       = ctx.get_pipeline("ffn_act_mul_f16");
    pso_res_add_       = ctx.get_pipeline("residual_add_f16");
}

std::size_t TernaryTransformerBlock::allocated_weight_bytes() const noexcept {
    return proj_qkv_.allocated_weight_bytes() + proj_o_.allocated_weight_bytes() +
           proj_gate_up_.allocated_weight_bytes() + proj_down_.allocated_weight_bytes() +
           attn_norm_buf_.size_bytes() + ffn_norm_buf_.size_bytes() +
           attn_sub_norm_buf_.size_bytes() + ffn_sub_norm_buf_.size_bytes();
}

void TernaryTransformerBlock::encode(
    void*             compute_encoder,
    const BufferView& X,
    const BufferView& Y,
    BlockWorkspace&   ws,
    std::size_t       M,
    std::size_t       pos_offset,
    bool              fused_norm_quant,
    KernelKind        decode_override,
    KernelKind        prefill_override,
    bool              skip_final_residual,
    const BufferView* pending_residual
) const {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)compute_encoder;
    const std::size_t D     = cfg_.hidden_size;
    const std::size_t q_dim = cfg_.q_dim();
    const std::size_t kv_dim= cfg_.kv_dim();
    const std::size_t qkv_d = cfg_.qkv_dim();
    const std::size_t D_ff  = cfg_.intermediate_size;
    const bool is_prefill   = (M >= proj_qkv_.m_crossover());
    const KernelKind lin_k  = is_prefill ? prefill_override : decode_override;
    const bool use_fused_i8 = fused_norm_quant && is_prefill &&
                              (lin_k == KernelKind::GemmW4A8MppPerCh || lin_k == KernelKind::GemmW8A8MppPerCh);
    const bool use_m_nosx = (lin_k == KernelKind::Gemv2BitG128MNoSx);
    auto enc_lin = [&](const DualTernaryLinear& proj, const BufferView& Xin, const BufferView& Yout, std::size_t Kdim) {
        if (use_m_nosx) {
            const BufferView gs = ws.gs_buf.view();
            encode_gs_g128(enc, *ctx_, Xin, gs, M, Kdim);
            proj.encode_g128_m_nosx(compute_encoder, Xin, Yout, gs, M);
        } else {
            proj.encode(compute_encoder, Xin, Yout, M, lin_k);
        }
    };

    // 1. Copy X -> Y on GPU so residual_add accumulates cleanly in-place (skipped when X == Y!)
    if (Y.mtl_buffer != X.mtl_buffer || Y.offset != X.offset) {
        const uint32_t cnt = static_cast<uint32_t>(M * D);
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso_copy_];
        [enc setBuffer:(__bridge id<MTLBuffer>)X.mtl_buffer offset:X.offset atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)Y.mtl_buffer offset:Y.offset atIndex:1];
        [enc setBytes:&cnt length:sizeof(cnt) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((cnt + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    const bool use_split_kv = (M == 1 && cfg_.head_dim == 128 && pos_offset >= 256 && cfg_.num_heads <= 32);
    auto enc_split_kv = [&](uint32_t mode, const BufferView& q_v, const BufferView& k_v, const BufferView& v_v) {
        AttnParamsGPU ap{1u, static_cast<uint32_t>(cfg_.num_heads), static_cast<uint32_t>(cfg_.num_kv_heads),
                         static_cast<uint32_t>(cfg_.head_dim), static_cast<uint32_t>(pos_offset),
                         static_cast<uint32_t>(cfg_.max_seq_len),
                         (cfg_.attn_mscale * cfg_.attn_mscale) / std::sqrt(static_cast<float>(cfg_.head_dim)), 0u};
        const float eps = cfg_.rms_norm_eps, theta = cfg_.rope_theta;
        if (cfg_.has_qk_norm) {
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso_qknorm_rope_];
            [enc setBuffer:(__bridge id<MTLBuffer>)q_v.mtl_buffer offset:q_v.offset atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)k_v.mtl_buffer offset:k_v.offset atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)v_v.mtl_buffer offset:v_v.offset atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)ws.k_cache.view().mtl_buffer offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)ws.v_cache.view().mtl_buffer offset:0 atIndex:4];
            [enc setBuffer:(__bridge id<MTLBuffer>)q_norm_buf_.view().mtl_buffer offset:0 atIndex:5];
            [enc setBuffer:(__bridge id<MTLBuffer>)k_norm_buf_.view().mtl_buffer offset:0 atIndex:6];
            [enc setBuffer:(__bridge id<MTLBuffer>)rope_inv_freq_buf_.view().mtl_buffer offset:0 atIndex:7];
            [enc setBytes:&ap length:sizeof(ap) atIndex:8];
            [enc setBytes:&eps length:sizeof(eps) atIndex:9];
        } else {
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso_rope_kv_];
            [enc setBuffer:(__bridge id<MTLBuffer>)q_v.mtl_buffer offset:q_v.offset atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)k_v.mtl_buffer offset:k_v.offset atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)v_v.mtl_buffer offset:v_v.offset atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)ws.k_cache.view().mtl_buffer offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)ws.v_cache.view().mtl_buffer offset:0 atIndex:4];
            [enc setBytes:&ap length:sizeof(ap) atIndex:5];
            [enc setBytes:&theta length:sizeof(theta) atIndex:6];
        }
        [enc dispatchThreadgroups:MTLSizeMake(cfg_.num_heads + cfg_.num_kv_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx_->get_pipeline("gqa_split_kv_m1_stage1")];
        [enc setBuffer:(__bridge id<MTLBuffer>)q_v.mtl_buffer offset:q_v.offset atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)ws.k_cache.view().mtl_buffer offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)ws.v_cache.view().mtl_buffer offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)ws.split_kv_buf.view().mtl_buffer offset:0 atIndex:3];
        [enc setBytes:&ap length:sizeof(ap) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(cfg_.num_heads, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        uint32_t pm[2] = {static_cast<uint32_t>(cfg_.num_heads), mode};
        const BufferView w_sub_v = (mode == 2u) ? attn_sub_norm_buf_.view() : ws.aux_buf.view();
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx_->get_pipeline("gqa_split_kv_m1_reduce")];
        [enc setBuffer:(__bridge id<MTLBuffer>)ws.split_kv_buf.view().mtl_buffer offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)ws.attn_out.view().mtl_buffer offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)w_sub_v.mtl_buffer offset:w_sub_v.offset atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)ws.aux_buf.view().mtl_buffer offset:ws.aux_buf.view().offset atIndex:3];
        [enc setBytes:pm length:sizeof(pm) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(cfg_.num_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    };

    const bool g128_nosx = (M == 1 && cfg_.has_qk_norm && !use_fused_i8 &&
                            cfg_.head_dim == 128 && (D & 127u) == 0u && (D_ff & 127u) == 0u &&
                            D <= 32768 && D_ff <= 32768 && (q_dim & 127u) == 0u && q_dim <= 32768 &&
                            lin_k == KernelKind::AutoRoute && proj_qkv_.m_crossover() > 1);
    if (g128_nosx) {
        const BufferView aux_v = ws.aux_buf.view();
        BlockOpParamsGPU fp_norm{1u, static_cast<uint32_t>(D), cfg_.rms_norm_eps, 0u};
        if (pending_residual != nullptr) {
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx_->get_pipeline("fused_add_rmsnorm_m1_g128")];
            [enc setBuffer:(__bridge id<MTLBuffer>)Y.mtl_buffer offset:Y.offset atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)pending_residual->mtl_buffer offset:pending_residual->offset atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)attn_norm_buf_.view().mtl_buffer offset:attn_norm_buf_.view().offset atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)ws.norm_out.view().mtl_buffer offset:ws.norm_out.view().offset atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)aux_v.mtl_buffer offset:aux_v.offset atIndex:4];
            [enc setBytes:&fp_norm length:sizeof(fp_norm) atIndex:5];
        } else {
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx_->get_pipeline("rmsnorm_m1_g128")];
            [enc setBuffer:(__bridge id<MTLBuffer>)Y.mtl_buffer offset:Y.offset atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)attn_norm_buf_.view().mtl_buffer offset:attn_norm_buf_.view().offset atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)ws.norm_out.view().mtl_buffer offset:ws.norm_out.view().offset atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)aux_v.mtl_buffer offset:aux_v.offset atIndex:3];
            [enc setBytes:&fp_norm length:sizeof(fp_norm) atIndex:4];
        }
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        proj_qkv_.encode_g128_m1_nosx(compute_encoder, ws.norm_out.view(), ws.qkv_out.view(), aux_v);

        if (use_split_kv) {
            enc_split_kv(1u,
                         ws.qkv_out.view(0, q_dim * sizeof(uint16_t)),
                         ws.qkv_out.view(q_dim * sizeof(uint16_t), kv_dim * sizeof(uint16_t)),
                         ws.qkv_out.view((q_dim + kv_dim) * sizeof(uint16_t), kv_dim * sizeof(uint16_t)));
        } else {
            AttnParamsGPU ap{1u, static_cast<uint32_t>(cfg_.num_heads), static_cast<uint32_t>(cfg_.num_kv_heads),
                             static_cast<uint32_t>(cfg_.head_dim), static_cast<uint32_t>(pos_offset),
                             static_cast<uint32_t>(cfg_.max_seq_len),
                             (cfg_.attn_mscale * cfg_.attn_mscale) / std::sqrt(static_cast<float>(cfg_.head_dim)), 0u};
            const float eps = cfg_.rms_norm_eps;
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx_->get_pipeline("fused_qknorm_rope_kv_gqa_m1_g128")];
            [enc setBuffer:(__bridge id<MTLBuffer>)ws.qkv_out.view().mtl_buffer offset:ws.qkv_out.view().offset atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)ws.k_cache.view().mtl_buffer offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)ws.v_cache.view().mtl_buffer offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)ws.attn_out.view().mtl_buffer offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)q_norm_buf_.view().mtl_buffer offset:0 atIndex:4];
            [enc setBuffer:(__bridge id<MTLBuffer>)k_norm_buf_.view().mtl_buffer offset:0 atIndex:5];
            [enc setBuffer:(__bridge id<MTLBuffer>)rope_inv_freq_buf_.view().mtl_buffer offset:0 atIndex:6];
            [enc setBuffer:(__bridge id<MTLBuffer>)aux_v.mtl_buffer offset:aux_v.offset atIndex:7];
            [enc setBytes:&ap length:sizeof(ap) atIndex:8];
            [enc setBytes:&eps length:sizeof(eps) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(cfg_.num_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        proj_o_.encode_g128_m1_nosx(compute_encoder, ws.attn_out.view(), ws.proj_out.view(), aux_v);

        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx_->get_pipeline("fused_add_rmsnorm_m1_g128")];
        [enc setBuffer:(__bridge id<MTLBuffer>)Y.mtl_buffer offset:Y.offset atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)ws.proj_out.view().mtl_buffer offset:ws.proj_out.view().offset atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)ffn_norm_buf_.view().mtl_buffer offset:ffn_norm_buf_.view().offset atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)ws.norm_out.view().mtl_buffer offset:ws.norm_out.view().offset atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)aux_v.mtl_buffer offset:aux_v.offset atIndex:4];
        [enc setBytes:&fp_norm length:sizeof(fp_norm) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        proj_gate_up_.encode_g128_m1_nosx(compute_encoder, ws.norm_out.view(), ws.gate_up_out.view(), aux_v);

        uint32_t act_p[2] = {static_cast<uint32_t>(D_ff), static_cast<uint32_t>(cfg_.ffn_act)};
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx_->get_pipeline("ffn_act_mul_m1_g128")];
        [enc setBuffer:(__bridge id<MTLBuffer>)ws.gate_up_out.view().mtl_buffer offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)ws.ffn_act_out.view().mtl_buffer offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)aux_v.mtl_buffer offset:aux_v.offset atIndex:2];
        [enc setBytes:act_p length:sizeof(act_p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(D_ff >> 7, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        proj_down_.encode_g128_m1_nosx(compute_encoder, ws.ffn_act_out.view(), ws.proj_out.view(), aux_v);
        if (!skip_final_residual) encode_residual_add(enc, *ctx_, Y, ws.proj_out.view(), D);
        return;
    }

    // 2. Attention RMSNorm (optionally fused with previous layer's pending down_proj residual!) -> QKV
    const bool m1_fast_qkv  = (M == 1 && !use_fused_i8 && (D & 3u) == 0u && proj_qkv_.supports_m1_fast(0, lin_k));
    const bool m1_fast_o    = (M == 1 && !use_fused_i8 && cfg_.head_dim == 128 && cfg_.has_subln &&
                               cfg_.num_heads <= 31 && proj_o_.supports_m1_fast(cfg_.num_heads, lin_k));
    const bool m1_fast_gu   = (M == 1 && !use_fused_i8 && (D & 3u) == 0u && proj_gate_up_.supports_m1_fast(0, lin_k));
    const bool m1_fast_down = (M == 1 && !use_fused_i8 && cfg_.has_subln && D_ff <= 8192 && (D_ff & 3u) == 0u &&
                               proj_down_.supports_m1_fast(0, lin_k));
    const BufferView aux_v  = ws.aux_buf.view();

    if (use_fused_i8) {
        if (pending_residual != nullptr) {
            encode_residual_add(enc, *ctx_, Y, *pending_residual, M * D);
        }
        encode_rmsnorm_quant_i8(enc, *ctx_, Y, attn_norm_buf_.view(), ws.q_scratch_i8.view(), ws.q_scale_f16.view(), M, D, cfg_.rms_norm_eps);
        proj_qkv_.encode_prequantized_i8(compute_encoder, ws.q_scratch_i8.view(), ws.q_scale_f16.view(), ws.qkv_out.view(), M, lin_k);
    } else if (m1_fast_qkv) {
        BlockOpParamsGPU fp_norm{1u, static_cast<uint32_t>(D), cfg_.rms_norm_eps, 0u};
        if (pending_residual != nullptr) {
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso_fused_add_m1_];
            [enc setBuffer:(__bridge id<MTLBuffer>)Y.mtl_buffer offset:Y.offset atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)pending_residual->mtl_buffer offset:pending_residual->offset atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)attn_norm_buf_.view().mtl_buffer offset:attn_norm_buf_.view().offset atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)ws.norm_out.view().mtl_buffer offset:ws.norm_out.view().offset atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)aux_v.mtl_buffer offset:aux_v.offset atIndex:4];
            [enc setBytes:&fp_norm length:sizeof(fp_norm) atIndex:5];
        } else {
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso_rmsnorm_m1_];
            [enc setBuffer:(__bridge id<MTLBuffer>)Y.mtl_buffer offset:Y.offset atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)attn_norm_buf_.view().mtl_buffer offset:attn_norm_buf_.view().offset atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)ws.norm_out.view().mtl_buffer offset:ws.norm_out.view().offset atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)aux_v.mtl_buffer offset:aux_v.offset atIndex:3];
            [enc setBytes:&fp_norm length:sizeof(fp_norm) atIndex:4];
        }
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        proj_qkv_.encode_m1_fast(compute_encoder, ws.norm_out.view(), ws.qkv_out.view(), aux_v, 0, cfg_.head_dim, cfg_.rms_norm_eps, lin_k);
    } else if (pending_residual != nullptr && (D & 3u) == 0u) {
        BlockOpParamsGPU fp_norm{static_cast<uint32_t>(M), static_cast<uint32_t>(D), cfg_.rms_norm_eps, 0u};
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso_fused_add_];
        [enc setBuffer:(__bridge id<MTLBuffer>)Y.mtl_buffer offset:Y.offset atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)pending_residual->mtl_buffer offset:pending_residual->offset atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)attn_norm_buf_.view().mtl_buffer offset:attn_norm_buf_.view().offset atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)ws.norm_out.view().mtl_buffer offset:ws.norm_out.view().offset atIndex:3];
        [enc setBytes:&fp_norm length:sizeof(fp_norm) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        enc_lin(proj_qkv_, ws.norm_out.view(), ws.qkv_out.view(), D);
    } else {
        if (pending_residual != nullptr) {
            encode_residual_add(enc, *ctx_, Y, *pending_residual, M * D);
        }
        encode_rmsnorm(enc, *ctx_, Y, attn_norm_buf_.view(), ws.norm_out.view(), M, D, cfg_.rms_norm_eps);
        enc_lin(proj_qkv_, ws.norm_out.view(), ws.qkv_out.view(), D);
    }

    // 3. Split fused QKV [M, qkv_dim] -> contiguous Q, K, V (zero-cost slice for M==1!)
    BufferView q_view, k_view, v_view;
    if (M == 1) {
        q_view = ws.qkv_out.view(0, q_dim * sizeof(uint16_t));
        k_view = ws.qkv_out.view(q_dim * sizeof(uint16_t), kv_dim * sizeof(uint16_t));
        v_view = ws.qkv_out.view((q_dim + kv_dim) * sizeof(uint16_t), kv_dim * sizeof(uint16_t));
    } else {
        struct alignas(16) SplitQkvGPU { uint32_t M, q_dim, kv_dim, pad; } sp{
            static_cast<uint32_t>(M), static_cast<uint32_t>(q_dim), static_cast<uint32_t>(kv_dim), 0u};
        q_view = ws.q_split.view();
        k_view = ws.k_split.view();
        v_view = ws.v_split.view();
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso_split_qkv_];
        [enc setBuffer:(__bridge id<MTLBuffer>)ws.qkv_out.view().mtl_buffer offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)q_view.mtl_buffer offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)k_view.mtl_buffer offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)v_view.mtl_buffer offset:0 atIndex:3];
        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((qkv_d + 255) / 256, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // 4. Fused RoPE + KV-cache append + GQA causal attention (single dispatch for M==1, D==128!)
    AttnParamsGPU ap{static_cast<uint32_t>(M), static_cast<uint32_t>(cfg_.num_heads),
                     static_cast<uint32_t>(cfg_.num_kv_heads), static_cast<uint32_t>(cfg_.head_dim),
                     static_cast<uint32_t>(pos_offset), static_cast<uint32_t>(cfg_.max_seq_len),
                     (cfg_.attn_mscale * cfg_.attn_mscale) / std::sqrt(static_cast<float>(cfg_.head_dim)), 0u};
    const float theta = cfg_.rope_theta;
    const float eps   = cfg_.rms_norm_eps;
    if (use_split_kv) {
        enc_split_kv(m1_fast_o ? 2u : 0u, q_view, k_view, v_view);
    } else if (cfg_.has_qk_norm && M == 1 && cfg_.head_dim == 128) {
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso_qknorm_gqa1_];
        [enc setBuffer:(__bridge id<MTLBuffer>)ws.qkv_out.view().mtl_buffer offset:ws.qkv_out.view().offset atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)ws.k_cache.view().mtl_buffer offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)ws.v_cache.view().mtl_buffer offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)ws.attn_out.view().mtl_buffer offset:0 atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)q_norm_buf_.view().mtl_buffer offset:0 atIndex:4];
        [enc setBuffer:(__bridge id<MTLBuffer>)k_norm_buf_.view().mtl_buffer offset:0 atIndex:5];
        [enc setBuffer:(__bridge id<MTLBuffer>)rope_inv_freq_buf_.view().mtl_buffer offset:0 atIndex:6];
        [enc setBytes:&ap length:sizeof(ap) atIndex:7];
        [enc setBytes:&eps length:sizeof(eps) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(cfg_.num_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (cfg_.has_qk_norm) {
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso_qknorm_rope_];
        [enc setBuffer:(__bridge id<MTLBuffer>)q_view.mtl_buffer offset:q_view.offset atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)k_view.mtl_buffer offset:k_view.offset atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)v_view.mtl_buffer offset:v_view.offset atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)ws.k_cache.view().mtl_buffer offset:0 atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)ws.v_cache.view().mtl_buffer offset:0 atIndex:4];
        [enc setBuffer:(__bridge id<MTLBuffer>)q_norm_buf_.view().mtl_buffer offset:0 atIndex:5];
        [enc setBuffer:(__bridge id<MTLBuffer>)k_norm_buf_.view().mtl_buffer offset:0 atIndex:6];
        [enc setBuffer:(__bridge id<MTLBuffer>)rope_inv_freq_buf_.view().mtl_buffer offset:0 atIndex:7];
        [enc setBytes:&ap length:sizeof(ap) atIndex:8];
        [enc setBytes:&eps length:sizeof(eps) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(cfg_.num_heads + cfg_.num_kv_heads, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso_attn_];
        [enc setBuffer:(__bridge id<MTLBuffer>)q_view.mtl_buffer offset:q_view.offset atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)ws.k_cache.view().mtl_buffer offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)ws.v_cache.view().mtl_buffer offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)ws.attn_out.view().mtl_buffer offset:0 atIndex:3];
        [enc setBytes:&ap length:sizeof(ap) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(cfg_.num_heads, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (m1_fast_o) {
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso_rope_gqa_sub1_];
        [enc setBuffer:(__bridge id<MTLBuffer>)ws.qkv_out.view().mtl_buffer offset:ws.qkv_out.view().offset atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)ws.k_cache.view().mtl_buffer offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)ws.v_cache.view().mtl_buffer offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)ws.attn_out.view().mtl_buffer offset:0 atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)attn_sub_norm_buf_.view().mtl_buffer offset:0 atIndex:4];
        [enc setBuffer:(__bridge id<MTLBuffer>)aux_v.mtl_buffer offset:aux_v.offset atIndex:5];
        [enc setBytes:&ap length:sizeof(ap) atIndex:6];
        [enc setBytes:&theta length:sizeof(theta) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(cfg_.num_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (M == 1 && cfg_.head_dim == 128) {
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso_rope_gqa1_];
        [enc setBuffer:(__bridge id<MTLBuffer>)ws.qkv_out.view().mtl_buffer offset:ws.qkv_out.view().offset atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)ws.k_cache.view().mtl_buffer offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)ws.v_cache.view().mtl_buffer offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)ws.attn_out.view().mtl_buffer offset:0 atIndex:3];
        [enc setBytes:&ap length:sizeof(ap) atIndex:4];
        [enc setBytes:&theta length:sizeof(theta) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(cfg_.num_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso_rope_kv_];
        [enc setBuffer:(__bridge id<MTLBuffer>)q_view.mtl_buffer offset:q_view.offset atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)k_view.mtl_buffer offset:k_view.offset atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)v_view.mtl_buffer offset:v_view.offset atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)ws.k_cache.view().mtl_buffer offset:0 atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)ws.v_cache.view().mtl_buffer offset:0 atIndex:4];
        [enc setBytes:&ap length:sizeof(ap) atIndex:5];
        [enc setBytes:&theta length:sizeof(theta) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(cfg_.num_heads + cfg_.num_kv_heads, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso_attn_];
        [enc setBuffer:(__bridge id<MTLBuffer>)q_view.mtl_buffer offset:q_view.offset atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)ws.k_cache.view().mtl_buffer offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)ws.v_cache.view().mtl_buffer offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)ws.attn_out.view().mtl_buffer offset:0 atIndex:3];
        [enc setBytes:&ap length:sizeof(ap) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(cfg_.num_heads, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // 5. Optional SubLN -> O projection -> fused residual_add + FFN RMSNorm (saves 1 dispatch + 1 DRAM pass!)
    if (m1_fast_o) {
        proj_o_.encode_m1_fast(compute_encoder, ws.attn_out.view(), ws.proj_out.view(), aux_v, cfg_.num_heads, cfg_.head_dim, cfg_.rms_norm_eps, lin_k);
    } else if (cfg_.has_subln) {
        if (use_fused_i8) {
            encode_rmsnorm_quant_i8(enc, *ctx_, ws.attn_out.view(), attn_sub_norm_buf_.view(), ws.q_scratch_i8.view(), ws.q_scale_f16.view(), M, q_dim, cfg_.rms_norm_eps);
            proj_o_.encode_prequantized_i8(compute_encoder, ws.q_scratch_i8.view(), ws.q_scale_f16.view(), ws.proj_out.view(), M, lin_k);
        } else {
            encode_rmsnorm(enc, *ctx_, ws.attn_out.view(), attn_sub_norm_buf_.view(), ws.norm_out.view(), M, q_dim, cfg_.rms_norm_eps);
            enc_lin(proj_o_, ws.norm_out.view(), ws.proj_out.view(), q_dim);
        }
    } else {
        enc_lin(proj_o_, ws.attn_out.view(), ws.proj_out.view(), q_dim);
    }

    // 6. Fused residual_add(Y, proj_out) + FFN RMSNorm -> Gate+Up
    if (use_fused_i8) {
        encode_residual_add(enc, *ctx_, Y, ws.proj_out.view(), M * D);
        encode_rmsnorm_quant_i8(enc, *ctx_, Y, ffn_norm_buf_.view(), ws.q_scratch_i8.view(), ws.q_scale_f16.view(), M, D, cfg_.rms_norm_eps);
        proj_gate_up_.encode_prequantized_i8(compute_encoder, ws.q_scratch_i8.view(), ws.q_scale_f16.view(), ws.gate_up_out.view(), M, lin_k);
    } else if (m1_fast_gu) {
        BlockOpParamsGPU fp_norm{1u, static_cast<uint32_t>(D), cfg_.rms_norm_eps, 0u};
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso_fused_add_m1_];
        [enc setBuffer:(__bridge id<MTLBuffer>)Y.mtl_buffer offset:Y.offset atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)ws.proj_out.view().mtl_buffer offset:ws.proj_out.view().offset atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)ffn_norm_buf_.view().mtl_buffer offset:ffn_norm_buf_.view().offset atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)ws.norm_out.view().mtl_buffer offset:ws.norm_out.view().offset atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)aux_v.mtl_buffer offset:aux_v.offset atIndex:4];
        [enc setBytes:&fp_norm length:sizeof(fp_norm) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        proj_gate_up_.encode_m1_fast(compute_encoder, ws.norm_out.view(), ws.gate_up_out.view(), aux_v, 0, cfg_.head_dim, cfg_.rms_norm_eps, lin_k);
    } else if ((D & 3u) == 0u) {
        BlockOpParamsGPU fp_norm{static_cast<uint32_t>(M), static_cast<uint32_t>(D), cfg_.rms_norm_eps, 0u};
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso_fused_add_];
        [enc setBuffer:(__bridge id<MTLBuffer>)Y.mtl_buffer offset:Y.offset atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)ws.proj_out.view().mtl_buffer offset:ws.proj_out.view().offset atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)ffn_norm_buf_.view().mtl_buffer offset:ffn_norm_buf_.view().offset atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)ws.norm_out.view().mtl_buffer offset:ws.norm_out.view().offset atIndex:3];
        [enc setBytes:&fp_norm length:sizeof(fp_norm) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        enc_lin(proj_gate_up_, ws.norm_out.view(), ws.gate_up_out.view(), D);
    } else {
        encode_residual_add(enc, *ctx_, Y, ws.proj_out.view(), M * D);
        encode_rmsnorm(enc, *ctx_, Y, ffn_norm_buf_.view(), ws.norm_out.view(), M, D, cfg_.rms_norm_eps);
        enc_lin(proj_gate_up_, ws.norm_out.view(), ws.gate_up_out.view(), D);
    }

    if (m1_fast_down) {
        struct alignas(16) FfnSubGPU { uint32_t M, D_ff, act_mode; float eps; } fsp{
            1u, static_cast<uint32_t>(D_ff), static_cast<uint32_t>(cfg_.ffn_act), cfg_.rms_norm_eps};
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso_ffn_sub_m1_];
        [enc setBuffer:(__bridge id<MTLBuffer>)ws.gate_up_out.view().mtl_buffer offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)ffn_sub_norm_buf_.view().mtl_buffer offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)ws.norm_out.view().mtl_buffer offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)aux_v.mtl_buffer offset:aux_v.offset atIndex:3];
        [enc setBytes:&fsp length:sizeof(fsp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        proj_down_.encode_m1_fast(compute_encoder, ws.norm_out.view(), ws.proj_out.view(), aux_v, 0, cfg_.head_dim, cfg_.rms_norm_eps, lin_k);
    } else if (cfg_.has_subln && !use_fused_i8) {
        // Fused FP32 activation (ReLU2/SwiGLU) + ffn_sub_norm prevents FP16 overflow at >1e9 activations!
        struct alignas(16) FfnSubGPU { uint32_t M, D_ff, act_mode; float eps; } fsp{
            static_cast<uint32_t>(M), static_cast<uint32_t>(D_ff), static_cast<uint32_t>(cfg_.ffn_act), cfg_.rms_norm_eps};
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso_ffn_sub_];
        [enc setBuffer:(__bridge id<MTLBuffer>)ws.gate_up_out.view().mtl_buffer offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)ffn_sub_norm_buf_.view().mtl_buffer offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)ws.norm_out.view().mtl_buffer offset:0 atIndex:2];
        [enc setBytes:&fsp length:sizeof(fsp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        enc_lin(proj_down_, ws.norm_out.view(), ws.proj_out.view(), D_ff);
    } else if (cfg_.has_subln) {
        // Also use FP32 fused activation+subnorm before quantizing for W4A8/W8A8!
        struct alignas(16) FfnSubGPU { uint32_t M, D_ff, act_mode; float eps; } fsp{
            static_cast<uint32_t>(M), static_cast<uint32_t>(D_ff), static_cast<uint32_t>(cfg_.ffn_act), cfg_.rms_norm_eps};
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso_ffn_sub_];
        [enc setBuffer:(__bridge id<MTLBuffer>)ws.gate_up_out.view().mtl_buffer offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)ffn_sub_norm_buf_.view().mtl_buffer offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)ws.ffn_act_out.view().mtl_buffer offset:0 atIndex:2];
        [enc setBytes:&fsp length:sizeof(fsp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        enc_lin(proj_down_, ws.ffn_act_out.view(), ws.proj_out.view(), D_ff);
    } else {
        FfnParamsGPU fp{static_cast<uint32_t>(M), static_cast<uint32_t>(D_ff), static_cast<uint32_t>(cfg_.ffn_act), 0u};
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso_ffn_act_];
        [enc setBuffer:(__bridge id<MTLBuffer>)ws.gate_up_out.view().mtl_buffer offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)ws.ffn_act_out.view().mtl_buffer offset:0 atIndex:1];
        [enc setBytes:&fp length:sizeof(fp) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((D_ff + 255) / 256, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        enc_lin(proj_down_, ws.ffn_act_out.view(), ws.proj_out.view(), D_ff);
    }
    if (!skip_final_residual) {
        encode_residual_add(enc, *ctx_, Y, ws.proj_out.view(), M * D);
    }
    (void)qkv_d;
}

void TernaryTransformerBlock::record_decode_icb(
    IcbCmdRecorder&   rec,
    const BufferView& Y,
    BlockWorkspace&   ws,
    const BufferView& state_buf,
    bool              has_pending_residual
) const {
    const std::size_t D    = cfg_.hidden_size;
    const std::size_t D_ff = cfg_.intermediate_size;
    const BufferView aux_v = ws.aux_buf.view();
    const BufferView pr_v  = ws.proj_out.view();
    const BufferView norm_v = ws.norm_out.view();
    const BlockOpParamsGPU fp_norm{1u, static_cast<uint32_t>(D), cfg_.rms_norm_eps, 0u};
    const BufferView pv_norm = rec.push_params(&fp_norm, sizeof(fp_norm));

    const bool m1_fast_qkv  = ((D & 3u) == 0u) && proj_qkv_.supports_m1_fast(0);
    const bool m1_fast_o    = (cfg_.head_dim == 128 && cfg_.has_subln && cfg_.num_heads <= 31 && proj_o_.supports_m1_fast(cfg_.num_heads));
    const bool m1_fast_gu   = ((D & 3u) == 0u) && proj_gate_up_.supports_m1_fast(0);
    const bool m1_fast_down = (cfg_.has_subln && D_ff <= 8192 && (D_ff & 3u) == 0u && proj_down_.supports_m1_fast(0));

    // 1. Attention RMSNorm (optionally fused with previous layer's pending residual) -> QKV
    if (m1_fast_qkv && has_pending_residual) {
        const BufferView b[6] = {Y, pr_v, attn_norm_buf_.view(), norm_v, aux_v, pv_norm};
        rec.dispatch(pso_fused_add_m1_, b, 6, 1, 1, 128, 1);
    } else if (m1_fast_qkv) {
        const BufferView b[5] = {Y, attn_norm_buf_.view(), norm_v, aux_v, pv_norm};
        rec.dispatch(pso_rmsnorm_m1_, b, 5, 1, 1, 128, 1);
    } else if (has_pending_residual) {
        const BufferView b[5] = {Y, pr_v, attn_norm_buf_.view(), norm_v, pv_norm};
        rec.dispatch(pso_fused_add_, b, 5, 1, 1, 128, 1);
    } else {
        const BufferView b[4] = {Y, attn_norm_buf_.view(), norm_v, pv_norm};
        rec.dispatch(pso_rmsnorm_, b, 4, 1, 1, 128, 1);
    }
    proj_qkv_.record_m1_icb(rec, norm_v, ws.qkv_out.view(), aux_v, 0, cfg_.head_dim, cfg_.rms_norm_eps);

    // 2. Fused RoPE (+ optional QK-norm / SubLN stats) + KV-cache + GQA attention (reads pos from state_buf[1])
    AttnParamsGPU ap{1u, static_cast<uint32_t>(cfg_.num_heads), static_cast<uint32_t>(cfg_.num_kv_heads),
                     static_cast<uint32_t>(cfg_.head_dim), 0u, static_cast<uint32_t>(cfg_.max_seq_len),
                     (cfg_.attn_mscale * cfg_.attn_mscale) / std::sqrt(static_cast<float>(cfg_.head_dim)), 0u};
    const BufferView pv_ap    = rec.push_params(&ap, sizeof(ap));
    const float theta = cfg_.rope_theta, eps = cfg_.rms_norm_eps;
    if (cfg_.has_qk_norm) {
        const BufferView pv_eps = rec.push_params(&eps, sizeof(eps));
        const BufferView b[10] = {ws.qkv_out.view(), ws.k_cache.view(), ws.v_cache.view(), ws.attn_out.view(),
                                  q_norm_buf_.view(), k_norm_buf_.view(), rope_inv_freq_buf_.view(), pv_ap, pv_eps, state_buf};
        rec.dispatch(ctx_->get_pipeline("fused_qknorm_rope_kv_gqa_m1_icb"), b, 10, static_cast<uint32_t>(cfg_.num_heads), 1, 128, 1);
    } else if (m1_fast_o) {
        const BufferView pv_th = rec.push_params(&theta, sizeof(theta));
        const BufferView b[9] = {ws.qkv_out.view(), ws.k_cache.view(), ws.v_cache.view(), ws.attn_out.view(),
                                 attn_sub_norm_buf_.view(), aux_v, pv_ap, pv_th, state_buf};
        rec.dispatch(ctx_->get_pipeline("fused_rope_kv_gqa_subln_m1_icb"), b, 9, static_cast<uint32_t>(cfg_.num_heads), 1, 128, 1);
    } else {
        const BufferView pv_th = rec.push_params(&theta, sizeof(theta));
        const BufferView b[7] = {ws.qkv_out.view(), ws.k_cache.view(), ws.v_cache.view(), ws.attn_out.view(),
                                 pv_ap, pv_th, state_buf};
        rec.dispatch(ctx_->get_pipeline("fused_rope_kv_gqa_m1_icb"), b, 7, static_cast<uint32_t>(cfg_.num_heads), 1, 128, 1);
    }

    // 3. O projection
    if (m1_fast_o) {
        proj_o_.record_m1_icb(rec, ws.attn_out.view(), pr_v, aux_v, cfg_.num_heads, cfg_.head_dim, cfg_.rms_norm_eps);
    } else {
        proj_o_.record_m1_icb(rec, ws.attn_out.view(), pr_v, aux_v, 0, cfg_.head_dim, cfg_.rms_norm_eps);
    }

    // 4. Fused residual_add + FFN RMSNorm -> Gate+Up
    if (m1_fast_gu) {
        const BufferView b[6] = {Y, pr_v, ffn_norm_buf_.view(), norm_v, aux_v, pv_norm};
        rec.dispatch(pso_fused_add_m1_, b, 6, 1, 1, 128, 1);
    } else {
        const BufferView b[5] = {Y, pr_v, ffn_norm_buf_.view(), norm_v, pv_norm};
        rec.dispatch(pso_fused_add_, b, 5, 1, 1, 128, 1);
    }
    proj_gate_up_.record_m1_icb(rec, norm_v, ws.gate_up_out.view(), aux_v, 0, cfg_.head_dim, cfg_.rms_norm_eps);

    // 5. FFN activation (+ optional SubLN) -> Down (leaves residual pending in proj_out!)
    if (m1_fast_down) {
        struct alignas(16) FfnSubGPU { uint32_t M, D_ff, act_mode; float eps; } fsp{
            1u, static_cast<uint32_t>(D_ff), static_cast<uint32_t>(cfg_.ffn_act), cfg_.rms_norm_eps};
        const BufferView pv_f = rec.push_params(&fsp, sizeof(fsp));
        const BufferView b[5] = {ws.gate_up_out.view(), ffn_sub_norm_buf_.view(), norm_v, aux_v, pv_f};
        rec.dispatch(pso_ffn_sub_m1_, b, 5, 1, 1, 512, 1);
        proj_down_.record_m1_icb(rec, norm_v, pr_v, aux_v, 0, cfg_.head_dim, cfg_.rms_norm_eps);
    } else {
        FfnParamsGPU fp{1u, static_cast<uint32_t>(D_ff), static_cast<uint32_t>(cfg_.ffn_act), 0u};
        const BufferView pv_f = rec.push_params(&fp, sizeof(fp));
        const BufferView b[3] = {ws.gate_up_out.view(), ws.ffn_act_out.view(), pv_f};
        rec.dispatch(pso_ffn_act_, b, 3, static_cast<uint32_t>((D_ff + 255) / 256), 1, 256, 1);
        proj_down_.record_m1_icb(rec, ws.ffn_act_out.view(), pr_v, aux_v, 0, cfg_.head_dim, cfg_.rms_norm_eps);
    }
}

void TernaryTransformerBlock::forward(
    const BufferView& X,
    const BufferView& Y,
    BlockWorkspace&   ws,
    std::size_t       M,
    std::size_t       pos_offset,
    bool              fused_norm_quant,
    KernelKind        decode_override,
    KernelKind        prefill_override
) const {
    @autoreleasepool {
        id<MTLCommandQueue>          q   = (__bridge id<MTLCommandQueue>)ctx_->get_command_queue();
        id<MTLCommandBuffer>         cb  = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        encode((__bridge void*)enc, X, Y, ws, M, pos_offset, fused_norm_quant, decode_override, prefill_override);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
}

namespace {

void cpu_rmsnorm(const float* x, const uint16_t* w, float* y, std::size_t M, std::size_t D, float eps) {
    for (std::size_t m = 0; m < M; ++m) {
        double ss = 0.0;
        for (std::size_t d = 0; d < D; ++d) ss += double(x[m * D + d]) * double(x[m * D + d]);
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / double(D)) + eps);
        for (std::size_t d = 0; d < D; ++d) y[m * D + d] = x[m * D + d] * inv * fp16_to_float(w[d]);
    }
}

void cpu_packed_base243_linear(const float* x, const PackedWeights& pw, float* y, std::size_t M) {
    const std::size_t row_bytes = pw.num_k_blocks * 32;
    for (std::size_t m = 0; m < M; ++m) {
        for (std::size_t n = 0; n < pw.N; ++n) {
            float acc = 0.0f;
            for (std::size_t b = 0; b < pw.num_k_blocks; ++b) {
                float sblk = 0.0f;
                const uint8_t* ptr = pw.w_base243.data() + n * row_bytes + b * 32;
                for (std::size_t j = 0; j < 32; ++j) {
                    uint32_t v = ptr[j];
                    for (std::size_t c = 0; c < 5; ++c) {
                        const int t = int(v % 3u) - 1;
                        v /= 3u;
                        const std::size_t k = b * 160 + j * 5 + c;
                        if (k < pw.K) sblk += float(t) * x[m * pw.K + k];
                    }
                }
                acc += sblk * fp16_to_float(pw.scales_decode[n * pw.num_k_blocks + b]);
            }
            y[m * pw.N + n] = acc;
        }
    }
}

void cpu_rope(float* t, std::size_t M, std::size_t n_h, std::size_t hd, std::size_t pos_off, float theta) {
    const std::size_t half_d = hd / 2;
    for (std::size_t m = 0; m < M; ++m) {
        const float pos = float(pos_off + m);
        for (std::size_t h = 0; h < n_h; ++h) {
            float* row = t + (m * n_h + h) * hd;
            for (std::size_t i = 0; i < half_d; ++i) {
                const float freq = pos * std::pow(theta, -2.0f * float(i) / float(hd));
                const float c = std::cos(freq), s = std::sin(freq);
                const float a = row[i], b = row[i + half_d];
                row[i]          = a * c - b * s;
                row[i + half_d] = a * s + b * c;
            }
        }
    }
}

} // namespace

void cpu_reference_block_forward(
    const TransformerBlockConfig& cfg,
    const BlockWeights&           weights,
    const uint16_t*               X_fp16,
    float*                        Y_fp32_out,
    float*                        K_cache_f32,
    float*                        V_cache_f32,
    std::size_t                   M,
    std::size_t                   pos_offset
) {
    const std::size_t D = cfg.hidden_size, q_dim = cfg.q_dim(), kv_dim = cfg.kv_dim(), qkv_d = cfg.qkv_dim(), D_ff = cfg.intermediate_size;
    std::vector<float> X(M * D), norm(M * std::max(D, D_ff)), qkv(M * qkv_d), Q(M * q_dim), K(M * kv_dim), V(M * kv_dim);
    std::vector<float> attn(M * q_dim), proj(M * D), gu(M * 2 * D_ff), act(M * D_ff);
    for (std::size_t i = 0; i < M * D; ++i) X[i] = fp16_to_float(X_fp16[i]);

    cpu_rmsnorm(X.data(), weights.attn_norm.data(), norm.data(), M, D, cfg.rms_norm_eps);
    cpu_packed_base243_linear(norm.data(), weights.w_qkv, qkv.data(), M);
    for (std::size_t m = 0; m < M; ++m) {
        std::memcpy(Q.data() + m * q_dim,  qkv.data() + m * qkv_d, q_dim * sizeof(float));
        std::memcpy(K.data() + m * kv_dim, qkv.data() + m * qkv_d + q_dim, kv_dim * sizeof(float));
        std::memcpy(V.data() + m * kv_dim, qkv.data() + m * qkv_d + q_dim + kv_dim, kv_dim * sizeof(float));
    }
    cpu_rope(Q.data(), M, cfg.num_heads, cfg.head_dim, pos_offset, cfg.rope_theta);
    cpu_rope(K.data(), M, cfg.num_kv_heads, cfg.head_dim, pos_offset, cfg.rope_theta);
    for (std::size_t m = 0; m < M; ++m) {
        std::memcpy(K_cache_f32 + (pos_offset + m) * kv_dim, K.data() + m * kv_dim, kv_dim * sizeof(float));
        std::memcpy(V_cache_f32 + (pos_offset + m) * kv_dim, V.data() + m * kv_dim, kv_dim * sizeof(float));
    }

    const float sc = 1.0f / std::sqrt(float(cfg.head_dim));
    const std::size_t group = cfg.num_heads / cfg.num_kv_heads;
    for (std::size_t m = 0; m < M; ++m) {
        const std::size_t seq_end = std::min(pos_offset + m + 1, cfg.max_seq_len);
        for (std::size_t h = 0; h < cfg.num_heads; ++h) {
            const std::size_t kvh = h / group;
            const float* qh = Q.data() + (m * cfg.num_heads + h) * cfg.head_dim;
            std::vector<float> scores(seq_end);
            float mx = -1e30f;
            for (std::size_t t = 0; t < seq_end; ++t) {
                float dot = 0.0f;
                const float* kh = K_cache_f32 + t * kv_dim + kvh * cfg.head_dim;
                for (std::size_t d = 0; d < cfg.head_dim; ++d) dot += qh[d] * kh[d];
                scores[t] = dot * sc;
                mx = std::max(mx, scores[t]);
            }
            float denom = 0.0f;
            for (std::size_t t = 0; t < seq_end; ++t) { scores[t] = std::exp(scores[t] - mx); denom += scores[t]; }
            float* oh = attn.data() + (m * cfg.num_heads + h) * cfg.head_dim;
            for (std::size_t d = 0; d < cfg.head_dim; ++d) {
                float acc = 0.0f;
                for (std::size_t t = 0; t < seq_end; ++t) acc += (scores[t] / denom) * V_cache_f32[t * kv_dim + kvh * cfg.head_dim + d];
                oh[d] = acc;
            }
        }
    }

    if (cfg.has_subln) {
        cpu_rmsnorm(attn.data(), weights.attn_sub_norm.data(), norm.data(), M, q_dim, cfg.rms_norm_eps);
        cpu_packed_base243_linear(norm.data(), weights.w_o, proj.data(), M);
    } else {
        cpu_packed_base243_linear(attn.data(), weights.w_o, proj.data(), M);
    }
    for (std::size_t i = 0; i < M * D; ++i) X[i] += proj[i];

    cpu_rmsnorm(X.data(), weights.ffn_norm.data(), norm.data(), M, D, cfg.rms_norm_eps);
    cpu_packed_base243_linear(norm.data(), weights.w_gate_up, gu.data(), M);
    for (std::size_t m = 0; m < M; ++m) {
        for (std::size_t d = 0; d < D_ff; ++d) {
            const float g = gu[m * 2 * D_ff + d];
            const float u = gu[m * 2 * D_ff + D_ff + d];
            const float a = (cfg.ffn_act == FFNActivation::SwiGLU) ? (g / (1.0f + std::exp(-g))) : (std::max(g, 0.0f) * std::max(g, 0.0f));
            act[m * D_ff + d] = a * u;
        }
    }
    if (cfg.has_subln) {
        cpu_rmsnorm(act.data(), weights.ffn_sub_norm.data(), norm.data(), M, D_ff, cfg.rms_norm_eps);
        cpu_packed_base243_linear(norm.data(), weights.w_down, proj.data(), M);
    } else {
        cpu_packed_base243_linear(act.data(), weights.w_down, proj.data(), M);
    }
    for (std::size_t i = 0; i < M * D; ++i) Y_fp32_out[i] = X[i] + proj[i];
}

double benchmark_block_ring_us(
    MetalContext&                                ctx,
    const std::vector<TernaryTransformerBlock*>& ring,
    const BufferView&                            X,
    const BufferView&                            Y,
    BlockWorkspace&                              ws,
    std::size_t                                  M,
    std::size_t                                  pos_offset,
    int                                          batch_count,
    int                                          warmup,
    int                                          timed,
    bool                                         fused_norm_quant
) {
    if (ring.empty() || batch_count <= 0) return 0.0;
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)ctx.get_command_queue();
    auto run_once = [&]() -> double {
        @autoreleasepool {
            id<MTLCommandBuffer>         cb  = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (int b = 0; b < batch_count; ++b) {
                ring[static_cast<std::size_t>(b) % ring.size()]->encode(
                    (__bridge void*)enc, X, Y, ws, M, pos_offset, fused_norm_quant);
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            return (([cb GPUEndTime] - [cb GPUStartTime]) * 1e6) / static_cast<double>(batch_count);
        }
    };
    for (int i = 0; i < warmup; ++i) (void)run_once();
    std::vector<double> samples;
    samples.reserve(timed);
    for (int i = 0; i < timed; ++i) samples.push_back(run_once());
    return median_of(samples);
}

void forward_two_blocks_fused(
    MetalContext&                  ctx,
    const TernaryTransformerBlock& b0,
    const TernaryTransformerBlock& b1,
    const BufferView&              X,
    const BufferView&              Y,
    BlockWorkspace&                ws,
    MetalBuffer&                   k0,
    MetalBuffer&                   v0,
    MetalBuffer&                   k1,
    MetalBuffer&                   v1,
    std::size_t                    pos_offset
) {
    @autoreleasepool {
        id<MTLCommandQueue>          q   = (__bridge id<MTLCommandQueue>)ctx.get_command_queue();
        id<MTLCommandBuffer>         cb  = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        if (Y.mtl_buffer != X.mtl_buffer || Y.offset != X.offset) {
            const uint32_t cnt = static_cast<uint32_t>(b0.config().hidden_size);
            id<MTLComputePipelineState> copy_pso = (__bridge id<MTLComputePipelineState>)ctx.get_pipeline("copy_f16");
            [enc setComputePipelineState:copy_pso];
            [enc setBuffer:(__bridge id<MTLBuffer>)X.mtl_buffer offset:X.offset atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)Y.mtl_buffer offset:Y.offset atIndex:1];
            [enc setBytes:&cnt length:sizeof(cnt) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((cnt + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        const BufferView pr = ws.proj_out.view();
        std::swap(ws.k_cache, k0);
        std::swap(ws.v_cache, v0);
        b0.encode((__bridge void*)enc, Y, Y, ws, 1, pos_offset, false,
                  KernelKind::AutoRoute, KernelKind::AutoRoute, true, nullptr);
        std::swap(ws.k_cache, k0);
        std::swap(ws.v_cache, v0);

        std::swap(ws.k_cache, k1);
        std::swap(ws.v_cache, v1);
        b1.encode((__bridge void*)enc, Y, Y, ws, 1, pos_offset, false,
                  KernelKind::AutoRoute, KernelKind::AutoRoute, false, &pr);
        std::swap(ws.k_cache, k1);
        std::swap(ws.v_cache, v1);

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
}

} // namespace ternary
