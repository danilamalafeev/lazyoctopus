#pragma once

#include "ternary/dual_linear.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ternary {

enum class FFNActivation : uint8_t {
    SwiGLU = 0,
    ReLU2  = 1,
};

struct TransformerBlockConfig {
    std::size_t   hidden_size       = 2560;     // D
    std::size_t   num_heads         = 20;
    std::size_t   num_kv_heads      = 5;
    std::size_t   head_dim          = 128;
    std::size_t   intermediate_size = 6912;     // D_ff
    std::size_t   max_seq_len       = 2048;
    std::size_t   max_batch_m       = 512;
    float         rms_norm_eps      = 1e-5f;
    float         rope_theta        = 500000.0f;
    FFNActivation ffn_act           = FFNActivation::ReLU2;
    bool          has_subln         = true;     // BitNet b1.58-2B-4T SubLN before O and Down

    constexpr std::size_t q_dim() const noexcept { return num_heads * head_dim; }
    constexpr std::size_t kv_dim() const noexcept { return num_kv_heads * head_dim; }
    constexpr std::size_t qkv_dim() const noexcept { return q_dim() + 2 * kv_dim(); }

    static TransformerBlockConfig bitnet_2b_4t(std::size_t max_seq = 2048, std::size_t max_m = 512);
    static TransformerBlockConfig llama3_8b_ternary(std::size_t max_seq = 2048, std::size_t max_m = 512);
};

struct BlockWeights {
    PackedWeights         w_qkv;         // [num_heads*head_dim + 2*num_kv_heads*head_dim, D]
    PackedWeights         w_o;           // [D, num_heads*head_dim]
    PackedWeights         w_gate_up;     // [2*D_ff, D]
    PackedWeights         w_down;        // [D, D_ff]
    std::vector<uint16_t> attn_norm;     // [D] FP16
    std::vector<uint16_t> ffn_norm;      // [D] FP16
    std::vector<uint16_t> attn_sub_norm; // [num_heads*head_dim] FP16 (when has_subln)
    std::vector<uint16_t> ffn_sub_norm;  // [D_ff] FP16 (when has_subln)
};

BlockWeights generate_synthetic_block_weights(
    const TransformerBlockConfig& cfg,
    uint64_t                      seed = 42,
    bool                          per_channel_scales = false
);

// Pre-allocated zero-alloc scratch buffers shared across layers
struct BlockWorkspace {
    MetalBuffer norm_out;     // [max_m, max(D, D_ff)] FP16
    MetalBuffer qkv_out;      // [max_m, q_dim + 2*kv_dim] FP16
    MetalBuffer attn_out;     // [max_m, q_dim] FP16
    MetalBuffer proj_out;     // [max_m, D] FP16
    MetalBuffer gate_up_out;  // [max_m, 2*D_ff] FP16
    MetalBuffer ffn_act_out;  // [max_m, D_ff] FP16
    MetalBuffer k_cache;      // [max_seq, kv_dim] FP16
    MetalBuffer v_cache;      // [max_seq, kv_dim] FP16
    MetalBuffer q_scratch_i8; // [max_m, max(D, D_ff)] int8 (fused rmsnorm_quantize_int8)
    MetalBuffer q_scale_f16;  // [max_m] FP16 (fused rmsnorm_quantize_int8)
    MetalBuffer q_split;      // [max_m, q_dim] FP16 (split from fused QKV for M > 1)
    MetalBuffer k_split;      // [max_m, kv_dim] FP16
    MetalBuffer v_split;      // [max_m, kv_dim] FP16

    static BlockWorkspace allocate(MetalContext& ctx, const TransformerBlockConfig& cfg);
};

class TernaryTransformerBlock {
public:
    TernaryTransformerBlock(
        MetalContext&                 ctx,
        const TransformerBlockConfig& cfg,
        const BlockWeights&           weights,
        PrefillLayout                 prefill_layout = PrefillLayout::Int4Mpp,
        std::size_t                   m_crossover    = 16,
        KernelKind                    decode_kernel  = KernelKind::GemvBase243Mul,
        LayoutMode                    layout_mode    = LayoutMode::ProductionMinimal
    );

    const TransformerBlockConfig& config() const noexcept { return cfg_; }
    std::size_t                   allocated_weight_bytes() const noexcept;

    void encode(
        void*             compute_encoder, // id<MTLComputeCommandEncoder>
        const BufferView& X,
        const BufferView& Y,
        BlockWorkspace&   ws,
        std::size_t       M,
        std::size_t       pos_offset,
        bool              fused_norm_quant = false,
        KernelKind        decode_override  = KernelKind::AutoRoute,
        KernelKind        prefill_override = KernelKind::AutoRoute
    ) const;

    void forward(
        const BufferView& X,
        const BufferView& Y,
        BlockWorkspace&   ws,
        std::size_t       M,
        std::size_t       pos_offset,
        bool              fused_norm_quant = false,
        KernelKind        decode_override  = KernelKind::AutoRoute,
        KernelKind        prefill_override = KernelKind::AutoRoute
    ) const;

private:
    MetalContext*          ctx_ = nullptr;
    TransformerBlockConfig cfg_;

    DualTernaryLinear proj_qkv_;
    DualTernaryLinear proj_o_;
    DualTernaryLinear proj_gate_up_;
    DualTernaryLinear proj_down_;

    MetalBuffer attn_norm_buf_;
    MetalBuffer ffn_norm_buf_;
    MetalBuffer attn_sub_norm_buf_;
    MetalBuffer ffn_sub_norm_buf_;
};

// Exact CPU FP32 reference forward with in/out FP32 KV cache ([max_seq_len, kv_dim])
void cpu_reference_block_forward(
    const TransformerBlockConfig& cfg,
    const BlockWeights&           weights,
    const uint16_t*               X_fp16,      // [M, D]
    float*                        Y_fp32_out,  // [M, D]
    float*                        K_cache_f32, // [max_seq_len, kv_dim]
    float*                        V_cache_f32, // [max_seq_len, kv_dim]
    std::size_t                   M,
    std::size_t                   pos_offset
);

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
    bool                                         fused_norm_quant = false
);

} // namespace ternary
