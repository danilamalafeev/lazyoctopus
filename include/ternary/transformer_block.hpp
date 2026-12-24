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
    bool          has_qk_norm       = false;    // Qwen3 / Ternary-Bonsai per-head QK RMSNorm
    float         attn_mscale       = 1.0f;     // YaRN attention mscale (multiplies Q/K via cos/sin -> scale *= mscale^2)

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

struct G128ProjData {
    std::size_t           N = 0;
    std::size_t           K = 0;
    std::vector<uint32_t> w_2bit_swar; // [N, K/16]
    std::vector<uint16_t> scales;      // [N, K/128] FP16
};

struct G128BlockWeights {
    G128ProjData          w_qkv, w_o, w_gate_up, w_down;
    std::vector<uint16_t> attn_norm, ffn_norm;
    std::vector<uint16_t> q_norm, k_norm;
    std::vector<float>    rope_inv_freq; // [head_dim / 2]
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
    MetalBuffer aux_buf;      // [256] FP32 (aux[0]=x_sum, [1..32]=head_ss, [33..63]=head_xsum)
    MetalBuffer split_kv_buf; // [32 * 8 * 130] FP32 (Split-KV Flash-Decoding partials)
    MetalBuffer gs_buf;       // [max_m, max(K)/128 + 2] FP32 (group sums for NOSX M-row GEMV)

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

    // Group-128 Qwen3 / Ternary-Bonsai constructor (with QK-norm + custom rope_inv_freq)
    TernaryTransformerBlock(
        MetalContext&                 ctx,
        const TransformerBlockConfig& cfg,
        const G128BlockWeights&       weights,
        std::size_t                   m_crossover = 16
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
        bool              fused_norm_quant    = false,
        KernelKind        decode_override     = KernelKind::AutoRoute,
        KernelKind        prefill_override    = KernelKind::AutoRoute,
        bool              skip_final_residual = false,
        const BufferView* pending_residual    = nullptr
    ) const;

    // Record M==1 greedy decode commands into a reusable Metal ICB (reads pos from state_buf[1])
    void record_decode_icb(
        IcbCmdRecorder&   rec,
        const BufferView& Y,
        BlockWorkspace&   ws,
        const BufferView& state_buf,
        bool              has_pending_residual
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
    MetalBuffer q_norm_buf_;
    MetalBuffer k_norm_buf_;
    MetalBuffer rope_inv_freq_buf_;

    // Cached Metal compute pipeline pointers (avoids hash lookups per layer per token)
    void* pso_copy_          = nullptr;
    void* pso_rmsnorm_       = nullptr;
    void* pso_rmsnorm_m1_    = nullptr;
    void* pso_fused_add_     = nullptr;
    void* pso_fused_add_m1_  = nullptr;
    void* pso_split_qkv_     = nullptr;
    void* pso_rope_kv_       = nullptr;
    void* pso_rope_gqa1_     = nullptr;
    void* pso_rope_gqa_sub1_ = nullptr;
    void* pso_qknorm_rope_   = nullptr;
    void* pso_qknorm_gqa1_   = nullptr;
    void* pso_attn_          = nullptr;
    void* pso_ffn_sub_       = nullptr;
    void* pso_ffn_sub_m1_    = nullptr;
    void* pso_ffn_act_       = nullptr;
    void* pso_res_add_       = nullptr;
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

// Helper to test fused 2-layer decode (skip_final_residual + pending_residual) from pure C++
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
);

} // namespace ternary
