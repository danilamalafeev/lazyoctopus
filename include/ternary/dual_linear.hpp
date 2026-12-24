#pragma once

#include "ternary/packer.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace ternary {

enum class PrefillLayout : uint8_t {
    TwoBit      = 0, // Pre-swizzled 2-bit (~2.10 bpw, Metal 3.1)
    Int8        = 1, // Pre-swizzled int8  (~8.10 bpw, Metal 3.1)
    Int4Mpp     = 2, // Row-major int4b_format (~4.10 bpw, block-160 exact, Metal 4 MPP)
    W4A8Mpp     = 3, // Row-major int4b_format (~4.0 bpw, per-channel BitNet mode, Metal 4 MPP)
    W8A8Mpp     = 4, // Row-major int8 (~8.0 bpw, per-channel BitNet mode, Metal 4 MPP)
    Int4MppG128 = 5, // Row-major int4b_format (~4.125 bpw, group-128 Bonsai/Qwen3 mode, Metal 4 MPP)
};

enum class LayoutMode : uint8_t {
    BenchmarkAll      = 0, // Allocate all layouts for comparative benchmarking
    ProductionMinimal = 1, // Allocate only active decode + prefill layouts (~5.8 bpw for Base243+Int4Mpp)
};

enum class KernelKind : uint8_t {
    AutoRoute       = 0,
    Gemv2Bit        = 1,
    GemvBase243Mul  = 2,
    GemvBase243Lut  = 3,
    GemvBase243Tmac = 4,
    Gemm2BitTiled   = 5,
    GemmInt8Tiled   = 6,
    GemmFp16Ref     = 7,
    MpsFp16Ref      = 8,
    GemmInt4Mpp     = 9,
    GemmInt8Mpp     = 10,
    GemmInt4MppPerCh= 11,
    GemmW8A8MppPerCh= 12,
    GemmW4A8MppPerCh= 13,
    GemvBase243SwarPerCh = 14,
    Gemv2BitPerCh        = 15,
    Gemv2BitG128         = 16,
    GemmInt4MppG128      = 17,
    Gemv2BitG128M        = 18, // compile-time-M specialized g128 GEMV (M=2..5 verify)
    Gemv2BitG128MNoSx    = 19, // compile-time-M NOSX g128 GEMV using precomputed group sums
};

const char* kernel_kind_name(KernelKind kind) noexcept;

// Zero-copy view into a shared Metal buffer (ready for arena sub-allocation & fused projections)
struct BufferView {
    void*       mtl_buffer = nullptr; // Opaque id<MTLBuffer> (__bridge void*)
    std::size_t offset     = 0;       // 16-byte aligned byte offset
    std::size_t size_bytes = 0;
    void*       cpu_ptr    = nullptr; // Unified memory host pointer + offset
};

// Minimal Metal Indirect Command Buffer (ICB) recorder for zero-CPU-overhead decode
struct IcbCmdRecorder {
    void*                    icb        = nullptr; // id<MTLIndirectCommandBuffer>
    void*                    params_buf = nullptr; // id<MTLBuffer>
    uint8_t*                 params_ptr = nullptr;
    std::size_t              params_off = 0;
    std::size_t              params_cap = 0;
    uint32_t                 cmd_idx    = 0;
    uint32_t                 cmd_cap    = 0;
    std::vector<void*>       resources;

    BufferView push_params(const void* data, std::size_t nbytes);
    void track_resource(void* mtl_buf);
    void dispatch(
        void*                                  pso,
        const BufferView*                      bufs,
        uint32_t                               num_bufs,
        uint32_t                               gx,
        uint32_t                               gy,
        uint32_t                               tx,
        uint32_t                               ty
    );
};

// Owning RAII Metal buffer (16-byte / page aligned in unified StorageModeShared memory)
class MetalBuffer {
public:
    MetalBuffer() noexcept = default;
    ~MetalBuffer();
    MetalBuffer(MetalBuffer&& other) noexcept;
    MetalBuffer& operator=(MetalBuffer&& other) noexcept;
    MetalBuffer(const MetalBuffer&) = delete;
    MetalBuffer& operator=(const MetalBuffer&) = delete;

    BufferView  view(std::size_t sub_offset = 0, std::size_t sub_size = 0) const noexcept;
    void*       data() const noexcept { return cpu_ptr_; }
    std::size_t size_bytes() const noexcept { return size_bytes_; }
    bool        valid() const noexcept { return handle_ != nullptr; }

private:
    friend class MetalContext;
    void*       handle_     = nullptr; // Retained id<MTLBuffer> via CFBridgingRetain
    void*       cpu_ptr_    = nullptr;
    std::size_t size_bytes_ = 0;
};

// Reusable Metal device, command queue, and compiled pipeline cache
class MetalContext {
public:
    MetalContext();
    ~MetalContext();
    MetalContext(const MetalContext&) = delete;
    MetalContext& operator=(const MetalContext&) = delete;

    std::string device_name() const;
    bool        using_offline_metallib() const noexcept;
    bool        has_mpp_tensor_ops() const noexcept;
    void*       get_pipeline(const char* name); // opaque id<MTLComputePipelineState>
    void*       get_command_queue();            // opaque id<MTLCommandQueue>

    MetalBuffer allocate_buffer(std::size_t size_bytes, const void* init_data = nullptr);

    // Measure streaming uint4 DRAM read bandwidth ceiling (GB/s) over buffer_bytes
    double measure_bandwidth_ceiling_gbps(
        std::size_t buffer_bytes = 512ULL * 1024ULL * 1024ULL,
        int         warmup_runs  = 3,
        int         timed_runs   = 10
    );

    struct Impl;
    Impl* impl() noexcept { return impl_.get(); }
    const Impl* impl() const noexcept { return impl_.get(); }

private:
    std::unique_ptr<Impl> impl_;
};

// Zero-allocation dual-layout ternary linear layer: Y[M, N] = X[M, K] @ W[N, K]^T
class DualTernaryLinear {
public:
    DualTernaryLinear(
        MetalContext&        ctx,
        const PackedWeights& packed,
        PrefillLayout        prefill_layout = PrefillLayout::TwoBit,
        std::size_t          m_crossover    = 16,
        KernelKind           decode_kernel  = KernelKind::GemvBase243Mul,
        LayoutMode           layout_mode    = LayoutMode::BenchmarkAll
    );

    // Group-128 symmetric ternary constructor (Ternary-Bonsai / Qwen3, SWAR 2-bit uint32 [N, K/16])
    DualTernaryLinear(
        MetalContext&   ctx,
        std::size_t     N,
        std::size_t     K,
        const uint32_t* w_2bit_swar,
        const uint16_t* scales_row_major, // [N, K/128] FP16
        std::size_t     m_crossover = 16
    );

    // Allocate from an external arena slice or clone weights into a ring buffer for cold-DRAM bench
    std::size_t N() const noexcept { return N_; }
    std::size_t K() const noexcept { return K_; }
    std::size_t m_crossover() const noexcept { return m_crossover_; }
    void        set_m_crossover(std::size_t m) noexcept { m_crossover_ = m; }
    void        set_decode_kernel(KernelKind k) noexcept;
    void        set_prefill_layout(PrefillLayout l) noexcept;

    // Effective weight + scale footprint (bytes) actually allocated/read by a single forward pass
    std::size_t active_weight_bytes(KernelKind kind, std::size_t M) const noexcept;

    // Total GPU weight + scale bytes currently allocated by this DualTernaryLinear instance
    std::size_t allocated_weight_bytes() const noexcept;

    // Encode into an open compute command encoder (zero CPU sync, composable for multi-layer graphs)
    void encode(
        void*             compute_encoder, // id<MTLComputeCommandEncoder>
        const BufferView& X,
        const BufferView& Y,
        std::size_t       M,
        KernelKind        override_kind = KernelKind::AutoRoute
    ) const;

    // Encode pre-quantized INT8 activations (output of fused rmsnorm_quantize_int8) directly into W4A8/W8A8 MPP
    void encode_prequantized_i8(
        void*             compute_encoder, // id<MTLComputeCommandEncoder>
        const BufferView& X_q,             // [M, K] int8
        const BufferView& x_scale,         // [M] FP16
        const BufferView& Y,               // [M, N] FP16
        std::size_t       M,
        KernelKind        kind
    ) const;

    // Stage 3 fast M==1 encode using precomputed aux stats (x_sum and optional SubLN head stats)
    bool supports_m1_fast(std::size_t n_heads_subln, KernelKind override_kind = KernelKind::AutoRoute) const noexcept;
    bool encode_m1_fast(
        void*             compute_encoder, // id<MTLComputeCommandEncoder>
        const BufferView& X,               // [1, K] FP16
        const BufferView& Y,               // [1, N] FP16
        const BufferView& aux,             // 64 floats: aux[0]=x_sum, [1..32]=head_ss, [33..63]=head_xsum
        std::size_t       n_heads_subln,   // 0 if no folded SubLN
        std::size_t       head_dim,
        float             eps,
        KernelKind        override_kind = KernelKind::AutoRoute
    ) const;

    void encode_g128_m1_nosx(
        void*             compute_encoder, // id<MTLComputeCommandEncoder>
        const BufferView& X,               // [1, K] FP16
        const BufferView& Y,               // [1, N] FP16
        const BufferView& grp_sum          // [K/128] FP32
    ) const;

    void encode_g128_m_nosx(
        void*             compute_encoder, // id<MTLComputeCommandEncoder>
        const BufferView& X,               // [M, K] FP16
        const BufferView& Y,               // [M, N] FP16
        const BufferView& grp_sum,         // [M, K/128] FP32
        std::size_t       M                // 2..5
    ) const;

    void record_m1_icb(
        IcbCmdRecorder&   rec,
        const BufferView& X,
        const BufferView& Y,
        const BufferView& aux,
        std::size_t       n_heads_subln,
        std::size_t       head_dim,
        float             eps
    ) const;

    // Standalone synchronous execution (commits single command buffer and waits)
    void forward(
        const BufferView& X,
        const BufferView& Y,
        std::size_t       M,
        KernelKind        override_kind = KernelKind::AutoRoute
    ) const;

    // Optional: upload FP16 materialized W [N_padded, K_padded] for gemm_fp16_ref / mps_fp16_ref
    void init_fp16_reference(const int8_t* W_trits, const uint16_t* scales_fp16);

    // Encode MPSMatrixMultiplication (FP16 reference) directly onto an MTLCommandBuffer
    void encode_mps_fp16(
        void*             command_buffer, // id<MTLCommandBuffer>
        const BufferView& X,
        const BufferView& Y,
        std::size_t       M
    ) const;

    // Auto-tune crossover M* on current hardware via GPU timestamp micro-sweep (single layer or cold ring)
    std::size_t calibrate_crossover(
        std::size_t                            max_m = 64,
        const std::vector<DualTernaryLinear*>* cold_ring = nullptr
    );

private:
    MetalContext* ctx_            = nullptr;
    std::size_t   N_              = 0;
    std::size_t   K_              = 0;
    std::size_t   N_padded_       = 0;
    std::size_t   K_padded_       = 0;
    std::size_t   num_k_blocks_   = 0;
    std::size_t   w2bit_row_u32_  = 0;
    std::size_t   m_crossover_    = 16;
    PrefillLayout prefill_layout_ = PrefillLayout::TwoBit;
    KernelKind    decode_kernel_  = KernelKind::GemvBase243Mul;

    MetalBuffer w_base243_buf_;
    MetalBuffer w_2bit_decode_buf_;
    MetalBuffer scales_decode_buf_;
    MetalBuffer w_2bit_prefill_buf_;
    MetalBuffer w_int8_prefill_buf_;
    MetalBuffer w_int4_mpp_buf_;
    MetalBuffer w_int8_mpp_buf_;
    MetalBuffer scales_prefill_buf_;
    MetalBuffer w_fp16_ref_buf_;
    mutable MetalBuffer x_q_buf_;
    mutable MetalBuffer x_scale_buf_;
    void*               pso_decode_          = nullptr;
    void*               pso_prefill_         = nullptr;
    void*               pso_b243_m1_subln_   = nullptr;
    void*               pso_2b_m1_nosx_      = nullptr;
    void*               pso_2b_m1_subln_     = nullptr;
    void*               pso_g128_m1_nosx_    = nullptr;
};

// Batched GPU timer: dispatches `batch_count` encodings cycling across `layers` ring (busting SLC)
// Returns median per-dispatch latency in microseconds via MTLCommandBuffer GPUStartTime/GPUEndTime.
double benchmark_kernel_batched_us(
    MetalContext&                           ctx,
    const std::vector<DualTernaryLinear*>&  layer_ring,
    const BufferView&                       X,
    const BufferView&                       Y,
    std::size_t                             M,
    KernelKind                              kind,
    int                                     batch_count,
    int                                     warmup_iters,
    int                                     timed_iters
);

} // namespace ternary
