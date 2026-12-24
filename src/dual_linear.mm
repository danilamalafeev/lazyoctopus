#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include "ternary/dual_linear.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace ternary {

namespace {

struct alignas(16) LinearParamsGPU {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t N_padded;
    uint32_t K_padded;
    uint32_t num_k_blocks;
    uint32_t w2bit_row_u32_stride;
    uint32_t pad0;
};

struct alignas(16) BwCeilingParamsGPU {
    uint32_t num_vec4;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

double median_of(std::vector<double>& v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const std::size_t mid = v.size() / 2;
    if (v.size() % 2 == 1) return v[mid];
    return 0.5 * (v[mid - 1] + v[mid]);
}

} // namespace

const char* kernel_kind_name(KernelKind kind) noexcept {
    switch (kind) {
        case KernelKind::AutoRoute:       return "dual_auto";
        case KernelKind::Gemv2Bit:        return "gemv_2bit";
        case KernelKind::GemvBase243Mul:  return "gemv_base243_mulshift";
        case KernelKind::GemvBase243Lut:  return "gemv_base243_lut";
        case KernelKind::GemvBase243Tmac: return "gemv_base243_tmac";
        case KernelKind::Gemm2BitTiled:   return "gemm_2bit_tiled";
        case KernelKind::GemmInt8Tiled:   return "gemm_int8_tiled";
        case KernelKind::GemmFp16Ref:      return "gemm_fp16_ref";
        case KernelKind::MpsFp16Ref:       return "mps_fp16_ref";
        case KernelKind::GemmInt4Mpp:      return "gemm_int4_mpp";
        case KernelKind::GemmInt8Mpp:      return "gemm_int8_mpp";
        case KernelKind::GemmInt4MppPerCh: return "gemm_int4_mpp_perch";
        case KernelKind::GemmW8A8MppPerCh: return "gemm_w8a8_mpp_perch";
        case KernelKind::GemmW4A8MppPerCh: return "gemm_w4a8_mpp_perch";
        case KernelKind::GemvBase243SwarPerCh: return "gemv_base243_swar_perch";
        case KernelKind::Gemv2BitPerCh:        return "gemv_2bit_perch";
        case KernelKind::Gemv2BitG128:         return "gemv_2bit_g128";
        case KernelKind::GemmInt4MppG128:      return "gemm_int4_mpp_g128";
        case KernelKind::Gemv2BitG128M:        return "gemv_2bit_g128_mt";
        case KernelKind::Gemv2BitG128MNoSx:    return "gemv_2bit_g128_m_nosx";
    }
    return "unknown";
}

// -----------------------------------------------------------------------------
// MetalBuffer
// -----------------------------------------------------------------------------
MetalBuffer::~MetalBuffer() {
    if (handle_ != nullptr) {
        CFRelease(handle_);
        handle_ = nullptr;
    }
}

MetalBuffer::MetalBuffer(MetalBuffer&& other) noexcept
    : handle_(other.handle_), cpu_ptr_(other.cpu_ptr_), size_bytes_(other.size_bytes_) {
    other.handle_     = nullptr;
    other.cpu_ptr_    = nullptr;
    other.size_bytes_ = 0;
}

MetalBuffer& MetalBuffer::operator=(MetalBuffer&& other) noexcept {
    if (this != &other) {
        if (handle_ != nullptr) CFRelease(handle_);
        handle_           = other.handle_;
        cpu_ptr_          = other.cpu_ptr_;
        size_bytes_       = other.size_bytes_;
        other.handle_     = nullptr;
        other.cpu_ptr_    = nullptr;
        other.size_bytes_ = 0;
    }
    return *this;
}

BufferView MetalBuffer::view(std::size_t sub_offset, std::size_t sub_size) const noexcept {
    BufferView v;
    v.mtl_buffer = handle_;
    v.offset     = sub_offset;
    v.size_bytes = (sub_size == 0 && sub_offset <= size_bytes_) ? (size_bytes_ - sub_offset) : sub_size;
    v.cpu_ptr    = (cpu_ptr_ != nullptr) ? static_cast<uint8_t*>(cpu_ptr_) + sub_offset : nullptr;
    return v;
}

// -----------------------------------------------------------------------------
// MetalContext
// -----------------------------------------------------------------------------
struct MetalContext::Impl {
    id<MTLDevice>       device           = nil;
    id<MTLCommandQueue> queue            = nil;
    id<MTLLibrary>      library          = nil;
    id<MTLLibrary>      mpp_library      = nil;
    id<MTLLibrary>      block_library    = nil;
    bool                offline_metallib = false;
    std::unordered_map<std::string, id<MTLComputePipelineState>> pipelines;
    std::unordered_map<std::string, MPSMatrixMultiplication*>    mps_mm_cache;

    MPSMatrixMultiplication* mps_matmul(std::size_t M, std::size_t N, std::size_t K) {
        const std::string key = std::to_string(M) + "x" + std::to_string(N) + "x" + std::to_string(K);
        auto it = mps_mm_cache.find(key);
        if (it != mps_mm_cache.end()) return it->second;
        MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc]
            initWithDevice:device
             transposeLeft:NO
            transposeRight:YES
                resultRows:M
             resultColumns:N
           interiorColumns:K
                     alpha:1.0
                      beta:0.0];
        mps_mm_cache.emplace(key, mm);
        return mm;
    }

    id<MTLComputePipelineState> pipeline(const char* name) {
        auto it = pipelines.find(name);
        if (it != pipelines.end()) return it->second;

        NSString* ns_name = [NSString stringWithUTF8String:name];
        id<MTLFunction> fn = [library newFunctionWithName:ns_name];
        if (!fn && mpp_library) {
            fn = [mpp_library newFunctionWithName:ns_name];
        }
        if (!fn && block_library) {
            fn = [block_library newFunctionWithName:ns_name];
        }
        if (!fn) {
            throw std::runtime_error(std::string("Metal function not found in library: ") + name);
        }
        NSError* err = nil;
        id<MTLComputePipelineState> pso = nil;
        MTLComputePipelineDescriptor* desc = [[MTLComputePipelineDescriptor alloc] init];
        desc.computeFunction = fn;
        desc.supportIndirectCommandBuffers = YES;
        pso = [device newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionNone reflection:nil error:&err];
        if (!pso) {
            err = nil;
            pso = [device newComputePipelineStateWithFunction:fn error:&err];
        }
        if (!pso) {
            std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown error";
            throw std::runtime_error(std::string("Failed creating pipeline for ") + name + ": " + msg);
        }
        pipelines.emplace(name, pso);
        return pso;
    }
};

MetalContext::MetalContext() : impl_(std::make_unique<Impl>()) {
    @autoreleasepool {
        impl_->device = MTLCreateSystemDefaultDevice();
        if (!impl_->device) {
            throw std::runtime_error("MTLCreateSystemDefaultDevice returned nil (no Metal GPU)");
        }
        impl_->queue = [impl_->device newCommandQueue];
        if (!impl_->queue) {
            throw std::runtime_error("Failed to create MTLCommandQueue");
        }

        NSError* err = nil;
#ifdef TERNARY_METALLIB_PATH
        NSString* lib_path = [NSString stringWithUTF8String:TERNARY_METALLIB_PATH];
        if ([[NSFileManager defaultManager] fileExistsAtPath:lib_path]) {
            NSURL* url = [NSURL fileURLWithPath:lib_path];
            impl_->library = [impl_->device newLibraryWithURL:url error:&err];
            if (impl_->library) {
                impl_->offline_metallib = true;
            }
        }
#endif
        if (!impl_->library) {
            std::ifstream ifs(TERNARY_METAL_SRC_PATH);
            if (!ifs) {
                ifs.open("shaders/kernels.metal");
            }
            if (!ifs) {
                throw std::runtime_error(std::string("Cannot open shader source: ") + TERNARY_METAL_SRC_PATH);
            }
            std::stringstream ss;
            ss << ifs.rdbuf();
            const std::string src_str = ss.str();

            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
            if (@available(macOS 15.0, *)) {
                opts.mathMode = MTLMathModeFast;
            }
            opts.languageVersion = MTLLanguageVersion3_1;

            NSString* ns_src = [NSString stringWithUTF8String:src_str.c_str()];
            err = nil;
            impl_->library = [impl_->device newLibraryWithSource:ns_src options:opts error:&err];
            if (!impl_->library) {
                std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown compile error";
                throw std::runtime_error("Metal runtime shader compile failed:\n" + msg);
            }
            impl_->offline_metallib = false;
        }

#ifdef TERNARY_METAL_MPP_SRC_PATH
        if (@available(macOS 26.0, *)) {
            std::ifstream mpp_ifs(TERNARY_METAL_MPP_SRC_PATH);
            if (!mpp_ifs) {
                mpp_ifs.open("shaders/kernels_mpp.metal");
            }
            if (mpp_ifs) {
                std::stringstream mpp_ss;
                mpp_ss << mpp_ifs.rdbuf();
                const std::string mpp_src = mpp_ss.str();
                MTLCompileOptions* mpp_opts = [[MTLCompileOptions alloc] init];
                if (@available(macOS 27.0, *)) {
                    mpp_opts.languageVersion = MTLLanguageVersion4_1;
                } else {
                    mpp_opts.languageVersion = MTLLanguageVersion4_0;
                }
                NSString* ns_mpp = [NSString stringWithUTF8String:mpp_src.c_str()];
                NSError* mpp_err = nil;
                impl_->mpp_library = [impl_->device newLibraryWithSource:ns_mpp options:mpp_opts error:&mpp_err];
                if (!impl_->mpp_library) {
                    std::string msg = mpp_err ? [[mpp_err localizedDescription] UTF8String] : "unknown compile error";
                    std::fprintf(stderr,
                        "Warning: Metal 4 MPP shader compile failed (%s); falling back to Metal 3.1 prefill "
                        "(requires macOS 26+ and an Apple M5-family GPU).\n", msg.c_str());
                }
            } else {
                std::fprintf(stderr,
                    "Warning: Metal 4 MPP shader source not found; falling back to Metal 3.1 prefill "
                    "(requires macOS 26+ and an Apple M5-family GPU).\n");
            }
        } else {
            std::fprintf(stderr,
                "Warning: Metal 4 MPP tensor ops require macOS 26+ (Metal 4.1 on macOS 27+) and an Apple M5-family GPU; "
                "falling back to Metal 3.1 prefill.\n");
        }
#endif

#ifdef TERNARY_BLOCK_OPS_SRC_PATH
        {
            std::ifstream blk_ifs(TERNARY_BLOCK_OPS_SRC_PATH);
            if (!blk_ifs) blk_ifs.open("shaders/block_ops.metal");
            if (blk_ifs) {
                std::stringstream blk_ss;
                blk_ss << blk_ifs.rdbuf();
                const std::string blk_src = blk_ss.str();
                MTLCompileOptions* blk_opts = [[MTLCompileOptions alloc] init];
                blk_opts.languageVersion = MTLLanguageVersion3_1;
                if (@available(macOS 15.0, *)) blk_opts.mathMode = MTLMathModeFast;
                NSString* ns_blk = [NSString stringWithUTF8String:blk_src.c_str()];
                NSError* blk_err = nil;
                impl_->block_library = [impl_->device newLibraryWithSource:ns_blk options:blk_opts error:&blk_err];
                if (!impl_->block_library && blk_err) {
                    NSLog(@"Block ops shader compile warning: %@", [blk_err localizedDescription]);
                }
            }
        }
#endif
    }
}

MetalContext::~MetalContext() = default;

std::string MetalContext::device_name() const {
    return std::string([[impl_->device name] UTF8String]);
}

bool MetalContext::using_offline_metallib() const noexcept {
    return impl_->offline_metallib;
}

bool MetalContext::has_mpp_tensor_ops() const noexcept {
    return impl_->mpp_library != nil;
}

void* MetalContext::get_pipeline(const char* name) {
    return (__bridge void*)impl_->pipeline(name);
}

void* MetalContext::get_command_queue() {
    return (__bridge void*)impl_->queue;
}

MetalBuffer MetalContext::allocate_buffer(std::size_t size_bytes, const void* init_data) {
    const std::size_t aligned_bytes = std::max<std::size_t>(16, align_up(size_bytes, 16));
    id<MTLBuffer> buf = [impl_->device newBufferWithLength:aligned_bytes
                                                   options:MTLResourceStorageModeShared];
    if (!buf) {
        throw std::runtime_error("Failed to allocate MTLBuffer of size " + std::to_string(aligned_bytes));
    }
    void* ptr = [buf contents];
    if (init_data != nullptr && size_bytes > 0) {
        std::memcpy(ptr, init_data, size_bytes);
        if (aligned_bytes > size_bytes) {
            std::memset(static_cast<uint8_t*>(ptr) + size_bytes, 0, aligned_bytes - size_bytes);
        }
    } else {
        // Touch/zero pages upfront so page faults never pollute GPU timing
        std::memset(ptr, 0, aligned_bytes);
    }

    MetalBuffer out;
    out.handle_     = const_cast<void*>(CFBridgingRetain(buf));
    out.cpu_ptr_    = ptr;
    out.size_bytes_ = size_bytes;
    return out;
}

double MetalContext::measure_bandwidth_ceiling_gbps(
    std::size_t buffer_bytes,
    int         warmup_runs,
    int         timed_runs
) {
    const std::size_t aligned = align_up(buffer_bytes, 32768);
    MetalBuffer src  = allocate_buffer(aligned);
    // Fill non-trivial pattern across pages
    uint64_t* p64 = static_cast<uint64_t*>(src.data());
    const std::size_t n64 = aligned / sizeof(uint64_t);
    for (std::size_t i = 0; i < n64; i += 512) {
        p64[i] = 0x9E3779B97F4A7C15ULL ^ i;
    }
    const uint32_t num_vec4 = static_cast<uint32_t>(aligned / 16);
    const uint32_t num_tgs  = (num_vec4 + 2047u) / 2048u;
    MetalBuffer sink = allocate_buffer(static_cast<std::size_t>(num_tgs) * sizeof(uint32_t));

    BwCeilingParamsGPU params{num_vec4, 0, 0, 0};
    id<MTLComputePipelineState> pso = impl_->pipeline("bw_read_ceiling");
    id<MTLBuffer> mtl_src  = (__bridge id<MTLBuffer>)src.view().mtl_buffer;
    id<MTLBuffer> mtl_sink = (__bridge id<MTLBuffer>)sink.view().mtl_buffer;

    auto run_once = [&]() -> double {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:mtl_src  offset:0 atIndex:0];
            [enc setBuffer:mtl_sink offset:0 atIndex:1];
            [enc setBytes:&params length:sizeof(params) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            return ([cb GPUEndTime] - [cb GPUStartTime]);
        }
    };

    for (int i = 0; i < warmup_runs; ++i) (void)run_once();
    std::vector<double> secs;
    secs.reserve(timed_runs);
    for (int i = 0; i < timed_runs; ++i) secs.push_back(run_once());

    const double med_s = median_of(secs);
    return (static_cast<double>(aligned) / 1e9) / med_s;
}

// -----------------------------------------------------------------------------
// DualTernaryLinear
// -----------------------------------------------------------------------------
DualTernaryLinear::DualTernaryLinear(
    MetalContext&        ctx,
    const PackedWeights& packed,
    PrefillLayout        prefill_layout,
    std::size_t          m_crossover,
    KernelKind           decode_kernel,
    LayoutMode           layout_mode
)
    : ctx_(&ctx),
      N_(packed.N),
      K_(packed.K),
      N_padded_(packed.N_padded),
      K_padded_(packed.K_padded),
      num_k_blocks_(packed.num_k_blocks),
      w2bit_row_u32_(packed.w_2bit_row_u32_stride),
      m_crossover_(m_crossover),
      prefill_layout_(prefill_layout),
      decode_kernel_(decode_kernel) {
    const bool bench_all = (layout_mode == LayoutMode::BenchmarkAll);
    const bool is_b243_pc  = (decode_kernel == KernelKind::GemvBase243SwarPerCh);
    const bool is_2bit_pc  = (decode_kernel == KernelKind::Gemv2BitPerCh);
    const bool is_perch_pf = (prefill_layout == PrefillLayout::W4A8Mpp || prefill_layout == PrefillLayout::W8A8Mpp);
    const bool need_b243   = bench_all || (!is_2bit_pc && decode_kernel != KernelKind::Gemv2Bit);
    const bool need_2b_d   = bench_all || decode_kernel == KernelKind::Gemv2Bit || is_2bit_pc;
    const bool need_sc_d   = bench_all || !((is_b243_pc || is_2bit_pc) && is_perch_pf);
    const bool need_2b_p   = bench_all || prefill_layout == PrefillLayout::TwoBit;
    const bool need_i8_p   = bench_all || prefill_layout == PrefillLayout::Int8;
    const bool need_i4_m   = bench_all || prefill_layout == PrefillLayout::Int4Mpp || prefill_layout == PrefillLayout::W4A8Mpp;
    const bool need_i8_m   = bench_all || prefill_layout == PrefillLayout::W8A8Mpp;

    if (need_b243) w_base243_buf_     = ctx.allocate_buffer(packed.w_base243.size(), packed.w_base243.data());
    if (need_2b_d) w_2bit_decode_buf_ = ctx.allocate_buffer(packed.w_2bit_decode.size() * sizeof(uint32_t), packed.w_2bit_decode.data());
    if (need_sc_d) scales_decode_buf_ = ctx.allocate_buffer(packed.scales_decode.size() * sizeof(uint16_t), packed.scales_decode.data());
    if (need_2b_p) w_2bit_prefill_buf_ = ctx.allocate_buffer(packed.w_2bit_prefill.size() * sizeof(uint32_t), packed.w_2bit_prefill.data());
    if (need_i8_p) w_int8_prefill_buf_ = ctx.allocate_buffer(packed.w_int8_prefill.size(), packed.w_int8_prefill.data());
    if (need_i4_m) w_int4_mpp_buf_     = ctx.allocate_buffer(packed.w_int4_mpp.size(), packed.w_int4_mpp.data());
    if (need_i8_m) w_int8_mpp_buf_     = ctx.allocate_buffer(packed.w_int8_mpp.size(), packed.w_int8_mpp.data());
    scales_prefill_buf_                = ctx.allocate_buffer(packed.scales_prefill.size() * sizeof(uint16_t), packed.scales_prefill.data());
    if (bench_all || prefill_layout == PrefillLayout::W4A8Mpp || prefill_layout == PrefillLayout::W8A8Mpp) {
        x_q_buf_     = ctx.allocate_buffer(1024ULL * K_ * sizeof(int8_t));
        x_scale_buf_ = ctx.allocate_buffer(1024ULL * sizeof(uint16_t));
    }
    pso_decode_  = (__bridge void*)ctx.impl()->pipeline(kernel_kind_name(decode_kernel_));
    const char* pf_name = (prefill_layout_ == PrefillLayout::TwoBit)  ? "gemm_2bit_tiled"
                        : (prefill_layout_ == PrefillLayout::Int8)    ? "gemm_int8_tiled"
                        : (prefill_layout_ == PrefillLayout::Int4Mpp) ? "gemm_int4_mpp"
                        : (prefill_layout_ == PrefillLayout::W4A8Mpp) ? "gemm_w4a8_mpp_perch"
                                                                      : "gemm_w8a8_mpp_perch";
    if (ctx.has_mpp_tensor_ops() || prefill_layout_ == PrefillLayout::TwoBit || prefill_layout_ == PrefillLayout::Int8) {
        pso_prefill_ = (__bridge void*)ctx.impl()->pipeline(pf_name);
    }
    pso_b243_m1_subln_ = (__bridge void*)ctx.impl()->pipeline("gemv_base243_swar_perch_m1_subln");
    pso_2b_m1_nosx_    = (__bridge void*)ctx.impl()->pipeline("gemv_2bit_perch_m1_nosx");
    pso_2b_m1_subln_   = (__bridge void*)ctx.impl()->pipeline("gemv_2bit_perch_m1_subln");
}

DualTernaryLinear::DualTernaryLinear(
    MetalContext&   ctx,
    std::size_t     N,
    std::size_t     K,
    const uint32_t* w_2bit_swar,
    const uint16_t* scales_row_major,
    std::size_t     m_crossover
)
    : ctx_(&ctx),
      N_(N),
      K_(K),
      N_padded_(align_up(N, 64)),
      K_padded_(K),
      num_k_blocks_(K / 128),
      w2bit_row_u32_(K / 16),
      m_crossover_(m_crossover),
      prefill_layout_(PrefillLayout::Int4MppG128),
      decode_kernel_(KernelKind::Gemv2BitG128) {
    if ((K & 127u) != 0u) throw std::runtime_error("DualTernaryLinear g128 requires K % 128 == 0");
    const std::size_t num_g = K_ / 128;
    w_2bit_decode_buf_ = ctx.allocate_buffer(N_ * w2bit_row_u32_ * sizeof(uint32_t), w_2bit_swar);
    scales_decode_buf_ = ctx.allocate_buffer(N_ * num_g * sizeof(uint16_t), scales_row_major);

    // Zero duplicate Layout B! Prefill M >= M* uses on-the-fly 2bit_g128 -> threadgroup half -> Metal 4.1 MPP.
    if (ctx.has_mpp_tensor_ops()) {
        pso_prefill_ = (__bridge void*)ctx.impl()->pipeline("gemm_2bit_g128_mpp_otf_bm32");
    }
    pso_decode_       = (__bridge void*)ctx.impl()->pipeline("gemv_2bit_g128");
    pso_g128_m1_nosx_ = (__bridge void*)ctx.impl()->pipeline("gemv_2bit_g128_m1_nosx");
}

void DualTernaryLinear::set_decode_kernel(KernelKind k) noexcept {
    decode_kernel_ = k;
    if (ctx_) pso_decode_ = (__bridge void*)ctx_->impl()->pipeline(kernel_kind_name(decode_kernel_));
}

void DualTernaryLinear::set_prefill_layout(PrefillLayout l) noexcept {
    prefill_layout_ = l;
    if (ctx_) {
        const char* pf_name = (l == PrefillLayout::TwoBit)  ? "gemm_2bit_tiled"
                            : (l == PrefillLayout::Int8)    ? "gemm_int8_tiled"
                            : (l == PrefillLayout::Int4Mpp) ? "gemm_int4_mpp"
                            : (l == PrefillLayout::W4A8Mpp) ? "gemm_w4a8_mpp_perch"
                                                            : "gemm_w8a8_mpp_perch";
        if (ctx_->has_mpp_tensor_ops() || l == PrefillLayout::TwoBit || l == PrefillLayout::Int8) {
            pso_prefill_ = (__bridge void*)ctx_->impl()->pipeline(pf_name);
        }
    }
}

std::size_t DualTernaryLinear::allocated_weight_bytes() const noexcept {
    return w_base243_buf_.size_bytes() + w_2bit_decode_buf_.size_bytes() +
           scales_decode_buf_.size_bytes() + w_2bit_prefill_buf_.size_bytes() +
           w_int8_prefill_buf_.size_bytes() + w_int4_mpp_buf_.size_bytes() +
           w_int8_mpp_buf_.size_bytes() + scales_prefill_buf_.size_bytes() +
           w_fp16_ref_buf_.size_bytes();
}

void DualTernaryLinear::init_fp16_reference(const int8_t* W_trits, const uint16_t* scales_fp16) {
    std::vector<uint16_t> w_fp16(N_padded_ * K_padded_, 0);
    for (std::size_t n = 0; n < N_; ++n) {
        for (std::size_t k = 0; k < K_; ++k) {
            const float s = fp16_to_float(scales_fp16[n * num_k_blocks_ + (k / kScaleBlockSize)]);
            const float v = static_cast<float>(W_trits[n * K_ + k]) * s;
            w_fp16[n * K_padded_ + k] = float_to_fp16(v);
        }
    }
    w_fp16_ref_buf_ = ctx_->allocate_buffer(w_fp16.size() * sizeof(uint16_t), w_fp16.data());
}

namespace {
inline KernelKind resolve_prefill_kind(PrefillLayout l) noexcept {
    switch (l) {
        case PrefillLayout::TwoBit:  return KernelKind::Gemm2BitTiled;
        case PrefillLayout::Int8:    return KernelKind::GemmInt8Tiled;
        case PrefillLayout::Int4Mpp: return KernelKind::GemmInt4Mpp;
        case PrefillLayout::W4A8Mpp: return KernelKind::GemmW4A8MppPerCh;
        case PrefillLayout::W8A8Mpp:     return KernelKind::GemmW8A8MppPerCh;
        case PrefillLayout::Int4MppG128: return KernelKind::GemmInt4MppG128;
    }
    return KernelKind::Gemm2BitTiled;
}
} // namespace

std::size_t DualTernaryLinear::active_weight_bytes(KernelKind kind, std::size_t M) const noexcept {
    if (kind == KernelKind::AutoRoute) {
        kind = (M < m_crossover_) ? decode_kernel_ : resolve_prefill_kind(prefill_layout_);
    }
    const std::size_t scale_bytes = N_ * num_k_blocks_ * sizeof(uint16_t);
    switch (kind) {
        case KernelKind::Gemv2Bit:             return (N_ * w2bit_row_u32_ * sizeof(uint32_t)) + scale_bytes;
        case KernelKind::Gemv2BitPerCh:        return (N_ * w2bit_row_u32_ * sizeof(uint32_t)) + N_ * sizeof(uint16_t);
        case KernelKind::Gemm2BitTiled:    return (N_ * K_padded_) / 4 + scale_bytes;
        case KernelKind::GemvBase243Mul:
        case KernelKind::GemvBase243Lut:
        case KernelKind::GemvBase243Tmac:     return (N_ * K_padded_) / 5 + scale_bytes;
        case KernelKind::GemvBase243SwarPerCh: return (N_ * K_padded_) / 5 + N_ * sizeof(uint16_t);
        case KernelKind::GemmInt4Mpp:      return (N_ * K_padded_) / 2 + scale_bytes;
        case KernelKind::GemmInt4MppPerCh:
        case KernelKind::GemmW4A8MppPerCh: return (N_ * K_padded_) / 2 + N_ * sizeof(uint16_t);
        case KernelKind::GemmInt8Tiled:
        case KernelKind::GemmInt8Mpp:      return (N_ * K_padded_) + scale_bytes;
        case KernelKind::GemmW8A8MppPerCh: return (N_ * K_padded_) + N_ * sizeof(uint16_t);
        case KernelKind::Gemv2BitG128:
        case KernelKind::GemmInt4MppG128:  return (N_ * w2bit_row_u32_ * sizeof(uint32_t)) + N_ * (K_ / 128) * sizeof(uint16_t);
        case KernelKind::GemmFp16Ref:
        case KernelKind::MpsFp16Ref:       return (N_ * K_padded_) * sizeof(uint16_t);
        case KernelKind::AutoRoute:        break;
    }
    return 0;
}

void DualTernaryLinear::encode(
    void*             compute_encoder,
    const BufferView& X,
    const BufferView& Y,
    std::size_t       M,
    KernelKind        override_kind
) const {
    KernelKind kind = override_kind;
    id<MTLComputePipelineState> pso = nil;
    if (kind == KernelKind::AutoRoute) {
        if (M < m_crossover_) {
            kind = decode_kernel_;
            pso  = (__bridge id<MTLComputePipelineState>)pso_decode_;
        } else {
            kind = resolve_prefill_kind(prefill_layout_);
            pso  = (__bridge id<MTLComputePipelineState>)pso_prefill_;
        }
    }

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)compute_encoder;
    if (!pso && kind != KernelKind::Gemv2BitG128M) {
        pso = ctx_->impl()->pipeline(kernel_kind_name(kind));
    }

    BufferView W_view;
    BufferView S_view = scales_decode_buf_.view();
    MTLSize grid{};
    MTLSize tg = MTLSizeMake(128, 1, 1);

    switch (kind) {
        case KernelKind::Gemv2Bit:
            W_view = w_2bit_decode_buf_.view();
            grid   = MTLSizeMake((N_padded_ + 15) / 16, (M + 7) / 8, 1);
            break;
        case KernelKind::Gemv2BitPerCh:
            W_view = w_2bit_decode_buf_.view();
            S_view = scales_prefill_buf_.view();
            grid   = MTLSizeMake((N_padded_ + 15) / 16, (M + 7) / 8, 1);
            break;
        case KernelKind::Gemv2BitG128:
            W_view = w_2bit_decode_buf_.view();
            S_view = scales_decode_buf_.view();
            grid   = MTLSizeMake((N_padded_ + 15) / 16, (M + 7) / 8, 1);
            break;
        case KernelKind::Gemv2BitG128M: {
            W_view = w_2bit_decode_buf_.view();
            S_view = scales_decode_buf_.view();
            const char* nm = (M == 2) ? "gemv_2bit_g128_mt2"
                           : (M == 3) ? "gemv_2bit_g128_mt3"
                           : (M == 5) ? "gemv_2bit_g128_mt5" : nullptr;
            if (nm != nullptr) {
                pso  = (__bridge id<MTLComputePipelineState>)ctx_->get_pipeline(nm);
                grid = MTLSizeMake((N_padded_ + 15) / 16, 1, 1);
                tg   = MTLSizeMake(64, 1, 1);
            } else {
                pso  = (__bridge id<MTLComputePipelineState>)pso_decode_;
                grid = MTLSizeMake((N_padded_ + 15) / 16, (M + 7) / 8, 1);
                tg   = MTLSizeMake(128, 1, 1);
            }
            break;
        }
        case KernelKind::GemmInt4MppG128: {
            const bool use_bm64 = (M > 48);
            pso    = ctx_->impl()->pipeline(use_bm64 ? "gemm_2bit_g128_mpp_otf_bm64" : "gemm_2bit_g128_mpp_otf_bm32");
            W_view = w_2bit_decode_buf_.view();
            S_view = scales_decode_buf_.view();
            grid   = MTLSizeMake((N_ + 63) / 64, (M + (use_bm64 ? 63 : 31)) / (use_bm64 ? 64 : 32), 1);
            tg     = MTLSizeMake(128, 1, 1);
            break;
        }
        case KernelKind::GemvBase243Mul:
        case KernelKind::GemvBase243Lut:
            W_view = w_base243_buf_.view();
            grid   = MTLSizeMake((N_padded_ + 15) / 16, (M + 7) / 8, 1);
            break;
        case KernelKind::GemvBase243SwarPerCh:
            W_view = w_base243_buf_.view();
            S_view = scales_prefill_buf_.view();
            grid   = MTLSizeMake((N_padded_ + 7) / 8, (M + 7) / 8, 1);
            tg     = MTLSizeMake(64, 1, 1);
            break;
        case KernelKind::GemvBase243Tmac:
            W_view = w_base243_buf_.view();
            grid   = MTLSizeMake((N_padded_ + 127) / 128, M, 1);
            break;
        case KernelKind::Gemm2BitTiled:
            W_view = w_2bit_prefill_buf_.view();
            S_view = scales_prefill_buf_.view();
            grid   = MTLSizeMake((N_padded_ + 63) / 64, (M + 63) / 64, 1);
            tg     = MTLSizeMake(256, 1, 1);
            break;
        case KernelKind::GemmInt8Tiled:
            W_view = w_int8_prefill_buf_.view();
            S_view = scales_prefill_buf_.view();
            grid   = MTLSizeMake((N_padded_ + 63) / 64, (M + 63) / 64, 1);
            tg     = MTLSizeMake(256, 1, 1);
            break;
        case KernelKind::GemmFp16Ref:
            if (!w_fp16_ref_buf_.valid()) {
                throw std::runtime_error("gemm_fp16_ref requested before init_fp16_reference()");
            }
            W_view = w_fp16_ref_buf_.view();
            S_view = scales_prefill_buf_.view();
            grid   = MTLSizeMake((N_padded_ + 63) / 64, (M + 63) / 64, 1);
            tg     = MTLSizeMake(256, 1, 1);
            break;
        case KernelKind::GemmInt4Mpp:
            W_view = w_int4_mpp_buf_.view();
            S_view = scales_prefill_buf_.view();
            grid   = MTLSizeMake((N_ + 63) / 64, (M + 31) / 32, 1);
            tg     = MTLSizeMake(128, 1, 1);
            break;
        case KernelKind::GemmInt8Mpp:
            W_view = w_int8_mpp_buf_.view();
            S_view = scales_prefill_buf_.view();
            grid   = MTLSizeMake((N_ + 63) / 64, (M + 31) / 32, 1);
            tg     = MTLSizeMake(128, 1, 1);
            break;
        case KernelKind::GemmInt4MppPerCh:
            W_view = w_int4_mpp_buf_.view();
            S_view = scales_prefill_buf_.view();
            grid   = MTLSizeMake((N_ + 63) / 64, (M + 63) / 64, 1);
            tg     = MTLSizeMake(128, 1, 1);
            break;
        case KernelKind::GemmW8A8MppPerCh:
        case KernelKind::GemmW4A8MppPerCh: {
            const std::size_t need_xq = M * K_;
            const std::size_t need_xs = M * sizeof(uint16_t);
            if (x_q_buf_.size_bytes() < need_xq) {
                x_q_buf_ = ctx_->allocate_buffer(need_xq);
            }
            if (x_scale_buf_.size_bytes() < need_xs) {
                x_scale_buf_ = ctx_->allocate_buffer(need_xs);
            }
            LinearParamsGPU qp{
                static_cast<uint32_t>(M),
                static_cast<uint32_t>(N_),
                static_cast<uint32_t>(K_),
                static_cast<uint32_t>(N_padded_),
                static_cast<uint32_t>(K_padded_),
                static_cast<uint32_t>(num_k_blocks_),
                static_cast<uint32_t>(w2bit_row_u32_),
                0u
            };
            id<MTLComputePipelineState> q_pso = ctx_->impl()->pipeline("quantize_x_per_row_int8");
            [enc setComputePipelineState:q_pso];
            [enc setBuffer:(__bridge id<MTLBuffer>)X.mtl_buffer offset:X.offset atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)x_q_buf_.view().mtl_buffer offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)x_scale_buf_.view().mtl_buffer offset:0 atIndex:2];
            [enc setBytes:&qp length:sizeof(qp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            const bool is_w8 = (kind == KernelKind::GemmW8A8MppPerCh);
            BufferView w_v = is_w8 ? w_int8_mpp_buf_.view() : w_int4_mpp_buf_.view();
            const std::size_t bn = is_w8 ? 128 : 64;
            [enc setComputePipelineState:pso];
            [enc setBuffer:(__bridge id<MTLBuffer>)x_q_buf_.view().mtl_buffer offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)w_v.mtl_buffer offset:w_v.offset atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)scales_prefill_buf_.view().mtl_buffer offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)x_scale_buf_.view().mtl_buffer offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)Y.mtl_buffer offset:Y.offset atIndex:4];
            [enc setBytes:&qp length:sizeof(qp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N_ + bn - 1) / bn, (M + 63) / 64, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        case KernelKind::MpsFp16Ref:
            throw std::runtime_error("MpsFp16Ref requires encode_mps_fp16() / forward(), not compute encoder");
        case KernelKind::AutoRoute:
            break;
    }

    LinearParamsGPU params{
        static_cast<uint32_t>(M),
        static_cast<uint32_t>(N_),
        static_cast<uint32_t>(K_),
        static_cast<uint32_t>(N_padded_),
        static_cast<uint32_t>(K_padded_),
        static_cast<uint32_t>(num_k_blocks_),
        static_cast<uint32_t>(w2bit_row_u32_),
        0u
    };

    [enc setComputePipelineState:pso];
    [enc setBuffer:(__bridge id<MTLBuffer>)X.mtl_buffer      offset:X.offset      atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)W_view.mtl_buffer offset:W_view.offset atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)S_view.mtl_buffer offset:S_view.offset atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)Y.mtl_buffer      offset:Y.offset      atIndex:3];
    [enc setBytes:&params length:sizeof(params) atIndex:4];
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
}

void DualTernaryLinear::encode_prequantized_i8(
    void*             compute_encoder,
    const BufferView& X_q,
    const BufferView& x_scale,
    const BufferView& Y,
    std::size_t       M,
    KernelKind        kind
) const {
    const bool is_w8 = (kind == KernelKind::GemmW8A8MppPerCh);
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)compute_encoder;
    id<MTLComputePipelineState>  pso = ctx_->impl()->pipeline(kernel_kind_name(kind));
    BufferView w_v = is_w8 ? w_int8_mpp_buf_.view() : w_int4_mpp_buf_.view();
    LinearParamsGPU qp{
        static_cast<uint32_t>(M), static_cast<uint32_t>(N_), static_cast<uint32_t>(K_),
        static_cast<uint32_t>(N_padded_), static_cast<uint32_t>(K_padded_),
        static_cast<uint32_t>(num_k_blocks_), static_cast<uint32_t>(w2bit_row_u32_), 0u
    };
    const std::size_t bn = is_w8 ? 128 : 64;
    [enc setComputePipelineState:pso];
    [enc setBuffer:(__bridge id<MTLBuffer>)X_q.mtl_buffer offset:X_q.offset atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)w_v.mtl_buffer offset:w_v.offset atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)scales_prefill_buf_.view().mtl_buffer offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)x_scale.mtl_buffer offset:x_scale.offset atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)Y.mtl_buffer offset:Y.offset atIndex:4];
    [enc setBytes:&qp length:sizeof(qp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((N_ + bn - 1) / bn, (M + 63) / 64, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

bool DualTernaryLinear::supports_m1_fast(std::size_t n_heads_subln, KernelKind override_kind) const noexcept {
    const KernelKind k = (override_kind == KernelKind::AutoRoute) ? decode_kernel_ : override_kind;
    if (n_heads_subln > 31) return false;
    if (k == KernelKind::GemvBase243SwarPerCh) return (n_heads_subln == 0) || ((K_ % 80u) == 0u);
    if (k == KernelKind::Gemv2BitPerCh)        return ((K_ & 63u) == 0u) && ((w2bit_row_u32_ & 3u) == 0u);
    return false;
}

bool DualTernaryLinear::encode_m1_fast(
    void*             compute_encoder,
    const BufferView& X,
    const BufferView& Y,
    const BufferView& aux,
    std::size_t       n_heads_subln,
    std::size_t       head_dim,
    float             eps,
    KernelKind        override_kind
) const {
    const KernelKind k = (override_kind == KernelKind::AutoRoute) ? decode_kernel_ : override_kind;
    if (n_heads_subln > 31) return false;
    const bool is_b243 = (k == KernelKind::GemvBase243SwarPerCh);
    const bool is_2b   = (k == KernelKind::Gemv2BitPerCh);
    if (!is_b243 && !is_2b) return false;
    if (is_2b && ((K_ & 63u) != 0u || (w2bit_row_u32_ & 3u) != 0u)) return false;
    if (is_b243 && n_heads_subln == 0) {
        // Base-243 signed half4 LUT already doesn't need x_sum; standard cached encode is optimal!
        encode(compute_encoder, X, Y, 1, k);
        return true;
    }
    if (is_b243 && (K_ % 80u != 0u)) return false;

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)compute_encoder;
    LinearParamsGPU params{
        1u, static_cast<uint32_t>(N_), static_cast<uint32_t>(K_),
        static_cast<uint32_t>(N_padded_), static_cast<uint32_t>(K_padded_),
        static_cast<uint32_t>(num_k_blocks_), static_cast<uint32_t>(w2bit_row_u32_), 0u
    };
    if (is_b243) {
        struct alignas(16) SublnP { uint32_t n_heads, head_dim; float eps; uint32_t pad; } sp{
            static_cast<uint32_t>(n_heads_subln), static_cast<uint32_t>(head_dim), eps, 0u};
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso_b243_m1_subln_];
        [enc setBuffer:(__bridge id<MTLBuffer>)X.mtl_buffer offset:X.offset atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)w_base243_buf_.view().mtl_buffer offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)scales_prefill_buf_.view().mtl_buffer offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)Y.mtl_buffer offset:Y.offset atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)aux.mtl_buffer offset:aux.offset atIndex:4];
        [enc setBytes:&params length:sizeof(params) atIndex:5];
        [enc setBytes:&sp length:sizeof(sp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((N_padded_ + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        return true;
    }

    // 2-bit zero-sx or subln fast path (2 SGs x 4 rows x 8 lanes = 8 rows/TG, tg=64)
    void* pso = (n_heads_subln > 0) ? pso_2b_m1_subln_ : pso_2b_m1_nosx_;
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso];
    [enc setBuffer:(__bridge id<MTLBuffer>)X.mtl_buffer offset:X.offset atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)w_2bit_decode_buf_.view().mtl_buffer offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)scales_prefill_buf_.view().mtl_buffer offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)Y.mtl_buffer offset:Y.offset atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)aux.mtl_buffer offset:aux.offset atIndex:4];
    [enc setBytes:&params length:sizeof(params) atIndex:5];
    if (n_heads_subln > 0) {
        struct alignas(16) SublnP { uint32_t n_heads, head_dim; float eps; uint32_t pad; } sp{
            static_cast<uint32_t>(n_heads_subln), static_cast<uint32_t>(head_dim), eps, 0u};
        [enc setBytes:&sp length:sizeof(sp) atIndex:6];
    }
    [enc dispatchThreadgroups:MTLSizeMake((N_padded_ + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    return true;
}

void DualTernaryLinear::encode_g128_m1_nosx(
    void*             compute_encoder,
    const BufferView& X,
    const BufferView& Y,
    const BufferView& grp_sum
) const {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)compute_encoder;
    LinearParamsGPU params{
        1u, static_cast<uint32_t>(N_), static_cast<uint32_t>(K_),
        static_cast<uint32_t>(N_padded_), static_cast<uint32_t>(K_padded_),
        static_cast<uint32_t>(num_k_blocks_), static_cast<uint32_t>(w2bit_row_u32_), 0u
    };
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso_g128_m1_nosx_];
    [enc setBuffer:(__bridge id<MTLBuffer>)X.mtl_buffer offset:X.offset atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)w_2bit_decode_buf_.view().mtl_buffer offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)scales_decode_buf_.view().mtl_buffer offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)Y.mtl_buffer offset:Y.offset atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)grp_sum.mtl_buffer offset:grp_sum.offset atIndex:4];
    [enc setBytes:&params length:sizeof(params) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((N_ + 15u) / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

void DualTernaryLinear::encode_g128_m_nosx(
    void*             compute_encoder,
    const BufferView& X,
    const BufferView& Y,
    const BufferView& grp_sum,
    std::size_t       M
) const {
    const char* nm = (M == 2) ? "gemv_2bit_g128_m_nosx2"
                   : (M == 3) ? "gemv_2bit_g128_m_nosx3"
                   : (M == 4) ? "gemv_2bit_g128_m_nosx4"
                   : (M == 5) ? "gemv_2bit_g128_m_nosx5" : nullptr;
    if (nm == nullptr) {
        encode(compute_encoder, X, Y, M, KernelKind::Gemv2BitG128);
        return;
    }
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)compute_encoder;
    LinearParamsGPU params{
        static_cast<uint32_t>(M),
        static_cast<uint32_t>(N_),
        static_cast<uint32_t>(K_),
        static_cast<uint32_t>(N_padded_),
        static_cast<uint32_t>(K_padded_),
        static_cast<uint32_t>(num_k_blocks_),
        static_cast<uint32_t>(w2bit_row_u32_),
        0u
    };
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx_->get_pipeline(nm)];
    [enc setBuffer:(__bridge id<MTLBuffer>)X.mtl_buffer offset:X.offset atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)w_2bit_decode_buf_.view().mtl_buffer offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)scales_decode_buf_.view().mtl_buffer offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)Y.mtl_buffer offset:Y.offset atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)grp_sum.mtl_buffer offset:grp_sum.offset atIndex:4];
    [enc setBytes:&params length:sizeof(params) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((N_padded_ + 15u) / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

void DualTernaryLinear::record_m1_icb(
    IcbCmdRecorder&   rec,
    const BufferView& X,
    const BufferView& Y,
    const BufferView& aux,
    std::size_t       n_heads_subln,
    std::size_t       head_dim,
    float             eps
) const {
    LinearParamsGPU params{
        1u, static_cast<uint32_t>(N_), static_cast<uint32_t>(K_),
        static_cast<uint32_t>(N_padded_), static_cast<uint32_t>(K_padded_),
        static_cast<uint32_t>(num_k_blocks_), static_cast<uint32_t>(w2bit_row_u32_), 0u
    };
    const BufferView pv = rec.push_params(&params, sizeof(params));
    struct alignas(16) SublnP { uint32_t n_heads, head_dim; float eps; uint32_t pad; } sp{
        static_cast<uint32_t>(n_heads_subln), static_cast<uint32_t>(head_dim), eps, 0u};

    if (decode_kernel_ == KernelKind::GemvBase243SwarPerCh && n_heads_subln > 0) {
        const BufferView sv = rec.push_params(&sp, sizeof(sp));
        const BufferView bufs[7] = {X, w_base243_buf_.view(), scales_prefill_buf_.view(), Y, aux, pv, sv};
        rec.dispatch(pso_b243_m1_subln_, bufs, 7, static_cast<uint32_t>((N_padded_ + 7) / 8), 1, 64, 1);
    } else if (decode_kernel_ == KernelKind::GemvBase243SwarPerCh) {
        const BufferView bufs[5] = {X, w_base243_buf_.view(), scales_prefill_buf_.view(), Y, pv};
        rec.dispatch(pso_decode_, bufs, 5, static_cast<uint32_t>((N_padded_ + 7) / 8), 1, 64, 1);
    } else if (decode_kernel_ == KernelKind::Gemv2BitPerCh && n_heads_subln > 0) {
        const BufferView sv = rec.push_params(&sp, sizeof(sp));
        const BufferView bufs[7] = {X, w_2bit_decode_buf_.view(), scales_prefill_buf_.view(), Y, aux, pv, sv};
        rec.dispatch(pso_2b_m1_subln_, bufs, 7, static_cast<uint32_t>((N_padded_ + 7) / 8), 1, 64, 1);
    } else if (decode_kernel_ == KernelKind::Gemv2BitPerCh) {
        const BufferView bufs[6] = {X, w_2bit_decode_buf_.view(), scales_prefill_buf_.view(), Y, aux, pv};
        rec.dispatch(pso_2b_m1_nosx_, bufs, 6, static_cast<uint32_t>((N_padded_ + 7) / 8), 1, 64, 1);
    } else if (decode_kernel_ == KernelKind::Gemv2BitG128) {
        const BufferView bufs[5] = {X, w_2bit_decode_buf_.view(), scales_decode_buf_.view(), Y, pv};
        rec.dispatch(pso_decode_, bufs, 5, static_cast<uint32_t>((N_padded_ + 15) / 16), 1, 128, 1);
    } else {
        throw std::runtime_error("record_m1_icb unsupported decode_kernel_");
    }
}

BufferView IcbCmdRecorder::push_params(const void* data, std::size_t nbytes) {
    const std::size_t aligned = (nbytes + 255ULL) & ~255ULL;
    if (params_off + aligned > params_cap) throw std::runtime_error("ICB params arena overflow");
    std::memcpy(params_ptr + params_off, data, nbytes);
    BufferView v;
    v.mtl_buffer = params_buf;
    v.offset     = params_off;
    v.size_bytes = nbytes;
    params_off  += aligned;
    return v;
}

void IcbCmdRecorder::track_resource(void* mtl_buf) {
    if (!mtl_buf) return;
    if (std::find(resources.begin(), resources.end(), mtl_buf) == resources.end()) {
        resources.push_back(mtl_buf);
    }
}

void IcbCmdRecorder::dispatch(
    void*             pso,
    const BufferView* bufs,
    uint32_t          num_bufs,
    uint32_t          gx,
    uint32_t          gy,
    uint32_t          tx,
    uint32_t          ty
) {
    if (cmd_idx >= cmd_cap) throw std::runtime_error("ICB command buffer overflow");
    id<MTLIndirectCommandBuffer> icb_obj = (__bridge id<MTLIndirectCommandBuffer>)icb;
    id<MTLIndirectComputeCommand> cmd = [icb_obj indirectComputeCommandAtIndex:cmd_idx];
    if (cmd_idx > 0) [cmd setBarrier];
    [cmd setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso];
    for (uint32_t i = 0; i < num_bufs; ++i) {
        [cmd setKernelBuffer:(__bridge id<MTLBuffer>)bufs[i].mtl_buffer offset:bufs[i].offset atIndex:i];
        track_resource(bufs[i].mtl_buffer);
    }
    [cmd concurrentDispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(tx, ty, 1)];
    ++cmd_idx;
}

void DualTernaryLinear::encode_mps_fp16(
    void*             command_buffer,
    const BufferView& X,
    const BufferView& Y,
    std::size_t       M
) const {
    if (!w_fp16_ref_buf_.valid()) {
        throw std::runtime_error("mps_fp16_ref requested before init_fp16_reference()");
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
    id<MTLBuffer> buf_x = (__bridge id<MTLBuffer>)X.mtl_buffer;
    id<MTLBuffer> buf_w = (__bridge id<MTLBuffer>)w_fp16_ref_buf_.view().mtl_buffer;
    id<MTLBuffer> buf_y = (__bridge id<MTLBuffer>)Y.mtl_buffer;

    MPSMatrixDescriptor* desc_x = [MPSMatrixDescriptor
        matrixDescriptorWithRows:M columns:K_ rowBytes:K_ * sizeof(uint16_t) dataType:MPSDataTypeFloat16];
    MPSMatrixDescriptor* desc_w = [MPSMatrixDescriptor
        matrixDescriptorWithRows:N_ columns:K_ rowBytes:K_padded_ * sizeof(uint16_t) dataType:MPSDataTypeFloat16];
    MPSMatrixDescriptor* desc_y = [MPSMatrixDescriptor
        matrixDescriptorWithRows:M columns:N_ rowBytes:N_ * sizeof(uint16_t) dataType:MPSDataTypeFloat16];

    MPSMatrix* mat_x = [[MPSMatrix alloc] initWithBuffer:buf_x offset:X.offset descriptor:desc_x];
    MPSMatrix* mat_w = [[MPSMatrix alloc] initWithBuffer:buf_w offset:0 descriptor:desc_w];
    MPSMatrix* mat_y = [[MPSMatrix alloc] initWithBuffer:buf_y offset:Y.offset descriptor:desc_y];

    MPSMatrixMultiplication* mm = ctx_->impl()->mps_matmul(M, N_, K_);
    [mm encodeToCommandBuffer:cb leftMatrix:mat_x rightMatrix:mat_w resultMatrix:mat_y];
}

void DualTernaryLinear::forward(
    const BufferView& X,
    const BufferView& Y,
    std::size_t       M,
    KernelKind        override_kind
) const {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [ctx_->impl()->queue commandBuffer];
        if (override_kind == KernelKind::MpsFp16Ref) {
            encode_mps_fp16((__bridge void*)cb, X, Y, M);
        } else {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode((__bridge void*)enc, X, Y, M, override_kind);
            [enc endEncoding];
        }
        [cb commit];
        [cb waitUntilCompleted];
    }
}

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
) {
    if (layer_ring.empty() || batch_count <= 0) return 0.0;
    const std::size_t ring_n = layer_ring.size();

    auto run_batch = [&]() -> double {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [ctx.impl()->queue commandBuffer];
            if (kind == KernelKind::MpsFp16Ref) {
                for (int b = 0; b < batch_count; ++b) {
                    layer_ring[static_cast<std::size_t>(b) % ring_n]->encode_mps_fp16(
                        (__bridge void*)cb, X, Y, M
                    );
                }
            } else {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (int b = 0; b < batch_count; ++b) {
                    layer_ring[static_cast<std::size_t>(b) % ring_n]->encode(
                        (__bridge void*)enc, X, Y, M, kind
                    );
                }
                [enc endEncoding];
            }
            [cb commit];
            [cb waitUntilCompleted];
            const double elapsed_us = ([cb GPUEndTime] - [cb GPUStartTime]) * 1e6;
            return elapsed_us / static_cast<double>(batch_count);
        }
    };

    for (int i = 0; i < warmup_iters; ++i) (void)run_batch();
    std::vector<double> samples;
    samples.reserve(timed_iters);
    for (int i = 0; i < timed_iters; ++i) samples.push_back(run_batch());
    return median_of(samples);
}

std::size_t DualTernaryLinear::calibrate_crossover(
    std::size_t                            max_m,
    const std::vector<DualTernaryLinear*>* cold_ring
) {
    MetalBuffer X = ctx_->allocate_buffer(max_m * K_ * sizeof(uint16_t));
    MetalBuffer Y = ctx_->allocate_buffer(max_m * N_ * sizeof(uint16_t));
    const KernelKind prefill_k = resolve_prefill_kind(prefill_layout_);
    std::vector<DualTernaryLinear*> single{this};
    const std::vector<DualTernaryLinear*>& ring = (cold_ring && !cold_ring->empty()) ? *cold_ring : single;

    std::size_t best_crossover = max_m + 1;
    for (std::size_t m = 1; m <= max_m; m *= 2) {
        const double t_dec_2b  = benchmark_kernel_batched_us(*ctx_, ring, X.view(), Y.view(), m, KernelKind::Gemv2Bit, 24, 2, 5);
        const double t_dec_cur = (decode_kernel_ == KernelKind::Gemv2Bit)
                                     ? t_dec_2b
                                     : benchmark_kernel_batched_us(*ctx_, ring, X.view(), Y.view(), m, decode_kernel_, 24, 2, 5);
        const double t_dec = std::min(t_dec_2b, t_dec_cur);
        const double t_pre = benchmark_kernel_batched_us(*ctx_, ring, X.view(), Y.view(), m, prefill_k, 24, 2, 5);
        if (t_pre < t_dec) {
            best_crossover = m;
            break;
        }
    }
    m_crossover_ = best_crossover;
    return m_crossover_;
}

} // namespace ternary
