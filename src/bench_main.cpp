#include "ternary/dual_linear.hpp"
#include "ternary/packer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

bool verify_kernel(
    ternary::MetalContext&           ctx,
    ternary::DualTernaryLinear&      layer,
    const ternary::SyntheticWeights& sw,
    ternary::KernelKind              kind,
    std::size_t                      M,
    bool                             quiet = false
) {
    const std::size_t N = sw.N;
    const std::size_t K = sw.K;
    auto X_host = ternary::generate_activations_fp16(M, K, 1337 + M);
    std::vector<float> Y_ref(M * N, 0.0f);
    ternary::cpu_reference_forward(
        X_host.data(), sw.trits.data(), sw.scales_fp16.data(), Y_ref.data(), M, N, K
    );

    auto X_buf = ctx.allocate_buffer(X_host.size() * sizeof(uint16_t), X_host.data());
    auto Y_buf = ctx.allocate_buffer(M * N * sizeof(uint16_t));
    layer.forward(X_buf.view(), Y_buf.view(), M, kind);

    const uint16_t* Y_gpu = static_cast<const uint16_t*>(Y_buf.data());
    float max_abs_err = 0.0f;
    float max_rel_err = 0.0f;
    for (std::size_t i = 0; i < M * N; ++i) {
        const float ref_fp16 = ternary::fp16_to_float(ternary::float_to_fp16(Y_ref[i]));
        const float got      = ternary::fp16_to_float(Y_gpu[i]);
        const float abs_err  = std::fabs(got - ref_fp16);
        const float denom    = std::max(std::fabs(ref_fp16), 1e-2f);
        max_abs_err = std::max(max_abs_err, abs_err);
        max_rel_err = std::max(max_rel_err, abs_err / denom);
    }

    const bool ok = (max_abs_err < 3.0e-2f);
    if (!quiet || !ok) {
        std::printf("  [VERIFY %-22s] [%4zux%-5zu, M=%-4zu] max_abs=%.5f max_rel=%.5f %s\n",
                    ternary::kernel_kind_name(kind), N, K, M, max_abs_err, max_rel_err,
                    ok ? "PASS" : "FAIL");
    }
    if (!ok) {
        std::fprintf(stderr, "Verification FAILED for %s!\n", ternary::kernel_kind_name(kind));
        std::exit(1);
    }
    return ok;
}

void run_verification(ternary::MetalContext& ctx) {
    using namespace ternary;
    std::printf("--- Kernel Verification vs CPU FP32 Reference ---\n");
    std::vector<KernelKind> all_kernels = {
        KernelKind::Gemv2Bit,
        KernelKind::GemvBase243Mul,
        KernelKind::GemvBase243Lut,
        KernelKind::GemvBase243Tmac,
        KernelKind::Gemm2BitTiled,
        KernelKind::GemmInt8Tiled,
        KernelKind::GemmFp16Ref,
        KernelKind::MpsFp16Ref
    };
    if (ctx.has_mpp_tensor_ops()) {
        all_kernels.push_back(KernelKind::GemmInt4Mpp);
        all_kernels.push_back(KernelKind::GemmInt8Mpp);
    }

    const std::pair<std::size_t, std::size_t> shapes[] = {
        {1005, 1000}, {1024, 1000}, {1024, 1024}, {4096, 14336}
    };
    int passed = 0;
    for (auto [N, K] : shapes) {
        auto sw     = generate_synthetic_weights(N, K, 42);
        auto packed = pack_all_layouts(sw.trits.data(), sw.scales_fp16.data(), N, K);
        DualTernaryLinear layer(ctx, packed);
        layer.init_fp16_reference(sw.trits.data(), sw.scales_fp16.data());
        const std::vector<std::size_t> ms = (N == 4096) ? std::vector<std::size_t>{1, 4}
                                                        : std::vector<std::size_t>{1, 8, 17, 65};
        for (std::size_t M : ms) {
            for (KernelKind k : all_kernels) {
                verify_kernel(ctx, layer, sw, k, M, (N != 4096 && M > 1));
                ++passed;
            }
        }
    }
    std::printf("All %d verification checks PASSED.\n\n", passed);
}

void run_perch_verification(ternary::MetalContext& ctx) {
    using namespace ternary;
    if (!ctx.has_mpp_tensor_ops()) return;
    std::printf("--- Per-Channel MPP Verification (1 scale/row, BitNet b1.58 mode) ---\n");
    const std::pair<std::size_t, std::size_t> shapes[] = {
        {1005, 1000}, {1024, 1000}, {1024, 1024}, {2560, 6912}, {4096, 14336}
    };
    const KernelKind pch_kernels[] = {
        KernelKind::GemvBase243SwarPerCh,
        KernelKind::Gemv2BitPerCh,
        KernelKind::GemmInt4MppPerCh,
        KernelKind::GemmW4A8MppPerCh,
        KernelKind::GemmW8A8MppPerCh
    };
    int passed = 0;
    for (auto [N, K] : shapes) {
        auto sw = generate_synthetic_weights(N, K, 77);
        // Force uniform per-row scale across all k-blocks so CPU FP32 ref matches 1-scale/row contract
        for (std::size_t n = 0; n < N; ++n) {
            const uint16_t s0 = sw.scales_fp16[n * sw.num_k_blocks];
            for (std::size_t b = 1; b < sw.num_k_blocks; ++b) {
                sw.scales_fp16[n * sw.num_k_blocks + b] = s0;
            }
        }
        auto packed = pack_all_layouts(sw.trits.data(), sw.scales_fp16.data(), N, K);
        DualTernaryLinear layer(ctx, packed);
        const std::vector<std::size_t> ms = (N >= 2560) ? std::vector<std::size_t>{1, 4}
                                                        : std::vector<std::size_t>{1, 2, 4, 8, 9, 17, 65};
        for (std::size_t M : ms) {
            auto X_host = generate_activations_fp16(M, K, 2026 + M);
            std::vector<float> Y_ref(M * N, 0.0f);
            cpu_reference_forward(X_host.data(), sw.trits.data(), sw.scales_fp16.data(), Y_ref.data(), M, N, K);
            auto X_buf = ctx.allocate_buffer(X_host.size() * sizeof(uint16_t), X_host.data());
            auto Y_buf = ctx.allocate_buffer(M * N * sizeof(uint16_t));
            double ref_sq = 0.0;
            for (float v : Y_ref) ref_sq += static_cast<double>(v) * static_cast<double>(v);
            const double ref_rms = std::sqrt(ref_sq / static_cast<double>(Y_ref.size()));
            for (KernelKind k : pch_kernels) {
                layer.forward(X_buf.view(), Y_buf.view(), M, k);
                const uint16_t* Y_gpu = static_cast<const uint16_t*>(Y_buf.data());
                float max_abs = 0.0f;
                double err_sq = 0.0;
                for (std::size_t i = 0; i < M * N; ++i) {
                    const float r = fp16_to_float(float_to_fp16(Y_ref[i]));
                    const float g = fp16_to_float(Y_gpu[i]);
                    const float d = std::fabs(g - r);
                    max_abs = std::max(max_abs, d);
                    err_sq += static_cast<double>(d) * static_cast<double>(d);
                }
                const double nrmse = (ref_rms > 0.0) ? (std::sqrt(err_sq / static_cast<double>(Y_ref.size())) / ref_rms) : 0.0;
                const bool is_exact = (k == KernelKind::GemmInt4MppPerCh ||
                                       k == KernelKind::GemvBase243SwarPerCh ||
                                       k == KernelKind::Gemv2BitPerCh);
                const bool ok = is_exact ? (max_abs < 3.0e-2f) : (nrmse < 0.01);
                std::printf("  [VERIFY %-22s] [%4zux%-5zu, M=%-3zu] max_abs=%.5f nrmse=%.5f %s\n",
                            kernel_kind_name(k), N, K, M, max_abs, nrmse, ok ? "PASS" : "FAIL");
                if (!ok) {
                    std::fprintf(stderr, "Per-channel verification FAILED for %s!\n", kernel_kind_name(k));
                    std::exit(1);
                }
                ++passed;
            }
        }
    }
    std::printf("All %d per-channel verification checks PASSED.\n\n", passed);
}

void run_full_sweep(ternary::MetalContext& ctx, double bw_ceiling_gbps) {
    using namespace ternary;
    std::ofstream csv("results.csv");
    if (!csv) {
        throw std::runtime_error("Cannot open results.csv for writing");
    }
    csv << "shape,N,K,M,kernel,latency_us,eff_gbps,tflops,speedup_vs_2bit,bw_ceiling_gbps,m_crossover\n";

    const std::pair<std::size_t, std::size_t> shapes[] = {
        {4096, 14336},
        {14336, 4096},
        {5120, 17408},
    };
    const std::vector<std::size_t> ms = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024};
    std::vector<KernelKind> bench_kernels = {
        KernelKind::Gemv2Bit,
        KernelKind::GemvBase243Mul,
        KernelKind::GemvBase243Lut,
        KernelKind::GemvBase243Tmac,
        KernelKind::Gemm2BitTiled,
        KernelKind::GemmInt8Tiled,
        KernelKind::GemmFp16Ref,
        KernelKind::MpsFp16Ref,
    };
    if (ctx.has_mpp_tensor_ops()) {
        bench_kernels.push_back(KernelKind::GemmInt4Mpp);
        bench_kernels.push_back(KernelKind::GemmInt8Mpp);
        bench_kernels.push_back(KernelKind::GemmInt4MppPerCh);
        bench_kernels.push_back(KernelKind::GemmW4A8MppPerCh);
        bench_kernels.push_back(KernelKind::GemmW8A8MppPerCh);
    }
    bench_kernels.push_back(KernelKind::AutoRoute);

    const PrefillLayout auto_prefill =
        ctx.has_mpp_tensor_ops() ? PrefillLayout::Int4Mpp : PrefillLayout::TwoBit;

    for (auto [N, K] : shapes) {
        const std::string shape_str = std::to_string(N) + "x" + std::to_string(K);
        std::printf("\n=== Cold-DRAM Ring Sweep [%s] ===\n", shape_str.c_str());

        auto sw     = generate_synthetic_weights(N, K, 99);
        auto packed = pack_all_layouts(sw.trits.data(), sw.scales_fp16.data(), N, K);

        // Build cold-DRAM ring >= 256 MB based on Base-243 footprint
        const std::size_t b243_bytes = std::max<std::size_t>(1, packed.w_base243.size());
        const int ring_slots = static_cast<int>(std::clamp<std::size_t>(
            (280ULL * 1024ULL * 1024ULL) / b243_bytes, 4, 24));
        std::vector<std::unique_ptr<DualTernaryLinear>> pool;
        std::vector<DualTernaryLinear*> ring;
        pool.reserve(ring_slots);
        ring.reserve(ring_slots);
        for (int i = 0; i < ring_slots; ++i) {
            pool.push_back(std::make_unique<DualTernaryLinear>(ctx, packed, auto_prefill, 16, KernelKind::GemvBase243Lut));
            pool.back()->init_fp16_reference(sw.trits.data(), sw.scales_fp16.data());
            ring.push_back(pool.back().get());
        }

        const std::size_t m_cross = ring[0]->calibrate_crossover(64, &ring);
        for (auto* l : ring) l->set_m_crossover(m_cross);
        DualTernaryLinear prod_probe(ctx, packed, auto_prefill, m_cross, KernelKind::GemvBase243Lut, LayoutMode::ProductionMinimal);
        const double prod_bpw = (8.0 * static_cast<double>(prod_probe.allocated_weight_bytes())) / static_cast<double>(N * K);
        std::printf("Ring slots: %d | Calibrated cold-DRAM M* = %zu | ProdMinimal footprint: %.2f MB (%.2f bpw)\n",
                    ring_slots, m_cross, static_cast<double>(prod_probe.allocated_weight_bytes()) / 1e6, prod_bpw);

        auto X_buf = ctx.allocate_buffer(1024 * K * sizeof(uint16_t));
        auto Y_buf = ctx.allocate_buffer(1024 * N * sizeof(uint16_t));

        for (std::size_t M : ms) {
            const int batch = (M <= 16) ? 32 : (M <= 128 ? 16 : 6);
            const int warm  = 2;
            const int timed = (M <= 64) ? 7 : 5;
            double base_us = 0.0;
            for (KernelKind k : bench_kernels) {
                const double us = benchmark_kernel_batched_us(
                    ctx, ring, X_buf.view(), Y_buf.view(), M, k, batch, warm, timed);
                if (k == KernelKind::Gemv2Bit) base_us = us;
                const std::size_t w_bytes = ring[0]->active_weight_bytes(k, M);
                const std::size_t xy_bytes = M * (K + N) * sizeof(uint16_t);
                const double gbps   = (static_cast<double>(w_bytes + xy_bytes) / 1e9) / (us * 1e-6);
                const double tflops = (2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K) / 1e12) / (us * 1e-6);
                const double sp     = (base_us > 0.0) ? (base_us / us) : 1.0;

                if (k == KernelKind::Gemv2Bit || k == KernelKind::GemvBase243Lut ||
                    k == KernelKind::Gemm2BitTiled || k == KernelKind::GemmInt4Mpp ||
                    k == KernelKind::GemmW4A8MppPerCh || k == KernelKind::GemmW8A8MppPerCh ||
                    k == KernelKind::MpsFp16Ref || k == KernelKind::AutoRoute) {
                    std::printf("  M=%-4zu | %-22s | %8.2f us | %6.1f GB/s | %6.2f TF/s | %4.2fx\n",
                                M, kernel_kind_name(k), us, gbps, tflops, sp);
                }
                csv << shape_str << "," << N << "," << K << "," << M << ","
                    << kernel_kind_name(k) << "," << us << "," << gbps << ","
                    << tflops << "," << sp << "," << bw_ceiling_gbps << ","
                    << m_cross << "\n";
            }
        }
    }
    std::printf("\nExported results.csv\n");
}

} // namespace

int main(int argc, char** argv) {
    try {
        bool verify_only = false;
        for (int i = 1; i < argc; ++i) {
            if (std::string(argv[i]) == "--verify-only") verify_only = true;
        }
        ternary::MetalContext ctx;
        std::printf("=== DualTernaryLinear Full Suite ===\n");
        std::printf("Device           : %s\n", ctx.device_name().c_str());
        std::printf("Shader Pipeline  : %s\n",
                    ctx.using_offline_metallib() ? "Offline (.metallib)" : "Runtime compiled (-O3)");
        std::printf("Metal 4.1 MPP    : %s\n",
                    ctx.has_mpp_tensor_ops() ? "ENABLED (mpp::tensor_ops::matmul2d)" : "unavailable (Metal 3.1 fallback)");
        const double bw_1g = verify_only ? 0.0 : ctx.measure_bandwidth_ceiling_gbps(1024ULL * 1024ULL * 1024ULL, 3, 10);
        if (!verify_only) {
            std::printf("DRAM Read Ceiling: %.2f GB/s (1024 MB)\n\n", bw_1g);
        }

        run_verification(ctx);
        run_perch_verification(ctx);
        if (!verify_only) {
            run_full_sweep(ctx, bw_1g);
        }
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "Fatal error: %s\n", ex.what());
        return 1;
    }
}
