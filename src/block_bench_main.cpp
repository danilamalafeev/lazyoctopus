#include "ternary/transformer_block.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

namespace {

using namespace ternary;

void verify_block_config(
    MetalContext&                 ctx,
    const char*                   label,
    const TransformerBlockConfig& cfg,
    bool                          per_channel,
    PrefillLayout                 prefill_layout,
    bool                          fused_nq,
    std::size_t                   M,
    std::size_t                   pos_offset,
    double                        max_nrmse,
    KernelKind                    decode_kernel = KernelKind::Gemv2Bit
) {
    auto bw = generate_synthetic_block_weights(cfg, 42, per_channel);
    TernaryTransformerBlock block(ctx, cfg, bw, prefill_layout, 16, decode_kernel, LayoutMode::ProductionMinimal);
    auto ws = BlockWorkspace::allocate(ctx, cfg);
    auto X_host = generate_activations_fp16(M, cfg.hidden_size, 1337 + M + pos_offset);
    auto X_buf = ctx.allocate_buffer(X_host.size() * sizeof(uint16_t), X_host.data());
    auto Y_buf = ctx.allocate_buffer(M * cfg.hidden_size * sizeof(uint16_t));

    // Seed KV caches identically with deterministic prior tokens when pos_offset > 0
    std::vector<float> Kc_f32(cfg.max_seq_len * cfg.kv_dim(), 0.0f);
    std::vector<float> Vc_f32(cfg.max_seq_len * cfg.kv_dim(), 0.0f);
    if (pos_offset > 0) {
        auto prior_k = generate_activations_fp16(pos_offset, cfg.kv_dim(), 7001);
        auto prior_v = generate_activations_fp16(pos_offset, cfg.kv_dim(), 7002);
        std::memcpy(ws.k_cache.data(), prior_k.data(), prior_k.size() * sizeof(uint16_t));
        std::memcpy(ws.v_cache.data(), prior_v.data(), prior_v.size() * sizeof(uint16_t));
        for (std::size_t i = 0; i < prior_k.size(); ++i) {
            Kc_f32[i] = fp16_to_float(prior_k[i]);
            Vc_f32[i] = fp16_to_float(prior_v[i]);
        }
    }

    std::vector<float> Y_ref(M * cfg.hidden_size, 0.0f);
    cpu_reference_block_forward(cfg, bw, X_host.data(), Y_ref.data(), Kc_f32.data(), Vc_f32.data(), M, pos_offset);

    block.forward(X_buf.view(), Y_buf.view(), ws, M, pos_offset, fused_nq);

    const uint16_t* Y_gpu = static_cast<const uint16_t*>(Y_buf.data());
    double err_sq = 0.0, ref_sq = 0.0;
    float max_abs = 0.0f;
    for (std::size_t i = 0; i < M * cfg.hidden_size; ++i) {
        const float r = fp16_to_float(float_to_fp16(Y_ref[i]));
        const float g = fp16_to_float(Y_gpu[i]);
        const float d = std::fabs(g - r);
        max_abs = std::max(max_abs, d);
        err_sq += double(d) * double(d);
        ref_sq += double(r) * double(r);
    }
    const double nrmse = (ref_sq > 0.0) ? std::sqrt(err_sq / ref_sq) : 0.0;
    const bool ok = (nrmse < max_nrmse) && std::isfinite(nrmse);
    std::printf("  [VERIFY %-22s] M=%-3zu pos=%-2zu fused=%d max_abs=%.5f nrmse=%.5f %s\n",
                label, M, pos_offset, fused_nq ? 1 : 0, max_abs, nrmse, ok ? "PASS" : "FAIL");
    if (!ok) {
        std::fprintf(stderr, "Block verification FAILED for %s!\n", label);
        std::exit(1);
    }
}

void verify_2layer_fused_residual(
    MetalContext&                 ctx,
    const char*                   label,
    const TransformerBlockConfig& cfg,
    KernelKind                    dec_k,
    std::size_t                   pos_offset,
    double                        max_nrmse
) {
    auto bw0 = generate_synthetic_block_weights(cfg, 101, true);
    auto bw1 = generate_synthetic_block_weights(cfg, 202, true);
    TernaryTransformerBlock b0(ctx, cfg, bw0, PrefillLayout::W4A8Mpp, 16, dec_k, LayoutMode::ProductionMinimal);
    TernaryTransformerBlock b1(ctx, cfg, bw1, PrefillLayout::W4A8Mpp, 16, dec_k, LayoutMode::ProductionMinimal);
    auto ws_ref = BlockWorkspace::allocate(ctx, cfg);
    auto ws_fuz = BlockWorkspace::allocate(ctx, cfg);
    const std::size_t kv_bytes = cfg.max_seq_len * cfg.kv_dim() * sizeof(uint16_t);
    auto k0_ref = ctx.allocate_buffer(kv_bytes), v0_ref = ctx.allocate_buffer(kv_bytes);
    auto k1_ref = ctx.allocate_buffer(kv_bytes), v1_ref = ctx.allocate_buffer(kv_bytes);
    auto k0_fuz = ctx.allocate_buffer(kv_bytes), v0_fuz = ctx.allocate_buffer(kv_bytes);
    auto k1_fuz = ctx.allocate_buffer(kv_bytes), v1_fuz = ctx.allocate_buffer(kv_bytes);
    auto X_host = generate_activations_fp16(1, cfg.hidden_size, 555 + pos_offset);
    auto X_buf  = ctx.allocate_buffer(cfg.hidden_size * sizeof(uint16_t), X_host.data());
    auto Z_tmp  = ctx.allocate_buffer(cfg.hidden_size * sizeof(uint16_t));
    auto Y_ref  = ctx.allocate_buffer(cfg.hidden_size * sizeof(uint16_t));
    auto Y_fuz  = ctx.allocate_buffer(cfg.hidden_size * sizeof(uint16_t));

    if (pos_offset > 0) {
        auto pk0 = generate_activations_fp16(pos_offset, cfg.kv_dim(), 8001);
        auto pv0 = generate_activations_fp16(pos_offset, cfg.kv_dim(), 8002);
        auto pk1 = generate_activations_fp16(pos_offset, cfg.kv_dim(), 8003);
        auto pv1 = generate_activations_fp16(pos_offset, cfg.kv_dim(), 8004);
        std::memcpy(k0_ref.data(), pk0.data(), pk0.size() * sizeof(uint16_t));
        std::memcpy(v0_ref.data(), pv0.data(), pv0.size() * sizeof(uint16_t));
        std::memcpy(k1_ref.data(), pk1.data(), pk1.size() * sizeof(uint16_t));
        std::memcpy(v1_ref.data(), pv1.data(), pv1.size() * sizeof(uint16_t));
        std::memcpy(k0_fuz.data(), pk0.data(), pk0.size() * sizeof(uint16_t));
        std::memcpy(v0_fuz.data(), pv0.data(), pv0.size() * sizeof(uint16_t));
        std::memcpy(k1_fuz.data(), pk1.data(), pk1.size() * sizeof(uint16_t));
        std::memcpy(v1_fuz.data(), pv1.data(), pv1.size() * sizeof(uint16_t));
    }

    // Reference: sequential b0 -> b1 with separate residual adds & per-layer KV caches
    std::swap(ws_ref.k_cache, k0_ref); std::swap(ws_ref.v_cache, v0_ref);
    b0.forward(X_buf.view(), Z_tmp.view(), ws_ref, 1, pos_offset, false);
    std::swap(ws_ref.k_cache, k0_ref); std::swap(ws_ref.v_cache, v0_ref);
    std::swap(ws_ref.k_cache, k1_ref); std::swap(ws_ref.v_cache, v1_ref);
    b1.forward(Z_tmp.view(), Y_ref.view(), ws_ref, 1, pos_offset, false);
    std::swap(ws_ref.k_cache, k1_ref); std::swap(ws_ref.v_cache, v1_ref);

    // Fused: skip_final_residual on b0 + pending_residual into b1
    forward_two_blocks_fused(ctx, b0, b1, X_buf.view(), Y_fuz.view(), ws_fuz,
                             k0_fuz, v0_fuz, k1_fuz, v1_fuz, pos_offset);

    const uint16_t* a = static_cast<const uint16_t*>(Y_ref.data());
    const uint16_t* b = static_cast<const uint16_t*>(Y_fuz.data());
    double err_sq = 0.0, ref_sq = 0.0; float max_abs = 0.0f;
    for (std::size_t i = 0; i < cfg.hidden_size; ++i) {
        const float r = fp16_to_float(a[i]), g = fp16_to_float(b[i]), d = std::fabs(g - r);
        max_abs = std::max(max_abs, d); err_sq += double(d)*double(d); ref_sq += double(r)*double(r);
    }
    const double nrmse = (ref_sq > 0.0) ? std::sqrt(err_sq / ref_sq) : 0.0;
    const bool ok = (nrmse < max_nrmse) && std::isfinite(nrmse);
    std::printf("  [VERIFY %-22s] M=1   pos=%-2zu fused_res=1 max_abs=%.5f nrmse=%.5f %s\n",
                label, pos_offset, max_abs, nrmse, ok ? "PASS" : "FAIL");
    if (!ok) { std::fprintf(stderr, "2-layer fused residual FAILED for %s!\n", label); std::exit(1); }
}

void bench_model_block(
    MetalContext&                 ctx,
    const char*                   name,
    const TransformerBlockConfig& cfg,
    int                           num_layers,
    PrefillLayout                 prefill_layout,
    bool                          per_channel
) {
    auto bw = generate_synthetic_block_weights(cfg, 99, per_channel);
    const std::size_t approx_block_bytes =
        (bw.w_qkv.w_base243.size() + bw.w_o.w_base243.size() +
         bw.w_gate_up.w_base243.size() + bw.w_down.w_base243.size()) * 2;
    const int ring_slots = static_cast<int>(std::clamp<std::size_t>(
        (280ULL * 1024ULL * 1024ULL) / std::max<std::size_t>(1, approx_block_bytes), 4, 16));

    std::vector<std::unique_ptr<TernaryTransformerBlock>> pool;
    std::vector<TernaryTransformerBlock*> ring;
    const KernelKind bench_dec_k = per_channel ? KernelKind::GemvBase243SwarPerCh : KernelKind::Gemv2Bit;
    for (int i = 0; i < ring_slots; ++i) {
        pool.push_back(std::make_unique<TernaryTransformerBlock>(
            ctx, cfg, bw, prefill_layout, 16, bench_dec_k, LayoutMode::ProductionMinimal));
        ring.push_back(pool.back().get());
    }
    const double block_mb = double(ring[0]->allocated_weight_bytes()) / 1e6;
    const double total_gb = (double(ring[0]->allocated_weight_bytes()) * num_layers) / 1e9;
    std::printf("\n=== %s (%d layers, ring=%d) ===\n", name, num_layers, ring_slots);
    std::printf("ProdMinimal: %.2f MB/layer -> %.2f GB total weights\n", block_mb, total_gb);

    auto ws = BlockWorkspace::allocate(ctx, cfg);
    auto X_buf = ctx.allocate_buffer(cfg.max_batch_m * cfg.hidden_size * sizeof(uint16_t));
    auto Y_buf = ctx.allocate_buffer(cfg.max_batch_m * cfg.hidden_size * sizeof(uint16_t));

    for (std::size_t M : {1UL, 2UL, 4UL, 32UL, 64UL, 128UL, 256UL, 512UL}) {
        if (M > cfg.max_batch_m) continue;
        const std::size_t pos_off = (M <= 4) ? 128 : 0;
        const int batch = (M <= 4) ? 24 : (M <= 64 ? 12 : 6);
        const double us_unfused = benchmark_block_ring_us(ctx, ring, X_buf.view(), Y_buf.view(), ws, M, pos_off, batch, 2, 5, false);
        const double full_ms    = (us_unfused * num_layers) / 1e3;
        if (per_channel && M >= 32) {
            const double us_fused = benchmark_block_ring_us(ctx, ring, X_buf.view(), Y_buf.view(), ws, M, pos_off, batch, 2, 5, true);
            const double fused_ms = (us_fused * num_layers) / 1e3;
            std::printf("  M=%-3zu pos=%-3zu | unfused=%7.1f us (%6.2f ms, %6.1f tok/s) | fused_norm_q=%7.1f us (%6.2f ms, %6.1f tok/s)\n",
                        M, pos_off, us_unfused, full_ms, (1000.0 * M) / full_ms, us_fused, fused_ms, (1000.0 * M) / fused_ms);
        } else {
            std::printf("  M=%-3zu pos=%-3zu | layer=%7.1f us | %d-layer=%6.2f ms | est=%6.1f tok/s\n",
                        M, pos_off, us_unfused, num_layers, full_ms, (1000.0 * M) / full_ms);
        }
    }
}

} // namespace

int main() {
    try {
        MetalContext ctx;
        std::printf("=== TernaryTransformerBlock v0.1 Verification & Benchmark ===\n");
        std::printf("Device: %s | Metal 4.1 MPP: %s\n\n",
                    ctx.device_name().c_str(), ctx.has_mpp_tensor_ops() ? "ENABLED" : "fallback");

        // 1. Exact CPU FP32 verification (small shapes, both BitNet ReLU2+SubLN and Llama SwiGLU)
        std::printf("--- Full-Block Verification vs CPU FP32 ---\n");
        TransformerBlockConfig c_bitnet{256, 4, 2, 64, 640, 128, 64, 1e-5f, 500000.0f, FFNActivation::ReLU2, true};
        TransformerBlockConfig c_llama {256, 4, 2, 64, 640, 128, 64, 1e-5f, 500000.0f, FFNActivation::SwiGLU, false};

        const PrefillLayout pl_b160 = ctx.has_mpp_tensor_ops() ? PrefillLayout::Int4Mpp : PrefillLayout::TwoBit;
        verify_block_config(ctx, "BitNet(ReLU2+SubLN)", c_bitnet, false, pl_b160, false, 1,  0, 0.015);
        verify_block_config(ctx, "BitNet(ReLU2+SubLN)", c_bitnet, false, pl_b160, false, 1,  7, 0.015);
        verify_block_config(ctx, "BitNet(ReLU2+SubLN)", c_bitnet, false, pl_b160, false, 17, 0, 0.015);
        verify_block_config(ctx, "Llama(SwiGLU)",       c_llama,  false, pl_b160, false, 1,  0, 0.015);
        verify_block_config(ctx, "Llama(SwiGLU)",       c_llama,  false, pl_b160, false, 17, 3, 0.015);
        if (ctx.has_mpp_tensor_ops()) {
            verify_block_config(ctx, "BitNet-W4A8-Fused", c_bitnet, true, PrefillLayout::W4A8Mpp, true,  32, 0, 0.045);
            verify_block_config(ctx, "BitNet-W8A8-Fused", c_bitnet, true, PrefillLayout::W8A8Mpp, true,  32, 0, 0.045);
            verify_block_config(ctx, "Llama-W8A8-Unfuse", c_llama,  true, PrefillLayout::W8A8Mpp, false, 32, 0, 0.045);
        }
        const PrefillLayout pl_fast = ctx.has_mpp_tensor_ops() ? PrefillLayout::W4A8Mpp : PrefillLayout::TwoBit;
        TransformerBlockConfig c_bitnet_hd128{640, 5, 1, 128, 1280, 128, 64, 1e-5f, 500000.0f, FFNActivation::ReLU2, true};
        verify_block_config(ctx, "BitNet-S3-Base243", c_bitnet_hd128, true, pl_fast, false, 1, 0, 0.015, KernelKind::GemvBase243SwarPerCh);
        verify_block_config(ctx, "BitNet-S3-Base243", c_bitnet_hd128, true, pl_fast, false, 1, 7, 0.015, KernelKind::GemvBase243SwarPerCh);
        verify_block_config(ctx, "BitNet-S3-2Bit",    c_bitnet_hd128, true, pl_fast, false, 1, 0, 0.015, KernelKind::Gemv2BitPerCh);
        verify_block_config(ctx, "BitNet-S3-2Bit",    c_bitnet_hd128, true, pl_fast, false, 1, 7, 0.015, KernelKind::Gemv2BitPerCh);
        verify_2layer_fused_residual(ctx, "2L-FusedRes-B243", c_bitnet_hd128, KernelKind::GemvBase243SwarPerCh, 7, 0.005);
        verify_2layer_fused_residual(ctx, "2L-FusedRes-2Bit", c_bitnet_hd128, KernelKind::Gemv2BitPerCh, 7, 0.005);
        std::printf("All block verification checks PASSED.\n");

        // 2. Cold-DRAM full-layer benchmarks for BitNet-2B-4T (30L) and Llama-3-8B ternary (32L)
        bench_model_block(ctx, "BitNet-b1.58-2B-4T (W4A8 perch)", TransformerBlockConfig::bitnet_2b_4t(2048, 512), 30, pl_fast, true);
        if (ctx.has_mpp_tensor_ops()) {
            bench_model_block(ctx, "Llama-3-8B Ternary (W8A8 perch)", TransformerBlockConfig::llama3_8b_ternary(2048, 512), 32, PrefillLayout::W8A8Mpp, true);
        }
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "Fatal error: %s\n", ex.what());
        return 1;
    }
}
