#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "ternary/transformer_block.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ternary;

#pragma pack(push, 1)
struct LoctHeader {
    char     magic[8];
    uint32_t version;
    uint32_t num_layers;
    uint32_t hidden_size;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t intermediate_size;
    uint32_t vocab_size;
    uint32_t ffn_act;
    uint32_t has_subln;
    uint32_t tie_word_embeddings;
    float    rms_norm_eps;
    float    rope_theta;
    uint32_t bos_token_id;
    uint32_t eos_token_id;
};
#pragma pack(pop)
static_assert(sizeof(LoctHeader) == 68, "LoctHeader must be 68 bytes");

PackedWeights read_proj(std::ifstream& ifs, float scale_mul = 1.0f) {
    uint32_t N = 0, K = 0;
    ifs.read(reinterpret_cast<char*>(&N), 4);
    ifs.read(reinterpret_cast<char*>(&K), 4);
    if (!ifs) throw std::runtime_error("Truncated projection header in .loct");
    std::vector<int8_t> trits(static_cast<std::size_t>(N) * K);
    std::vector<uint16_t> scales_row(N);
    ifs.read(reinterpret_cast<char*>(trits.data()), trits.size());
    ifs.read(reinterpret_cast<char*>(scales_row.data()), N * sizeof(uint16_t));
    if (!ifs) throw std::runtime_error("Truncated projection payload in .loct");

    const std::size_t nb = align_up(K, kScaleBlockSize) / kScaleBlockSize;
    std::vector<uint16_t> scales_blk(static_cast<std::size_t>(N) * nb);
    for (uint32_t n = 0; n < N; ++n) {
        const uint16_t s = (scale_mul == 1.0f) ? scales_row[n] : float_to_fp16(fp16_to_float(scales_row[n]) * scale_mul);
        for (std::size_t b = 0; b < nb; ++b) scales_blk[static_cast<std::size_t>(n) * nb + b] = s;
    }
    return pack_all_layouts(trits.data(), scales_blk.data(), N, K);
}

#pragma pack(push, 1)
struct LoctV2Ext {
    uint32_t has_qk_norm;
    uint32_t group_size;
    uint32_t has_weight_bias;
    uint32_t quant_embed;
    float    attn_mscale;
};
#pragma pack(pop)

G128ProjData read_g128_proj(std::ifstream& ifs) {
    uint32_t N = 0, K = 0;
    ifs.read(reinterpret_cast<char*>(&N), 4);
    ifs.read(reinterpret_cast<char*>(&K), 4);
    if (!ifs || (K & 127u) != 0u) throw std::runtime_error("Invalid g128 projection header in .loct v2");
    G128ProjData p;
    p.N = N; p.K = K;
    p.w_2bit_swar.resize(static_cast<std::size_t>(N) * (K / 16));
    p.scales.resize(static_cast<std::size_t>(N) * (K / 128));
    ifs.read(reinterpret_cast<char*>(p.w_2bit_swar.data()), p.w_2bit_swar.size() * sizeof(uint32_t));
    ifs.read(reinterpret_cast<char*>(p.scales.data()), p.scales.size() * sizeof(uint16_t));
    if (!ifs) throw std::runtime_error("Truncated g128 projection payload in .loct v2");
    return p;
}

std::vector<uint32_t> parse_ids(const std::string& csv) {
    std::vector<uint32_t> out;
    std::stringstream ss(csv);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(static_cast<uint32_t>(std::stoul(tok)));
    }
    return out;
}

uint32_t sample_top_p(const float* logits, uint32_t V, float temp, float top_p, float res_scale, std::mt19937& rng) {
    float max_l = -1e30f;
    for (uint32_t i = 0; i < V; ++i) max_l = std::max(max_l, logits[i]);
    // Undo residual scaling (0.125x for BitNet-2B, 1.0x otherwise) so temperature matches true logits!
    const float inv_t = (1.0f / res_scale) / temp;
    struct Cand { uint32_t id; float p; };
    std::vector<Cand> cands;
    cands.reserve(256);
    float sum = 0.0f;
    for (uint32_t i = 0; i < V; ++i) {
        const float z = (logits[i] - max_l) * inv_t;
        if (z > -18.0f) {
            const float p = std::exp(z);
            cands.push_back({i, p});
            sum += p;
        }
    }
    if (cands.empty()) return 0u;
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.p > b.p; });
    const float target = std::clamp(top_p, 0.01f, 1.0f) * sum;
    float cum = 0.0f;
    std::size_t keep = cands.size();
    for (std::size_t i = 0; i < cands.size(); ++i) {
        cum += cands[i].p;
        if (cum >= target) { keep = i + 1; break; }
    }
    std::uniform_real_distribution<float> dist(0.0f, cum);
    const float r = dist(rng);
    float acc = 0.0f;
    for (std::size_t i = 0; i < keep; ++i) {
        acc += cands[i].p;
        if (acc >= r) return cands[i].id;
    }
    return cands[keep - 1].id;
}

struct CachedLlmPsos {
    void* embed = nullptr;
    void* embed_g128 = nullptr;
    void* rmsnorm = nullptr;
    void* fused_add_rmsnorm = nullptr;
    void* fused_add_rmsnorm_m1 = nullptr;
    void* lm_q4 = nullptr;
    void* lm_q4_argmax = nullptr;
    void* lm_q4_argmax_nosx = nullptr;
    void* lm_q8 = nullptr;
    void* lm_f16 = nullptr;
    void* lm_g128 = nullptr;
    void* lm_g128_argmax = nullptr;
    void* argmax_f32 = nullptr;
    void* argmax_reduce = nullptr;
};

id<MTLCommandBuffer> enqueue_step(
    MetalContext&                                                ctx,
    const CachedLlmPsos&                                         psos,
    const TransformerBlockConfig&                                cfg,
    const std::vector<std::unique_ptr<TernaryTransformerBlock>>& layers,
    std::vector<MetalBuffer>&                                    k_caches,
    std::vector<MetalBuffer>&                                    v_caches,
    BlockWorkspace&                                              shared_ws,
    const MetalBuffer&                                           embed_buf,
    const MetalBuffer&                                           embed_scale_buf,
    const MetalBuffer&                                           lm_f16_buf,
    const MetalBuffer&                                           lm_q8_buf,
    const MetalBuffer&                                           lm_scale_buf,
    const MetalBuffer&                                           final_norm_buf,
    MetalBuffer&                                                 tok_in_buf,
    NSUInteger                                                   tok_in_off,
    MetalBuffer&                                                 h_a,
    MetalBuffer&                                                 h_b,
    MetalBuffer&                                                 norm_last,
    MetalBuffer&                                                 logits_buf,
    MetalBuffer&                                                 tg_vals_buf,
    MetalBuffer&                                                 tg_idxs_buf,
    MetalBuffer&                                                 tok_out_buf,
    NSUInteger                                                   tok_out_off,
    std::size_t                                                  M,
    std::size_t                                                  pos_offset,
    uint32_t                                                     vocab_size,
    int                                                          lm_mode_id, // 0=fp16, 1=q8, 2=q4
    float                                                        temp
) {
    @autoreleasepool {
        id<MTLCommandQueue>          q   = (__bridge id<MTLCommandQueue>)ctx.get_command_queue();
        id<MTLCommandBuffer>         cb  = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        const uint32_t D = static_cast<uint32_t>(cfg.hidden_size);
        struct alignas(16) EmbedP { uint32_t M, D, V, pad; } ep{static_cast<uint32_t>(M), D, vocab_size, 0u};
        if (lm_mode_id == 3) {
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)psos.embed_g128];
            [enc setBuffer:(__bridge id<MTLBuffer>)tok_in_buf.view().mtl_buffer offset:tok_in_off atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)embed_buf.view().mtl_buffer offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)embed_scale_buf.view().mtl_buffer offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)h_a.view().mtl_buffer offset:0 atIndex:3];
            [enc setBytes:&ep length:sizeof(ep) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(((D / 16u) + 127u) / 128u, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)psos.embed];
            [enc setBuffer:(__bridge id<MTLBuffer>)tok_in_buf.view().mtl_buffer offset:tok_in_off atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)embed_buf.view().mtl_buffer offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)h_a.view().mtl_buffer offset:0 atIndex:2];
            [enc setBytes:&ep length:sizeof(ep) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((D + 255) / 256, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        BufferView cur = h_a.view();
        const bool fuse_layers = (M == 1 && (D & 3u) == 0u);
        const BufferView pending_res = shared_ws.proj_out.view();
        for (std::size_t l = 0; l < layers.size(); ++l) {
            std::swap(shared_ws.k_cache, k_caches[l]);
            std::swap(shared_ws.v_cache, v_caches[l]);
            layers[l]->encode((__bridge void*)enc, cur, cur, shared_ws, M, pos_offset, true,
                              KernelKind::AutoRoute, KernelKind::AutoRoute,
                              fuse_layers, (fuse_layers && l > 0) ? &pending_res : nullptr);
            std::swap(shared_ws.k_cache, k_caches[l]);
            std::swap(shared_ws.v_cache, v_caches[l]);
        }

        const std::size_t last_off = (M - 1) * cfg.hidden_size * sizeof(uint16_t);
        struct alignas(16) NormP { uint32_t M, D; float eps; uint32_t pad; } np{1u, D, cfg.rms_norm_eps, 0u};
        const bool use_fused_q4_argmax = (lm_mode_id == 2 && temp <= 0.0f && (D & 31u) == 0u);
        const bool use_fused_g128_nosx = (lm_mode_id == 3 && temp <= 0.0f && fuse_layers && (D & 127u) == 0u && D <= 32768);
        if (use_fused_g128_nosx) {
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx.get_pipeline("fused_add_rmsnorm_m1_g128")];
            [enc setBuffer:(__bridge id<MTLBuffer>)cur.mtl_buffer offset:cur.offset + last_off atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)pending_res.mtl_buffer offset:pending_res.offset atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)final_norm_buf.view().mtl_buffer offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)norm_last.view().mtl_buffer offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)shared_ws.aux_buf.view().mtl_buffer offset:0 atIndex:4];
            [enc setBytes:&np length:sizeof(np) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (fuse_layers && use_fused_q4_argmax) {
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)psos.fused_add_rmsnorm_m1];
            [enc setBuffer:(__bridge id<MTLBuffer>)cur.mtl_buffer offset:cur.offset + last_off atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)pending_res.mtl_buffer offset:pending_res.offset atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)final_norm_buf.view().mtl_buffer offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)norm_last.view().mtl_buffer offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)shared_ws.aux_buf.view().mtl_buffer offset:0 atIndex:4];
            [enc setBytes:&np length:sizeof(np) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (fuse_layers) {
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)psos.fused_add_rmsnorm];
            [enc setBuffer:(__bridge id<MTLBuffer>)cur.mtl_buffer offset:cur.offset + last_off atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)pending_res.mtl_buffer offset:pending_res.offset atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)final_norm_buf.view().mtl_buffer offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)norm_last.view().mtl_buffer offset:0 atIndex:3];
            [enc setBytes:&np length:sizeof(np) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)psos.rmsnorm];
            [enc setBuffer:(__bridge id<MTLBuffer>)cur.mtl_buffer offset:cur.offset + last_off atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)final_norm_buf.view().mtl_buffer offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)norm_last.view().mtl_buffer offset:0 atIndex:2];
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        (void)h_b;

        const uint32_t vp[2] = {vocab_size, D};
        const bool use_fused_g128_argmax = (lm_mode_id == 3 && temp <= 0.0f);
        if (use_fused_g128_nosx) {
            const uint32_t num_tgs = (vocab_size + 7u) / 8u;
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx.get_pipeline("lm_head_gemv_2bit_g128_argmax_nosx")];
            [enc setBuffer:(__bridge id<MTLBuffer>)norm_last.view().mtl_buffer offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)lm_q8_buf.view().mtl_buffer offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)lm_scale_buf.view().mtl_buffer offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)shared_ws.aux_buf.view().mtl_buffer offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)tg_vals_buf.view().mtl_buffer offset:0 atIndex:4];
            [enc setBuffer:(__bridge id<MTLBuffer>)tg_idxs_buf.view().mtl_buffer offset:0 atIndex:5];
            [enc setBytes:vp length:sizeof(vp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)psos.argmax_reduce];
            [enc setBuffer:(__bridge id<MTLBuffer>)tg_vals_buf.view().mtl_buffer offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)tg_idxs_buf.view().mtl_buffer offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)tok_out_buf.view().mtl_buffer offset:tok_out_off atIndex:2];
            [enc setBytes:&num_tgs length:sizeof(num_tgs) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (use_fused_g128_argmax) {
            const uint32_t num_tgs = (vocab_size + 15u) / 16u;
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)psos.lm_g128_argmax];
            [enc setBuffer:(__bridge id<MTLBuffer>)norm_last.view().mtl_buffer offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)lm_q8_buf.view().mtl_buffer offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)lm_scale_buf.view().mtl_buffer offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)tg_vals_buf.view().mtl_buffer offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)tg_idxs_buf.view().mtl_buffer offset:0 atIndex:4];
            [enc setBytes:vp length:sizeof(vp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)psos.argmax_reduce];
            [enc setBuffer:(__bridge id<MTLBuffer>)tg_vals_buf.view().mtl_buffer offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)tg_idxs_buf.view().mtl_buffer offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)tok_out_buf.view().mtl_buffer offset:tok_out_off atIndex:2];
            [enc setBytes:&num_tgs length:sizeof(num_tgs) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (lm_mode_id == 3) {
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)psos.lm_g128];
            [enc setBuffer:(__bridge id<MTLBuffer>)norm_last.view().mtl_buffer offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)lm_q8_buf.view().mtl_buffer offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)lm_scale_buf.view().mtl_buffer offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)logits_buf.view().mtl_buffer offset:0 atIndex:3];
            [enc setBytes:vp length:sizeof(vp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((vocab_size + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (fuse_layers && use_fused_q4_argmax) {
            const uint32_t num_tgs = (vocab_size + 15u) / 16u;
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)psos.lm_q4_argmax_nosx];
            [enc setBuffer:(__bridge id<MTLBuffer>)norm_last.view().mtl_buffer offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)lm_q8_buf.view().mtl_buffer offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)lm_scale_buf.view().mtl_buffer offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)shared_ws.aux_buf.view().mtl_buffer offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)tg_vals_buf.view().mtl_buffer offset:0 atIndex:4];
            [enc setBuffer:(__bridge id<MTLBuffer>)tg_idxs_buf.view().mtl_buffer offset:0 atIndex:5];
            [enc setBytes:vp length:sizeof(vp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)psos.argmax_reduce];
            [enc setBuffer:(__bridge id<MTLBuffer>)tg_vals_buf.view().mtl_buffer offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)tg_idxs_buf.view().mtl_buffer offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)tok_out_buf.view().mtl_buffer offset:tok_out_off atIndex:2];
            [enc setBytes:&num_tgs length:sizeof(num_tgs) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (use_fused_q4_argmax) {
            const uint32_t num_tgs = (vocab_size + 15u) / 16u;
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)psos.lm_q4_argmax];
            [enc setBuffer:(__bridge id<MTLBuffer>)norm_last.view().mtl_buffer offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)lm_q8_buf.view().mtl_buffer offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)lm_scale_buf.view().mtl_buffer offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)tg_vals_buf.view().mtl_buffer offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)tg_idxs_buf.view().mtl_buffer offset:0 atIndex:4];
            [enc setBytes:vp length:sizeof(vp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)psos.argmax_reduce];
            [enc setBuffer:(__bridge id<MTLBuffer>)tg_vals_buf.view().mtl_buffer offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)tg_idxs_buf.view().mtl_buffer offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)tok_out_buf.view().mtl_buffer offset:tok_out_off atIndex:2];
            [enc setBytes:&num_tgs length:sizeof(num_tgs) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (lm_mode_id == 2) {
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)psos.lm_q4];
            [enc setBuffer:(__bridge id<MTLBuffer>)norm_last.view().mtl_buffer offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)lm_q8_buf.view().mtl_buffer offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)lm_scale_buf.view().mtl_buffer offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)logits_buf.view().mtl_buffer offset:0 atIndex:3];
            [enc setBytes:vp length:sizeof(vp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((vocab_size + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (lm_mode_id == 1) {
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)psos.lm_q8];
            [enc setBuffer:(__bridge id<MTLBuffer>)norm_last.view().mtl_buffer offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)lm_q8_buf.view().mtl_buffer offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)lm_scale_buf.view().mtl_buffer offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)logits_buf.view().mtl_buffer offset:0 atIndex:3];
            [enc setBytes:vp length:sizeof(vp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((vocab_size + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)psos.lm_f16];
            [enc setBuffer:(__bridge id<MTLBuffer>)norm_last.view().mtl_buffer offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)lm_f16_buf.view().mtl_buffer offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)logits_buf.view().mtl_buffer offset:0 atIndex:2];
            [enc setBytes:vp length:sizeof(vp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((vocab_size + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        if (temp <= 0.0f && !use_fused_q4_argmax && !use_fused_g128_argmax) {
            const uint32_t V = vocab_size;
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)psos.argmax_f32];
            [enc setBuffer:(__bridge id<MTLBuffer>)logits_buf.view().mtl_buffer offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)tok_out_buf.view().mtl_buffer offset:tok_out_off atIndex:1];
            [enc setBytes:&V length:sizeof(V) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        return cb;
    }
}

uint32_t run_step(
    MetalContext&                                                ctx,
    const CachedLlmPsos&                                         psos,
    const TransformerBlockConfig&                                cfg,
    const std::vector<std::unique_ptr<TernaryTransformerBlock>>& layers,
    std::vector<MetalBuffer>&                                    k_caches,
    std::vector<MetalBuffer>&                                    v_caches,
    BlockWorkspace&                                              shared_ws,
    const MetalBuffer&                                           embed_buf,
    const MetalBuffer&                                           embed_scale_buf,
    const MetalBuffer&                                           lm_f16_buf,
    const MetalBuffer&                                           lm_q8_buf,
    const MetalBuffer&                                           lm_scale_buf,
    const MetalBuffer&                                           final_norm_buf,
    MetalBuffer&                                                 tok_ids_buf,
    MetalBuffer&                                                 h_a,
    MetalBuffer&                                                 h_b,
    MetalBuffer&                                                 norm_last,
    MetalBuffer&                                                 logits_buf,
    MetalBuffer&                                                 tg_vals_buf,
    MetalBuffer&                                                 tg_idxs_buf,
    MetalBuffer&                                                 out_tok_buf,
    std::size_t                                                  M,
    std::size_t                                                  pos_offset,
    uint32_t                                                     vocab_size,
    int                                                          lm_mode_id,
    float                                                        temp,
    float                                                        top_p,
    float                                                        res_scale,
    std::mt19937&                                                rng,
    double&                                                      gpu_ms_out
) {
    id<MTLCommandBuffer> cb = enqueue_step(
        ctx, psos, cfg, layers, k_caches, v_caches, shared_ws,
        embed_buf, embed_scale_buf, lm_f16_buf, lm_q8_buf, lm_scale_buf, final_norm_buf,
        tok_ids_buf, 0, h_a, h_b, norm_last, logits_buf, tg_vals_buf, tg_idxs_buf,
        out_tok_buf, 0, M, pos_offset, vocab_size, lm_mode_id, temp);
    [cb waitUntilCompleted];
    gpu_ms_out = ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
    if (temp <= 0.0f) {
        return *static_cast<const uint32_t*>(out_tok_buf.data());
    }
    return sample_top_p(static_cast<const float*>(logits_buf.data()), vocab_size, temp, top_p, res_scale, rng);
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string model_path  = "models/bitnet-2b-4t.loct";
        std::string prompt_csv  = "128000,791,6864,315,9822,374";
        std::string lm_mode     = "q8";
        std::string decode_mode = "base243";
        int         max_new     = 64;
        std::size_t max_seq     = 1024;
        float       temp        = 0.0f;
        float       top_p       = 0.9f;
        uint32_t    seed        = 42;
        bool        profile     = false;
        bool        use_icb     = false;
        int         async_depth = 4;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--model" && i + 1 < argc) model_path = argv[++i];
            else if (a == "--prompt-ids" && i + 1 < argc) prompt_csv = argv[++i];
            else if (a == "--max-new" && i + 1 < argc) max_new = std::atoi(argv[++i]);
            else if (a == "--max-seq" && i + 1 < argc) max_seq = std::stoul(argv[++i]);
            else if (a == "--lm-head" && i + 1 < argc) lm_mode = argv[++i];
            else if (a == "--decode-mode" && i + 1 < argc) decode_mode = argv[++i];
            else if (a == "--temp" && i + 1 < argc) temp = std::stof(argv[++i]);
            else if (a == "--top-p" && i + 1 < argc) top_p = std::stof(argv[++i]);
            else if (a == "--seed" && i + 1 < argc) seed = static_cast<uint32_t>(std::stoul(argv[++i]));
            else if (a == "--profile") profile = true;
            else if (a == "--icb") use_icb = true;
            else if (a == "--no-icb") use_icb = false;
            else if (a == "--async-depth" && i + 1 < argc) async_depth = std::max(1, std::atoi(argv[++i]));
        }

        const int lm_mode_id = (lm_mode == "q4") ? 2 : (lm_mode == "q8" ? 1 : 0);
        const KernelKind dec_k = (decode_mode == "base243_blk") ? KernelKind::GemvBase243Lut
                               : (decode_mode == "2bit_blk")    ? KernelKind::Gemv2Bit
                               : (decode_mode == "2bit")        ? KernelKind::Gemv2BitPerCh
                                                                : KernelKind::GemvBase243SwarPerCh;

        std::ifstream ifs(model_path, std::ios::binary);
        if (!ifs) throw std::runtime_error("Cannot open model: " + model_path);
        LoctHeader hdr{};
        ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        if (std::memcmp(hdr.magic, "LOCT0001", 8) != 0) throw std::runtime_error("Bad .loct magic");

        auto prompt = parse_ids(prompt_csv);
        if (prompt.empty()) throw std::runtime_error("Empty prompt");

        TransformerBlockConfig cfg;
        cfg.hidden_size       = hdr.hidden_size;
        cfg.num_heads         = hdr.num_heads;
        cfg.num_kv_heads      = hdr.num_kv_heads;
        cfg.head_dim          = hdr.head_dim;
        cfg.intermediate_size = hdr.intermediate_size;
        cfg.max_seq_len       = max_seq;
        cfg.max_batch_m       = std::max<std::size_t>(64, prompt.size());
        cfg.ffn_act           = hdr.ffn_act ? FFNActivation::ReLU2 : FFNActivation::SwiGLU;
        cfg.has_subln         = hdr.has_subln != 0;
        const float res_scale = (cfg.has_subln && cfg.ffn_act == FFNActivation::ReLU2) ? 0.125f : 1.0f;
        cfg.rms_norm_eps      = hdr.rms_norm_eps * res_scale * res_scale;
        cfg.rope_theta        = hdr.rope_theta;

        const bool is_v2 = (hdr.version == 2);
        LoctV2Ext v2{};
        std::vector<float> rope_inv_freq;
        if (is_v2) {
            ifs.read(reinterpret_cast<char*>(&v2), sizeof(v2));
            rope_inv_freq.resize(cfg.head_dim / 2);
            ifs.read(reinterpret_cast<char*>(rope_inv_freq.data()), rope_inv_freq.size() * sizeof(float));
            if (!ifs) throw std::runtime_error("Truncated .loct v2 extension header");
            cfg.has_qk_norm = (v2.has_qk_norm != 0);
            cfg.attn_mscale = v2.attn_mscale;
        }
        const int eff_lm_mode = (is_v2 && v2.quant_embed) ? 3 : lm_mode_id;

        MetalContext ctx;
        const auto t_load0 = std::chrono::steady_clock::now();
        const std::size_t V = hdr.vocab_size, D = hdr.hidden_size;
        std::vector<uint16_t> emb_host, fn_host(D), lm_host;
        MetalBuffer embed_buf, embed_scale_buf, final_norm_buf, lm_f16_buf, lm_q8_buf, lm_scale_buf;
        if (is_v2 && v2.quant_embed) {
            G128ProjData emb_g = read_g128_proj(ifs);
            ifs.read(reinterpret_cast<char*>(fn_host.data()), fn_host.size() * sizeof(uint16_t));
            final_norm_buf = ctx.allocate_buffer(fn_host.size() * sizeof(uint16_t), fn_host.data());
            if (hdr.tie_word_embeddings == 0) {
                embed_buf       = ctx.allocate_buffer(emb_g.w_2bit_swar.size() * sizeof(uint32_t), emb_g.w_2bit_swar.data());
                embed_scale_buf = ctx.allocate_buffer(emb_g.scales.size() * sizeof(uint16_t), emb_g.scales.data());
                G128ProjData lm_g = read_g128_proj(ifs);
                lm_q8_buf       = ctx.allocate_buffer(lm_g.w_2bit_swar.size() * sizeof(uint32_t), lm_g.w_2bit_swar.data());
                lm_scale_buf    = ctx.allocate_buffer(lm_g.scales.size() * sizeof(uint16_t), lm_g.scales.data());
            } else {
                lm_q8_buf    = ctx.allocate_buffer(emb_g.w_2bit_swar.size() * sizeof(uint32_t), emb_g.w_2bit_swar.data());
                lm_scale_buf = ctx.allocate_buffer(emb_g.scales.size() * sizeof(uint16_t), emb_g.scales.data());
            }
            lm_mode = "g128";
        } else {
            emb_host.resize(V * D);
            ifs.read(reinterpret_cast<char*>(emb_host.data()), emb_host.size() * sizeof(uint16_t));
            for (auto& v : emb_host) v = float_to_fp16(fp16_to_float(v) * res_scale);
            ifs.read(reinterpret_cast<char*>(fn_host.data()), fn_host.size() * sizeof(uint16_t));
            embed_buf      = ctx.allocate_buffer(emb_host.size() * sizeof(uint16_t), emb_host.data());
            final_norm_buf = ctx.allocate_buffer(fn_host.size() * sizeof(uint16_t), fn_host.data());

            const uint16_t* lm_src_ptr = emb_host.data();
            if (hdr.tie_word_embeddings == 0) {
                lm_host.resize(V * D);
                ifs.read(reinterpret_cast<char*>(lm_host.data()), lm_host.size() * sizeof(uint16_t));
                if (!ifs) throw std::runtime_error("Truncated untied lm_head in .loct");
                lm_src_ptr = lm_host.data();
                if (eff_lm_mode == 0) {
                    lm_f16_buf = ctx.allocate_buffer(lm_host.size() * sizeof(uint16_t), lm_host.data());
                }
            }
            if (eff_lm_mode == 1) {
                std::vector<int8_t>   q8(V * D);
                std::vector<uint16_t> q8_s(V);
                for (std::size_t v = 0; v < V; ++v) {
                    float amax = 0.0f;
                    const uint16_t* row = lm_src_ptr + v * D;
                    for (std::size_t d = 0; d < D; ++d) amax = std::max(amax, std::fabs(fp16_to_float(row[d])));
                    const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
                    const uint16_t sch = float_to_fp16(sc);
                    q8_s[v] = sch;
                    const float inv = (fp16_to_float(sch) > 0.0f) ? (1.0f / fp16_to_float(sch)) : 0.0f;
                    int8_t* dst = q8.data() + v * D;
                    for (std::size_t d = 0; d < D; ++d) {
                        dst[d] = static_cast<int8_t>(std::clamp(std::lrint(fp16_to_float(row[d]) * inv), -127L, 127L));
                    }
                }
                lm_q8_buf    = ctx.allocate_buffer(q8.size(), q8.data());
                lm_scale_buf = ctx.allocate_buffer(q8_s.size() * sizeof(uint16_t), q8_s.data());
            } else if (eff_lm_mode == 2) {
                std::vector<uint8_t>  q4(V * (D / 2));
                std::vector<uint16_t> q4_s(V);
                for (std::size_t v = 0; v < V; ++v) {
                    float amax = 0.0f;
                    const uint16_t* row = lm_src_ptr + v * D;
                    for (std::size_t d = 0; d < D; ++d) amax = std::max(amax, std::fabs(fp16_to_float(row[d])));
                    const float sc = (amax > 0.0f) ? (amax / 7.0f) : 0.0f;
                    const uint16_t sch = float_to_fp16(sc);
                    q4_s[v] = sch;
                    const float inv = (fp16_to_float(sch) > 0.0f) ? (1.0f / fp16_to_float(sch)) : 0.0f;
                    uint8_t* dst = q4.data() + v * (D / 2);
                    for (std::size_t d = 0; d < D; d += 8) {
                        for (std::size_t c = 0; c < 4; ++c) {
                            const uint8_t lo = static_cast<uint8_t>(std::clamp(std::lrint(fp16_to_float(row[d + c]) * inv), -7L, 7L) + 8L);
                            const uint8_t hi = static_cast<uint8_t>(std::clamp(std::lrint(fp16_to_float(row[d + 4 + c]) * inv), -7L, 7L) + 8L);
                            dst[d / 2 + c] = static_cast<uint8_t>(lo | (hi << 4));
                        }
                    }
                }
                lm_q8_buf    = ctx.allocate_buffer(q4.size(), q4.data());
                lm_scale_buf = ctx.allocate_buffer(q4_s.size() * sizeof(uint16_t), q4_s.data());
            }
        }
        const MetalBuffer& lm_f16_ref = (hdr.tie_word_embeddings == 0 && eff_lm_mode == 0) ? lm_f16_buf : embed_buf;

        const PrefillLayout pl = ctx.has_mpp_tensor_ops() ? PrefillLayout::W4A8Mpp : PrefillLayout::TwoBit;
        std::vector<std::unique_ptr<TernaryTransformerBlock>> layers;
        std::vector<MetalBuffer> k_caches, v_caches;
        layers.reserve(hdr.num_layers);
        k_caches.reserve(hdr.num_layers);
        v_caches.reserve(hdr.num_layers);
        std::size_t total_layer_bytes = 0;
        for (uint32_t l = 0; l < hdr.num_layers; ++l) {
            if (is_v2) {
                G128BlockWeights gw;
                gw.attn_norm.resize(D); gw.ffn_norm.resize(D);
                gw.q_norm.resize(cfg.head_dim); gw.k_norm.resize(cfg.head_dim);
                ifs.read(reinterpret_cast<char*>(gw.attn_norm.data()), D * sizeof(uint16_t));
                ifs.read(reinterpret_cast<char*>(gw.ffn_norm.data()), D * sizeof(uint16_t));
                ifs.read(reinterpret_cast<char*>(gw.q_norm.data()), cfg.head_dim * sizeof(uint16_t));
                ifs.read(reinterpret_cast<char*>(gw.k_norm.data()), cfg.head_dim * sizeof(uint16_t));
                gw.rope_inv_freq = rope_inv_freq;
                gw.w_qkv = read_g128_proj(ifs);
                gw.w_o = read_g128_proj(ifs);
                gw.w_gate_up = read_g128_proj(ifs);
                gw.w_down = read_g128_proj(ifs);
                layers.push_back(std::make_unique<TernaryTransformerBlock>(ctx, cfg, gw, 8));
            } else {
                BlockWeights bw;
                bw.attn_norm.resize(D);
                bw.ffn_norm.resize(D);
                ifs.read(reinterpret_cast<char*>(bw.attn_norm.data()), D * sizeof(uint16_t));
                ifs.read(reinterpret_cast<char*>(bw.ffn_norm.data()), D * sizeof(uint16_t));
                if (cfg.has_subln) {
                    bw.attn_sub_norm.resize(cfg.q_dim());
                    bw.ffn_sub_norm.resize(cfg.intermediate_size);
                    ifs.read(reinterpret_cast<char*>(bw.attn_sub_norm.data()), cfg.q_dim() * sizeof(uint16_t));
                    ifs.read(reinterpret_cast<char*>(bw.ffn_sub_norm.data()), cfg.intermediate_size * sizeof(uint16_t));
                }
                bw.w_qkv     = read_proj(ifs, 1.0f);
                bw.w_o       = read_proj(ifs, res_scale);
                bw.w_gate_up = read_proj(ifs, 1.0f);
                bw.w_down    = read_proj(ifs, res_scale);
                layers.push_back(std::make_unique<TernaryTransformerBlock>(
                    ctx, cfg, bw, pl, 16, dec_k, LayoutMode::ProductionMinimal));
            }
            total_layer_bytes += layers.back()->allocated_weight_bytes();
            k_caches.push_back(ctx.allocate_buffer(cfg.max_seq_len * cfg.kv_dim() * sizeof(uint16_t)));
            v_caches.push_back(ctx.allocate_buffer(cfg.max_seq_len * cfg.kv_dim() * sizeof(uint16_t)));
        }
        BlockWorkspace shared_ws = BlockWorkspace::allocate(ctx, cfg);
        auto tok_ids_buf = ctx.allocate_buffer(cfg.max_batch_m * sizeof(uint32_t));
        auto h_a         = ctx.allocate_buffer(cfg.max_batch_m * D * sizeof(uint16_t));
        auto h_b         = ctx.allocate_buffer(cfg.max_batch_m * D * sizeof(uint16_t));
        auto norm_last   = ctx.allocate_buffer(D * sizeof(uint16_t));
        auto logits_buf  = ctx.allocate_buffer(V * sizeof(float));
        const std::size_t lm_tgs = (V + 7) / 8;
        auto tg_vals_buf = ctx.allocate_buffer(lm_tgs * sizeof(float));
        auto tg_idxs_buf = ctx.allocate_buffer(lm_tgs * sizeof(uint32_t));
        auto out_tok_buf = ctx.allocate_buffer(sizeof(uint32_t));
        CachedLlmPsos psos{
            ctx.get_pipeline("embed_lookup_f16"),
            ctx.get_pipeline("embed_lookup_2bit_g128"),
            ctx.get_pipeline("rmsnorm_f16"),
            ctx.get_pipeline("fused_add_rmsnorm_f16"),
            ctx.get_pipeline("fused_add_rmsnorm_m1"),
            ctx.get_pipeline("lm_head_gemv_q4"),
            ctx.get_pipeline("lm_head_gemv_q4_argmax"),
            ctx.get_pipeline("lm_head_gemv_q4_argmax_nosx"),
            ctx.get_pipeline("lm_head_gemv_q8"),
            ctx.get_pipeline("lm_head_gemv_f16"),
            ctx.get_pipeline("lm_head_gemv_2bit_g128"),
            ctx.get_pipeline("lm_head_gemv_2bit_g128_argmax"),
            ctx.get_pipeline("argmax_f32"),
            ctx.get_pipeline("argmax_reduce_f32"),
        };
        const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
        const std::size_t lm_bytes = (eff_lm_mode == 3) ? (lm_q8_buf.size_bytes() + lm_scale_buf.size_bytes())
                                   : (eff_lm_mode > 0 ? lm_q8_buf.size_bytes() : lm_f16_ref.size_bytes());
        std::fprintf(stderr, "Loaded %u layers (%.2f GB weights + %.2f GB %s lm_head) in %.2f s | decode=%s\n",
                     hdr.num_layers, total_layer_bytes / 1e9, lm_bytes / 1e9,
                     lm_mode.c_str(), load_s, is_v2 ? "2bit_g128" : decode_mode.c_str());

        const MetalBuffer& embed_w_ref = (eff_lm_mode == 3 && hdr.tie_word_embeddings != 0) ? lm_q8_buf : embed_buf;
        const MetalBuffer& embed_s_ref = (eff_lm_mode == 3 && hdr.tie_word_embeddings != 0) ? lm_scale_buf : embed_scale_buf;

        std::mt19937 rng(seed);
        std::memcpy(tok_ids_buf.data(), prompt.data(), prompt.size() * sizeof(uint32_t));
        double ttft_ms = 0.0;
        uint32_t next_tok = run_step(ctx, psos, cfg, layers, k_caches, v_caches, shared_ws, embed_w_ref, embed_s_ref, lm_f16_ref, lm_q8_buf, lm_scale_buf,
                                     final_norm_buf, tok_ids_buf, h_a, h_b, norm_last, logits_buf, tg_vals_buf, tg_idxs_buf, out_tok_buf,
                                     prompt.size(), 0, hdr.vocab_size, eff_lm_mode, temp, top_p, res_scale, rng, ttft_ms);
        std::vector<uint32_t> generated{next_tok};

        const bool icb_eligible = use_icb && temp <= 0.0f && (eff_lm_mode == 2 || eff_lm_mode == 3) &&
                                  (D & 3u) == 0u && (is_v2 || dec_k == KernelKind::GemvBase243SwarPerCh || dec_k == KernelKind::Gemv2BitPerCh);
        MetalBuffer state_buf, params_arena;
        id<MTLIndirectCommandBuffer> icb = nil;
        IcbCmdRecorder rec;
        if (icb_eligible) {
            state_buf    = ctx.allocate_buffer(4 * sizeof(uint32_t));
            params_arena = ctx.allocate_buffer(512ULL * 1024ULL);
            MTLIndirectCommandBufferDescriptor* idesc = [[MTLIndirectCommandBufferDescriptor alloc] init];
            idesc.commandTypes             = MTLIndirectCommandTypeConcurrentDispatch;
            idesc.inheritPipelineState     = NO;
            idesc.inheritBuffers           = NO;
            idesc.maxKernelBufferBindCount = 12;
            const NSUInteger max_cmds = layers.size() * 10 + 16;
            id<MTLDevice> dev = ((__bridge id<MTLBuffer>)state_buf.view().mtl_buffer).device;
            icb = [dev newIndirectCommandBufferWithDescriptor:idesc maxCommandCount:max_cmds options:0];
            rec.icb        = (__bridge void*)icb;
            rec.params_buf = params_arena.view().mtl_buffer;
            rec.params_ptr = static_cast<uint8_t*>(params_arena.data());
            rec.params_cap = params_arena.size_bytes();
            rec.cmd_cap    = static_cast<uint32_t>(max_cmds);

            const BufferView st_v = state_buf.view();
            struct alignas(16) EmbedP { uint32_t M, D, V, pad; } ep{1u, static_cast<uint32_t>(D), hdr.vocab_size, 0u};
            const BufferView pv_ep = rec.push_params(&ep, sizeof(ep));
            if (eff_lm_mode == 3) {
                const BufferView eb[5] = {st_v, embed_w_ref.view(), embed_s_ref.view(), h_a.view(), pv_ep};
                rec.dispatch(psos.embed_g128, eb, 5, static_cast<uint32_t>(((D / 16u) + 127u) / 128u), 1, 128, 1);
            } else {
                const BufferView eb[4] = {st_v, embed_w_ref.view(), h_a.view(), pv_ep};
                rec.dispatch(psos.embed, eb, 4, static_cast<uint32_t>((D + 255u) / 256u), 1, 256, 1);
            }
            for (std::size_t l = 0; l < layers.size(); ++l) {
                std::swap(shared_ws.k_cache, k_caches[l]);
                std::swap(shared_ws.v_cache, v_caches[l]);
                layers[l]->record_decode_icb(rec, h_a.view(), shared_ws, st_v, l > 0);
                std::swap(shared_ws.k_cache, k_caches[l]);
                std::swap(shared_ws.v_cache, v_caches[l]);
            }
            struct alignas(16) NormP { uint32_t M, D; float eps; uint32_t pad; } np{1u, static_cast<uint32_t>(D), cfg.rms_norm_eps, 0u};
            const BufferView pv_np = rec.push_params(&np, sizeof(np));
            const uint32_t vp[2] = {hdr.vocab_size, static_cast<uint32_t>(D)};
            const BufferView pv_vp = rec.push_params(vp, sizeof(vp));
            const uint32_t ntgs = (hdr.vocab_size + 15u) / 16u;
            const BufferView pv_nt = rec.push_params(&ntgs, sizeof(ntgs));
            if (eff_lm_mode == 2) {
                const BufferView nb[6] = {h_a.view(), shared_ws.proj_out.view(), final_norm_buf.view(), norm_last.view(), shared_ws.aux_buf.view(), pv_np};
                rec.dispatch(psos.fused_add_rmsnorm_m1, nb, 6, 1, 1, 128, 1);
                const BufferView lb[7] = {norm_last.view(), lm_q8_buf.view(), lm_scale_buf.view(), shared_ws.aux_buf.view(), tg_vals_buf.view(), tg_idxs_buf.view(), pv_vp};
                rec.dispatch(psos.lm_q4_argmax_nosx, lb, 7, ntgs, 1, 128, 1);
            } else {
                const BufferView nb[5] = {h_a.view(), shared_ws.proj_out.view(), final_norm_buf.view(), norm_last.view(), pv_np};
                rec.dispatch(psos.fused_add_rmsnorm, nb, 5, 1, 1, 128, 1);
                const BufferView lb[6] = {norm_last.view(), lm_q8_buf.view(), lm_scale_buf.view(), tg_vals_buf.view(), tg_idxs_buf.view(), pv_vp};
                rec.dispatch(psos.lm_g128_argmax, lb, 6, ntgs, 1, 128, 1);
            }
            const BufferView ab[4] = {tg_vals_buf.view(), tg_idxs_buf.view(), st_v, pv_nt};
            rec.dispatch(ctx.get_pipeline("argmax_reduce_icb_f32"), ab, 4, 1, 1, 256, 1);
        }

        double decode_ms_sum = 0.0;
        double decode_wall_ms_sum = 0.0;
        int decode_steps = 0;
        std::size_t pos = prompt.size();
        id<MTLCommandQueue> q_icb = (__bridge id<MTLCommandQueue>)ctx.get_command_queue();
        if (icb_eligible) {
            uint32_t* st_ptr = static_cast<uint32_t*>(state_buf.data());
            st_ptr[0] = next_tok;
            st_ptr[1] = static_cast<uint32_t>(pos);
        }
        if (temp <= 0.0f && !icb_eligible && async_depth >= 2 && next_tok != hdr.eos_token_id && max_new > 1) {
            auto tok_ring = ctx.allocate_buffer(std::max<std::size_t>(16, std::size_t(max_new + 8)) * sizeof(uint32_t));
            uint32_t* rp = static_cast<uint32_t*>(tok_ring.data());
            rp[0] = next_tok;
            struct InflightCb { id<MTLCommandBuffer> cb; int step; };
            std::vector<InflightCb> inflight;
            inflight.reserve(async_depth + 2);
            std::size_t head = 0;
            bool hit_eos = false;
            const auto wall_t0 = std::chrono::steady_clock::now();
            auto wall_t1 = wall_t0;
            for (int step = 1; step < max_new && pos < cfg.max_seq_len && !hit_eos; ++step) {
                id<MTLCommandBuffer> cb = enqueue_step(
                    ctx, psos, cfg, layers, k_caches, v_caches, shared_ws,
                    embed_w_ref, embed_s_ref, lm_f16_ref, lm_q8_buf, lm_scale_buf, final_norm_buf,
                    tok_ring, NSUInteger(step - 1) * sizeof(uint32_t),
                    h_a, h_b, norm_last, logits_buf, tg_vals_buf, tg_idxs_buf,
                    tok_ring, NSUInteger(step) * sizeof(uint32_t),
                    1, pos, hdr.vocab_size, eff_lm_mode, temp);
                inflight.push_back({cb, step});
                ++pos;
                if (int(inflight.size() - head) >= async_depth) {
                    InflightCb done = inflight[head++];
                    [done.cb waitUntilCompleted];
                    const uint32_t tok = rp[done.step];
                    decode_ms_sum += ([done.cb GPUEndTime] - [done.cb GPUStartTime]) * 1e3;
                    ++decode_steps;
                    generated.push_back(tok);
                    wall_t1 = std::chrono::steady_clock::now();
                    if (tok == hdr.eos_token_id) hit_eos = true;
                }
            }
            while (head < inflight.size()) {
                InflightCb done = inflight[head++];
                [done.cb waitUntilCompleted];
                if (!hit_eos) {
                    const uint32_t tok = rp[done.step];
                    decode_ms_sum += ([done.cb GPUEndTime] - [done.cb GPUStartTime]) * 1e3;
                    ++decode_steps;
                    generated.push_back(tok);
                    wall_t1 = std::chrono::steady_clock::now();
                    if (tok == hdr.eos_token_id) hit_eos = true;
                }
            }
            decode_wall_ms_sum = std::chrono::duration<double, std::milli>(wall_t1 - wall_t0).count();
        } else {
            for (int step = 1; step < max_new && pos < cfg.max_seq_len; ++step) {
                if (next_tok == hdr.eos_token_id) break;
                double dt_ms = 0.0;
                const auto tw0 = std::chrono::steady_clock::now();
                if (icb_eligible) {
                    @autoreleasepool {
                        id<MTLCommandBuffer> cb = [q_icb commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        for (void* r : rec.resources) {
                            [enc useResource:(__bridge id<MTLBuffer>)r usage:MTLResourceUsageRead | MTLResourceUsageWrite];
                        }
                        [enc executeCommandsInBuffer:icb withRange:NSMakeRange(0, rec.cmd_idx)];
                        [enc endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        dt_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
                    }
                    next_tok = static_cast<const uint32_t*>(state_buf.data())[0];
                } else {
                    *static_cast<uint32_t*>(tok_ids_buf.data()) = next_tok;
                    next_tok = run_step(ctx, psos, cfg, layers, k_caches, v_caches, shared_ws, embed_w_ref, embed_s_ref, lm_f16_ref, lm_q8_buf, lm_scale_buf,
                                        final_norm_buf, tok_ids_buf, h_a, h_b, norm_last, logits_buf, tg_vals_buf, tg_idxs_buf, out_tok_buf,
                                        1, pos, hdr.vocab_size, eff_lm_mode, temp, top_p, res_scale, rng, dt_ms);
                }
                decode_wall_ms_sum += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
                decode_ms_sum += dt_ms;
                ++decode_steps;
                ++pos;
                generated.push_back(next_tok);
            }
        }

        const double tps = (decode_steps > 0) ? (1000.0 * decode_steps / decode_ms_sum) : 0.0;
        const double wall_tps = (decode_steps > 0) ? (1000.0 * decode_steps / decode_wall_ms_sum) : 0.0;
        std::fprintf(stderr, "TTFT (%zu prompt tok): %.2f ms | Decode (%d tok): %.2f ms/tok GPU (%.1f tok/s) | %.2f ms/tok wall (%.1f tok/s)\n",
                     prompt.size(), ttft_ms, decode_steps,
                     decode_steps > 0 ? decode_ms_sum / decode_steps : 0.0, tps,
                     decode_steps > 0 ? decode_wall_ms_sum / decode_steps : 0.0, wall_tps);
        if (profile) {
            id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)ctx.get_command_queue();
            auto time_cb = [&](auto&& fn) -> double {
                double sum_us = 0.0;
                for (int r = 0; r < 10; ++r) {
                    @autoreleasepool {
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        fn(enc);
                        [enc endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        if (r >= 2) sum_us += ([cb GPUEndTime] - [cb GPUStartTime]) * 1e6;
                    }
                }
                return sum_us / 8.0;
            };
            const uint32_t vp[2] = {hdr.vocab_size, static_cast<uint32_t>(D)};
            const uint32_t V = hdr.vocab_size;
            const double us_blocks = time_cb([&](id<MTLComputeCommandEncoder> enc) {
                BufferView cur = h_a.view();
                const BufferView pr = shared_ws.proj_out.view();
                for (std::size_t l = 0; l < layers.size(); ++l) {
                    std::swap(shared_ws.k_cache, k_caches[l]);
                    std::swap(shared_ws.v_cache, v_caches[l]);
                    layers[l]->encode((__bridge void*)enc, cur, cur, shared_ws, 1, pos, true,
                                      KernelKind::AutoRoute, KernelKind::AutoRoute,
                                      true, (l > 0) ? &pr : nullptr);
                    std::swap(shared_ws.k_cache, k_caches[l]);
                    std::swap(shared_ws.v_cache, v_caches[l]);
                }
            });
            const double us_norm_only = time_cb([&](id<MTLComputeCommandEncoder> enc) {
                const uint32_t D_u = static_cast<uint32_t>(D);
                struct alignas(16) NormP { uint32_t M, D; float eps; uint32_t pad; } np{1u, D_u, cfg.rms_norm_eps, 0u};
                id<MTLComputePipelineState> npso = (__bridge id<MTLComputePipelineState>)ctx.get_pipeline("rmsnorm_f16");
                for (int l = 0; l < 60; ++l) {
                    [enc setComputePipelineState:npso];
                    [enc setBuffer:(__bridge id<MTLBuffer>)h_a.view().mtl_buffer offset:0 atIndex:0];
                    [enc setBuffer:(__bridge id<MTLBuffer>)final_norm_buf.view().mtl_buffer offset:0 atIndex:1];
                    [enc setBuffer:(__bridge id<MTLBuffer>)norm_last.view().mtl_buffer offset:0 atIndex:2];
                    [enc setBytes:&np length:sizeof(np) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            });
            const double us_lm = time_cb([&](id<MTLComputeCommandEncoder> enc) {
                if (eff_lm_mode == 3) {
                    const uint32_t ntgs = (V + 15u) / 16u;
                    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)psos.lm_g128_argmax];
                    [enc setBuffer:(__bridge id<MTLBuffer>)norm_last.view().mtl_buffer offset:0 atIndex:0];
                    [enc setBuffer:(__bridge id<MTLBuffer>)lm_q8_buf.view().mtl_buffer offset:0 atIndex:1];
                    [enc setBuffer:(__bridge id<MTLBuffer>)lm_scale_buf.view().mtl_buffer offset:0 atIndex:2];
                    [enc setBuffer:(__bridge id<MTLBuffer>)tg_vals_buf.view().mtl_buffer offset:0 atIndex:3];
                    [enc setBuffer:(__bridge id<MTLBuffer>)tg_idxs_buf.view().mtl_buffer offset:0 atIndex:4];
                    [enc setBytes:vp length:sizeof(vp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(ntgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)psos.argmax_reduce];
                    [enc setBuffer:(__bridge id<MTLBuffer>)tg_vals_buf.view().mtl_buffer offset:0 atIndex:0];
                    [enc setBuffer:(__bridge id<MTLBuffer>)tg_idxs_buf.view().mtl_buffer offset:0 atIndex:1];
                    [enc setBuffer:(__bridge id<MTLBuffer>)out_tok_buf.view().mtl_buffer offset:0 atIndex:2];
                    [enc setBytes:&ntgs length:sizeof(ntgs) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else if (eff_lm_mode == 2) {
                    const uint32_t ntgs = (V + 15u) / 16u;
                    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)psos.lm_q4_argmax_nosx];
                    [enc setBuffer:(__bridge id<MTLBuffer>)norm_last.view().mtl_buffer offset:0 atIndex:0];
                    [enc setBuffer:(__bridge id<MTLBuffer>)lm_q8_buf.view().mtl_buffer offset:0 atIndex:1];
                    [enc setBuffer:(__bridge id<MTLBuffer>)lm_scale_buf.view().mtl_buffer offset:0 atIndex:2];
                    [enc setBuffer:(__bridge id<MTLBuffer>)shared_ws.aux_buf.view().mtl_buffer offset:0 atIndex:3];
                    [enc setBuffer:(__bridge id<MTLBuffer>)tg_vals_buf.view().mtl_buffer offset:0 atIndex:4];
                    [enc setBuffer:(__bridge id<MTLBuffer>)tg_idxs_buf.view().mtl_buffer offset:0 atIndex:5];
                    [enc setBytes:vp length:sizeof(vp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(ntgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)psos.argmax_reduce];
                    [enc setBuffer:(__bridge id<MTLBuffer>)tg_vals_buf.view().mtl_buffer offset:0 atIndex:0];
                    [enc setBuffer:(__bridge id<MTLBuffer>)tg_idxs_buf.view().mtl_buffer offset:0 atIndex:1];
                    [enc setBuffer:(__bridge id<MTLBuffer>)out_tok_buf.view().mtl_buffer offset:0 atIndex:2];
                    [enc setBytes:&ntgs length:sizeof(ntgs) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    const char* ln = (lm_mode_id == 1) ? "lm_head_gemv_q8" : "lm_head_gemv_f16";
                    id<MTLComputePipelineState> lm_pso = (__bridge id<MTLComputePipelineState>)ctx.get_pipeline(ln);
                    [enc setComputePipelineState:lm_pso];
                    [enc setBuffer:(__bridge id<MTLBuffer>)norm_last.view().mtl_buffer offset:0 atIndex:0];
                    if (lm_mode_id > 0) {
                        [enc setBuffer:(__bridge id<MTLBuffer>)lm_q8_buf.view().mtl_buffer offset:0 atIndex:1];
                        [enc setBuffer:(__bridge id<MTLBuffer>)lm_scale_buf.view().mtl_buffer offset:0 atIndex:2];
                        [enc setBuffer:(__bridge id<MTLBuffer>)logits_buf.view().mtl_buffer offset:0 atIndex:3];
                        [enc setBytes:vp length:sizeof(vp) atIndex:4];
                    } else {
                        [enc setBuffer:(__bridge id<MTLBuffer>)lm_f16_ref.view().mtl_buffer offset:0 atIndex:1];
                        [enc setBuffer:(__bridge id<MTLBuffer>)logits_buf.view().mtl_buffer offset:0 atIndex:2];
                        [enc setBytes:vp length:sizeof(vp) atIndex:3];
                    }
                    [enc dispatchThreadgroups:MTLSizeMake((V + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            });
            const double us_arg = time_cb([&](id<MTLComputeCommandEncoder> enc) {
                id<MTLComputePipelineState> arg_pso = (__bridge id<MTLComputePipelineState>)ctx.get_pipeline("argmax_f32");
                [enc setComputePipelineState:arg_pso];
                [enc setBuffer:(__bridge id<MTLBuffer>)logits_buf.view().mtl_buffer offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)out_tok_buf.view().mtl_buffer offset:0 atIndex:1];
                [enc setBytes:&V length:sizeof(V) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            });
            const bool fused_lm = (eff_lm_mode == 2 || eff_lm_mode == 3);
            const double real_sum = fused_lm ? (us_blocks + us_lm) : (us_blocks + us_lm + us_arg);
            std::fprintf(stderr, "PROFILE (avg 8 runs, M=1, pos=%zu): %zuxBlocks=%.1f us (%.1f us/L) | 60xrmsnorm=%.1f us | lm_head(%s)=%.1f us | argmax=%.1f us%s | sum=%.1f us\n",
                         pos, layers.size(), us_blocks, us_blocks / layers.size(), us_norm_only, lm_mode.c_str(), us_lm, us_arg,
                         fused_lm ? " (fused into lm_head)" : "", real_sum);
        }
        for (std::size_t i = 0; i < generated.size(); ++i) {
            std::printf("%s%u", i ? "," : "", generated[i]);
        }
        std::printf("\n");
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "Fatal error: %s\n", ex.what());
        return 1;
    }
}
