#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "ternary/transformer_block.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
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

std::vector<uint32_t> parse_ids(const std::string& csv) {
    std::vector<uint32_t> out;
    std::stringstream ss(csv);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(static_cast<uint32_t>(std::stoul(tok)));
    }
    return out;
}

uint32_t run_step(
    MetalContext&                                         ctx,
    const TransformerBlockConfig&                         cfg,
    const std::vector<std::unique_ptr<TernaryTransformerBlock>>& layers,
    std::vector<BlockWorkspace>&                          kv_ws,
    BlockWorkspace&                                       scratch_ws,
    const MetalBuffer&                                    embed_buf,
    const MetalBuffer&                                    final_norm_buf,
    MetalBuffer&                                          tok_ids_buf,
    MetalBuffer&                                          h_a,
    MetalBuffer&                                          h_b,
    MetalBuffer&                                          norm_last,
    MetalBuffer&                                          logits_buf,
    MetalBuffer&                                          out_tok_buf,
    std::size_t                                           M,
    std::size_t                                           pos_offset,
    uint32_t                                              vocab_size,
    double&                                               gpu_ms_out
) {
    @autoreleasepool {
        id<MTLCommandQueue>          q   = (__bridge id<MTLCommandQueue>)ctx.get_command_queue();
        id<MTLCommandBuffer>         cb  = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        const uint32_t D = static_cast<uint32_t>(cfg.hidden_size);
        struct alignas(16) EmbedP { uint32_t M, D, V, pad; } ep{static_cast<uint32_t>(M), D, vocab_size, 0u};
        id<MTLComputePipelineState> emb_pso = (__bridge id<MTLComputePipelineState>)ctx.get_pipeline("embed_lookup_f16");
        [enc setComputePipelineState:emb_pso];
        [enc setBuffer:(__bridge id<MTLBuffer>)tok_ids_buf.view().mtl_buffer offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)embed_buf.view().mtl_buffer offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)h_a.view().mtl_buffer offset:0 atIndex:2];
        [enc setBytes:&ep length:sizeof(ep) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((D + 255) / 256, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        BufferView cur = h_a.view(), nxt = h_b.view();
        for (std::size_t l = 0; l < layers.size(); ++l) {
            // Point shared scratch workspace's k_cache/v_cache swap? Simpler: each layer holds its own KV via kv_ws[l]
            // Swap shared scratch pointers or pass kv_ws[l] directly (kv_ws[l] only allocates KV caches + aliases?)
            layers[l]->encode((__bridge void*)enc, cur, nxt, kv_ws[l], M, pos_offset, true);
            std::swap(cur, nxt);
        }
        (void)scratch_ws;

        const std::size_t last_off = (M - 1) * cfg.hidden_size * sizeof(uint16_t);
        struct alignas(16) NormP { uint32_t M, D; float eps; uint32_t pad; } np{1u, D, cfg.rms_norm_eps, 0u};
        id<MTLComputePipelineState> norm_pso = (__bridge id<MTLComputePipelineState>)ctx.get_pipeline("rmsnorm_f16");
        [enc setComputePipelineState:norm_pso];
        [enc setBuffer:(__bridge id<MTLBuffer>)cur.mtl_buffer offset:cur.offset + last_off atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)final_norm_buf.view().mtl_buffer offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)norm_last.view().mtl_buffer offset:0 atIndex:2];
        [enc setBytes:&np length:sizeof(np) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        const uint32_t vp[2] = {vocab_size, D};
        id<MTLComputePipelineState> lm_pso = (__bridge id<MTLComputePipelineState>)ctx.get_pipeline("lm_head_gemv_f16");
        [enc setComputePipelineState:lm_pso];
        [enc setBuffer:(__bridge id<MTLBuffer>)norm_last.view().mtl_buffer offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)embed_buf.view().mtl_buffer offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)logits_buf.view().mtl_buffer offset:0 atIndex:2];
        [enc setBytes:vp length:sizeof(vp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((vocab_size + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        const uint32_t V = vocab_size;
        id<MTLComputePipelineState> arg_pso = (__bridge id<MTLComputePipelineState>)ctx.get_pipeline("argmax_f32");
        [enc setComputePipelineState:arg_pso];
        [enc setBuffer:(__bridge id<MTLBuffer>)logits_buf.view().mtl_buffer offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)out_tok_buf.view().mtl_buffer offset:0 atIndex:1];
        [enc setBytes:&V length:sizeof(V) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        gpu_ms_out = ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
        return *static_cast<const uint32_t*>(out_tok_buf.data());
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string model_path = "models/bitnet-2b-4t.loct";
        std::string prompt_csv = "128000,791,6864,315,9822,374";
        int max_new = 48;
        std::size_t max_seq = 1024;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--model" && i + 1 < argc) model_path = argv[++i];
            else if (a == "--prompt-ids" && i + 1 < argc) prompt_csv = argv[++i];
            else if (a == "--max-new" && i + 1 < argc) max_new = std::atoi(argv[++i]);
            else if (a == "--max-seq" && i + 1 < argc) max_seq = std::stoul(argv[++i]);
        }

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
        cfg.rms_norm_eps      = hdr.rms_norm_eps;
        cfg.rope_theta        = hdr.rope_theta;
        cfg.ffn_act           = hdr.ffn_act ? FFNActivation::ReLU2 : FFNActivation::SwiGLU;
        cfg.has_subln         = hdr.has_subln != 0;

        MetalContext ctx;
        const auto t_load0 = std::chrono::steady_clock::now();
        std::vector<uint16_t> emb_host(static_cast<std::size_t>(hdr.vocab_size) * hdr.hidden_size);
        std::vector<uint16_t> fn_host(hdr.hidden_size);
        // Residual stream scaling (0.125x = 2^-3): keeps BitNet-2B-4T residuals (up to 132k) safely inside FP16!
        // Since RMSNorm is scale-invariant, scaling embed + o_proj + down_proj by 0.125x preserves logits exactly (up to const factor).
        const float res_scale = 0.125f;
        cfg.rms_norm_eps = hdr.rms_norm_eps * res_scale * res_scale;
        ifs.read(reinterpret_cast<char*>(emb_host.data()), emb_host.size() * sizeof(uint16_t));
        for (auto& v : emb_host) v = float_to_fp16(fp16_to_float(v) * res_scale);
        ifs.read(reinterpret_cast<char*>(fn_host.data()), fn_host.size() * sizeof(uint16_t));
        auto embed_buf      = ctx.allocate_buffer(emb_host.size() * sizeof(uint16_t), emb_host.data());
        auto final_norm_buf = ctx.allocate_buffer(fn_host.size() * sizeof(uint16_t), fn_host.data());

        const PrefillLayout pl = ctx.has_mpp_tensor_ops() ? PrefillLayout::W4A8Mpp : PrefillLayout::TwoBit;
        std::vector<std::unique_ptr<TernaryTransformerBlock>> layers;
        std::vector<BlockWorkspace> kv_ws;
        layers.reserve(hdr.num_layers);
        kv_ws.reserve(hdr.num_layers);
        std::size_t total_layer_bytes = 0;
        for (uint32_t l = 0; l < hdr.num_layers; ++l) {
            BlockWeights bw;
            bw.attn_norm.resize(cfg.hidden_size);
            bw.ffn_norm.resize(cfg.hidden_size);
            ifs.read(reinterpret_cast<char*>(bw.attn_norm.data()), cfg.hidden_size * sizeof(uint16_t));
            ifs.read(reinterpret_cast<char*>(bw.ffn_norm.data()), cfg.hidden_size * sizeof(uint16_t));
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
                ctx, cfg, bw, pl, 16, KernelKind::Gemv2Bit, LayoutMode::ProductionMinimal));
            total_layer_bytes += layers.back()->allocated_weight_bytes();
            kv_ws.push_back(BlockWorkspace::allocate(ctx, cfg));
        }
        const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
        std::fprintf(stderr, "Loaded %u layers (%.2f GB weights + %.2f GB embed) in %.2f s | device=%s\n",
                     hdr.num_layers, total_layer_bytes / 1e9, embed_buf.size_bytes() / 1e9, load_s, ctx.device_name().c_str());

        BlockWorkspace scratch_ws;
        auto tok_ids_buf = ctx.allocate_buffer(cfg.max_batch_m * sizeof(uint32_t));
        auto h_a         = ctx.allocate_buffer(cfg.max_batch_m * cfg.hidden_size * sizeof(uint16_t));
        auto h_b         = ctx.allocate_buffer(cfg.max_batch_m * cfg.hidden_size * sizeof(uint16_t));
        auto norm_last   = ctx.allocate_buffer(cfg.hidden_size * sizeof(uint16_t));
        auto logits_buf  = ctx.allocate_buffer(static_cast<std::size_t>(hdr.vocab_size) * sizeof(float));
        auto out_tok_buf = ctx.allocate_buffer(sizeof(uint32_t));

        std::memcpy(tok_ids_buf.data(), prompt.data(), prompt.size() * sizeof(uint32_t));
        double ttft_ms = 0.0;
        uint32_t next_tok = run_step(ctx, cfg, layers, kv_ws, scratch_ws, embed_buf, final_norm_buf,
                                     tok_ids_buf, h_a, h_b, norm_last, logits_buf, out_tok_buf,
                                     prompt.size(), 0, hdr.vocab_size, ttft_ms);
        std::vector<uint32_t> generated;
        generated.push_back(next_tok);

        double decode_ms_sum = 0.0;
        int decode_steps = 0;
        std::size_t pos = prompt.size();
        for (int step = 1; step < max_new && pos < cfg.max_seq_len; ++step) {
            if (next_tok == hdr.eos_token_id) break;
            *static_cast<uint32_t*>(tok_ids_buf.data()) = next_tok;
            double dt_ms = 0.0;
            next_tok = run_step(ctx, cfg, layers, kv_ws, scratch_ws, embed_buf, final_norm_buf,
                                tok_ids_buf, h_a, h_b, norm_last, logits_buf, out_tok_buf,
                                1, pos, hdr.vocab_size, dt_ms);
            decode_ms_sum += dt_ms;
            ++decode_steps;
            ++pos;
            generated.push_back(next_tok);
        }

        const double tps = (decode_steps > 0) ? (1000.0 * decode_steps / decode_ms_sum) : 0.0;
        std::fprintf(stderr, "TTFT (%zu prompt tok): %.2f ms | Decode (%d tok): %.2f ms/tok (%.1f tok/s)\n",
                     prompt.size(), ttft_ms, decode_steps,
                     decode_steps > 0 ? decode_ms_sum / decode_steps : 0.0, tps);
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
