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

std::vector<uint32_t> parse_ids(const std::string& csv) {
    std::vector<uint32_t> out;
    std::stringstream ss(csv);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(static_cast<uint32_t>(std::stoul(tok)));
    }
    return out;
}

uint32_t sample_top_p(const float* logits, uint32_t V, float temp, float top_p, std::mt19937& rng) {
    float max_l = -1e30f;
    for (uint32_t i = 0; i < V; ++i) max_l = std::max(max_l, logits[i]);
    // Undo 0.125x residual scaling so temperature matches true unscaled model logits!
    const float inv_t = 8.0f / temp;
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

uint32_t run_step(
    MetalContext&                                                ctx,
    const TransformerBlockConfig&                                cfg,
    const std::vector<std::unique_ptr<TernaryTransformerBlock>>& layers,
    std::vector<MetalBuffer>&                                    k_caches,
    std::vector<MetalBuffer>&                                    v_caches,
    BlockWorkspace&                                              shared_ws,
    const MetalBuffer&                                           embed_buf,
    const MetalBuffer&                                           lm_q8_buf,
    const MetalBuffer&                                           lm_scale_buf,
    const MetalBuffer&                                           final_norm_buf,
    MetalBuffer&                                                 tok_ids_buf,
    MetalBuffer&                                                 h_a,
    MetalBuffer&                                                 h_b,
    MetalBuffer&                                                 norm_last,
    MetalBuffer&                                                 logits_buf,
    MetalBuffer&                                                 out_tok_buf,
    std::size_t                                                  M,
    std::size_t                                                  pos_offset,
    uint32_t                                                     vocab_size,
    int                                                          lm_mode_id, // 0=fp16, 1=q8, 2=q4
    float                                                        temp,
    float                                                        top_p,
    std::mt19937&                                                rng,
    double&                                                      gpu_ms_out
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
            std::swap(shared_ws.k_cache, k_caches[l]);
            std::swap(shared_ws.v_cache, v_caches[l]);
            layers[l]->encode((__bridge void*)enc, cur, nxt, shared_ws, M, pos_offset, true);
            std::swap(shared_ws.k_cache, k_caches[l]);
            std::swap(shared_ws.v_cache, v_caches[l]);
            std::swap(cur, nxt);
        }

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
        if (lm_mode_id == 2) {
            id<MTLComputePipelineState> lm_pso = (__bridge id<MTLComputePipelineState>)ctx.get_pipeline("lm_head_gemv_q4");
            [enc setComputePipelineState:lm_pso];
            [enc setBuffer:(__bridge id<MTLBuffer>)norm_last.view().mtl_buffer offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)lm_q8_buf.view().mtl_buffer offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)lm_scale_buf.view().mtl_buffer offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)logits_buf.view().mtl_buffer offset:0 atIndex:3];
            [enc setBytes:vp length:sizeof(vp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((vocab_size + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (lm_mode_id == 1) {
            id<MTLComputePipelineState> lm_pso = (__bridge id<MTLComputePipelineState>)ctx.get_pipeline("lm_head_gemv_q8");
            [enc setComputePipelineState:lm_pso];
            [enc setBuffer:(__bridge id<MTLBuffer>)norm_last.view().mtl_buffer offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)lm_q8_buf.view().mtl_buffer offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)lm_scale_buf.view().mtl_buffer offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)logits_buf.view().mtl_buffer offset:0 atIndex:3];
            [enc setBytes:vp length:sizeof(vp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((vocab_size + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            id<MTLComputePipelineState> lm_pso = (__bridge id<MTLComputePipelineState>)ctx.get_pipeline("lm_head_gemv_f16");
            [enc setComputePipelineState:lm_pso];
            [enc setBuffer:(__bridge id<MTLBuffer>)norm_last.view().mtl_buffer offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)embed_buf.view().mtl_buffer offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)logits_buf.view().mtl_buffer offset:0 atIndex:2];
            [enc setBytes:vp length:sizeof(vp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((vocab_size + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        if (temp <= 0.0f) {
            const uint32_t V = vocab_size;
            id<MTLComputePipelineState> arg_pso = (__bridge id<MTLComputePipelineState>)ctx.get_pipeline("argmax_f32");
            [enc setComputePipelineState:arg_pso];
            [enc setBuffer:(__bridge id<MTLBuffer>)logits_buf.view().mtl_buffer offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)out_tok_buf.view().mtl_buffer offset:0 atIndex:1];
            [enc setBytes:&V length:sizeof(V) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        gpu_ms_out = ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
        if (temp <= 0.0f) {
            return *static_cast<const uint32_t*>(out_tok_buf.data());
        }
        return sample_top_p(static_cast<const float*>(logits_buf.data()), vocab_size, temp, top_p, rng);
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string model_path  = "models/bitnet-2b-4t.loct";
        std::string prompt_csv  = "128000,791,6864,315,9822,374";
        std::string lm_mode     = "q8";
        std::string decode_mode = "2bit";
        int         max_new     = 64;
        std::size_t max_seq     = 1024;
        float       temp        = 0.0f;
        float       top_p       = 0.9f;
        uint32_t    seed        = 42;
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
        }

        const int lm_mode_id = (lm_mode == "q4") ? 2 : (lm_mode == "q8" ? 1 : 0);
        const KernelKind dec_k = (decode_mode == "base243") ? KernelKind::GemvBase243Lut : KernelKind::Gemv2Bit;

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
        const float res_scale = 0.125f;
        cfg.rms_norm_eps      = hdr.rms_norm_eps * res_scale * res_scale;
        cfg.rope_theta        = hdr.rope_theta;
        cfg.ffn_act           = hdr.ffn_act ? FFNActivation::ReLU2 : FFNActivation::SwiGLU;
        cfg.has_subln         = hdr.has_subln != 0;

        MetalContext ctx;
        const auto t_load0 = std::chrono::steady_clock::now();
        const std::size_t V = hdr.vocab_size, D = hdr.hidden_size;
        std::vector<uint16_t> emb_host(V * D);
        std::vector<uint16_t> fn_host(D);
        ifs.read(reinterpret_cast<char*>(emb_host.data()), emb_host.size() * sizeof(uint16_t));
        for (auto& v : emb_host) v = float_to_fp16(fp16_to_float(v) * res_scale);
        ifs.read(reinterpret_cast<char*>(fn_host.data()), fn_host.size() * sizeof(uint16_t));
        auto embed_buf      = ctx.allocate_buffer(emb_host.size() * sizeof(uint16_t), emb_host.data());
        auto final_norm_buf = ctx.allocate_buffer(fn_host.size() * sizeof(uint16_t), fn_host.data());

        // Quantize tied lm_head per-row to int8 (328 MB) or int4 (164 MB) vs FP16 (656 MB)
        MetalBuffer lm_q8_buf, lm_scale_buf;
        if (lm_mode_id == 1) {
            std::vector<int8_t>   q8(V * D);
            std::vector<uint16_t> q8_s(V);
            for (std::size_t v = 0; v < V; ++v) {
                float amax = 0.0f;
                const uint16_t* row = emb_host.data() + v * D;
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
        } else if (lm_mode_id == 2) {
            std::vector<uint8_t>  q4(V * (D / 2));
            std::vector<uint16_t> q4_s(V);
            for (std::size_t v = 0; v < V; ++v) {
                float amax = 0.0f;
                const uint16_t* row = emb_host.data() + v * D;
                for (std::size_t d = 0; d < D; ++d) amax = std::max(amax, std::fabs(fp16_to_float(row[d])));
                const float sc = (amax > 0.0f) ? (amax / 7.0f) : 0.0f;
                const uint16_t sch = float_to_fp16(sc);
                q4_s[v] = sch;
                const float inv = (fp16_to_float(sch) > 0.0f) ? (1.0f / fp16_to_float(sch)) : 0.0f;
                uint8_t* dst = q4.data() + v * (D / 2);
                for (std::size_t d = 0; d < D; d += 2) {
                    const uint8_t q0 = static_cast<uint8_t>(std::clamp(std::lrint(fp16_to_float(row[d]) * inv), -7L, 7L) + 8L);
                    const uint8_t q1 = static_cast<uint8_t>(std::clamp(std::lrint(fp16_to_float(row[d + 1]) * inv), -7L, 7L) + 8L);
                    dst[d / 2] = static_cast<uint8_t>(q0 | (q1 << 4));
                }
            }
            lm_q8_buf    = ctx.allocate_buffer(q4.size(), q4.data());
            lm_scale_buf = ctx.allocate_buffer(q4_s.size() * sizeof(uint16_t), q4_s.data());
        }

        const PrefillLayout pl = ctx.has_mpp_tensor_ops() ? PrefillLayout::W4A8Mpp : PrefillLayout::TwoBit;
        std::vector<std::unique_ptr<TernaryTransformerBlock>> layers;
        std::vector<MetalBuffer> k_caches, v_caches;
        layers.reserve(hdr.num_layers);
        k_caches.reserve(hdr.num_layers);
        v_caches.reserve(hdr.num_layers);
        std::size_t total_layer_bytes = 0;
        for (uint32_t l = 0; l < hdr.num_layers; ++l) {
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
        auto out_tok_buf = ctx.allocate_buffer(sizeof(uint32_t));
        const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
        std::fprintf(stderr, "Loaded %u layers (%.2f GB weights + %.2f GB %s lm_head) in %.2f s | decode=%s\n",
                     hdr.num_layers, total_layer_bytes / 1e9,
                     (lm_mode_id > 0 ? lm_q8_buf.size_bytes() : embed_buf.size_bytes()) / 1e9,
                     lm_mode.c_str(), load_s, decode_mode.c_str());

        std::mt19937 rng(seed);
        std::memcpy(tok_ids_buf.data(), prompt.data(), prompt.size() * sizeof(uint32_t));
        double ttft_ms = 0.0;
        uint32_t next_tok = run_step(ctx, cfg, layers, k_caches, v_caches, shared_ws, embed_buf, lm_q8_buf, lm_scale_buf,
                                     final_norm_buf, tok_ids_buf, h_a, h_b, norm_last, logits_buf, out_tok_buf,
                                     prompt.size(), 0, hdr.vocab_size, lm_mode_id, temp, top_p, rng, ttft_ms);
        std::vector<uint32_t> generated{next_tok};

        double decode_ms_sum = 0.0;
        int decode_steps = 0;
        std::size_t pos = prompt.size();
        for (int step = 1; step < max_new && pos < cfg.max_seq_len; ++step) {
            if (next_tok == hdr.eos_token_id) break;
            *static_cast<uint32_t*>(tok_ids_buf.data()) = next_tok;
            double dt_ms = 0.0;
            next_tok = run_step(ctx, cfg, layers, k_caches, v_caches, shared_ws, embed_buf, lm_q8_buf, lm_scale_buf,
                                final_norm_buf, tok_ids_buf, h_a, h_b, norm_last, logits_buf, out_tok_buf,
                                1, pos, hdr.vocab_size, lm_mode_id, temp, top_p, rng, dt_ms);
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
