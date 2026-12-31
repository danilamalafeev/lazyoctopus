#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <functional>
#include <thread>
#include <fcntl.h>
#include <map>
#include <memory>
#include <mutex>
#include <condition_variable>
#include <deque>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include "bonsai2_mtp.hpp"
#include "batch_decode.hpp"
#include "ternary/virtual_kv.hpp"
#include "async_reasoning.hpp"
#include "async_oracle.hpp"

namespace {

#pragma pack(push, 1)
struct Bq35Header {
    char     magic[8];
    uint32_t version, num_layers, hidden, inter, nh, nkv, hd;
    uint32_t nk, nv, dk, dv, conv_k, vocab, tie_emb, had_block;
    float    eps, rope_theta;
    uint32_t rotary_dim, eos_token_id;
};
#pragma pack(pop)
static_assert(sizeof(Bq35Header) == 84, "Bq35Header must be 84 bytes");

struct Q35LinearParams { uint32_t M, N, K, num_g; };
struct Q35NarrowParams { uint32_t M, N, K, ng; };
struct Q35NormParams   { uint32_t M, D; float eps; uint32_t pad; };
struct Q35FwhtParams   { uint32_t M, D, block, inverse; float inv_sqrt_b; uint32_t p0, p1, p2; };
struct Q35GdnParams    { uint32_t M, nk, nv, dk, dv, conv_k; float eps; uint32_t pad; };
struct Q35AttnParams   { uint32_t M, nh, nkv, hd, rotary_dim, pos, max_seq, pad; float eps, theta, scale, pad2; };
struct Q35FusedParams  { uint32_t M, D, flags, pad; float inv_sqrt_b, eps, pad2, pad3; };
struct Q35SlabParams   { int32_t M, N, K, ng, nslab, nbase; };
struct U4              { uint32_t x, y, z, w; }; // shader `constant uint4&` payload

struct Q2Proj {
    uint32_t N = 0, K = 0;
    id<MTLBuffer> w = nil;
    id<MTLBuffer> s = nil;
    id<MTLBuffer> sma = nil; // per-row max_g(scale)/127 (T21 per-row W int8 scale)
    // BQ350002 (Base-243 5-trit) opt-in layout: A[N*ng*24] + B[N*ng*2] + S[N*ng*2]
    id<MTLBuffer> wa = nil, wb = nil;
    bool b243 = false;
};

static id<MTLBuffer> g_b243_lut = nil;
static id<MTLBuffer> g_b243_code_lut = nil;
// W8-T2 (w8_narrow_mpp): M=8 narrow MPP matmul2d decode tables (not weights):
// v1 SWAR-byte -> linear int2b spread LUT (1 KB), v2 Base-243 byte -> 10-bit int2b
// code LUT (512 B). Used by shaders/qwen35_mpp_narrow.metal.
static id<MTLBuffer> g_v1_int2_lut = nil;
static id<MTLBuffer> g_v2_int2_lut = nil;
// --batch-exact-scalar: restore Wave-7 scalar M=2..8 GEMV path (literal bit-identity).
static bool g_batch_exact_scalar = false;
// Serve batch-MTP verify M=8 exact scalar fallback: dynamic multi-slot serving mixes
// batch sizes (B=2/3/4 and solo) within one request stream; use the literal scalar M=8
// GEMV for server pair-verify rows so all decode paths are bit-identical per row and
// near-tie greedy parity is independent of request arrival order. CLI batch-spec B=4
// MTP keeps the narrow int2b_format MPP path.
static bool g_m8_scalar_verify = false;
// H1d: reusable cache-hot single int8 device scratch buffer for the per-N-slab
// unpack + device-tensor W8A8 GEMM path (bounded extra RAM <= cap; serialized
// unpack->gemm reuses the same buffer so it stays cache-resident, ~2x faster
// unpack than ping-pong double buffering).
struct SlabCtx {
    id<MTLBuffer> b[2] = {nil, nil};
    uint32_t cap = 0u;
    uint32_t min_m = 1024u;
    bool enabled = false;
};
static SlabCtx g_slab;
// Choose a slab width (multiple of 128, <= cap/K) that keeps the per-dispatch
// tile grid (nslab/128) * ceil(M/64) a multiple of the 20-core wave (so the
// device GEMM has no wave-quantization loss); returns false if no such slab
// fits under cap with >=95% wave efficiency.
static inline bool q35_slab_plan(uint32_t N, uint32_t K, uint32_t M, uint32_t cap, uint32_t& nslab) {
    if (K == 0u || cap == 0u) return false;
    uint32_t maxn = (cap / K) & ~127u;
    if (maxn < 128u) return false;
    if (maxn > N) maxn = N;
    const uint32_t mt = (M + 63u) / 64u;
    uint32_t a = 20u, b = mt;
    while (b != 0u) { const uint32_t t = a % b; a = b; b = t; }
    const uint32_t req_n = (20u / a) * 128u;
    uint32_t best = 0u;
    if (req_n <= maxn) {
        // prefer the smallest wave-aligned slab that fits: its scratch buffer stays cache-hot,
        // making the unpack ~2x faster than larger (or ping-pong) buffers.
        best = req_n;
        if (best > N) best = (N / req_n) * req_n;
        if (best == 0u) best = req_n;
    } else {
        best = maxn;
        const uint32_t nt = (best + 127u) / 128u;
        const uint64_t tiles = uint64_t(nt) * uint64_t(mt);
        const uint64_t waves = (tiles + 19u) / 20u;
        if (tiles * 100u < waves * 20u * 95u) return false;
    }
    if (best < 128u) return false;
    nslab = best;
    return true;
}

// 256-entry byte -> 5 trit-code halfs LUT (uint4: 4 halfs + 5th half in .z low16).
static id<MTLBuffer> make_b243_lut(id<MTLDevice> dev) {
    std::vector<uint16_t> lut(256 * 8, 0);
    for (uint32_t b = 0; b < 256; ++b) {
        uint32_t v = b;
        for (int i = 0; i < 5; ++i) {
            const uint32_t d = (b < 243u) ? (v % 3u) : 0u;
            v /= 3u;
            _Float16 h = (_Float16)(float)d;
            uint16_t hb;
            std::memcpy(&hb, &h, 2);
            lut[b * 8 + i] = hb;
        }
    }
    id<MTLBuffer> buf = [dev newBufferWithLength:lut.size() * 2 options:MTLResourceStorageModeShared];
    std::memcpy(buf.contents, lut.data(), lut.size() * 2);
    return buf;
}

// 256-entry byte -> uint2 code LUT: .x = codes[0..3], .y = codes[1..4] (0..2 bytes).
static id<MTLBuffer> make_b243_code_lut(id<MTLDevice> dev) {
    std::vector<uint32_t> lut(256 * 2, 0);
    for (uint32_t b = 0; b < 256; ++b) {
        uint32_t v = b;
        uint32_t c[5];
        for (int i = 0; i < 5; ++i) {
            c[i] = (b < 243u) ? (v % 3u) : 0u;
            v /= 3u;
        }
        lut[b * 2 + 0] = (c[0] & 0xffu) | ((c[1] & 0xffu) << 8) | ((c[2] & 0xffu) << 16) | ((c[3] & 0xffu) << 24);
        lut[b * 2 + 1] = (c[1] & 0xffu) | ((c[2] & 0xffu) << 8) | ((c[3] & 0xffu) << 16) | ((c[4] & 0xffu) << 24);
    }
    id<MTLBuffer> buf = [dev newBufferWithLength:lut.size() * 4 options:MTLResourceStorageModeShared];
    std::memcpy(buf.contents, lut.data(), lut.size() * 4);
    return buf;
}

// W8-T2: int2b_format (Metal 4.1) ternary code map {trit+1 = 0,1,2} -> two's complement
// {3,0,1} (code 2 = -2 unused). v1: 256-entry uint spread table per SWAR byte.
static id<MTLBuffer> make_v1_int2_lut(id<MTLDevice> dev) {
    std::vector<uint32_t> lut(256, 0);
    for (uint32_t b = 0; b < 256; ++b) {
        uint32_t r = 0;
        for (int g = 0; g < 4; ++g) {
            const uint32_t d = (b >> (2 * g)) & 3u;
            const uint32_t code = (d == 0u) ? 3u : (d == 1u ? 0u : 1u);
            r |= (code & 3u) << (8 * g);
        }
        lut[b] = r;
    }
    id<MTLBuffer> buf = [dev newBufferWithLength:lut.size() * 4 options:MTLResourceStorageModeShared];
    std::memcpy(buf.contents, lut.data(), lut.size() * 4);
    return buf;
}
// v2: 256-entry ushort table: Base-243 byte -> 5 int2b codes packed at bits 2i.
static id<MTLBuffer> make_v2_int2_lut(id<MTLDevice> dev) {
    std::vector<uint16_t> lut(256, 0);
    for (uint32_t b = 0; b < 256; ++b) {
        uint32_t v = b, r = 0;
        for (int i = 0; i < 5; ++i) {
            const uint32_t d = (b < 243u) ? (v % 3u) : 0u;
            v /= 3u;
            const uint32_t code = (d == 0u) ? 3u : (d == 1u ? 0u : 1u);
            r |= (code & 3u) << (2 * i);
        }
        lut[b] = uint16_t(r);
    }
    id<MTLBuffer> buf = [dev newBufferWithLength:lut.size() * 2 options:MTLResourceStorageModeShared];
    std::memcpy(buf.contents, lut.data(), lut.size() * 2);
    return buf;
}

static std::size_t q2_weight_bytes(const Q2Proj& p) {
    std::size_t n = p.w.length + p.s.length;
    if (p.b243) n += p.wa.length + p.wb.length;
    return n;
}

struct Q35Layer {
    bool is_linear = false;
    id<MTLBuffer> in_norm = nil, post_norm = nil;
    // GDN
    id<MTLBuffer> gdn_signs = nil, in_a = nil, in_b = nil, in_ab_pad = nil, conv_w = nil, A_log = nil, dt_bias = nil, gdn_norm = nil, out_signs = nil;
    Q2Proj in_qkv, in_z, out_proj;
    id<MTLBuffer> conv_pool = nil, ssm_pool = nil;
    uint32_t cur_slot = 0;
    // AsyncReasoning: per-block GDN affine summaries (A_hat, B_hat) [nv, 128, 128] FP32 (nil unless active).
    std::array<id<MTLBuffer>, tme::AR_BLK_COUNT> gdn_A{}, gdn_B{};
    // Wave 2: lazy batched affine pending ring buffers (32 tokens of conv/a/b, nil unless active).
    std::array<id<MTLBuffer>, tme::AR_BLK_COUNT> gdn_pc{}, gdn_pa{}, gdn_pb{};
    // Full Attention
    id<MTLBuffer> qkv_signs = nil, q_norm = nil, k_norm = nil, o_signs = nil;
    Q2Proj qkv_proj, o_proj;
    id<MTLBuffer> k_cache = nil, v_cache = nil;
    // MLP
    id<MTLBuffer> gu_signs = nil, down_signs = nil;
    Q2Proj gu_proj, down_proj;
};

static double load_now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static bool load_timing_on() {
    static const bool on = (std::getenv("BONSAI2_LOAD_TIMING") != nullptr);
    return on;
}
static double g_lt_alloc = 0.0, g_lt_queue = 0.0, g_lt_copy = 0.0, g_lt_sma = 0.0;
static std::size_t g_lt_nbuf = 0, g_lt_nbytes = 0;

// H10a: parallel pread loader. The stream traversal (headers + tiny tensors via
// ifstream) records each weight tensor as a {destination MTLBuffer, file offset,
// length} copy job and skips over its bytes; run_copy_jobs() then fills all
// Shared buffers concurrently with pread, hiding first-touch page-fault/zero cost
// across threads instead of a single-threaded ifstream copy. Fallback: direct
// ifstream copy when the loader fd cannot be opened.
struct CopyJob { void* dst; std::size_t len; off_t off; };
static std::vector<CopyJob> g_copy_jobs;
static int g_load_fd = -1;

static unsigned load_thread_count() {
    unsigned hw = std::thread::hardware_concurrency();
    return std::min<unsigned>(8u, std::max<unsigned>(1u, hw ? hw : 4u));
}

static void run_copy_jobs() {
    const double tc = load_timing_on() ? load_now_s() : 0.0;
    if (!g_copy_jobs.empty()) {
        const unsigned nt = load_thread_count();
        std::atomic<std::size_t> next{0};
        std::vector<std::exception_ptr> errs(nt);
        auto run = [&](unsigned tid) {
            try {
                for (;;) {
                    const std::size_t i = next.fetch_add(1u, std::memory_order_relaxed);
                    if (i >= g_copy_jobs.size()) break;
                    const CopyJob& j = g_copy_jobs[i];
                    char* dst = static_cast<char*>(j.dst);
                    std::size_t done = 0;
                    while (done < j.len) {
                        const ssize_t r = pread(g_load_fd, dst + done, j.len - done,
                                                j.off + static_cast<off_t>(done));
                        if (r < 0 && errno == EINTR) continue;
                        if (r <= 0) throw std::runtime_error("Short pread while loading weights");
                        done += static_cast<std::size_t>(r);
                    }
                }
            } catch (...) {
                errs[tid] = std::current_exception();
            }
        };
        if (nt <= 1u) {
            run(0);
        } else {
            std::vector<std::thread> th;
            th.reserve(nt - 1u);
            for (unsigned t = 1; t < nt; ++t) th.emplace_back(run, t);
            run(0);
            for (auto& t : th) t.join();
        }
        g_copy_jobs.clear();
        for (auto& e : errs) if (e) std::rethrow_exception(e);
    }
    if (load_timing_on()) g_lt_copy += load_now_s() - tc;
}

// Deferred per-row SMA (max_g scale/127) jobs, computed in parallel after the
// scale tensors have been loaded into their Shared buffers.
struct SmaJob { const _Float16* sh; float* out; uint32_t N, ng; };
static std::vector<SmaJob> g_sma_jobs;
static void compute_sma_parallel() {
    if (g_sma_jobs.empty()) return;
    const unsigned nt = load_thread_count();
    auto run = [&](unsigned tid) {
        for (std::size_t j = tid; j < g_sma_jobs.size(); j += nt) {
            const SmaJob& sj = g_sma_jobs[j];
            for (uint32_t n = 0; n < sj.N; ++n) {
                float mx = 0.0f;
                const _Float16* row = sj.sh + std::size_t(n) * sj.ng;
                for (uint32_t g = 0; g < sj.ng; ++g) mx = std::max(mx, static_cast<float>(row[g]));
                sj.out[n] = mx * (1.0f / 127.0f);
            }
        }
    };
    if (nt <= 1u) { run(0); g_sma_jobs.clear(); return; }
    std::vector<std::thread> th;
    th.reserve(nt - 1u);
    for (unsigned t = 1; t < nt; ++t) th.emplace_back(run, t);
    run(0);
    for (auto& t : th) t.join();
    g_sma_jobs.clear();
}

static id<MTLBuffer> read_buf(id<MTLDevice> dev, std::ifstream& ifs, std::size_t nbytes) {
    if (g_load_fd >= 0) {
        const double ta = load_timing_on() ? load_now_s() : 0.0;
        const std::streamoff off = ifs.tellg();
        if (off < 0) throw std::runtime_error("Truncated .bq35 read");
        id<MTLBuffer> b = [dev newBufferWithLength:std::max<std::size_t>(16, nbytes) options:MTLResourceStorageModeShared];
        g_copy_jobs.push_back(CopyJob{b.contents, nbytes, static_cast<off_t>(off)});
        ifs.seekg(static_cast<std::streamoff>(nbytes), std::ios::cur);
        if (!ifs) throw std::runtime_error("Truncated .bq35 read");
        if (load_timing_on()) {
            g_lt_queue += load_now_s() - ta;
            g_lt_nbuf += 1; g_lt_nbytes += nbytes;
        }
        return b;
    }
    const double ta = load_timing_on() ? load_now_s() : 0.0;
    id<MTLBuffer> b = [dev newBufferWithLength:std::max<std::size_t>(16, nbytes) options:MTLResourceStorageModeShared];
    const double tb = load_timing_on() ? load_now_s() : 0.0;
    ifs.read(static_cast<char*>(b.contents), nbytes);
    if (!ifs) throw std::runtime_error("Truncated .bq35 read");
    if (load_timing_on()) {
        const double tc = load_now_s();
        g_lt_alloc += tb - ta; g_lt_queue += tc - tb;
        g_lt_nbuf += 1; g_lt_nbytes += nbytes;
    }
    return b;
}

static Q2Proj read_q2(id<MTLDevice> dev, std::ifstream& ifs, bool b243 = false) {
    Q2Proj p;
    p.b243 = b243;
    ifs.read(reinterpret_cast<char*>(&p.N), 4);
    ifs.read(reinterpret_cast<char*>(&p.K), 4);
    if (!ifs || (p.K & 127u) != 0u) throw std::runtime_error("Invalid Q2Proj header in .bq35");
    if (b243) {
        const std::size_t ng = std::size_t(p.K / 128);
        p.wa = read_buf(dev, ifs, std::size_t(p.N) * ng * 24u);
        p.wb = read_buf(dev, ifs, std::size_t(p.N) * ng * 2u);
        p.s  = read_buf(dev, ifs, std::size_t(p.N) * ng * 2u);
    } else {
        p.w = read_buf(dev, ifs, std::size_t(p.N) * (p.K / 16) * 4);
        p.s = read_buf(dev, ifs, std::size_t(p.N) * (p.K / 128) * 2);
    }
    const uint32_t ng = p.K / 128u;
    p.sma = [dev newBufferWithLength:std::size_t(p.N) * sizeof(float) options:MTLResourceStorageModeShared];
    g_sma_jobs.push_back(SmaJob{static_cast<const _Float16*>(p.s.contents),
                                static_cast<float*>(p.sma.contents), p.N, ng});
    return p;
}

static std::vector<uint32_t> parse_ids(const std::string& csv) {
    std::vector<uint32_t> out; std::stringstream ss(csv); std::string t;
    while (std::getline(ss, t, ',')) if (!t.empty()) out.push_back(static_cast<uint32_t>(std::stoul(t)));
    return out;
}

struct ProbDist {
    std::vector<std::pair<uint32_t, float>> items;
    float lookup(uint32_t id) const {
        for (const auto& kv : items) if (kv.first == id) return kv.second;
        return 0.0f;
    }
};

static ProbDist build_top_p_dist(const float* logits, uint32_t V, float temp, float top_p) {
    float mx = -1e30f; for (uint32_t i = 0; i < V; ++i) mx = std::max(mx, logits[i]);
    const float inv_t = 1.0f / temp;
    ProbDist out; out.items.reserve(256); float sum = 0.0f;
    for (uint32_t i = 0; i < V; ++i) {
        const float z = (logits[i] - mx) * inv_t;
        if (z > -18.0f) { float p = std::exp(z); out.items.push_back({i, p}); sum += p; }
    }
    if (out.items.empty()) return out;
    std::sort(out.items.begin(), out.items.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
    float target = std::clamp(top_p, 0.01f, 1.0f) * sum, cum = 0.0f;
    std::size_t keep = out.items.size();
    for (std::size_t i = 0; i < out.items.size(); ++i) { cum += out.items[i].second; if (cum >= target) { keep = i + 1; break; } }
    out.items.resize(keep);
    const float inv_c = 1.0f / std::max(cum, 1e-12f);
    for (auto& kv : out.items) kv.second *= inv_c;
    return out;
}

static uint32_t sample_dist(const ProbDist& d, std::mt19937& rng) {
    if (d.items.empty()) return 0u;
    float r = std::uniform_real_distribution<float>(0.0f, 1.0f)(rng), acc = 0.0f;
    for (const auto& kv : d.items) { acc += kv.second; if (acc >= r) return kv.first; }
    return d.items.back().first;
}

static uint32_t sample_residual(const ProbDist& p, const ProbDist& q, std::mt19937& rng) {
    std::vector<std::pair<uint32_t, float>> res; res.reserve(p.items.size());
    float sum = 0.0f;
    for (const auto& kv : p.items) {
        const float diff = std::max(0.0f, kv.second - q.lookup(kv.first));
        if (diff > 0.0f) { res.push_back({kv.first, diff}); sum += diff; }
    }
    if (sum <= 1e-12f) return sample_dist(p, rng);
    float r = std::uniform_real_distribution<float>(0.0f, sum)(rng), acc = 0.0f;
    for (const auto& kv : res) { acc += kv.second; if (acc >= r) return kv.first; }
    return res.back().first;
}

struct Q35Psos {
    id<MTLComputePipelineState> fwht, rms, fused_add_rms, dense_mv, dense_mv2, swiglu, swiglu_fwht, embed, q2_m1, q2_m2, q2_m3, q2_m4, q2_pair_m1, q2_pair_m2, q2_pair_m3;
    id<MTLComputePipelineState> lm, lm_arg, arg_red, lm_top2, top2_red, lm2, lm3, lm4, arg_red_mt, q4, q4_m2, cat2;
    id<MTLComputePipelineState> gdn_conv, gdn_conv_par, gdn_rec, full_attn, attn_kv, attn_prefill, attn_prefill16;
    id<MTLComputePipelineState> attn_prep, split_stage1, split_stage1_b2, split_stage1_b3, split_stage1_b4, split_reduce;
    id<MTLComputePipelineState> split_mh1, split_mh2, split_mh3, split_mh4, split_reduce32;
    id<MTLComputePipelineState> q2_mpp32, q2_mpp64, q2_mpp128, q2_mpp128_256, q2_mpp256_256, q2_mpp256;
    id<MTLComputePipelineState> q2_quant, q2_int8_mpp;
    id<MTLComputePipelineState> attn_qrot_pre, attn_prefill_mpp;
    id<MTLComputePipelineState> q2_xs4;
    id<MTLComputePipelineState> dense_mv2_b4;
    id<MTLComputePipelineState> f16_dense_ab;
    id<MTLComputePipelineState> fused_norm_nb5, fused_fwht_nb5, fused_fwht_nb6, fused_swiglu_nb17;
    id<MTLComputePipelineState> q2_b243_m1 = nil, q2_b243_pair_m1 = nil, lm_arg_b243 = nil, embed_b243 = nil;
    id<MTLComputePipelineState> q2_b243_m2 = nil, q2_b243_m3 = nil, q2_b243_m4 = nil;
    id<MTLComputePipelineState> q2_b243_m5 = nil, q2_b243_m6 = nil, q2_b243_m7 = nil, q2_b243_m8 = nil;
    id<MTLComputePipelineState> q2_b243_m2_r2 = nil, q2_b243_m3_r2 = nil;
    id<MTLComputePipelineState> q2_b243_pair_m3_r2 = nil;
    id<MTLComputePipelineState> q2_b243_pair_m2 = nil, q2_b243_pair_m3 = nil;
    id<MTLComputePipelineState> lm_arg_b243_m2 = nil, lm_arg_b243_m3 = nil, lm_arg_b243_m4 = nil;
    id<MTLComputePipelineState> lm_arg_b243_m5 = nil, lm_arg_b243_m6 = nil, lm_arg_b243_m7 = nil, lm_arg_b243_m8 = nil;
    id<MTLComputePipelineState> lm_b243 = nil, lm_top2_b243 = nil;
    id<MTLComputePipelineState> lm_arg_b243_m2_r2 = nil, lm_arg_b243_m3_r2 = nil;
    id<MTLComputePipelineState> q2_b243_int8_mpp = nil, q2_b243_int8_mpp128 = nil;
    id<MTLComputePipelineState> gdn_rec_split = nil, gdn_gate_norm = nil;
    id<MTLComputePipelineState> q2_slab_gemm = nil, q2_unpack1 = nil, q2_unpack2 = nil;
    // W6-T2: multi-slot batched decode kernels (assigned explicitly after aggregate init,
    // kept at the END so the positional aggregate initializer above is not shifted).
    id<MTLComputePipelineState> gdn_conv_batched = nil;
    id<MTLComputePipelineState> attn_prep_batched = nil, split_slot_mh = nil;
    // W7-T3: batched K=1 MTP verify (v1 M=6/8 exact GEMV/lm_head, paired attention/conv).
    id<MTLComputePipelineState> q2_m6 = nil, q2_m8 = nil;
    id<MTLComputePipelineState> lm6 = nil, lm8 = nil;
    id<MTLComputePipelineState> q4_m4 = nil, q4_m8 = nil;
    id<MTLComputePipelineState> attn_prep_batched8 = nil, split_pair_slot_mh = nil;
    id<MTLComputePipelineState> gdn_conv_batched8 = nil, gdn_conv_batched16 = nil;
    // W8-T2 + W9-1 + W9-5: narrow MPP matmul2d (Metal 4.1 int2b_format, shaders/qwen35_mpp_narrow.metal).
    id<MTLComputePipelineState> q2_mpp_v1_m8 = nil, q2_mpp_v2_m8 = nil;
    id<MTLComputePipelineState> lm_mpp_v1_m8 = nil, lm_mpp_v2_m8 = nil;
    id<MTLComputePipelineState> q2_mpp_v1_m16 = nil, q2_mpp_v2_m16 = nil;
    id<MTLComputePipelineState> lm_mpp_v1_m16 = nil, lm_mpp_v2_m16 = nil;
    // W9-3: Chunkwise Parallel WY GDN prefill (Metal 4.0 MPP matmul2d, shaders/qwen35_gdn_wy.metal).
    id<MTLComputePipelineState> gdn_wy_prep_qk = nil, gdn_wy_wu = nil, gdn_wy_rec = nil;
    // AsyncReasoning: Zero-Copy Virtual-KV Attention & GDN Affine composition (Metal 3.1).
    id<MTLComputePipelineState> vkv_prep = nil, vkv_attn = nil, vkv_split_s1 = nil, vkv_attn_qtile = nil;
    id<MTLComputePipelineState> gdn_aff_init = nil, gdn_aff_accum = nil, gdn_aff_apply = nil;
    id<MTLComputePipelineState> gdn_aff_apply_rec = nil, gdn_aff_apply_rec_m2 = nil, gdn_aff_record_mv = nil;
    id<MTLComputePipelineState> lm_subset_v1 = nil, lm_subset_v2 = nil;
};

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char* nm) {
    NSError* err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:nm]];
    if (!fn) throw std::runtime_error(std::string("Missing Q35 kernel: ") + nm);
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!p) {
        std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown error";
        throw std::runtime_error(std::string("PSO error for ") + nm + ": " + msg);
    }
    return p;
}

struct ProfRec { double ms = 0.0; uint64_t bytes = 0, flops = 0, calls = 0; };
struct Profiler {
    id<MTLCommandQueue> q = nil;
    std::map<std::string, ProfRec> rec;
    double total_ms = 0.0;
    template <typename F>
    void op(const std::string& name, uint64_t bytes, uint64_t flops, F&& fn) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            fn(e);
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            const double ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
            auto& r = rec[name];
            r.ms += ms; r.bytes += bytes; r.flops += flops; ++r.calls;
            total_ms += ms;
        }
    }
    void clear() { rec.clear(); total_ms = 0.0; }
    void print(const std::string& label) const {
        std::vector<std::pair<std::string, ProfRec>> v(rec.begin(), rec.end());
        std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.second.ms > b.second.ms; });
        double sum = 0.0;
        for (const auto& kv : v) sum += kv.second.ms;
        std::fprintf(stderr, "PROF_KERNELS %s sum_kernel_ms=%.3f n_entries=%zu\n", label.c_str(), sum, v.size());
        for (const auto& kv : v) {
            const auto& r = kv.second;
            const double pct = sum > 0 ? 100.0 * r.ms / sum : 0.0;
            const double gbs = r.ms > 0 ? (double(r.bytes) / 1e9) / (r.ms / 1e3) : 0.0;
            const double tops = r.ms > 0 ? (double(r.flops) / 1e12) / (r.ms / 1e3) : 0.0;
            std::fprintf(stderr,
                "PROF %-26s calls=%llu ms=%10.3f pct=%6.2f GB/s=%8.2f TOP/s=%7.2f bytes=%.4fGB flops=%.4fT\n",
                kv.first.c_str(), (unsigned long long)r.calls, r.ms, pct, gbs, tops,
                double(r.bytes) / 1e9, double(r.flops) / 1e12);
        }
        std::fflush(stderr);
    }
};

static void enc_fwht(id<MTLComputeCommandEncoder> e, const Q35Psos& ps, id<MTLBuffer> x, id<MTLBuffer> signs,
                     id<MTLBuffer> out, id<MTLBuffer> gs, uint32_t M, uint32_t D, uint32_t block, uint32_t inverse) {
    Q35FwhtParams fp{M, D, block, inverse, 1.0f / std::sqrt(float(block)), 0, 0, 0};
    [e setComputePipelineState:ps.fwht];
    [e setBuffer:x offset:0 atIndex:0]; [e setBuffer:signs offset:0 atIndex:1];
    [e setBuffer:out offset:0 atIndex:2]; [e setBuffer:gs offset:0 atIndex:3];
    [e setBytes:&fp length:sizeof(fp) atIndex:4];
    [e dispatchThreadgroups:MTLSizeMake(D / block, M, 1) threadsPerThreadgroup:MTLSizeMake(block >> 2, 1, 1)];
}

static bool concurrent_gdn_enabled() {
    static const char* e = std::getenv("BONSAI2_CONCURRENT_GDN");
    static const bool on = !(e != nullptr && e[0] == '0' && e[1] == '\0');
    return on;
}

static bool b243_r2_enabled() {
    static const char* e = std::getenv("BONSAI2_B243_R2");
    static const bool on = !(e != nullptr && e[0] == '0' && e[1] == '\0');
    return on;
}
// W7-T1: single-pass M=5..8 decode GEMV / lm_head dispatch (weight/LUT read once
// per step instead of full4+rem two-pass). BONSAI2_B243_MT_SINGLE=0 falls back to
// the legacy full4+rem dispatch (for A/B parity checks).
static bool b243_mt_single_enabled() {
    static const char* e = std::getenv("BONSAI2_B243_MT_SINGLE");
    static const bool on = !(e != nullptr && e[0] == '0' && e[1] == '\0');
    return on;
}
static inline bool q35_slab_ok(const Q35Psos& ps, const Q2Proj& pr, uint32_t M) {
    if (!g_slab.enabled || ps.q2_slab_gemm == nil) return false;
    // v1 (2bit_g128) OTF W8A8 is already at ~55.4 TOP/s; the int8 scratch write
    // cost (1 byte/weight per chunk) + doubled L2 B traffic offset the unpack
    // savings for v1 (measured <= +1%, below the +2% bar), so the slab path is
    // only enabled for the opt-in Base-243 (BQ350002) layout, whose LUT unpack
    // is ~15% slower OTF and fully amortized by the slab path (v2 prefill 1.16x,
    // reaching exact v1 prefill parity with bit-identical outputs).
    if (!pr.b243) return false;
    if (M < g_slab.min_m) return false;
    if (pr.sma == nil || pr.N == 0u || (pr.N & 127u) != 0u || (((pr.K >> 7) & 1u) != 0u)) return false;
    if (pr.b243 ? (ps.q2_unpack2 == nil) : (ps.q2_unpack1 == nil)) return false;
    uint32_t nslab = 0u;
    if (!q35_slab_plan(pr.N, pr.K, M, g_slab.cap, nslab)) return false;
    return true;
}

static void enc_slab_gemm_path(id<MTLComputeCommandEncoder> e, const Q35Psos& ps, id<MTLBuffer> xq,
                               id<MTLBuffer> sx, const Q2Proj& pr, id<MTLBuffer> y, uint32_t M) {
    const uint32_t ng = pr.K >> 7;
    uint32_t nslab = 0u;
    if (!q35_slab_plan(pr.N, pr.K, M, g_slab.cap, nslab)) return;
    const uint32_t ns = (pr.N + nslab - 1u) / nslab;
    id<MTLComputePipelineState> unp = pr.b243 ? ps.q2_unpack2 : ps.q2_unpack1;
    for (uint32_t s = 0u; s < ns; ++s) {
        const uint32_t base = s * nslab;
        const uint32_t n = std::min(nslab, pr.N - base);
        id<MTLBuffer> dst = g_slab.b[0];  // single cache-hot slab buffer (serialized unpack->gemm)
        Q35SlabParams sp{int32_t(M), int32_t(pr.N), int32_t(pr.K), int32_t(ng), int32_t(n), int32_t(base)};
        [e setComputePipelineState:unp];
        if (pr.b243) {
            [e setBuffer:pr.wa offset:0 atIndex:0]; [e setBuffer:pr.wb offset:0 atIndex:1];
            [e setBuffer:pr.s offset:0 atIndex:2]; [e setBuffer:g_b243_code_lut offset:0 atIndex:3];
            [e setBuffer:pr.sma offset:0 atIndex:4]; [e setBuffer:dst offset:0 atIndex:5];
            [e setBytes:&sp length:sizeof(sp) atIndex:6];
        } else {
            [e setBuffer:pr.w offset:0 atIndex:0]; [e setBuffer:pr.s offset:0 atIndex:1];
            [e setBuffer:pr.sma offset:0 atIndex:2]; [e setBuffer:dst offset:0 atIndex:3];
            [e setBytes:&sp length:sizeof(sp) atIndex:4];
        }
        // q35_unpack2_slab unpacks 1 full g128 group per thread (jobs = n * ng);
        // q35_unpack1_slab unpacks 16 codes (1/8 group) per thread (jobs = n * ng * 8).
        const uint32_t jobs = pr.b243 ? (n * ng) : (n * ng * 8u);
        [e dispatchThreadgroups:MTLSizeMake((jobs + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e setComputePipelineState:ps.q2_slab_gemm];
        [e setBuffer:xq offset:0 atIndex:0]; [e setBuffer:sx offset:0 atIndex:1];
        [e setBuffer:pr.sma offset:0 atIndex:2]; [e setBuffer:dst offset:0 atIndex:3];
        [e setBuffer:y offset:0 atIndex:4]; [e setBytes:&sp length:sizeof(sp) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake((n + 127u) / 128u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

// W7-T2: exact per-row block partition for M=1..8 batched decode/verify. Each block of
// 1..4 rows reuses an existing exact row-block kernel (bit-identical per-row arithmetic
// to the M=1 decode kernels); the partition minimizes measured block cost
// (M=5: 3+2, M=6: 3+3, M=7: 4+3, M=8: 4+4).
static inline uint32_t q35_block_schedule(uint32_t M, uint32_t* bs) {
    uint32_t nb = 0u;
    while (M > 8u) { bs[nb++] = 4u; M -= 4u; }
    if (M <= 4u) { bs[nb++] = (M == 0u) ? 1u : M; return nb; }
    if (M == 5u) { bs[nb++] = 3u; bs[nb++] = 2u; return nb; }
    if (M == 6u) { bs[nb++] = 3u; bs[nb++] = 3u; return nb; }
    if (M == 7u) { bs[nb++] = 4u; bs[nb++] = 3u; return nb; }
    bs[nb++] = 4u; bs[nb++] = 4u; return nb;  // M=8
}

static void enc_q2(id<MTLComputeCommandEncoder> e, const Q35Psos& ps, id<MTLBuffer> x, id<MTLBuffer> gs,
                   id<MTLBuffer> xq, id<MTLBuffer> sx, const Q2Proj& pr, id<MTLBuffer> y, uint32_t M,
                   bool prefill_fp16 = false, bool exact_rows = false, uint32_t row0 = 0) {
    const uint32_t ng = pr.K >> 7;
    // Block list: exact batched decode uses the cost-optimal schedule; other M<8 uses the
    // classic 4+remainder decomposition. Each block writes rows [m0, m0+bs) of Y from rows
    // [m0, m0+bs) of X/GS (m0 = row0 + cumulative block offset).
    uint32_t bs_list[4]; uint32_t nb = 0u;
    if (exact_rows || M < 8u) {
        if (exact_rows) {
            nb = q35_block_schedule(M, bs_list);
        } else {
            const uint32_t f4 = M >> 2;
            for (uint32_t i = 0u; i < f4; ++i) bs_list[nb++] = 4u;
            if ((M & 3u) != 0u) bs_list[nb++] = M & 3u;
        }
    }
    if (pr.b243) {
        // W9-5: M=9..16 native BM=16 narrow MPP matmul2d (int2b_format TG weights, BN=32/NSG=2).
        if (exact_rows && row0 == 0u && M >= 9u && M <= 16u && !g_batch_exact_scalar && !g_m8_scalar_verify &&
            ps.q2_mpp_v2_m16 != nil && (pr.N & 31u) == 0u && g_v2_int2_lut != nil) {
            Q35NarrowParams np{M, pr.N, pr.K, ng};
            [e setComputePipelineState:ps.q2_mpp_v2_m16];
            [e setBuffer:x offset:0 atIndex:0];
            [e setBuffer:pr.wa offset:0 atIndex:1];
            [e setBuffer:pr.wb offset:0 atIndex:2];
            [e setBuffer:pr.s offset:0 atIndex:3];
            [e setBuffer:y offset:0 atIndex:4];
            [e setBuffer:g_v2_int2_lut offset:0 atIndex:6];
            [e setBytes:&np length:sizeof(np) atIndex:7];
            [e dispatchThreadgroups:MTLSizeMake(pr.N / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            return;
        }
        // W9-5 scalar fallback for M=9..16: split into two <=8 exact scalar blocks.
        if (exact_rows && row0 == 0u && M >= 9u && M <= 16u) {
            enc_q2(e, ps, x, gs, xq, sx, pr, y, 8u, prefill_fp16, true, 0u);
            enc_q2(e, ps, x, gs, xq, sx, pr, y, M - 8u, prefill_fp16, true, 8u);
            return;
        }
        // W8-T2 + W9-1 H1b: M=6..8 batched-decode narrow MPP matmul2d (int2b_format TG
        // weights, exact ternary trits, FP32 per-group scale epilogue). --batch-exact-scalar
        // restores the Wave-7 scalar GEMV for literal bit-identity to B=1.
        if (exact_rows && row0 == 0u && M >= 6u && M <= 8u && !g_batch_exact_scalar && !g_m8_scalar_verify &&
            ps.q2_mpp_v2_m8 != nil && (pr.N & 31u) == 0u && g_v2_int2_lut != nil) {
            Q35NarrowParams np{M, pr.N, pr.K, ng};
            [e setComputePipelineState:ps.q2_mpp_v2_m8];
            [e setBuffer:x offset:0 atIndex:0];
            [e setBuffer:pr.wa offset:0 atIndex:1];
            [e setBuffer:pr.wb offset:0 atIndex:2];
            [e setBuffer:pr.s offset:0 atIndex:3];
            [e setBuffer:y offset:0 atIndex:4];
            [e setBuffer:g_v2_int2_lut offset:0 atIndex:6];
            [e setBytes:&np length:sizeof(np) atIndex:7];
            [e dispatchThreadgroups:MTLSizeMake(pr.N / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            return;
        }
        // W7-T1: exact single-pass M=5..8 decode GEMV (M<8 also short verify/prefill rows;
        // M==8 only for batched decode via exact_rows, prefill M>=8 stays W8A8 MPP).
        if (M >= 5u && M <= 8u && (M < 8u || exact_rows) && b243_mt_single_enabled()) {
            id<MTLComputePipelineState> p = (M == 5u) ? ps.q2_b243_m5 : (M == 6u) ? ps.q2_b243_m6
                : (M == 7u) ? ps.q2_b243_m7 : ps.q2_b243_m8;
            if (p != nil) {
                Q35LinearParams lp{M, pr.N, pr.K, ng};
                [e setComputePipelineState:p];
                [e setBuffer:x offset:NSUInteger(row0) * pr.K * 2 atIndex:0];
                [e setBuffer:pr.wa offset:0 atIndex:1]; [e setBuffer:pr.wb offset:0 atIndex:2];
                [e setBuffer:pr.s offset:0 atIndex:3];
                [e setBuffer:y offset:NSUInteger(row0) * pr.N * 2 atIndex:4];
                [e setBuffer:gs offset:NSUInteger(row0) * ng * 4 atIndex:5];
                [e setBytes:&lp length:sizeof(lp) atIndex:6];
                [e setBuffer:g_b243_lut offset:0 atIndex:7];
                [e dispatchThreadgroups:MTLSizeMake((pr.N + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                return;
            }
        }
        // Base-243 opt-in layout. M>=8 prefill: W8A8 int8 OTF MPP (bit-exact B_tg bytes).
        // exact_rows (batched multi-slot decode, W7-T2): force the exact row-block path
        // (row arithmetic identical to M=1 decode) even at M=8.
        if (M >= 8u && !exact_rows) {
            if (!prefill_fp16 && ps.q2_int8_mpp != nil && ps.q2_b243_int8_mpp != nil &&
                ps.q2_quant != nil && (ng & 1u) == 0u && pr.sma != nil) {
                uint32_t qp[4] = {M, pr.K, ng, 0u};
                [e setComputePipelineState:ps.q2_quant];
                [e setBuffer:x offset:0 atIndex:0];
                [e setBuffer:xq offset:0 atIndex:1];
                [e setBuffer:sx offset:0 atIndex:2];
                [e setBytes:qp length:sizeof(qp) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                if (q35_slab_ok(ps, pr, M)) { enc_slab_gemm_path(e, ps, xq, sx, pr, y, M); return; }
                Q35LinearParams lpi{M, pr.N, pr.K, ng};
                [e setComputePipelineState:ps.q2_b243_int8_mpp];
                [e setBuffer:xq offset:0 atIndex:0]; [e setBuffer:sx offset:0 atIndex:1];
                [e setBuffer:pr.sma offset:0 atIndex:2];
                [e setBuffer:pr.wa offset:0 atIndex:3]; [e setBuffer:pr.wb offset:0 atIndex:4];
                [e setBuffer:pr.s offset:0 atIndex:5];
                [e setBuffer:y offset:0 atIndex:6]; [e setBytes:&lpi length:sizeof(lpi) atIndex:7];
                [e setBuffer:g_b243_code_lut offset:0 atIndex:8];
                [e dispatchThreadgroups:MTLSizeMake((pr.N + 127u) / 128u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
            throw std::runtime_error("BQ350002 Base-243: prefill M>=8 requires W8A8 int8 MPP path (--prefill-fp16 unsupported)");
        }
        uint32_t done = 0u;
        for (uint32_t bi = 0u; bi < nb; ++bi) {
            const uint32_t bs = bs_list[bi];
            const uint32_t m0 = row0 + done;
            if (bs == 4u) {
                Q35LinearParams lp{4u, pr.N, pr.K, ng};
                [e setComputePipelineState:ps.q2_b243_m4];
                [e setBuffer:x offset:NSUInteger(m0) * pr.K * 2 atIndex:0];
                [e setBuffer:pr.wa offset:0 atIndex:1]; [e setBuffer:pr.wb offset:0 atIndex:2];
                [e setBuffer:pr.s offset:0 atIndex:3];
                [e setBuffer:y offset:NSUInteger(m0) * pr.N * 2 atIndex:4];
                [e setBuffer:gs offset:NSUInteger(m0) * ng * 4 atIndex:5];
                [e setBytes:&lp length:sizeof(lp) atIndex:6];
                [e setBuffer:g_b243_lut offset:0 atIndex:7];
                [e dispatchThreadgroups:MTLSizeMake((pr.N + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else {
                uint32_t n_tg = (pr.N + 7u) / 8u;
                Q35LinearParams lp{bs, pr.N, pr.K, ng};
                id<MTLComputePipelineState> p = (bs == 1u) ? ps.q2_b243_m1 : (bs == 2u) ? ps.q2_b243_m2 : ps.q2_b243_m3;
                if (b243_r2_enabled() && (bs == 3u || (bs == 2u && pr.N >= 20000u))) {
                    id<MTLComputePipelineState> rp = (bs == 2u) ? ps.q2_b243_m2_r2 : ps.q2_b243_m3_r2;
                    if (rp != nil) { p = rp; n_tg = (pr.N + 15u) / 16u; }
                }
                [e setComputePipelineState:p];
                [e setBuffer:x offset:NSUInteger(m0) * pr.K * 2 atIndex:0];
                [e setBuffer:pr.wa offset:0 atIndex:1]; [e setBuffer:pr.wb offset:0 atIndex:2];
                [e setBuffer:pr.s offset:0 atIndex:3];
                [e setBuffer:y offset:NSUInteger(m0) * pr.N * 2 atIndex:4];
                [e setBuffer:gs offset:NSUInteger(m0) * ng * 4 atIndex:5];
                [e setBytes:&lp length:sizeof(lp) atIndex:6];
                [e setBuffer:g_b243_lut offset:0 atIndex:7];
                [e dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
            done += bs;
        }
        return;
    }
    // W9-5: v1 M=9..16 native BM=16 narrow MPP matmul2d (int2b_format TG weights, BN=32/NSG=2).
    if (exact_rows && row0 == 0u && M >= 9u && M <= 16u && !g_batch_exact_scalar && !g_m8_scalar_verify &&
        ps.q2_mpp_v1_m16 != nil && (pr.N & 31u) == 0u && g_v1_int2_lut != nil) {
        Q35NarrowParams np{M, pr.N, pr.K, ng};
        [e setComputePipelineState:ps.q2_mpp_v1_m16];
        [e setBuffer:x offset:0 atIndex:0];
        [e setBuffer:pr.w offset:0 atIndex:1];
        [e setBuffer:pr.s offset:0 atIndex:3];
        [e setBuffer:y offset:0 atIndex:4];
        [e setBuffer:g_v1_int2_lut offset:0 atIndex:5];
        [e setBytes:&np length:sizeof(np) atIndex:7];
        [e dispatchThreadgroups:MTLSizeMake(pr.N / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        return;
    }
    // W9-5 scalar fallback for v1 M=9..16: split into two <=8 exact scalar blocks.
    if (exact_rows && row0 == 0u && M >= 9u && M <= 16u) {
        enc_q2(e, ps, x, gs, xq, sx, pr, y, 8u, prefill_fp16, true, 0u);
        enc_q2(e, ps, x, gs, xq, sx, pr, y, M - 8u, prefill_fp16, true, 8u);
        return;
    }
    // W8-T2 + W9-1 H1b: M=5..8 batched-decode narrow MPP matmul2d (v1 2-bit SWAR ->
    // int2b_format TG weights, exact ternary trits, FP32 per-group scale epilogue).
    // --batch-exact-scalar restores the Wave-7 scalar GEMV.
    if (exact_rows && row0 == 0u && M >= 5u && M <= 8u && !g_batch_exact_scalar && !g_m8_scalar_verify &&
        ps.q2_mpp_v1_m8 != nil && (pr.N & 31u) == 0u && g_v1_int2_lut != nil) {
        Q35NarrowParams np{M, pr.N, pr.K, ng};
        [e setComputePipelineState:ps.q2_mpp_v1_m8];
        [e setBuffer:x offset:0 atIndex:0];
        [e setBuffer:pr.w offset:0 atIndex:1];
        [e setBuffer:pr.s offset:0 atIndex:3];
        [e setBuffer:y offset:0 atIndex:4];
        [e setBuffer:g_v1_int2_lut offset:0 atIndex:5];
        [e setBytes:&np length:sizeof(np) atIndex:7];
        [e dispatchThreadgroups:MTLSizeMake(pr.N / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        return;
    }
    // W7-T3: v1 2bit_g128 single-pass exact M=6/8 GEMV for batched MTP verify / B=6,8 decode.
    if (exact_rows && (M == 6u || M == 8u) && ps.q2_m6 != nil && ps.q2_m8 != nil) {
        Q35LinearParams lp{M, pr.N, pr.K, ng};
        [e setComputePipelineState:(M == 6u) ? ps.q2_m6 : ps.q2_m8];
        [e setBuffer:x offset:NSUInteger(row0) * pr.K * 2 atIndex:0];
        [e setBuffer:pr.w offset:0 atIndex:1];
        [e setBuffer:pr.s offset:0 atIndex:2];
        [e setBuffer:y offset:NSUInteger(row0) * pr.N * 2 atIndex:3];
        [e setBuffer:gs offset:NSUInteger(row0) * ng * 4 atIndex:4];
        [e setBytes:&lp length:sizeof(lp) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake((pr.N + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        return;
    }
    if (M >= 8u && ps.q2_mpp32 != nil && !exact_rows) {
        if (!prefill_fp16 && ps.q2_int8_mpp != nil && ps.q2_quant != nil && (ng & 1u) == 0u && pr.sma != nil) {
            uint32_t qp[4] = {M, pr.K, ng, 0u};
            [e setComputePipelineState:ps.q2_quant];
            [e setBuffer:x offset:0 atIndex:0];
            [e setBuffer:xq offset:0 atIndex:1];
            [e setBuffer:sx offset:0 atIndex:2];
            [e setBytes:qp length:sizeof(qp) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            if (q35_slab_ok(ps, pr, M)) { enc_slab_gemm_path(e, ps, xq, sx, pr, y, M); return; }
            Q35LinearParams lpi{M, pr.N, pr.K, ng};
            [e setComputePipelineState:ps.q2_int8_mpp];
            [e setBuffer:xq offset:0 atIndex:0]; [e setBuffer:sx offset:0 atIndex:1];
            [e setBuffer:pr.sma offset:0 atIndex:2];
            [e setBuffer:pr.w offset:0 atIndex:3]; [e setBuffer:pr.s offset:0 atIndex:4];
            [e setBuffer:y offset:0 atIndex:5]; [e setBytes:&lpi length:sizeof(lpi) atIndex:6];
            [e dispatchThreadgroups:MTLSizeMake((pr.N + 127u) / 128u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        const bool use64 = (M > 48u && ps.q2_mpp64 != nil);
        const bool use128 = use64 && (M > 96u) && ps.q2_mpp128 != nil;
        const uint32_t bm = use128 ? 128u : (use64 ? 64u : 32u);
        id<MTLComputePipelineState> mpp_ps = use128 ? ps.q2_mpp128 : (use64 ? ps.q2_mpp64 : ps.q2_mpp32);
        if ((ng & 1u) == 0u && use128 && ps.q2_mpp256_256 != nil && (M % 256u) == 0u) {
            Q35LinearParams lp256{M, pr.N, pr.K, ng};
            [e setComputePipelineState:ps.q2_mpp256_256];
            [e setBuffer:x offset:0 atIndex:0]; [e setBuffer:pr.w offset:0 atIndex:1];
            [e setBuffer:pr.s offset:0 atIndex:2]; [e setBuffer:y offset:0 atIndex:3];
            [e setBytes:&lp256 length:sizeof(lp256) atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake((pr.N + 31u) / 32u, (M + 255u) / 256u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        if (M > 128u && M <= 512u && ps.q2_mpp256 != nil) {
            Q35LinearParams lp256p{M, pr.N, pr.K, ng};
            [e setComputePipelineState:ps.q2_mpp256];
            [e setBuffer:x offset:0 atIndex:0]; [e setBuffer:pr.w offset:0 atIndex:1];
            [e setBuffer:pr.s offset:0 atIndex:2]; [e setBuffer:y offset:0 atIndex:3];
            [e setBytes:&lp256p length:sizeof(lp256p) atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake((pr.N + 31u) / 32u, (M + 255u) / 256u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        Q35LinearParams lp{M, pr.N, pr.K, ng};
        [e setComputePipelineState:mpp_ps];
        [e setBuffer:x offset:0 atIndex:0]; [e setBuffer:pr.w offset:0 atIndex:1];
        [e setBuffer:pr.s offset:0 atIndex:2]; [e setBuffer:y offset:0 atIndex:3];
        [e setBytes:&lp length:sizeof(lp) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake((pr.N + 63u) / 64u, (M + bm - 1u) / bm, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    // H4: M=4 blocks use the X-sharing row-tile GEMV (R=32 rows/TG, 8 lanes/row, X K-tile
    // staged in threadgroup memory); M=1..3 keep the original low-overhead scalar kernels.
    const uint32_t R = 32u;
    uint32_t done = 0u;
    for (uint32_t bi = 0u; bi < nb; ++bi) {
        const uint32_t bs = bs_list[bi];
        const uint32_t m0 = row0 + done;
        if (bs == 4u) {
            Q35LinearParams lp{4u, pr.N, pr.K, ng};
            [e setComputePipelineState:ps.q2_xs4];
            [e setBuffer:x offset:NSUInteger(m0) * pr.K * 2 atIndex:0]; [e setBuffer:pr.w offset:0 atIndex:1];
            [e setBuffer:pr.s offset:0 atIndex:2];
            [e setBuffer:y offset:NSUInteger(m0) * pr.N * 2 atIndex:3];
            [e setBuffer:gs offset:NSUInteger(m0) * ng * 4 atIndex:4]; [e setBytes:&lp length:sizeof(lp) atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake((pr.N + R - 1u) / R, 1, 1) threadsPerThreadgroup:MTLSizeMake(R * 8u, 1, 1)];
        } else {
            Q35LinearParams lp{bs, pr.N, pr.K, ng};
            id<MTLComputePipelineState> p = (bs == 1u) ? ps.q2_m1 : (bs == 2u) ? ps.q2_m2 : ps.q2_m3;
            [e setComputePipelineState:p];
            [e setBuffer:x offset:NSUInteger(m0) * pr.K * 2 atIndex:0]; [e setBuffer:pr.w offset:0 atIndex:1];
            [e setBuffer:pr.s offset:0 atIndex:2];
            [e setBuffer:y offset:NSUInteger(m0) * pr.N * 2 atIndex:3];
            [e setBuffer:gs offset:NSUInteger(m0) * ng * 4 atIndex:4]; [e setBytes:&lp length:sizeof(lp) atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake((pr.N + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
        done += bs;
    }
}

// H2: fused norm/fwht/quant + pre-quantized W8A8 GEMM helpers (exact same dispatches
// as enc_q2's int8 branch, minus the separate quantize dispatch).
static void enc_q2_preq(id<MTLComputeCommandEncoder> e, const Q35Psos& ps, id<MTLBuffer> xq, id<MTLBuffer> sx,
                        const Q2Proj& pr, id<MTLBuffer> y, uint32_t M) {
    const uint32_t ng = pr.K >> 7;
    if (q35_slab_ok(ps, pr, M)) { enc_slab_gemm_path(e, ps, xq, sx, pr, y, M); return; }
    Q35LinearParams lpi{M, pr.N, pr.K, ng};
    if (pr.b243) {
        [e setComputePipelineState:ps.q2_b243_int8_mpp];
        [e setBuffer:xq offset:0 atIndex:0]; [e setBuffer:sx offset:0 atIndex:1];
        [e setBuffer:pr.sma offset:0 atIndex:2];
        [e setBuffer:pr.wa offset:0 atIndex:3]; [e setBuffer:pr.wb offset:0 atIndex:4];
        [e setBuffer:pr.s offset:0 atIndex:5];
        [e setBuffer:y offset:0 atIndex:6]; [e setBytes:&lpi length:sizeof(lpi) atIndex:7];
        [e setBuffer:g_b243_code_lut offset:0 atIndex:8];
        [e dispatchThreadgroups:MTLSizeMake((pr.N + 127u) / 128u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    [e setComputePipelineState:ps.q2_int8_mpp];
    [e setBuffer:xq offset:0 atIndex:0]; [e setBuffer:sx offset:0 atIndex:1];
    [e setBuffer:pr.sma offset:0 atIndex:2];
    [e setBuffer:pr.w offset:0 atIndex:3]; [e setBuffer:pr.s offset:0 atIndex:4];
    [e setBuffer:y offset:0 atIndex:5]; [e setBytes:&lpi length:sizeof(lpi) atIndex:6];
    [e dispatchThreadgroups:MTLSizeMake((pr.N + 127u) / 128u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void enc_fused_norm_q(id<MTLComputeCommandEncoder> e, const Q35Psos& ps,
                             id<MTLBuffer> x, id<MTLBuffer> r, id<MTLBuffer> w, id<MTLBuffer> signs,
                             id<MTLBuffer> xq, id<MTLBuffer> sx, id<MTLBuffer> gs, id<MTLBuffer> norm_out,
                             uint32_t M, uint32_t D, uint32_t flags, float eps, float inv_sqrt_b) {
    Q35FusedParams fp{M, D, flags, 0u, inv_sqrt_b, eps, 0.0f, 0.0f};
    [e setComputePipelineState:ps.fused_norm_nb5];
    [e setBuffer:x offset:0 atIndex:0]; [e setBuffer:r offset:0 atIndex:1];
    [e setBuffer:w offset:0 atIndex:2]; [e setBuffer:signs offset:0 atIndex:3];
    [e setBuffer:xq offset:0 atIndex:4]; [e setBuffer:sx offset:0 atIndex:5];
    [e setBuffer:gs offset:0 atIndex:6]; [e setBuffer:norm_out offset:0 atIndex:7];
    [e setBytes:&fp length:sizeof(fp) atIndex:8];
    [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void enc_fused_fwht_q(id<MTLComputeCommandEncoder> e, const Q35Psos& ps, id<MTLBuffer> x,
                             id<MTLBuffer> signs, id<MTLBuffer> xq, id<MTLBuffer> sx, id<MTLBuffer> gs,
                             uint32_t M, uint32_t D, float inv_sqrt_b) {
    Q35FusedParams fp{M, D, 0u, 0u, inv_sqrt_b, 0.0f, 0.0f, 0.0f};
    [e setComputePipelineState:(D == 6144u) ? ps.fused_fwht_nb6 : ps.fused_fwht_nb5];
    [e setBuffer:x offset:0 atIndex:0]; [e setBuffer:signs offset:0 atIndex:1];
    [e setBuffer:xq offset:0 atIndex:2]; [e setBuffer:sx offset:0 atIndex:3];
    [e setBuffer:gs offset:0 atIndex:4]; [e setBytes:&fp length:sizeof(fp) atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void enc_fused_swiglu_q(id<MTLComputeCommandEncoder> e, const Q35Psos& ps, id<MTLBuffer> gu,
                               id<MTLBuffer> signs, id<MTLBuffer> xq, id<MTLBuffer> sx, id<MTLBuffer> gs,
                               uint32_t M, uint32_t Dff, float inv_sqrt_b) {
    Q35FusedParams fp{M, Dff, 0u, 0u, inv_sqrt_b, 0.0f, 0.0f, 0.0f};
    [e setComputePipelineState:ps.fused_swiglu_nb17];
    [e setBuffer:gu offset:0 atIndex:0]; [e setBuffer:signs offset:0 atIndex:1];
    [e setBuffer:xq offset:0 atIndex:2]; [e setBuffer:sx offset:0 atIndex:3];
    [e setBuffer:gs offset:0 atIndex:4]; [e setBytes:&fp length:sizeof(fp) atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void enc_q2_pair(id<MTLComputeCommandEncoder> e, const Q35Psos& ps, id<MTLBuffer> x, id<MTLBuffer> gs,
                        id<MTLBuffer> xq, id<MTLBuffer> sx, const Q2Proj& pr1, id<MTLBuffer> y1,
                        const Q2Proj& pr2, id<MTLBuffer> y2, uint32_t M, bool prefill_fp16 = false,
                        bool exact_rows = false, uint32_t row0 = 0) {
    if (pr1.b243 || pr2.b243) {
        if (!pr1.b243 || !pr2.b243 || pr1.K != pr2.K)
            throw std::runtime_error("BQ350002 Base-243: pair kernel requires matched Base-243 projections");
        // W7-T1 + W7-T2 + W9-1 H1b + W9-5: single-pass M=5..16 (narrow MPP M=6..16 or exact scalar).
        if (exact_rows && row0 == 0u && M >= 5u && M <= 16u &&
            (M >= 9u || b243_mt_single_enabled() ||
             (M >= 6u && !g_batch_exact_scalar && !g_m8_scalar_verify && ps.q2_mpp_v2_m8 != nil))) {
            enc_q2(e, ps, x, gs, xq, sx, pr1, y1, M, prefill_fp16, true, 0u);
            enc_q2(e, ps, x, gs, xq, sx, pr2, y2, M, prefill_fp16, true, 0u);
            return;
        }
        const bool blocks = exact_rows || (M >= 1u && M <= 3u);
        if (blocks) {
            uint32_t bs_list[4]; uint32_t nb = 0u;
            if (exact_rows) nb = q35_block_schedule(M, bs_list);
            else { bs_list[0] = M; nb = 1u; }
            uint32_t done = 0u;
            for (uint32_t bi = 0u; bi < nb; ++bi) {
                const uint32_t bs = bs_list[bi];
                const uint32_t m0 = row0 + done;
                if (bs == 4u) {
                    enc_q2(e, ps, x, gs, xq, sx, pr1, y1, 4u, prefill_fp16, exact_rows, m0);
                    enc_q2(e, ps, x, gs, xq, sx, pr2, y2, 4u, prefill_fp16, exact_rows, m0);
                } else {
                    const uint32_t ng = pr1.K >> 7;
                    Q35LinearParams lp{bs, pr1.N, pr1.K, ng};
                    uint32_t N2 = pr2.N;
                    uint32_t n_tg = (pr1.N + pr2.N + 7u) / 8u;
                    id<MTLComputePipelineState> p = (bs == 1u) ? ps.q2_b243_pair_m1
                        : (bs == 2u) ? ps.q2_b243_pair_m2 : ps.q2_b243_pair_m3;
                    if (b243_r2_enabled() && bs == 3u) {
                        id<MTLComputePipelineState> rp = ps.q2_b243_pair_m3_r2;
                        if (rp != nil) { p = rp; n_tg = (pr1.N + pr2.N + 15u) / 16u; }
                    }
                    [e setComputePipelineState:p];
                    [e setBuffer:x offset:NSUInteger(m0) * pr1.K * 2 atIndex:0];
                    [e setBuffer:pr1.wa offset:0 atIndex:1]; [e setBuffer:pr1.wb offset:0 atIndex:2];
                    [e setBuffer:pr1.s offset:0 atIndex:3];
                    [e setBuffer:y1 offset:NSUInteger(m0) * pr1.N * 2 atIndex:4];
                    [e setBuffer:pr2.wa offset:0 atIndex:5]; [e setBuffer:pr2.wb offset:0 atIndex:6];
                    [e setBuffer:pr2.s offset:0 atIndex:7];
                    [e setBuffer:y2 offset:NSUInteger(m0) * pr2.N * 2 atIndex:8];
                    [e setBuffer:gs offset:NSUInteger(m0) * ng * 4 atIndex:9];
                    [e setBytes:&lp length:sizeof(lp) atIndex:10];
                    [e setBytes:&N2 length:sizeof(N2) atIndex:11];
                    [e setBuffer:g_b243_lut offset:0 atIndex:12];
                    [e dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
                done += bs;
            }
            return;
        }
        enc_q2(e, ps, x, gs, xq, sx, pr1, y1, M, prefill_fp16, exact_rows, row0);
        enc_q2(e, ps, x, gs, xq, sx, pr2, y2, M, prefill_fp16, exact_rows, row0);
        return;
    }
    // W9-1 H1b + W9-5: v1 narrow MPP matmul2d for M=5..16 (or M=9..16 scalar fallback via enc_q2).
    if (exact_rows && row0 == 0u && M >= 5u && M <= 16u &&
        (M >= 9u || (!g_batch_exact_scalar && !g_m8_scalar_verify &&
                     ps.q2_mpp_v1_m8 != nil && (pr1.N & 31u) == 0u && (pr2.N & 31u) == 0u && g_v1_int2_lut != nil))) {
        enc_q2(e, ps, x, gs, xq, sx, pr1, y1, M, prefill_fp16, true, 0u);
        enc_q2(e, ps, x, gs, xq, sx, pr2, y2, M, prefill_fp16, true, 0u);
        return;
    }
    // W7-T3: v1 single-pass exact M=6/8 GEMV for each projection (one weight pass).
    if (exact_rows && row0 == 0u && (M == 6u || M == 8u) && ps.q2_m6 != nil && ps.q2_m8 != nil) {
        enc_q2(e, ps, x, gs, xq, sx, pr1, y1, M, prefill_fp16, true, 0u);
        enc_q2(e, ps, x, gs, xq, sx, pr2, y2, M, prefill_fp16, true, 0u);
        return;
    }
    if (!prefill_fp16 && (exact_rows || (M >= 1u && M <= 3u)) && pr1.K == pr2.K) {
        uint32_t bs_list[4]; uint32_t nb = 0u;
        if (exact_rows) nb = q35_block_schedule(M, bs_list);
        else { bs_list[0] = M; nb = 1u; }
        if (!exact_rows || nb == 1u) {
            if (M <= 3u) {
                const uint32_t ng = pr1.K >> 7;
                Q35LinearParams lp{M, pr1.N, pr1.K, ng};
                uint32_t N2 = pr2.N;
                id<MTLComputePipelineState> p = (M == 1u) ? ps.q2_pair_m1 : (M == 2u) ? ps.q2_pair_m2 : ps.q2_pair_m3;
                const uint32_t n_tg = (pr1.N + pr2.N + 7u) / 8u;
                [e setComputePipelineState:p];
                [e setBuffer:x offset:NSUInteger(row0) * pr1.K * 2 atIndex:0];
                [e setBuffer:pr1.w offset:0 atIndex:1]; [e setBuffer:pr1.s offset:0 atIndex:2];
                [e setBuffer:y1 offset:NSUInteger(row0) * pr1.N * 2 atIndex:3];
                [e setBuffer:pr2.w offset:0 atIndex:4]; [e setBuffer:pr2.s offset:0 atIndex:5];
                [e setBuffer:y2 offset:NSUInteger(row0) * pr2.N * 2 atIndex:6];
                [e setBuffer:gs offset:NSUInteger(row0) * ng * 4 atIndex:7];
                [e setBytes:&lp length:sizeof(lp) atIndex:8];
                [e setBytes:&N2 length:sizeof(N2) atIndex:9];
                [e dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                return;
            }
        }
        uint32_t done = 0u;
        for (uint32_t bi = 0u; bi < nb; ++bi) {
            const uint32_t bs = bs_list[bi];
            const uint32_t m0 = row0 + done;
            if (bs == 4u) {
                enc_q2(e, ps, x, gs, xq, sx, pr1, y1, 4u, prefill_fp16, exact_rows, m0);
                enc_q2(e, ps, x, gs, xq, sx, pr2, y2, 4u, prefill_fp16, exact_rows, m0);
            } else {
                const uint32_t ng = pr1.K >> 7;
                Q35LinearParams lp{bs, pr1.N, pr1.K, ng};
                uint32_t N2 = pr2.N;
                id<MTLComputePipelineState> p = (bs == 1u) ? ps.q2_pair_m1 : (bs == 2u) ? ps.q2_pair_m2 : ps.q2_pair_m3;
                const uint32_t n_tg = (pr1.N + pr2.N + 7u) / 8u;
                [e setComputePipelineState:p];
                [e setBuffer:x offset:NSUInteger(m0) * pr1.K * 2 atIndex:0];
                [e setBuffer:pr1.w offset:0 atIndex:1]; [e setBuffer:pr1.s offset:0 atIndex:2];
                [e setBuffer:y1 offset:NSUInteger(m0) * pr1.N * 2 atIndex:3];
                [e setBuffer:pr2.w offset:0 atIndex:4]; [e setBuffer:pr2.s offset:0 atIndex:5];
                [e setBuffer:y2 offset:NSUInteger(m0) * pr2.N * 2 atIndex:6];
                [e setBuffer:gs offset:NSUInteger(m0) * ng * 4 atIndex:7];
                [e setBytes:&lp length:sizeof(lp) atIndex:8];
                [e setBytes:&N2 length:sizeof(N2) atIndex:9];
                [e dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
            done += bs;
        }
        return;
    }
    enc_q2(e, ps, x, gs, xq, sx, pr1, y1, M, prefill_fp16, exact_rows, row0);
    enc_q2(e, ps, x, gs, xq, sx, pr2, y2, M, prefill_fp16, exact_rows, row0);
}

static void enc_norm_off(id<MTLComputeCommandEncoder> e, const Q35Psos& ps,
                         id<MTLBuffer> y, NSUInteger y_off, id<MTLBuffer> r, NSUInteger r_off,
                         id<MTLBuffer> w, id<MTLBuffer> out, NSUInteger out_off,
                         uint32_t M, uint32_t D, float eps) {
    Q35NormParams np{M, D, eps, 0};
    if (r) {
        [e setComputePipelineState:ps.fused_add_rms];
        [e setBuffer:y offset:y_off atIndex:0]; [e setBuffer:r offset:r_off atIndex:1];
        [e setBuffer:w offset:0 atIndex:2]; [e setBuffer:out offset:out_off atIndex:3];
        [e setBytes:&np length:sizeof(np) atIndex:4];
    } else {
        [e setComputePipelineState:ps.rms];
        [e setBuffer:y offset:y_off atIndex:0]; [e setBuffer:w offset:0 atIndex:1];
        [e setBuffer:out offset:out_off atIndex:2]; [e setBytes:&np length:sizeof(np) atIndex:3];
    }
    [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void enc_norm(id<MTLComputeCommandEncoder> e, const Q35Psos& ps, id<MTLBuffer> y, id<MTLBuffer> r,
                     id<MTLBuffer> w, id<MTLBuffer> out, uint32_t M, uint32_t D, float eps) {
    enc_norm_off(e, ps, y, 0, r, 0, w, out, 0, M, D, eps);
}

// H8: split count for head-group Split-KV stage1 (adaptive by context length).
static inline uint32_t q35_split_n(uint32_t pos) { (void)pos; return 32u; }

// W6-T2: multi-slot KV cache layout is slot-major [n_slots][max_seq+128][nkv][hd] FP16,
// so slot 0 starts at byte offset 0 (existing single-slot/snapshot addressing unchanged)
// and slot s is addressed by binding k_cache/v_cache at byte offset s*slot_bytes. Every
// kernel below is unchanged: the bound base pointer simply becomes the slot slice.
static void enc_q35_attn(id<MTLComputeCommandEncoder> e, const Q35Psos& ps, const Bq35Header& hdr,
                         const Q35Layer& ly, id<MTLBuffer> qkv, id<MTLBuffer> attn_out,
                         uint32_t M, uint32_t pos, uint32_t max_seq,
                         id<MTLBuffer> q_rot, id<MTLBuffer> part, NSUInteger kv_off = 0) {
    const uint32_t qkv_stride = hdr.nh * 512u + 2u * hdr.nkv * 256u;
    const uint32_t o_stride   = hdr.nh * 256u;
    if (M >= 8u) {
        Q35AttnParams ap{M, hdr.nh, hdr.nkv, hdr.hd, hdr.rotary_dim, pos, max_seq, 0u,
                         hdr.eps, hdr.rope_theta, 1.0f / std::sqrt(float(hdr.hd)), 0.0f};
        [e setComputePipelineState:ps.attn_kv];
        [e setBuffer:qkv offset:0 atIndex:0];
        [e setBuffer:ly.k_cache offset:kv_off atIndex:1]; [e setBuffer:ly.v_cache offset:kv_off atIndex:2];
        [e setBuffer:ly.k_norm offset:0 atIndex:3];
        [e setBytes:&ap length:sizeof(ap) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(hdr.nkv, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (hdr.hd == 256u && hdr.rotary_dim == 64u && ps.attn_prefill_mpp != nil && ps.attn_qrot_pre != nil) {
            // H3a: MPP FP16 tiled causal FlashAttention (BQ=32, BK=64, 4 SG). Q prolog -> Qrot scratch.
            [e setComputePipelineState:ps.attn_qrot_pre];
            [e setBuffer:qkv offset:0 atIndex:0];
            [e setBuffer:q_rot offset:0 atIndex:1];
            [e setBuffer:ly.q_norm offset:0 atIndex:2];
            [e setBytes:&ap length:sizeof(ap) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake(hdr.nh, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [e setComputePipelineState:ps.attn_prefill_mpp];
            [e setBuffer:qkv offset:0 atIndex:0];
            [e setBuffer:ly.k_cache offset:kv_off atIndex:1]; [e setBuffer:ly.v_cache offset:kv_off atIndex:2];
            [e setBuffer:attn_out offset:0 atIndex:3];
            [e setBuffer:q_rot offset:0 atIndex:4];
            [e setBytes:&ap length:sizeof(ap) atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake((M + 15u) / 16u, hdr.nh, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        const bool use_bq16 = (hdr.hd == 256u && hdr.rotary_dim == 64u && ps.attn_prefill16 != nil);
        [e setComputePipelineState:use_bq16 ? ps.attn_prefill16 : ps.attn_prefill];
        [e setBuffer:qkv offset:0 atIndex:0];
        [e setBuffer:ly.k_cache offset:kv_off atIndex:1]; [e setBuffer:ly.v_cache offset:kv_off atIndex:2];
        [e setBuffer:attn_out offset:0 atIndex:3];
        [e setBuffer:ly.q_norm offset:0 atIndex:4]; [e setBuffer:ly.k_norm offset:0 atIndex:5];
        [e setBytes:&ap length:sizeof(ap) atIndex:6];
        const uint32_t bq = use_bq16 ? 8u : 4u;
        [e dispatchThreadgroups:MTLSizeMake(hdr.nh, (M + bq - 1u) / bq, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    if (M <= 4u && hdr.hd == 256u && hdr.nkv > 0u && pos >= 256u) {
        Q35AttnParams ap{M, hdr.nh, hdr.nkv, hdr.hd, hdr.rotary_dim, pos, max_seq, 0u,
                         hdr.eps, hdr.rope_theta, 1.0f / std::sqrt(float(hdr.hd)), 0.0f};
        [e setComputePipelineState:ps.attn_prep];
        [e setBuffer:qkv offset:0 atIndex:0];
        [e setBuffer:ly.k_cache offset:kv_off atIndex:1]; [e setBuffer:ly.v_cache offset:kv_off atIndex:2];
        [e setBuffer:q_rot offset:0 atIndex:3];
        [e setBuffer:ly.q_norm offset:0 atIndex:4]; [e setBuffer:ly.k_norm offset:0 atIndex:5];
        [e setBytes:&ap length:sizeof(ap) atIndex:6];
        [e dispatchThreadgroups:MTLSizeMake(hdr.nh, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        const bool use_mh = (hdr.nh == 6u * hdr.nkv && ps.split_mh1 != nil);
        const uint32_t nsplits = use_mh ? q35_split_n(pos) : 16u;
        if (use_mh) {
            // Exact parity: MT=2..4 shared-KV Split-KV templates can differ from mh1
            // by a 1-ULP FMA-contraction/reduction rounding on near-tie tokens (CLI base
            // M=1 vs MTP K=2 verify near-tie "4"/"5"). Run each verify row through the
            // exact mh1 template (same kernel/arithmetic as base M=1) and keep the
            // existing [M, nh, nsplits, 260] part layout consumed by the M-row reduce.
            for (uint32_t mm = 0u; mm < M; ++mm) {
                Q35AttnParams pm = ap; pm.M = 1u; pm.pos = pos + mm;
                [e setComputePipelineState:ps.split_mh1];
                [e setBuffer:q_rot offset:NSUInteger(mm) * hdr.nh * hdr.hd * 2u atIndex:0];
                [e setBuffer:ly.k_cache offset:kv_off atIndex:1]; [e setBuffer:ly.v_cache offset:kv_off atIndex:2];
                [e setBuffer:part offset:NSUInteger(mm) * hdr.nh * nsplits * 260u * 4u atIndex:3];
                [e setBytes:&pm length:sizeof(pm) atIndex:4];
                const uint32_t ns = nsplits;
                [e setBytes:&ns length:sizeof(ns) atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake(hdr.nkv, nsplits, 1) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];
            }
        } else {
            [e setComputePipelineState:(M == 1u) ? ps.split_stage1
                                  : (M == 2u) ? ps.split_stage1_b2
                                  : (M == 3u) ? ps.split_stage1_b3 : ps.split_stage1_b4];
            [e setBuffer:q_rot offset:0 atIndex:0];
            [e setBuffer:ly.k_cache offset:kv_off atIndex:1]; [e setBuffer:ly.v_cache offset:kv_off atIndex:2];
            [e setBuffer:part offset:0 atIndex:3];
            [e setBytes:&ap length:sizeof(ap) atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake(hdr.nh, 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        const bool red32 = (nsplits == 32u && ps.split_reduce32 != nil);
        [e setComputePipelineState:red32 ? ps.split_reduce32 : ps.split_reduce];
        [e setBuffer:part offset:0 atIndex:0];
        [e setBuffer:qkv offset:0 atIndex:1];
        [e setBuffer:attn_out offset:0 atIndex:2];
        const uint32_t nh = hdr.nh, mv = M, stride = qkv_stride, ns_r = nsplits;
        [e setBytes:&nh length:sizeof(nh) atIndex:3];
        [e setBytes:&mv length:sizeof(mv) atIndex:4];
        [e setBytes:&stride length:sizeof(stride) atIndex:5];
        if (!red32) [e setBytes:&ns_r length:sizeof(ns_r) atIndex:6];
        [e dispatchThreadgroups:MTLSizeMake(hdr.nh, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        return;
    }
    [e setComputePipelineState:ps.full_attn];
    for (uint32_t m = 0; m < M; ++m) {
        Q35AttnParams ap{1u, hdr.nh, hdr.nkv, hdr.hd, hdr.rotary_dim, pos + m, max_seq, 0u,
                         hdr.eps, hdr.rope_theta, 1.0f / std::sqrt(float(hdr.hd)), 0.0f};
        [e setBuffer:qkv offset:NSUInteger(m) * qkv_stride * 2 atIndex:0];
        [e setBuffer:ly.k_cache offset:kv_off atIndex:1]; [e setBuffer:ly.v_cache offset:kv_off atIndex:2];
        [e setBuffer:attn_out offset:NSUInteger(m) * o_stride * 2 atIndex:3];
        [e setBuffer:ly.q_norm offset:0 atIndex:4]; [e setBuffer:ly.k_norm offset:0 atIndex:5];
        [e setBytes:&ap length:sizeof(ap) atIndex:6];
        [e dispatchThreadgroups:MTLSizeMake(hdr.nh, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

// W6-T2: per-slot batched FullAttn for B=2..4 independent sequences (one query token per
// row b at position positions[b] with its own KV slice slot_ids[b], ZERO cross-slot
// attention/state sharing). Layout [n_slots][max_seq+128][nkv][hd] halfs, kv_slot_halfs =
// (max_seq+128)*nkv*hd. Rows at pos >= 256 use the per-slot head-group Split-KV path
// (qwen35_attn_prep_batched + qwen35_split_kv_stage1_slot_mh + qwen35_split_kv_reduce_s32
// with M=B), exactly matching the B=1 kernel choice; if any row is at pos < 256 (where B=1
// uses scalar qwen35_full_attn) all rows use per-row qwen35_full_attn on their own slot
// slice so the arithmetic matches the B=1 base path token-for-token.
static void enc_q35_attn_batched(id<MTLComputeCommandEncoder> e, const Q35Psos& ps, const Bq35Header& hdr,
                                 const Q35Layer& ly, id<MTLBuffer> qkv, id<MTLBuffer> attn_out,
                                 uint32_t B, const uint32_t* slot_ids, const uint32_t* positions,
                                 uint32_t max_seq, uint32_t kv_slot_halfs,
                                 id<MTLBuffer> q_rot, id<MTLBuffer> part,
                                 bool concurrent_enc = false) {
    const uint32_t qkv_stride = hdr.nh * 512u + 2u * hdr.nkv * 256u;
    const uint32_t o_stride   = hdr.nh * 256u;
    const NSUInteger slot_bytes = NSUInteger(kv_slot_halfs) * 2u;
    const bool split_hw = (hdr.hd == 256u && hdr.nkv > 0u && hdr.nh == 6u * hdr.nkv &&
                           ps.attn_prep_batched != nil && ps.split_slot_mh != nil && ps.split_reduce32 != nil);
    bool all_long = split_hw, all_short = true;
    for (uint32_t b = 0u; b < B; ++b) {
        if (positions[b] < 256u) all_long = false;
        else all_short = false;
    }
    if (all_long || (split_hw && !all_short)) {
        // W7-T2 + W9-5: per-row slot/position metadata up to B=16 (constant uint[16]).
        uint32_t sid[16] = {0}, posv[16] = {0};
        for (uint32_t b = 0u; b < B && b < 16u; ++b) { sid[b] = slot_ids[b]; posv[b] = positions[b]; }
        Q35AttnParams ap{B, hdr.nh, hdr.nkv, hdr.hd, hdr.rotary_dim, 0u, max_seq, kv_slot_halfs,
                         hdr.eps, hdr.rope_theta, 1.0f / std::sqrt(float(hdr.hd)), 0.0f};
        [e setComputePipelineState:ps.attn_prep_batched];
        [e setBuffer:qkv offset:0 atIndex:0];
        [e setBuffer:ly.k_cache offset:0 atIndex:1]; [e setBuffer:ly.v_cache offset:0 atIndex:2];
        [e setBuffer:q_rot offset:0 atIndex:3];
        [e setBuffer:ly.q_norm offset:0 atIndex:4]; [e setBuffer:ly.k_norm offset:0 atIndex:5];
        [e setBytes:&ap length:sizeof(ap) atIndex:6];
        [e setBytes:sid length:sizeof(sid) atIndex:7];
        [e setBytes:posv length:sizeof(posv) atIndex:8];
        [e dispatchThreadgroups:MTLSizeMake(hdr.nh, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (concurrent_enc) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        const uint32_t nsplits = q35_split_n(positions[0]);
        [e setComputePipelineState:ps.split_slot_mh];
        [e setBuffer:q_rot offset:0 atIndex:0];
        [e setBuffer:ly.k_cache offset:0 atIndex:1]; [e setBuffer:ly.v_cache offset:0 atIndex:2];
        [e setBuffer:part offset:0 atIndex:3];
        [e setBytes:&ap length:sizeof(ap) atIndex:4];
        [e setBytes:&nsplits length:sizeof(nsplits) atIndex:5];
        [e setBytes:sid length:sizeof(sid) atIndex:6];
        [e setBytes:posv length:sizeof(posv) atIndex:7];
        [e dispatchThreadgroups:MTLSizeMake(hdr.nkv, nsplits, B) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];
        if (concurrent_enc) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [e setComputePipelineState:ps.split_reduce32];
        [e setBuffer:part offset:0 atIndex:0];
        [e setBuffer:qkv offset:0 atIndex:1];
        [e setBuffer:attn_out offset:0 atIndex:2];
        const uint32_t nh = hdr.nh, mv = B, stride = qkv_stride;
        [e setBytes:&nh length:sizeof(nh) atIndex:3];
        [e setBytes:&mv length:sizeof(mv) atIndex:4];
        [e setBytes:&stride length:sizeof(stride) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake(hdr.nh, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        if (all_long) return;
        if (concurrent_enc) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        // Mixed batch: rows at pos < 256 must use the exact B=1 scalar qwen35_full_attn
        // path (same kernel/arithmetic as the base M=1 decode); re-run those rows after
        // the Split-KV pass so their K/V append + attn_out overwrite the Split-KV result.
    }
    [e setComputePipelineState:ps.full_attn];
    for (uint32_t b = 0u; b < B; ++b) {
        if (split_hw && !all_short && positions[b] >= 256u) continue;
        Q35AttnParams ap{1u, hdr.nh, hdr.nkv, hdr.hd, hdr.rotary_dim, positions[b], max_seq, 0u,
                         hdr.eps, hdr.rope_theta, 1.0f / std::sqrt(float(hdr.hd)), 0.0f};
        const NSUInteger kvb = slot_bytes * NSUInteger(slot_ids[b]);
        [e setBuffer:qkv offset:NSUInteger(b) * qkv_stride * 2 atIndex:0];
        [e setBuffer:ly.k_cache offset:kvb atIndex:1]; [e setBuffer:ly.v_cache offset:kvb atIndex:2];
        [e setBuffer:attn_out offset:NSUInteger(b) * o_stride * 2 atIndex:3];
        [e setBuffer:ly.q_norm offset:0 atIndex:4]; [e setBuffer:ly.k_norm offset:0 atIndex:5];
        [e setBytes:&ap length:sizeof(ap) atIndex:6];
        [e dispatchThreadgroups:MTLSizeMake(hdr.nh, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

// W7-T3: paired per-slot batched FullAttn for the K=1 speculative verify (2 causal rows
// per slot: row 2p at base_pos[p], row 2p+1 at base_pos[p]+1, same KV slice slot_ids[p]).
// Long pairs (base_pos >= 256) use the 8-row prep + paired-slot Split-KV stage1 with the
// per-pair chunk=ceil((base_pos+2)/32) and per-row causal bound matching the B=1 M=2
// verify kernel qwen35_split_kv_stage1_mh2 row-for-row; short pairs (base_pos < 256) use
// the exact scalar qwen35_full_attn per row (matching the B=1 verify path decision, which
// tests the base position, not the individual row position).
static void enc_q35_attn_batched_pair(id<MTLComputeCommandEncoder> e, const Q35Psos& ps, const Bq35Header& hdr,
                                      const Q35Layer& ly, id<MTLBuffer> qkv, id<MTLBuffer> attn_out,
                                      uint32_t npairs, const uint32_t* row_slots, const uint32_t* row_pos,
                                      uint32_t max_seq, uint32_t kv_slot_halfs,
                                      id<MTLBuffer> q_rot, id<MTLBuffer> part,
                                      bool concurrent_enc = false) {
    const uint32_t M = 2u * npairs;
    const uint32_t qkv_stride = hdr.nh * 512u + 2u * hdr.nkv * 256u;
    const uint32_t o_stride   = hdr.nh * 256u;
    const NSUInteger slot_bytes = NSUInteger(kv_slot_halfs) * 2u;
    const bool split_hw = (hdr.hd == 256u && hdr.nkv > 0u && hdr.nh == 6u * hdr.nkv &&
                           ps.attn_prep_batched8 != nil && ps.split_pair_slot_mh != nil && ps.split_reduce32 != nil);
    bool any_long = false, any_short = false;
    for (uint32_t p = 0u; p < npairs; ++p) {
        if (row_pos[2u * p] >= 256u) any_long = true;
        else any_short = true;
    }
    if (split_hw && any_long) {
        uint32_t rs[32] = {0};
        for (uint32_t r = 0u; r < M && r < 16u; ++r) { rs[r] = row_slots[r]; rs[16u + r] = row_pos[r]; }
        Q35AttnParams ap{M, hdr.nh, hdr.nkv, hdr.hd, hdr.rotary_dim, 0u, max_seq, kv_slot_halfs,
                         hdr.eps, hdr.rope_theta, 1.0f / std::sqrt(float(hdr.hd)), 0.0f};
        [e setComputePipelineState:ps.attn_prep_batched8];
        [e setBuffer:qkv offset:0 atIndex:0];
        [e setBuffer:ly.k_cache offset:0 atIndex:1]; [e setBuffer:ly.v_cache offset:0 atIndex:2];
        [e setBuffer:q_rot offset:0 atIndex:3];
        [e setBuffer:ly.q_norm offset:0 atIndex:4]; [e setBuffer:ly.k_norm offset:0 atIndex:5];
        [e setBytes:&ap length:sizeof(ap) atIndex:6];
        [e setBytes:rs length:sizeof(rs) atIndex:7];
        [e dispatchThreadgroups:MTLSizeMake(hdr.nh, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (concurrent_enc) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        const uint32_t nsplits = q35_split_n(row_pos[0]);
        [e setComputePipelineState:ps.split_pair_slot_mh];
        [e setBuffer:q_rot offset:0 atIndex:0];
        [e setBuffer:ly.k_cache offset:0 atIndex:1]; [e setBuffer:ly.v_cache offset:0 atIndex:2];
        [e setBuffer:part offset:0 atIndex:3];
        [e setBytes:&ap length:sizeof(ap) atIndex:4];
        [e setBytes:&nsplits length:sizeof(nsplits) atIndex:5];
        [e setBytes:rs length:sizeof(rs) atIndex:6];
        [e dispatchThreadgroups:MTLSizeMake(hdr.nkv, nsplits, M) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];
        if (concurrent_enc) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [e setComputePipelineState:ps.split_reduce32];
        [e setBuffer:part offset:0 atIndex:0];
        [e setBuffer:qkv offset:0 atIndex:1];
        [e setBuffer:attn_out offset:0 atIndex:2];
        const uint32_t nh = hdr.nh, mv = M, stride = qkv_stride;
        [e setBytes:&nh length:sizeof(nh) atIndex:3];
        [e setBytes:&mv length:sizeof(mv) atIndex:4];
        [e setBytes:&stride length:sizeof(stride) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake(hdr.nh, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        if (!any_short) return;
        if (concurrent_enc) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    [e setComputePipelineState:ps.full_attn];
    for (uint32_t p = 0u; p < npairs; ++p) {
        if (split_hw && row_pos[2u * p] >= 256u) continue;
        for (uint32_t j = 0u; j < 2u; ++j) {
            const uint32_t r = 2u * p + j;
            const uint32_t rpos = row_pos[r];
            Q35AttnParams ap{1u, hdr.nh, hdr.nkv, hdr.hd, hdr.rotary_dim, rpos, max_seq, 0u,
                             hdr.eps, hdr.rope_theta, 1.0f / std::sqrt(float(hdr.hd)), 0.0f};
            const NSUInteger kvb = slot_bytes * NSUInteger(row_slots[r]);
            [e setBuffer:qkv offset:NSUInteger(r) * qkv_stride * 2 atIndex:0];
            [e setBuffer:ly.k_cache offset:kvb atIndex:1]; [e setBuffer:ly.v_cache offset:kvb atIndex:2];
            [e setBuffer:attn_out offset:NSUInteger(r) * o_stride * 2 atIndex:3];
            [e setBuffer:ly.q_norm offset:0 atIndex:4]; [e setBuffer:ly.k_norm offset:0 atIndex:5];
            [e setBytes:&ap length:sizeof(ap) atIndex:6];
            [e dispatchThreadgroups:MTLSizeMake(hdr.nh, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            if (concurrent_enc && j == 0u) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    }
}

// AsyncReasoning: Zero-Copy Virtual-KV Attention over segmented physical KV pool.
// Stores unrotated K in ly.k_cache and applies partial RoPE at virtual_pos on the fly.
static void enc_q35_attn_vkv(id<MTLComputeCommandEncoder> e, const Q35Psos& ps, const Bq35Header& hdr,
                             const Q35Layer& ly, id<MTLBuffer> qkv, id<MTLBuffer> attn_out,
                             uint32_t M, uint32_t pool_cap, uint32_t multi_worker_mode,
                             uint32_t max_view_len, id<MTLBuffer> views_buf,
                             id<MTLBuffer> q_rot, id<MTLBuffer> part,
                             bool concurrent_enc = false) {
    const uint32_t qkv_stride = hdr.nh * 512u + 2u * hdr.nkv * 256u;
    const bool use_split = (M <= 4u && max_view_len >= 256u &&
                            ps.vkv_split_s1 != nil && ps.split_reduce32 != nil);
    const uint32_t nsplits = use_split ? q35_split_n(max_view_len) : 1u;
    tme::Q35VirtualAttnParams vp{
        M, hdr.nh, hdr.nkv, hdr.hd,
        hdr.rotary_dim, pool_cap, multi_worker_mode, nsplits,
        hdr.eps, hdr.rope_theta, 1.0f / std::sqrt(float(hdr.hd)), 0.0f
    };
    [e setComputePipelineState:ps.vkv_prep];
    [e setBuffer:qkv offset:0 atIndex:0];
    [e setBuffer:ly.k_cache offset:0 atIndex:1];
    [e setBuffer:ly.v_cache offset:0 atIndex:2];
    [e setBuffer:q_rot offset:0 atIndex:3];
    [e setBuffer:ly.q_norm offset:0 atIndex:4];
    [e setBuffer:ly.k_norm offset:0 atIndex:5];
    [e setBuffer:views_buf offset:0 atIndex:6];
    [e setBytes:&vp length:sizeof(vp) atIndex:7];
    [e dispatchThreadgroups:MTLSizeMake(hdr.nh, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    if (concurrent_enc) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    if (use_split) {
        const uint32_t kv_group = hdr.nh / hdr.nkv;
        [e setComputePipelineState:ps.vkv_split_s1];
        [e setBuffer:q_rot offset:0 atIndex:0];
        [e setBuffer:ly.k_cache offset:0 atIndex:1];
        [e setBuffer:ly.v_cache offset:0 atIndex:2];
        [e setBuffer:part offset:0 atIndex:3];
        [e setBuffer:views_buf offset:0 atIndex:4];
        [e setBytes:&vp length:sizeof(vp) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake(hdr.nkv, nsplits, M)
          threadsPerThreadgroup:MTLSizeMake(kv_group * 32u, 1, 1)];
        if (concurrent_enc) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [e setComputePipelineState:ps.split_reduce32];
        [e setBuffer:part offset:0 atIndex:0];
        [e setBuffer:qkv offset:0 atIndex:1];
        [e setBuffer:attn_out offset:0 atIndex:2];
        const uint32_t nh = hdr.nh, mv = M, stride = qkv_stride;
        [e setBytes:&nh length:sizeof(nh) atIndex:3];
        [e setBytes:&mv length:sizeof(mv) atIndex:4];
        [e setBytes:&stride length:sizeof(stride) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake(hdr.nh, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    } else if (M > 4u && multi_worker_mode == 0u && ps.vkv_attn_qtile != nil) {
        [e setComputePipelineState:ps.vkv_attn_qtile];
        [e setBuffer:q_rot offset:0 atIndex:0];
        [e setBuffer:ly.k_cache offset:0 atIndex:1];
        [e setBuffer:ly.v_cache offset:0 atIndex:2];
        [e setBuffer:qkv offset:0 atIndex:3];
        [e setBuffer:attn_out offset:0 atIndex:4];
        [e setBuffer:views_buf offset:0 atIndex:5];
        [e setBytes:&vp length:sizeof(vp) atIndex:6];
        [e dispatchThreadgroups:MTLSizeMake(hdr.nh, (M + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        [e setComputePipelineState:ps.vkv_attn];
        [e setBuffer:q_rot offset:0 atIndex:0];
        [e setBuffer:ly.k_cache offset:0 atIndex:1];
        [e setBuffer:ly.v_cache offset:0 atIndex:2];
        [e setBuffer:qkv offset:0 atIndex:3];
        [e setBuffer:attn_out offset:0 atIndex:4];
        [e setBuffer:views_buf offset:0 atIndex:5];
        [e setBytes:&vp length:sizeof(vp) atIndex:6];
        [e dispatchThreadgroups:MTLSizeMake(hdr.nh, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

// ---------------- T04 prefix-state snapshot / restore ----------------
// Binary snapshot of the complete prefill state of a token prefix: FullAttn KV caches
// (positions 0..prefix_len-1), GDN conv + FP32 SSM state of the current slot, plus
// prefix length / prompt ids / model-shape metadata. Single file, zero deps.
static uint64_t fnv1a64(uint64_t h, const void* data, std::size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (std::size_t i = 0; i < n; ++i) { h ^= uint64_t(p[i]); h *= 1099511628211ULL; }
    return h;
}

// Deterministic lightweight model checkpoint identity: BQ35 header bytes + file size
// + five fixed 512 KiB sample windows spread across the weight file (~2.5 MB read,
// independent of total file size). Cheap relative to loading the 7 GB model.
static uint64_t model_fingerprint(const std::string& model_path, const Bq35Header& hdr) {
    std::ifstream f(model_path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Cannot open model for fingerprint: " + model_path);
    const std::streamoff sz = f.tellg();
    if (sz <= 0) throw std::runtime_error("Empty model file for fingerprint: " + model_path);
    const uint64_t fsize = uint64_t(sz);
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a64(h, &hdr, sizeof(hdr));
    h = fnv1a64(h, &fsize, sizeof(fsize));
    const uint64_t win = 512u * 1024u;
    const uint64_t offs[5] = {0u, fsize / 4u, fsize / 2u, (fsize * 3u) / 4u,
                              (fsize > win) ? (fsize - win) : 0u};
    std::vector<char> buf;
    buf.resize(std::size_t(win));
    for (uint64_t off : offs) {
        const uint64_t avail = (fsize > off) ? std::min<uint64_t>(win, fsize - off) : 0u;
        f.clear();
        f.seekg(std::streamoff(off), std::ios::beg);
        f.read(buf.data(), std::streamsize(avail));
        if (std::size_t(f.gcount()) != std::size_t(avail))
            throw std::runtime_error("Short read hashing model for fingerprint: " + model_path);
        h = fnv1a64(h, buf.data(), std::size_t(avail));
    }
    return h;
}

static std::string hex64(uint64_t v) {
    char b[32];
    std::snprintf(b, sizeof(b), "%016llx", static_cast<unsigned long long>(v));
    return std::string(b);
}

#pragma pack(push, 1)
struct PrefixHeader {
    char     magic[8]; // "B2PFX002"
    uint32_t version;  // 2
    uint32_t num_layers, hidden, inter, nh, nkv, hd;
    uint32_t nk, nv, dk, dv, conv_k, vocab, tie_emb, had_block, rotary_dim;
    float    eps, rope_theta;
    uint32_t prefix_len;
    uint32_t max_seq;
    uint32_t conv_dim;
    uint32_t model_format; // 0 = legacy v2 snapshot (fingerprint only), 1 = BQ350001, 2 = BQ350002
    uint64_t model_fingerprint; // FNV-1a 64 over model header/size/sampled weight bytes
};
#pragma pack(pop)
static_assert(sizeof(PrefixHeader) == 104, "PrefixHeader must be 104 bytes");

// Explicit model-format identity so BQ350001/v1 and BQ350002/v2 snapshots can never
// silently cross-load even if headers/sample windows happened to collide. Stored in
// the former `reserved` word: 0 keeps legacy B2PFX002 snapshots readable (they are
// still guarded by the FNV-1a fingerprint over the BQ35 header + sampled weights).
static uint32_t model_format_tag(const Bq35Header& hdr) {
    if (std::memcmp(hdr.magic, "BQ350001", 8) == 0) return 1u;
    if (std::memcmp(hdr.magic, "BQ350002", 8) == 0) return 2u;
    return 0u;
}
static const char* model_format_name(uint32_t tag) {
    switch (tag) {
        case 1u: return "BQ350001";
        case 2u: return "BQ350002";
        default: return "unknown";
    }
}

static void write_prefix_snapshot(const std::string& path, const Bq35Header& hdr,
                                  const std::vector<Q35Layer>& layers, const std::vector<uint8_t>& flags,
                                  const std::vector<uint32_t>& prompt_ids, uint32_t max_seq, uint32_t prefix_len,
                                  uint64_t model_fp) {
    const uint32_t kd = hdr.nk * hdr.dk, vd = hdr.nv * hdr.dv, conv_dim = 2u * kd + vd;
    PrefixHeader ph{};
    std::memcpy(ph.magic, "B2PFX002", 8);
    ph.version = 2u;
    ph.model_fingerprint = model_fp;
    ph.num_layers = hdr.num_layers; ph.hidden = hdr.hidden; ph.inter = hdr.inter;
    ph.nh = hdr.nh; ph.nkv = hdr.nkv; ph.hd = hdr.hd;
    ph.nk = hdr.nk; ph.nv = hdr.nv; ph.dk = hdr.dk; ph.dv = hdr.dv; ph.conv_k = hdr.conv_k;
    ph.vocab = hdr.vocab; ph.tie_emb = hdr.tie_emb; ph.had_block = hdr.had_block; ph.rotary_dim = hdr.rotary_dim;
    ph.eps = hdr.eps; ph.rope_theta = hdr.rope_theta;
    ph.prefix_len = prefix_len; ph.max_seq = max_seq; ph.conv_dim = conv_dim;
    ph.model_format = model_format_tag(hdr);
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) throw std::runtime_error("Cannot open prefix snapshot for write: " + path);
    ofs.write(reinterpret_cast<const char*>(&ph), sizeof(ph));
    ofs.write(reinterpret_cast<const char*>(flags.data()), std::streamsize(flags.size()));
    ofs.write(reinterpret_cast<const char*>(prompt_ids.data()), std::streamsize(std::size_t(prefix_len) * 4u));
    const std::size_t conv_st = std::size_t(3u) * conv_dim * 2u;
    const std::size_t ssm_st  = std::size_t(hdr.nv) * hdr.dv * hdr.dk * 4u;
    const std::size_t kv_row  = std::size_t(hdr.nkv) * hdr.hd * 2u;
    for (uint32_t i = 0; i < hdr.num_layers; ++i) {
        const auto& ly = layers[i];
        if (flags[i] != 0) {
            const char* cp = static_cast<const char*>(ly.conv_pool.contents) + std::size_t(ly.cur_slot) * conv_st;
            ofs.write(cp, std::streamsize(conv_st));
            const char* sp = static_cast<const char*>(ly.ssm_pool.contents) + std::size_t(ly.cur_slot) * ssm_st;
            ofs.write(sp, std::streamsize(ssm_st));
        } else {
            ofs.write(static_cast<const char*>(ly.k_cache.contents), std::streamsize(kv_row * prefix_len));
            ofs.write(static_cast<const char*>(ly.v_cache.contents), std::streamsize(kv_row * prefix_len));
        }
    }
    ofs.flush();
    if (!ofs) throw std::runtime_error("Write failed for prefix snapshot: " + path);
}

static double file_size_mb(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    return f ? double(f.tellg()) / 1e6 : 0.0;
}

struct PrefixRestoreInfo {
    uint32_t prefix_len = 0;
    double load_ms = 0.0;
    double file_mb = 0.0;
};

static PrefixRestoreInfo load_prefix_snapshot(const std::string& path, const Bq35Header& hdr,
                                              std::vector<Q35Layer>& layers, const std::vector<uint8_t>& flags,
                                              const std::vector<uint32_t>& prompt, uint32_t max_seq,
                                              uint64_t model_fp) {
    const auto t0 = std::chrono::steady_clock::now();
    PrefixRestoreInfo info;
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open prefix snapshot: " + path);
    PrefixHeader ph{};
    ifs.read(reinterpret_cast<char*>(&ph), sizeof(ph));
    if (!ifs) throw std::runtime_error("Truncated prefix snapshot header: " + path);
    if (std::memcmp(ph.magic, "B2PFX002", 8) != 0) {
        if (std::memcmp(ph.magic, "B2PFX001", 8) == 0)
            throw std::runtime_error("Legacy v1 prefix snapshot is unsupported (format v1 has no model fingerprint); regenerate with --save-prefix");
        throw std::runtime_error("Bad prefix snapshot magic");
    }
    if (ph.version != 2u)
        throw std::runtime_error("Unsupported prefix snapshot version " + std::to_string(ph.version) + " (expected v2)");
    const uint32_t kd = hdr.nk * hdr.dk, vd = hdr.nv * hdr.dv, conv_dim = 2u * kd + vd;
    if (ph.num_layers != hdr.num_layers || ph.hidden != hdr.hidden || ph.inter != hdr.inter ||
        ph.nh != hdr.nh || ph.nkv != hdr.nkv || ph.hd != hdr.hd || ph.nk != hdr.nk || ph.nv != hdr.nv ||
        ph.dk != hdr.dk || ph.dv != hdr.dv || ph.conv_k != hdr.conv_k || ph.vocab != hdr.vocab ||
        ph.tie_emb != hdr.tie_emb || ph.had_block != hdr.had_block || ph.rotary_dim != hdr.rotary_dim ||
        ph.conv_dim != conv_dim ||
        std::memcmp(&ph.eps, &hdr.eps, 4) != 0 || std::memcmp(&ph.rope_theta, &hdr.rope_theta, 4) != 0)
        throw std::runtime_error("Prefix snapshot model/shape mismatch");
    const uint32_t cur_format = model_format_tag(hdr);
    if (ph.model_format != 0u) {
        if (ph.model_format > 2u)
            throw std::runtime_error("Unsupported prefix snapshot model format tag " +
                                     std::to_string(ph.model_format) + " (expected BQ350001 or BQ350002); regenerate with --save-prefix");
        if (ph.model_format != cur_format)
            throw std::runtime_error(std::string("Prefix snapshot model format mismatch (snapshot=") +
                                     model_format_name(ph.model_format) + ", current=" + model_format_name(cur_format) +
                                     "); v1/v2 snapshots are not interchangeable, regenerate with --save-prefix");
    }
    if (ph.model_fingerprint != model_fp)
        throw std::runtime_error("Prefix snapshot model fingerprint mismatch (snapshot=" + hex64(ph.model_fingerprint) +
                                 ", current=" + hex64(model_fp) + "); snapshot was saved from a different model/checkpoint, regenerate with --save-prefix");
    std::vector<uint8_t> sflags(hdr.num_layers);
    ifs.read(reinterpret_cast<char*>(sflags.data()), std::streamsize(sflags.size()));
    if (!ifs || sflags != flags) throw std::runtime_error("Prefix snapshot layer flag mismatch");
    const uint32_t plen = ph.prefix_len;
    if (plen == 0u) throw std::runtime_error("Prefix snapshot has empty prefix");
    if (plen > max_seq) throw std::runtime_error("Prefix snapshot length exceeds --max-seq (prefix_len=" +
                                                 std::to_string(plen) + ", max_seq=" + std::to_string(max_seq) + ")");
    if (plen >= prompt.size()) throw std::runtime_error("Prompt must strictly extend the saved prefix (prefix_len=" +
                                                        std::to_string(plen) + ", prompt=" + std::to_string(prompt.size()) + ")");
    std::vector<uint32_t> saved(plen);
    ifs.read(reinterpret_cast<char*>(saved.data()), std::streamsize(std::size_t(plen) * 4u));
    if (!ifs) throw std::runtime_error("Truncated prefix snapshot token ids");
    for (uint32_t i = 0; i < plen; ++i)
        if (saved[i] != prompt[i])
            throw std::runtime_error("Prompt does not begin with saved prefix tokens (mismatch at " + std::to_string(i) + ")");
    const std::size_t conv_st = std::size_t(3u) * conv_dim * 2u;
    const std::size_t ssm_st  = std::size_t(hdr.nv) * hdr.dv * hdr.dk * 4u;
    const std::size_t kv_row  = std::size_t(hdr.nkv) * hdr.hd * 2u;
    for (uint32_t i = 0; i < hdr.num_layers; ++i) {
        auto& ly = layers[i];
        if (flags[i] != 0) {
            if (!ly.conv_pool || !ly.ssm_pool ||
                std::size_t(ly.conv_pool.length) < conv_st || std::size_t(ly.ssm_pool.length) < ssm_st)
                throw std::runtime_error("GDN state buffer too small for prefix snapshot");
            std::memset(ly.conv_pool.contents, 0, ly.conv_pool.length);
            std::memset(ly.ssm_pool.contents, 0, ly.ssm_pool.length);
            ly.cur_slot = 0u;
            ifs.read(static_cast<char*>(ly.conv_pool.contents), std::streamsize(conv_st));
            ifs.read(static_cast<char*>(ly.ssm_pool.contents), std::streamsize(ssm_st));
        } else {
            const std::size_t kv_bytes = kv_row * plen;
            if (!ly.k_cache || !ly.v_cache ||
                std::size_t(ly.k_cache.length) < kv_bytes || std::size_t(ly.v_cache.length) < kv_bytes)
                throw std::runtime_error("KV cache buffer too small for prefix snapshot");
            ifs.read(static_cast<char*>(ly.k_cache.contents), std::streamsize(kv_bytes));
            ifs.read(static_cast<char*>(ly.v_cache.contents), std::streamsize(kv_bytes));
        }
        if (!ifs) throw std::runtime_error("Truncated prefix snapshot state");
    }
    char extra = 0;
    ifs.read(&extra, 1);
    if (ifs.gcount() != 0) throw std::runtime_error("Prefix snapshot has trailing bytes (size mismatch)");
    info.load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    info.file_mb = file_size_mb(path);
    info.prefix_len = plen;
    return info;
}

} // namespace

// ---------------------------------------------------------------------------
// T05: minimal JSON parser + POSIX-socket HTTP/1.1 helpers (zero dependencies)
// ---------------------------------------------------------------------------
namespace {

struct JVal {
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } type = NUL;
    bool b = false;
    double num = 0.0;
    std::string num_raw;  // original number lexeme (for Python-compatible json.dumps)
    std::string str;
    std::vector<JVal> arr;
    std::vector<std::pair<std::string, JVal>> obj;
    const JVal* get(const char* k) const {
        if (type != OBJ) return nullptr;
        for (const auto& kv : obj) if (kv.first == k) return &kv.second;
        return nullptr;
    }
};

struct JsonParser {
    const std::string& s;
    std::size_t p = 0;
    static constexpr int kMaxDepth = 64;
    int depth = 0;
    struct DepthGuard { int& d; explicit DepthGuard(int& x) : d(x) {} ~DepthGuard() { --d; } };
    explicit JsonParser(const std::string& src) : s(src) {}
    [[noreturn]] void fail(const char* m) const { throw std::runtime_error(std::string("JSON parse error: ") + m); }
    void ws() { while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) ++p; }
    char peek() { ws(); if (p >= s.size()) fail("unexpected end"); return s[p]; }
    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7Fu) out.push_back(char(cp));
        else if (cp <= 0x7FFu) { out.push_back(char(0xC0u | (cp >> 6))); out.push_back(char(0x80u | (cp & 0x3Fu))); }
        else if (cp <= 0xFFFFu) {
            out.push_back(char(0xE0u | (cp >> 12)));
            out.push_back(char(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(char(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(char(0xF0u | (cp >> 18)));
            out.push_back(char(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(char(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(char(0x80u | (cp & 0x3Fu)));
        }
    }
    uint32_t hex4() {
        if (p + 4 > s.size()) fail("bad \\u escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = s[p++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= uint32_t(c - '0');
            else if (c >= 'a' && c <= 'f') v |= uint32_t(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= uint32_t(c - 'A' + 10);
            else fail("bad hex digit");
        }
        return v;
    }
    std::string parse_string() {
        ws();
        if (p >= s.size() || s[p] != '"') fail("expected string");
        ++p;
        std::string out;
        while (p < s.size()) {
            const char c = s[p++];
            if (c == '"') return out;
            if (c == '\\') {
                if (p >= s.size()) fail("bad escape");
                const char e = s[p++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = hex4();
                        if (cp >= 0xD800u && cp <= 0xDBFFu && p + 1 < s.size() && s[p] == '\\' && s[p + 1] == 'u') {
                            p += 2;
                            const uint32_t lo = hex4();
                            if (lo >= 0xDC00u && lo <= 0xDFFFu)
                                cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: fail("unknown escape");
                }
            } else {
                out.push_back(c);
            }
        }
        fail("unterminated string");
    }
    JVal parse_value() {
        const char c = peek();
        JVal v;
        if (c == '{') {
            if (++depth > kMaxDepth) fail("nesting depth limit exceeded");
            DepthGuard dg(depth);
            ++p;
            v.type = JVal::OBJ;
            if (peek() == '}') { ++p; return v; }
            for (;;) {
                std::string key = parse_string();
                if (peek() != ':') fail("expected ':'");
                ++p;
                v.obj.emplace_back(std::move(key), parse_value());
                const char d = peek();
                if (d == ',') { ++p; continue; }
                if (d == '}') { ++p; break; }
                fail("expected ',' or '}'");
            }
        } else if (c == '[') {
            if (++depth > kMaxDepth) fail("nesting depth limit exceeded");
            DepthGuard dg(depth);
            ++p;
            v.type = JVal::ARR;
            if (peek() == ']') { ++p; return v; }
            for (;;) {
                v.arr.push_back(parse_value());
                const char d = peek();
                if (d == ',') { ++p; continue; }
                if (d == ']') { ++p; break; }
                fail("expected ',' or ']'");
            }
        } else if (c == '"') {
            v.type = JVal::STR;
            v.str = parse_string();
        } else if (c == 't' || c == 'f') {
            if (s.compare(p, 4, "true") == 0) { p += 4; v.type = JVal::BOOL; v.b = true; }
            else if (s.compare(p, 5, "false") == 0) { p += 5; v.type = JVal::BOOL; v.b = false; }
            else fail("bad literal");
        } else if (c == 'n') {
            if (s.compare(p, 4, "null") == 0) { p += 4; v.type = JVal::NUL; }
            else fail("bad null");
        } else {
            const char* start = s.c_str() + p;
            char* endp = nullptr;
            const double d = std::strtod(start, &endp);
            if (endp == start) fail("bad number");
            if (!std::isfinite(d)) fail("non-finite number");
            const std::size_t nlen = std::size_t(endp - start);
            v.num_raw.assign(start, nlen);
            p += nlen;
            v.type = JVal::NUM;
            v.num = d;
        }
        return v;
    }
    JVal parse() {
        JVal v = parse_value();
        ws();
        if (p != s.size()) fail("trailing data");
        return v;
    }
};

static std::string json_escape(const std::string& in) {
    std::string out;
    out.reserve(in.size() + 16);
    for (unsigned char c : in) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", unsigned(c));
                    out += buf;
                } else {
                    out.push_back(char(c));
                }
        }
    }
    return out;
}

static std::string json_error(const std::string& msg) {
    return "{\"error\":{\"message\":\"" + json_escape(msg) + "\",\"type\":\"invalid_request_error\"}}";
}

static bool send_all(int fd, const char* data, std::size_t len) {
    std::size_t off = 0;
    while (off < len) {
        const ssize_t n = ::send(fd, data + off, len - off, 0);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        off += std::size_t(n);
    }
    return true;
}
static bool send_str(int fd, const std::string& s) { return send_all(fd, s.data(), s.size()); }

static std::string lower_str(std::string s) {
    for (auto& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

struct HttpRequest {
    std::string method, path;
    std::vector<std::pair<std::string, std::string>> headers;
    std::string body;
    std::string header(const std::string& k) const {
        const std::string lk = lower_str(k);
        for (const auto& kv : headers) if (lower_str(kv.first) == lk) return kv.second;
        return "";
    }
};

// Hardening caps (T14): small header budget, 8 MiB body cap enforced on the
// declared Content-Length before any body bytes are read.
static constexpr std::size_t kMaxHeaderBytes = 64u * 1024u;
static constexpr std::size_t kMaxHeaderCount = 100u;
static constexpr std::size_t kMaxHeaderLine  = 8192u;
static constexpr std::size_t kMaxBodyBytes   = 8u * 1024u * 1024u;

enum HttpReadStatus {
    HR_CLOSED = -1,
    HR_OK = 0,
    HR_BAD_REQUEST = 400,
    HR_TOO_LARGE = 413,
    HR_HEADERS_TOO_LARGE = 431,
    HR_UNSUPPORTED = 501,
};

static int read_http_request(int fd, HttpRequest& req) {
    std::string buf;
    char tmp[4096];
    std::size_t head_end = std::string::npos;
    while (head_end == std::string::npos) {
        const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) { if (n < 0 && errno == EINTR) continue; return HR_CLOSED; }
        buf.append(tmp, std::size_t(n));
        head_end = buf.find("\r\n\r\n");
        if (head_end == std::string::npos && buf.size() > kMaxHeaderBytes) return HR_HEADERS_TOO_LARGE;
    }
    if (head_end > kMaxHeaderBytes) return HR_HEADERS_TOO_LARGE;
    const std::string head = buf.substr(0, head_end);
    std::string rest = buf.substr(head_end + 4);
    const std::size_t line_end = head.find("\r\n");
    {
        std::istringstream iss(head.substr(0, line_end));
        iss >> req.method >> req.path;
    }
    if (req.method.empty() || req.path.empty()) return HR_BAD_REQUEST;
    std::size_t pos = (line_end == std::string::npos) ? head.size() : line_end + 2;
    std::size_t header_count = 0;
    while (pos < head.size()) {
        const std::size_t e = head.find("\r\n", pos);
        const std::size_t line_len = (e == std::string::npos) ? (head.size() - pos) : (e - pos);
        if (line_len > kMaxHeaderLine) return HR_HEADERS_TOO_LARGE;
        if (++header_count > kMaxHeaderCount) return HR_HEADERS_TOO_LARGE;
        const std::string line = head.substr(pos, line_len);
        const std::size_t c = line.find(':');
        if (c != std::string::npos) {
            std::string k = line.substr(0, c);
            std::string v = line.substr(c + 1);
            while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.erase(v.begin());
            req.headers.emplace_back(std::move(k), std::move(v));
        }
        if (e == std::string::npos) break;
        pos = e + 2;
    }
    // Chunked / any Transfer-Encoding is rejected cleanly before touching the body.
    if (!req.header("transfer-encoding").empty()) return HR_UNSUPPORTED;
    // Parse Content-Length strictly (digits only, no duplicates/conflicts).
    int cl_count = 0;
    bool cl_bad = false;
    std::size_t content_len = 0;
    for (const auto& kv : req.headers) {
        if (lower_str(kv.first) != "content-length") continue;
        ++cl_count;
        const std::string& v = kv.second;
        if (v.empty()) { cl_bad = true; continue; }
        unsigned long long acc = 0;
        for (char ch : v) {
            if (ch < '0' || ch > '9') { cl_bad = true; break; }
            if (acc > (1ULL << 40)) { cl_bad = true; break; }
            acc = acc * 10u + static_cast<unsigned long long>(ch - '0');
        }
        content_len = std::size_t(acc);
    }
    if (cl_bad || cl_count > 1) return HR_BAD_REQUEST;
    if (content_len > kMaxBodyBytes) return HR_TOO_LARGE;  // early 413 before body read
    // Handle curl's Expect: 100-continue only once headers/length are validated.
    if (lower_str(req.header("expect")).find("100-continue") != std::string::npos)
        send_str(fd, "HTTP/1.1 100 Continue\r\n\r\n");
    req.body = rest;
    if (req.body.size() > content_len) req.body.resize(content_len);
    while (req.body.size() < content_len) {
        const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) { if (n < 0 && errno == EINTR) continue; return HR_CLOSED; }
        req.body.append(tmp, std::size_t(n));
        if (req.body.size() > kMaxBodyBytes) return HR_TOO_LARGE;
    }
    return HR_OK;
}

static std::string json_http_response(int status, const std::string& body, const std::string& extra_headers = "") {
    const char* reason = "OK";
    switch (status) {
        case 200: reason = "OK"; break;
        case 400: reason = "Bad Request"; break;
        case 404: reason = "Not Found"; break;
        case 405: reason = "Method Not Allowed"; break;
        case 413: reason = "Payload Too Large"; break;
        case 431: reason = "Request Header Fields Too Large"; break;
        case 500: reason = "Internal Server Error"; break;
        case 501: reason = "Not Implemented"; break;
    }
    std::ostringstream h;
    h << "HTTP/1.1 " << status << " " << reason << "\r\n"
      << "Content-Type: application/json\r\n"
      << "Content-Length: " << body.size() << "\r\n"
      << "Connection: close\r\n"
      << extra_headers << "\r\n";
    h << body;
    return h.str();
}

static void send_json(int fd, int status, const std::string& body, const std::string& extra_headers = "") {
    send_str(fd, json_http_response(status, body, extra_headers));
}

// W6: connection object shared between the socket I/O thread and the single-threaded
// Metal worker. The worker only appends response/SSE bytes to `out` (lock-protected) and
// never blocks on socket writes; the I/O thread owns accept/read/flush/close/disconnect
// detection and sets `cancel` immediately on peer disconnect.
struct ServeConn {
    int fd = -1;
    int wake_w = -1;   // I/O thread wake pipe write end (notified after out/finish updates)
    std::mutex omtx;
    std::string out;
    bool worker_done = false;
    bool close_after_flush = false;
    std::atomic<bool> cancel{false};
    std::atomic<bool> peer_gone{false};
    // incremental HTTP request parser state (I/O thread only)
    bool headers_parsed = false;
    bool sent_100 = false;
    bool parse_done = false;
    std::size_t head_end = 0;
    std::size_t content_len = 0;
    HttpRequest req;
    std::string inbuf;
};

static bool conn_append_raw(ServeConn* c, const char* data, std::size_t n) {
    if (!c || c->cancel.load(std::memory_order_relaxed) || c->peer_gone.load(std::memory_order_relaxed)) return false;
    {
        std::lock_guard<std::mutex> lk(c->omtx);
        c->out.append(data, n);
    }
    if (c->wake_w >= 0) { const char b = 1; const ssize_t r = ::write(c->wake_w, &b, 1); (void)r; }
    return true;
}
static bool conn_append(ServeConn* c, const std::string& s) { return conn_append_raw(c, s.data(), s.size()); }
static bool conn_send_json(ServeConn* c, int status, const std::string& body, const std::string& extra_headers = "") {
    return conn_append(c, json_http_response(status, body, extra_headers));
}
static void conn_finish(ServeConn* c) {
    if (!c) return;
    {
        std::lock_guard<std::mutex> lk(c->omtx);
        c->worker_done = true;
        c->close_after_flush = true;
    }
    if (c->wake_w >= 0) { const char b = 1; const ssize_t r = ::write(c->wake_w, &b, 1); (void)r; }
}

// Incremental HTTP/1.1 head parser: identical validation order/statuses to read_http_request.
static int parse_http_head(const std::string& head, HttpRequest& req, std::size_t& content_len, bool& want_100) {
    want_100 = false;
    content_len = 0;
    const std::size_t line_end = head.find("\r\n");
    {
        std::istringstream iss(head.substr(0, line_end));
        iss >> req.method >> req.path;
    }
    if (req.method.empty() || req.path.empty()) return HR_BAD_REQUEST;
    std::size_t pos = (line_end == std::string::npos) ? head.size() : line_end + 2;
    std::size_t header_count = 0;
    while (pos < head.size()) {
        const std::size_t e = head.find("\r\n", pos);
        const std::size_t line_len = (e == std::string::npos) ? (head.size() - pos) : (e - pos);
        if (line_len > kMaxHeaderLine) return HR_HEADERS_TOO_LARGE;
        if (++header_count > kMaxHeaderCount) return HR_HEADERS_TOO_LARGE;
        const std::string line = head.substr(pos, line_len);
        const std::size_t c = line.find(':');
        if (c != std::string::npos) {
            std::string k = line.substr(0, c);
            std::string v = line.substr(c + 1);
            while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.erase(v.begin());
            req.headers.emplace_back(std::move(k), std::move(v));
        }
        if (e == std::string::npos) break;
        pos = e + 2;
    }
    if (!req.header("transfer-encoding").empty()) return HR_UNSUPPORTED;
    int cl_count = 0;
    bool cl_bad = false;
    for (const auto& kv : req.headers) {
        if (lower_str(kv.first) != "content-length") continue;
        ++cl_count;
        const std::string& v = kv.second;
        if (v.empty()) { cl_bad = true; continue; }
        unsigned long long acc = 0;
        for (char ch : v) {
            if (ch < '0' || ch > '9') { cl_bad = true; break; }
            if (acc > (1ULL << 40)) { cl_bad = true; break; }
            acc = acc * 10u + static_cast<unsigned long long>(ch - '0');
        }
        content_len = std::size_t(acc);
    }
    if (cl_bad || cl_count > 1) return HR_BAD_REQUEST;
    if (content_len > kMaxBodyBytes) return HR_TOO_LARGE;
    if (lower_str(req.header("expect")).find("100-continue") != std::string::npos) want_100 = true;
    return HR_OK;
}

static std::vector<uint32_t> json_ids_array(const JVal& v) {
    std::vector<uint32_t> out;
    if (v.type != JVal::ARR) return out;
    for (const auto& e : v.arr) {
        if (e.type == JVal::NUM && std::isfinite(e.num) && e.num >= 0.0 && e.num <= 4294967295.0) {
            const long long x = static_cast<long long>(std::llround(e.num));
            if (x >= 0 && x <= 4294967295LL) out.push_back(static_cast<uint32_t>(x));
        }
    }
    return out;
}

// ===========================================================================
// H10c optional zero-dependency BPE tokenizer loader (tokenizer.json)
// Minimal HF-tokenizers-compatible ByteLevel BPE for Qwen-style tokenizers:
//   - model.type == "BPE" with vocab + merges (pair arrays or "a b" strings)
//   - added_tokens matched literally (ChatML specials) before BPE
//   - NFC normalization (Foundation), Qwen/LLaMA regex pretokenizer,
//     GPT-2 byte-level alphabet, BPE merges, ByteLevel decode.
// Only loaded when --tokenizer <path> is passed; existing byte-fallback for
// messages/prompt text is untouched otherwise. No external libraries.
// ===========================================================================
static void utf8_append_cp(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) out.push_back(char(cp));
    else if (cp <= 0x7FFu) { out.push_back(char(0xC0u | (cp >> 6))); out.push_back(char(0x80u | (cp & 0x3Fu))); }
    else if (cp <= 0xFFFFu) {
        out.push_back(char(0xE0u | (cp >> 12)));
        out.push_back(char(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(char(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(char(0xF0u | (cp >> 18)));
        out.push_back(char(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(char(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(char(0x80u | (cp & 0x3Fu)));
    }
}
static std::vector<uint32_t> utf8_decode_cps(const std::string& s) {
    std::vector<uint32_t> out;
    out.reserve(s.size());
    std::size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        uint32_t cp = 0; std::size_t len = 0;
        if (c < 0x80u) { cp = c; len = 1; }
        else if ((c >> 5) == 0x6u) { cp = c & 0x1Fu; len = 2; }
        else if ((c >> 4) == 0xEu) { cp = c & 0x0Fu; len = 3; }
        else if ((c >> 3) == 0x1Eu) { cp = c & 0x07u; len = 4; }
        else { out.push_back(0xFFFDu); ++i; continue; }
        if (i + len > s.size()) { out.push_back(0xFFFDu); ++i; continue; }
        bool ok = true;
        for (std::size_t k = 1; k < len; ++k) {
            const unsigned char cc = static_cast<unsigned char>(s[i + k]);
            if ((cc >> 6) != 0x2u) { ok = false; break; }
            cp = (cp << 6) | (cc & 0x3Fu);
        }
        if (!ok) { out.push_back(0xFFFDu); ++i; continue; }
        out.push_back(cp);
        i += len;
    }
    return out;
}
static std::string nfc_normalize_utf8(const std::string& s) {
    NSString* ns = [[NSString alloc] initWithBytes:s.data() length:(NSUInteger)s.size()
                                          encoding:NSUTF8StringEncoding];
    if (!ns) return s;
    NSString* pre = [ns precomposedStringWithCanonicalMapping];
    NSData* d = [pre dataUsingEncoding:NSUTF8StringEncoding];
    if (!d) return s;
    return std::string(static_cast<const char*>(d.bytes), static_cast<std::size_t>(d.length));
}
static bool u_is_letter(uint32_t cp) {
    static NSCharacterSet* set = [NSCharacterSet letterCharacterSet];
    return [set longCharacterIsMember:static_cast<UTF32Char>(cp)] != NO;
}
static bool u_is_mark(uint32_t cp) {
    static NSCharacterSet* set = [NSCharacterSet nonBaseCharacterSet];
    return [set longCharacterIsMember:static_cast<UTF32Char>(cp)] != NO;
}
static bool u_is_number(uint32_t cp) {
    if (cp >= '0' && cp <= '9') return true;
    static NSCharacterSet* set = [NSCharacterSet decimalDigitCharacterSet];
    return [set longCharacterIsMember:static_cast<UTF32Char>(cp)] != NO;
}
static bool u_is_space(uint32_t cp) {
    if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f') return true;
    static NSCharacterSet* set = [NSCharacterSet whitespaceAndNewlineCharacterSet];
    return [set longCharacterIsMember:static_cast<UTF32Char>(cp)] != NO;
}

struct Gpt2ByteMap {
    std::array<uint32_t, 256> cp_of{};
    std::array<uint8_t, 512> byte_of{};
    std::array<std::string, 256> sym{};
    Gpt2ByteMap() {
        byte_of.fill(0xFFu);
        std::array<bool, 256> direct{};
        for (int b = 33; b <= 126; ++b) direct[std::size_t(b)] = true;
        for (int b = 161; b <= 172; ++b) direct[std::size_t(b)] = true;
        for (int b = 174; b <= 255; ++b) direct[std::size_t(b)] = true;
        uint32_t n = 0;
        for (int b = 0; b < 256; ++b) {
            const uint32_t cp = direct[std::size_t(b)] ? uint32_t(b) : (256u + n++);
            cp_of[std::size_t(b)] = cp;
            if (cp < byte_of.size()) byte_of[cp] = static_cast<uint8_t>(b);
            utf8_append_cp(sym[std::size_t(b)], cp);
        }
    }
};
static const Gpt2ByteMap& gpt2_map() { static Gpt2ByteMap m; return m; }

struct BpeTokenizer {
    bool loaded = false;
    std::unordered_map<std::string, uint32_t> vocab;
    std::vector<std::string> id2tok;
    std::unordered_map<std::string, uint32_t> rank;
    std::vector<std::pair<std::string, uint32_t>> specials;  // sorted by content length desc
    std::unordered_map<uint32_t, std::string> added_text;    // id -> decoded text ("" for special tokens)
    uint32_t im_end_id = 0;

    // Qwen/LLaMA ByteLevel regex pretokenizer, matched leftmost at each position:
    // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|
    //  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    static std::size_t pretoken_end(const std::vector<uint32_t>& cps, std::size_t i) {
        const std::size_t n = cps.size();
        auto isL = [](uint32_t c) { return u_is_letter(c); };
        auto isM = [](uint32_t c) { return u_is_mark(c); };
        auto isN = [](uint32_t c) { return u_is_number(c); };
        auto isWS = [](uint32_t c) { return u_is_space(c); };
        auto isNewline = [](uint32_t c) { return c == '\r' || c == '\n'; };
        auto isLM = [&](uint32_t c) { return isL(c) || isM(c); };
        auto lower_ascii = [](uint32_t c) -> uint32_t {
            return (c >= 'A' && c <= 'Z') ? (c - 'A' + 'a') : c;
        };
        const uint32_t c0 = cps[i];
        // 1) ASCII case-insensitive contractions
        if (c0 == '\'' && i + 1 < n) {
            const uint32_t c1 = lower_ascii(cps[i + 1]);
            const uint32_t c2 = (i + 2 < n) ? lower_ascii(cps[i + 2]) : 0u;
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return i + 2;
            if ((c1 == 'r' || c1 == 'v') && c2 == 'e') return i + 3;
            if (c1 == 'l' && c2 == 'l') return i + 3;
        }
        // 2) [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (isLM(c0)) {
            std::size_t j = i;
            while (j < n && isLM(cps[j])) ++j;
            return j;
        }
        if (!(isNewline(c0) || isL(c0) || isN(c0)) && i + 1 < n && isLM(cps[i + 1])) {
            std::size_t j = i + 1;
            while (j < n && isLM(cps[j])) ++j;
            return j;
        }
        // 3) \p{N}
        if (isN(c0)) return i + 1;
        // 4) ' ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*'
        auto isE = [&](uint32_t c) { return !isWS(c) && !isL(c) && !isM(c) && !isN(c); };
        if (c0 == ' ') {
            if (i + 1 < n && isE(cps[i + 1])) {
                std::size_t j = i + 1;
                while (j < n && isE(cps[j])) ++j;
                while (j < n && isNewline(cps[j])) ++j;
                return j;
            }
        } else if (isE(c0)) {
            std::size_t j = i;
            while (j < n && isE(cps[j])) ++j;
            while (j < n && isNewline(cps[j])) ++j;
            return j;
        }
        // whitespace run
        std::size_t j = i;
        while (j < n && isWS(cps[j])) ++j;
        if (j == i) return i + 1;  // safety: always consume at least one code point
        // 5) \s*[\r\n]+ -> match through the last newline in the run
        std::size_t last_nl = 0;
        bool has_nl = false;
        for (std::size_t k = i; k < j; ++k) {
            if (isNewline(cps[k])) { last_nl = k; has_nl = true; }
        }
        if (has_nl) return last_nl + 1;
        // 6) \s+(?!\S)
        if (j == n) return j;
        if (j - i >= 2) return j - 1;
        // 7) \s+
        return j;
    }

    void encode_plain(const std::string& norm, std::vector<uint32_t>& out) const {
        if (norm.empty()) return;
        const auto cps = utf8_decode_cps(norm);
        std::vector<std::size_t> off;
        off.reserve(cps.size() + 1);
        {
            std::size_t b = 0;
            for (uint32_t c : cps) {
                off.push_back(b);
                if (c < 0x80u) b += 1;
                else if (c < 0x800u) b += 2;
                else if (c < 0x10000u) b += 3;
                else b += 4;
            }
            off.push_back(norm.size());
        }
        const auto& gm = gpt2_map();
        std::size_t i = 0;
        while (i < cps.size()) {
            std::size_t j = pretoken_end(cps, i);
            if (j <= i) j = i + 1;
            if (j > cps.size()) j = cps.size();
            const std::string pt = norm.substr(off[i], off[j] - off[i]);
            std::vector<std::string> syms;
            syms.reserve(pt.size());
            for (unsigned char b : pt) syms.push_back(gm.sym[b]);
            while (syms.size() > 1) {
                std::size_t best_i = std::string::npos;
                uint32_t best_r = UINT32_MAX;
                for (std::size_t k = 0; k + 1 < syms.size(); ++k) {
                    std::string key = syms[k];
                    key.push_back('\0');
                    key += syms[k + 1];
                    auto it = rank.find(key);
                    if (it != rank.end() && it->second < best_r) { best_r = it->second; best_i = k; }
                }
                if (best_i == std::string::npos) break;
                const std::string a = syms[best_i], b = syms[best_i + 1];
                std::vector<std::string> ns;
                ns.reserve(syms.size());
                for (std::size_t k = 0; k < syms.size();) {
                    if (k + 1 < syms.size() && syms[k] == a && syms[k + 1] == b) {
                        ns.push_back(a + b);
                        k += 2;
                    } else {
                        ns.push_back(syms[k]);
                        ++k;
                    }
                }
                syms.swap(ns);
            }
            for (const auto& sym : syms) {
                auto it = vocab.find(sym);
                if (it == vocab.end())
                    throw std::runtime_error("tokenizer: BPE symbol not in vocab (unsupported tokenizer?)");
                out.push_back(it->second);
            }
            i = j;
        }
    }

    std::vector<uint32_t> encode(const std::string& text) const {
        if (!loaded) throw std::runtime_error("tokenizer not loaded");
        std::vector<uint32_t> out;
        std::string plain;
        auto flush = [&]() {
            if (plain.empty()) return;
            encode_plain(nfc_normalize_utf8(plain), out);
            plain.clear();
        };
        std::size_t i = 0;
        while (i < text.size()) {
            bool hit = false;
            for (const auto& sp : specials) {
                const std::string& c = sp.first;
                if (!c.empty() && text[i] == c[0] && text.size() - i >= c.size() &&
                    text.compare(i, c.size(), c) == 0) {
                    flush();
                    out.push_back(sp.second);
                    i += c.size();
                    hit = true;
                    break;
                }
            }
            if (hit) continue;
            plain.push_back(text[i++]);
        }
        flush();
        return out;
    }

    void append_token_bytes(uint32_t id, std::string& out) const {
        auto ait = added_text.find(id);
        if (ait != added_text.end()) { out += ait->second; return; }
        if (id >= id2tok.size()) return;  // unknown/special tokens skipped by ByteLevel decoder
        const std::string& t = id2tok[id];
        if (t.empty()) return;
        const auto& gm = gpt2_map();
        for (uint32_t cp : utf8_decode_cps(t)) {
            if (cp < gm.byte_of.size() && gm.byte_of[cp] != 0xFFu) out.push_back(char(gm.byte_of[cp]));
        }
    }
    std::string decode_ids(const std::vector<uint32_t>& ids) const {
        std::string out;
        for (uint32_t id : ids) append_token_bytes(id, out);
        return out;
    }
};

static BpeTokenizer load_bpe_tokenizer(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open tokenizer file: " + path);
    std::string data((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    const JVal root = JsonParser(data).parse();
    const JVal* model = root.get("model");
    if (!model || model->type != JVal::OBJ) throw std::runtime_error("--tokenizer: missing BPE model");
    const JVal* typ = model->get("type");
    if (!typ || typ->type != JVal::STR || typ->str != "BPE")
        throw std::runtime_error("--tokenizer: only BPE tokenizer.json models are supported");
    const JVal* vocab = model->get("vocab");
    if (!vocab || vocab->type != JVal::OBJ || vocab->obj.empty())
        throw std::runtime_error("--tokenizer: missing model.vocab");
    BpeTokenizer t;
    t.vocab.reserve(vocab->obj.size() * 2 + 16);
    uint32_t max_id = 0;
    for (const auto& kv : vocab->obj) {
        if (kv.second.type != JVal::NUM || !std::isfinite(kv.second.num) || kv.second.num < 0) continue;
        const uint32_t id = static_cast<uint32_t>(kv.second.num);
        t.vocab.emplace(kv.first, id);
        if (id > max_id) max_id = id;
    }
    t.id2tok.assign(std::size_t(max_id) + 1u, std::string());
    for (const auto& kv : t.vocab) t.id2tok[kv.second] = kv.first;
    const JVal* merges = model->get("merges");
    if (!merges || merges->type != JVal::ARR)
        throw std::runtime_error("--tokenizer: missing model.merges");
    t.rank.reserve(merges->arr.size() * 2 + 16);
    for (std::size_t i = 0; i < merges->arr.size(); ++i) {
        const JVal& m = merges->arr[i];
        std::string a, b;
        if (m.type == JVal::ARR && m.arr.size() == 2 && m.arr[0].type == JVal::STR && m.arr[1].type == JVal::STR) {
            a = m.arr[0].str; b = m.arr[1].str;
        } else if (m.type == JVal::STR) {
            const std::size_t sp = m.str.find(' ');
            if (sp == std::string::npos) continue;
            a = m.str.substr(0, sp); b = m.str.substr(sp + 1);
        } else {
            continue;
        }
        std::string key = a;
        key.push_back('\0');
        key += b;
        t.rank.emplace(std::move(key), static_cast<uint32_t>(i));
    }
    const JVal* at = root.get("added_tokens");
    if (at && at->type == JVal::ARR) {
        for (const auto& e : at->arr) {
            if (e.type != JVal::OBJ) continue;
            const JVal* ct = e.get("content");
            const JVal* id = e.get("id");
            if (!ct || ct->type != JVal::STR || ct->str.empty()) continue;
            if (!id || id->type != JVal::NUM || !std::isfinite(id->num) || id->num < 0) continue;
            const uint32_t tid = static_cast<uint32_t>(id->num);
            t.specials.emplace_back(ct->str, tid);
            bool is_special = false;
            if (const JVal* sp = e.get("special"); sp && sp->type == JVal::BOOL) is_special = sp->b;
            t.added_text[tid] = is_special ? std::string() : ct->str;
            if (ct->str == "<|im_end|>") t.im_end_id = tid;
        }
        std::stable_sort(t.specials.begin(), t.specials.end(),
                         [](const auto& x, const auto& y) { return x.first.size() > y.first.size(); });
    }
    // ByteLevel BPE requires every GPT-2 byte symbol in the vocab.
    const auto& gm = gpt2_map();
    for (int b = 0; b < 256; ++b) {
        if (t.vocab.find(gm.sym[std::size_t(b)]) == t.vocab.end())
            throw std::runtime_error("--tokenizer: BPE vocab lacks GPT-2 byte-level alphabet (only ByteLevel BPE supported)");
    }
    t.loaded = true;
    return t;
}

static std::string utf8_take_ready(std::string& pending, bool flush_all) {
    std::string out;
    std::size_t i = 0;
    while (i < pending.size()) {
        const unsigned char c = static_cast<unsigned char>(pending[i]);
        std::size_t need = 1;
        if (c < 0x80u) need = 1;
        else if ((c >> 5) == 0x6u) need = 2;
        else if ((c >> 4) == 0xEu) need = 3;
        else if ((c >> 3) == 0x1Eu) need = 4;
        else need = 0;
        if (need == 0) { out += "\xEF\xBF\xBD"; ++i; continue; }
        if (i + need > pending.size()) {
            if (!flush_all) break;
            out += "\xEF\xBF\xBD";
            i = pending.size();
            break;
        }
        bool ok = true;
        for (std::size_t k = 1; k < need; ++k) {
            if ((static_cast<unsigned char>(pending[i + k]) >> 6) != 0x2u) { ok = false; break; }
        }
        if (!ok) { out += "\xEF\xBF\xBD"; ++i; continue; }
        out.append(pending, i, need);
        i += need;
    }
    pending.erase(0, i);
    return out;
}
static std::string utf8_sanitize(const std::string& s) {
    std::string p = s;
    return utf8_take_ready(p, true);
}
static std::string trim_ws_ascii(const std::string& s) {
    std::size_t a = 0, b = s.size();
    auto ws = [](char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v'; };
    while (a < b && ws(s[a])) ++a;
    while (b > a && ws(s[b - 1])) --b;
    return s.substr(a, b - a);
}

// ===========================================================================
// OpenAI tools / Qwen3.5 ChatML template helpers (stdlib-only)
// ===========================================================================
static bool is_ascii_digits(const std::string& s) {
    if (s.empty()) return false;
    for (char c : s) if (c < '0' || c > '9') return false;
    return true;
}
static bool is_json_number_lexeme(const std::string& t) {
    if (t.empty()) return false;
    std::size_t i = 0;
    if (t[i] == '-') { if (++i >= t.size()) return false; }
    if (t[i] == '0') { ++i; }
    else if (t[i] >= '1' && t[i] <= '9') { while (i < t.size() && t[i] >= '0' && t[i] <= '9') ++i; }
    else return false;
    if (i < t.size() && t[i] == '.') {
        ++i;
        if (i >= t.size() || t[i] < '0' || t[i] > '9') return false;
        while (i < t.size() && t[i] >= '0' && t[i] <= '9') ++i;
    }
    if (i < t.size() && (t[i] == 'e' || t[i] == 'E')) {
        ++i;
        if (i < t.size() && (t[i] == '+' || t[i] == '-')) ++i;
        if (i >= t.size() || t[i] < '0' || t[i] > '9') return false;
        while (i < t.size() && t[i] >= '0' && t[i] <= '9') ++i;
    }
    return i == t.size();
}
// JSON string escape with ensure_ascii=True and Jinja htmlsafe escaping
// (matches Jinja2 `tojson` used by the Qwen3.5 chat template).
static std::string json_escape_py_ascii(const std::string& in, bool html_safe) {
    std::string out;
    out.reserve(in.size() + 16);
    auto hex4 = [&](uint32_t cp) {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "\\u%04x", unsigned(cp & 0xFFFFu));
        out += buf;
    };
    const auto cps = utf8_decode_cps(in);
    for (uint32_t cp : cps) {
        switch (cp) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (cp < 0x20u) { hex4(cp); }
                else if (html_safe && cp == '<') out += "\\u003c";
                else if (html_safe && cp == '>') out += "\\u003e";
                else if (html_safe && cp == '&') out += "\\u0026";
                else if (html_safe && cp == '\'') out += "\\u0027";
                else if (cp < 0x80u) out.push_back(char(cp));
                else if (cp <= 0xFFFFu) hex4(cp);
                else {
                    const uint32_t v = cp - 0x10000u;
                    hex4(0xD800u + (v >> 10));
                    hex4(0xDC00u + (v & 0x3FFu));
                }
        }
    }
    return out;
}
// Python json.dumps-compatible number: ints keep lexeme, floats shortest round-trip.
static std::string json_number_py(const JVal& v) {
    const std::string& r = v.num_raw;
    bool is_float = false;
    if (!r.empty()) {
        if (r.find('.') != std::string::npos || r.find('e') != std::string::npos || r.find('E') != std::string::npos)
            is_float = true;
        if (!is_float) return r;  // JSON integer (no leading zeros) matches Python int dumps
    } else {
        return std::to_string(static_cast<long long>(v.num));
    }
    char buf[64];
    const auto res = std::to_chars(buf, buf + sizeof(buf), v.num, std::chars_format::general);
    std::string s;
    if (res.ec == std::errc()) s.assign(buf, res.ptr);
    else { std::snprintf(buf, sizeof(buf), "%.17g", v.num); s = buf; }
    if (s.find('.') == std::string::npos && s.find('e') == std::string::npos && s.find('E') == std::string::npos)
        s += ".0";
    return s;
}
static std::string py_tojson(const JVal& v, bool html_safe, bool sort_keys);
static std::string json_compact(const JVal& v);
static std::string py_tojson(const JVal& v, bool html_safe, bool sort_keys) {
    switch (v.type) {
        case JVal::NUL: return "null";
        case JVal::BOOL: return v.b ? "true" : "false";
        case JVal::NUM: return json_number_py(v);
        case JVal::STR: return "\"" + json_escape_py_ascii(v.str, html_safe) + "\"";
        case JVal::ARR: {
            std::string out = "[";
            for (std::size_t i = 0; i < v.arr.size(); ++i) {
                if (i) out += ", ";
                out += py_tojson(v.arr[i], html_safe, sort_keys);
            }
            out += "]";
            return out;
        }
        case JVal::OBJ: {
            std::vector<std::size_t> ord(v.obj.size());
            for (std::size_t i = 0; i < ord.size(); ++i) ord[i] = i;
            if (sort_keys)
                std::stable_sort(ord.begin(), ord.end(), [&](std::size_t a, std::size_t b) {
                    return v.obj[a].first < v.obj[b].first;
                });
            std::string out = "{";
            for (std::size_t k = 0; k < ord.size(); ++k) {
                if (k) out += ", ";
                const auto& kv = v.obj[ord[k]];
                out += "\"" + json_escape_py_ascii(kv.first, html_safe) + "\": ";
                out += py_tojson(kv.second, html_safe, sort_keys);
            }
            out += "}";
            return out;
        }
    }
    return "null";
}
// Compact JSON (order preserving, UTF-8 preserved) for tool call arguments.
static std::string json_compact(const JVal& v) {
    switch (v.type) {
        case JVal::NUL: return "null";
        case JVal::BOOL: return v.b ? "true" : "false";
        case JVal::NUM: {
            if (!v.num_raw.empty()) return v.num_raw;
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.17g", v.num);
            return buf;
        }
        case JVal::STR: return "\"" + json_escape(v.str) + "\"";
        case JVal::ARR: {
            std::string out = "[";
            for (std::size_t i = 0; i < v.arr.size(); ++i) {
                if (i) out += ",";
                out += json_compact(v.arr[i]);
            }
            out += "]";
            return out;
        }
        case JVal::OBJ: {
            std::string out = "{";
            for (std::size_t i = 0; i < v.obj.size(); ++i) {
                if (i) out += ",";
                out += "\"" + json_escape(v.obj[i].first) + "\":" + json_compact(v.obj[i].second);
            }
            out += "}";
            return out;
        }
    }
    return "null";
}
static std::string json_quote(const std::string& s) { return "\"" + json_escape(s) + "\""; }

struct ToolCallOut { std::string name; std::string arguments; };

static std::string tool_param_type(const std::vector<const JVal*>* tools, const std::string& fname,
                                   const std::string& pname) {
    if (!tools) return std::string();
    for (const JVal* t : *tools) {
        if (!t || t->type != JVal::OBJ) continue;
        const JVal* fn = t->get("function");
        if (!fn || fn->type != JVal::OBJ) fn = t;
        const JVal* nm = fn->get("name");
        if (!nm || nm->type != JVal::STR || nm->str != fname) continue;
        const JVal* par = fn->get("parameters");
        if (!par || par->type != JVal::OBJ) return std::string();
        const JVal* props = par->get("properties");
        if (!props || props->type != JVal::OBJ) return std::string();
        const JVal* p = props->get(pname.c_str());
        if (!p || p->type != JVal::OBJ) return std::string();
        const JVal* ty = p->get("type");
        if (ty && ty->type == JVal::STR) return lower_str(ty->str);
        return std::string();
    }
    return std::string();
}
static std::string xml_param_value_to_json(const std::string& raw, const std::string& type) {
    const std::string t = trim_ws_ascii(raw);
    if (lower_str(t) == "null") return "null";
    if (!type.empty()) {
        if (type == "string" || type == "str" || type == "text" || type == "varchar" || type == "char" || type == "enum")
            return json_quote(raw);
        if (type.rfind("int", 0) == 0 || type.rfind("uint", 0) == 0 || type.rfind("long", 0) == 0 ||
            type.rfind("short", 0) == 0 || type.rfind("unsigned", 0) == 0) {
            if (is_json_number_lexeme(t) && t.find('.') == std::string::npos && t.find('e') == std::string::npos &&
                t.find('E') == std::string::npos)
                return t;
            return json_quote(raw);
        }
        if (type.rfind("num", 0) == 0 || type.rfind("float", 0) == 0) {
            if (is_json_number_lexeme(t)) {
                if (t.find('.') == std::string::npos && t.find('e') == std::string::npos && t.find('E') == std::string::npos)
                    return t;
                return t;
            }
            return json_quote(raw);
        }
        if (type == "boolean" || type == "bool" || type == "binary")
            return lower_str(t) == "true" ? "true" : "false";
        if (type == "object" || type == "array" || type == "arr" || type.rfind("dict", 0) == 0 ||
            type.rfind("list", 0) == 0) {
            if (!t.empty() && (t[0] == '{' || t[0] == '[')) {
                try { return json_compact(JsonParser(t).parse()); } catch (...) {}
            }
            return json_quote(raw);
        }
        return json_quote(raw);
    }
    // Untyped (mirrors mlx-lm qwen3_coder): decode objects/arrays, keep scalars as text.
    if (!t.empty() && (t[0] == '{' || t[0] == '[')) {
        try { return json_compact(JsonParser(t).parse()); } catch (...) {}
    }
    return json_quote(raw);
}
static void parse_xml_tool_calls(const std::string& block, const std::vector<const JVal*>* tools,
                                 std::vector<ToolCallOut>& out) {
    std::size_t p = 0;
    while (true) {
        const std::size_t fpos = block.find("<function=", p);
        if (fpos == std::string::npos) break;
        const std::size_t ns = fpos + 10;
        const std::size_t gt = block.find('>', ns);
        if (gt == std::string::npos) break;
        const std::string name = trim_ws_ascii(block.substr(ns, gt - ns));
        p = gt + 1;
        const std::size_t fend = block.find("</function>", p);
        const std::size_t body_end = (fend == std::string::npos) ? block.size() : fend;
        std::vector<std::pair<std::string, std::string>> params;
        std::size_t q = p;
        while (true) {
            const std::size_t ppos = block.find("<parameter=", q);
            if (ppos == std::string::npos || ppos >= body_end) break;
            const std::size_t ks = ppos + 11;
            const std::size_t kgt = block.find('>', ks);
            if (kgt == std::string::npos || kgt >= body_end) break;
            const std::string key = trim_ws_ascii(block.substr(ks, kgt - ks));
            const std::size_t vs = kgt + 1;
            const std::size_t vclose = block.find("</parameter>", vs);
            std::string raw;
            const bool closed = (vclose != std::string::npos && vclose <= body_end);
            if (closed) {
                raw = block.substr(vs, vclose - vs);
                q = vclose + 12;
            } else {
                raw = block.substr(vs, body_end - vs);
                q = body_end;
            }
            if (!raw.empty() && raw.front() == '\n') raw.erase(0, 1);
            if (!raw.empty() && raw.back() == '\n') raw.pop_back();
            params.emplace_back(key, raw);
            if (!closed) break;
        }
        std::string args = "{";
        bool first = true;
        for (const auto& kv : params) {
            if (!first) args += ",";
            first = false;
            args += json_quote(kv.first) + ":";
            args += xml_param_value_to_json(kv.second, tool_param_type(tools, name, kv.first));
        }
        args += "}";
        if (!name.empty()) out.push_back({name, args});
        p = (fend == std::string::npos) ? block.size() : fend + 11;
    }
}
static void parse_tool_call_block(const std::string& block, const std::vector<const JVal*>* tools,
                                  std::vector<ToolCallOut>& out) {
    if (block.find("<function=") != std::string::npos) {
        parse_xml_tool_calls(block, tools, out);
        if (!out.empty()) return;
    }
    const std::string t = trim_ws_ascii(block);
    if (t.empty() || (t[0] != '{' && t[0] != '[')) return;
    try {
        const JVal v = JsonParser(t).parse();
        std::vector<const JVal*> objs;
        if (v.type == JVal::OBJ) objs.push_back(&v);
        else if (v.type == JVal::ARR) {
            for (const auto& e : v.arr) if (e.type == JVal::OBJ) objs.push_back(&e);
        }
        for (const JVal* o : objs) {
            const JVal* fn = o->get("function");
            const JVal* src = (fn && fn->type == JVal::OBJ) ? fn : o;
            const JVal* nm = src->get("name");
            if (!nm || nm->type != JVal::STR || nm->str.empty()) continue;
            const JVal* args = src->get("arguments");
            if (!args) args = src->get("parameters");
            if (!args && src != o) args = o->get("arguments");
            std::string args_json = "{}";
            if (args && args->type != JVal::NUL) {
                if (args->type == JVal::STR) args_json = args->str.empty() ? "{}" : args->str;
                else args_json = json_compact(*args);
            }
            out.push_back({nm->str, args_json});
        }
    } catch (...) {}
}
static std::string render_assistant_tool_calls(const JVal* tcs, bool content_nonempty) {
    if (!tcs || tcs->type != JVal::ARR) return std::string();
    std::string out;
    bool first = true;
    for (const auto& tc : tcs->arr) {
        if (tc.type != JVal::OBJ) continue;
        const JVal* fn = tc.get("function");
        if (!fn || fn->type != JVal::OBJ) fn = &tc;
        const JVal* nm = fn->get("name");
        if (!nm || nm->type != JVal::STR || nm->str.empty())
            throw std::runtime_error("assistant tool_calls[].function.name is required");
        if (first) {
            out += content_nonempty ? "\n\n<tool_call>\n<function=" : "<tool_call>\n<function=";
            first = false;
        } else {
            out += "\n<tool_call>\n<function=";
        }
        out += nm->str + ">\n";
        const JVal* args = fn->get("arguments");
        const JVal* arg_obj = nullptr;
        JVal parsed_args;
        if (args && args->type == JVal::OBJ) arg_obj = args;
        else if (args && args->type == JVal::STR && !args->str.empty()) {
            try {
                parsed_args = JsonParser(args->str).parse();
                if (parsed_args.type == JVal::OBJ) arg_obj = &parsed_args;
            } catch (...) {}
        }
        if (arg_obj) {
            for (const auto& kv : arg_obj->obj) {
                out += "<parameter=" + kv.first + ">\n";
                if (kv.second.type == JVal::STR) out += kv.second.str;
                else out += py_tojson(kv.second, true, true);
                out += "\n</parameter>\n";
            }
        }
        out += "</function>\n</tool_call>";
    }
    return out;
}
static const char* kQwenToolsInstruction =
    "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
    "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
    "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n"
    "</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n"
    "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within "
    "<tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n"
    "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
    "- If there is no function call available, answer the question like normal with your current knowledge and do not tell "
    "the user about function calls\n</IMPORTANT>";

// Incremental output filter: UTF-8 safe text stop sequences + `<tool_call>` tag
// stripping / tool-call parsing (Qwen3.5 XML or JSON fallback). Used for tools
// requests and textual stop strings; plain responses keep the legacy fast path.
struct ToolOutputProcessor {
    bool tools_enabled = false;
    const std::vector<const JVal*>* tools_schema = nullptr;
    std::vector<std::string> text_stops;
    std::function<void(const std::string&)> on_content;
    std::function<void(const ToolCallOut&)> on_tool_call;
    bool stop_hit = false;

    std::string stop_buf, vis_buf;
    bool in_tool = false;
    std::string pending_ws;
    bool content_started = false;

    static bool is_ws(char c) {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
    }
    void emit_content_piece(const std::string& s) {
        if (s.empty()) return;
        if (!tools_enabled) { if (on_content) on_content(s); return; }
        std::string piece = s;
        if (!content_started) {
            std::size_t a = 0;
            while (a < piece.size() && is_ws(piece[a])) ++a;
            piece.erase(0, a);
            if (piece.empty()) return;
        }
        std::size_t b = piece.size();
        while (b > 0 && is_ws(piece[b - 1])) --b;
        const std::string core = piece.substr(0, b);
        const std::string trail = piece.substr(b);
        if (!core.empty()) {
            const std::string out = pending_ws + core;
            pending_ws.clear();
            content_started = true;
            if (on_content) on_content(out);
        }
        pending_ws += trail;
    }
    void emit_tool_block(const std::string& block) {
        std::vector<ToolCallOut> calls;
        parse_tool_call_block(block, tools_schema, calls);
        if (calls.empty()) return;
        if (tools_enabled) { pending_ws.clear(); content_started = false; }
        for (const auto& c : calls) if (on_tool_call) on_tool_call(c);
    }
    static std::size_t suffix_tag_hold(const std::string& buf, const std::string& tag) {
        std::size_t maxh = std::min(buf.size(), tag.size() - 1);
        for (std::size_t h = maxh; h > 0; --h)
            if (buf.compare(buf.size() - h, h, tag, 0, h) == 0) return h;
        return 0;
    }
    void process_visible(const std::string& s, bool final) {
        vis_buf += s;
        for (;;) {
            if (!tools_enabled) {
                if (!vis_buf.empty()) { std::string t; t.swap(vis_buf); emit_content_piece(t); }
                return;
            }
            if (!in_tool) {
                const std::size_t pos = vis_buf.find("<tool_call>");
                if (pos != std::string::npos) {
                    emit_content_piece(vis_buf.substr(0, pos));
                    vis_buf.erase(0, pos + 11);
                    in_tool = true;
                    continue;
                }
                if (!final) {
                    const std::size_t hold = suffix_tag_hold(vis_buf, "<tool_call>");
                    if (vis_buf.size() > hold) {
                        const std::size_t n = vis_buf.size() - hold;
                        std::string pre = vis_buf.substr(0, n);
                        vis_buf.erase(0, n);
                        emit_content_piece(pre);
                    }
                    return;
                }
                if (!vis_buf.empty()) { std::string t; t.swap(vis_buf); emit_content_piece(t); }
                return;
            }
            const std::size_t pos = vis_buf.find("</tool_call>");
            if (pos != std::string::npos) {
                std::string block = vis_buf.substr(0, pos);
                vis_buf.erase(0, pos + 12);
                emit_tool_block(block);
                in_tool = false;
                continue;
            }
            if (final) {
                if (!vis_buf.empty()) { std::string block; block.swap(vis_buf); emit_tool_block(block); }
                in_tool = false;
                return;
            }
            return;
        }
    }
    void feed(const std::string& raw, bool final) {
        if (stop_hit) return;
        stop_buf += raw;
        if (!text_stops.empty()) {
            std::size_t best = std::string::npos;
            for (const auto& st : text_stops) {
                if (st.empty()) continue;
                const std::size_t p = stop_buf.find(st);
                if (p != std::string::npos && (best == std::string::npos || p < best)) best = p;
            }
            if (best != std::string::npos) {
                const std::string pre = stop_buf.substr(0, best);
                stop_buf.clear();
                process_visible(pre, true);
                stop_hit = true;
                return;
            }
            if (!final) {
                std::size_t hold = 0;
                for (const auto& st : text_stops) {
                    if (st.empty()) continue;
                    const std::size_t maxh = std::min(stop_buf.size(), st.size() - 1);
                    for (std::size_t h = maxh; h > hold; --h) {
                        if (stop_buf.compare(stop_buf.size() - h, h, st, 0, h) == 0) { hold = h; break; }
                    }
                }
                const std::size_t safe = stop_buf.size() - hold;
                if (safe > 0) {
                    std::string pre = stop_buf.substr(0, safe);
                    stop_buf.erase(0, safe);
                    process_visible(pre, false);
                }
                return;
            }
            std::string all;
            all.swap(stop_buf);
            process_visible(all, true);
            process_visible("", true);
            return;
        }
        std::string all;
        all.swap(stop_buf);
        process_visible(all, final);
        if (final) process_visible("", true);
    }
    void finalize() { feed("", true); }
};

} // namespace

int main(int argc, char** argv) { @autoreleasepool {
    try {
        std::string model_path = "models/bonsai-2-4b.bq35";
        std::string mtp_path;
        std::string prompt_csv = "760,6511,314,9338,369";
        std::string save_prefix_path, load_prefix_path, dump_logits_path;
        int max_new = 64; uint32_t max_seq = 1024, draft_k = 1;
        float temp = 0.0f, top_p = 0.9f, adapt_thresh = 2.0f; uint32_t seed = 42;
        bool profile = false, top5 = false, prefill_fp16 = false;
        std::string profile_kernels; uint32_t profile_pos = 0u;
        int async_depth = 4;
        int serve_port = 0;
        int slots_arg = 1;            // W6: resident sequence slots (default legacy 1; `--slots` alone => 4)
        bool slots_given = false;
        int prefix_pool_arg = 4;      // W6: LRU prefix snapshot pool capacity (entries)
        bool prefix_pool_given = false;
        int prefix_pool_mb = 2048;    // W6: soft byte cap for RAM prefix pool (0 = unlimited)
        auto argv_is_int = [](const char* s) -> bool {
            if (!s || !*s) return false;
            int k = 0; if (s[0] == '-' || s[0] == '+') k = 1;
            if (!s[k]) return false;
            for (; s[k]; ++k) if (s[k] < '0' || s[k] > '9') return false;
            return true;
        };
        int prefill_chunk = 1024;  // T19/W2: auto-chunk prefill M > C (0 disables; --prefill-chunk overrides)
        std::string bind_addr = "127.0.0.1";
        std::string tokenizer_path, tokenize_text, detokenize_csv;
        bool draft_k_given = false;
        // W6-T2: hybrid batched multi-slot decode (B=1 solo/MTP, B=2..4 batched step).
        // Off by default: single-slot layout/behaviour is byte-identical when unused.
        bool batch_decode = false;
        int batch_slots = 4;
        std::string batch_spec_path;
        int batch_bench_steps = 0; // in-process repeated decode-step microbenchmark (needs --batch-spec)
        // W7-T3: batched K=1 MTP speculative decode for B=2..4 (verify M=2B in {4,6,8}).
        // Off by default -> existing solo/batched paths are byte-identical when unused.
        bool batch_mtp = false;
        // W8-T2: force the Wave-7 scalar M=2..8 GEMV path (literal bit-identity to B=1)
        // instead of the M=8 narrow MPP matmul2d decode kernels.
        bool batch_exact_scalar = false;
        // AsyncReasoning CLI/server/oracle flags (off by default; zero impact on existing modes).
        bool async_reasoning = false;
        std::string prompt_text;
        tme::AsyncReasoningConfig ar_cfg;
        bool ar_interactive = false;
        bool ar_events = false;
        std::string ar_inject_target_default = "input";
        std::string vkv_oracle;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--model" && i + 1 < argc) model_path = argv[++i];
            else if (a == "--mtp" && i + 1 < argc) mtp_path = argv[++i];
            else if (a == "--tokenizer" && i + 1 < argc) tokenizer_path = argv[++i];
            else if (a == "--tokenize-text" && i + 1 < argc) tokenize_text = argv[++i];
            else if (a == "--detokenize-ids" && i + 1 < argc) detokenize_csv = argv[++i];
            else if (a == "--draft-k" && i + 1 < argc) { draft_k = static_cast<uint32_t>(std::clamp(std::atoi(argv[++i]), 0, 3)); draft_k_given = true; }
            else if (a == "--adapt-thresh" && i + 1 < argc) adapt_thresh = std::stof(argv[++i]);
            else if (a == "--prompt-ids" && i + 1 < argc) prompt_csv = argv[++i];
            else if (a == "--max-new" && i + 1 < argc) max_new = std::atoi(argv[++i]);
            else if (a == "--max-seq" && i + 1 < argc) max_seq = static_cast<uint32_t>(std::stoul(argv[++i]));
            else if (a == "--temp" && i + 1 < argc) temp = std::stof(argv[++i]);
            else if (a == "--top-p" && i + 1 < argc) top_p = std::stof(argv[++i]);
            else if (a == "--seed" && i + 1 < argc) seed = static_cast<uint32_t>(std::stoul(argv[++i]));
            else if (a == "--profile") profile = true;
            else if (a == "--profile-kernels" && i + 1 < argc) profile_kernels = argv[++i];
            else if (a == "--profile-pos" && i + 1 < argc) profile_pos = static_cast<uint32_t>(std::stoul(argv[++i]));
            else if (a == "--top5") top5 = true;
            else if (a == "--async-depth" && i + 1 < argc) async_depth = std::max(1, std::atoi(argv[++i]));
            else if (a == "--save-prefix" && i + 1 < argc) save_prefix_path = argv[++i];
            else if (a == "--load-prefix" && i + 1 < argc) load_prefix_path = argv[++i];
            else if (a == "--serve" && i + 1 < argc) serve_port = std::atoi(argv[++i]);
            else if (a == "--slots") {
                slots_given = true;
                if (i + 1 < argc && argv_is_int(argv[i + 1])) slots_arg = std::atoi(argv[++i]);
                else slots_arg = 4;
            }
            else if (a == "--prefix-pool") {
                prefix_pool_given = true;
                if (i + 1 < argc && argv_is_int(argv[i + 1])) prefix_pool_arg = std::atoi(argv[++i]);
                else prefix_pool_arg = 4;
            }
            else if (a == "--prefix-pool-mb" && i + 1 < argc) prefix_pool_mb = std::max(0, std::atoi(argv[++i]));
            else if (a == "--prefill-chunk" && i + 1 < argc) prefill_chunk = std::max(0, std::atoi(argv[++i]));
            else if (a == "--prefill-fp16") prefill_fp16 = true;  // audit: force FP16 OTF MPP prefill (skip T21 INT8)
            else if (a == "--dump-logits") {
                if (i + 1 >= argc) throw std::runtime_error("--dump-logits requires a file path");
                dump_logits_path = argv[++i];
            }
            else if (a == "--bind" && i + 1 < argc) bind_addr = argv[++i];
            else if (a == "--batch-decode") batch_decode = true;
            else if (a == "--batch-mtp") batch_mtp = true;
            else if (a == "--batch-exact-scalar") batch_exact_scalar = true;
            else if (a == "--batch-slots" && i + 1 < argc) batch_slots = std::atoi(argv[++i]);
            else if (a == "--batch-spec" && i + 1 < argc) { batch_spec_path = argv[++i]; batch_decode = true; }
            else if (a == "--batch-bench-steps" && i + 1 < argc) batch_bench_steps = std::max(1, std::atoi(argv[++i]));
            else if (a == "--async-reasoning") async_reasoning = true;
            else if (a == "--prompt" && i + 1 < argc) prompt_text = argv[++i];
            else if (a == "--ar-check-interval" && i + 1 < argc) ar_cfg.check_interval = std::max(1, std::atoi(argv[++i]));
            else if (a == "--ar-switch-thresh" && i + 1 < argc) ar_cfg.switch_thresh = std::stof(argv[++i]);
            else if (a == "--ar-prompt-style" && i + 1 < argc) ar_cfg.prompt_style = argv[++i];
            else if (a == "--ar-switch-tokens" && i + 1 < argc) ar_cfg.switch_tokens = argv[++i];
            else if (a == "--ar-inject-target" && i + 1 < argc) ar_inject_target_default = argv[++i];
            else if (a == "--ar-inject" && i + 1 < argc) {
                std::string spec = argv[++i];
                const auto colon = spec.find(':');
                if (colon == std::string::npos)
                    throw std::runtime_error("--ar-inject expects <step>:<text>");
                ar_cfg.scheduled_injections.emplace_back(
                    std::max(0, std::atoi(spec.substr(0, colon).c_str())),
                    spec.substr(colon + 1));
            }
            else if (a == "--ar-interactive") ar_interactive = true;
            else if (a == "--ar-events") ar_events = true;
            else if (a == "--vkv-oracle" && i + 1 < argc) vkv_oracle = argv[++i];
        }
        ar_cfg.budget = max_new;
        ar_cfg.inject_target = ar_inject_target_default;
        ar_cfg.interactive = ar_interactive;
        ar_cfg.emit_events = ar_events;
        if (const char* be = std::getenv("BONSAI2_BATCH_EXACT_SCALAR"))
            if (be[0] == '1' && be[1] == '\0') batch_exact_scalar = true;
        g_batch_exact_scalar = batch_exact_scalar;
        if (batch_mtp && mtp_path.empty())
            throw std::runtime_error("--batch-mtp requires --mtp");
        if (batch_mtp && batch_spec_path.empty() && serve_port <= 0)
            throw std::runtime_error("--batch-mtp requires --serve or --batch-spec");
        if (batch_mtp && temp > 0.0f)
            throw std::runtime_error("--batch-mtp supports greedy (temp=0) only");
        if (batch_mtp && draft_k_given && draft_k > 2u)
            throw std::runtime_error("--batch-mtp supports --draft-k 0/1/2 only");
        if (batch_bench_steps > 0 && batch_spec_path.empty())
            throw std::runtime_error("--batch-bench-steps requires --batch-spec");
        if (batch_slots < 1 || batch_slots > 16)
            throw std::runtime_error("--batch-slots must be 1..16");
        if (!batch_spec_path.empty()) {
            if (serve_port > 0) throw std::runtime_error("--batch-spec cannot be combined with --serve");
            if (!save_prefix_path.empty() || !load_prefix_path.empty())
                throw std::runtime_error("--batch-spec cannot be combined with --save-prefix/--load-prefix");
            if (!dump_logits_path.empty()) throw std::runtime_error("--batch-spec cannot be combined with --dump-logits");
            if (profile || !profile_kernels.empty() || top5)
                throw std::runtime_error("--batch-spec cannot be combined with profiling/top5 flags");
            if (temp > 0.0f) throw std::runtime_error("--batch-spec supports greedy (temp=0) only");
        }
        if (!dump_logits_path.empty()) {
            if (!mtp_path.empty())
                throw std::runtime_error("--dump-logits is not supported together with --mtp");
            if (serve_port > 0)
                throw std::runtime_error("--dump-logits cannot be combined with --serve");
            if (!save_prefix_path.empty())
                throw std::runtime_error("--dump-logits cannot be combined with --save-prefix");
        }
        if (!save_prefix_path.empty() && !load_prefix_path.empty())
            throw std::runtime_error("Use either --save-prefix or --load-prefix, not both");
        if ((!save_prefix_path.empty() || !load_prefix_path.empty()) && !mtp_path.empty())
            throw std::runtime_error("--save-prefix/--load-prefix are not supported together with --mtp");
        if (serve_port < 0 || serve_port > 65535) throw std::runtime_error("Invalid --serve port");
        if (slots_given && (slots_arg < 1 || slots_arg > 16))
            throw std::runtime_error("Invalid --slots N (must be 1..16, max 16): " + std::to_string(slots_arg));
        if (prefix_pool_given && prefix_pool_arg < 0)
            throw std::runtime_error("Invalid --prefix-pool N (must be >= 0)");
        if ((slots_given || prefix_pool_given) && serve_port <= 0)
            throw std::runtime_error("--slots/--prefix-pool are only supported together with --serve");
        if (serve_port > 0) {
            if (!save_prefix_path.empty() || !load_prefix_path.empty())
                throw std::runtime_error("--serve cannot be combined with --save-prefix/--load-prefix");
            // Server is strictly loopback-only: refuse to expose 0.0.0.0 / :: / LAN addresses.
            in_addr baddr{};
            if (::inet_pton(AF_INET, bind_addr.c_str(), &baddr) != 1)
                throw std::runtime_error("Invalid --bind address: " + bind_addr + " (only IPv4 loopback 127.0.0.1 is allowed)");
            if ((ntohl(baddr.s_addr) >> 24) != 127u)
                throw std::runtime_error("Refusing to bind non-loopback address: " + bind_addr +
                                         " (server is loopback-only; use 127.0.0.1)");
            // H10c: --serve + --mtp defaults to adaptive K in {1,2} (k=0) unless --draft-k
            // was explicitly given; CLI default stays draft_k=1 for backward compatibility.
            if (!mtp_path.empty() && !draft_k_given) draft_k = 0u;
        }
        if (!tokenize_text.empty() && !detokenize_csv.empty())
            throw std::runtime_error("Use either --tokenize-text or --detokenize-ids, not both");
        const bool tok_debug = (!tokenize_text.empty() || !detokenize_csv.empty());
        const bool tok_ar_or_prompt = async_reasoning || !prompt_text.empty() || !vkv_oracle.empty();
        if (!tokenizer_path.empty() && serve_port <= 0 && !tok_debug && !tok_ar_or_prompt)
            throw std::runtime_error("--tokenizer is only supported together with --serve, --async-reasoning, --prompt, or --tokenize-text/--detokenize-ids");
        if (async_reasoning && serve_port <= 0 && tokenizer_path.empty())
            throw std::runtime_error("--async-reasoning CLI mode requires --tokenizer <tokenizer.json>");
        if (!prompt_text.empty() && !async_reasoning && serve_port <= 0 && tokenizer_path.empty())
            throw std::runtime_error("--prompt requires --tokenizer <tokenizer.json>");
        if (tok_debug && tokenizer_path.empty())
            throw std::runtime_error("--tokenize-text/--detokenize-ids require --tokenizer <tokenizer.json>");
        BpeTokenizer tok;
        if (!tokenizer_path.empty()) {
            tok = load_bpe_tokenizer(tokenizer_path);
            std::fprintf(stderr, "Loaded BPE tokenizer (%s) | vocab=%zu merges=%zu specials=%zu im_end_id=%u\n",
                         tokenizer_path.c_str(), tok.vocab.size(), tok.rank.size(), tok.specials.size(), tok.im_end_id);
            if (tok_debug) {
                if (!detokenize_csv.empty()) {
                    std::vector<uint32_t> ids = parse_ids(detokenize_csv);
                    std::string txt = utf8_sanitize(tok.decode_ids(ids));
                    std::fwrite(txt.data(), 1, txt.size(), stdout);
                    std::printf("\n");
                } else {
                    std::vector<uint32_t> ids = tok.encode(tokenize_text);
                    for (std::size_t i = 0; i < ids.size(); ++i) std::printf("%s%u", i ? "," : "", ids[i]);
                    std::printf("\n");
                }
                return 0;
            }
        }
        std::vector<uint32_t> prompt;
        if (!prompt_text.empty() && !async_reasoning && tok.loaded) {
            std::string formatted = prompt_text;
            if (formatted.find("<|im_start|>") == std::string::npos) {
                formatted = "<|im_start|>user\n" + prompt_text + "<|im_end|>\n<|im_start|>assistant\n<think>\n";
            }
            prompt = tok.encode(formatted);
        } else {
            prompt = parse_ids(prompt_csv);
        }
        if (prompt.empty()) throw std::runtime_error("Empty prompt");
        // W6-T2: parse the hybrid batch spec file early (before model load) so work
        // buffers can be sized to the largest per-step M (chunk rows or prompt length).
        std::vector<tme::BatchSlotSpec> batch_specs;
        uint32_t batch_work_m = 64u;
        if (!batch_spec_path.empty()) {
            std::ifstream sf(batch_spec_path);
            if (!sf) throw std::runtime_error("Cannot open --batch-spec file: " + batch_spec_path);
            std::string line;
            int lineno = 0;
            while (std::getline(sf, line)) {
                ++lineno;
                const std::size_t hpos = line.find('#');
                if (hpos != std::string::npos) line.resize(hpos);
                std::istringstream ls(line);
                std::string pcsv;
                int mn = 0, join = 0, leave = 0;
                if (!(ls >> pcsv)) continue;
                if (!(ls >> mn)) throw std::runtime_error("--batch-spec line " + std::to_string(lineno) + ": missing max_new");
                ls >> join;
                ls >> leave;
                auto pr = parse_ids(pcsv);
                if (pr.empty()) throw std::runtime_error("--batch-spec line " + std::to_string(lineno) + ": empty prompt");
                if (pr.size() > max_seq)
                    throw std::runtime_error("--batch-spec line " + std::to_string(lineno) + ": prompt exceeds --max-seq");
                if (mn < 1) throw std::runtime_error("--batch-spec line " + std::to_string(lineno) + ": max_new must be >= 1");
                tme::BatchSlotSpec sp;
                sp.prompt = std::move(pr);
                sp.max_new = mn;
                sp.join_after_decodes = std::max(0, join);
                sp.leave_after = std::max(0, leave);
                const uint32_t P = uint32_t(sp.prompt.size());
                const uint32_t calign = prefill_fp16 ? 256u : 32u;
                const bool ch = prefill_chunk > 0 && (uint32_t(prefill_chunk) % 256u == 0u) &&
                                P > uint32_t(prefill_chunk) && (P % calign == 0u);
                const uint32_t req = ch ? uint32_t(prefill_chunk) : P;
                batch_work_m = std::max(batch_work_m, std::max(req, 4u));
                batch_specs.push_back(std::move(sp));
            }
            if (batch_specs.empty()) throw std::runtime_error("--batch-spec file has no slot lines: " + batch_spec_path);
            if (batch_specs.size() > 64) throw std::runtime_error("--batch-spec supports at most 64 slots");
        }

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) throw std::runtime_error(
            "No Metal device found (MTLCreateSystemDefaultDevice returned nil). "
            "Requires Apple Silicon with Metal support; Metal 4.x MPP prefill additionally requires macOS 26+ and an Apple M5-family GPU.");
        id<MTLCommandQueue> q = [dev newCommandQueue];
        std::ifstream sfs("shaders/qwen35_ops.metal");
        if (!sfs) throw std::runtime_error("Cannot open shaders/qwen35_ops.metal (run from the repository root so shaders/ is found)");
        std::stringstream ss; ss << sfs.rdbuf();
        NSError* err = nil;
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion3_1; opts.mathMode = MTLMathModeFast;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:ss.str().c_str()] options:opts error:&err];
        if (!lib) throw std::runtime_error(err ? [[err localizedDescription] UTF8String] : "shader compile error");
        Q35Psos ps{
            make_pso(dev, lib, "fwht_block_f16"), make_pso(dev, lib, "rmsnorm_f16_q35"),
            make_pso(dev, lib, "fused_add_rmsnorm_f16_q35"), make_pso(dev, lib, "dense_matvec_f16_q35"),
            make_pso(dev, lib, "dense_matvec2_f16_q35"),
            make_pso(dev, lib, "swiglu_f16_q35"), make_pso(dev, lib, "swiglu_fwht_block_f16"),
            make_pso(dev, lib, "embed_lookup_2bit_g128_q35"),
            make_pso(dev, lib, "gemv_2bit_g128_q35_m1"), make_pso(dev, lib, "gemv_2bit_g128_q35_m2"),
            make_pso(dev, lib, "gemv_2bit_g128_q35_m3"), make_pso(dev, lib, "gemv_2bit_g128_q35_m4"),
            make_pso(dev, lib, "gemv_2bit_g128_pair_q35_m1"), make_pso(dev, lib, "gemv_2bit_g128_pair_q35_m2"),
            make_pso(dev, lib, "gemv_2bit_g128_pair_q35_m3"),
            make_pso(dev, lib, "lm_head_gemv_2bit_g128_q35"),
            make_pso(dev, lib, "lm_head_gemv_2bit_g128_q35_argmax"), make_pso(dev, lib, "argmax_reduce_q35"),
            make_pso(dev, lib, "lm_head_m1_top2_q35"), make_pso(dev, lib, "top2_reduce_q35"),
            make_pso(dev, lib, "lm_head_m2_argmax_q35"), make_pso(dev, lib, "lm_head_m3_argmax_q35"),
            make_pso(dev, lib, "lm_head_m4_argmax_q35"), make_pso(dev, lib, "argmax_reduce_mt_q35"),
            make_pso(dev, lib, "gemv_q4_g32_q35"), make_pso(dev, lib, "gemv_q4_g32_q35_m2"),
            make_pso(dev, lib, "rmsnorm_concat2_f16_q35"),
            make_pso(dev, lib, "gdn_conv_silu_q35"), make_pso(dev, lib, "gdn_conv_silu_par_q35"), make_pso(dev, lib, "gdn_recurrent_norm_q35"),
            make_pso(dev, lib, "qwen35_full_attn"),
            make_pso(dev, lib, "qwen35_attn_kv_prolog"), make_pso(dev, lib, "qwen35_full_attn_prefill"),
            make_pso(dev, lib, "qwen35_full_attn_prefill_tiled"),
            make_pso(dev, lib, "qwen35_attn_prep_m1"),
            make_pso(dev, lib, "qwen35_split_kv_stage1"),
            make_pso(dev, lib, "qwen35_split_kv_stage1_b2"),
            make_pso(dev, lib, "qwen35_split_kv_stage1_b3"),
            make_pso(dev, lib, "qwen35_split_kv_stage1_b4"),
            make_pso(dev, lib, "qwen35_split_kv_reduce"),
            make_pso(dev, lib, "qwen35_split_kv_stage1_mh1"),
            make_pso(dev, lib, "qwen35_split_kv_stage1_mh2"),
            make_pso(dev, lib, "qwen35_split_kv_stage1_mh3"),
            make_pso(dev, lib, "qwen35_split_kv_stage1_mh4"),
            make_pso(dev, lib, "qwen35_split_kv_reduce_s32"),
            nil, nil, nil, nil, nil, nil, nil, nil,
            make_pso(dev, lib, "qwen35_attn_qrot_prefill"), nil,
            make_pso(dev, lib, "gemv_2bit_g128_q35_xs_m4"),
            make_pso(dev, lib, "dense_matvec2_b4_f16_q35"),
            nil,
            make_pso(dev, lib, "fused_norm_fwht_quant_nb5"),
            make_pso(dev, lib, "fused_fwht_quant_nb5"),
            make_pso(dev, lib, "fused_fwht_quant_nb6"),
            make_pso(dev, lib, "fused_swiglu_quant_nb17"),
        };
        ps.q2_b243_m1 = make_pso(dev, lib, "gemv_b243_q35_m1");
        ps.q2_b243_pair_m1 = make_pso(dev, lib, "gemv_b243_pair_q35_m1");
        ps.lm_arg_b243 = make_pso(dev, lib, "lm_head_b243_argmax_q35");
        ps.embed_b243 = make_pso(dev, lib, "embed_lookup_b243_q35");
        ps.q2_b243_m2 = make_pso(dev, lib, "gemv_b243_q35_m2");
        ps.q2_b243_m3 = make_pso(dev, lib, "gemv_b243_q35_m3");
        ps.q2_b243_m4 = make_pso(dev, lib, "gemv_b243_q35_m4");
        ps.q2_b243_m5 = make_pso(dev, lib, "gemv_b243_q35_m5");
        ps.q2_b243_m6 = make_pso(dev, lib, "gemv_b243_q35_m6");
        ps.q2_b243_m7 = make_pso(dev, lib, "gemv_b243_q35_m7");
        ps.q2_b243_m8 = make_pso(dev, lib, "gemv_b243_q35_m8");
        ps.q2_b243_m2_r2 = make_pso(dev, lib, "gemv_b243_q35_m2_r2");
        ps.q2_b243_m3_r2 = make_pso(dev, lib, "gemv_b243_q35_m3_r2");
        ps.q2_b243_pair_m2 = make_pso(dev, lib, "gemv_b243_pair_q35_m2");
        ps.q2_b243_pair_m3 = make_pso(dev, lib, "gemv_b243_pair_q35_m3");
        ps.q2_b243_pair_m3_r2 = make_pso(dev, lib, "gemv_b243_pair_q35_m3_r2");
        ps.lm_arg_b243_m2 = make_pso(dev, lib, "lm_head_b243_m2_argmax_q35");
        ps.lm_arg_b243_m3 = make_pso(dev, lib, "lm_head_b243_m3_argmax_q35");
        ps.lm_arg_b243_m4 = make_pso(dev, lib, "lm_head_b243_m4_argmax_q35");
        ps.lm_arg_b243_m5 = make_pso(dev, lib, "lm_head_b243_m5_argmax_q35");
        ps.lm_arg_b243_m6 = make_pso(dev, lib, "lm_head_b243_m6_argmax_q35");
        ps.lm_arg_b243_m7 = make_pso(dev, lib, "lm_head_b243_m7_argmax_q35");
        ps.lm_arg_b243_m8 = make_pso(dev, lib, "lm_head_b243_m8_argmax_q35");
        ps.lm_arg_b243_m2_r2 = make_pso(dev, lib, "lm_head_b243_m2_argmax_r2_q35");
        ps.lm_arg_b243_m3_r2 = make_pso(dev, lib, "lm_head_b243_m3_argmax_r2_q35");
        ps.lm_b243 = make_pso(dev, lib, "lm_head_b243_logits_q35");
        ps.lm_top2_b243 = make_pso(dev, lib, "lm_head_b243_m1_top2_q35");
        ps.gdn_rec_split = make_pso(dev, lib, "gdn_recurrent_split_q35");
        ps.gdn_gate_norm = make_pso(dev, lib, "gdn_gate_norm_q35");
        ps.gdn_conv_batched = make_pso(dev, lib, "gdn_conv_silu_batched_q35");
        ps.attn_prep_batched = make_pso(dev, lib, "qwen35_attn_prep_batched");
        ps.split_slot_mh = make_pso(dev, lib, "qwen35_split_kv_stage1_slot_mh");
        ps.q2_m6 = make_pso(dev, lib, "gemv_2bit_g128_q35_m6");
        ps.q2_m8 = make_pso(dev, lib, "gemv_2bit_g128_q35_m8");
        ps.lm6 = make_pso(dev, lib, "lm_head_m6_argmax_q35");
        ps.lm8 = make_pso(dev, lib, "lm_head_m8_argmax_q35");
        ps.q4_m4 = make_pso(dev, lib, "gemv_q4_g32_q35_m4");
        ps.q4_m8 = make_pso(dev, lib, "gemv_q4_g32_q35_m8");
        ps.attn_prep_batched8 = make_pso(dev, lib, "qwen35_attn_prep_batched8");
        ps.split_pair_slot_mh = make_pso(dev, lib, "qwen35_split_kv_stage1_pair_slot_mh");
        ps.gdn_conv_batched8 = make_pso(dev, lib, "gdn_conv_silu_batched8_q35");
        ps.gdn_conv_batched16 = make_pso(dev, lib, "gdn_conv_silu_batched16_q35");
        ps.vkv_prep = make_pso(dev, lib, "qwen35_vkv_prep");
        ps.vkv_attn = make_pso(dev, lib, "qwen35_vkv_attn");
        ps.vkv_split_s1 = make_pso(dev, lib, "qwen35_vkv_split_stage1");
        ps.vkv_attn_qtile = make_pso(dev, lib, "qwen35_vkv_attn_qtile");
        ps.gdn_aff_init = make_pso(dev, lib, "gdn_affine_init_q35");
        ps.gdn_aff_accum = make_pso(dev, lib, "gdn_affine_accum_q35");
        ps.gdn_aff_apply = make_pso(dev, lib, "gdn_affine_apply_q35");
        ps.gdn_aff_apply_rec = make_pso(dev, lib, "gdn_affine_apply_rec_q35");
        ps.gdn_aff_apply_rec_m2 = make_pso(dev, lib, "gdn_affine_apply_rec_m2_q35");
        ps.gdn_aff_record_mv = make_pso(dev, lib, "gdn_aff_record_mv_q35");
        ps.lm_subset_v1 = make_pso(dev, lib, "lm_head_subset_q35");
        ps.lm_subset_v2 = make_pso(dev, lib, "lm_head_subset_b243_q35");
        g_b243_lut = make_b243_lut(dev);
        g_b243_code_lut = make_b243_code_lut(dev);
        g_v1_int2_lut = make_v1_int2_lut(dev);
        g_v2_int2_lut = make_v2_int2_lut(dev);
        {
            bool mpp_ok = false;
            std::string mpp_err_msg;
            if (@available(macOS 26.0, *)) {
                std::ifstream mfs("shaders/qwen35_mpp.metal");
                if (!mfs) {
                    mpp_err_msg = "cannot open shaders/qwen35_mpp.metal (run from the repository root)";
                } else {
                    std::stringstream mss; mss << mfs.rdbuf();
                    MTLCompileOptions* mopts = [MTLCompileOptions new];
                    mopts.languageVersion = MTLLanguageVersion4_0; mopts.mathMode = MTLMathModeFast;
                    NSError* merr = nil;
                    id<MTLLibrary> mlib = [dev newLibraryWithSource:[NSString stringWithUTF8String:mss.str().c_str()] options:mopts error:&merr];
                    if (!mlib) {
                        mpp_err_msg = merr ? [[merr localizedDescription] UTF8String] : "shader compile error";
                    } else {
                        try {
                            ps.q2_mpp32 = make_pso(dev, mlib, "q35_g128_mpp_bm32");
                            ps.q2_mpp64 = make_pso(dev, mlib, "q35_g128_mpp_bm64");
                            ps.q2_mpp128 = make_pso(dev, mlib, "q35_g128_mpp_bm128");
                            ps.q2_mpp128_256 = make_pso(dev, mlib, "q35_g128_mpp_bm128_bk256");
                            ps.q2_mpp256_256 = make_pso(dev, mlib, "q35_g128_mpp_bm256_bk256");
                            ps.q2_mpp256 = make_pso(dev, mlib, "q35_g128_mpp_bm256");
                            ps.q2_quant = make_pso(dev, mlib, "q35_quantize_x_row_int8");
                            ps.q2_int8_mpp = make_pso(dev, mlib, "q35_int8row_mpp_bm64_bn128");
                            ps.q2_b243_int8_mpp = make_pso(dev, mlib, "q35_b243_int8row_mpp_bm64_bn128");
                            ps.q2_slab_gemm = make_pso(dev, mlib, "q35_int8_slab_gemm_bm64_bn128");
                            ps.q2_unpack1 = make_pso(dev, mlib, "q35_unpack1_slab");
                            ps.q2_unpack2 = make_pso(dev, mlib, "q35_unpack2_slab");
                            ps.attn_prefill_mpp = make_pso(dev, mlib, "qwen35_attn_prefill_mpp");
                            ps.f16_dense_ab = make_pso(dev, mlib, "q35_f16_dense_ab_mpp");
                            mpp_ok = (ps.q2_mpp32 != nil);
                            // W8-T2: Metal 4.1 narrow M=8 decode library (int2b_format). Optional:
                            // if the runtime lacks Metal 4.1 / int2b_format, leave PSOs nil and
                            // fall back to the exact scalar M=8 GEMV path.
                            std::ifstream nfs("shaders/qwen35_mpp_narrow.metal");
                            if (nfs) {
                                std::stringstream nss; nss << nfs.rdbuf();
                                MTLCompileOptions* nopts = [MTLCompileOptions new];
                                nopts.languageVersion = MTLLanguageVersion4_1; nopts.mathMode = MTLMathModeFast;
                                NSError* nerr = nil;
                                id<MTLLibrary> nlib = [dev newLibraryWithSource:[NSString stringWithUTF8String:nss.str().c_str()]
                                                                        options:nopts error:&nerr];
                                if (nlib) {
                                    try {
                                        ps.q2_mpp_v1_m8 = make_pso(dev, nlib, "q35_narrow_v1_int2_m8");
                                        ps.q2_mpp_v2_m8 = make_pso(dev, nlib, "q35_narrow_v2_int2_m8");
                                        ps.lm_mpp_v1_m8 = make_pso(dev, nlib, "q35_narrow_v1_int2_lm_m8");
                                        ps.lm_mpp_v2_m8 = make_pso(dev, nlib, "q35_narrow_v2_int2_lm_m8");
                                        ps.q2_mpp_v1_m16 = make_pso(dev, nlib, "q35_narrow_v1_int2_m16");
                                        ps.q2_mpp_v2_m16 = make_pso(dev, nlib, "q35_narrow_v2_int2_m16");
                                        ps.lm_mpp_v1_m16 = make_pso(dev, nlib, "q35_narrow_v1_int2_lm_m16");
                                        ps.lm_mpp_v2_m16 = make_pso(dev, nlib, "q35_narrow_v2_int2_lm_m16");
                                    } catch (const std::exception& nex) {
                                        std::fprintf(stderr, "Warning: narrow MPP PSO error: %s\n", nex.what());
                                        ps.q2_mpp_v1_m8 = ps.q2_mpp_v2_m8 = nil;
                                        ps.lm_mpp_v1_m8 = ps.lm_mpp_v2_m8 = nil;
                                        ps.q2_mpp_v1_m16 = ps.q2_mpp_v2_m16 = nil;
                                        ps.lm_mpp_v1_m16 = ps.lm_mpp_v2_m16 = nil;
                                    }
                                }
                            }
                            // W9-3: Chunkwise Parallel WY GDN prefill library (Metal 4.0).
                            std::ifstream wyfs("shaders/qwen35_gdn_wy.metal");
                            if (wyfs) {
                                std::stringstream wyss; wyss << wyfs.rdbuf();
                                MTLCompileOptions* wyopts = [MTLCompileOptions new];
                                wyopts.languageVersion = MTLLanguageVersion4_0; wyopts.mathMode = MTLMathModeFast;
                                NSError* wyerr = nil;
                                id<MTLLibrary> wylib = [dev newLibraryWithSource:[NSString stringWithUTF8String:wyss.str().c_str()]
                                                                         options:wyopts error:&wyerr];
                                if (wylib) {
                                    try {
                                        ps.gdn_wy_prep_qk = make_pso(dev, wylib, "gdn_wy32_prep_qk_q35");
                                        ps.gdn_wy_wu      = make_pso(dev, wylib, "gdn_wy32_wu_q35");
                                        ps.gdn_wy_rec     = make_pso(dev, wylib, "gdn_wy32_rec_q35");
                                    } catch (const std::exception& ex) {
                                        std::fprintf(stderr, "Warning: gdn_wy PSO error: %s\n", ex.what());
                                        ps.gdn_wy_prep_qk = ps.gdn_wy_wu = ps.gdn_wy_rec = nil;
                                    }
                                } else {
                                    std::fprintf(stderr, "Warning: qwen35_gdn_wy.metal compile error: %s\n",
                                                 wyerr ? [[wyerr localizedDescription] UTF8String] : "unknown");
                                }
                            }
                        } catch (const std::exception& ex) {
                            mpp_err_msg = ex.what();
                        }
                    }
                }
            } else {
                mpp_err_msg = "macOS version is older than macOS 26";
            }
            if (mpp_ok) {
                std::fprintf(stderr, "Metal 4.x MPP prefill ENABLED (qwen35_mpp.metal, Metal 4.0)\n");
            } else {
                ps.q2_mpp32 = ps.q2_mpp64 = ps.q2_mpp128 = ps.q2_mpp128_256 = nil;
                ps.q2_mpp256_256 = ps.q2_mpp256 = ps.q2_quant = ps.q2_int8_mpp = nil;
                ps.q2_b243_int8_mpp = ps.q2_slab_gemm = ps.q2_unpack1 = ps.q2_unpack2 = nil;
                ps.attn_prefill_mpp = nil;
                ps.f16_dense_ab = nil;
                std::fprintf(stderr,
                    "Warning: Metal 4.x MPP prefill unavailable (%s). Falling back to slower Metal 3.1 2-bit GEMV prefill; "
                    "requires macOS 26+ (Metal 4.1 on macOS 27+) and an Apple M5-family GPU.\n",
                    mpp_err_msg.c_str());
            }
        }

        const auto t0 = std::chrono::steady_clock::now();
        const double t0_s = load_now_s();
        double t_after_hdr_emb = t0_s, t_after_layers = t0_s, t_after_work = t0_s;
        g_load_fd = open(model_path.c_str(), O_RDONLY);
        // Optional cold-vs-warm load measurement hook: bypass the unified buffer cache
        // for parallel weight preads when BONSAI2_LOAD_NOCACHE is set (default off).
        if (g_load_fd >= 0 && std::getenv("BONSAI2_LOAD_NOCACHE") != nullptr)
            (void)fcntl(g_load_fd, F_NOCACHE, 1);
        std::ifstream ifs(model_path, std::ios::binary);
        if (!ifs) throw std::runtime_error("Cannot open " + model_path);
        Bq35Header hdr{};
        ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        const bool b243_model = (std::memcmp(hdr.magic, "BQ350002", 8) == 0);
        if (!b243_model && std::memcmp(hdr.magic, "BQ350001", 8) != 0) throw std::runtime_error("Bad .bq35 magic");
        if (b243_model) std::fprintf(stderr, "Loaded BQ350002 (Base-243 5-trit, full prefill/decode/MTP path)\n");
        std::vector<uint8_t> flags(hdr.num_layers);
        ifs.read(reinterpret_cast<char*>(flags.data()), flags.size());

        const uint32_t D = hdr.hidden, Dff = hdr.inter, V = hdr.vocab;
        const uint32_t kd = hdr.nk * hdr.dk, vd = hdr.nv * hdr.dv, conv_dim = 2u * kd + vd;
        Q2Proj emb = read_q2(dev, ifs, b243_model);
        id<MTLBuffer> emb_signs = read_buf(dev, ifs, D * 2);
        id<MTLBuffer> final_norm = read_buf(dev, ifs, D * 2);
        Q2Proj lm_h = (hdr.tie_emb != 0) ? emb : read_q2(dev, ifs, b243_model);
        id<MTLBuffer> lm_signs = (hdr.tie_emb != 0) ? emb_signs : read_buf(dev, ifs, D * 2);
        t_after_hdr_emb = load_now_s();

        const bool adaptive_k = (!mtp_path.empty() && draft_k == 0u);
        const uint32_t max_k = adaptive_k ? 2u : draft_k;
        // Adaptive margin threshold: Base-243 v2 lowers it smoothly beyond 4K context
        // (2.0 at <=4K -> 1.5 at >=8K) so long-context drafts keep K=2.
        auto adapt_cur_k = [&](float margin, uint32_t pos) -> uint32_t {
            float thr = adapt_thresh;
            if (b243_model && pos > 4096u) {
                const float t = std::min(1.0f, float(pos - 4096u) / 4096.0f);
                thr = adapt_thresh - 0.5f * t;
            }
            return (margin >= thr) ? 2u : 1u;
        };
        // Slot-count/layout unification (W6-T4): ONE layout for both serve --slots N and
        // the --batch-decode/--batch-spec CLI harness:
        //  * FullAttn KV is slot-major per layer [n_resident_slots][max_seq+128][nkv][hd]
        //    FP16; slot 0 starts at offset 0 (single-slot/snapshot addressing unchanged)
        //    and resident slot s is addressed at byte offset s*kv_slice_bytes.
        //  * GDN conv/SSM pool is global: resident slots [0..n_resident_slots), MTP
        //    rollback scratch slots [n_resident_slots..n_gdn_slots) (max_k+1). Only the
        //    single solo decoding stream runs Adaptive MTP, so the scratch slots are shared
        //    and exported back to the resident slot when that stream joins a batched step.
        const uint32_t serve_n_slots = (serve_port > 0) ? uint32_t(std::max(1, slots_arg)) : 1u;
        const uint32_t batch_n_slots = (batch_decode && batch_slots > 1) ? uint32_t(batch_slots) : 1u;
        const uint32_t n_resident_slots = (serve_port > 0) ? std::max(serve_n_slots, batch_n_slots) : batch_n_slots;
        const uint32_t gdn_alt_base = n_resident_slots + (mtp_path.empty() ? 0u : (max_k + 1u));
        const bool ar_need_state = async_reasoning || !vkv_oracle.empty();
        const uint32_t ar_gdn_slots_need = mtp_path.empty() ? (tme::kArGdnSlotTmp1 + 1u) : tme::kArGdnNumSlots;
        const uint32_t n_gdn_slots_base = gdn_alt_base + ((batch_mtp && !mtp_path.empty()) ? n_resident_slots : 0u);
        const uint32_t n_gdn_slots = ar_need_state
            ? std::max<uint32_t>(n_gdn_slots_base, ar_gdn_slots_need)
            : n_gdn_slots_base;
        // W7-T3 / W8-T3 auto-gate: --batch-mtp only speculates when the measured batched
        // K=1 net tok/s strictly beats plain M=B batched decode for this active batch size
        // and context position. Auto table (realistic code/chat prompts, max_new=64,
        // pos 512/2048/4096/8192; .research/experiments/exp_161_*):
        //   B=2: wins at every position (1.09x-1.21x) -> minpos 0
        //   B=3: loses at 512/2048, neutral at 4096, wins at 8192 (+5.7%) -> minpos 8192
        //   B=4: Wave-8 Track-2 M=8 narrow MPP verify (M=2B=8) wins at every position
        //        (v1 1.23-1.35x, v2 1.05-1.14x, pos 512/2048/4096/8192; exp_173/172 fixed
        //        in prefill conv carryover) -> minpos 0
        // Env overrides (clean, precedence: explicit B list > per-B minpos > global minpos >
        // auto table):
        //   BONSAI2_BATCH_MTP_B="2,3,4"          explicit batch-size enable list
        //   BONSAI2_BATCH_MTP_MINPOS=N           global minimum context position
        //   BONSAI2_BATCH_MTP_MINPOS_B2/B3/B4=N  per-batch minimum context position
        auto batch_mtp_allowed = [&](uint32_t active_b, uint32_t min_pos) -> bool {
            if (!batch_mtp || active_b < 2u || active_b > 8u) return false;
            static const uint32_t kAutoMinPos[9] = {0u, 0u, 0u, 8192u, 0u, 0u, 0u, 0u, 0u};
            auto per_b_env = [](uint32_t b) -> const char* {
                char key[40];
                std::snprintf(key, sizeof(key), "BONSAI2_BATCH_MTP_MINPOS_B%u", b);
                return std::getenv(key);
            };
            const char* ev = std::getenv("BONSAI2_BATCH_MTP_B");
            const bool explicit_mask = (ev != nullptr && ev[0] != '\0');
            uint32_t mask = 0u;
            if (explicit_mask) {
                for (const char* q = ev; *q; ++q)
                    if (*q >= '2' && *q <= '8') mask |= 1u << uint32_t(*q - '2');
            } else {
                for (uint32_t b = 2u; b <= 8u; ++b)
                    if (kAutoMinPos[b] != 0xFFFFFFFFu || per_b_env(b) != nullptr)
                        mask |= 1u << (b - 2u);
            }
            if ((mask & (1u << (active_b - 2u))) == 0u) return false;
            uint32_t minpos = explicit_mask ? 0u : kAutoMinPos[active_b];
            if (minpos == 0xFFFFFFFFu) minpos = 0u;
            if (const char* ep = std::getenv("BONSAI2_BATCH_MTP_MINPOS"))
                minpos = uint32_t(std::max(0, std::atoi(ep)));
            if (const char* epb = per_b_env(active_b))
                minpos = uint32_t(std::max(0, std::atoi(epb)));
            return min_pos >= minpos;
        };
        const uint32_t gdn_pool_slots = n_gdn_slots;
        // Unified slot-major KV layout: [n_resident_slots][max_seq+128][nkv][hd] FP16.
        const uint32_t kv_slice_rows = max_seq + 128u;
        const uint32_t kv_slice_halfs = kv_slice_rows * hdr.nkv * hdr.hd;
        const std::size_t kv_slice_bytes = std::size_t(kv_slice_halfs) * 2u;
        std::vector<Q35Layer> layers(hdr.num_layers);
        std::size_t weight_bytes = 0;
        for (uint32_t i = 0; i < hdr.num_layers; ++i) {
            auto& ly = layers[i]; ly.is_linear = (flags[i] != 0);
            ly.in_norm = read_buf(dev, ifs, D * 2); ly.post_norm = read_buf(dev, ifs, D * 2);
            if (ly.is_linear) {
                ly.gdn_signs = read_buf(dev, ifs, D * 2);
                ly.in_qkv = read_q2(dev, ifs, b243_model); ly.in_z = read_q2(dev, ifs, b243_model);
                ly.in_a = read_buf(dev, ifs, std::size_t(hdr.nv) * D * 2);
                ly.in_b = read_buf(dev, ifs, std::size_t(hdr.nv) * D * 2);
                ly.conv_w = read_buf(dev, ifs, std::size_t(conv_dim) * hdr.conv_k * 4);
                ly.A_log = read_buf(dev, ifs, hdr.nv * 4); ly.dt_bias = read_buf(dev, ifs, hdr.nv * 4);
                ly.gdn_norm = read_buf(dev, ifs, hdr.dv * 2);
                ly.out_signs = read_buf(dev, ifs, vd * 2); ly.out_proj = read_q2(dev, ifs, b243_model);
                ly.conv_pool = [dev newBufferWithLength:std::size_t(gdn_pool_slots) * 3ULL * conv_dim * 2 options:MTLResourceStorageModeShared];
                ly.ssm_pool  = [dev newBufferWithLength:std::size_t(gdn_pool_slots) * hdr.nv * hdr.dv * hdr.dk * 4 options:MTLResourceStorageModeShared];
                std::memset(ly.conv_pool.contents, 0, ly.conv_pool.length);
                std::memset(ly.ssm_pool.contents, 0, ly.ssm_pool.length);
                ly.cur_slot = 0u;
                weight_bytes += q2_weight_bytes(ly.in_qkv) + q2_weight_bytes(ly.in_z) + q2_weight_bytes(ly.out_proj);
            } else {
                ly.qkv_signs = read_buf(dev, ifs, D * 2); ly.qkv_proj = read_q2(dev, ifs, b243_model);
                ly.q_norm = read_buf(dev, ifs, hdr.hd * 2); ly.k_norm = read_buf(dev, ifs, hdr.hd * 2);
                ly.o_signs = read_buf(dev, ifs, hdr.nh * hdr.hd * 2); ly.o_proj = read_q2(dev, ifs, b243_model);
                // H3a: MPP attention reads full BK=64 K/V tiles (up to max_seq+63 rows) and needs
                // unwritten V rows to be zero (0*NaN padding safety). +64 padding rows, V zeroed.
                const std::size_t kv_bytes = kv_slice_bytes * std::size_t(n_resident_slots);
                ly.k_cache = [dev newBufferWithLength:kv_bytes options:MTLResourceStorageModeShared];
                ly.v_cache = [dev newBufferWithLength:kv_bytes options:MTLResourceStorageModeShared];
                {
                    static const bool poison_kv = (std::getenv("BONSAI_POISON_BUFFERS") != nullptr);
                    if (poison_kv) std::memset(ly.k_cache.contents, 0x7F, kv_bytes);
                }
                std::memset(ly.v_cache.contents, 0, kv_bytes);
                weight_bytes += q2_weight_bytes(ly.qkv_proj) + q2_weight_bytes(ly.o_proj);
            }
            ly.gu_signs = read_buf(dev, ifs, D * 2); ly.gu_proj = read_q2(dev, ifs, b243_model);
            ly.down_signs = read_buf(dev, ifs, Dff * 2); ly.down_proj = read_q2(dev, ifs, b243_model);
            weight_bytes += q2_weight_bytes(ly.gu_proj) + q2_weight_bytes(ly.down_proj);
        }
        run_copy_jobs();
        if (g_load_fd >= 0) { close(g_load_fd); g_load_fd = -1; }
        // H1b: build padded FP16 GDN in_proj_a/b concat buffers after queued pread jobs land.
        for (uint32_t i = 0; i < hdr.num_layers; ++i) {
            auto& ly = layers[i];
            if (!ly.is_linear || hdr.nv == 0u || hdr.nv > 64u) continue;
            const std::size_t pad_bytes = std::size_t(128u) * D * 2u;
            const std::size_t ab_bytes = std::size_t(hdr.nv) * D * 2u;
            ly.in_ab_pad = [dev newBufferWithLength:pad_bytes options:MTLResourceStorageModeShared];
            std::memset(ly.in_ab_pad.contents, 0, pad_bytes);
            std::memcpy(ly.in_ab_pad.contents, ly.in_a.contents, ab_bytes);
            std::memcpy(static_cast<char*>(ly.in_ab_pad.contents) + ab_bytes, ly.in_b.contents, ab_bytes);
        }
        {
            const double ts = load_timing_on() ? load_now_s() : 0.0;
            compute_sma_parallel();
            if (load_timing_on()) g_lt_sma += load_now_s() - ts;
        }
        t_after_layers = load_now_s();

        // In server mode request prompts may be up to max_seq tokens; size work buffers accordingly.
        uint32_t max_m = (serve_port > 0)
            ? std::max<uint32_t>(64u, max_seq)
            : std::max<uint32_t>(64u, uint32_t(prompt.size()));
        if (ar_need_state)
            max_m = std::max<uint32_t>(max_m, std::min<uint32_t>(max_seq, 2048u));
        if (profile_kernels == "decode" || profile_kernels == "verify")
            max_m = std::max<uint32_t>(max_m, std::max<uint32_t>(profile_pos, 4u));
        if (profile_kernels == "prefill")
            max_m = std::max<uint32_t>(max_m, uint32_t(prompt.size()));
        if (!batch_specs.empty()) max_m = std::max<uint32_t>(max_m, batch_work_m);
        static const bool g_poison_buffers = (std::getenv("BONSAI_POISON_BUFFERS") != nullptr);
        auto mk = [&](std::size_t n) {
            id<MTLBuffer> b = [dev newBufferWithLength:n options:MTLResourceStorageModeShared];
            if (g_poison_buffers && b != nil) std::memset(b.contents, 0x7F, b.length);
            return b;
        };
        // T19 + W9-2 H2c: when chunked prefill is enabled (plain CLI non-MTP path with M
        // aligned to 32 on W8A8 int8 or 256 on --prefill-fp16), per-token work buffers only
        // need one chunk's rows (max chunk length <= prefill_chunk).
        const uint32_t chunk_align = prefill_fp16 ? 256u : 32u;
        const bool can_shrink_work = (prefill_chunk > 0) && profile_kernels != "decode" && profile_kernels != "verify" &&
            mtp_path.empty() && serve_port == 0 && load_prefix_path.empty() &&
            (uint32_t(prefill_chunk) % 256u == 0u) && (uint32_t(prompt.size()) % chunk_align == 0u);
        const uint32_t work_m = can_shrink_work
            ? std::max<uint32_t>(64u, std::min<uint32_t>(uint32_t(prefill_chunk), max_m)) : max_m;
        id<MTLBuffer> tok_buf = mk(max_m * 4), x_buf = mk(std::size_t(work_m) * D * 2), norm_buf = mk(std::size_t(work_m) * D * 2);
        const uint32_t max_rot_d = std::max({D, Dff, vd, hdr.nh * hdr.hd});
        id<MTLBuffer> rot_buf = mk(std::size_t(work_m) * max_rot_d * 2);
        id<MTLBuffer> gs_buf  = mk(std::size_t(work_m) * (max_rot_d >> 7) * 4);
        id<MTLBuffer> xq_buf  = mk(std::size_t(work_m) * max_rot_d);
        id<MTLBuffer> sx_buf  = mk(std::size_t(work_m) * (max_rot_d >> 7) * 2u);
        id<MTLBuffer> qkv_buf = mk(std::size_t(work_m) * std::max(conv_dim, hdr.nh * 512u + 2u * hdr.nkv * 256u) * 2);
        id<MTLBuffer> conv_out = mk(std::size_t(work_m) * conv_dim * 2), z_buf = mk(std::size_t(work_m) * vd * 2);
        id<MTLBuffer> a_buf = mk(std::size_t(work_m) * hdr.nv * 2), b_buf = mk(std::size_t(work_m) * hdr.nv * 2);
        id<MTLBuffer> attn_out = mk(std::size_t(work_m) * std::max(vd, hdr.nh * hdr.hd) * 2), proj_out = mk(std::size_t(work_m) * D * 2);
        id<MTLBuffer> gu_buf = mk(std::size_t(work_m) * 2u * Dff * 2), act_buf = mk(std::size_t(work_m) * Dff * 2);
        id<MTLBuffer> logits = mk(std::size_t(V) * 4), out_tok = mk(64);
        id<MTLBuffer> attn_qrot = mk(std::size_t(std::max<uint32_t>(work_m + 32u, 4u)) * hdr.nh * hdr.hd * 2);
        const bool mt_multi_rows = batch_decode || !batch_spec_path.empty() || serve_port > 0;
        const uint32_t batch_max_m = std::max<uint32_t>(
            n_resident_slots,
            (batch_mtp && !mtp_path.empty()) ? std::min<uint32_t>(16u, 2u * n_resident_slots) : 1u);
        const uint32_t attn_part_rows = (mt_multi_rows || batch_mtp) ? std::max<uint32_t>(8u, batch_max_m) : 8u;
        id<MTLBuffer> attn_part = mk(std::size_t(attn_part_rows) * hdr.nh * 32u * 260u * 4);
        const bool gdn_wy_enabled = (std::getenv("BONSAI2_GDN_WY") == nullptr || std::atoi(std::getenv("BONSAI2_GDN_WY")) != 0);
        const uint32_t gdn_wy_mb_ch = (std::getenv("BONSAI2_GDN_WY_MB") != nullptr)
            ? std::max<uint32_t>(1u, std::min<uint32_t>(8u, uint32_t(std::atoi(std::getenv("BONSAI2_GDN_WY_MB"))))) : 8u;
        const bool gdn_wy_ready = gdn_wy_enabled && ps.gdn_wy_prep_qk != nil && ps.gdn_wy_wu != nil && ps.gdn_wy_rec != nil;
        const std::size_t gdn_wy_ws_halfs =
            std::size_t(8u) * hdr.nk * (4096u + 4096u + 1024u + 1024u) +
            std::size_t(8u) * hdr.nv * (1024u + 4096u + 4096u + 128u + 8u);
        id<MTLBuffer> gdn_wy_ws = gdn_wy_ready ? mk(gdn_wy_ws_halfs * 2u) : nil;
        const uint32_t lm_tgs = (V + 7u) / 8u;
        // W6-T2: batched decode M=B (up to 4) writes per-row lm_head partials; size the
        // argmax scratch for max(MTP verify rows, batched rows). Default path unchanged.
        // W6-T4: the multi-slot server also runs batched M=2..4 decode steps (hybrid
        // scheduler), so size the lm_head argmax partial scratch for 4 rows in serve mode
        // too (previously only --batch-decode/--batch-spec enabled it, which truncated
        // B=4 rows when --mtp sized the scratch to max_k+1=3).
        const uint32_t lm_mt_mult = std::max<uint32_t>(
            std::max<uint32_t>(
                mt_multi_rows ? std::max<uint32_t>(std::max<uint32_t>(8u, batch_max_m),
                                                   mtp_path.empty() ? 1u : (max_k + 1u))
                              : (mtp_path.empty() ? 1u : (max_k + 1u)),
                batch_mtp ? std::max<uint32_t>(8u, batch_max_m) : 1u),
            ar_need_state ? (mtp_path.empty() ? 2u : 4u) : 1u);
        id<MTLBuffer> tg_v = mk(std::size_t(lm_mt_mult) * lm_tgs * 4);
        id<MTLBuffer> tg_i = mk(std::size_t(lm_mt_mult) * lm_tgs * 4);
        id<MTLBuffer> logits_m2 = (!mtp_path.empty() && temp > 0.0f) ? mk(std::size_t(2u) * V * 4) : nil;
        // AsyncReasoning lazy/eager GPU buffer allocation (0 bytes overhead when unused).
        id<MTLBuffer> vkv_views_buf = nil, ar_sub_ids_buf = nil, ar_sub_out_buf = nil;
        id<MTLBuffer> ar_mtp_w_k = nil, ar_mtp_w_v = nil, ar_mtp_w_seed_h = nil;
        uint32_t ar_mtp_w_pos = 0u, ar_mtp_w_seed_tok = 0u;
        bool ar_mtp_w_has_seed = false;
        std::array<uint32_t, tme::AR_BLK_COUNT> ar_aff_pend{};
        std::array<bool, tme::AR_BLK_COUNT> ar_aff_flushed{};
        static constexpr uint32_t kArAffPendCap = 36u;
        bool ar_buffers_ready = false;
        auto ensure_ar_buffers = [&]() {
            if (ar_buffers_ready) return;
            vkv_views_buf = mk(std::size_t(2u) * sizeof(tme::VirtualKVViewDesc));
            ar_sub_ids_buf = mk(std::size_t(32u) * 4u);
            ar_sub_out_buf = mk(std::size_t(32u) * 4u);
            if (!mtp_path.empty()) {
                ar_mtp_w_k = mk(std::size_t(max_seq) * hdr.nkv * hdr.hd * 2u);
                ar_mtp_w_v = mk(std::size_t(max_seq) * hdr.nkv * hdr.hd * 2u);
                ar_mtp_w_seed_h = mk(std::size_t(D) * 2u);
            }
            if (logits_m2 == nil) logits_m2 = mk(std::size_t(2u) * V * 4);
            const std::size_t aff_bytes = std::size_t(hdr.nv) * 128u * 128u * 4u;
            const std::size_t req_conv = std::size_t(ar_gdn_slots_need) * 3ULL * conv_dim * 2u;
            const std::size_t req_ssm  = std::size_t(ar_gdn_slots_need) * hdr.nv * hdr.dv * hdr.dk * 4u;
            const int aff_blks[3] = {tme::AR_BLK_USER, tme::AR_BLK_THINKER, tme::AR_BLK_WRITER};
            const int pend_blks[2] = {tme::AR_BLK_THINKER, tme::AR_BLK_WRITER};
            for (auto& ly : layers) {
                if (!ly.is_linear) continue;
                if (ly.conv_pool.length < req_conv) {
                    ly.conv_pool = [dev newBufferWithLength:req_conv options:MTLResourceStorageModeShared];
                    std::memset(ly.conv_pool.contents, 0, req_conv);
                }
                if (ly.ssm_pool.length < req_ssm) {
                    ly.ssm_pool = [dev newBufferWithLength:req_ssm options:MTLResourceStorageModeShared];
                    std::memset(ly.ssm_pool.contents, 0, req_ssm);
                }
                for (int b : aff_blks) {
                    if (ly.gdn_A[b] == nil) ly.gdn_A[b] = mk(aff_bytes);
                    if (ly.gdn_B[b] == nil) ly.gdn_B[b] = mk(aff_bytes);
                }
                for (int b : pend_blks) {
                    if (ly.gdn_pc[b] == nil) ly.gdn_pc[b] = mk(std::size_t(kArAffPendCap) * conv_dim * 2u);
                    if (ly.gdn_pa[b] == nil) ly.gdn_pa[b] = mk(std::size_t(kArAffPendCap) * hdr.nv * 2u);
                    if (ly.gdn_pb[b] == nil) ly.gdn_pb[b] = mk(std::size_t(kArAffPendCap) * hdr.nv * 2u);
                }
            }
            ar_buffers_ready = true;
        };
        if (ar_need_state) ensure_ar_buffers();
        // H1d: device int8 scratch for the per-N-slab unpack + device GEMM prefill path.
        {
            long cap_mb = 12;
            long min_m = 1024;
            const char* ec = std::getenv("BONSAI2_SLAB_CAP_MB");
            const char* em = std::getenv("BONSAI2_SLAB_MIN_M");
            const char* ed = std::getenv("BONSAI2_SLAB");
            if (ec) cap_mb = std::max(1L, std::atol(ec));
            if (em) min_m = std::max(8L, std::atol(em));
            if (!ed || std::atoi(ed) != 0) {
                g_slab.cap = uint32_t(cap_mb) * 1024u * 1024u;
                g_slab.min_m = uint32_t(min_m);
                const MTLResourceOptions ro = MTLResourceStorageModeShared | MTLResourceCPUCacheModeDefaultCache;
                g_slab.b[0] = [dev newBufferWithLength:g_slab.cap options:ro];
                g_slab.b[1] = nil;
                g_slab.enabled = (ps.q2_slab_gemm != nil && g_slab.b[0] != nil);
            }
        }
        t_after_work = load_now_s();
        MtpHead mtp;
        if (!mtp_path.empty()) {
            mtp = load_mtp_head(dev, mtp_path, max_seq, max_m);
            if (adaptive_k)
                std::fprintf(stderr, "Loaded MTP v2 head (%s) | draft_k=adaptive(1..2, thr=%.2f) | gdn_slots=%u\n", mtp_path.c_str(), adapt_thresh, n_gdn_slots);
            else
                std::fprintf(stderr, "Loaded MTP v2 head (%s) | draft_k=%u | gdn_slots=%u\n", mtp_path.c_str(), draft_k, n_gdn_slots);
        }
        const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "Loaded %u Q3.5 layers (%.2f GB weights + %.2f GB g128 lm_head) in %.2f s | had=%u\n",
                     hdr.num_layers, weight_bytes / 1e9, q2_weight_bytes(lm_h) / 1e9, load_s, hdr.had_block);
        if (load_timing_on()) {
            const double now = load_now_s();
            std::fprintf(stderr,
                "LOAD_TIMING total=%.3fs phases: hdr+emb=%.3f layers(t_start=%.3f) workbufs=%.3f mtp=%.3f | "
                "read_buf: alloc=%.3f queue=%.3f nbuf=%zu bytes=%.2fGB | copy=%.3f sma=%.3f\n",
                load_s, t_after_hdr_emb - t0_s, t_after_layers - t0_s, t_after_work - t_after_layers,
                now - t_after_work,
                g_lt_alloc, g_lt_queue, g_lt_nbuf, double(g_lt_nbytes) / 1e9, g_lt_copy, g_lt_sma);
        }

        uint32_t gdn_snap_slots[4] = {0, 0, 0, 0};
        uint32_t gdn_slot_base = 0u;  // W6: first GDN pool slot of the currently bound sequence slot
        const uint32_t gdn_split_cap = (prefill_chunk > 0) ? uint32_t(prefill_chunk) : 0u;
        // T19 + W9-2 H2c: chunked prefill gate. With default W8A8 int8 prefill, every
        // M-dependent branch (do_ab MPP, gdn_rec_split, W8A8 MPP/slab, FullAttn BQ=16)
        // only depends on M >= 32 && M % 32 == 0, so C % 256 == 0 and M % 32 == 0 keeps
        // every chunk (including tail >= 32) on the exact same branch with bit-exact parity.
        // --prefill-fp16 keeps M % 256 == 0 to match q2_mpp256_256.
        auto chunk_enabled_for = [&](uint32_t M) -> bool {
            return prefill_chunk > 0 && (uint32_t(prefill_chunk) % 256u == 0u) &&
                   (M > uint32_t(prefill_chunk)) && (M % chunk_align == 0u);
        };
        // W6-T2: solo_slot is the resident slot used by the single-sequence paths
        // (base M=1 decode / Adaptive MTP); its KV slice is bound at solo_slot*kv_slice_bytes
        // and its GDN state lives in ly.cur_slot. Default 0 -> unchanged single-slot layout.
        uint32_t solo_slot = 0u;
        auto enc_layers = [&](id<MTLComputeCommandEncoder> e, uint32_t M, uint32_t pos, int mode, uint32_t snap_mode = 0u,
                              const uint32_t* b_slots = nullptr, const uint32_t* b_pos = nullptr,
                              int64_t kv_off_override = -1, const uint32_t* b_pair_alt = nullptr,
                              const uint32_t* b_gdn_slots = nullptr, bool concurrent_enc = false) {
            auto barr = [&]() { if (concurrent_enc) [e memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
            bool saved_snaps = false;
            const NSUInteger koff = (kv_off_override >= 0)
                ? NSUInteger(kv_off_override) : NSUInteger(solo_slot) * kv_slice_bytes;
            const float inv_sqrt_had = 1.0f / std::sqrt(float(hdr.had_block));
            // W7-T1/T2/T3: batched paths (b_slots != nullptr) always use the exact
            // multi-row GEMVs (no fused W8A8 int8 prefill kernels) so each row is
            // bit-identical to the M=1 base decode arithmetic.
            const bool exact_rows = (b_slots != nullptr);
            const bool fuse_base = (mode == 0) && (M >= 8u) && !prefill_fp16 && !exact_rows &&
                ps.fused_norm_nb5 != nil && ps.fused_fwht_nb5 != nil && ps.fused_fwht_nb6 != nil &&
                ps.fused_swiglu_nb17 != nil && ps.q2_int8_mpp != nil && hdr.had_block == 1024u &&
                D == 5120u && vd == 6144u && (hdr.nh * hdr.hd) == 6144u && Dff == 17408u;
            auto q8ok = [](const Q2Proj& pr, uint32_t Kexp) -> bool {
                return pr.sma != nil && pr.N > 0u && pr.K == Kexp && (((pr.K >> 7) & 1u) == 0u);
            };
            auto do_ab = [&](id<MTLComputeCommandEncoder> e, const Q35Layer& ly, uint32_t Mm) {
                Q35LinearParams lp_ab{Mm, hdr.nv, D, 0};
                const bool ab_mpp = (ps.f16_dense_ab != nil && ly.in_ab_pad != nil &&
                                     Mm >= 32u && (Mm % 32u) == 0u);
                const bool ab_b4 = (!ab_mpp && ps.dense_mv2_b4 != nil && (hdr.nv % 16u) == 0u);
                [e setComputePipelineState: ab_mpp ? ps.f16_dense_ab : (ab_b4 ? ps.dense_mv2_b4 : ps.dense_mv2)];
                [e setBuffer:norm_buf offset:0 atIndex:0];
                if (ab_mpp) {
                    [e setBuffer:ly.in_ab_pad offset:0 atIndex:1];
                    [e setBuffer:a_buf offset:0 atIndex:2]; [e setBuffer:b_buf offset:0 atIndex:3];
                    [e setBytes:&lp_ab length:sizeof(lp_ab) atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(2u, (Mm + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [e setBuffer:ly.in_a offset:0 atIndex:1]; [e setBuffer:ly.in_b offset:0 atIndex:2];
                    [e setBuffer:a_buf offset:0 atIndex:3]; [e setBuffer:b_buf offset:0 atIndex:4];
                    [e setBytes:&lp_ab length:sizeof(lp_ab) atIndex:5];
                    [e dispatchThreadgroups:(ab_b4 ? MTLSizeMake((hdr.nv + 15u) / 16u, Mm, 2) : MTLSizeMake((hdr.nv + 3u) / 4u, Mm, 2)) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            };
            auto do_conv_rec = [&](id<MTLComputeCommandEncoder> e, const Q35Layer& ly, uint32_t Mm, uint32_t snap_mode, bool& saved_snaps, uint32_t layer_idx) {
                if (b_slots != nullptr && b_pair_alt != nullptr) {
                    // W7-T3: paired 2-token-per-slot verify (M = 2*npairs): causal conv with
                    // per-pair snapshot to alt slot after row 2p; per-pair GDN recurrence M=2
                    // snap=1 with s_in = cur slot and s_out = {alt, cur} (state after token0 ->
                    // alt, state after token1 -> cur; values bit-identical to the B=1 M=2 snap
                    // path). Rejected drafts swap cur/alt pointers (zero copy).
                    const uint32_t npairs = Mm >> 1;
                    const uint32_t* gdn_row = (b_gdn_slots != nullptr) ? b_gdn_slots : b_slots;
                    struct ConvPair16 { uint32_t slots[16]; uint32_t alts[8]; };
                    ConvPair16 cp16{};
                    for (uint32_t r = 0u; r < 16u; ++r) cp16.slots[r] = (r < Mm) ? gdn_row[r] : 0u;
                    for (uint32_t p = 0u; p < 8u; ++p) cp16.alts[p] = (p < npairs) ? b_pair_alt[p] : b_pair_alt[0];
                    const U4 p0{Mm, conv_dim, 1u, 0u};
                    [e setComputePipelineState:ps.gdn_conv_batched16];
                    [e setBuffer:qkv_buf offset:0 atIndex:0]; [e setBuffer:ly.conv_w offset:0 atIndex:1];
                    [e setBuffer:ly.conv_pool offset:0 atIndex:2]; [e setBuffer:conv_out offset:0 atIndex:3];
                    [e setBytes:&p0 length:sizeof(p0) atIndex:4];
                    [e setBytes:&cp16 length:sizeof(cp16) atIndex:5];
                    [e dispatchThreadgroups:MTLSizeMake((conv_dim + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barr();
                    for (uint32_t p = 0u; p < npairs; ++p) {
                        const uint32_t sl = gdn_row[2u * p];
                        const uint32_t alt = b_pair_alt[p];
                        uint32_t so_row[4] = {alt, sl, sl, sl};
                        Q35GdnParams gp2{2u, hdr.nk, hdr.nv, hdr.dk, hdr.dv, hdr.conv_k, hdr.eps, sl | (1u << 16)};
                        [e setComputePipelineState:ps.gdn_rec];
                        [e setBuffer:conv_out offset:NSUInteger(2u * p) * conv_dim * 2 atIndex:0];
                        [e setBuffer:z_buf offset:NSUInteger(2u * p) * vd * 2 atIndex:1];
                        [e setBuffer:a_buf offset:NSUInteger(2u * p) * hdr.nv * 2 atIndex:2];
                        [e setBuffer:b_buf offset:NSUInteger(2u * p) * hdr.nv * 2 atIndex:3];
                        [e setBuffer:ly.A_log offset:0 atIndex:4]; [e setBuffer:ly.dt_bias offset:0 atIndex:5];
                        [e setBuffer:ly.gdn_norm offset:0 atIndex:6]; [e setBuffer:ly.ssm_pool offset:0 atIndex:7];
                        [e setBuffer:attn_out offset:NSUInteger(2u * p) * vd * 2 atIndex:8];
                        [e setBytes:&gp2 length:sizeof(gp2) atIndex:9];
                        [e setBytes:so_row length:sizeof(so_row) atIndex:10];
                        [e dispatchThreadgroups:MTLSizeMake(hdr.nv, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    return;
                }
                if (b_slots != nullptr) {
                    // Batched per-slot causal conv (row b -> conv_pool[slot_ids[b]], in place).
                    uint32_t sl16[16] = {0};
                    for (uint32_t bb = 0u; bb < Mm && bb < 16u; ++bb) sl16[bb] = b_slots[bb];
                    uint32_t cp_b[4] = {Mm, conv_dim, 0u, 0u};
                    [e setComputePipelineState:ps.gdn_conv_batched];
                    [e setBuffer:qkv_buf offset:0 atIndex:0]; [e setBuffer:ly.conv_w offset:0 atIndex:1];
                    [e setBuffer:ly.conv_pool offset:0 atIndex:2]; [e setBuffer:conv_out offset:0 atIndex:3];
                    [e setBytes:cp_b length:sizeof(cp_b) atIndex:4]; [e setBytes:sl16 length:sizeof(sl16) atIndex:5];
                    [e dispatchThreadgroups:MTLSizeMake((conv_dim + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barr();
                    // Per-slot recurrent step: dispatch the existing M=1 gdn_recurrent_norm_q35
                    // once per row on its own slot slice (s_in = s_out = slot_ids[b], row b
                    // buffer offsets). Reusing the exact B=1 kernel (same H2 8-lane regstate
                    // geometry, one head-slot state slice per row) is bit-identical to the
                    // base M=1 decode; a row-parallel batched variant was measured to differ
                    // by 1-ULP on rare near-tie rows under mathMode fast (DEAD_ENDS), so the
                    // exact path reuses the M=1 kernel indexed by slot_id[b] + row.
                    // On the concurrent encoder, all B independent slot dispatches overlap
                    // without inter-slot barriers, merging 8/20 wave tails bit-exactly.
                    for (uint32_t bb = 0u; bb < Mm; ++bb) {
                        const uint32_t sl = b_slots[bb];
                        uint32_t so_row[4] = {sl, sl, sl, sl};
                        Q35GdnParams gp1{1u, hdr.nk, hdr.nv, hdr.dk, hdr.dv, hdr.conv_k, hdr.eps, sl};
                        [e setComputePipelineState:ps.gdn_rec];
                        [e setBuffer:conv_out offset:NSUInteger(bb) * conv_dim * 2 atIndex:0];
                        [e setBuffer:z_buf offset:NSUInteger(bb) * vd * 2 atIndex:1];
                        [e setBuffer:a_buf offset:NSUInteger(bb) * hdr.nv * 2 atIndex:2];
                        [e setBuffer:b_buf offset:NSUInteger(bb) * hdr.nv * 2 atIndex:3];
                        [e setBuffer:ly.A_log offset:0 atIndex:4]; [e setBuffer:ly.dt_bias offset:0 atIndex:5];
                        [e setBuffer:ly.gdn_norm offset:0 atIndex:6]; [e setBuffer:ly.ssm_pool offset:0 atIndex:7];
                        [e setBuffer:attn_out offset:NSUInteger(bb) * vd * 2 atIndex:8];
                        [e setBytes:&gp1 length:sizeof(gp1) atIndex:9];
                        [e setBytes:so_row length:sizeof(so_row) atIndex:10];
                        [e dispatchThreadgroups:MTLSizeMake(hdr.nv, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    return;
                }
                uint32_t so[4] = {ly.cur_slot, ly.cur_slot, ly.cur_slot, ly.cur_slot};
                if (snap_mode != 0u) {
                    // Scratch rollback slots live in [n_resident_slots, n_gdn_slots) so MTP
                    // snapshots never overwrite another resident sequence's state; classic
                    // single-slot (n_resident_slots=1) yields the identical 1,2,3 order.
                    // so[0] must stay the sequence's current slot: MTP snapshot m=0 writes
                    // the state after token 0 back to the same slot. Remaining snapshot
                    // targets so[1..3] come from the shared scratch slots [n_resident, n_gdn),
                    // never another resident sequence's slot (W6-T4 fix: k=0 overwrote a
                    // neighbouring resident slot when the solo stream rolled into scratch).
                    // W7-T3: restrict solo MTP rollback scratch to [n_resident, gdn_alt_base);
                    // slots >= gdn_alt_base are per-resident-slot batched rollback snapshots
                    // and must never be overwritten by an unrelated solo stream.
                    uint32_t k = 1;
                    for (uint32_t sl = n_resident_slots; sl < gdn_alt_base && k < 4u; ++sl) if (sl != ly.cur_slot) so[k++] = sl;
                    if (!batch_mtp)
                        for (uint32_t sl = 0; sl < n_resident_slots && k < 4u; ++sl) if (sl != ly.cur_slot) so[k++] = sl;
                    if (!saved_snaps) { std::memcpy(gdn_snap_slots, so, sizeof(so)); saved_snaps = true; }
                }
                uint32_t cp[4] = {Mm, conv_dim, snap_mode, ly.cur_slot};
                const bool conv_par = (snap_mode == 0u && Mm >= 8u && ps.gdn_conv_par != nil);
                if (conv_par) {
                    static const char* sim_env = std::getenv("BONSAI_SIMULATE_CONV_RACE");
                    if (sim_env != nullptr) {
                        static const char* ly_env = std::getenv("BONSAI_SIM_RACE_LAYER");
                        static const char* sl_env = std::getenv("BONSAI_SIM_RACE_SLOT");
                        const bool ly_ok = (ly_env == nullptr) || (uint32_t(std::atoi(ly_env)) == layer_idx);
                        const bool sl_ok = (sl_env == nullptr) || (uint32_t(std::atoi(sl_env)) == ly.cur_slot);
                        if (ly_ok && sl_ok) cp[2] |= 0x80000000u;
                    }
                }
                [e setComputePipelineState:conv_par ? ps.gdn_conv_par : ps.gdn_conv];
                [e setBuffer:qkv_buf offset:0 atIndex:0]; [e setBuffer:ly.conv_w offset:0 atIndex:1];
                [e setBuffer:ly.conv_pool offset:0 atIndex:2]; [e setBuffer:conv_out offset:0 atIndex:3];
                [e setBytes:cp length:sizeof(cp) atIndex:4]; [e setBytes:so length:sizeof(so) atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake((conv_dim + 255u) / 256u, conv_par ? (Mm + 3u) / 4u : 1u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                const bool rec_split = (snap_mode == 0u && Mm >= 32u && Mm <= gdn_split_cap &&
                    ps.gdn_rec_split != nil && ps.gdn_gate_norm != nil &&
                    uint64_t(Mm) * uint64_t(vd) * 4u <= uint64_t(rot_buf.length));
                const uint32_t wy_mb_tok = gdn_wy_mb_ch * 32u;
                const bool rec_wy = (rec_split && gdn_wy_ready && Mm >= 64u &&
                    gdn_wy_ws != nil && hdr.dk == 128u && hdr.dv == 128u);
                if (rec_wy) {
                    struct Q35GdnWy32Params { uint32_t M, m_off, mb_len, n_ch, nk, nv, s_in, s_out; };
                    for (uint32_t mb0 = 0u; mb0 < Mm; mb0 += wy_mb_tok) {
                        const uint32_t mb_len = std::min<uint32_t>(wy_mb_tok, Mm - mb0);
                        const uint32_t n_ch = (mb_len + 31u) / 32u;
                        Q35GdnWy32Params wp{Mm, mb0, mb_len, n_ch, hdr.nk, hdr.nv, (mb0 == 0u) ? ly.cur_slot : so[0], so[0]};
                        [e setComputePipelineState:ps.gdn_wy_prep_qk];
                        [e setBuffer:conv_out offset:0 atIndex:0]; [e setBuffer:gdn_wy_ws offset:0 atIndex:1];
                        [e setBytes:&wp length:sizeof(wp) atIndex:2];
                        [e dispatchThreadgroups:MTLSizeMake(hdr.nk, n_ch, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        [e setComputePipelineState:ps.gdn_wy_wu];
                        [e setBuffer:conv_out offset:0 atIndex:0]; [e setBuffer:a_buf offset:0 atIndex:1];
                        [e setBuffer:b_buf offset:0 atIndex:2]; [e setBuffer:ly.A_log offset:0 atIndex:3];
                        [e setBuffer:ly.dt_bias offset:0 atIndex:4]; [e setBuffer:gdn_wy_ws offset:0 atIndex:5];
                        [e setBytes:&wp length:sizeof(wp) atIndex:6];
                        [e dispatchThreadgroups:MTLSizeMake(hdr.nv, n_ch, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        [e setComputePipelineState:ps.gdn_wy_rec];
                        [e setBuffer:gdn_wy_ws offset:0 atIndex:0]; [e setBuffer:rot_buf offset:0 atIndex:1];
                        [e setBuffer:ly.ssm_pool offset:0 atIndex:2]; [e setBytes:&wp length:sizeof(wp) atIndex:3];
                        [e dispatchThreadgroups:MTLSizeMake(hdr.nv * 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    Q35GdnParams gp{Mm, hdr.nk, hdr.nv, hdr.dk, hdr.dv, hdr.conv_k, hdr.eps, ly.cur_slot};
                    [e setComputePipelineState:ps.gdn_gate_norm];
                    [e setBuffer:rot_buf offset:0 atIndex:0]; [e setBuffer:z_buf offset:0 atIndex:1];
                    [e setBuffer:ly.gdn_norm offset:0 atIndex:2]; [e setBuffer:attn_out offset:0 atIndex:3];
                    [e setBytes:&gp length:sizeof(gp) atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(hdr.nv, Mm, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else if (rec_split) {
                    Q35GdnParams gp{Mm, hdr.nk, hdr.nv, hdr.dk, hdr.dv, hdr.conv_k, hdr.eps, ly.cur_slot};
                    [e setComputePipelineState:ps.gdn_rec_split];
                    [e setBuffer:conv_out offset:0 atIndex:0]; [e setBuffer:a_buf offset:0 atIndex:1];
                    [e setBuffer:b_buf offset:0 atIndex:2]; [e setBuffer:ly.A_log offset:0 atIndex:3];
                    [e setBuffer:ly.dt_bias offset:0 atIndex:4]; [e setBuffer:rot_buf offset:0 atIndex:5];
                    [e setBuffer:ly.ssm_pool offset:0 atIndex:6]; [e setBytes:&gp length:sizeof(gp) atIndex:7];
                    [e setBytes:so length:sizeof(so) atIndex:8];
                    [e dispatchThreadgroups:MTLSizeMake(hdr.nv * 2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [e setComputePipelineState:ps.gdn_gate_norm];
                    [e setBuffer:rot_buf offset:0 atIndex:0]; [e setBuffer:z_buf offset:0 atIndex:1];
                    [e setBuffer:ly.gdn_norm offset:0 atIndex:2]; [e setBuffer:attn_out offset:0 atIndex:3];
                    [e setBytes:&gp length:sizeof(gp) atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(hdr.nv, Mm, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    Q35GdnParams gp{Mm, hdr.nk, hdr.nv, hdr.dk, hdr.dv, hdr.conv_k, hdr.eps, ly.cur_slot | (snap_mode << 16)};
                    [e setComputePipelineState:ps.gdn_rec];
                    [e setBuffer:conv_out offset:0 atIndex:0]; [e setBuffer:z_buf offset:0 atIndex:1];
                    [e setBuffer:a_buf offset:0 atIndex:2]; [e setBuffer:b_buf offset:0 atIndex:3];
                    [e setBuffer:ly.A_log offset:0 atIndex:4]; [e setBuffer:ly.dt_bias offset:0 atIndex:5];
                    [e setBuffer:ly.gdn_norm offset:0 atIndex:6]; [e setBuffer:ly.ssm_pool offset:0 atIndex:7];
                    [e setBuffer:attn_out offset:0 atIndex:8]; [e setBytes:&gp length:sizeof(gp) atIndex:9];
                    [e setBytes:so length:sizeof(so) atIndex:10];
                    [e dispatchThreadgroups:MTLSizeMake(hdr.nv, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            };
            for (uint32_t i = 0; i < hdr.num_layers; ++i) {
                const auto& ly = layers[i];
                if (mode == 1 && !ly.is_linear) continue;
                if (mode == 2 && ly.is_linear) continue;
                const bool fuse_q = fuse_base && q8ok(ly.gu_proj, D) && q8ok(ly.down_proj, Dff) &&
                    (ly.is_linear ? (q8ok(ly.in_qkv, D) && q8ok(ly.in_z, D) && q8ok(ly.out_proj, vd))
                                  : (q8ok(ly.qkv_proj, D) && q8ok(ly.o_proj, hdr.nh * hdr.hd)));
                if (fuse_q) {
                    const bool has_res = (i != 0u);
                    const uint32_t flags = (has_res ? 1u : 0u) | (ly.is_linear ? 2u : 0u);
                    enc_fused_norm_q(e, ps, x_buf, has_res ? proj_out : x_buf, ly.in_norm,
                                     ly.is_linear ? ly.gdn_signs : ly.qkv_signs,
                                     xq_buf, sx_buf, gs_buf, norm_buf, M, D, flags, hdr.eps, inv_sqrt_had);
                    if (ly.is_linear) {
                        enc_q2_preq(e, ps, xq_buf, sx_buf, ly.in_qkv, qkv_buf, M);
                        enc_q2_preq(e, ps, xq_buf, sx_buf, ly.in_z, z_buf, M);
                        do_ab(e, ly, M);
                        do_conv_rec(e, ly, M, snap_mode, saved_snaps, i);
                        enc_fused_fwht_q(e, ps, attn_out, ly.out_signs, xq_buf, sx_buf, gs_buf, M, vd, inv_sqrt_had);
                        enc_q2_preq(e, ps, xq_buf, sx_buf, ly.out_proj, proj_out, M);
                    } else {
                        enc_q2_preq(e, ps, xq_buf, sx_buf, ly.qkv_proj, qkv_buf, M);
                        if (b_slots != nullptr)
                            enc_q35_attn_batched(e, ps, hdr, ly, qkv_buf, attn_out, M, b_slots, b_pos, max_seq,
                                                 kv_slice_halfs, attn_qrot, attn_part);
                        else
                            enc_q35_attn(e, ps, hdr, ly, qkv_buf, attn_out, M, pos, max_seq, attn_qrot, attn_part, koff);
                        enc_fused_fwht_q(e, ps, attn_out, ly.o_signs, xq_buf, sx_buf, gs_buf, M, hdr.nh * hdr.hd, inv_sqrt_had);
                        enc_q2_preq(e, ps, xq_buf, sx_buf, ly.o_proj, proj_out, M);
                    }
                    enc_fused_norm_q(e, ps, x_buf, proj_out, ly.post_norm, ly.gu_signs,
                                     xq_buf, sx_buf, gs_buf, norm_buf, M, D, 1u, hdr.eps, inv_sqrt_had);
                    enc_q2_preq(e, ps, xq_buf, sx_buf, ly.gu_proj, gu_buf, M);
                    enc_fused_swiglu_q(e, ps, gu_buf, ly.down_signs, xq_buf, sx_buf, gs_buf, M, Dff, inv_sqrt_had);
                    enc_q2_preq(e, ps, xq_buf, sx_buf, ly.down_proj, proj_out, M);
                    continue;
                }
                enc_norm(e, ps, x_buf, (i == 0 || mode != 0) ? nil : proj_out, ly.in_norm, norm_buf, M, D, hdr.eps);
                barr();
                if (ly.is_linear) {
                    enc_fwht(e, ps, norm_buf, ly.gdn_signs, rot_buf, gs_buf, M, D, hdr.had_block, 0u);
                    barr();
                    enc_q2_pair(e, ps, rot_buf, gs_buf, xq_buf, sx_buf, ly.in_qkv, qkv_buf, ly.in_z, z_buf, M, prefill_fp16, exact_rows);
                    do_ab(e, ly, M);
                    barr();
                    do_conv_rec(e, ly, M, snap_mode, saved_snaps, i);
                    barr();
                    enc_fwht(e, ps, attn_out, ly.out_signs, rot_buf, gs_buf, M, vd, hdr.had_block, 0u);
                    barr();
                    enc_q2(e, ps, rot_buf, gs_buf, xq_buf, sx_buf, ly.out_proj, proj_out, M, prefill_fp16, exact_rows);
                    barr();
                } else {
                    enc_fwht(e, ps, norm_buf, ly.qkv_signs, rot_buf, gs_buf, M, D, hdr.had_block, 0u);
                    barr();
                    enc_q2(e, ps, rot_buf, gs_buf, xq_buf, sx_buf, ly.qkv_proj, qkv_buf, M, prefill_fp16, exact_rows);
                    barr();
                    if (b_slots != nullptr && b_pair_alt != nullptr)
                        enc_q35_attn_batched_pair(e, ps, hdr, ly, qkv_buf, attn_out, M >> 1, b_slots, b_pos, max_seq,
                                                  kv_slice_halfs, attn_qrot, attn_part, concurrent_enc);
                    else if (b_slots != nullptr)
                        enc_q35_attn_batched(e, ps, hdr, ly, qkv_buf, attn_out, M, b_slots, b_pos, max_seq,
                                             kv_slice_halfs, attn_qrot, attn_part, concurrent_enc);
                    else
                        enc_q35_attn(e, ps, hdr, ly, qkv_buf, attn_out, M, pos, max_seq, attn_qrot, attn_part, koff);
                    barr();
                    enc_fwht(e, ps, attn_out, ly.o_signs, rot_buf, gs_buf, M, hdr.nh * hdr.hd, hdr.had_block, 0u);
                    barr();
                    enc_q2(e, ps, rot_buf, gs_buf, xq_buf, sx_buf, ly.o_proj, proj_out, M, prefill_fp16, exact_rows);
                    barr();
                }
                enc_norm(e, ps, x_buf, proj_out, ly.post_norm, norm_buf, M, D, hdr.eps);
                barr();
                enc_fwht(e, ps, norm_buf, ly.gu_signs, rot_buf, gs_buf, M, D, hdr.had_block, 0u);
                barr();
                enc_q2(e, ps, rot_buf, gs_buf, xq_buf, sx_buf, ly.gu_proj, gu_buf, M, prefill_fp16, exact_rows);
                barr();
                {
                    Q35FwhtParams fp{M, Dff, hdr.had_block, 0u, inv_sqrt_had, 0, 0, 0};
                    [e setComputePipelineState:ps.swiglu_fwht];
                    [e setBuffer:gu_buf offset:0 atIndex:0]; [e setBuffer:ly.down_signs offset:0 atIndex:1];
                    [e setBuffer:rot_buf offset:0 atIndex:2]; [e setBuffer:gs_buf offset:0 atIndex:3];
                    [e setBytes:&fp length:sizeof(fp) atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(Dff / hdr.had_block, M, 1) threadsPerThreadgroup:MTLSizeMake(hdr.had_block >> 2, 1, 1)];
                }
                barr();
                enc_q2(e, ps, rot_buf, gs_buf, xq_buf, sx_buf, ly.down_proj, proj_out, M, prefill_fp16, exact_rows);
                barr();
            }
        };

        // W7-T2: multi-row lm_head argmax for M=1..8. Rows are processed in blocks of
        // up to 4 (existing m4 / m3 / m2 / m1 kernels, arithmetic identical per row to
        // the B=1 lm_head argmax), with X/GS/tv/ti/out_tok offset by row0. For M<=4 this
        // is exactly the previous single-block dispatch.
        auto enc_lm_arg_mt = [&](id<MTLComputeCommandEncoder> e, uint32_t M, bool concurrent_enc = false) {
            enc_fwht(e, ps, norm_buf, lm_signs, rot_buf, gs_buf, M, D, hdr.had_block, 0u);
            if (concurrent_enc) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
            uint32_t vp[2] = {V, D};
            // W9-5: M=9..16 native BM=16 narrow int2b MPP lm_head + fused TG argmax (v1 & v2).
            if (!lm_h.b243 && M >= 9u && M <= 16u && !g_batch_exact_scalar && !g_m8_scalar_verify &&
                ps.lm_mpp_v1_m16 != nil && (V & 31u) == 0u && g_v1_int2_lut != nil) {
                uint32_t ntgs = V / 32u;
                Q35NarrowParams np{M, V, D, D >> 7};
                [e setComputePipelineState:ps.lm_mpp_v1_m16];
                [e setBuffer:rot_buf offset:0 atIndex:0]; [e setBuffer:lm_h.w offset:0 atIndex:1];
                [e setBuffer:lm_h.s offset:0 atIndex:3];
                [e setBuffer:tg_v offset:0 atIndex:4]; [e setBuffer:tg_i offset:0 atIndex:5];
                [e setBuffer:g_v1_int2_lut offset:0 atIndex:6];
                [e setBytes:&np length:sizeof(np) atIndex:8];
                [e dispatchThreadgroups:MTLSizeMake(ntgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                if (concurrent_enc) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [e setComputePipelineState:ps.arg_red_mt];
                [e setBuffer:tg_v offset:0 atIndex:0]; [e setBuffer:tg_i offset:0 atIndex:1];
                [e setBuffer:out_tok offset:0 atIndex:2]; [e setBytes:&ntgs length:sizeof(ntgs) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                return;
            }
            if (lm_h.b243 && M >= 9u && M <= 16u && !g_batch_exact_scalar && !g_m8_scalar_verify &&
                ps.lm_mpp_v2_m16 != nil && (V & 31u) == 0u && g_v2_int2_lut != nil) {
                uint32_t ntgs = V / 32u;
                Q35NarrowParams np{M, V, D, D >> 7};
                [e setComputePipelineState:ps.lm_mpp_v2_m16];
                [e setBuffer:rot_buf offset:0 atIndex:0]; [e setBuffer:lm_h.wa offset:0 atIndex:1];
                [e setBuffer:lm_h.wb offset:0 atIndex:2]; [e setBuffer:lm_h.s offset:0 atIndex:3];
                [e setBuffer:tg_v offset:0 atIndex:4]; [e setBuffer:tg_i offset:0 atIndex:5];
                [e setBuffer:g_v2_int2_lut offset:0 atIndex:7];
                [e setBytes:&np length:sizeof(np) atIndex:8];
                [e dispatchThreadgroups:MTLSizeMake(ntgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                if (concurrent_enc) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [e setComputePipelineState:ps.arg_red_mt];
                [e setBuffer:tg_v offset:0 atIndex:0]; [e setBuffer:tg_i offset:0 atIndex:1];
                [e setBuffer:out_tok offset:0 atIndex:2]; [e setBytes:&ntgs length:sizeof(ntgs) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                return;
            }
            // W9-1 H1c: narrow int2b MPP lm_head + fused TG argmax (v1 M=5..8, v2 M=6..8).
            if (!lm_h.b243 && M >= 5u && M <= 8u && !g_batch_exact_scalar && !g_m8_scalar_verify &&
                ps.lm_mpp_v1_m8 != nil && (V & 31u) == 0u && g_v1_int2_lut != nil) {
                uint32_t ntgs = V / 32u;
                Q35NarrowParams np{M, V, D, D >> 7};
                [e setComputePipelineState:ps.lm_mpp_v1_m8];
                [e setBuffer:rot_buf offset:0 atIndex:0]; [e setBuffer:lm_h.w offset:0 atIndex:1];
                [e setBuffer:lm_h.s offset:0 atIndex:3];
                [e setBuffer:tg_v offset:0 atIndex:4]; [e setBuffer:tg_i offset:0 atIndex:5];
                [e setBuffer:g_v1_int2_lut offset:0 atIndex:6];
                [e setBytes:&np length:sizeof(np) atIndex:8];
                [e dispatchThreadgroups:MTLSizeMake(ntgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                if (concurrent_enc) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [e setComputePipelineState:ps.arg_red_mt];
                [e setBuffer:tg_v offset:0 atIndex:0]; [e setBuffer:tg_i offset:0 atIndex:1];
                [e setBuffer:out_tok offset:0 atIndex:2]; [e setBytes:&ntgs length:sizeof(ntgs) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                return;
            }
            if (lm_h.b243 && M >= 6u && M <= 8u && !g_batch_exact_scalar && !g_m8_scalar_verify &&
                ps.lm_mpp_v2_m8 != nil && (V & 31u) == 0u && g_v2_int2_lut != nil) {
                uint32_t ntgs = V / 32u;
                Q35NarrowParams np{M, V, D, D >> 7};
                [e setComputePipelineState:ps.lm_mpp_v2_m8];
                [e setBuffer:rot_buf offset:0 atIndex:0]; [e setBuffer:lm_h.wa offset:0 atIndex:1];
                [e setBuffer:lm_h.wb offset:0 atIndex:2]; [e setBuffer:lm_h.s offset:0 atIndex:3];
                [e setBuffer:tg_v offset:0 atIndex:4]; [e setBuffer:tg_i offset:0 atIndex:5];
                [e setBuffer:g_v2_int2_lut offset:0 atIndex:7];
                [e setBytes:&np length:sizeof(np) atIndex:8];
                [e dispatchThreadgroups:MTLSizeMake(ntgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                if (concurrent_enc) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [e setComputePipelineState:ps.arg_red_mt];
                [e setBuffer:tg_v offset:0 atIndex:0]; [e setBuffer:tg_i offset:0 atIndex:1];
                [e setBuffer:out_tok offset:0 atIndex:2]; [e setBytes:&ntgs length:sizeof(ntgs) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                return;
            }
            // W7-T1 + W7-T2: b243 exact single-pass M=5..8 lm_head (one weight pass) wins
            // over block decomposition; M<=4 / v1 M=5..7 use the exact block schedule.
            if (lm_h.b243 && M >= 5u && M <= 8u && b243_mt_single_enabled()) {
                const uint32_t rpt = 8u;
                uint32_t ntgs = (V + rpt - 1u) / rpt;
                id<MTLComputePipelineState> lmp = (M == 5u) ? ps.lm_arg_b243_m5
                    : (M == 6u) ? ps.lm_arg_b243_m6 : (M == 7u) ? ps.lm_arg_b243_m7
                    : ps.lm_arg_b243_m8;
                [e setComputePipelineState:lmp];
                [e setBuffer:rot_buf offset:0 atIndex:0]; [e setBuffer:lm_h.wa offset:0 atIndex:1];
                [e setBuffer:lm_h.wb offset:0 atIndex:2]; [e setBuffer:lm_h.s offset:0 atIndex:3];
                [e setBuffer:tg_v offset:0 atIndex:4]; [e setBuffer:tg_i offset:0 atIndex:5];
                [e setBuffer:gs_buf offset:0 atIndex:6]; [e setBytes:vp length:sizeof(vp) atIndex:7];
                [e setBuffer:g_b243_lut offset:0 atIndex:8];
                [e dispatchThreadgroups:MTLSizeMake(ntgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(rpt * 8u, 1, 1)];
                if (concurrent_enc) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [e setComputePipelineState:ps.arg_red_mt];
                [e setBuffer:tg_v offset:0 atIndex:0]; [e setBuffer:tg_i offset:0 atIndex:1];
                [e setBuffer:out_tok offset:0 atIndex:2]; [e setBytes:&ntgs length:sizeof(ntgs) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                return;
            }
            // W7-T3: v1 single-pass exact M=6/8 lm_head argmax (one weight pass).
            if (!lm_h.b243 && (M == 6u || M == 8u)) {
                const uint32_t rpt = 8u;
                uint32_t ntgs = (V + rpt - 1u) / rpt;
                id<MTLComputePipelineState> lmp = (M == 6u) ? ps.lm6 : ps.lm8;
                [e setComputePipelineState:lmp];
                [e setBuffer:rot_buf offset:0 atIndex:0]; [e setBuffer:lm_h.w offset:0 atIndex:1];
                [e setBuffer:lm_h.s offset:0 atIndex:2]; [e setBuffer:tg_v offset:0 atIndex:3];
                [e setBuffer:tg_i offset:0 atIndex:4]; [e setBuffer:gs_buf offset:0 atIndex:5];
                [e setBytes:vp length:sizeof(vp) atIndex:6];
                [e dispatchThreadgroups:MTLSizeMake(ntgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(rpt * 8u, 1, 1)];
                if (concurrent_enc) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [e setComputePipelineState:ps.arg_red_mt];
                [e setBuffer:tg_v offset:0 atIndex:0]; [e setBuffer:tg_i offset:0 atIndex:1];
                [e setBuffer:out_tok offset:0 atIndex:2]; [e setBytes:&ntgs length:sizeof(ntgs) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                return;
            }
            const uint32_t ng_lm = D >> 7;
            uint32_t bs_list[4]; const uint32_t nb_lm = q35_block_schedule(M, bs_list);
            uint32_t r0 = 0u;
            for (uint32_t bi = 0u; bi < nb_lm; ++bi) {
                const uint32_t Mb = bs_list[bi];
                const uint32_t rpt = (Mb == 2u) ? 16u : 8u;
                uint32_t ntgs = (V + rpt - 1u) / rpt;
                const NSUInteger xoff = NSUInteger(r0) * D * 2u;
                const NSUInteger gsoff = NSUInteger(r0) * ng_lm * 4u;
                const NSUInteger tvo = NSUInteger(r0) * lm_tgs * 4u;
                if (lm_h.b243) {
                    id<MTLComputePipelineState> lmp = (Mb == 1u) ? ps.lm_arg_b243
                        : (Mb == 2u) ? ps.lm_arg_b243_m2 : (Mb == 3u) ? ps.lm_arg_b243_m3 : ps.lm_arg_b243_m4;
                    if (Mb > 1u && b243_r2_enabled() && (Mb == 2u || Mb == 3u)) {
                        id<MTLComputePipelineState> rp = (Mb == 2u) ? ps.lm_arg_b243_m2_r2 : ps.lm_arg_b243_m3_r2;
                        if (rp != nil) { lmp = rp; ntgs = (V + 2u * rpt - 1u) / (2u * rpt); }
                    }
                    [e setComputePipelineState:lmp];
                    [e setBuffer:rot_buf offset:xoff atIndex:0]; [e setBuffer:lm_h.wa offset:0 atIndex:1];
                    [e setBuffer:lm_h.wb offset:0 atIndex:2]; [e setBuffer:lm_h.s offset:0 atIndex:3];
                    [e setBuffer:tg_v offset:tvo atIndex:4]; [e setBuffer:tg_i offset:tvo atIndex:5];
                    [e setBuffer:gs_buf offset:gsoff atIndex:6]; [e setBytes:vp length:sizeof(vp) atIndex:7];
                    [e setBuffer:g_b243_lut offset:0 atIndex:8];
                } else {
                    id<MTLComputePipelineState> lmp = (Mb == 1u) ? ps.lm_arg
                        : (Mb == 2u) ? ps.lm2 : (Mb == 3u) ? ps.lm3 : ps.lm4;
                    [e setComputePipelineState:lmp];
                    [e setBuffer:rot_buf offset:xoff atIndex:0]; [e setBuffer:lm_h.w offset:0 atIndex:1];
                    [e setBuffer:lm_h.s offset:0 atIndex:2]; [e setBuffer:tg_v offset:tvo atIndex:3];
                    [e setBuffer:tg_i offset:tvo atIndex:4]; [e setBuffer:gs_buf offset:gsoff atIndex:5];
                    [e setBytes:vp length:sizeof(vp) atIndex:6];

                }
                [e dispatchThreadgroups:MTLSizeMake(ntgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(rpt * 8u, 1, 1)];
                if (concurrent_enc) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [e setComputePipelineState:ps.arg_red_mt];
                [e setBuffer:tg_v offset:tvo atIndex:0]; [e setBuffer:tg_i offset:tvo atIndex:1];
                [e setBuffer:out_tok offset:NSUInteger(r0) * 4u atIndex:2]; [e setBytes:&ntgs length:sizeof(ntgs) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(Mb, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                r0 += Mb;
            }
        };
        auto enc_lm_full = [&](id<MTLComputeCommandEncoder> e, id<MTLBuffer> xb, NSUInteger xoff,
                               id<MTLBuffer> ob, NSUInteger ooff) {
            uint32_t vp[2] = {V, D};
            if (lm_h.b243) {
                [e setComputePipelineState:ps.lm_b243];
                [e setBuffer:xb offset:xoff atIndex:0]; [e setBuffer:lm_h.wa offset:0 atIndex:1];
                [e setBuffer:lm_h.wb offset:0 atIndex:2]; [e setBuffer:lm_h.s offset:0 atIndex:3];
                [e setBuffer:ob offset:ooff atIndex:4]; [e setBytes:vp length:sizeof(vp) atIndex:5];
                [e setBuffer:g_b243_lut offset:0 atIndex:6];
            } else {
                [e setComputePipelineState:ps.lm];
                [e setBuffer:xb offset:xoff atIndex:0]; [e setBuffer:lm_h.w offset:0 atIndex:1];
                [e setBuffer:lm_h.s offset:0 atIndex:2]; [e setBuffer:ob offset:ooff atIndex:3];
                [e setBytes:vp length:sizeof(vp) atIndex:4];
            }
            [e dispatchThreadgroups:MTLSizeMake((V + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        };

        auto run_mtp = [&](uint32_t M, double& ms_out) -> uint32_t {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                enc_mtp_forward(e, mtp, ps.embed, ps.cat2, ps.q4, ps.q4_m2, ps.full_attn, ps.swiglu, ps.attn_kv, ps.fused_add_rms,
                    emb.w, emb.s, emb_signs, V, hdr.had_block, hdr.rotary_dim, hdr.eps, hdr.rope_theta,
                    gs_buf, M, mtp.mtp_pos,
                    [&](id<MTLComputeCommandEncoder> en, id<MTLBuffer> x, id<MTLBuffer> sg, id<MTLBuffer> o, id<MTLBuffer> gs, uint32_t m, uint32_t d, uint32_t b, uint32_t inv) {
                        enc_fwht(en, ps, x, sg, o, gs, m, d, b, inv);
                    },
                    [&](id<MTLComputeCommandEncoder> en, id<MTLBuffer> y, id<MTLBuffer> r, id<MTLBuffer> w, id<MTLBuffer> o, uint32_t m, uint32_t d, float ep) {
                        enc_norm(en, ps, y, r, w, o, m, d, ep);
                    },
                    ps.attn_prep, ps.split_mh1, ps.split_reduce32, attn_qrot, attn_part,
                    emb.b243 ? ps.embed_b243 : nil, emb.wa, emb.wb);
                // Predict next token from last MTP output hidden (offset (M-1)*D*2)
                const NSUInteger loff = NSUInteger(M - 1u) * D * 2;
                [e setComputePipelineState:ps.fwht];
                Q35FwhtParams fp{1u, D, hdr.had_block, 0u, 1.0f / std::sqrt(float(hdr.had_block)), 0, 0, 0};
                [e setBuffer:mtp.out_buf offset:loff atIndex:0]; [e setBuffer:lm_signs offset:0 atIndex:1];
                [e setBuffer:rot_buf offset:0 atIndex:2]; [e setBuffer:gs_buf offset:0 atIndex:3];
                [e setBytes:&fp length:sizeof(fp) atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake(D / hdr.had_block, 1, 1) threadsPerThreadgroup:MTLSizeMake(hdr.had_block >> 2, 1, 1)];
                uint32_t vp[2] = {V, D};
                const bool want_l = (temp > 0.0f);
                if (want_l) {
                    enc_lm_full(e, rot_buf, 0, logits, 0);
                } else if (adaptive_k) {
                    if (lm_h.b243) {
                        [e setComputePipelineState:ps.lm_top2_b243];
                        [e setBuffer:rot_buf offset:0 atIndex:0]; [e setBuffer:lm_h.wa offset:0 atIndex:1];
                        [e setBuffer:lm_h.wb offset:0 atIndex:2]; [e setBuffer:lm_h.s offset:0 atIndex:3];
                        [e setBuffer:tg_v offset:0 atIndex:4]; [e setBuffer:tg_i offset:0 atIndex:5];
                        [e setBuffer:gs_buf offset:0 atIndex:6]; [e setBytes:vp length:sizeof(vp) atIndex:7];
                        [e setBuffer:g_b243_lut offset:0 atIndex:8];
                    } else {
                        [e setComputePipelineState:ps.lm_top2];
                        [e setBuffer:rot_buf offset:0 atIndex:0]; [e setBuffer:lm_h.w offset:0 atIndex:1];
                        [e setBuffer:lm_h.s offset:0 atIndex:2]; [e setBuffer:tg_v offset:0 atIndex:3];
                        [e setBuffer:tg_i offset:0 atIndex:4]; [e setBuffer:gs_buf offset:0 atIndex:5];
                        [e setBytes:vp length:sizeof(vp) atIndex:6];
                    }
                    [e dispatchThreadgroups:MTLSizeMake(lm_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [e setComputePipelineState:ps.top2_red];
                    [e setBuffer:tg_v offset:0 atIndex:0]; [e setBuffer:tg_i offset:0 atIndex:1];
                    [e setBuffer:out_tok offset:0 atIndex:2]; [e setBytes:&lm_tgs length:sizeof(lm_tgs) atIndex:3];
                    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    if (lm_h.b243) {
                        [e setComputePipelineState:ps.lm_arg_b243];
                        [e setBuffer:rot_buf offset:0 atIndex:0]; [e setBuffer:lm_h.wa offset:0 atIndex:1];
                        [e setBuffer:lm_h.wb offset:0 atIndex:2]; [e setBuffer:lm_h.s offset:0 atIndex:3];
                        [e setBuffer:tg_v offset:0 atIndex:4]; [e setBuffer:tg_i offset:0 atIndex:5];
                        [e setBuffer:gs_buf offset:0 atIndex:6]; [e setBytes:vp length:sizeof(vp) atIndex:7];
                        [e setBuffer:g_b243_lut offset:0 atIndex:8];
                    } else {
                        [e setComputePipelineState:ps.lm_arg];
                        [e setBuffer:rot_buf offset:0 atIndex:0]; [e setBuffer:lm_h.w offset:0 atIndex:1];
                        [e setBuffer:lm_h.s offset:0 atIndex:2]; [e setBuffer:tg_v offset:0 atIndex:3];
                        [e setBuffer:tg_i offset:0 atIndex:4]; [e setBuffer:gs_buf offset:0 atIndex:5];
                        [e setBytes:vp length:sizeof(vp) atIndex:6];
                    }
                    [e dispatchThreadgroups:MTLSizeMake(lm_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [e setComputePipelineState:ps.arg_red];
                    [e setBuffer:tg_v offset:0 atIndex:0]; [e setBuffer:tg_i offset:0 atIndex:1];
                    [e setBuffer:out_tok offset:0 atIndex:2]; [e setBytes:&lm_tgs length:sizeof(lm_tgs) atIndex:3];
                    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                ms_out += ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
                mtp.mtp_pos += M;
                std::memcpy(mtp.seed_hidden.contents, static_cast<const char*>(mtp.out_buf.contents) + loff, D * 2);
                if (!want_l) {
                    const uint32_t* ot = static_cast<const uint32_t*>(out_tok.contents);
                    mtp.seed_token = ot[0];
                    if (adaptive_k) std::memcpy(&mtp.seed_margin, &ot[1], 4);
                }
                mtp.has_seed = true;
                return mtp.seed_token;
            }
        };

        // W7-T3: batched MTP catch-up + next-draft step. Caller has filled mtp.tok_buf rows
        // [0..R) and mtp.h_in_buf rows [0..R) (target final-norm hidden rows) and supplies
        // per-row MTP KV buffers / draft positions plus the slot mapping. Runs the batched
        // MTP forward, blits each slot's last-row output hidden into its seed buffer and
        // gathers the B slot last rows into norm_buf rows [0..B) for one batched lm_head
        // argmax (M=B -> existing lm_head m2/m3/m4). Returns next draft tokens per slot.
        auto run_mtp_batched = [&](uint32_t R, uint32_t Bslots,
                                   const std::vector<id<MTLBuffer>>& row_k,
                                   const std::vector<id<MTLBuffer>>& row_v,
                                   const std::vector<uint32_t>& row_pos,
                                   const std::vector<int>& slot_last_row,
                                   const std::vector<id<MTLBuffer>>& slot_seed_h,
                                   std::vector<uint32_t>& drafts_out, double& ms_out) {
            drafts_out.assign(Bslots, 0u);
            // Pad unused rows up to the Q4 multi-row kernel width (chunks of <=8: 1/2/4/8)
            // with finite zeros so branchless m4/m8 kernels never read out-of-range token ids.
            const uint32_t rem_r = (R > 8u) ? (R - 8u) : R;
            const uint32_t rem_pad = (rem_r <= 1u) ? 1u : (rem_r == 2u) ? 2u : (rem_r <= 4u) ? 4u : 8u;
            const uint32_t mt_pad = (R > 8u) ? (8u + rem_pad) : rem_pad;
            if (mt_pad > R) {
                uint32_t* tp = static_cast<uint32_t*>(mtp.tok_buf.contents);
                char* hp = static_cast<char*>(mtp.h_in_buf.contents);
                for (uint32_t r = R; r < mt_pad; ++r) {
                    tp[r] = 0u;
                    std::memset(hp + std::size_t(r) * D * 2u, 0, std::size_t(D) * 2u);
                }
            }
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                enc_mtp_forward_batched(e, mtp, R, row_k.data(), row_v.data(), row_pos.data(),
                    ps.embed, ps.cat2, ps.q4, ps.q4_m2, ps.q4_m4, ps.q4_m8,
                    ps.full_attn, ps.swiglu, ps.fused_add_rms,
                    emb.w, emb.s, emb_signs, V, hdr.had_block, hdr.rotary_dim, hdr.eps, hdr.rope_theta,
                    gs_buf,
                    [&](id<MTLComputeCommandEncoder> en, id<MTLBuffer> x, id<MTLBuffer> sg, id<MTLBuffer> o, id<MTLBuffer> gs, uint32_t m, uint32_t d, uint32_t b, uint32_t inv) {
                        enc_fwht(en, ps, x, sg, o, gs, m, d, b, inv);
                    },
                    [&](id<MTLComputeCommandEncoder> en, id<MTLBuffer> y, id<MTLBuffer> r, id<MTLBuffer> w, id<MTLBuffer> o, uint32_t m, uint32_t d, float ep) {
                        enc_norm(en, ps, y, r, w, o, m, d, ep);
                    },
                    ps.attn_prep, ps.split_mh1, ps.split_reduce32, attn_qrot, attn_part,
                    emb.b243 ? ps.embed_b243 : nil, emb.wa, emb.wb);
                [e endEncoding];
                id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
                for (uint32_t s = 0u; s < Bslots; ++s) {
                    const int lr = slot_last_row[s];
                    if (lr < 0) continue;
                    const NSUInteger src = NSUInteger(lr) * D * 2u;
                    [be copyFromBuffer:mtp.out_buf sourceOffset:src toBuffer:slot_seed_h[s]
                        destinationOffset:0 size:NSUInteger(D) * 2u];
                    [be copyFromBuffer:mtp.out_buf sourceOffset:src toBuffer:norm_buf
                        destinationOffset:NSUInteger(s) * D * 2u size:NSUInteger(D) * 2u];
                }
                [be endEncoding];
                id<MTLComputeCommandEncoder> e2 = [cb computeCommandEncoder];
                enc_lm_arg_mt(e2, Bslots);
                [e2 endEncoding];
                [cb commit]; [cb waitUntilCompleted];
                ms_out += ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
                const uint32_t* ot = static_cast<const uint32_t*>(out_tok.contents);
                for (uint32_t s = 0u; s < Bslots; ++s) drafts_out[s] = ot[s];
            }
        };

        auto enc_embed = [&](id<MTLComputeCommandEncoder> e, id<MTLBuffer> ib, NSUInteger ioff, uint32_t M) {
            uint32_t ep[4] = {M, D, V, 0};
            if (emb.b243) {
                [e setComputePipelineState:ps.embed_b243];
                [e setBuffer:ib offset:ioff atIndex:0]; [e setBuffer:emb.wa offset:0 atIndex:1];
                [e setBuffer:emb.wb offset:0 atIndex:2]; [e setBuffer:emb.s offset:0 atIndex:3];
                [e setBuffer:x_buf offset:0 atIndex:4];
                [e setBytes:ep length:sizeof(ep) atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake(((D / 16u) + 127u) / 128u, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [e setComputePipelineState:ps.embed];
                [e setBuffer:ib offset:ioff atIndex:0]; [e setBuffer:emb.w offset:0 atIndex:1];
                [e setBuffer:emb.s offset:0 atIndex:2]; [e setBuffer:x_buf offset:0 atIndex:3];
                [e setBytes:ep length:sizeof(ep) atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake(((D / 16u) + 127u) / 128u, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        };
        auto enc_lm_arg_m1 = [&](id<MTLComputeCommandEncoder> e, id<MTLBuffer> xb, id<MTLBuffer> gsb,
                                 id<MTLBuffer> out_b, NSUInteger out_off) {
            uint32_t vp[2] = {V, D};
            if (lm_h.b243) {
                [e setComputePipelineState:ps.lm_arg_b243];
                [e setBuffer:xb offset:0 atIndex:0]; [e setBuffer:lm_h.wa offset:0 atIndex:1];
                [e setBuffer:lm_h.wb offset:0 atIndex:2]; [e setBuffer:lm_h.s offset:0 atIndex:3];
                [e setBuffer:tg_v offset:0 atIndex:4]; [e setBuffer:tg_i offset:0 atIndex:5];
                [e setBuffer:gsb offset:0 atIndex:6]; [e setBytes:vp length:sizeof(vp) atIndex:7];
                [e setBuffer:g_b243_lut offset:0 atIndex:8];
            } else {
                [e setComputePipelineState:ps.lm_arg];
                [e setBuffer:xb offset:0 atIndex:0]; [e setBuffer:lm_h.w offset:0 atIndex:1];
                [e setBuffer:lm_h.s offset:0 atIndex:2]; [e setBuffer:tg_v offset:0 atIndex:3];
                [e setBuffer:tg_i offset:0 atIndex:4]; [e setBuffer:gsb offset:0 atIndex:5];
                [e setBytes:vp length:sizeof(vp) atIndex:6];
            }
            [e dispatchThreadgroups:MTLSizeMake(lm_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [e setComputePipelineState:ps.arg_red];
            [e setBuffer:tg_v offset:0 atIndex:0]; [e setBuffer:tg_i offset:0 atIndex:1];
            [e setBuffer:out_b offset:out_off atIndex:2]; [e setBytes:&lm_tgs length:sizeof(lm_tgs) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        };
        auto run_target_all = [&](uint32_t M, uint32_t pos, uint32_t snap_mode, bool all_toks, double& ms_out, bool want_logits_all = false) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                const bool chunked = (snap_mode == 0u) && !(want_logits_all && M == 2u) && chunk_enabled_for(M);
                uint32_t head_row = M - 1u;   // row in norm_buf holding the last token's final norm
                if (chunked) {
                    const uint32_t C = uint32_t(prefill_chunk);
                    // MTP head consumes final-norm hiddens for the whole prompt via norm_buf[0..M);
                    // non-MTP paths only need the last token, so only the last chunk is normed.
                    const bool keep_all_norm = mtp.loaded;
                    for (uint32_t c0 = 0u; c0 < M; c0 += C) {
                        const uint32_t clen = std::min(C, M - c0);
                        const bool is_last = (c0 + clen >= M);
                        enc_embed(e, tok_buf, NSUInteger(c0) * 4u, clen);
                        enc_fwht(e, ps, x_buf, emb_signs, x_buf, gs_buf, clen, D, hdr.had_block, 1u);
                        enc_layers(e, clen, pos + c0, 0, 0u);
                        if (keep_all_norm)
                            enc_norm_off(e, ps, x_buf, 0, proj_out, 0, final_norm, norm_buf,
                                         NSUInteger(c0) * D * 2, clen, D, hdr.eps);
                        else if (is_last) {
                            enc_norm_off(e, ps, x_buf, 0, proj_out, 0, final_norm, norm_buf, 0, clen, D, hdr.eps);
                            head_row = clen - 1u;
                        }
                    }
                } else {
                    enc_embed(e, tok_buf, 0, M);
                    enc_fwht(e, ps, x_buf, emb_signs, x_buf, gs_buf, M, D, hdr.had_block, 1u);
                    enc_layers(e, M, pos, 0, snap_mode);
                    enc_norm(e, ps, x_buf, proj_out, final_norm, norm_buf, M, D, hdr.eps);
                }
                if (want_logits_all && M == 2u) {
                    enc_fwht(e, ps, norm_buf, lm_signs, rot_buf, gs_buf, 2u, D, hdr.had_block, 0u);
                    for (uint32_t r = 0; r < 2u; ++r)
                        enc_lm_full(e, rot_buf, NSUInteger(r) * D * 2, logits_m2, NSUInteger(r) * V * 4);
                } else if (want_logits_all && !all_toks) {
                    const NSUInteger loff = NSUInteger(head_row) * D * 2;
                    Q35FwhtParams fp{1u, D, hdr.had_block, 0u, 1.0f / std::sqrt(float(hdr.had_block)), 0, 0, 0};
                    [e setComputePipelineState:ps.fwht];
                    [e setBuffer:norm_buf offset:loff atIndex:0]; [e setBuffer:lm_signs offset:0 atIndex:1];
                    [e setBuffer:rot_buf offset:0 atIndex:2]; [e setBuffer:gs_buf offset:0 atIndex:3];
                    [e setBytes:&fp length:sizeof(fp) atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(D / hdr.had_block, 1, 1) threadsPerThreadgroup:MTLSizeMake(hdr.had_block >> 2, 1, 1)];
                    enc_lm_full(e, rot_buf, 0, logits, 0);
                } else if (all_toks && M >= 2u && M <= 4u) enc_lm_arg_mt(e, M);
                else {
                    const NSUInteger loff = NSUInteger(head_row) * D * 2;
                    [e setComputePipelineState:ps.fwht];
                    Q35FwhtParams fp{1u, D, hdr.had_block, 0u, 1.0f / std::sqrt(float(hdr.had_block)), 0, 0, 0};
                    [e setBuffer:norm_buf offset:loff atIndex:0]; [e setBuffer:lm_signs offset:0 atIndex:1];
                    [e setBuffer:rot_buf offset:0 atIndex:2]; [e setBuffer:gs_buf offset:0 atIndex:3];
                    [e setBytes:&fp length:sizeof(fp) atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(D / hdr.had_block, 1, 1) threadsPerThreadgroup:MTLSizeMake(hdr.had_block >> 2, 1, 1)];
                    enc_lm_arg_m1(e, rot_buf, gs_buf, out_tok, 0);
                }
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                ms_out += ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
            }
        };

        // AsyncReasoning: layer forward over segmented VirtualKV pool + GDN affine state composition.
        auto enc_layers_vkv = [&](id<MTLComputeCommandEncoder> e, uint32_t M, uint32_t multi_worker_mode,
                                  uint32_t max_view_len, const tme::ArGdnSinglePlan* gdn0,
                                  const tme::ArGdnSinglePlan* gdn1, bool force_exact_linear,
                                  bool conc = false) {
            auto bar = [&]() { if (conc) [e memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
            const float inv_sqrt_had = 1.0f / std::sqrt(float(hdr.had_block));
            const uint32_t pool_cap = max_seq + 128u;
            const bool exact_r = force_exact_linear || (multi_worker_mode != 0u);
            auto lin = [&](const Q2Proj& pr, id<MTLBuffer> y) {
                if (force_exact_linear && M > 1u) {
                    for (uint32_t r = 0u; r < M; ++r)
                        enc_q2(e, ps, rot_buf, gs_buf, xq_buf, sx_buf, pr, y, 1u, false, true, r);
                } else {
                    enc_q2(e, ps, rot_buf, gs_buf, xq_buf, sx_buf, pr, y, M, prefill_fp16, exact_r);
                }
            };
            auto lin_pair = [&](const Q2Proj& p1, id<MTLBuffer> y1, const Q2Proj& p2, id<MTLBuffer> y2) {
                if (force_exact_linear && M > 1u) {
                    for (uint32_t r = 0u; r < M; ++r)
                        enc_q2_pair(e, ps, rot_buf, gs_buf, xq_buf, sx_buf, p1, y1, p2, y2, 1u, false, true, r);
                } else {
                    enc_q2_pair(e, ps, rot_buf, gs_buf, xq_buf, sx_buf, p1, y1, p2, y2, M, prefill_fp16, exact_r);
                }
            };
            auto compose_gdn = [&](const Q35Layer& ly, const tme::ArGdnSinglePlan& gp) -> uint32_t {
                uint32_t cur = gp.s_in_slot;
                for (uint32_t c = 0u; c < gp.num_compose; ++c) {
                    const int blk = gp.compose_blks[c];
                    const uint32_t dst = (cur == tme::kArGdnSlotTmp0) ? tme::kArGdnSlotTmp1 : tme::kArGdnSlotTmp0;
                    const U4 ap{hdr.nv, cur, dst, 0u};
                    [e setComputePipelineState:ps.gdn_aff_apply];
                    [e setBuffer:ly.ssm_pool offset:0 atIndex:0];
                    [e setBuffer:ly.gdn_A[blk] offset:0 atIndex:1];
                    [e setBuffer:ly.gdn_B[blk] offset:0 atIndex:2];
                    [e setBytes:&ap length:sizeof(ap) atIndex:3];
                    [e dispatchThreadgroups:MTLSizeMake(hdr.nv, 4, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    cur = dst;
                }
                return cur;
            };
            auto run_gdn_row = [&](const Q35Layer& ly, const tme::ArGdnSinglePlan& plan,
                                   uint32_t m_row, uint32_t m_len) {
                const int tb = plan.target_blk_id;
                const bool fuse_compose = (tb >= 0 && plan.num_compose == 1u && plan.compose_blks[0] == tb);
                const bool use_aff_rec = (m_len == 1u && !plan.snap_mode && fuse_compose &&
                                          !force_exact_linear && ps.gdn_aff_apply_rec != nil &&
                                          tb >= 0 && ly.gdn_pc[tb] != nil);
                if (use_aff_rec) {
                    const uint32_t has_aff = (fuse_compose && ar_aff_flushed[tb]) ? 1u : 0u;
                    const uint32_t pm = fuse_compose ? ar_aff_pend[tb] : 0u;
                    const uint32_t ridx = (plan.lazy_affine && ar_aff_pend[tb] < kArAffPendCap) ? ar_aff_pend[tb] : 0xFFFFFFFFu;
                    struct { uint32_t nk, nv, s_in, s_out, has_aff, pm, skip_st, ridx; float eps, p0, p1, p2; } arp{
                        hdr.nk, hdr.nv, plan.s_in_slot, plan.s_out_slot,
                        has_aff, pm, plan.skip_store ? 1u : 0u, ridx, hdr.eps, 0.0f, 0.0f, 0.0f
                    };
                    [e setComputePipelineState:ps.gdn_aff_apply_rec];
                    [e setBuffer:conv_out offset:NSUInteger(m_row) * conv_dim * 2 atIndex:0];
                    [e setBuffer:z_buf offset:NSUInteger(m_row) * vd * 2 atIndex:1];
                    [e setBuffer:a_buf offset:NSUInteger(m_row) * hdr.nv * 2 atIndex:2];
                    [e setBuffer:b_buf offset:NSUInteger(m_row) * hdr.nv * 2 atIndex:3];
                    [e setBuffer:ly.A_log offset:0 atIndex:4]; [e setBuffer:ly.dt_bias offset:0 atIndex:5];
                    [e setBuffer:ly.gdn_norm offset:0 atIndex:6]; [e setBuffer:ly.ssm_pool offset:0 atIndex:7];
                    [e setBuffer:attn_out offset:NSUInteger(m_row) * vd * 2 atIndex:8];
                    [e setBuffer:ly.gdn_A[tb] offset:0 atIndex:9]; [e setBuffer:ly.gdn_B[tb] offset:0 atIndex:10];
                    [e setBuffer:ly.gdn_pc[tb] offset:0 atIndex:11]; [e setBuffer:ly.gdn_pa[tb] offset:0 atIndex:12];
                    [e setBuffer:ly.gdn_pb[tb] offset:0 atIndex:13]; [e setBytes:&arp length:sizeof(arp) atIndex:14];
                    [e dispatchThreadgroups:MTLSizeMake(hdr.nv, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    return;
                }
                const uint32_t cur_s = compose_gdn(ly, plan);
                uint32_t so[4] = {plan.s_out_slot, plan.s_out_slot, plan.s_out_slot, plan.s_out_slot};
                if (plan.snap_mode) {
                    for (int k = 0; k < 4; ++k) so[k] = plan.snap_slots[k];
                }
                const bool rec_split = (!plan.snap_mode && !force_exact_linear && m_row == 0u && m_len >= 32u &&
                    m_len <= gdn_split_cap && ps.gdn_rec_split != nil && ps.gdn_gate_norm != nil &&
                    uint64_t(m_len) * uint64_t(vd) * 4u <= uint64_t(rot_buf.length));
                const uint32_t wy_mb_tok = gdn_wy_mb_ch * 32u;
                const bool rec_wy = (rec_split && gdn_wy_ready && m_len >= 64u &&
                    gdn_wy_ws != nil && hdr.dk == 128u && hdr.dv == 128u);
                if (rec_wy) {
                    struct Q35GdnWy32Params { uint32_t M, m_off, mb_len, n_ch, nk, nv, s_in, s_out; };
                    for (uint32_t mb0 = 0u; mb0 < m_len; mb0 += wy_mb_tok) {
                        const uint32_t mb_len = std::min<uint32_t>(wy_mb_tok, m_len - mb0);
                        const uint32_t n_ch = (mb_len + 31u) / 32u;
                        Q35GdnWy32Params wp{m_len, mb0, mb_len, n_ch, hdr.nk, hdr.nv, (mb0 == 0u) ? cur_s : so[0], so[0]};
                        [e setComputePipelineState:ps.gdn_wy_prep_qk];
                        [e setBuffer:conv_out offset:0 atIndex:0]; [e setBuffer:gdn_wy_ws offset:0 atIndex:1];
                        [e setBytes:&wp length:sizeof(wp) atIndex:2];
                        [e dispatchThreadgroups:MTLSizeMake(hdr.nk, n_ch, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [e setComputePipelineState:ps.gdn_wy_wu];
                        [e setBuffer:conv_out offset:0 atIndex:0]; [e setBuffer:a_buf offset:0 atIndex:1];
                        [e setBuffer:b_buf offset:0 atIndex:2]; [e setBuffer:ly.A_log offset:0 atIndex:3];
                        [e setBuffer:ly.dt_bias offset:0 atIndex:4]; [e setBuffer:gdn_wy_ws offset:0 atIndex:5];
                        [e setBytes:&wp length:sizeof(wp) atIndex:6];
                        [e dispatchThreadgroups:MTLSizeMake(hdr.nv, n_ch, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [e setComputePipelineState:ps.gdn_wy_rec];
                        [e setBuffer:gdn_wy_ws offset:0 atIndex:0]; [e setBuffer:rot_buf offset:0 atIndex:1];
                        [e setBuffer:ly.ssm_pool offset:0 atIndex:2]; [e setBytes:&wp length:sizeof(wp) atIndex:3];
                        [e dispatchThreadgroups:MTLSizeMake(hdr.nv * 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    Q35GdnParams gp{m_len, hdr.nk, hdr.nv, hdr.dk, hdr.dv, hdr.conv_k, hdr.eps, cur_s};
                    [e setComputePipelineState:ps.gdn_gate_norm];
                    [e setBuffer:rot_buf offset:0 atIndex:0]; [e setBuffer:z_buf offset:0 atIndex:1];
                    [e setBuffer:ly.gdn_norm offset:0 atIndex:2]; [e setBuffer:attn_out offset:0 atIndex:3];
                    [e setBytes:&gp length:sizeof(gp) atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(hdr.nv, m_len, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else if (rec_split) {
                    Q35GdnParams gp{m_len, hdr.nk, hdr.nv, hdr.dk, hdr.dv, hdr.conv_k, hdr.eps, cur_s};
                    [e setComputePipelineState:ps.gdn_rec_split];
                    [e setBuffer:conv_out offset:0 atIndex:0]; [e setBuffer:a_buf offset:0 atIndex:1];
                    [e setBuffer:b_buf offset:0 atIndex:2]; [e setBuffer:ly.A_log offset:0 atIndex:3];
                    [e setBuffer:ly.dt_bias offset:0 atIndex:4]; [e setBuffer:rot_buf offset:0 atIndex:5];
                    [e setBuffer:ly.ssm_pool offset:0 atIndex:6]; [e setBytes:&gp length:sizeof(gp) atIndex:7];
                    [e setBytes:so length:sizeof(so) atIndex:8];
                    [e dispatchThreadgroups:MTLSizeMake(hdr.nv * 2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [e setComputePipelineState:ps.gdn_gate_norm];
                    [e setBuffer:rot_buf offset:0 atIndex:0]; [e setBuffer:z_buf offset:0 atIndex:1];
                    [e setBuffer:ly.gdn_norm offset:0 atIndex:2]; [e setBuffer:attn_out offset:0 atIndex:3];
                    [e setBytes:&gp length:sizeof(gp) atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(hdr.nv, m_len, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    const uint32_t pad_s = cur_s | (plan.snap_mode ? (1u << 16) : 0u);
                    Q35GdnParams gp{m_len, hdr.nk, hdr.nv, hdr.dk, hdr.dv, hdr.conv_k, hdr.eps, pad_s};
                    [e setComputePipelineState:ps.gdn_rec];
                    [e setBuffer:conv_out offset:NSUInteger(m_row) * conv_dim * 2 atIndex:0];
                    [e setBuffer:z_buf offset:NSUInteger(m_row) * vd * 2 atIndex:1];
                    [e setBuffer:a_buf offset:NSUInteger(m_row) * hdr.nv * 2 atIndex:2];
                    [e setBuffer:b_buf offset:NSUInteger(m_row) * hdr.nv * 2 atIndex:3];
                    [e setBuffer:ly.A_log offset:0 atIndex:4]; [e setBuffer:ly.dt_bias offset:0 atIndex:5];
                    [e setBuffer:ly.gdn_norm offset:0 atIndex:6]; [e setBuffer:ly.ssm_pool offset:0 atIndex:7];
                    [e setBuffer:attn_out offset:NSUInteger(m_row) * vd * 2 atIndex:8];
                    [e setBytes:&gp length:sizeof(gp) atIndex:9]; [e setBytes:so length:sizeof(so) atIndex:10];
                    [e dispatchThreadgroups:MTLSizeMake(hdr.nv, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                if (m_len == 2u && plan.snap_mode && fuse_compose && !force_exact_linear &&
                    ps.gdn_aff_apply_rec_m2 != nil && tb >= 0 && ly.gdn_pc[tb] != nil) {
                    const uint32_t has_aff = ar_aff_flushed[tb] ? 1u : 0u;
                    const uint32_t pm = ar_aff_pend[tb];
                    struct { uint32_t nk, nv, s_in, has_aff, pend_M, rec_base, pend_cap, pad0; float eps, p0, p1, p2; } arp2{
                        hdr.nk, hdr.nv, plan.s_in_slot, has_aff, pm, pm, kArAffPendCap, 0u, hdr.eps, 0.0f, 0.0f, 0.0f
                    };
                    [e setComputePipelineState:ps.gdn_aff_apply_rec_m2];
                    [e setBuffer:conv_out offset:NSUInteger(m_row) * conv_dim * 2 atIndex:0];
                    [e setBuffer:z_buf offset:NSUInteger(m_row) * vd * 2 atIndex:1];
                    [e setBuffer:a_buf offset:NSUInteger(m_row) * hdr.nv * 2 atIndex:2];
                    [e setBuffer:b_buf offset:NSUInteger(m_row) * hdr.nv * 2 atIndex:3];
                    [e setBuffer:ly.A_log offset:0 atIndex:4]; [e setBuffer:ly.dt_bias offset:0 atIndex:5];
                    [e setBuffer:ly.gdn_norm offset:0 atIndex:6]; [e setBuffer:ly.ssm_pool offset:0 atIndex:7];
                    [e setBuffer:attn_out offset:NSUInteger(m_row) * vd * 2 atIndex:8];
                    [e setBuffer:ly.gdn_A[tb] offset:0 atIndex:9]; [e setBuffer:ly.gdn_B[tb] offset:0 atIndex:10];
                    [e setBuffer:ly.gdn_pc[tb] offset:0 atIndex:11]; [e setBuffer:ly.gdn_pa[tb] offset:0 atIndex:12];
                    [e setBuffer:ly.gdn_pb[tb] offset:0 atIndex:13]; [e setBytes:&arp2 length:sizeof(arp2) atIndex:14];
                    [e dispatchThreadgroups:MTLSizeMake(hdr.nv, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    return;
                }
                if ((plan.snap_mode || (m_len == 1u && !force_exact_linear)) && plan.lazy_affine &&
                    tb >= 0 && ly.gdn_pc[tb] != nil && ps.gdn_aff_record_mv != nil) {
                    const uint32_t rp[4] = {hdr.nk, hdr.nv, ar_aff_pend[tb], kArAffPendCap};
                    [e setComputePipelineState:ps.gdn_aff_record_mv];
                    [e setBuffer:conv_out offset:NSUInteger(m_row) * conv_dim * 2 atIndex:0];
                    [e setBuffer:a_buf offset:NSUInteger(m_row) * hdr.nv * 2 atIndex:1];
                    [e setBuffer:b_buf offset:NSUInteger(m_row) * hdr.nv * 2 atIndex:2];
                    [e setBuffer:ly.gdn_pc[tb] offset:0 atIndex:3];
                    [e setBuffer:ly.gdn_pa[tb] offset:0 atIndex:4];
                    [e setBuffer:ly.gdn_pb[tb] offset:0 atIndex:5];
                    [e setBytes:rp length:sizeof(rp) atIndex:6];
                    [e dispatchThreadgroups:MTLSizeMake(hdr.nv, m_len, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else if (plan.accum_affine && (!plan.lazy_affine || fuse_compose == false && plan.num_compose >= 2u) &&
                    plan.target_blk_id >= 0 && ly.gdn_A[plan.target_blk_id] != nil) {
                    Q35GdnParams gpa{m_len, hdr.nk, hdr.nv, hdr.dk, hdr.dv, hdr.conv_k, hdr.eps, 0u};
                    [e setComputePipelineState:ps.gdn_aff_accum];
                    [e setBuffer:conv_out offset:NSUInteger(m_row) * conv_dim * 2 atIndex:0];
                    [e setBuffer:a_buf offset:NSUInteger(m_row) * hdr.nv * 2 atIndex:1];
                    [e setBuffer:b_buf offset:NSUInteger(m_row) * hdr.nv * 2 atIndex:2];
                    [e setBuffer:ly.A_log offset:0 atIndex:3]; [e setBuffer:ly.dt_bias offset:0 atIndex:4];
                    [e setBuffer:ly.gdn_A[plan.target_blk_id] offset:0 atIndex:5];
                    [e setBuffer:ly.gdn_B[plan.target_blk_id] offset:0 atIndex:6];
                    [e setBytes:&gpa length:sizeof(gpa) atIndex:7];
                    [e dispatchThreadgroups:MTLSizeMake(hdr.nv * 2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            };
            const bool fuse_base = (M >= 8u) && !prefill_fp16 && !force_exact_linear && (multi_worker_mode == 0u) &&
                ps.fused_norm_nb5 != nil && ps.fused_fwht_nb5 != nil && ps.fused_fwht_nb6 != nil &&
                ps.fused_swiglu_nb17 != nil && ps.q2_int8_mpp != nil && hdr.had_block == 1024u &&
                D == 5120u && vd == 6144u && (hdr.nh * hdr.hd) == 6144u && Dff == 17408u;
            auto q8ok = [](const Q2Proj& pr, uint32_t Kexp) -> bool {
                return pr.sma != nil && pr.N > 0u && pr.K == Kexp && (((pr.K >> 7) & 1u) == 0u);
            };
            auto do_ab_vkv = [&](const Q35Layer& ly) {
                Q35LinearParams lp_ab{M, hdr.nv, D, 0};
                const bool ab_mpp = (!force_exact_linear && ps.f16_dense_ab != nil &&
                                     ly.in_ab_pad != nil && M >= 32u && (M % 32u) == 0u);
                const bool ab_b4 = (!ab_mpp && ps.dense_mv2_b4 != nil && (hdr.nv % 16u) == 0u);
                [e setComputePipelineState:ab_mpp ? ps.f16_dense_ab : (ab_b4 ? ps.dense_mv2_b4 : ps.dense_mv2)];
                [e setBuffer:norm_buf offset:0 atIndex:0];
                if (ab_mpp) {
                    [e setBuffer:ly.in_ab_pad offset:0 atIndex:1];
                    [e setBuffer:a_buf offset:0 atIndex:2]; [e setBuffer:b_buf offset:0 atIndex:3];
                    [e setBytes:&lp_ab length:sizeof(lp_ab) atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(2u, (M + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [e setBuffer:ly.in_a offset:0 atIndex:1]; [e setBuffer:ly.in_b offset:0 atIndex:2];
                    [e setBuffer:a_buf offset:0 atIndex:3]; [e setBuffer:b_buf offset:0 atIndex:4];
                    [e setBytes:&lp_ab length:sizeof(lp_ab) atIndex:5];
                    [e dispatchThreadgroups:(ab_b4 ? MTLSizeMake((hdr.nv + 15u) / 16u, M, 2) : MTLSizeMake((hdr.nv + 3u) / 4u, M, 2)) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            };
            for (uint32_t i = 0u; i < hdr.num_layers; ++i) {
                const auto& ly = layers[i];
                const bool fuse_q = fuse_base && q8ok(ly.gu_proj, D) && q8ok(ly.down_proj, Dff) &&
                    (ly.is_linear ? (q8ok(ly.in_qkv, D) && q8ok(ly.in_z, D) && q8ok(ly.out_proj, vd))
                                  : (q8ok(ly.qkv_proj, D) && q8ok(ly.o_proj, hdr.nh * hdr.hd)));
                if (fuse_q) {
                    const uint32_t flags = ((i != 0u) ? 1u : 0u) | (ly.is_linear ? 2u : 0u);
                    enc_fused_norm_q(e, ps, x_buf, (i != 0u) ? proj_out : x_buf, ly.in_norm,
                                     ly.is_linear ? ly.gdn_signs : ly.qkv_signs,
                                     xq_buf, sx_buf, gs_buf, norm_buf, M, D, flags, hdr.eps, inv_sqrt_had);
                    if (ly.is_linear) {
                        enc_q2_preq(e, ps, xq_buf, sx_buf, ly.in_qkv, qkv_buf, M);
                        enc_q2_preq(e, ps, xq_buf, sx_buf, ly.in_z, z_buf, M);
                        do_ab_vkv(ly);
                        uint32_t cp[4] = {M, conv_dim, gdn0->snap_mode ? 1u : 0u, gdn0->conv_in_slot};
                        uint32_t so[4] = {gdn0->s_out_slot, gdn0->s_out_slot, gdn0->s_out_slot, gdn0->s_out_slot};
                        if (gdn0->snap_mode) for (int k = 0; k < 4; ++k) so[k] = gdn0->snap_slots[k];
                        const bool conv_par = (!gdn0->snap_mode && M >= 8u && ps.gdn_conv_par != nil);
                        [e setComputePipelineState:conv_par ? ps.gdn_conv_par : ps.gdn_conv];
                        [e setBuffer:qkv_buf offset:0 atIndex:0]; [e setBuffer:ly.conv_w offset:0 atIndex:1];
                        [e setBuffer:ly.conv_pool offset:0 atIndex:2]; [e setBuffer:conv_out offset:0 atIndex:3];
                        [e setBytes:cp length:sizeof(cp) atIndex:4]; [e setBytes:so length:sizeof(so) atIndex:5];
                        [e dispatchThreadgroups:MTLSizeMake((conv_dim + 255u) / 256u, conv_par ? (M + 3u) / 4u : 1u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        run_gdn_row(ly, *gdn0, 0u, M);
                        enc_fused_fwht_q(e, ps, attn_out, ly.out_signs, xq_buf, sx_buf, gs_buf, M, vd, inv_sqrt_had);
                        enc_q2_preq(e, ps, xq_buf, sx_buf, ly.out_proj, proj_out, M);
                    } else {
                        enc_q2_preq(e, ps, xq_buf, sx_buf, ly.qkv_proj, qkv_buf, M);
                        enc_q35_attn_vkv(e, ps, hdr, ly, qkv_buf, attn_out, M, pool_cap,
                                         0u, max_view_len, vkv_views_buf, attn_qrot, attn_part, false);
                        enc_fused_fwht_q(e, ps, attn_out, ly.o_signs, xq_buf, sx_buf, gs_buf, M, hdr.nh * hdr.hd, inv_sqrt_had);
                        enc_q2_preq(e, ps, xq_buf, sx_buf, ly.o_proj, proj_out, M);
                    }
                    enc_fused_norm_q(e, ps, x_buf, proj_out, ly.post_norm, ly.gu_signs,
                                     xq_buf, sx_buf, gs_buf, norm_buf, M, D, 1u, hdr.eps, inv_sqrt_had);
                    enc_q2_preq(e, ps, xq_buf, sx_buf, ly.gu_proj, gu_buf, M);
                    enc_fused_swiglu_q(e, ps, gu_buf, ly.down_signs, xq_buf, sx_buf, gs_buf, M, Dff, inv_sqrt_had);
                    enc_q2_preq(e, ps, xq_buf, sx_buf, ly.down_proj, proj_out, M);
                    continue;
                }
                enc_norm(e, ps, x_buf, (i == 0u) ? nil : proj_out, ly.in_norm, norm_buf, M, D, hdr.eps);
                bar();
                if (ly.is_linear) {
                    enc_fwht(e, ps, norm_buf, ly.gdn_signs, rot_buf, gs_buf, M, D, hdr.had_block, 0u);
                    bar();
                    lin_pair(ly.in_qkv, qkv_buf, ly.in_z, z_buf);
                    do_ab_vkv(ly);
                    bar();
                    if (multi_worker_mode == 2u) {
                        const tme::ArGdnSinglePlan* ps2[2] = {gdn0, gdn1};
                        for (uint32_t w = 0u; w < 2u; ++w) {
                            const uint32_t r0 = w * 2u;
                            uint32_t cp[4] = {2u, conv_dim, 1u, ps2[w]->conv_in_slot};
                            uint32_t so[4] = {ps2[w]->snap_slots[0], ps2[w]->snap_slots[1], ps2[w]->snap_slots[1], ps2[w]->snap_slots[1]};
                            [e setComputePipelineState:ps.gdn_conv];
                            [e setBuffer:qkv_buf offset:NSUInteger(r0) * conv_dim * 2 atIndex:0];
                            [e setBuffer:ly.conv_w offset:0 atIndex:1]; [e setBuffer:ly.conv_pool offset:0 atIndex:2];
                            [e setBuffer:conv_out offset:NSUInteger(r0) * conv_dim * 2 atIndex:3];
                            [e setBytes:cp length:sizeof(cp) atIndex:4]; [e setBytes:so length:sizeof(so) atIndex:5];
                            [e dispatchThreadgroups:MTLSizeMake((conv_dim + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                        bar();
                        run_gdn_row(ly, *gdn1, 2u, 2u);
                        bar();
                        run_gdn_row(ly, *gdn0, 0u, 2u);
                    } else if (multi_worker_mode == 1u) {
                        if (gdn0->conv_in_slot == gdn0->s_out_slot && gdn1->conv_in_slot == gdn1->s_out_slot) {
                            uint32_t sl16[16] = {gdn0->conv_in_slot, gdn1->conv_in_slot};
                            uint32_t cpb[4] = {2u, conv_dim, 0u, 0u};
                            [e setComputePipelineState:ps.gdn_conv_batched];
                            [e setBuffer:qkv_buf offset:0 atIndex:0]; [e setBuffer:ly.conv_w offset:0 atIndex:1];
                            [e setBuffer:ly.conv_pool offset:0 atIndex:2]; [e setBuffer:conv_out offset:0 atIndex:3];
                            [e setBytes:cpb length:sizeof(cpb) atIndex:4]; [e setBytes:sl16 length:sizeof(sl16) atIndex:5];
                            [e dispatchThreadgroups:MTLSizeMake((conv_dim + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        } else {
                            const tme::ArGdnSinglePlan* ps2[2] = {gdn0, gdn1};
                            for (uint32_t r = 0u; r < 2u; ++r) {
                                uint32_t cp[4] = {1u, conv_dim, 0u, ps2[r]->conv_in_slot};
                                uint32_t so[4] = {ps2[r]->s_out_slot, ps2[r]->s_out_slot, ps2[r]->s_out_slot, ps2[r]->s_out_slot};
                                [e setComputePipelineState:ps.gdn_conv];
                                [e setBuffer:qkv_buf offset:NSUInteger(r) * conv_dim * 2 atIndex:0];
                                [e setBuffer:ly.conv_w offset:0 atIndex:1]; [e setBuffer:ly.conv_pool offset:0 atIndex:2];
                                [e setBuffer:conv_out offset:NSUInteger(r) * conv_dim * 2 atIndex:3];
                                [e setBytes:cp length:sizeof(cp) atIndex:4]; [e setBytes:so length:sizeof(so) atIndex:5];
                                [e dispatchThreadgroups:MTLSizeMake((conv_dim + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            }
                        }
                        bar();
                        // Run Writer (row 1) BEFORE Thinker (row 0) so Writer composes Thinker's pre-step state!
                        run_gdn_row(ly, *gdn1, 1u, 1u);
                        bar();
                        run_gdn_row(ly, *gdn0, 0u, 1u);
                    } else {
                        uint32_t cp[4] = {M, conv_dim, gdn0->snap_mode ? 1u : 0u, gdn0->conv_in_slot};
                        uint32_t so[4] = {gdn0->s_out_slot, gdn0->s_out_slot, gdn0->s_out_slot, gdn0->s_out_slot};
                        if (gdn0->snap_mode) for (int k = 0; k < 4; ++k) so[k] = gdn0->snap_slots[k];
                        const bool conv_par = (!gdn0->snap_mode && M >= 8u && ps.gdn_conv_par != nil);
                        [e setComputePipelineState:conv_par ? ps.gdn_conv_par : ps.gdn_conv];
                        [e setBuffer:qkv_buf offset:0 atIndex:0]; [e setBuffer:ly.conv_w offset:0 atIndex:1];
                        [e setBuffer:ly.conv_pool offset:0 atIndex:2]; [e setBuffer:conv_out offset:0 atIndex:3];
                        [e setBytes:cp length:sizeof(cp) atIndex:4]; [e setBytes:so length:sizeof(so) atIndex:5];
                        [e dispatchThreadgroups:MTLSizeMake((conv_dim + 255u) / 256u, conv_par ? (M + 3u) / 4u : 1u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        bar();
                        run_gdn_row(ly, *gdn0, 0u, M);
                    }
                    bar();
                    enc_fwht(e, ps, attn_out, ly.out_signs, rot_buf, gs_buf, M, vd, hdr.had_block, 0u);
                    bar();
                    lin(ly.out_proj, proj_out);
                } else {
                    enc_fwht(e, ps, norm_buf, ly.qkv_signs, rot_buf, gs_buf, M, D, hdr.had_block, 0u);
                    bar();
                    lin(ly.qkv_proj, qkv_buf);
                    bar();
                    enc_q35_attn_vkv(e, ps, hdr, ly, qkv_buf, attn_out, M, pool_cap,
                                     multi_worker_mode, max_view_len, vkv_views_buf, attn_qrot, attn_part, conc);
                    bar();
                    enc_fwht(e, ps, attn_out, ly.o_signs, rot_buf, gs_buf, M, hdr.nh * hdr.hd, hdr.had_block, 0u);
                    bar();
                    lin(ly.o_proj, proj_out);
                }
                bar();
                enc_norm(e, ps, x_buf, proj_out, ly.post_norm, norm_buf, M, D, hdr.eps);
                bar();
                enc_fwht(e, ps, norm_buf, ly.gu_signs, rot_buf, gs_buf, M, D, hdr.had_block, 0u);
                bar();
                lin(ly.gu_proj, gu_buf);
                bar();
                {
                    Q35FwhtParams fp{M, Dff, hdr.had_block, 0u, inv_sqrt_had, 0, 0, 0};
                    [e setComputePipelineState:ps.swiglu_fwht];
                    [e setBuffer:gu_buf offset:0 atIndex:0]; [e setBuffer:ly.down_signs offset:0 atIndex:1];
                    [e setBuffer:rot_buf offset:0 atIndex:2]; [e setBuffer:gs_buf offset:0 atIndex:3];
                    [e setBytes:&fp length:sizeof(fp) atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(Dff / hdr.had_block, M, 1) threadsPerThreadgroup:MTLSizeMake(hdr.had_block >> 2, 1, 1)];
                }
                bar();
                lin(ly.down_proj, proj_out);
                bar();
            }
        };

        auto make_ar_tok_ops = [&]() -> tme::ArTokenizerOps {
            tme::ArTokenizerOps ops;
            ops.eos_id = hdr.eos_token_id;
            ops.im_end_id = tok.im_end_id;
            ops.vocab_size = V;
            ops.encode = [&](const std::string& s) { return tok.encode(s); };
            ops.decode_ids = [&](const std::vector<uint32_t>& ids) { return utf8_sanitize(tok.decode_ids(ids)); };
            ops.append_token_bytes = [&](uint32_t id, std::string& out) { tok.append_token_bytes(id, out); };
            ops.find_system_tokens = [&]() {
                std::vector<uint32_t> out;
                for (uint32_t id = 0u; id < uint32_t(tok.id2tok.size()); ++id) {
                    const std::string& t = tok.id2tok[id];
                    const std::size_t n = t.size();
                    if ((n >= 6u && t.compare(n - 6u, 6u, "SYSTEM") == 0) ||
                        (n >= 7u && t.compare(n - 7u, 7u, "SYSTEM:") == 0))
                        out.push_back(id);
                }
                return out;
            };
            return ops;
        };

        auto make_ar_ops = [&]() -> tme::ArForwardOps {
            ensure_ar_buffers();
            tme::ArForwardOps ops;
            ops.reset_block_affine = [&](int blk) {
                if (blk < 0 || blk >= tme::AR_BLK_COUNT) return;
                ar_aff_pend[blk] = 0u;
                ar_aff_flushed[blk] = false;
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                    [e setComputePipelineState:ps.gdn_aff_init];
                    const uint32_t nv = hdr.nv;
                    for (auto& ly : layers) {
                        if (!ly.is_linear || ly.gdn_A[blk] == nil) continue;
                        [e setBuffer:ly.gdn_A[blk] offset:0 atIndex:0];
                        [e setBuffer:ly.gdn_B[blk] offset:0 atIndex:1];
                        [e setBytes:&nv length:sizeof(nv) atIndex:2];
                        [e dispatchThreadgroups:MTLSizeMake(nv, 128, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                }
            };
            ops.flush_block_affine = [&](int blk, double& gpu_ms_out) {
                if (blk < 0 || blk >= tme::AR_BLK_COUNT) return;
                const uint32_t pm = ar_aff_pend[blk];
                if (pm == 0u) return;
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                    [e setComputePipelineState:ps.gdn_aff_accum];
                    Q35GdnParams gpa{pm, hdr.nk, hdr.nv, hdr.dk, hdr.dv, hdr.conv_k, hdr.eps, 0u};
                    for (auto& ly : layers) {
                        if (!ly.is_linear || ly.gdn_A[blk] == nil || ly.gdn_pc[blk] == nil) continue;
                        [e setBuffer:ly.gdn_pc[blk] offset:0 atIndex:0];
                        [e setBuffer:ly.gdn_pa[blk] offset:0 atIndex:1];
                        [e setBuffer:ly.gdn_pb[blk] offset:0 atIndex:2];
                        [e setBuffer:ly.A_log offset:0 atIndex:3]; [e setBuffer:ly.dt_bias offset:0 atIndex:4];
                        [e setBuffer:ly.gdn_A[blk] offset:0 atIndex:5]; [e setBuffer:ly.gdn_B[blk] offset:0 atIndex:6];
                        [e setBytes:&gpa length:sizeof(gpa) atIndex:7];
                        [e dispatchThreadgroups:MTLSizeMake(hdr.nv * 2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    gpu_ms_out += ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
                }
                ar_aff_pend[blk] = 0u;
                ar_aff_flushed[blk] = true;
            };
            ops.reset_gdn_all = [&]() {
                ar_aff_pend.fill(0u);
                ar_aff_flushed.fill(false);
                for (auto& ly : layers) {
                    if (!ly.is_linear) continue;
                    std::memset(ly.conv_pool.contents, 0, ly.conv_pool.length);
                    std::memset(ly.ssm_pool.contents, 0, ly.ssm_pool.length);
                }
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                    [e setComputePipelineState:ps.gdn_aff_init];
                    const uint32_t nv = hdr.nv;
                    const int blks[3] = {tme::AR_BLK_USER, tme::AR_BLK_THINKER, tme::AR_BLK_WRITER};
                    for (auto& ly : layers) {
                        if (!ly.is_linear) continue;
                        for (int b : blks) {
                            if (ly.gdn_A[b] == nil) continue;
                            [e setBuffer:ly.gdn_A[b] offset:0 atIndex:0];
                            [e setBuffer:ly.gdn_B[b] offset:0 atIndex:1];
                            [e setBytes:&nv length:sizeof(nv) atIndex:2];
                            [e dispatchThreadgroups:MTLSizeMake(nv, 128, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                    }
                    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                }
            };
            ops.kv_rss_mb_fn = [&]() {
                double bytes = 0.0;
                for (const auto& ly : layers)
                    if (!ly.is_linear) bytes += double(ly.k_cache.length + ly.v_cache.length);
                return bytes / (1024.0 * 1024.0);
            };
            ops.gdn_overhead_mb_fn = [&]() {
                double bytes = vkv_views_buf ? double(vkv_views_buf.length) : 0.0;
                for (const auto& ly : layers) {
                    if (!ly.is_linear) continue;
                    for (int b = 0; b < tme::AR_BLK_COUNT; ++b) {
                        if (ly.gdn_A[b] != nil) bytes += double(ly.gdn_A[b].length);
                        if (ly.gdn_B[b] != nil) bytes += double(ly.gdn_B[b].length);
                    }
                }
                return bytes / (1024.0 * 1024.0);
            };
            ops.forward_single = [&](const uint32_t* tok_ids, uint32_t M,
                                     const tme::VirtualKVViewDesc& view,
                                     const tme::ArGdnSinglePlan& gdn_plan,
                                     bool want_logits, bool force_exact_linear,
                                     double& gpu_ms_out) -> const float* {
                if (M == 0u) return static_cast<const float*>(logits.contents);
                if (M > work_m) throw std::runtime_error("AsyncReasoning: single prefill M exceeds work_m (" + std::to_string(M) + " > " + std::to_string(work_m) + ")");
                std::memcpy(tok_buf.contents, tok_ids, std::size_t(M) * 4u);
                std::memcpy(vkv_views_buf.contents, &view, sizeof(view));
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                    enc_embed(e, tok_buf, 0, M);
                    enc_fwht(e, ps, x_buf, emb_signs, x_buf, gs_buf, M, D, hdr.had_block, 1u);
                    enc_layers_vkv(e, M, false, view.total_len, &gdn_plan, nullptr, force_exact_linear);
                    if (want_logits) {
                        const NSUInteger last_off = NSUInteger(M - 1u) * D * 2u;
                        enc_norm_off(e, ps, x_buf, last_off, proj_out, last_off, final_norm, norm_buf, 0, 1u, D, hdr.eps);
                        enc_fwht(e, ps, norm_buf, lm_signs, rot_buf, gs_buf, 1u, D, hdr.had_block, 0u);
                        enc_lm_full(e, rot_buf, 0, logits, 0);
                    }
                    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    gpu_ms_out += ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
                }
                if (gdn_plan.accum_affine && !gdn_plan.lazy_affine && gdn_plan.target_blk_id >= 0)
                    ar_aff_flushed[gdn_plan.target_blk_id] = true;
                return static_cast<const float*>(logits.contents);
            };
            ops.forward_dual = [&](uint32_t tok_t, uint32_t tok_w,
                                   const tme::VirtualKVViewDesc& view_t,
                                   const tme::VirtualKVViewDesc& view_w,
                                   const tme::ArGdnSinglePlan& gdn_t,
                                   const tme::ArGdnSinglePlan& gdn_w,
                                   double& gpu_ms_out) -> std::pair<const float*, const float*> {
                uint32_t* tb = static_cast<uint32_t*>(tok_buf.contents);
                tb[0] = tok_t; tb[1] = tok_w;
                auto* vd_ptr = static_cast<tme::VirtualKVViewDesc*>(vkv_views_buf.contents);
                vd_ptr[0] = view_t; vd_ptr[1] = view_w;
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                    enc_embed(e, tok_buf, 0, 2u);
                    enc_fwht(e, ps, x_buf, emb_signs, x_buf, gs_buf, 2u, D, hdr.had_block, 1u);
                    enc_layers_vkv(e, 2u, true, std::max(view_t.total_len, view_w.total_len), &gdn_t, &gdn_w, false);
                    enc_norm(e, ps, x_buf, proj_out, final_norm, norm_buf, 2u, D, hdr.eps);
                    enc_fwht(e, ps, norm_buf, lm_signs, rot_buf, gs_buf, 2u, D, hdr.had_block, 0u);
                    enc_lm_full(e, rot_buf, 0, logits_m2, 0);
                    enc_lm_full(e, rot_buf, NSUInteger(D) * 2u, logits_m2, NSUInteger(V) * 4u);
                    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    gpu_ms_out += ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
                }
                const float* p = static_cast<const float*>(logits_m2.contents);
                return {p, p + V};
            };
            auto is_forb = [](uint32_t tid, const std::vector<uint32_t>& forb) {
                for (uint32_t f : forb) if (f == tid) return true;
                return false;
            };
            auto fallback_masked_row = [&](NSUInteger xoff, NSUInteger loff, const std::vector<uint32_t>& forb,
                                           double& ms_acc) -> uint32_t {
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                    enc_lm_full(e, rot_buf, xoff, logits_m2, loff);
                    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    ms_acc += ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
                }
                const float* lp = static_cast<const float*>(logits_m2.contents) + (loff / 4u);
                return tme::ar_masked_argmax(lp, V, forb);
            };
            ops.forward_single_argmax = [&](uint32_t tok_id, const tme::VirtualKVViewDesc& view,
                                            const tme::ArGdnSinglePlan& gdn_plan,
                                            const std::vector<uint32_t>& forbidden,
                                            double& gpu_ms_out) -> uint32_t {
                static_cast<uint32_t*>(tok_buf.contents)[0] = tok_id;
                std::memcpy(vkv_views_buf.contents, &view, sizeof(view));
                uint32_t best = 0u;
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                    enc_embed(e, tok_buf, 0, 1u);
                    enc_fwht(e, ps, x_buf, emb_signs, x_buf, gs_buf, 1u, D, hdr.had_block, 1u);
                    enc_layers_vkv(e, 1u, false, view.total_len, &gdn_plan, nullptr, false);
                    enc_norm_off(e, ps, x_buf, 0, proj_out, 0, final_norm, norm_buf, 0, 1u, D, hdr.eps);
                    enc_fwht(e, ps, norm_buf, lm_signs, rot_buf, gs_buf, 1u, D, hdr.had_block, 0u);
                    enc_lm_arg_m1(e, rot_buf, gs_buf, out_tok, 0);
                    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    gpu_ms_out += ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
                    best = static_cast<const uint32_t*>(out_tok.contents)[0];
                }
                if (gdn_plan.lazy_affine && gdn_plan.num_compose <= 1u && gdn_plan.target_blk_id >= 0) {
                    if (++ar_aff_pend[gdn_plan.target_blk_id] >= 32u)
                        ops.flush_block_affine(gdn_plan.target_blk_id, gpu_ms_out);
                } else if (gdn_plan.accum_affine && gdn_plan.target_blk_id >= 0) {
                    ar_aff_flushed[gdn_plan.target_blk_id] = true;
                }
                if (is_forb(best, forbidden)) best = fallback_masked_row(0, 0, forbidden, gpu_ms_out);
                return best;
            };
            ops.forward_dual_argmax = [&](uint32_t tok_t, uint32_t tok_w,
                                          const tme::VirtualKVViewDesc& view_t,
                                          const tme::VirtualKVViewDesc& view_w,
                                          const tme::ArGdnSinglePlan& gdn_t,
                                          const tme::ArGdnSinglePlan& gdn_w,
                                          const std::vector<uint32_t>& forb_t,
                                          const std::vector<uint32_t>& forb_w,
                                          double& gpu_ms_out) -> std::pair<uint32_t, uint32_t> {
                uint32_t* tb = static_cast<uint32_t*>(tok_buf.contents);
                tb[0] = tok_t; tb[1] = tok_w;
                auto* vd_ptr = static_cast<tme::VirtualKVViewDesc*>(vkv_views_buf.contents);
                vd_ptr[0] = view_t; vd_ptr[1] = view_w;
                uint32_t bt = 0u, bw = 0u;
                @autoreleasepool {
                    const char* ce = std::getenv("BONSAI2_AR_CONC");
                    const bool conc = (ce != nullptr && ce[0] == '1');
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> e = conc
                        ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                        : [cb computeCommandEncoder];
                    enc_embed(e, tok_buf, 0, 2u);
                    if (conc) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    enc_fwht(e, ps, x_buf, emb_signs, x_buf, gs_buf, 2u, D, hdr.had_block, 1u);
                    if (conc) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    enc_layers_vkv(e, 2u, true, std::max(view_t.total_len, view_w.total_len), &gdn_t, &gdn_w, false, conc);
                    enc_norm(e, ps, x_buf, proj_out, final_norm, norm_buf, 2u, D, hdr.eps);
                    if (conc) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    enc_lm_arg_mt(e, 2u, conc);
                    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    gpu_ms_out += ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
                    const uint32_t* ot = static_cast<const uint32_t*>(out_tok.contents);
                    bt = ot[0]; bw = ot[1];
                }
                if (gdn_t.lazy_affine && gdn_t.num_compose <= 1u && gdn_t.target_blk_id >= 0 && ++ar_aff_pend[gdn_t.target_blk_id] >= 32u)
                    ops.flush_block_affine(gdn_t.target_blk_id, gpu_ms_out);
                else if (gdn_t.accum_affine && gdn_t.num_compose >= 2u && gdn_t.target_blk_id >= 0)
                    ar_aff_flushed[gdn_t.target_blk_id] = true;
                if (gdn_w.lazy_affine && gdn_w.num_compose <= 1u && gdn_w.target_blk_id >= 0 && ++ar_aff_pend[gdn_w.target_blk_id] >= 32u)
                    ops.flush_block_affine(gdn_w.target_blk_id, gpu_ms_out);
                else if (gdn_w.accum_affine && gdn_w.num_compose >= 2u && gdn_w.target_blk_id >= 0)
                    ar_aff_flushed[gdn_w.target_blk_id] = true;
                if (is_forb(bt, forb_t)) bt = fallback_masked_row(0, 0, forb_t, gpu_ms_out);
                if (is_forb(bw, forb_w)) bw = fallback_masked_row(NSUInteger(D) * 2u, NSUInteger(V) * 4u, forb_w, gpu_ms_out);
                return {bt, bw};
            };
            ops.forward_mode_subset = [&](const uint32_t* tok_ids, uint32_t M,
                                          const tme::VirtualKVViewDesc& view,
                                          const tme::ArGdnSinglePlan& gdn_plan,
                                          const std::vector<uint32_t>& subset_ids,
                                          double& gpu_ms_out) -> const float* {
                const uint32_t n_sub = uint32_t(subset_ids.size());
                if (n_sub == 0u || n_sub > 32u || (lm_h.b243 ? ps.lm_subset_v2 : ps.lm_subset_v1) == nil)
                    return ops.forward_single(tok_ids, M, view, gdn_plan, true, false, gpu_ms_out);
                if (M > work_m) throw std::runtime_error("AsyncReasoning: mode_q M exceeds work_m");
                std::memcpy(tok_buf.contents, tok_ids, std::size_t(M) * 4u);
                std::memcpy(vkv_views_buf.contents, &view, sizeof(view));
                std::memcpy(ar_sub_ids_buf.contents, subset_ids.data(), std::size_t(n_sub) * 4u);
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                    // Wave 3: fuse pending T/W affine flushes into ModeChk's single CB (0 extra syncs!).
                    const int fblks[2] = {tme::AR_BLK_THINKER, tme::AR_BLK_WRITER};
                    bool flushed_any = false;
                    for (int fb : fblks) {
                        const uint32_t pm = ar_aff_pend[fb];
                        if (pm == 0u) continue;
                        flushed_any = true;
                        [e setComputePipelineState:ps.gdn_aff_accum];
                        Q35GdnParams gpa{pm, hdr.nk, hdr.nv, hdr.dk, hdr.dv, hdr.conv_k, hdr.eps, 0u};
                        for (auto& ly : layers) {
                            if (!ly.is_linear || ly.gdn_A[fb] == nil || ly.gdn_pc[fb] == nil) continue;
                            [e setBuffer:ly.gdn_pc[fb] offset:0 atIndex:0];
                            [e setBuffer:ly.gdn_pa[fb] offset:0 atIndex:1];
                            [e setBuffer:ly.gdn_pb[fb] offset:0 atIndex:2];
                            [e setBuffer:ly.A_log offset:0 atIndex:3]; [e setBuffer:ly.dt_bias offset:0 atIndex:4];
                            [e setBuffer:ly.gdn_A[fb] offset:0 atIndex:5]; [e setBuffer:ly.gdn_B[fb] offset:0 atIndex:6];
                            [e setBytes:&gpa length:sizeof(gpa) atIndex:7];
                            [e dispatchThreadgroups:MTLSizeMake(hdr.nv * 2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                    }
                    enc_embed(e, tok_buf, 0, M);
                    enc_fwht(e, ps, x_buf, emb_signs, x_buf, gs_buf, M, D, hdr.had_block, 1u);
                    enc_layers_vkv(e, M, false, view.total_len, &gdn_plan, nullptr, false);
                    const NSUInteger last_off = NSUInteger(M - 1u) * D * 2u;
                    enc_norm_off(e, ps, x_buf, last_off, proj_out, last_off, final_norm, norm_buf, 0, 1u, D, hdr.eps);
                    enc_fwht(e, ps, norm_buf, lm_signs, rot_buf, gs_buf, 1u, D, hdr.had_block, 0u);
                    uint32_t vpn[3] = {V, D, n_sub};
                    if (lm_h.b243) {
                        [e setComputePipelineState:ps.lm_subset_v2];
                        [e setBuffer:rot_buf offset:0 atIndex:0]; [e setBuffer:lm_h.wa offset:0 atIndex:1];
                        [e setBuffer:lm_h.wb offset:0 atIndex:2]; [e setBuffer:lm_h.s offset:0 atIndex:3];
                        [e setBuffer:ar_sub_ids_buf offset:0 atIndex:4]; [e setBuffer:ar_sub_out_buf offset:0 atIndex:5];
                        [e setBytes:vpn length:sizeof(vpn) atIndex:6]; [e setBuffer:g_b243_lut offset:0 atIndex:7];
                    } else {
                        [e setComputePipelineState:ps.lm_subset_v1];
                        [e setBuffer:rot_buf offset:0 atIndex:0]; [e setBuffer:lm_h.w offset:0 atIndex:1];
                        [e setBuffer:lm_h.s offset:0 atIndex:2]; [e setBuffer:ar_sub_ids_buf offset:0 atIndex:3];
                        [e setBuffer:ar_sub_out_buf offset:0 atIndex:4]; [e setBytes:vpn length:sizeof(vpn) atIndex:5];
                    }
                    [e dispatchThreadgroups:MTLSizeMake(n_sub, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    gpu_ms_out += ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
                    if (flushed_any) {
                        for (int fb : fblks) if (ar_aff_pend[fb] > 0u) { ar_aff_pend[fb] = 0u; ar_aff_flushed[fb] = true; }
                    }
                }
                return static_cast<const float*>(ar_sub_out_buf.contents);
            };
            // Optional Adaptive MTP (k=1..2) for T_ONLY and W_ONLY (O(1) slot-indexed GDN rollback).
            if (mtp.loaded && temp == 0.0f && max_k >= 1u) {
                ops.mtp_enabled = [&]() { return mtp.loaded && temp == 0.0f && max_k >= 1u; };
                ops.mtp_reset = [&]() {
                    mtp.mtp_pos = 0u; mtp.has_seed = false;
                    mtp.seed_token = 0u; mtp.seed_margin = 0.0f; mtp.round_appended = 0u;
                };
                ops.mtp_seed_from_norm0 = [&](uint32_t tok_id, double& gpu_ms_out) {
                    if (mtp.mtp_pos + 8u >= max_seq) { mtp.mtp_pos = 0u; mtp.has_seed = false; }
                    std::memcpy(mtp.tok_buf.contents, &tok_id, 4u);
                    std::memcpy(mtp.h_in_buf.contents, norm_buf.contents, std::size_t(D) * 2u);
                    run_mtp(1u, gpu_ms_out);
                };
                ops.mtp_prepare_drafts = [&](uint32_t vpos, uint32_t max_k_allowed, uint32_t* drafts_out, double& gpu_ms_out) -> uint32_t {
                    if (!mtp.has_seed) return 0u;
                    const uint32_t cap_k = std::min<uint32_t>(max_k_allowed, 3u);
                    const uint32_t raw_k = adaptive_k ? adapt_cur_k(mtp.seed_margin, vpos) : draft_k;
                    const uint32_t cur_k = std::min<uint32_t>(raw_k, cap_k);
                    if (cur_k == 0u || mtp.mtp_pos + cur_k + 4u >= max_seq) return 0u;
                    drafts_out[0] = mtp.seed_token;
                    mtp.round_appended = 0u;
                    for (uint32_t j = 1u; j < cur_k; ++j) {
                        std::memcpy(mtp.tok_buf.contents, &drafts_out[j - 1u], 4u);
                        const void* hsrc = (j == 1u) ? mtp.seed_hidden.contents : mtp.out_buf.contents;
                        std::memcpy(mtp.h_in_buf.contents, hsrc, std::size_t(D) * 2u);
                        drafts_out[j] = run_mtp(1u, gpu_ms_out);
                        ++mtp.round_appended;
                    }
                    return cur_k;
                };
                ops.forward_verify_argmax = [&](const uint32_t* toks_in, uint32_t Mv,
                                                const tme::VirtualKVViewDesc& view,
                                                const tme::ArGdnSinglePlan& gdn_plan,
                                                uint32_t (&out_ids)[4], double& gpu_ms_out) {
                    if (gdn_plan.lazy_affine && gdn_plan.target_blk_id >= 0 &&
                        ar_aff_pend[gdn_plan.target_blk_id] + Mv > kArAffPendCap) {
                        ops.flush_block_affine(gdn_plan.target_blk_id, gpu_ms_out);
                    }
                    std::memcpy(tok_buf.contents, toks_in, std::size_t(Mv) * 4u);
                    std::memcpy(vkv_views_buf.contents, &view, sizeof(view));
                    @autoreleasepool {
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                        enc_embed(e, tok_buf, 0, Mv);
                        enc_fwht(e, ps, x_buf, emb_signs, x_buf, gs_buf, Mv, D, hdr.had_block, 1u);
                        enc_layers_vkv(e, Mv, false, view.total_len, &gdn_plan, nullptr, false, false);
                        enc_norm(e, ps, x_buf, proj_out, final_norm, norm_buf, Mv, D, hdr.eps);
                        enc_lm_arg_mt(e, Mv, false);
                        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        gpu_ms_out += ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
                        const uint32_t* ot = static_cast<const uint32_t*>(out_tok.contents);
                        for (uint32_t j = 0u; j < Mv; ++j) out_ids[j] = ot[j];
                    }
                };
                ops.fallback_verify_row = [&](uint32_t row, const std::vector<uint32_t>& forb, double& gpu_ms_out) -> uint32_t {
                    return fallback_masked_row(NSUInteger(row) * D * 2u, 0, forb, gpu_ms_out);
                };
                ops.mtp_commit_verify = [&](int target_blk, bool lazy_aff, uint32_t accepted, uint32_t keep_n,
                                            const uint32_t* drafts, const uint32_t* y, bool need_next_seed,
                                            double& gpu_ms_out) {
                    if (lazy_aff && target_blk >= 0) {
                        ar_aff_pend[target_blk] += keep_n;
                        if (ar_aff_pend[target_blk] >= 32u) ops.flush_block_affine(target_blk, gpu_ms_out);
                    }
                    if (!need_next_seed) {
                        mtp.mtp_pos = 0u; mtp.has_seed = false; mtp.round_appended = 0u;
                        return;
                    }
                    const uint32_t keep = std::min(accepted, mtp.round_appended);
                    mtp.mtp_pos -= (mtp.round_appended - keep);
                    mtp.round_appended = 0u;
                    uint32_t n_up = 0u;
                    uint32_t* mt = static_cast<uint32_t*>(mtp.tok_buf.contents);
                    char* mh = static_cast<char*>(mtp.h_in_buf.contents);
                    const char* vh = static_cast<const char*>(norm_buf.contents);
                    for (uint32_t j = keep; j < accepted; ++j) {
                        mt[n_up] = drafts[j];
                        std::memcpy(mh + std::size_t(n_up) * D * 2u, vh + std::size_t(j) * D * 2u, std::size_t(D) * 2u);
                        ++n_up;
                    }
                    mt[n_up] = y[accepted];
                    std::memcpy(mh + std::size_t(n_up) * D * 2u, vh + std::size_t(accepted) * D * 2u, std::size_t(D) * 2u);
                    ++n_up;
                    if (mtp.mtp_pos + n_up + 4u >= max_seq) {
                        mtp.mtp_pos = 0u;
                        std::memcpy(mtp.tok_buf.contents, &y[accepted], 4u);
                        std::memcpy(mtp.h_in_buf.contents, vh + std::size_t(accepted) * D * 2u, std::size_t(D) * 2u);
                        run_mtp(1u, gpu_ms_out);
                    } else {
                        run_mtp(n_up, gpu_ms_out);
                    }
                };
                ops.dual_mtp_ready = [&]() {
                    return mtp.loaded && ar_mtp_w_k != nil && mtp.has_seed && ar_mtp_w_has_seed;
                };
                ops.dual_mtp_reset = [&]() {
                    ar_mtp_w_pos = 0u; ar_mtp_w_seed_tok = 0u; ar_mtp_w_has_seed = false;
                };
                ops.dual_mtp_get_drafts = [&](uint32_t& dt, uint32_t& dw) {
                    dt = mtp.seed_token; dw = ar_mtp_w_seed_tok;
                };
                ops.forward_dual_verify_argmax = [&](const uint32_t (&toks_in)[4],
                                                     const tme::VirtualKVViewDesc& view_t,
                                                     const tme::VirtualKVViewDesc& view_w,
                                                     const tme::ArGdnSinglePlan& gdn_t,
                                                     const tme::ArGdnSinglePlan& gdn_w,
                                                     uint32_t (&out_ids)[4], double& gpu_ms_out) {
                    if (ar_aff_pend[tme::AR_BLK_THINKER] + 2u > kArAffPendCap)
                        ops.flush_block_affine(tme::AR_BLK_THINKER, gpu_ms_out);
                    if (ar_aff_pend[tme::AR_BLK_WRITER] + 2u > kArAffPendCap)
                        ops.flush_block_affine(tme::AR_BLK_WRITER, gpu_ms_out);
                    std::memcpy(tok_buf.contents, toks_in, 16u);
                    auto* vd_ptr = static_cast<tme::VirtualKVViewDesc*>(vkv_views_buf.contents);
                    vd_ptr[0] = view_t; vd_ptr[1] = view_w;
                    @autoreleasepool {
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                        enc_embed(e, tok_buf, 0, 4u);
                        enc_fwht(e, ps, x_buf, emb_signs, x_buf, gs_buf, 4u, D, hdr.had_block, 1u);
                        enc_layers_vkv(e, 4u, 2u, std::max(view_t.total_len, view_w.total_len), &gdn_t, &gdn_w, false, false);
                        enc_norm(e, ps, x_buf, proj_out, final_norm, norm_buf, 4u, D, hdr.eps);
                        enc_lm_arg_mt(e, 4u, false);
                        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        gpu_ms_out += ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
                        const uint32_t* ot = static_cast<const uint32_t*>(out_tok.contents);
                        for (uint32_t j = 0u; j < 4u; ++j) out_ids[j] = ot[j];
                    }
                };
                ops.dual_mtp_commit = [&](bool need_st, bool need_sw, bool from_m2, bool reset_kv,
                                          uint32_t keep, uint32_t t0, uint32_t t1, uint32_t w0, uint32_t w1,
                                          bool commit_aff, double& gpu_ms_out) {
                    if (commit_aff) {
                        ar_aff_pend[tme::AR_BLK_THINKER] += keep;
                        ar_aff_pend[tme::AR_BLK_WRITER] += keep;
                        if (ar_aff_pend[tme::AR_BLK_THINKER] >= 32u) ops.flush_block_affine(tme::AR_BLK_THINKER, gpu_ms_out);
                        if (ar_aff_pend[tme::AR_BLK_WRITER] >= 32u) ops.flush_block_affine(tme::AR_BLK_WRITER, gpu_ms_out);
                    }
                    if (reset_kv) {
                        mtp.mtp_pos = 0u; mtp.has_seed = false; mtp.round_appended = 0u;
                        ar_mtp_w_pos = 0u; ar_mtp_w_has_seed = false;
                    }
                    const char* vh = static_cast<const char*>(norm_buf.contents);
                    const uint32_t hrow_w0 = from_m2 ? 1u : 2u;
                    if (need_st && !need_sw) {
                        ar_mtp_w_pos = 0u; ar_mtp_w_has_seed = false;
                        uint32_t nt = keep;
                        if (mtp.mtp_pos + nt + 4u >= max_seq) { mtp.mtp_pos = 0u; nt = 1u; }
                        uint32_t* mt = static_cast<uint32_t*>(mtp.tok_buf.contents);
                        char* mh = static_cast<char*>(mtp.h_in_buf.contents);
                        if (nt == 1u) {
                            const uint32_t lk = (keep == 2u) ? t1 : t0;
                            const uint32_t lr = (keep == 2u) ? 1u : 0u;
                            mt[0] = lk; std::memcpy(mh, vh + std::size_t(lr) * D * 2u, std::size_t(D) * 2u);
                        } else {
                            mt[0] = t0; mt[1] = t1;
                            std::memcpy(mh, vh, std::size_t(2u) * D * 2u);
                        }
                        run_mtp(nt, gpu_ms_out);
                        return;
                    }
                    if (!need_st && !need_sw) {
                        mtp.mtp_pos = 0u; mtp.has_seed = false; mtp.round_appended = 0u;
                        ar_mtp_w_pos = 0u; ar_mtp_w_has_seed = false;
                        return;
                    }
                    uint32_t nt = keep, nw = keep;
                    if (mtp.mtp_pos + nt + 4u >= max_seq) { mtp.mtp_pos = 0u; nt = 1u; }
                    if (ar_mtp_w_pos + nw + 4u >= max_seq) { ar_mtp_w_pos = 0u; nw = 1u; }
                    uint32_t* mt = static_cast<uint32_t*>(mtp.tok_buf.contents);
                    char* mh = static_cast<char*>(mtp.h_in_buf.contents);
                    std::vector<id<MTLBuffer>> rk, rv;
                    std::vector<uint32_t> rp;
                    uint32_t R = 0u;
                    if (nt == 1u) {
                        mt[R] = (keep == 2u) ? t1 : t0;
                        std::memcpy(mh + std::size_t(R) * D * 2u, vh + std::size_t(keep == 2u ? 1u : 0u) * D * 2u, std::size_t(D) * 2u);
                        rk.push_back(mtp.k_cache); rv.push_back(mtp.v_cache); rp.push_back(mtp.mtp_pos++); ++R;
                    } else {
                        mt[R] = t0; std::memcpy(mh + std::size_t(R) * D * 2u, vh, std::size_t(D) * 2u);
                        rk.push_back(mtp.k_cache); rv.push_back(mtp.v_cache); rp.push_back(mtp.mtp_pos++); ++R;
                        mt[R] = t1; std::memcpy(mh + std::size_t(R) * D * 2u, vh + std::size_t(D) * 2u, std::size_t(D) * 2u);
                        rk.push_back(mtp.k_cache); rv.push_back(mtp.v_cache); rp.push_back(mtp.mtp_pos++); ++R;
                    }
                    const int last_t = int(R) - 1;
                    if (nw == 1u) {
                        mt[R] = (keep == 2u) ? w1 : w0;
                        std::memcpy(mh + std::size_t(R) * D * 2u, vh + std::size_t(hrow_w0 + (keep == 2u ? 1u : 0u)) * D * 2u, std::size_t(D) * 2u);
                        rk.push_back(ar_mtp_w_k); rv.push_back(ar_mtp_w_v); rp.push_back(ar_mtp_w_pos++); ++R;
                    } else {
                        mt[R] = w0; std::memcpy(mh + std::size_t(R) * D * 2u, vh + std::size_t(hrow_w0) * D * 2u, std::size_t(D) * 2u);
                        rk.push_back(ar_mtp_w_k); rv.push_back(ar_mtp_w_v); rp.push_back(ar_mtp_w_pos++); ++R;
                        mt[R] = w1; std::memcpy(mh + std::size_t(R) * D * 2u, vh + std::size_t(hrow_w0 + 1u) * D * 2u, std::size_t(D) * 2u);
                        rk.push_back(ar_mtp_w_k); rv.push_back(ar_mtp_w_v); rp.push_back(ar_mtp_w_pos++); ++R;
                    }
                    const int last_w = int(R) - 1;
                    std::vector<uint32_t> drafts2;
                    run_mtp_batched(R, 2u, rk, rv, rp, {last_t, last_w}, {mtp.seed_hidden, ar_mtp_w_seed_h}, drafts2, gpu_ms_out);
                    mtp.seed_token = drafts2[0]; mtp.seed_margin = 0.0f; mtp.has_seed = true; mtp.round_appended = 0u;
                    ar_mtp_w_seed_tok = drafts2[1]; ar_mtp_w_has_seed = true;
                };
            }
            return ops;
        };

        // W7-T3: paired batched target verify (K=1 MTP): npairs slots x 2 causal rows.
        // Row 2p processes slot row_slots[2p] at row_pos[2p] (= pos), row 2p+1 the same
        // KV slot at pos+1. GDN conv/SSM snapshot the post-row-0 state into pair_alt[p]
        // (values bit-identical to the B=1 M=2 verify); attention rows match the B=1 M=2
        // verify row-for-row. Leaves final-norm hidden rows in norm_buf[0..2*npairs) and
        // returns the M=2*npairs argmax tokens in outs.
        auto run_batched_pairs = [&](const uint32_t* row_slots, const uint32_t* row_pos,
                                     const uint32_t* pair_alt, const uint32_t* in_toks,
                                     uint32_t npairs, std::vector<uint32_t>& outs, double& ms,
                                     const uint32_t* gdn_slots = nullptr) {
            const uint32_t M = 2u * npairs;
            uint32_t* tb = static_cast<uint32_t*>(tok_buf.contents);
            for (uint32_t k = 0u; k < M; ++k) tb[k] = in_toks[k];
            outs.assign(M, 0u);
            @autoreleasepool {
                const bool conc = concurrent_gdn_enabled();
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = conc
                    ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                    : [cb computeCommandEncoder];
                enc_embed(e, tok_buf, 0, M);
                if (conc) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                enc_fwht(e, ps, x_buf, emb_signs, x_buf, gs_buf, M, D, hdr.had_block, 1u);
                if (conc) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                enc_layers(e, M, 0u, 0, 0u, row_slots, row_pos, 0, pair_alt, gdn_slots, conc);
                enc_norm(e, ps, x_buf, proj_out, final_norm, norm_buf, M, D, hdr.eps);
                if (conc) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                enc_lm_arg_mt(e, M, conc);
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
                const uint32_t* ot = static_cast<const uint32_t*>(out_tok.contents);
                for (uint32_t k = 0u; k < M; ++k) outs[k] = ot[k];
            }
        };

        auto enqueue_decode_m1 = [&](uint32_t p_pos, id<MTLBuffer> in_b, NSUInteger in_off, id<MTLBuffer> out_b, NSUInteger out_off) -> id<MTLCommandBuffer> {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                enc_embed(e, in_b, in_off, 1u);
                enc_fwht(e, ps, x_buf, emb_signs, x_buf, gs_buf, 1u, D, hdr.had_block, 1u);
                enc_layers(e, 1u, p_pos, 0);
                Q35NormParams np{1u, D, hdr.eps, 0};
                [e setComputePipelineState:ps.fused_add_rms];
                [e setBuffer:x_buf offset:0 atIndex:0]; [e setBuffer:proj_out offset:0 atIndex:1];
                [e setBuffer:final_norm offset:0 atIndex:2]; [e setBuffer:norm_buf offset:0 atIndex:3];
                [e setBytes:&np length:sizeof(np) atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                enc_fwht(e, ps, norm_buf, lm_signs, rot_buf, gs_buf, 1u, D, hdr.had_block, 0u);
                enc_lm_arg_m1(e, rot_buf, gs_buf, out_b, out_off);
                [e endEncoding]; [cb commit];
                return cb;
            }
        };

        auto run_step = [&](uint32_t M, uint32_t pos, double& ms_out, bool want_logits) -> uint32_t {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                uint32_t last_len = M;
                if (chunk_enabled_for(M)) {
                    const uint32_t C = uint32_t(prefill_chunk);
                    for (uint32_t c0 = 0u; c0 < M; c0 += C) {
                        last_len = std::min(C, M - c0);
                        enc_embed(e, tok_buf, NSUInteger(c0) * 4u, last_len);
                        enc_fwht(e, ps, x_buf, emb_signs, x_buf, gs_buf, last_len, D, hdr.had_block, 1u);
                        enc_layers(e, last_len, pos + c0, 0);
                    }
                } else {
                    enc_embed(e, tok_buf, 0, M);
                    enc_fwht(e, ps, x_buf, emb_signs, x_buf, gs_buf, M, D, hdr.had_block, 1u);
                    enc_layers(e, M, pos, 0);
                }
                // Final fused residual_add + rmsnorm on last token -> FWHT -> lm_head
                // (last chunk's rows live at x_buf/proj_out[0..last_len) after chunked prefill)
                const NSUInteger loff = NSUInteger(last_len - 1u) * D * 2;
                Q35NormParams np{1u, D, hdr.eps, 0};
                [e setComputePipelineState:ps.fused_add_rms];
                [e setBuffer:x_buf offset:loff atIndex:0]; [e setBuffer:proj_out offset:loff atIndex:1];
                [e setBuffer:final_norm offset:0 atIndex:2]; [e setBuffer:norm_buf offset:0 atIndex:3];
                [e setBytes:&np length:sizeof(np) atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                enc_fwht(e, ps, norm_buf, lm_signs, rot_buf, gs_buf, 1u, D, hdr.had_block, 0u);
                if (want_logits) {
                    enc_lm_full(e, rot_buf, 0, logits, 0);
                } else {
                    enc_lm_arg_m1(e, rot_buf, gs_buf, out_tok, 0);
                }
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                ms_out = ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
                return want_logits ? 0u : static_cast<const uint32_t*>(out_tok.contents)[0];
            }
        };


        // ===================================================================
        // Phase-0 kernel profiler (`--profile-kernels decode|verify|prefill`)
        // Per-op single-dispatch command buffers -> GPUStart/End timestamps per
        // kernel plus weight bytes / FLOPs. Default run path is untouched.
        // ===================================================================
        if (!profile_kernels.empty()) {
            Profiler prof; prof.q = q;
            auto fill_toks = [&](uint32_t n, uint32_t off = 0u) {
                uint32_t* t = static_cast<uint32_t*>(tok_buf.contents);
                for (uint32_t i = 0; i < n; ++i)
                    t[off + i] = ((uint64_t(i) * 1103515245ull + 12345ull) % 50000ull) + 100ull;
            };
            auto wbytes = [](const Q2Proj& pr) -> uint64_t {
                uint64_t b = uint64_t(pr.w.length) + uint64_t(pr.s.length);
                if (pr.b243) b += uint64_t(pr.wa.length) + uint64_t(pr.wb.length);
                if (pr.sma != nil) b += uint64_t(pr.sma.length);
                return b;
            };
            auto prof_fwht = [&](const std::string& nm, id<MTLBuffer> x, id<MTLBuffer> signs,
                                 id<MTLBuffer> out, id<MTLBuffer> gs, uint32_t M_p, uint32_t Dp,
                                 uint32_t block_p, uint32_t inv_p) {
                prof.op(nm, uint64_t(M_p) * Dp * 2u * 3u, 0u, [&](id<MTLComputeCommandEncoder> e) {
                    enc_fwht(e, ps, x, signs, out, gs, M_p, Dp, block_p, inv_p);
                });
            };
            auto prof_embed = [&](id<MTLBuffer> ib, NSUInteger ioff, id<MTLBuffer> ob, uint32_t M_p) {
                uint32_t ep[4] = {M_p, D, V, 0};
                prof.op("embed", uint64_t(M_p) * D * 2u + uint64_t(M_p) * (D / 16u) * 4u, 0u,
                    [&](id<MTLComputeCommandEncoder> e) {
                    if (emb.b243) {
                        [e setComputePipelineState:ps.embed_b243];
                        [e setBuffer:ib offset:ioff atIndex:0]; [e setBuffer:emb.wa offset:0 atIndex:1];
                        [e setBuffer:emb.wb offset:0 atIndex:2]; [e setBuffer:emb.s offset:0 atIndex:3];
                        [e setBuffer:ob offset:0 atIndex:4]; [e setBytes:ep length:sizeof(ep) atIndex:5];
                    } else {
                        [e setComputePipelineState:ps.embed];
                        [e setBuffer:ib offset:ioff atIndex:0]; [e setBuffer:emb.w offset:0 atIndex:1];
                        [e setBuffer:emb.s offset:0 atIndex:2]; [e setBuffer:ob offset:0 atIndex:3];
                        [e setBytes:ep length:sizeof(ep) atIndex:4];
                    }
                    [e dispatchThreadgroups:MTLSizeMake(((D / 16u) + 127u) / 128u, M_p, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                });
            };
            auto prof_lm_arg = [&](id<MTLBuffer> xb, id<MTLBuffer> out_b, NSUInteger out_off) {
                uint32_t vp[2] = {V, D};
                prof.op("lm_head.gemv_argmax", wbytes(lm_h), 2ull * uint64_t(V) * D,
                    [&](id<MTLComputeCommandEncoder> e) {
                    if (lm_h.b243) {
                        [e setComputePipelineState:ps.lm_arg_b243];
                        [e setBuffer:xb offset:0 atIndex:0]; [e setBuffer:lm_h.wa offset:0 atIndex:1];
                        [e setBuffer:lm_h.wb offset:0 atIndex:2]; [e setBuffer:lm_h.s offset:0 atIndex:3];
                        [e setBuffer:tg_v offset:0 atIndex:4]; [e setBuffer:tg_i offset:0 atIndex:5];
                        [e setBuffer:gs_buf offset:0 atIndex:6]; [e setBytes:vp length:sizeof(vp) atIndex:7];
                        [e setBuffer:g_b243_lut offset:0 atIndex:8];
                    } else {
                        [e setComputePipelineState:ps.lm_arg];
                        [e setBuffer:xb offset:0 atIndex:0]; [e setBuffer:lm_h.w offset:0 atIndex:1];
                        [e setBuffer:lm_h.s offset:0 atIndex:2]; [e setBuffer:tg_v offset:0 atIndex:3];
                        [e setBuffer:tg_i offset:0 atIndex:4]; [e setBuffer:gs_buf offset:0 atIndex:5];
                        [e setBytes:vp length:sizeof(vp) atIndex:6];
                    }
                    [e dispatchThreadgroups:MTLSizeMake(lm_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                });
                prof.op("argmax_reduce", uint64_t(lm_tgs) * 8u, 0u, [&](id<MTLComputeCommandEncoder> e) {
                    [e setComputePipelineState:ps.arg_red];
                    [e setBuffer:tg_v offset:0 atIndex:0]; [e setBuffer:tg_i offset:0 atIndex:1];
                    [e setBuffer:out_b offset:out_off atIndex:2]; [e setBytes:&lm_tgs length:sizeof(lm_tgs) atIndex:3];
                    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                });
            };
            auto prof_q2 = [&](const std::string& nm, id<MTLBuffer> x, id<MTLBuffer> gs,
                               id<MTLBuffer> xq, id<MTLBuffer> sx, const Q2Proj& pr,
                               id<MTLBuffer> y, uint32_t M_p) {
                const uint32_t ng = pr.K >> 7;
                const uint64_t wb = wbytes(pr);
                const uint64_t fl = 2ull * uint64_t(M_p) * pr.N * pr.K;
                if (pr.b243) {
                    if (M_p >= 8u && ps.q2_mpp32 != nil && !prefill_fp16 && ps.q2_int8_mpp != nil &&
                        ps.q2_b243_int8_mpp != nil && ps.q2_quant != nil && (ng & 1u) == 0u && pr.sma != nil) {
                        uint32_t qp[4] = {M_p, pr.K, ng, 0u};
                        prof.op("quant.x_int8", uint64_t(M_p) * pr.K * 3u + M_p * 2u, 0u,
                            [&](id<MTLComputeCommandEncoder> e) {
                                [e setComputePipelineState:ps.q2_quant];
                                [e setBuffer:x offset:0 atIndex:0];
                                [e setBuffer:xq offset:0 atIndex:1];
                                [e setBuffer:sx offset:0 atIndex:2];
                                [e setBytes:qp length:sizeof(qp) atIndex:3];
                                [e dispatchThreadgroups:MTLSizeMake(M_p, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            });
                        Q35LinearParams lpi{M_p, pr.N, pr.K, ng};
                        prof.op("GEMM." + nm, wb, fl, [&](id<MTLComputeCommandEncoder> e) {
                            [e setComputePipelineState:ps.q2_b243_int8_mpp];
                            [e setBuffer:xq offset:0 atIndex:0]; [e setBuffer:sx offset:0 atIndex:1];
                            [e setBuffer:pr.sma offset:0 atIndex:2];
                            [e setBuffer:pr.wa offset:0 atIndex:3]; [e setBuffer:pr.wb offset:0 atIndex:4];
                            [e setBuffer:pr.s offset:0 atIndex:5];
                            [e setBuffer:y offset:0 atIndex:6]; [e setBytes:&lpi length:sizeof(lpi) atIndex:7];
                            [e setBuffer:g_b243_code_lut offset:0 atIndex:8];
                            [e dispatchThreadgroups:MTLSizeMake((pr.N + 127u) / 128u, (M_p + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        });
                        return;
                    }
                    const uint32_t full4 = M_p >> 2;
                    if (full4 > 0u) {
                        const uint32_t n_tg = (pr.N + 7u) / 8u;
                        for (uint32_t mb = 0u; mb < full4; ++mb) {
                            const uint32_t m0 = mb * 4u;
                            Q35LinearParams lp{4u, pr.N, pr.K, ng};
                            const uint64_t flr = 2ull * uint64_t(4u) * pr.N * pr.K;
                            prof.op("GEMV." + nm + "_m4", wb, flr, [&](id<MTLComputeCommandEncoder> e) {
                                [e setComputePipelineState:ps.q2_b243_m4];
                                [e setBuffer:x offset:NSUInteger(m0) * pr.K * 2u atIndex:0];
                                [e setBuffer:pr.wa offset:0 atIndex:1]; [e setBuffer:pr.wb offset:0 atIndex:2];
                                [e setBuffer:pr.s offset:0 atIndex:3];
                                [e setBuffer:y offset:NSUInteger(m0) * pr.N * 2u atIndex:4];
                                [e setBuffer:gs offset:NSUInteger(m0) * ng * 4u atIndex:5];
                                [e setBytes:&lp length:sizeof(lp) atIndex:6];
                                [e setBuffer:g_b243_lut offset:0 atIndex:7];
                                [e dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                            });
                        }
                    }
                    const uint32_t rem = M_p & 3u;
                    if (rem > 0u) {
                        const uint32_t done = full4 * 4u;
                        uint32_t n_tg = (pr.N + 7u) / 8u;
                        Q35LinearParams lp{rem, pr.N, pr.K, ng};
                        id<MTLComputePipelineState> p = (rem == 1u) ? ps.q2_b243_m1
                            : (rem == 2u) ? ps.q2_b243_m2 : ps.q2_b243_m3;
                        if (b243_r2_enabled() && (rem == 3u || (rem == 2u && pr.N >= 20000u))) {
                            id<MTLComputePipelineState> rp = (rem == 2u) ? ps.q2_b243_m2_r2 : ps.q2_b243_m3_r2;
                            if (rp != nil) { p = rp; n_tg = (pr.N + 15u) / 16u; }
                        }
                        const uint64_t flr = 2ull * uint64_t(rem) * pr.N * pr.K;
                        prof.op("GEMV." + nm + "_m" + std::to_string(rem), wb, flr, [&](id<MTLComputeCommandEncoder> e) {
                            [e setComputePipelineState:p];
                            [e setBuffer:x offset:NSUInteger(done) * pr.K * 2u atIndex:0];
                            [e setBuffer:pr.wa offset:0 atIndex:1]; [e setBuffer:pr.wb offset:0 atIndex:2];
                            [e setBuffer:pr.s offset:0 atIndex:3];
                            [e setBuffer:y offset:NSUInteger(done) * pr.N * 2u atIndex:4];
                            [e setBuffer:gs offset:NSUInteger(done) * ng * 4u atIndex:5];
                            [e setBytes:&lp length:sizeof(lp) atIndex:6];
                            [e setBuffer:g_b243_lut offset:0 atIndex:7];
                            [e dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        });
                    }
                    return;
                }
                if (M_p >= 8u && ps.q2_mpp32 != nil && !prefill_fp16 && ps.q2_int8_mpp != nil &&
                    ps.q2_quant != nil && (ng & 1u) == 0u && pr.sma != nil) {
                    uint32_t qp[4] = {M_p, pr.K, ng, 0u};
                    prof.op("quant.x_int8", uint64_t(M_p) * pr.K * 3u + M_p * 2u, 0u,
                        [&](id<MTLComputeCommandEncoder> e) {
                            [e setComputePipelineState:ps.q2_quant];
                            [e setBuffer:x offset:0 atIndex:0];
                            [e setBuffer:xq offset:0 atIndex:1];
                            [e setBuffer:sx offset:0 atIndex:2];
                            [e setBytes:qp length:sizeof(qp) atIndex:3];
                            [e dispatchThreadgroups:MTLSizeMake(M_p, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        });
                    Q35LinearParams lpi{M_p, pr.N, pr.K, ng};
                    prof.op("GEMM." + nm, wb, fl, [&](id<MTLComputeCommandEncoder> e) {
                        [e setComputePipelineState:ps.q2_int8_mpp];
                        [e setBuffer:xq offset:0 atIndex:0]; [e setBuffer:sx offset:0 atIndex:1];
                        [e setBuffer:pr.sma offset:0 atIndex:2];
                        [e setBuffer:pr.w offset:0 atIndex:3]; [e setBuffer:pr.s offset:0 atIndex:4];
                        [e setBuffer:y offset:0 atIndex:5]; [e setBytes:&lpi length:sizeof(lpi) atIndex:6];
                        [e dispatchThreadgroups:MTLSizeMake((pr.N + 127u) / 128u, (M_p + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    });
                    return;
                }
                if (M_p >= 8u && ps.q2_mpp32 != nil) {
                    const bool use64 = (M_p > 48u && ps.q2_mpp64 != nil);
                    const bool use128 = use64 && (M_p > 96u) && ps.q2_mpp128 != nil;
                    const uint32_t bm = use128 ? 128u : (use64 ? 64u : 32u);
                    id<MTLComputePipelineState> mpp_ps = use128 ? ps.q2_mpp128 : (use64 ? ps.q2_mpp64 : ps.q2_mpp32);
                    if ((ng & 1u) == 0u && use128 && ps.q2_mpp256_256 != nil && (M_p % 256u) == 0u) {
                        Q35LinearParams lp256{M_p, pr.N, pr.K, ng};
                        prof.op("GEMM.fp16." + nm, wb, fl, [&](id<MTLComputeCommandEncoder> e) {
                            [e setComputePipelineState:ps.q2_mpp256_256];
                            [e setBuffer:x offset:0 atIndex:0]; [e setBuffer:pr.w offset:0 atIndex:1];
                            [e setBuffer:pr.s offset:0 atIndex:2]; [e setBuffer:y offset:0 atIndex:3];
                            [e setBytes:&lp256 length:sizeof(lp256) atIndex:4];
                            [e dispatchThreadgroups:MTLSizeMake((pr.N + 31u) / 32u, (M_p + 255u) / 256u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        });
                        return;
                    }
                    if (M_p > 128u && M_p <= 512u && ps.q2_mpp256 != nil) {
                        Q35LinearParams lp256p{M_p, pr.N, pr.K, ng};
                        prof.op("GEMM.fp16." + nm, wb, fl, [&](id<MTLComputeCommandEncoder> e) {
                            [e setComputePipelineState:ps.q2_mpp256];
                            [e setBuffer:x offset:0 atIndex:0]; [e setBuffer:pr.w offset:0 atIndex:1];
                            [e setBuffer:pr.s offset:0 atIndex:2]; [e setBuffer:y offset:0 atIndex:3];
                            [e setBytes:&lp256p length:sizeof(lp256p) atIndex:4];
                            [e dispatchThreadgroups:MTLSizeMake((pr.N + 31u) / 32u, (M_p + 255u) / 256u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        });
                        return;
                    }
                    Q35LinearParams lp{M_p, pr.N, pr.K, ng};
                    prof.op("GEMM.fp16." + nm, wb, fl, [&](id<MTLComputeCommandEncoder> e) {
                        [e setComputePipelineState:mpp_ps];
                        [e setBuffer:x offset:0 atIndex:0]; [e setBuffer:pr.w offset:0 atIndex:1];
                        [e setBuffer:pr.s offset:0 atIndex:2]; [e setBuffer:y offset:0 atIndex:3];
                        [e setBytes:&lp length:sizeof(lp) atIndex:4];
                        [e dispatchThreadgroups:MTLSizeMake((pr.N + 63u) / 64u, (M_p + bm - 1u) / bm, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    });
                    return;
                }
                const uint32_t R_xs = 32u;
                const uint32_t full4 = M_p >> 2;
                if (full4 > 0u) {
                    const uint32_t n_tg_xs = (pr.N + R_xs - 1u) / R_xs;
                    for (uint32_t mb = 0u; mb < full4; ++mb) {
                        const uint32_t m0 = mb * 4u;
                        Q35LinearParams lp{4u, pr.N, pr.K, ng};
                        const uint64_t flr = 2ull * uint64_t(4u) * pr.N * pr.K;
                        prof.op("GEMV." + nm + "_m4", wb, flr, [&](id<MTLComputeCommandEncoder> e) {
                            [e setComputePipelineState:ps.q2_xs4];
                            [e setBuffer:x offset:NSUInteger(m0) * pr.K * 2u atIndex:0]; [e setBuffer:pr.w offset:0 atIndex:1];
                            [e setBuffer:pr.s offset:0 atIndex:2];
                            [e setBuffer:y offset:NSUInteger(m0) * pr.N * 2u atIndex:3];
                            [e setBuffer:gs offset:NSUInteger(m0) * ng * 4u atIndex:4]; [e setBytes:&lp length:sizeof(lp) atIndex:5];
                            [e dispatchThreadgroups:MTLSizeMake(n_tg_xs, 1, 1) threadsPerThreadgroup:MTLSizeMake(R_xs * 8u, 1, 1)];
                        });
                    }
                }
                const uint32_t rem = M_p & 3u;
                if (rem > 0u) {
                    const uint32_t done = full4 * 4u;
                    const uint32_t n_tg = (pr.N + 7u) / 8u;
                    Q35LinearParams lp{rem, pr.N, pr.K, ng};
                    id<MTLComputePipelineState> p = (rem == 1u) ? ps.q2_m1 : (rem == 2u) ? ps.q2_m2 : ps.q2_m3;
                    const uint64_t flr = 2ull * uint64_t(rem) * pr.N * pr.K;
                    prof.op("GEMV." + nm + "_m" + std::to_string(rem), wb, flr, [&](id<MTLComputeCommandEncoder> e) {
                        [e setComputePipelineState:p];
                        [e setBuffer:x offset:NSUInteger(done) * pr.K * 2u atIndex:0]; [e setBuffer:pr.w offset:0 atIndex:1];
                        [e setBuffer:pr.s offset:0 atIndex:2]; [e setBuffer:y offset:NSUInteger(done) * pr.N * 2u atIndex:3];
                        [e setBuffer:gs offset:NSUInteger(done) * ng * 4u atIndex:4]; [e setBytes:&lp length:sizeof(lp) atIndex:5];
                        [e dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    });
                }
            };
            auto prof_attn = [&](const Q35Layer& ly, uint32_t M_p, uint32_t pos_p) {
                const uint32_t qkv_stride = hdr.nh * 512u + 2u * hdr.nkv * 256u;
                const uint32_t o_stride = hdr.nh * 256u;
                const uint64_t seq_pairs = (uint64_t(M_p) * pos_p) + uint64_t(M_p) * (M_p + 1u) / 2u;
                const uint64_t attn_fl = 4ull * hdr.hd * hdr.nh * seq_pairs;
                if (M_p >= 8u) {
                    Q35AttnParams ap{M_p, hdr.nh, hdr.nkv, hdr.hd, hdr.rotary_dim, pos_p, max_seq, 0u,
                                     hdr.eps, hdr.rope_theta, 1.0f / std::sqrt(float(hdr.hd)), 0.0f};
                    const bool use_mpp = (hdr.hd == 256u && hdr.rotary_dim == 64u && ps.attn_prefill_mpp != nil && ps.attn_qrot_pre != nil);
                    const bool use_bq16 = (hdr.hd == 256u && hdr.rotary_dim == 64u && ps.attn_prefill16 != nil);
                    const uint32_t bq = use_bq16 ? 8u : 4u;
                    prof.op("Attn.kv_prolog", uint64_t(M_p) * (hdr.nkv * hdr.hd * 4u + hdr.nkv * hdr.hd * 2u), 0u,
                        [&](id<MTLComputeCommandEncoder> e) {
                            [e setComputePipelineState:ps.attn_kv];
                            [e setBuffer:qkv_buf offset:0 atIndex:0];
                            [e setBuffer:ly.k_cache offset:0 atIndex:1]; [e setBuffer:ly.v_cache offset:0 atIndex:2];
                            [e setBuffer:ly.k_norm offset:0 atIndex:3];
                            [e setBytes:&ap length:sizeof(ap) atIndex:4];
                            [e dispatchThreadgroups:MTLSizeMake(hdr.nkv, M_p, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        });
                    if (use_mpp) {
                        prof.op("Attn.qrot_prolog", uint64_t(M_p) * hdr.nh * hdr.hd * 4u, 0u,
                            [&](id<MTLComputeCommandEncoder> e) {
                                [e setComputePipelineState:ps.attn_qrot_pre];
                                [e setBuffer:qkv_buf offset:0 atIndex:0];
                                [e setBuffer:attn_qrot offset:0 atIndex:1];
                                [e setBuffer:ly.q_norm offset:0 atIndex:2];
                                [e setBytes:&ap length:sizeof(ap) atIndex:3];
                                [e dispatchThreadgroups:MTLSizeMake(hdr.nh, M_p, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            });
                        prof.op("Attn.prefill_mpp", 0u, attn_fl,
                            [&](id<MTLComputeCommandEncoder> e) {
                                [e setComputePipelineState:ps.attn_prefill_mpp];
                                [e setBuffer:qkv_buf offset:0 atIndex:0];
                                [e setBuffer:ly.k_cache offset:0 atIndex:1]; [e setBuffer:ly.v_cache offset:0 atIndex:2];
                                [e setBuffer:attn_out offset:0 atIndex:3];
                                [e setBuffer:attn_qrot offset:0 atIndex:4];
                                [e setBytes:&ap length:sizeof(ap) atIndex:5];
                                [e dispatchThreadgroups:MTLSizeMake((M_p + 15u) / 16u, hdr.nh, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            });
                        return;
                    }
                    prof.op(use_bq16 ? "Attn.prefill_bq8" : "Attn.prefill_bq4", 0u, attn_fl,
                        [&](id<MTLComputeCommandEncoder> e) {
                            [e setComputePipelineState:use_bq16 ? ps.attn_prefill16 : ps.attn_prefill];
                            [e setBuffer:qkv_buf offset:0 atIndex:0];
                            [e setBuffer:ly.k_cache offset:0 atIndex:1]; [e setBuffer:ly.v_cache offset:0 atIndex:2];
                            [e setBuffer:attn_out offset:0 atIndex:3];
                            [e setBuffer:ly.q_norm offset:0 atIndex:4]; [e setBuffer:ly.k_norm offset:0 atIndex:5];
                            [e setBytes:&ap length:sizeof(ap) atIndex:6];
                            [e dispatchThreadgroups:MTLSizeMake(hdr.nh, (M_p + bq - 1u) / bq, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        });
                    return;
                }
                if (M_p <= 4u && hdr.hd == 256u && hdr.nkv > 0u && pos_p >= 256u) {
                    Q35AttnParams ap{M_p, hdr.nh, hdr.nkv, hdr.hd, hdr.rotary_dim, pos_p, max_seq, 0u,
                                     hdr.eps, hdr.rope_theta, 1.0f / std::sqrt(float(hdr.hd)), 0.0f};
                    prof.op("Attn.prep", 0u, 0u, [&](id<MTLComputeCommandEncoder> e) {
                        [e setComputePipelineState:ps.attn_prep];
                        [e setBuffer:qkv_buf offset:0 atIndex:0];
                        [e setBuffer:ly.k_cache offset:0 atIndex:1]; [e setBuffer:ly.v_cache offset:0 atIndex:2];
                        [e setBuffer:attn_qrot offset:0 atIndex:3];
                        [e setBuffer:ly.q_norm offset:0 atIndex:4]; [e setBuffer:ly.k_norm offset:0 atIndex:5];
                        [e setBytes:&ap length:sizeof(ap) atIndex:6];
                        [e dispatchThreadgroups:MTLSizeMake(hdr.nh, M_p, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    });
                    const bool use_mh = (hdr.nh == 6u * hdr.nkv && ps.split_mh1 != nil);
                    const uint32_t nsplits = use_mh ? q35_split_n(pos_p) : 16u;
                    prof.op("Attn.splitkv_s1_m" + std::to_string(M_p), 0u, attn_fl, [&](id<MTLComputeCommandEncoder> e) {
                        if (use_mh) {
                            id<MTLComputePipelineState> sp = (M_p == 1u) ? ps.split_mh1
                                : (M_p == 2u) ? ps.split_mh2 : (M_p == 3u) ? ps.split_mh3 : ps.split_mh4;
                            [e setComputePipelineState:sp];
                            [e setBuffer:attn_qrot offset:0 atIndex:0];
                            [e setBuffer:ly.k_cache offset:0 atIndex:1]; [e setBuffer:ly.v_cache offset:0 atIndex:2];
                            [e setBuffer:attn_part offset:0 atIndex:3];
                            [e setBytes:&ap length:sizeof(ap) atIndex:4];
                            const uint32_t ns = nsplits;
                            [e setBytes:&ns length:sizeof(ns) atIndex:5];
                            [e dispatchThreadgroups:MTLSizeMake(hdr.nkv, nsplits, 1) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];
                        } else {
                            id<MTLComputePipelineState> sp = (M_p == 1u) ? ps.split_stage1
                                : (M_p == 2u) ? ps.split_stage1_b2 : (M_p == 3u) ? ps.split_stage1_b3 : ps.split_stage1_b4;
                            [e setComputePipelineState:sp];
                            [e setBuffer:attn_qrot offset:0 atIndex:0];
                            [e setBuffer:ly.k_cache offset:0 atIndex:1]; [e setBuffer:ly.v_cache offset:0 atIndex:2];
                            [e setBuffer:attn_part offset:0 atIndex:3];
                            [e setBytes:&ap length:sizeof(ap) atIndex:4];
                            [e dispatchThreadgroups:MTLSizeMake(hdr.nh, 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                    });
                    prof.op("Attn.splitkv_reduce", 0u, 0u, [&](id<MTLComputeCommandEncoder> e) {
                        const bool red32 = (nsplits == 32u && ps.split_reduce32 != nil);
                        [e setComputePipelineState:red32 ? ps.split_reduce32 : ps.split_reduce];
                        [e setBuffer:attn_part offset:0 atIndex:0];
                        [e setBuffer:qkv_buf offset:0 atIndex:1];
                        [e setBuffer:attn_out offset:0 atIndex:2];
                        const uint32_t nh = hdr.nh, mv = M_p, stride = qkv_stride, ns_r = nsplits;
                        [e setBytes:&nh length:sizeof(nh) atIndex:3];
                        [e setBytes:&mv length:sizeof(mv) atIndex:4];
                        [e setBytes:&stride length:sizeof(stride) atIndex:5];
                        if (!red32) [e setBytes:&ns_r length:sizeof(ns_r) atIndex:6];
                        [e dispatchThreadgroups:MTLSizeMake(hdr.nh, M_p, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    });
                    return;
                }
                prof.op("Attn.full_attn", 0u, attn_fl, [&](id<MTLComputeCommandEncoder> e) {
                    [e setComputePipelineState:ps.full_attn];
                    for (uint32_t m = 0; m < M_p; ++m) {
                        Q35AttnParams ap{1u, hdr.nh, hdr.nkv, hdr.hd, hdr.rotary_dim, pos_p + m, max_seq, 0u,
                                         hdr.eps, hdr.rope_theta, 1.0f / std::sqrt(float(hdr.hd)), 0.0f};
                        [e setBuffer:qkv_buf offset:NSUInteger(m) * qkv_stride * 2u atIndex:0];
                        [e setBuffer:ly.k_cache offset:0 atIndex:1]; [e setBuffer:ly.v_cache offset:0 atIndex:2];
                        [e setBuffer:attn_out offset:NSUInteger(m) * o_stride * 2u atIndex:3];
                        [e setBuffer:ly.q_norm offset:0 atIndex:4]; [e setBuffer:ly.k_norm offset:0 atIndex:5];
                        [e setBytes:&ap length:sizeof(ap) atIndex:6];
                        [e dispatchThreadgroups:MTLSizeMake(hdr.nh, 1u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                });
            };
            auto prof_layers = [&](uint32_t M_p, uint32_t pos_p, uint32_t snap_mode) {
                bool saved_snaps = false;
                const float inv_sqrt_had = 1.0f / std::sqrt(float(hdr.had_block));
                const bool fuse_base = (M_p >= 8u) && !prefill_fp16 &&
                    ps.fused_norm_nb5 != nil && ps.fused_fwht_nb5 != nil && ps.fused_fwht_nb6 != nil &&
                    ps.fused_swiglu_nb17 != nil && ps.q2_int8_mpp != nil && hdr.had_block == 1024u &&
                    D == 5120u && vd == 6144u && (hdr.nh * hdr.hd) == 6144u && Dff == 17408u;
                auto q8ok = [](const Q2Proj& pr, uint32_t Kexp) -> bool {
                    return pr.sma != nil && pr.N > 0u && pr.K == Kexp && (((pr.K >> 7) & 1u) == 0u);
                };
                auto pgemm = [&](const std::string& nm, id<MTLBuffer> xq, id<MTLBuffer> sx, const Q2Proj& pr, id<MTLBuffer> y) {
                    const uint64_t wb = wbytes(pr), fl = 2ull * uint64_t(M_p) * pr.N * pr.K;
                    prof.op("GEMM." + nm, wb, fl, [&](id<MTLComputeCommandEncoder> e) {
                        enc_q2_preq(e, ps, xq, sx, pr, y, M_p);
                    });
                };
                for (uint32_t i = 0; i < hdr.num_layers; ++i) {
                    const auto& ly = layers[i];
                    const bool fuse_q = fuse_base && q8ok(ly.gu_proj, D) && q8ok(ly.down_proj, Dff) &&
                        (ly.is_linear ? (q8ok(ly.in_qkv, D) && q8ok(ly.in_z, D) && q8ok(ly.out_proj, vd))
                                      : (q8ok(ly.qkv_proj, D) && q8ok(ly.o_proj, hdr.nh * hdr.hd)));
                    if (fuse_q) {
                        const bool has_res = (i != 0u);
                        const uint32_t flags = (has_res ? 1u : 0u) | (ly.is_linear ? 2u : 0u);
                        prof.op("Fused.norm_q", uint64_t(M_p) * D * 5u, 0u, [&](id<MTLComputeCommandEncoder> e) {
                            enc_fused_norm_q(e, ps, x_buf, has_res ? proj_out : x_buf, ly.in_norm,
                                             ly.is_linear ? ly.gdn_signs : ly.qkv_signs,
                                             xq_buf, sx_buf, gs_buf, norm_buf, M_p, D, flags, hdr.eps, inv_sqrt_had);
                        });
                        if (ly.is_linear) {
                            pgemm("GDN.in_qkv", xq_buf, sx_buf, ly.in_qkv, qkv_buf);
                            pgemm("GDN.in_z", xq_buf, sx_buf, ly.in_z, z_buf);
                            {
                                Q35LinearParams lp_ab{M_p, hdr.nv, D, 0};
                                const uint64_t ab_bytes = 2ull * uint64_t(hdr.nv) * D * 2u;
                                const uint64_t ab_fl = 4ull * M_p * hdr.nv * D;
                                const bool ab_mpp = (ps.f16_dense_ab != nil && ly.in_ab_pad != nil &&
                                                     M_p >= 32u && (M_p % 32u) == 0u);
                                const bool ab_b4 = (!ab_mpp && ps.dense_mv2_b4 != nil && (hdr.nv % 16u) == 0u);
                                prof.op("GDN.in_ab", ab_bytes, ab_fl, [&](id<MTLComputeCommandEncoder> e) {
                                    [e setComputePipelineState: ab_mpp ? ps.f16_dense_ab : (ab_b4 ? ps.dense_mv2_b4 : ps.dense_mv2)];
                                    [e setBuffer:norm_buf offset:0 atIndex:0];
                                    if (ab_mpp) {
                                        [e setBuffer:ly.in_ab_pad offset:0 atIndex:1];
                                        [e setBuffer:a_buf offset:0 atIndex:2]; [e setBuffer:b_buf offset:0 atIndex:3];
                                        [e setBytes:&lp_ab length:sizeof(lp_ab) atIndex:4];
                                        [e dispatchThreadgroups:MTLSizeMake(2u, (M_p + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                    } else {
                                        [e setBuffer:ly.in_a offset:0 atIndex:1]; [e setBuffer:ly.in_b offset:0 atIndex:2];
                                        [e setBuffer:a_buf offset:0 atIndex:3]; [e setBuffer:b_buf offset:0 atIndex:4];
                                        [e setBytes:&lp_ab length:sizeof(lp_ab) atIndex:5];
                                        [e dispatchThreadgroups:(ab_b4 ? MTLSizeMake((hdr.nv + 15u) / 16u, M_p, 2) : MTLSizeMake((hdr.nv + 3u) / 4u, M_p, 2)) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                    }
                                });
                            }
                            uint32_t so[4] = {ly.cur_slot, ly.cur_slot, ly.cur_slot, ly.cur_slot};
                            if (snap_mode != 0u) {
                                uint32_t k = 1;
                                for (uint32_t sl = n_resident_slots; sl < n_gdn_slots && k < 4u; ++sl) if (sl != ly.cur_slot) so[k++] = sl;
                                for (uint32_t sl = 0; sl < n_resident_slots && k < 4u; ++sl) if (sl != ly.cur_slot) so[k++] = sl;
                                if (!saved_snaps) { std::memcpy(gdn_snap_slots, so, sizeof(so)); saved_snaps = true; }
                            }
                            uint32_t cp[4] = {M_p, conv_dim, snap_mode, ly.cur_slot};
                            const bool conv_par = (snap_mode == 0u && M_p >= 8u && ps.gdn_conv_par != nil);
                            prof.op("GDN.conv", uint64_t(M_p) * conv_dim * 6u, 0u, [&](id<MTLComputeCommandEncoder> e) {
                                [e setComputePipelineState:conv_par ? ps.gdn_conv_par : ps.gdn_conv];
                                [e setBuffer:qkv_buf offset:0 atIndex:0]; [e setBuffer:ly.conv_w offset:0 atIndex:1];
                                [e setBuffer:ly.conv_pool offset:0 atIndex:2]; [e setBuffer:conv_out offset:0 atIndex:3];
                                [e setBytes:cp length:sizeof(cp) atIndex:4]; [e setBytes:so length:sizeof(so) atIndex:5];
                                [e dispatchThreadgroups:MTLSizeMake((conv_dim + 255u) / 256u, conv_par ? (M_p + 3u) / 4u : 1u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            });
                            const bool rec_split_p = (snap_mode == 0u && M_p >= 32u && M_p <= gdn_split_cap &&
                                ps.gdn_rec_split != nil && ps.gdn_gate_norm != nil &&
                                uint64_t(M_p) * uint64_t(vd) * 4u <= uint64_t(rot_buf.length));
                            const uint32_t wy_mb_tok_p = gdn_wy_mb_ch * 32u;
                            const bool rec_wy_p = (rec_split_p && gdn_wy_ready && M_p >= 64u &&
                                gdn_wy_ws != nil && hdr.dk == 128u && hdr.dv == 128u);
                            if (rec_wy_p) {
                                struct Q35GdnWy32Params { uint32_t M, m_off, mb_len, n_ch, nk, nv, s_in, s_out; };
                                for (uint32_t mb0 = 0u; mb0 < M_p; mb0 += wy_mb_tok_p) {
                                    const uint32_t mb_len = std::min<uint32_t>(wy_mb_tok_p, M_p - mb0);
                                    const uint32_t n_ch = (mb_len + 31u) / 32u;
                                    Q35GdnWy32Params wp{M_p, mb0, mb_len, n_ch, hdr.nk, hdr.nv, (mb0 == 0u) ? ly.cur_slot : so[0], so[0]};
                                    prof.op("GDN.wy32_prep_qk", 0u, 0u, [&](id<MTLComputeCommandEncoder> e) {
                                        [e setComputePipelineState:ps.gdn_wy_prep_qk];
                                        [e setBuffer:conv_out offset:0 atIndex:0]; [e setBuffer:gdn_wy_ws offset:0 atIndex:1];
                                        [e setBytes:&wp length:sizeof(wp) atIndex:2];
                                        [e dispatchThreadgroups:MTLSizeMake(hdr.nk, n_ch, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                    });
                                    prof.op("GDN.wy32_wu", 0u, 0u, [&](id<MTLComputeCommandEncoder> e) {
                                        [e setComputePipelineState:ps.gdn_wy_wu];
                                        [e setBuffer:conv_out offset:0 atIndex:0]; [e setBuffer:a_buf offset:0 atIndex:1];
                                        [e setBuffer:b_buf offset:0 atIndex:2]; [e setBuffer:ly.A_log offset:0 atIndex:3];
                                        [e setBuffer:ly.dt_bias offset:0 atIndex:4]; [e setBuffer:gdn_wy_ws offset:0 atIndex:5];
                                        [e setBytes:&wp length:sizeof(wp) atIndex:6];
                                        [e dispatchThreadgroups:MTLSizeMake(hdr.nv, n_ch, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                    });
                                    prof.op("GDN.wy32_rec", 0u, 0u, [&](id<MTLComputeCommandEncoder> e) {
                                        [e setComputePipelineState:ps.gdn_wy_rec];
                                        [e setBuffer:gdn_wy_ws offset:0 atIndex:0]; [e setBuffer:rot_buf offset:0 atIndex:1];
                                        [e setBuffer:ly.ssm_pool offset:0 atIndex:2]; [e setBytes:&wp length:sizeof(wp) atIndex:3];
                                        [e dispatchThreadgroups:MTLSizeMake(hdr.nv * 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                    });
                                }
                                Q35GdnParams gp{M_p, hdr.nk, hdr.nv, hdr.dk, hdr.dv, hdr.conv_k, hdr.eps, ly.cur_slot};
                                prof.op("GDN.gate_norm", uint64_t(M_p) * uint64_t(vd) * 8u, 0u, [&](id<MTLComputeCommandEncoder> e) {
                                    [e setComputePipelineState:ps.gdn_gate_norm];
                                    [e setBuffer:rot_buf offset:0 atIndex:0]; [e setBuffer:z_buf offset:0 atIndex:1];
                                    [e setBuffer:ly.gdn_norm offset:0 atIndex:2]; [e setBuffer:attn_out offset:0 atIndex:3];
                                    [e setBytes:&gp length:sizeof(gp) atIndex:4];
                                    [e dispatchThreadgroups:MTLSizeMake(hdr.nv, M_p, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                });
                            } else if (rec_split_p) {
                                Q35GdnParams gp{M_p, hdr.nk, hdr.nv, hdr.dk, hdr.dv, hdr.conv_k, hdr.eps, ly.cur_slot};
                                prof.op("GDN.recurrent", uint64_t(hdr.nv) * hdr.dv * hdr.dk * 4u, 0u, [&](id<MTLComputeCommandEncoder> e) {
                                    [e setComputePipelineState:ps.gdn_rec_split];
                                    [e setBuffer:conv_out offset:0 atIndex:0]; [e setBuffer:a_buf offset:0 atIndex:1];
                                    [e setBuffer:b_buf offset:0 atIndex:2]; [e setBuffer:ly.A_log offset:0 atIndex:3];
                                    [e setBuffer:ly.dt_bias offset:0 atIndex:4]; [e setBuffer:rot_buf offset:0 atIndex:5];
                                    [e setBuffer:ly.ssm_pool offset:0 atIndex:6]; [e setBytes:&gp length:sizeof(gp) atIndex:7];
                                    [e setBytes:so length:sizeof(so) atIndex:8];
                                    [e dispatchThreadgroups:MTLSizeMake(hdr.nv * 2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                });
                                prof.op("GDN.gate_norm", uint64_t(M_p) * uint64_t(vd) * 8u, 0u, [&](id<MTLComputeCommandEncoder> e) {
                                    [e setComputePipelineState:ps.gdn_gate_norm];
                                    [e setBuffer:rot_buf offset:0 atIndex:0]; [e setBuffer:z_buf offset:0 atIndex:1];
                                    [e setBuffer:ly.gdn_norm offset:0 atIndex:2]; [e setBuffer:attn_out offset:0 atIndex:3];
                                    [e setBytes:&gp length:sizeof(gp) atIndex:4];
                                    [e dispatchThreadgroups:MTLSizeMake(hdr.nv, M_p, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                });
                            } else {
                            Q35GdnParams gp{M_p, hdr.nk, hdr.nv, hdr.dk, hdr.dv, hdr.conv_k, hdr.eps, ly.cur_slot | (snap_mode << 16)};
                            prof.op("GDN.recurrent", uint64_t(hdr.nv) * hdr.dv * hdr.dk * 4u, 0u, [&](id<MTLComputeCommandEncoder> e) {
                                [e setComputePipelineState:ps.gdn_rec];
                                [e setBuffer:conv_out offset:0 atIndex:0]; [e setBuffer:z_buf offset:0 atIndex:1];
                                [e setBuffer:a_buf offset:0 atIndex:2]; [e setBuffer:b_buf offset:0 atIndex:3];
                                [e setBuffer:ly.A_log offset:0 atIndex:4]; [e setBuffer:ly.dt_bias offset:0 atIndex:5];
                                [e setBuffer:ly.gdn_norm offset:0 atIndex:6]; [e setBuffer:ly.ssm_pool offset:0 atIndex:7];
                                [e setBuffer:attn_out offset:0 atIndex:8]; [e setBytes:&gp length:sizeof(gp) atIndex:9];
                                [e setBytes:so length:sizeof(so) atIndex:10];
                                [e dispatchThreadgroups:MTLSizeMake(hdr.nv, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            });
                            }
                            prof.op("Fused.fwht_q", uint64_t(M_p) * vd * 3u, 0u, [&](id<MTLComputeCommandEncoder> e) {
                                enc_fused_fwht_q(e, ps, attn_out, ly.out_signs, xq_buf, sx_buf, gs_buf, M_p, vd, inv_sqrt_had);
                            });
                            pgemm("GDN.out_proj", xq_buf, sx_buf, ly.out_proj, proj_out);
                        } else {
                            pgemm("ATTN.qkv_proj", xq_buf, sx_buf, ly.qkv_proj, qkv_buf);
                            prof_attn(ly, M_p, pos_p);
                            prof.op("Fused.fwht_q", uint64_t(M_p) * (hdr.nh * hdr.hd) * 3u, 0u, [&](id<MTLComputeCommandEncoder> e) {
                                enc_fused_fwht_q(e, ps, attn_out, ly.o_signs, xq_buf, sx_buf, gs_buf, M_p, hdr.nh * hdr.hd, inv_sqrt_had);
                            });
                            pgemm("ATTN.o_proj", xq_buf, sx_buf, ly.o_proj, proj_out);
                        }
                        prof.op("Fused.norm_q", uint64_t(M_p) * D * 5u, 0u, [&](id<MTLComputeCommandEncoder> e) {
                            enc_fused_norm_q(e, ps, x_buf, proj_out, ly.post_norm, ly.gu_signs,
                                             xq_buf, sx_buf, gs_buf, norm_buf, M_p, D, 1u, hdr.eps, inv_sqrt_had);
                        });
                        pgemm("MLP.gu_proj", xq_buf, sx_buf, ly.gu_proj, gu_buf);
                        prof.op("Fused.swiglu_q", uint64_t(M_p) * Dff * 5u, 0u, [&](id<MTLComputeCommandEncoder> e) {
                            enc_fused_swiglu_q(e, ps, gu_buf, ly.down_signs, xq_buf, sx_buf, gs_buf, M_p, Dff, inv_sqrt_had);
                        });
                        pgemm("MLP.down_proj", xq_buf, sx_buf, ly.down_proj, proj_out);
                        continue;
                    }
                    prof.op("Norm.in", uint64_t(M_p) * D * 2u * 2u, 0u, [&](id<MTLComputeCommandEncoder> e) {
                        enc_norm(e, ps, x_buf, (i == 0) ? nil : proj_out, ly.in_norm, norm_buf, M_p, D, hdr.eps);
                    });
                    if (ly.is_linear) {
                        prof_fwht("FWHT.gdn_in", norm_buf, ly.gdn_signs, rot_buf, gs_buf, M_p, D, hdr.had_block, 0u);
                        if (M_p >= 1u && M_p <= 3u) {
                            const uint64_t b1 = wbytes(ly.in_qkv);
                            const uint64_t b2 = wbytes(ly.in_z);
                            prof.op("GDN.in_qkvz", b1 + b2, 2ull * M_p * uint64_t(ly.in_qkv.N + ly.in_z.N) * D, [&](id<MTLComputeCommandEncoder> e) {
                                enc_q2_pair(e, ps, rot_buf, gs_buf, xq_buf, sx_buf, ly.in_qkv, qkv_buf, ly.in_z, z_buf, M_p, false);
                            });
                        } else {
                            prof_q2("GDN.in_qkv", rot_buf, gs_buf, xq_buf, sx_buf, ly.in_qkv, qkv_buf, M_p);
                            prof_q2("GDN.in_z", rot_buf, gs_buf, xq_buf, sx_buf, ly.in_z, z_buf, M_p);
                        }
                        {
                            Q35LinearParams lp_ab{M_p, hdr.nv, D, 0};
                            const uint64_t ab_bytes = 2ull * uint64_t(hdr.nv) * D * 2u;
                            const uint64_t ab_fl = 4ull * M_p * hdr.nv * D;
                            const bool ab_mpp = (ps.f16_dense_ab != nil && ly.in_ab_pad != nil &&
                                                 M_p >= 32u && (M_p % 32u) == 0u);
                            const bool ab_b4 = (!ab_mpp && ps.dense_mv2_b4 != nil && (hdr.nv % 16u) == 0u);
                            prof.op("GDN.in_ab", ab_bytes, ab_fl, [&](id<MTLComputeCommandEncoder> e) {
                                [e setComputePipelineState: ab_mpp ? ps.f16_dense_ab : (ab_b4 ? ps.dense_mv2_b4 : ps.dense_mv2)];
                                [e setBuffer:norm_buf offset:0 atIndex:0];
                                if (ab_mpp) {
                                    [e setBuffer:ly.in_ab_pad offset:0 atIndex:1];
                                    [e setBuffer:a_buf offset:0 atIndex:2]; [e setBuffer:b_buf offset:0 atIndex:3];
                                    [e setBytes:&lp_ab length:sizeof(lp_ab) atIndex:4];
                                    [e dispatchThreadgroups:MTLSizeMake(2u, (M_p + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                } else {
                                    [e setBuffer:ly.in_a offset:0 atIndex:1]; [e setBuffer:ly.in_b offset:0 atIndex:2];
                                    [e setBuffer:a_buf offset:0 atIndex:3]; [e setBuffer:b_buf offset:0 atIndex:4];
                                    [e setBytes:&lp_ab length:sizeof(lp_ab) atIndex:5];
                                    [e dispatchThreadgroups:(ab_b4 ? MTLSizeMake((hdr.nv + 15u) / 16u, M_p, 2) : MTLSizeMake((hdr.nv + 3u) / 4u, M_p, 2)) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                }
                            });
                        }
                        uint32_t so[4] = {ly.cur_slot, ly.cur_slot, ly.cur_slot, ly.cur_slot};
                        if (snap_mode != 0u) {
                            uint32_t k = 1;
                            for (uint32_t sl = n_resident_slots; sl < n_gdn_slots && k < 4u; ++sl) if (sl != ly.cur_slot) so[k++] = sl;
                            for (uint32_t sl = 0; sl < n_resident_slots && k < 4u; ++sl) if (sl != ly.cur_slot) so[k++] = sl;
                            if (!saved_snaps) { std::memcpy(gdn_snap_slots, so, sizeof(so)); saved_snaps = true; }
                        }
                        uint32_t cp[4] = {M_p, conv_dim, snap_mode, ly.cur_slot};
                        const bool conv_par = (snap_mode == 0u && M_p >= 8u && ps.gdn_conv_par != nil);
                        prof.op("GDN.conv", uint64_t(M_p) * conv_dim * 6u, 0u, [&](id<MTLComputeCommandEncoder> e) {
                            [e setComputePipelineState:conv_par ? ps.gdn_conv_par : ps.gdn_conv];
                            [e setBuffer:qkv_buf offset:0 atIndex:0]; [e setBuffer:ly.conv_w offset:0 atIndex:1];
                            [e setBuffer:ly.conv_pool offset:0 atIndex:2]; [e setBuffer:conv_out offset:0 atIndex:3];
                            [e setBytes:cp length:sizeof(cp) atIndex:4]; [e setBytes:so length:sizeof(so) atIndex:5];
                            [e dispatchThreadgroups:MTLSizeMake((conv_dim + 255u) / 256u, conv_par ? (M_p + 3u) / 4u : 1u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        });
                        const bool rec_split_p = (snap_mode == 0u && M_p >= 32u && M_p <= gdn_split_cap &&
                            ps.gdn_rec_split != nil && ps.gdn_gate_norm != nil &&
                            uint64_t(M_p) * uint64_t(vd) * 4u <= uint64_t(rot_buf.length));
                        const uint32_t wy_mb_tok_p = gdn_wy_mb_ch * 32u;
                        const bool rec_wy_p = (rec_split_p && gdn_wy_ready && M_p >= 64u &&
                            gdn_wy_ws != nil && hdr.dk == 128u && hdr.dv == 128u);
                        if (rec_wy_p) {
                            struct Q35GdnWy32Params { uint32_t M, m_off, mb_len, n_ch, nk, nv, s_in, s_out; };
                            for (uint32_t mb0 = 0u; mb0 < M_p; mb0 += wy_mb_tok_p) {
                                const uint32_t mb_len = std::min<uint32_t>(wy_mb_tok_p, M_p - mb0);
                                const uint32_t n_ch = (mb_len + 31u) / 32u;
                                Q35GdnWy32Params wp{M_p, mb0, mb_len, n_ch, hdr.nk, hdr.nv, (mb0 == 0u) ? ly.cur_slot : so[0], so[0]};
                                prof.op("GDN.wy32_prep_qk", 0u, 0u, [&](id<MTLComputeCommandEncoder> e) {
                                    [e setComputePipelineState:ps.gdn_wy_prep_qk];
                                    [e setBuffer:conv_out offset:0 atIndex:0]; [e setBuffer:gdn_wy_ws offset:0 atIndex:1];
                                    [e setBytes:&wp length:sizeof(wp) atIndex:2];
                                    [e dispatchThreadgroups:MTLSizeMake(hdr.nk, n_ch, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                });
                                prof.op("GDN.wy32_wu", 0u, 0u, [&](id<MTLComputeCommandEncoder> e) {
                                    [e setComputePipelineState:ps.gdn_wy_wu];
                                    [e setBuffer:conv_out offset:0 atIndex:0]; [e setBuffer:a_buf offset:0 atIndex:1];
                                    [e setBuffer:b_buf offset:0 atIndex:2]; [e setBuffer:ly.A_log offset:0 atIndex:3];
                                    [e setBuffer:ly.dt_bias offset:0 atIndex:4]; [e setBuffer:gdn_wy_ws offset:0 atIndex:5];
                                    [e setBytes:&wp length:sizeof(wp) atIndex:6];
                                    [e dispatchThreadgroups:MTLSizeMake(hdr.nv, n_ch, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                });
                                prof.op("GDN.wy32_rec", 0u, 0u, [&](id<MTLComputeCommandEncoder> e) {
                                    [e setComputePipelineState:ps.gdn_wy_rec];
                                    [e setBuffer:gdn_wy_ws offset:0 atIndex:0]; [e setBuffer:rot_buf offset:0 atIndex:1];
                                    [e setBuffer:ly.ssm_pool offset:0 atIndex:2]; [e setBytes:&wp length:sizeof(wp) atIndex:3];
                                    [e dispatchThreadgroups:MTLSizeMake(hdr.nv * 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                });
                            }
                            Q35GdnParams gp{M_p, hdr.nk, hdr.nv, hdr.dk, hdr.dv, hdr.conv_k, hdr.eps, ly.cur_slot};
                            prof.op("GDN.gate_norm", uint64_t(M_p) * uint64_t(vd) * 8u, 0u, [&](id<MTLComputeCommandEncoder> e) {
                                [e setComputePipelineState:ps.gdn_gate_norm];
                                [e setBuffer:rot_buf offset:0 atIndex:0]; [e setBuffer:z_buf offset:0 atIndex:1];
                                [e setBuffer:ly.gdn_norm offset:0 atIndex:2]; [e setBuffer:attn_out offset:0 atIndex:3];
                                [e setBytes:&gp length:sizeof(gp) atIndex:4];
                                [e dispatchThreadgroups:MTLSizeMake(hdr.nv, M_p, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            });
                        } else if (rec_split_p) {
                            Q35GdnParams gp{M_p, hdr.nk, hdr.nv, hdr.dk, hdr.dv, hdr.conv_k, hdr.eps, ly.cur_slot};
                            prof.op("GDN.recurrent", uint64_t(hdr.nv) * hdr.dv * hdr.dk * 4u, 0u, [&](id<MTLComputeCommandEncoder> e) {
                                [e setComputePipelineState:ps.gdn_rec_split];
                                [e setBuffer:conv_out offset:0 atIndex:0]; [e setBuffer:a_buf offset:0 atIndex:1];
                                [e setBuffer:b_buf offset:0 atIndex:2]; [e setBuffer:ly.A_log offset:0 atIndex:3];
                                [e setBuffer:ly.dt_bias offset:0 atIndex:4]; [e setBuffer:rot_buf offset:0 atIndex:5];
                                [e setBuffer:ly.ssm_pool offset:0 atIndex:6]; [e setBytes:&gp length:sizeof(gp) atIndex:7];
                                [e setBytes:so length:sizeof(so) atIndex:8];
                                [e dispatchThreadgroups:MTLSizeMake(hdr.nv * 2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            });
                            prof.op("GDN.gate_norm", uint64_t(M_p) * uint64_t(vd) * 8u, 0u, [&](id<MTLComputeCommandEncoder> e) {
                                [e setComputePipelineState:ps.gdn_gate_norm];
                                [e setBuffer:rot_buf offset:0 atIndex:0]; [e setBuffer:z_buf offset:0 atIndex:1];
                                [e setBuffer:ly.gdn_norm offset:0 atIndex:2]; [e setBuffer:attn_out offset:0 atIndex:3];
                                [e setBytes:&gp length:sizeof(gp) atIndex:4];
                                [e dispatchThreadgroups:MTLSizeMake(hdr.nv, M_p, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            });
                        } else {
                        Q35GdnParams gp{M_p, hdr.nk, hdr.nv, hdr.dk, hdr.dv, hdr.conv_k, hdr.eps, ly.cur_slot | (snap_mode << 16)};
                        prof.op("GDN.recurrent", uint64_t(hdr.nv) * hdr.dv * hdr.dk * 4u, 0u, [&](id<MTLComputeCommandEncoder> e) {
                            [e setComputePipelineState:ps.gdn_rec];
                            [e setBuffer:conv_out offset:0 atIndex:0]; [e setBuffer:z_buf offset:0 atIndex:1];
                            [e setBuffer:a_buf offset:0 atIndex:2]; [e setBuffer:b_buf offset:0 atIndex:3];
                            [e setBuffer:ly.A_log offset:0 atIndex:4]; [e setBuffer:ly.dt_bias offset:0 atIndex:5];
                            [e setBuffer:ly.gdn_norm offset:0 atIndex:6]; [e setBuffer:ly.ssm_pool offset:0 atIndex:7];
                            [e setBuffer:attn_out offset:0 atIndex:8]; [e setBytes:&gp length:sizeof(gp) atIndex:9];
                            [e setBytes:so length:sizeof(so) atIndex:10];
                            [e dispatchThreadgroups:MTLSizeMake(hdr.nv, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        });
                        }
                        prof_fwht("FWHT.gdn_out", attn_out, ly.out_signs, rot_buf, gs_buf, M_p, vd, hdr.had_block, 0u);
                        prof_q2("GDN.out_proj", rot_buf, gs_buf, xq_buf, sx_buf, ly.out_proj, proj_out, M_p);
                    } else {
                        prof_fwht("FWHT.qkv", norm_buf, ly.qkv_signs, rot_buf, gs_buf, M_p, D, hdr.had_block, 0u);
                        prof_q2("ATTN.qkv_proj", rot_buf, gs_buf, xq_buf, sx_buf, ly.qkv_proj, qkv_buf, M_p);
                        prof_attn(ly, M_p, pos_p);
                        prof_fwht("FWHT.o", attn_out, ly.o_signs, rot_buf, gs_buf, M_p, hdr.nh * hdr.hd, hdr.had_block, 0u);
                        prof_q2("ATTN.o_proj", rot_buf, gs_buf, xq_buf, sx_buf, ly.o_proj, proj_out, M_p);
                    }
                    prof.op("Norm.post", uint64_t(M_p) * D * 2u * 3u, 0u, [&](id<MTLComputeCommandEncoder> e) {
                        enc_norm(e, ps, x_buf, proj_out, ly.post_norm, norm_buf, M_p, D, hdr.eps);
                    });
                    prof_fwht("FWHT.gu", norm_buf, ly.gu_signs, rot_buf, gs_buf, M_p, D, hdr.had_block, 0u);
                    prof_q2("MLP.gu_proj", rot_buf, gs_buf, xq_buf, sx_buf, ly.gu_proj, gu_buf, M_p);
                    prof.op("SwiGLU.FWHT.down", uint64_t(M_p) * Dff * 6u, 0u, [&](id<MTLComputeCommandEncoder> e) {
                        Q35FwhtParams fp{M_p, Dff, hdr.had_block, 0u, 1.0f / std::sqrt(float(hdr.had_block)), 0, 0, 0};
                        [e setComputePipelineState:ps.swiglu_fwht];
                        [e setBuffer:gu_buf offset:0 atIndex:0]; [e setBuffer:ly.down_signs offset:0 atIndex:1];
                        [e setBuffer:rot_buf offset:0 atIndex:2]; [e setBuffer:gs_buf offset:0 atIndex:3];
                        [e setBytes:&fp length:sizeof(fp) atIndex:4];
                        [e dispatchThreadgroups:MTLSizeMake(Dff / hdr.had_block, M_p, 1) threadsPerThreadgroup:MTLSizeMake(hdr.had_block >> 2, 1, 1)];
                    });
                    prof_q2("MLP.down_proj", rot_buf, gs_buf, xq_buf, sx_buf, ly.down_proj, proj_out, M_p);
                }
            };

            if (profile_kernels == "decode") {
                if (profile_pos > 0u) {
                    fill_toks(profile_pos);
                    double pre_ms = 0.0;
                    run_step(profile_pos, 0u, pre_ms, false);
                }
                static_cast<uint32_t*>(tok_buf.contents)[0] = 12345u % V;
                double ref_ms = 0.0;
                run_step(1u, profile_pos, ref_ms, false);
                static_cast<uint32_t*>(tok_buf.contents)[0] = 12345u % V;
                prof.clear();
                {
                    prof_embed(tok_buf, 0, x_buf, 1u);
                    prof_fwht("FWHT.embed", x_buf, emb_signs, x_buf, gs_buf, 1u, D, hdr.had_block, 1u);
                    prof_layers(1u, profile_pos, 0u);
                    Q35NormParams np{1u, D, hdr.eps, 0};
                    prof.op("Norm.final_fused", uint64_t(D) * 2u * 4u, 0u, [&](id<MTLComputeCommandEncoder> e) {
                        [e setComputePipelineState:ps.fused_add_rms];
                        [e setBuffer:x_buf offset:0 atIndex:0]; [e setBuffer:proj_out offset:0 atIndex:1];
                        [e setBuffer:final_norm offset:0 atIndex:2]; [e setBuffer:norm_buf offset:0 atIndex:3];
                        [e setBytes:&np length:sizeof(np) atIndex:4];
                        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    });
                    prof_fwht("FWHT.lm_head", norm_buf, lm_signs, rot_buf, gs_buf, 1u, D, hdr.had_block, 0u);
                    prof_lm_arg(rot_buf, out_tok, 0);
                    char lbl[128];
                    std::snprintf(lbl, sizeof(lbl), "decode M=1 pos=%u ref_single_cb=%.3fms kernel_sum=%.3fms gap=%.3fms",
                                  profile_pos, ref_ms, prof.total_ms, ref_ms - prof.total_ms);
                    prof.print(lbl);
                }
                return 0;
            }
            if (profile_kernels == "verify") {
                if (profile_pos > 0u) {
                    fill_toks(profile_pos);
                    double pre_ms = 0.0;
                    run_step(profile_pos, 0u, pre_ms, false);
                }
                fill_toks(4u);
                for (uint32_t M_p = 2u; M_p <= 4u; ++M_p) {
                    double ref_ms = 0.0;
                    run_target_all(M_p, profile_pos, 1u, true, ref_ms);
                    fill_toks(4u);
                    prof.clear();
                    prof_embed(tok_buf, 0, x_buf, M_p);
                    prof_fwht("FWHT.embed", x_buf, emb_signs, x_buf, gs_buf, M_p, D, hdr.had_block, 1u);
                    prof_layers(M_p, profile_pos, 1u);
                    prof.op("Norm.final", uint64_t(M_p) * D * 2u * 3u, 0u, [&](id<MTLComputeCommandEncoder> e) {
                        enc_norm(e, ps, x_buf, proj_out, final_norm, norm_buf, M_p, D, hdr.eps);
                    });
                    prof_fwht("FWHT.lm_head", norm_buf, lm_signs, rot_buf, gs_buf, M_p, D, hdr.had_block, 0u);
                    uint32_t vp[2] = {V, D};
                    const uint32_t rpt = (M_p == 2u) ? 16u : 8u;
                    uint32_t ntgs = (V + rpt - 1u) / rpt;
                    if (lm_h.b243 && b243_r2_enabled() && (M_p == 2u || M_p == 3u) &&
                        ((M_p == 2u) ? ps.lm_arg_b243_m2_r2 : ps.lm_arg_b243_m3_r2) != nil)
                        ntgs = (V + 2u * rpt - 1u) / (2u * rpt);
                    prof.op("lm_head.mt_m" + std::to_string(M_p), wbytes(lm_h),
                        2ull * M_p * V * D, [&](id<MTLComputeCommandEncoder> e) {
                        if (lm_h.b243) {
                            id<MTLComputePipelineState> lmp = (M_p == 2u) ? ps.lm_arg_b243_m2
                                : (M_p == 3u) ? ps.lm_arg_b243_m3 : ps.lm_arg_b243_m4;
                            if (b243_r2_enabled() && (M_p == 2u || M_p == 3u)) {
                                id<MTLComputePipelineState> rp = (M_p == 2u) ? ps.lm_arg_b243_m2_r2 : ps.lm_arg_b243_m3_r2;
                                if (rp != nil) lmp = rp;
                            }
                            [e setComputePipelineState:lmp];
                            [e setBuffer:rot_buf offset:0 atIndex:0]; [e setBuffer:lm_h.wa offset:0 atIndex:1];
                            [e setBuffer:lm_h.wb offset:0 atIndex:2]; [e setBuffer:lm_h.s offset:0 atIndex:3];
                            [e setBuffer:tg_v offset:0 atIndex:4]; [e setBuffer:tg_i offset:0 atIndex:5];
                            [e setBuffer:gs_buf offset:0 atIndex:6]; [e setBytes:vp length:sizeof(vp) atIndex:7];
                            [e setBuffer:g_b243_lut offset:0 atIndex:8];
                        } else {
                            id<MTLComputePipelineState> lmp = (M_p == 2u) ? ps.lm2 : (M_p == 3u) ? ps.lm3 : ps.lm4;
                            [e setComputePipelineState:lmp];
                            [e setBuffer:rot_buf offset:0 atIndex:0]; [e setBuffer:lm_h.w offset:0 atIndex:1];
                            [e setBuffer:lm_h.s offset:0 atIndex:2]; [e setBuffer:tg_v offset:0 atIndex:3];
                            [e setBuffer:tg_i offset:0 atIndex:4]; [e setBuffer:gs_buf offset:0 atIndex:5];
                            [e setBytes:vp length:sizeof(vp) atIndex:6];
                        }
                        [e dispatchThreadgroups:MTLSizeMake(ntgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(rpt * 8u, 1, 1)];
                    });
                    prof.op("argmax_mt", uint64_t(ntgs) * 8u * M_p, 0u, [&](id<MTLComputeCommandEncoder> e) {
                        [e setComputePipelineState:ps.arg_red_mt];
                        [e setBuffer:tg_v offset:0 atIndex:0]; [e setBuffer:tg_i offset:0 atIndex:1];
                        [e setBuffer:out_tok offset:0 atIndex:2]; [e setBytes:&ntgs length:sizeof(ntgs) atIndex:3];
                        [e dispatchThreadgroups:MTLSizeMake(M_p, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    });
                    char lbl[128];
                    std::snprintf(lbl, sizeof(lbl), "verify M=%u pos=%u ref_single_cb=%.3fms kernel_sum=%.3fms gap=%.3fms",
                                  M_p, profile_pos, ref_ms, prof.total_ms, ref_ms - prof.total_ms);
                    prof.print(lbl);
                }
                return 0;
            }
            if (profile_kernels == "prefill") {
                const uint32_t M_p = uint32_t(prompt.size());
                std::memcpy(tok_buf.contents, prompt.data(), std::size_t(M_p) * 4u);
                double ref_ms = 0.0;
                run_step(M_p, 0u, ref_ms, false);
                std::memcpy(tok_buf.contents, prompt.data(), std::size_t(M_p) * 4u);
                prof.clear();
                const bool chunked = chunk_enabled_for(M_p);
                uint32_t last_len = M_p;
                double chunk_sum_before = 0.0;
                if (chunked) {
                    const uint32_t C = uint32_t(prefill_chunk);
                    for (uint32_t c0 = 0u; c0 < M_p; c0 += C) {
                        const uint32_t clen = std::min(C, M_p - c0);
                        last_len = clen;
                        chunk_sum_before = prof.total_ms;
                        prof_embed(tok_buf, NSUInteger(c0) * 4u, x_buf, clen);
                        prof_fwht("FWHT.embed", x_buf, emb_signs, x_buf, gs_buf, clen, D, hdr.had_block, 1u);
                        prof_layers(clen, c0, 0u);
                        std::fprintf(stderr, "PROF_CHUNK idx=%u c0=%u clen=%u sum_kernel_ms=%.3f\n",
                                     c0 / C, c0, clen, prof.total_ms - chunk_sum_before);
                    }
                } else {
                    prof_embed(tok_buf, 0, x_buf, M_p);
                    prof_fwht("FWHT.embed", x_buf, emb_signs, x_buf, gs_buf, M_p, D, hdr.had_block, 1u);
                    prof_layers(M_p, 0u, 0u);
                    std::fprintf(stderr, "PROF_CHUNK idx=0 c0=0 clen=%u sum_kernel_ms=%.3f\n", M_p, prof.total_ms);
                }
                const NSUInteger loff = NSUInteger(last_len - 1u) * D * 2u;
                Q35NormParams np{1u, D, hdr.eps, 0};
                prof.op("Tail.final_fused_norm", uint64_t(D) * 8u, 0u, [&](id<MTLComputeCommandEncoder> e) {
                    [e setComputePipelineState:ps.fused_add_rms];
                    [e setBuffer:x_buf offset:loff atIndex:0]; [e setBuffer:proj_out offset:loff atIndex:1];
                    [e setBuffer:final_norm offset:0 atIndex:2]; [e setBuffer:norm_buf offset:0 atIndex:3];
                    [e setBytes:&np length:sizeof(np) atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                });
                prof_fwht("Tail.fwht_lm_head", norm_buf, lm_signs, rot_buf, gs_buf, 1u, D, hdr.had_block, 0u);
                prof_lm_arg(rot_buf, out_tok, 0);
                char lbl[160];
                std::snprintf(lbl, sizeof(lbl), "prefill M=%u chunk=%d ref_single_cb=%.3fms kernel_sum=%.3fms gap=%.3fms",
                              M_p, chunk_enabled_for(M_p) ? prefill_chunk : 0, ref_ms, prof.total_ms, ref_ms - prof.total_ms);
                prof.print(lbl);
                return 0;
            }
            throw std::runtime_error("Unknown --profile-kernels mode: " + profile_kernels + " (use decode|verify|prefill)");
        }

        // ===================================================================
        // W6-T2: hybrid multi-slot batched decode harness (--batch-spec <file>)
        //   active decoding slots == 1 -> solo path (base M=1, or Adaptive MTP if --mtp)
        //   active decoding slots 2..4 -> one batched M=B decode step: each row is an
        //     independent sequence with its own slot_id/pos/KV slice/GDN state, weights
        //     read once per step (reuses M=2..4 GEMV/pair/lm_head kernels).
        // ===================================================================
        if (!batch_specs.empty()) {
            const uint32_t eos = hdr.eos_token_id;
            tme::HybridScheduler sched(n_resident_slots, std::min<uint32_t>(16u, n_resident_slots),
                                       uint32_t(std::max(0, prefill_chunk)), eos, true, chunk_align);
            for (const auto& sp : batch_specs) sched.add_spec(sp);
            for (auto& ly : layers) if (ly.is_linear) ly.cur_slot = 0u;

            auto set_gdn_slot = [&](uint32_t slot) {
                for (auto& ly : layers) if (ly.is_linear) ly.cur_slot = slot;
            };

            auto run_solo_tok = [&](uint32_t slot, uint32_t in_tok, uint32_t p_pos, double& ms) -> uint32_t {
                set_gdn_slot(slot);
                std::memcpy(tok_buf.contents, &in_tok, 4);
                uint32_t tk = 0u;
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                    enc_embed(e, tok_buf, 0, 1u);
                    enc_fwht(e, ps, x_buf, emb_signs, x_buf, gs_buf, 1u, D, hdr.had_block, 1u);
                    enc_layers(e, 1u, p_pos, 0, 0u, nullptr, nullptr, int64_t(NSUInteger(slot) * kv_slice_bytes));
                    Q35NormParams np{1u, D, hdr.eps, 0};
                    [e setComputePipelineState:ps.fused_add_rms];
                    [e setBuffer:x_buf offset:0 atIndex:0]; [e setBuffer:proj_out offset:0 atIndex:1];
                    [e setBuffer:final_norm offset:0 atIndex:2]; [e setBuffer:norm_buf offset:0 atIndex:3];
                    [e setBytes:&np length:sizeof(np) atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    enc_fwht(e, ps, norm_buf, lm_signs, rot_buf, gs_buf, 1u, D, hdr.had_block, 0u);
                    enc_lm_arg_m1(e, rot_buf, gs_buf, out_tok, 0);
                    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
                    tk = static_cast<const uint32_t*>(out_tok.contents)[0];
                }
                return tk;
            };
            auto run_solo_base = [&](int state_idx, double& ms) -> uint32_t {
                const auto& st = sched.state(state_idx);
                return run_solo_tok(st.slot_id, st.gen.back(), st.pos, ms);
            };

            // W7-T3: per-resident-slot MTP draft state + GDN rollback slot pointers used
            // by the batched K=1 speculative path (--batch-mtp). Allocated only when
            // --batch-mtp is enabled so default paths stay byte-identical.
            struct HMtpSlot { id<MTLBuffer> k = nil, v = nil, seed_h = nil; uint32_t pos = 0, token = 0; float margin = 0.0f; bool has_seed = false; };
            std::vector<HMtpSlot> hmtp;
            std::vector<uint32_t> gdn_cur, gdn_alt;
            if (batch_mtp && mtp.loaded) {
                hmtp.resize(n_resident_slots);
                const std::size_t mkv = std::size_t(max_seq) * mtp.nkv * mtp.hd * 2u;
                for (uint32_t s = 0u; s < n_resident_slots; ++s) {
                    hmtp[s].k = mk(mkv); hmtp[s].v = mk(mkv); hmtp[s].seed_h = mk(std::size_t(D) * 2u);
                }
                gdn_cur.resize(n_resident_slots); gdn_alt.resize(n_resident_slots);
                for (uint32_t s = 0u; s < n_resident_slots; ++s) {
                    gdn_cur[s] = s;
                    gdn_alt[s] = gdn_alt_base + s;
                }
            }
            auto hmtp_bind = [&](uint32_t s) {
                auto& ms = hmtp[s];
                mtp.k_cache = ms.k; mtp.v_cache = ms.v; mtp.seed_hidden = ms.seed_h;
                mtp.mtp_pos = ms.pos; mtp.seed_token = ms.token;
                mtp.seed_margin = ms.margin; mtp.has_seed = ms.has_seed;
            };
            auto hmtp_save = [&](uint32_t s) {
                auto& ms = hmtp[s];
                ms.pos = mtp.mtp_pos; ms.token = mtp.seed_token;
                ms.margin = mtp.seed_margin; ms.has_seed = mtp.has_seed;
            };
            auto export_gdn_slot = [&](uint32_t s) {
                const uint32_t cur = gdn_cur[s];
                if (cur != s) {
                    const std::size_t conv_slice = std::size_t(3u) * conv_dim * 2u;
                    const std::size_t ssm_slice = std::size_t(hdr.nv) * hdr.dv * hdr.dk * 4u;
                    for (auto& ly : layers) {
                        if (!ly.is_linear) continue;
                        std::memcpy(static_cast<char*>(ly.conv_pool.contents) + std::size_t(s) * conv_slice,
                                    static_cast<const char*>(ly.conv_pool.contents) + std::size_t(cur) * conv_slice,
                                    conv_slice);
                        std::memcpy(static_cast<char*>(ly.ssm_pool.contents) + std::size_t(s) * ssm_slice,
                                    static_cast<const char*>(ly.ssm_pool.contents) + std::size_t(cur) * ssm_slice,
                                    ssm_slice);
                    }
                }
                gdn_cur[s] = s;
                gdn_alt[s] = gdn_alt_base + s;
            };

            auto run_batched_raw = [&](const uint32_t* slids, const uint32_t* poss,
                                       const uint32_t* in_toks, uint32_t B,
                                       std::vector<uint32_t>& outs, double& ms) {
                uint32_t* tb = static_cast<uint32_t*>(tok_buf.contents);
                for (uint32_t k = 0; k < B; ++k) tb[k] = in_toks[k];
                outs.assign(B, 0u);
                @autoreleasepool {
                    const bool conc = concurrent_gdn_enabled();
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> e = conc
                        ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                        : [cb computeCommandEncoder];
                    enc_embed(e, tok_buf, 0, B);
                    if (conc) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    enc_fwht(e, ps, x_buf, emb_signs, x_buf, gs_buf, B, D, hdr.had_block, 1u);
                    if (conc) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    enc_layers(e, B, 0u, 0, 0u, slids, poss, 0, nullptr, nullptr, conc);
                    enc_norm(e, ps, x_buf, proj_out, final_norm, norm_buf, B, D, hdr.eps);
                    if (conc) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    enc_lm_arg_mt(e, B, conc);
                    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
                    const uint32_t* ot = static_cast<const uint32_t*>(out_tok.contents);
                    for (uint32_t k = 0; k < B; ++k) outs[k] = ot[k];
                }
            };
            auto run_batched_step = [&](const std::vector<int>& idxs, std::vector<uint32_t>& outs, double& ms) {
                const uint32_t B = uint32_t(idxs.size());
                uint32_t slids[16] = {0}, poss[16] = {0}, intoks[16] = {0};
                for (uint32_t k = 0; k < B; ++k) {
                    const auto& st = sched.state(idxs[k]);
                    intoks[k] = st.gen.back();
                    slids[k] = st.slot_id;
                    poss[k] = st.pos;
                }
                run_batched_raw(slids, poss, intoks, B, outs, ms);
            };

            // Solo/batched transitions: solo slot's KV slice lives in solo_slot; MTP
            // rollback may move its GDN state into a scratch snapshot slot, which is copied
            // back into the resident slot before returning to batched decode.
            bool solo_prev = false, solo_prev_mtp = false, mtp_ready = false;
            uint32_t solo_prev_slot = 0u;
            int mtp_state_idx = -1;
            auto leave_solo = [&]() {
                if (!solo_prev) return;
                if (solo_prev_mtp) {
                    const uint32_t cur = layers.empty() ? 0u : layers[0].cur_slot;
                    if (cur != solo_prev_slot) {
                        const std::size_t conv_slice = std::size_t(3u) * conv_dim * 2u;
                        const std::size_t ssm_slice = std::size_t(hdr.nv) * hdr.dv * hdr.dk * 4u;
                        for (auto& ly : layers) {
                            if (!ly.is_linear) continue;
                            std::memcpy(static_cast<char*>(ly.conv_pool.contents) + std::size_t(solo_prev_slot) * conv_slice,
                                        static_cast<const char*>(ly.conv_pool.contents) + std::size_t(cur) * conv_slice,
                                        conv_slice);
                            std::memcpy(static_cast<char*>(ly.ssm_pool.contents) + std::size_t(solo_prev_slot) * ssm_slice,
                                        static_cast<const char*>(ly.ssm_pool.contents) + std::size_t(cur) * ssm_slice,
                                        ssm_slice);
                            ly.cur_slot = solo_prev_slot;
                        }
                    }
                    if (batch_mtp && mtp.loaded) {
                        // Keep the per-slot MTP draft state across solo<->batch transitions.
                        hmtp_save(solo_prev_slot);
                        gdn_cur[solo_prev_slot] = solo_prev_slot;
                        gdn_alt[solo_prev_slot] = gdn_alt_base + solo_prev_slot;
                    } else {
                        mtp_ready = false; mtp_state_idx = -1;
                        mtp.mtp_pos = 0u; mtp.has_seed = false; mtp.seed_token = 0u; mtp.seed_margin = 0.0f;
                    }
                }
                solo_prev = false;
            };
            auto enter_solo = [&](int idx) {
                const uint32_t slot = sched.state(idx).slot_id;
                const bool was_solo = solo_prev;
                solo_slot = slot;
                solo_prev = true; solo_prev_slot = slot;
                if (!mtp.loaded) {
                    set_gdn_slot(slot);
                    solo_prev_mtp = false;
                    return;
                }
                if (batch_mtp) {
                    // Continuing the same solo MTP stream: keep the live GDN cur_slot (solo
                    // MTP rollback may have moved state into a solo scratch slot) and the
                    // bound MTP buffers/scalars. Only on a fresh solo entry export the
                    // slot's GDN state to the resident slot and bind its MTP state.
                    const bool continuing = was_solo && solo_prev_mtp && mtp_state_idx == idx;
                    if (!continuing) {
                        export_gdn_slot(slot);
                        set_gdn_slot(slot);
                        hmtp_bind(slot);
                        mtp_ready = mtp.has_seed;
                        mtp_state_idx = idx;
                    }
                    solo_prev_mtp = true;
                    return;
                }
                // Continuing a solo MTP stream: keep the current GDN slot pointer (MTP
                // rollback may have moved state into a scratch snapshot slot).
                const bool continuing = solo_prev_mtp && mtp_ready && mtp_state_idx == idx;
                if (!continuing) {
                    set_gdn_slot(slot);
                    mtp.mtp_pos = 0u; mtp.has_seed = false; mtp.seed_token = 0u; mtp.seed_margin = 0.0f;
                    mtp_ready = false; mtp_state_idx = idx;
                }
                solo_prev_mtp = true;
            };
            // W7-T3: batched K=1 speculative step for B=2..4 active slots. Verify rows =
            // 2*B (each slot's 2 consecutive positions), then one batched MTP catch-up +
            // next-draft pass across all slots. Heterogeneous accept/reject per slot swaps
            // only that slot's GDN cur/alt pointers; KV rows for a rejected draft at
            // pos+1 are simply overwritten by the next round.
            double bmtp_verify_ms = 0.0, bmtp_draft_ms = 0.0;
            uint64_t bmtp_batched_rounds = 0, bmtp_mixed_rounds = 0;
            auto run_batched_mtp_step = [&](const std::vector<int>& idxs, double& ms,
                                            std::vector<std::vector<uint32_t>>& emitted,
                                            std::vector<uint32_t>& accs) {
                const uint32_t B = uint32_t(idxs.size());
                uint32_t row_slots[16] = {0}, row_pos[16] = {0}, pair_alt[8] = {0}, row_toks[16] = {0};
                uint32_t row_gdn[16] = {0};
                uint32_t drafts[8] = {0}, sids[8] = {0};
                for (uint32_t b = 0u; b < B; ++b) {
                    const auto& st = sched.state(idxs[b]);
                    const uint32_t s = st.slot_id;
                    sids[b] = s;
                    drafts[b] = hmtp[s].token;
                    row_slots[2u * b] = s; row_slots[2u * b + 1u] = s;
                    row_pos[2u * b] = st.pos; row_pos[2u * b + 1u] = st.pos + 1u;
                    row_gdn[2u * b] = gdn_cur[s]; row_gdn[2u * b + 1u] = gdn_cur[s];
                    pair_alt[b] = gdn_alt[s];
                    row_toks[2u * b] = st.gen.back(); row_toks[2u * b + 1u] = drafts[b];
                }
                std::vector<uint32_t> y;
                double vms = 0.0;
                run_batched_pairs(row_slots, row_pos, pair_alt, row_toks, B, y, vms, row_gdn);
                ms += vms; bmtp_verify_ms += vms;
                emitted.assign(B, {});
                accs.assign(B, 0u);
                std::vector<id<MTLBuffer>> rk, rv, seedh(B);
                std::vector<uint32_t> rpos;
                std::vector<int> lastrow(B, -1);
                rk.reserve(2u * B); rv.reserve(2u * B); rpos.reserve(2u * B);
                uint32_t* mt = static_cast<uint32_t*>(mtp.tok_buf.contents);
                char* mh = static_cast<char*>(mtp.h_in_buf.contents);
                const char* vh = static_cast<const char*>(norm_buf.contents);
                uint32_t R = 0u;
                for (uint32_t b = 0u; b < B; ++b) {
                    const uint32_t s = sids[b];
                    const bool acc = (y[2u * b] == drafts[b]);
                    accs[b] = acc ? 1u : 0u;
                    if (acc) {
                        emitted[b] = {drafts[b], y[2u * b + 1u]};
                    } else {
                        emitted[b] = {y[2u * b]};
                        std::swap(gdn_cur[s], gdn_alt[s]);
                    }
                    const uint32_t nb = acc ? 2u : 1u;
                    for (uint32_t j = 0u; j < nb; ++j) {
                        const uint32_t tk = acc ? (j == 0u ? drafts[b] : y[2u * b + 1u]) : y[2u * b];
                        const uint32_t hid = acc ? (2u * b + j) : (2u * b);
                        mt[R] = tk;
                        std::memcpy(mh + std::size_t(R) * D * 2u,
                                    vh + std::size_t(hid) * D * 2u, std::size_t(D) * 2u);
                        rk.push_back(hmtp[s].k); rv.push_back(hmtp[s].v);
                        rpos.push_back(hmtp[s].pos + j);
                        if (j + 1u == nb) lastrow[b] = int(R);
                        ++R;
                    }
                    seedh[b] = hmtp[s].seed_h;
                }
                std::vector<uint32_t> nd;
                double mms = 0.0;
                run_mtp_batched(R, B, rk, rv, rpos, lastrow, seedh, nd, mms);
                ms += mms; bmtp_draft_ms += mms;
                ++bmtp_batched_rounds;
                {
                    bool any_acc = false, any_rej = false;
                    for (uint32_t b = 0u; b < B; ++b) { if (accs[b]) any_acc = true; else any_rej = true; }
                    if (any_acc && any_rej) ++bmtp_mixed_rounds;
                }
                for (uint32_t b = 0u; b < B; ++b) {
                    const uint32_t s = sids[b];
                    hmtp[s].pos += accs[b] ? 2u : 1u;
                    hmtp[s].token = nd[b];
                    hmtp[s].margin = 0.0f;
                    hmtp[s].has_seed = true;
                }
            };
            auto mtp_solo_step = [&](int idx, double& ms) {
                const uint32_t slot = sched.state(idx).slot_id;
                const uint32_t pos = sched.state(idx).pos;
                if (!mtp_ready) {
                    double bms = 0.0;
                    const uint32_t tk = run_solo_base(idx, bms);
                    sched.finish_decode({idx}, {tk}, bms);
                    ms += bms;
                    if (sched.state(idx).done) return;
                    // Seed the MTP head from the current hidden at local row 0.
                    std::memcpy(mtp.tok_buf.contents, &tk, 4);
                    std::memcpy(mtp.h_in_buf.contents, norm_buf.contents, std::size_t(D) * 2u);
                    mtp.mtp_pos = 0u;
                    double sms = 0.0;
                    run_mtp(1u, sms);
                    ms += sms;
                    mtp_ready = true;
                    return;
                }
                const uint32_t cur_k = adaptive_k ? adapt_cur_k(mtp.seed_margin, pos) : draft_k;
                if (cur_k == 0u || pos + cur_k + 1u > max_seq || mtp.mtp_pos + cur_k + 1u > max_seq) {
                    mtp_ready = false;
                    mtp.mtp_pos = 0u; mtp.has_seed = false;
                    double bms = 0.0;
                    const uint32_t tk = run_solo_base(idx, bms);
                    sched.finish_decode({idx}, {tk}, bms);
                    ms += bms;
                    return;
                }
                uint32_t drafts[3] = {mtp.seed_token, 0u, 0u};
                mtp.round_appended = 0;
                double rgpu = 0.0;
                for (uint32_t j = 1u; j < cur_k; ++j) {
                    std::memcpy(mtp.tok_buf.contents, &drafts[j - 1u], 4);
                    const void* hsrc = (j == 1u) ? mtp.seed_hidden.contents : mtp.out_buf.contents;
                    std::memcpy(mtp.h_in_buf.contents, hsrc, std::size_t(D) * 2u);
                    drafts[j] = run_mtp(1u, rgpu);
                    ++mtp.round_appended;
                }
                const uint32_t Mv = cur_k + 1u;
                uint32_t* tb = static_cast<uint32_t*>(tok_buf.contents);
                tb[0] = sched.state(idx).gen.back();
                for (uint32_t j = 0u; j < cur_k; ++j) tb[j + 1u] = drafts[j];
                run_target_all(Mv, pos, 1u, true, rgpu);
                const uint32_t* y = static_cast<const uint32_t*>(out_tok.contents);
                uint32_t accepted = 0u;
                while (accepted < cur_k && y[accepted] == drafts[accepted]) ++accepted;
                const uint32_t newslot = gdn_snap_slots[accepted];
                set_gdn_slot(newslot);
                std::vector<uint32_t> emitted;
                emitted.reserve(3);
                for (uint32_t j = 0u; j < accepted; ++j) emitted.push_back(drafts[j]);
                emitted.push_back(y[accepted]);
                sched.finish_solo_round(idx, emitted, accepted + 1u, rgpu);
                ms += rgpu;
                if (sched.state(idx).done) return;
                const uint32_t keep = std::min(accepted, mtp.round_appended);
                mtp.mtp_pos -= (mtp.round_appended - keep);
                uint32_t n_up = 0u;
                uint32_t* mt = static_cast<uint32_t*>(mtp.tok_buf.contents);
                char* mh = static_cast<char*>(mtp.h_in_buf.contents);
                const char* vh = static_cast<const char*>(norm_buf.contents);
                for (uint32_t j = keep; j < accepted; ++j) {
                    mt[n_up] = drafts[j];
                    std::memcpy(mh + std::size_t(n_up) * D * 2u, vh + std::size_t(j) * D * 2u, std::size_t(D) * 2u);
                    ++n_up;
                }
                mt[n_up] = y[accepted];
                std::memcpy(mh + std::size_t(n_up) * D * 2u, vh + std::size_t(accepted) * D * 2u, std::size_t(D) * 2u);
                ++n_up;
                run_mtp(n_up, rgpu);
                ms += rgpu;
            };

            // W7-T3: keep per-slot MTP state in sync across plain M=B batched steps
            // (speculation gated off by position threshold or missing seed): 1 catch-up row
            // (emitted token + target hidden row b) per slot.
            auto run_mtp_catchup_harness = [&](const std::vector<int>& idxs,
                                               const std::vector<uint32_t>& toks, double& ms) {
                const uint32_t B = uint32_t(idxs.size());
                std::vector<id<MTLBuffer>> rk, rv, seedh(B);
                std::vector<uint32_t> rpos;
                std::vector<int> lastrow(B, -1);
                uint32_t* mt = static_cast<uint32_t*>(mtp.tok_buf.contents);
                char* mh = static_cast<char*>(mtp.h_in_buf.contents);
                const char* vh = static_cast<const char*>(norm_buf.contents);
                for (uint32_t b = 0u; b < B; ++b) {
                    const uint32_t s = sched.state(idxs[b]).slot_id;
                    mt[b] = toks[b];
                    std::memcpy(mh + std::size_t(b) * D * 2u, vh + std::size_t(b) * D * 2u,
                                std::size_t(D) * 2u);
                    rk.push_back(hmtp[s].k); rv.push_back(hmtp[s].v);
                    rpos.push_back(hmtp[s].pos);
                    lastrow[b] = int(b);
                    seedh[b] = hmtp[s].seed_h;
                }
                std::vector<uint32_t> nd;
                run_mtp_batched(B, B, rk, rv, rpos, lastrow, seedh, nd, ms);
                for (uint32_t b = 0u; b < B; ++b) {
                    const uint32_t s = sched.state(idxs[b]).slot_id;
                    hmtp[s].pos += 1u;
                    hmtp[s].token = nd[b];
                    hmtp[s].margin = 0.0f;
                    hmtp[s].has_seed = true;
                }
            };

            // In-process repeated decode-step microbenchmark (--batch-bench-steps R):
            // prefills the first NS specs once, then runs R rounds of sequential solo
            // steps (== B=1 / sequential 4-client per-token rate) and batched M=B steps
            // (B=2..NS) on the same resident slots, reporting average CB GPU step time.
            if (batch_bench_steps > 0) {
                const uint32_t NS = std::min<uint32_t>(16u, uint32_t(batch_specs.size()));
                std::vector<std::vector<uint32_t>> prompt(NS);
                std::vector<uint32_t> poss(NS, 0u), cur_tok(NS, 0u);
                for (uint32_t i = 0; i < NS; ++i) {
                    prompt[i] = batch_specs[i].prompt;
                    const uint32_t slot = i, len = uint32_t(prompt[i].size());
                    const bool ch = prefill_chunk > 0 && (uint32_t(prefill_chunk) % 256u == 0u) &&
                                    len > uint32_t(prefill_chunk) && (len % chunk_align == 0u);
                    const uint32_t step_len = ch ? uint32_t(prefill_chunk) : len;
                    uint32_t out = 0u;
                    for (uint32_t c0 = 0u; c0 < len; c0 += step_len) {
                        const uint32_t cl = std::min(step_len, len - c0);
                        set_gdn_slot(slot);
                        std::memcpy(tok_buf.contents, prompt[i].data() + c0, std::size_t(cl) * 4u);
                        @autoreleasepool {
                            id<MTLCommandBuffer> cb = [q commandBuffer];
                            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                            enc_embed(e, tok_buf, 0, cl);
                            enc_fwht(e, ps, x_buf, emb_signs, x_buf, gs_buf, cl, D, hdr.had_block, 1u);
                            enc_layers(e, cl, c0, 0, 0u, nullptr, nullptr, int64_t(NSUInteger(slot) * kv_slice_bytes));
                            if (c0 + cl >= len) {
                                enc_norm(e, ps, x_buf, proj_out, final_norm, norm_buf, cl, D, hdr.eps);
                                const NSUInteger loff = NSUInteger(cl - 1u) * D * 2u;
                                Q35FwhtParams fp{1u, D, hdr.had_block, 0u, 1.0f / std::sqrt(float(hdr.had_block)), 0, 0, 0};
                                [e setComputePipelineState:ps.fwht];
                                [e setBuffer:norm_buf offset:loff atIndex:0]; [e setBuffer:lm_signs offset:0 atIndex:1];
                                [e setBuffer:rot_buf offset:0 atIndex:2]; [e setBuffer:gs_buf offset:0 atIndex:3];
                                [e setBytes:&fp length:sizeof(fp) atIndex:4];
                                [e dispatchThreadgroups:MTLSizeMake(D / hdr.had_block, 1, 1) threadsPerThreadgroup:MTLSizeMake(hdr.had_block >> 2, 1, 1)];
                                enc_lm_arg_m1(e, rot_buf, gs_buf, out_tok, 0);
                            }
                            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                            if (c0 + cl >= len) out = static_cast<const uint32_t*>(out_tok.contents)[0];
                        }
                    }
                    cur_tok[i] = out;
                    poss[i] = len;
                }
                double gpu_ms[17] = {0};
                long cnt_steps[17] = {0};
                std::vector<uint32_t> outs;
                for (int r = 0; r < batch_bench_steps; ++r) {
                    for (uint32_t i = 0; i < NS; ++i) {
                        double ms = 0.0;
                        const uint32_t tk = run_solo_tok(i, cur_tok[i], poss[i], ms);
                        cur_tok[i] = tk; poss[i] += 1u;
                        gpu_ms[1] += ms; ++cnt_steps[1];
                    }
                    for (uint32_t B = 2u; B <= NS; ++B) {
                        uint32_t slids[16] = {0}, pv[16] = {0}, it[16] = {0};
                        for (uint32_t k = 0u; k < B; ++k) { slids[k] = k; pv[k] = poss[k]; it[k] = cur_tok[k]; }
                        double ms = 0.0;
                        run_batched_raw(slids, pv, it, B, outs, ms);
                        for (uint32_t k = 0; k < B; ++k) { cur_tok[k] = outs[k]; poss[k] += 1u; }
                        gpu_ms[B] += ms; ++cnt_steps[B];
                    }
                }
                for (uint32_t B = 1u; B <= NS; ++B) {
                    const double avg_step = gpu_ms[B] / double(cnt_steps[B]);
                    const double agg = 1000.0 * double(B) / avg_step;
                    std::printf("STEPBENCH B=%u steps=%ld step_ms=%.2f agg_gpu_tok_s=%.2f per_slot_gpu_tok_s=%.2f\n",
                                B, cnt_steps[B], avg_step, agg, agg / double(B));
                }
                std::fflush(stdout);
                return 0;
            }

            const auto tw0 = std::chrono::steady_clock::now();
            double decode_gpu_ms = 0.0, prefill_gpu_ms = 0.0, decode_wall_ms = 0.0, prefill_wall_ms = 0.0;
            int batched_steps = 0, solo_steps = 0, prefill_chunks = 0, max_b_seen = 0;
            std::vector<bool> slot_dirty(n_resident_slots, false);
            while (!sched.all_done()) {
                tme::BatchStepPlan plan = sched.next_plan();
                if (plan.kind == tme::BatchStepKind::NONE) break;
                if (plan.kind == tme::BatchStepKind::PREFILL) {
                    leave_solo();
                    const auto& st = sched.state(plan.prefill_state);
                    const uint32_t slot = st.slot_id;
                    // A resident slot reused by a new sequence must start from zero GDN
                    // conv+SSM state (KV rows are overwritten causally; stale rows never read).
                    if (plan.is_first && slot_dirty[slot]) {
                        const std::size_t conv_slice = std::size_t(3u) * conv_dim * 2u;
                        const std::size_t ssm_slice = std::size_t(hdr.nv) * hdr.dv * hdr.dk * 4u;
                        for (auto& ly : layers) {
                            if (!ly.is_linear) continue;
                            std::memset(static_cast<char*>(ly.conv_pool.contents) + std::size_t(slot) * conv_slice, 0, conv_slice);
                            std::memset(static_cast<char*>(ly.ssm_pool.contents) + std::size_t(slot) * ssm_slice, 0, ssm_slice);
                        }
                    }
                    if (plan.is_first) slot_dirty[slot] = true;
                    const bool harness_mtp_pf = batch_mtp && mtp.loaded;
                    if (harness_mtp_pf && plan.is_first) {
                        // Fresh sequence: reset the slot's persistent MTP draft state and
                        // GDN rollback pointers (KV rows are rewritten sequentially).
                        hmtp[slot].pos = 0u; hmtp[slot].token = 0u; hmtp[slot].margin = 0.0f; hmtp[slot].has_seed = false;
                        gdn_cur[slot] = slot; gdn_alt[slot] = gdn_alt_base + slot;
                    }
                    std::memcpy(tok_buf.contents, st.prompt.data() + plan.tok_off, std::size_t(plan.len) * 4u);
                    set_gdn_slot(slot);
                    uint32_t out = 0u;
                    double ms = 0.0;
                    const auto w0 = std::chrono::steady_clock::now();
                    @autoreleasepool {
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                        enc_embed(e, tok_buf, 0, plan.len);
                        enc_fwht(e, ps, x_buf, emb_signs, x_buf, gs_buf, plan.len, D, hdr.had_block, 1u);
                        enc_layers(e, plan.len, plan.pos0, 0, 0u, nullptr, nullptr,
                                   int64_t(NSUInteger(slot) * kv_slice_bytes));
                        if (harness_mtp_pf) {
                            // Keep final-norm hidden rows for this chunk so the MTP draft head
                            // can prefill incrementally (row per prompt token).
                            enc_norm(e, ps, x_buf, proj_out, final_norm, norm_buf, plan.len, D, hdr.eps);
                        }
                        if (plan.is_last) {
                            if (!harness_mtp_pf)
                                enc_norm(e, ps, x_buf, proj_out, final_norm, norm_buf, plan.len, D, hdr.eps);
                            const NSUInteger loff = NSUInteger(plan.len - 1u) * D * 2u;
                            Q35FwhtParams fp{1u, D, hdr.had_block, 0u, 1.0f / std::sqrt(float(hdr.had_block)), 0, 0, 0};
                            [e setComputePipelineState:ps.fwht];
                            [e setBuffer:norm_buf offset:loff atIndex:0]; [e setBuffer:lm_signs offset:0 atIndex:1];
                            [e setBuffer:rot_buf offset:0 atIndex:2]; [e setBuffer:gs_buf offset:0 atIndex:3];
                            [e setBytes:&fp length:sizeof(fp) atIndex:4];
                            [e dispatchThreadgroups:MTLSizeMake(D / hdr.had_block, 1, 1) threadsPerThreadgroup:MTLSizeMake(hdr.had_block >> 2, 1, 1)];
                            enc_lm_arg_m1(e, rot_buf, gs_buf, out_tok, 0);
                        }
                        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
                        if (plan.is_last) out = static_cast<const uint32_t*>(out_tok.contents)[0];
                    }
                    if (harness_mtp_pf) {
                        // Incremental MTP draft-head prefill over this chunk's rows: row i is
                        // (next prompt token / bonus token on the final row, target hidden).
                        hmtp_bind(slot);
                        uint32_t* mt = static_cast<uint32_t*>(mtp.tok_buf.contents);
                        const uint32_t Pfull = uint32_t(st.prompt.size());
                        for (uint32_t i = 0u; i < plan.len; ++i) {
                            const uint32_t g = plan.tok_off + i;
                            mt[i] = (g + 1u < Pfull) ? st.prompt[g + 1u] : out;
                        }
                        std::memcpy(mtp.h_in_buf.contents, norm_buf.contents,
                                    std::size_t(plan.len) * D * 2u);
                        double sms = 0.0;
                        run_mtp(plan.len, sms);
                        hmtp_save(slot);
                        ms += sms;
                    }
                    const double pwall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count();
                    sched.finish_prefill_chunk(plan.prefill_state, plan.len, plan.is_last, out, ms);
                    prefill_gpu_ms += ms; prefill_wall_ms += pwall;
                    ++prefill_chunks;
                } else if (plan.kind == tme::BatchStepKind::SOLO) {
                    const int idx = plan.decode_states[0];
                    enter_solo(idx);
                    double ms = 0.0;
                    const auto w0 = std::chrono::steady_clock::now();
                    if (mtp.loaded) {
                        mtp_solo_step(idx, ms);
                        if (batch_mtp) hmtp_save(sched.state(idx).slot_id);
                    } else {
                        double bms = 0.0;
                        const uint32_t tk = run_solo_base(idx, bms);
                        sched.finish_decode({idx}, {tk}, bms);
                        ms = bms;
                    }
                    decode_wall_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count();
                    decode_gpu_ms += ms;
                    ++solo_steps;
                } else {
                    leave_solo();
                    const auto w0 = std::chrono::steady_clock::now();
                    bool use_spec = false;
                    if (batch_mtp && mtp.loaded && plan.decode_states.size() >= 2u) {
                        use_spec = true;
                        uint32_t min_pos = UINT32_MAX;
                        for (int si : plan.decode_states) {
                            const uint32_t s = sched.state(si).slot_id;
                            if (!hmtp[s].has_seed) { use_spec = false; break; }
                            min_pos = std::min<uint32_t>(min_pos, sched.state(si).pos);
                        }
                        if (use_spec && !batch_mtp_allowed(uint32_t(plan.decode_states.size()), min_pos))
                            use_spec = false;
                    }
                    if (use_spec) {
                        double ms = 0.0;
                        std::vector<std::vector<uint32_t>> emitted;
                        std::vector<uint32_t> accs;
                        run_batched_mtp_step(plan.decode_states, ms, emitted, accs);
                        decode_wall_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count();
                        sched.finish_spec_step(plan.decode_states, emitted, accs, ms);
                        decode_gpu_ms += ms;
                        ++batched_steps;
                        max_b_seen = std::max<int>(max_b_seen, int(plan.decode_states.size()));
                    } else {
                        if (batch_mtp && mtp.loaded)
                            for (int si : plan.decode_states) export_gdn_slot(sched.state(si).slot_id);
                        std::vector<uint32_t> toks;
                        double ms = 0.0;
                        run_batched_step(plan.decode_states, toks, ms);
                        if (batch_mtp && mtp.loaded) {
                            bool all_seed = true;
                            for (int si : plan.decode_states)
                                if (!hmtp[sched.state(si).slot_id].has_seed) { all_seed = false; break; }
                            if (all_seed) run_mtp_catchup_harness(plan.decode_states, toks, ms);
                        }
                        decode_wall_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count();
                        sched.finish_decode(plan.decode_states, toks, ms);
                        decode_gpu_ms += ms;
                        ++batched_steps;
                        max_b_seen = std::max<int>(max_b_seen, int(plan.decode_states.size()));
                    }
                }
            }
            const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
            // Emit per-slot streams ordered by logical spec index.
            std::vector<const tme::BatchSlotState*> order;
            for (const auto& s : sched.states()) order.push_back(&s);
            std::sort(order.begin(), order.end(), [](const tme::BatchSlotState* a, const tme::BatchSlotState* b) {
                return a->logical_id < b->logical_id;
            });
            uint64_t total_tokens = 0, decode_tokens = 0;
            for (const auto* s : order) {
                total_tokens += s->gen.size();
                decode_tokens += (s->gen.size() > 0 ? s->gen.size() - 1u : 0u);
                std::printf("SLOT %d SLOTID %u EMIT %zu DECODE_MS %.2f PREFILL_MS %.2f TOKENS ", s->logical_id,
                            s->slot_id, s->gen.size(), s->decode_ms, s->prefill_ms);
                for (std::size_t i = 0; i < s->gen.size(); ++i)
                    std::printf("%s%u", i ? "," : "", s->gen[i]);
                std::printf("\n");
                if (batch_mtp)
                    std::printf("MTP_STAT slot=%d rounds=%u drafted=%u accepted=%u\n",
                                s->logical_id, s->mtp_rounds, s->mtp_drafted, s->mtp_accepted);
            }
            std::printf("BATCH_STATS slots=%zu batched_steps=%d solo_steps=%d prefill_chunks=%d max_b=%d "
                        "decode_ms=%.2f decode_wall_ms=%.2f prefill_ms=%.2f wall_ms=%.2f total_tokens=%llu "
                        "decode_tokens=%llu decode_tok_s=%.2f decode_wall_tok_s=%.2f",
                        order.size(), batched_steps, solo_steps, prefill_chunks, max_b_seen,
                        decode_gpu_ms, decode_wall_ms, prefill_gpu_ms, wall_ms,
                        (unsigned long long)total_tokens, (unsigned long long)decode_tokens,
                        decode_gpu_ms > 0.0 ? 1000.0 * double(decode_tokens) / decode_gpu_ms : 0.0,
                        decode_wall_ms > 0.0 ? 1000.0 * double(decode_tokens) / decode_wall_ms : 0.0);
            if (batch_mtp) {
                uint64_t dr = 0, ac = 0, rd = 0;
                for (const auto* s : order) { rd += s->mtp_rounds; ac += s->mtp_accepted; dr += s->mtp_drafted; }
                std::printf(" mtp_rounds=%llu mtp_drafted=%llu mtp_accepted=%llu verify_ms=%.2f draft_ms=%.2f "
                            "mtp_batched_rounds=%llu mtp_mixed_rounds=%llu",
                            (unsigned long long)rd, (unsigned long long)dr, (unsigned long long)ac,
                            bmtp_verify_ms, bmtp_draft_ms,
                            (unsigned long long)bmtp_batched_rounds, (unsigned long long)bmtp_mixed_rounds);
            }
            std::printf("\n");
            std::fflush(stdout);
            return 0;
        }

        // Full-model VirtualKV + GDN Affine correctness oracle (--vkv-oracle <suite>)
        if (!vkv_oracle.empty()) {
            tme::VkvOracleCallbacks ocb;
            ocb.vocab_size = V;
            ocb.pool_cap   = max_seq + 128u;
            ocb.vkv_ops    = make_ar_ops();
            ocb.run_naive_full = [&](const std::vector<uint32_t>& seq) -> std::vector<float> {
                for (auto& ly : layers) {
                    if (!ly.is_linear) continue;
                    ly.cur_slot = 0u;
                    std::memset(ly.conv_pool.contents, 0, ly.conv_pool.length);
                    std::memset(ly.ssm_pool.contents, 0, ly.ssm_pool.length);
                }
                double ms_tmp = 0.0;
                for (uint32_t t = 0u; t < uint32_t(seq.size()); ++t) {
                    static_cast<uint32_t*>(tok_buf.contents)[0] = seq[t];
                    const bool is_last = (t + 1u == uint32_t(seq.size()));
                    run_target_all(1u, t, 0u, false, ms_tmp, is_last);
                }
                const float* p = static_cast<const float*>(logits.contents);
                return std::vector<float>(p, p + V);
            };
            ocb.hash_first_full_attn_kv = [&](uint32_t phys_start, uint32_t len) -> uint64_t {
                for (const auto& ly : layers) {
                    if (ly.is_linear) continue;
                    const std::size_t row_b = std::size_t(hdr.nkv) * hdr.hd * 2u;
                    const auto* kp = static_cast<const uint8_t*>(ly.k_cache.contents) + std::size_t(phys_start) * row_b;
                    const auto* vp = static_cast<const uint8_t*>(ly.v_cache.contents) + std::size_t(phys_start) * row_b;
                    uint64_t h = 14695981039346656037ULL;
                    h = fnv1a64(h, kp, std::size_t(len) * row_b);
                    h = fnv1a64(h, vp, std::size_t(len) * row_b);
                    return h;
                }
                return 0ULL;
            };
            return tme::run_vkv_oracle_suite(vkv_oracle, ocb);
        }

        // AsyncReasoning CLI mode (--async-reasoning without --serve)
        if (async_reasoning && serve_port == 0) {
            auto ar_tok = make_ar_tok_ops();
            auto ar_ops = make_ar_ops();
            tme::LiveInjectionQueue live_q;
            std::atomic<bool> stop_stdin{false};
            std::thread stdin_thr;
            if (ar_interactive) {
                stdin_thr = std::thread([&]() {
                    std::string buf;
                    char tmp[512];
                    while (!stop_stdin.load()) {
                        struct pollfd pfd{}; pfd.fd = STDIN_FILENO; pfd.events = POLLIN;
                        if (poll(&pfd, 1, 50) <= 0) continue;
                        if ((pfd.revents & (POLLIN | POLLHUP | POLLERR)) == 0) continue;
                        const ssize_t n = ::read(STDIN_FILENO, tmp, sizeof(tmp));
                        if (n <= 0) break;
                        buf.append(tmp, std::size_t(n));
                        std::size_t nl = std::string::npos;
                        while ((nl = buf.find('\n')) != std::string::npos) {
                            std::string line = buf.substr(0, nl);
                            buf.erase(0, nl + 1u);
                            while (!line.empty() && line.back() == '\r') line.pop_back();
                            if (line.empty()) continue;
                            std::string tgt = ar_inject_target_default;
                            if (line.rfind("INJECT:", 0) == 0) { line = line.substr(7); }
                            else if (line.rfind("/thinker ", 0) == 0) { tgt = "thinker"; line = line.substr(9); }
                            else if (line.rfind("/input ", 0) == 0) { tgt = "input"; line = line.substr(7); }
                            if (!line.empty()) live_q.push(std::move(line), std::move(tgt));
                        }
                    }
                });
            }
            const std::string problem_str = prompt_text.empty()
                ? "Solve: What is 17 * 23? Put your final answer within \\boxed{}."
                : prompt_text;
            tme::AsyncReasoningRunner runner(max_seq + 128u, ar_cfg, ar_tok, ar_ops);
            auto emit_cb = [&](const std::string& js) {
                if (ar_events) {
                    std::fwrite(js.data(), 1, js.size(), stdout);
                    std::fputc('\n', stdout);
                    std::fflush(stdout);
                }
            };
            auto res = runner.run(problem_str, model_path, emit_cb, &live_q);
            stop_stdin.store(true);
            if (stdin_thr.joinable()) stdin_thr.join();
            if (!ar_events) {
                const uint32_t tot_toks = res.telemetry.thinker_tokens + res.telemetry.writer_tokens;
                std::printf("=== THINKER (%u tok) ===\n%s\n=== WRITER (%u tok) ===\n%s\n",
                            res.telemetry.thinker_tokens, res.thinker_text.c_str(),
                            res.telemetry.writer_tokens, res.writer_text.c_str());
                std::fprintf(stderr, "AsyncReasoning: ttfa=%.1fms wall=%.1fms gpu=%.1fms tok/s=%.2f kv_rss=%.1fMB kv_copied=%lluB mode_checks=%u(yes=%u,no=%u)\n",
                             res.telemetry.ttfa_ms, res.telemetry.total_wall_ms, res.telemetry.gpu_ms,
                             res.telemetry.total_wall_ms > 0.0 ? 1000.0 * double(tot_toks) / res.telemetry.total_wall_ms : 0.0,
                             res.telemetry.kv_rss_mb, (unsigned long long)res.telemetry.kv_bytes_copied,
                             res.telemetry.mode_checks, res.telemetry.mode_yes, res.telemetry.mode_no);
            }
            return 0;
        }

        // ===================================================================
        // T05: thin OpenAI-compatible HTTP SSE server (--serve <port>)
        //   GET  /health
        //   GET  /v1/models
        //   POST /v1/chat/completions   (greedy temp=0; stream:true -> SSE)
        // Request JSON: "prompt_ids":[int,...] (deterministic parity extension)
        //               or "messages":[{"role":..,"content":str | [{"type":..,"text":str}]}]
        //               (bytes map to token ids 1000+byte; messages joined by id 999),
        //               "max_tokens":int, "stream":bool.
        // Prefix reuse: snapshot of the last completed request's prompt state
        // (KV rows + active GDN slot 0 conv/SSM per layer). A request whose
        // prompt_ids strictly extend that cached prompt restores the snapshot
        // and prefills only the suffix; otherwise the full prompt is prefilled.
        // ===================================================================
        if (serve_port > 0) {
            // W6: server modes.
            //  - legacy   (no new flags): slots=1, single-snapshot prefix reuse (byte-compatible
            //              with all pre-W6 tests / single-slot performance).
            //  - scheduler (--slots N>1 or explicit --prefix-pool N): N independent resident
            //              slots + LRU forkable in-RAM prefix snapshot pool + round-robin stepping.
            const bool scheduler_mode = (slots_given && slots_arg > 1) || prefix_pool_given;
            const int serve_slots = scheduler_mode ? slots_arg : 1;
            const bool pool_mode = scheduler_mode;
            const int pool_capacity = prefix_pool_given ? prefix_pool_arg : 4;
            const uint32_t cur_model_format = model_format_tag(hdr);
            const char* cur_model_format_name = model_format_name(cur_model_format);
            const std::size_t conv_slot_bytes = std::size_t(3u) * conv_dim * 2u;
            const std::size_t ssm_slot_bytes  = std::size_t(hdr.nv) * hdr.dv * hdr.dk * 4u;
            const std::size_t kv_slot_bytes   = std::size_t(max_seq) * hdr.nkv * hdr.hd * 2u;
            std::atomic<uint64_t> stat_prefix_hits{0}, stat_prefix_misses{0};
            std::atomic<int> stat_active_slots{0};
            std::atomic<uint64_t> stat_pool_bytes{0};
            std::atomic<int> stat_pool_entries{0};
            // W6-T4 hybrid scheduler counters (exposed in /health for observability).
            std::atomic<uint64_t> stat_sched_batched_steps{0}, stat_sched_solo_steps{0};
            std::atomic<uint64_t> stat_sched_batch_tokens{0}, stat_sched_prefill_quanta{0};
            std::atomic<int> stat_sched_max_b{0};
            struct LayerSnap { id<MTLBuffer> k = nil, v = nil, conv = nil, ssm = nil; };
            std::vector<LayerSnap> snaps;
            if (!scheduler_mode) {
                snaps.resize(hdr.num_layers);
                for (uint32_t i = 0; i < hdr.num_layers; ++i) {
                    auto& sn = snaps[i];
                    if (layers[i].is_linear) { sn.conv = mk(conv_slot_bytes); sn.ssm = mk(ssm_slot_bytes); }
                    else { sn.k = mk(kv_slot_bytes); sn.v = mk(kv_slot_bytes); }
                }
            }
            std::vector<uint32_t> snap_prompt;
            bool snap_valid = false;
            // H10c: MTP head state snapshot for prefix reuse. MTP KV rows [0..P-2] match a
            // strict extension (row P-1 depends on the prompt's own bonus token); the last
            // prompt hidden state (D fp16) seeds the incremental MTP prefill row P-1.
            id<MTLBuffer> mtp_sn_k = nil, mtp_sn_v = nil;
            std::vector<uint8_t> snap_last_hidden, restored_last_hidden;
            if (mtp.loaded) {
                if (!scheduler_mode) {
                    const std::size_t mtp_kv_bytes = std::size_t(max_seq) * mtp.nkv * mtp.hd * 2u;
                    mtp_sn_k = mk(mtp_kv_bytes);
                    mtp_sn_v = mk(mtp_kv_bytes);
                }
                snap_last_hidden.assign(std::size_t(D) * 2u, 0u);
                restored_last_hidden.assign(std::size_t(D) * 2u, 0u);
            }
            // T25 (c): pending async GPU snapshot copy (prompt-state blit committed
            // right after prefill, before decode mutates the active GDN slot). Host
            // reads of snaps (restore_snapshot) must join it first.
            id<MTLCommandBuffer> snap_cb = nil;
            auto wait_snap = [&]() {
                if (snap_cb) { [snap_cb waitUntilCompleted]; snap_cb = nil; }
            };

            auto reset_gdn_state = [&]() {
                wait_snap();  // host memset of GDN slots must not race a pending snapshot blit
                for (auto& ly : layers) {
                    if (!ly.is_linear) continue;
                    ly.cur_slot = 0u;
                    std::memset(ly.conv_pool.contents, 0, conv_slot_bytes);
                    std::memset(ly.ssm_pool.contents, 0, ssm_slot_bytes);
                }
                if (mtp.loaded) { mtp.mtp_pos = 0u; mtp.has_seed = false; }
            };
            auto restore_snapshot = [&](uint32_t len) {
                wait_snap();
                for (uint32_t i = 0; i < hdr.num_layers; ++i) {
                    auto& ly = layers[i];
                    auto& sn = snaps[i];
                    if (ly.is_linear) {
                        ly.cur_slot = 0u;
                        std::memcpy(ly.conv_pool.contents, sn.conv.contents, conv_slot_bytes);
                        std::memcpy(ly.ssm_pool.contents, sn.ssm.contents, ssm_slot_bytes);
                    } else {
                        const std::size_t kv_bytes = std::size_t(len) * hdr.nkv * hdr.hd * 2u;
                        std::memcpy(ly.k_cache.contents, sn.k.contents, kv_bytes);
                        std::memcpy(ly.v_cache.contents, sn.v.contents, kv_bytes);
                    }
                }
                if (mtp.loaded) {
                    if (len >= 2u) {
                        const std::size_t mtp_bytes = std::size_t(len - 1u) * mtp.nkv * mtp.hd * 2u;
                        std::memcpy(mtp.k_cache.contents, mtp_sn_k.contents, mtp_bytes);
                        std::memcpy(mtp.v_cache.contents, mtp_sn_v.contents, mtp_bytes);
                    }
                    mtp.mtp_pos = (len >= 1u) ? (len - 1u) : 0u;
                    mtp.has_seed = false;
                    std::memcpy(restored_last_hidden.data(), snap_last_hidden.data(), std::size_t(D) * 2u);
                }
            };
            // T25 (c): non-blocking snapshot. Copies the exact same byte ranges as the
            // former host memcpy (~187 MB: 48 GDN conv+SSM slots + 16 FullAttn KV rows
            // 0..P-1) with a GPU blit command buffer committed immediately after the
            // prefill CB and BEFORE any decode CB (same FIFO queue => pre-decode GDN/KV
            // state, no race with decode mutation). The host returns without waiting so
            // SSE headers/role/first token are not stalled by ~187 MB of memcpy; the
            // copy is joined before any host read of snaps (restore_snapshot).
            auto save_snapshot = [&](const std::vector<uint32_t>& pids) {
                wait_snap();
                const uint32_t len = uint32_t(pids.size());
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
                    for (uint32_t i = 0; i < hdr.num_layers; ++i) {
                        auto& ly = layers[i];
                        auto& sn = snaps[i];
                        if (ly.is_linear) {
                            ly.cur_slot = 0u;
                            [be copyFromBuffer:ly.conv_pool sourceOffset:0 toBuffer:sn.conv
                                destinationOffset:0 size:conv_slot_bytes];
                            [be copyFromBuffer:ly.ssm_pool sourceOffset:0 toBuffer:sn.ssm
                                destinationOffset:0 size:ssm_slot_bytes];
                        } else {
                            const std::size_t kv_bytes = std::size_t(len) * hdr.nkv * hdr.hd * 2u;
                            [be copyFromBuffer:ly.k_cache sourceOffset:0 toBuffer:sn.k
                                destinationOffset:0 size:kv_bytes];
                            [be copyFromBuffer:ly.v_cache sourceOffset:0 toBuffer:sn.v
                                destinationOffset:0 size:kv_bytes];
                        }
                    }
                    if (mtp.loaded && len >= 2u) {
                        const std::size_t mtp_bytes = std::size_t(len - 1u) * mtp.nkv * mtp.hd * 2u;
                        [be copyFromBuffer:mtp.k_cache sourceOffset:0 toBuffer:mtp_sn_k
                            destinationOffset:0 size:mtp_bytes];
                        [be copyFromBuffer:mtp.v_cache sourceOffset:0 toBuffer:mtp_sn_v
                            destinationOffset:0 size:mtp_bytes];
                    }
                    [be endEncoding];
                    [cb commit];
                    snap_cb = cb;
                }
                snap_prompt = pids;
                snap_valid = true;
            };

            const std::string model_id = "bonsai-2.5-27b";
            uint64_t req_counter = 0;
            // T25 (b): decode command buffers kept in flight ahead of host token
            // consumption (SSE formatting/socket writes overlap GPU execution).
            // 1 = serialized baseline; default 4 matches CLI --async-depth.
            int serve_async_depth = 4;
            if (const char* env = std::getenv("BONSAI2_SERVE_ASYNC_DEPTH")) {
                const int v = std::atoi(env);
                if (v >= 1 && v <= 16) serve_async_depth = v;
            }

            auto build_health_json = [&]() -> std::string {
                const int active = stat_active_slots.load();
                const int total = serve_slots;
                const int free_s = std::max(0, total - active);
                const uint64_t hits = stat_prefix_hits.load();
                const uint64_t misses = stat_prefix_misses.load();
                const double rate = (hits + misses) > 0 ? double(hits) / double(hits + misses) : 0.0;
                const int cache_size = pool_mode ? stat_pool_entries.load() : (snap_valid ? 1 : 0);
                const int cache_cap = pool_mode ? pool_capacity : (prefix_pool_given ? prefix_pool_arg : 1);
                const char* pmode = pool_mode ? (pool_capacity > 0 ? "lru" : "off")
                                              : (prefix_pool_given && prefix_pool_arg == 0 ? "off" : "legacy");
                std::ostringstream hb;
                hb.setf(std::ios::fixed); hb.precision(6);
                hb << "{\"status\":\"ok\",\"model\":\"" << model_id
                   << "\",\"model_id\":\"" << model_id
                   << "\",\"model_format\":\"" << cur_model_format_name << "\""
                   << ",\"total_slots\":" << total
                   << ",\"active_slots\":" << active
                   << ",\"free_slots\":" << free_s
                   << ",\"prefix_pool_mode\":\"" << pmode << "\""
                   << ",\"prefix_cache_size\":" << cache_size
                   << ",\"prefix_cache_capacity\":" << cache_cap
                   << ",\"prefix_cache_hits\":" << hits
                   << ",\"prefix_cache_misses\":" << misses
                   << ",\"prefix_cache_hit_rate\":" << rate
                   << ",\"prefix_cache_bytes\":" << stat_pool_bytes.load()
                   << ",\"sched_batched_steps\":" << stat_sched_batched_steps.load()
                   << ",\"sched_solo_steps\":" << stat_sched_solo_steps.load()
                   << ",\"sched_batch_tokens\":" << stat_sched_batch_tokens.load()
                   << ",\"sched_max_b\":" << stat_sched_max_b.load()
                   << ",\"sched_prefill_quanta\":" << stat_sched_prefill_quanta.load()
                   << "}";
                return hb.str();
            };

            tme::LiveInjectionQueue ar_serve_queue;

            auto handle_http = [&](ServeConn* conn, const HttpRequest& req) {
                std::string path = req.path;
                const std::size_t qpos = path.find('?');
                if (qpos != std::string::npos) path = path.substr(0, qpos);

                if (path == "/v1/async_reasoning/completions") {
                    if (req.method != "POST") {
                        conn_send_json(conn, 405, json_error("method not allowed; use POST"));
                        return;
                    }
                    if (!tok.loaded) {
                        conn_send_json(conn, 400, json_error("--tokenizer is required for /v1/async_reasoning/completions"));
                        return;
                    }
                    const JVal root = JsonParser(req.body).parse();
                    std::string prob;
                    if (const JVal* p = root.get("prompt"); p && p->type == JVal::STR) prob = p->str;
                    else if (const JVal* msgs = root.get("messages"); msgs && msgs->type == JVal::ARR) {
                        for (const auto& m : msgs->arr) {
                            if (m.type != JVal::OBJ) continue;
                            const JVal* r = m.get("role"); const JVal* c = m.get("content");
                            if (r && r->type == JVal::STR && r->str == "user" && c && c->type == JVal::STR) prob = c->str;
                        }
                    }
                    if (prob.empty()) {
                        conn_send_json(conn, 400, json_error("missing 'prompt' or user message"));
                        return;
                    }
                    tme::AsyncReasoningConfig req_cfg = ar_cfg;
                    if (const JVal* mt = root.get("max_tokens"); mt && mt->type == JVal::NUM) req_cfg.budget = std::max(1, int(mt->num));
                    if (const JVal* mn = root.get("max_new"); mn && mn->type == JVal::NUM) req_cfg.budget = std::max(1, int(mn->num));
                    if (const JVal* ci = root.get("check_interval"); ci && ci->type == JVal::NUM) req_cfg.check_interval = std::max(1, int(ci->num));
                    if (const JVal* th = root.get("switch_thresh"); th && th->type == JVal::NUM) req_cfg.switch_thresh = float(th->num);
                    if (const JVal* ps_v = root.get("prompt_style"); ps_v && ps_v->type == JVal::STR) req_cfg.prompt_style = ps_v->str;
                    if (const JVal* st_v = root.get("switch_tokens"); st_v && st_v->type == JVal::STR) req_cfg.switch_tokens = st_v->str;
                    if (const JVal* it_v = root.get("inject_target"); it_v && it_v->type == JVal::STR && !it_v->str.empty()) req_cfg.inject_target = it_v->str;
                    if (const JVal* ia = root.get("inject_at"); ia && ia->type == JVal::ARR) {
                        for (const auto& iv : ia->arr) {
                            if (iv.type != JVal::STR) continue;
                            const auto colon = iv.str.find(':');
                            if (colon != std::string::npos)
                                req_cfg.scheduled_injections.emplace_back(
                                    std::max(0, std::atoi(iv.str.substr(0, colon).c_str())),
                                    iv.str.substr(colon + 1));
                        }
                    }
                    bool want_stream = true;
                    if (const JVal* sv = root.get("stream"); sv && sv->type == JVal::BOOL) want_stream = sv->b;
                    (void)ar_serve_queue.pop_all();
                    // B5 fix: join any async prefix snapshot blit before reset_gdn_all() memsets GDN pools.
                    wait_snap();
                    snap_valid = false;
                    if (want_stream) {
                        const std::string hdrs =
                            "HTTP/1.1 200 OK\r\n"
                            "Content-Type: text/event-stream\r\n"
                            "Cache-Control: no-cache\r\n"
                            "Connection: close\r\n\r\n";
                        conn_append(conn, hdrs);
                    }
                    auto ar_tok = make_ar_tok_ops();
                    auto ar_ops = make_ar_ops();
                    tme::AsyncReasoningRunner runner(max_seq + 128u, req_cfg, ar_tok, ar_ops);
                    std::string last_done_json;
                    auto emit_cb = [&](const std::string& js) {
                        if (want_stream) {
                            conn_append(conn, "data: " + js + "\n\n");
                        } else if (js.find("\"type\":\"done\"") != std::string::npos) {
                            last_done_json = js;
                        }
                    };
                    runner.run(prob, model_id, emit_cb, &ar_serve_queue, &conn->cancel);
                    snap_valid = false; // VirtualKV overwrote physical KV pool
                    if (want_stream) {
                        conn_append(conn, "data: [DONE]\n\n");
                    } else {
                        conn_send_json(conn, 200, last_done_json.empty() ? "{}" : last_done_json);
                    }
                    return;
                }

                if (path == "/health" && req.method == "GET") {
                    const std::string hb = build_health_json();
                    conn_send_json(conn, 200, hb);
                    return;
                }
                if (path == "/v1/models" && req.method == "GET") {
                    const long long created = static_cast<long long>(std::time(nullptr));
                    std::ostringstream body;
                    body << "{\"object\":\"list\",\"data\":[{\"id\":\"" << model_id
                         << "\",\"object\":\"model\",\"created\":" << created
                         << ",\"owned_by\":\"ternary-metal-engine\""
                         << ",\"model_format\":\"" << cur_model_format_name << "\""
                         << ",\"slots\":" << serve_slots << "}]}";
                    conn_send_json(conn, 200, body.str());
                    return;
                }
                if (path.rfind("/v1/models/", 0) == 0) {
                    if (req.method != "GET") {
                        conn_send_json(conn, 405, json_error("method not allowed; use GET"));
                        return;
                    }
                    const std::string id = path.substr(std::string("/v1/models/").size());
                    if (id != model_id) {
                        conn_send_json(conn, 404, json_error("model not found: " + id));
                        return;
                    }
                    const long long created = static_cast<long long>(std::time(nullptr));
                    conn_send_json(conn, 200, "{\"id\":\"" + model_id + "\",\"object\":\"model\",\"created\":" +
                                        std::to_string(created) + ",\"owned_by\":\"ternary-metal-engine\""
                                        ",\"model_format\":\"" + cur_model_format_name + "\"}");
                    return;
                }
                if (path == "/v1/chat/completions") {
                    if (req.method != "POST") {
                        conn_send_json(conn, 405, json_error("method not allowed; use POST"));
                        return;
                    }
                    const JVal root = JsonParser(req.body).parse();

                    auto extract_content = [](const JVal* c) -> std::string {
                        if (!c) return std::string();
                        std::string text;
                        if (c->type == JVal::STR) {
                            text = c->str;
                        } else if (c->type == JVal::ARR) {
                            for (const auto& part : c->arr) {
                                if (part.type == JVal::STR) text += part.str;
                                else if (part.type == JVal::OBJ) {
                                    if (const JVal* t = part.get("text"); t && t->type == JVal::STR) text += t->str;
                                }
                            }
                        }
                        return text;
                    };
                    // OpenAI tools / tool_choice (messages path only; prompt_ids path unchanged).
                    std::vector<const JVal*> active_tools;
                    bool tools_prompt_enabled = false;
                    bool tool_parse_enabled = false;
                    bool tool_choice_invalid = false;
                    std::string tool_choice_err;
                    std::vector<uint32_t> prompt_ids;
                    const JVal* pids = root.get("prompt_ids");
                    if (pids && pids->type == JVal::ARR) {
                        prompt_ids = json_ids_array(*pids);
                    } else if (const JVal* msgs = root.get("messages"); msgs && msgs->type == JVal::ARR) {
                        // --- tools / tool_choice validation + prompt selection ---
                        std::vector<const JVal*> request_tools;
                        bool tools_is_array = true;
                        if (const JVal* tv = root.get("tools"); tv && tv->type != JVal::NUL) {
                            if (tv->type != JVal::ARR) { tools_is_array = false; }
                            else {
                                for (const auto& t : tv->arr) {
                                    if (t.type != JVal::OBJ) { tools_is_array = false; break; }
                                    request_tools.push_back(&t);
                                }
                            }
                        }
                        enum { TC_AUTO, TC_NONE, TC_REQUIRED, TC_NAMED } tc_mode = TC_AUTO;
                        std::string tc_name;
                        if (const JVal* tc = root.get("tool_choice"); tc && tc->type != JVal::NUL) {
                            if (tc->type == JVal::STR) {
                                if (tc->str == "auto") tc_mode = TC_AUTO;
                                else if (tc->str == "none") tc_mode = TC_NONE;
                                else if (tc->str == "required") tc_mode = TC_REQUIRED;
                                else { tool_choice_invalid = true; tool_choice_err = "invalid tool_choice: " + tc->str; }
                            } else if (tc->type == JVal::OBJ) {
                                const JVal* fn = tc->get("function");
                                const JVal* nm = (fn && fn->type == JVal::OBJ) ? fn->get("name") : tc->get("name");
                                if ((fn && fn->type != JVal::OBJ) || !nm || nm->type != JVal::STR || nm->str.empty()) {
                                    tool_choice_invalid = true;
                                    tool_choice_err = "tool_choice function.name is required";
                                } else {
                                    tc_mode = TC_NAMED;
                                    tc_name = nm->str;
                                }
                            } else {
                                tool_choice_invalid = true;
                                tool_choice_err = "tool_choice must be 'auto'|'none'|'required' or a function object";
                            }
                        }
                        auto tool_fn_name_of = [](const JVal* t) -> std::string {
                            if (!t || t->type != JVal::OBJ) return std::string();
                            const JVal* fn = t->get("function");
                            if (!fn || fn->type != JVal::OBJ) return std::string();
                            const JVal* nm = fn->get("name");
                            return (nm && nm->type == JVal::STR) ? nm->str : std::string();
                        };
                        if (!tool_choice_invalid) {
                            if (tc_mode == TC_NAMED) {
                                for (const JVal* t : request_tools)
                                    if (tool_fn_name_of(t) == tc_name) active_tools.push_back(t);
                                if (active_tools.empty()) {
                                    tool_choice_invalid = true;
                                    tool_choice_err = "tool_choice function not found in tools: " + tc_name;
                                }
                            } else if (tc_mode != TC_NONE) {
                                active_tools = request_tools;
                            }
                        }
                        bool has_tool_messages = false;
                        for (const auto& m : msgs->arr) {
                            if (m.type != JVal::OBJ) continue;
                            const JVal* r = m.get("role");
                            if (r && r->type == JVal::STR && r->str == "tool") has_tool_messages = true;
                            if (r && r->type == JVal::STR && r->str == "assistant") {
                                const JVal* tcs = m.get("tool_calls");
                                if (tcs && tcs->type == JVal::ARR && !tcs->arr.empty()) has_tool_messages = true;
                            }
                        }
                        if (tool_choice_invalid) throw std::runtime_error(tool_choice_err);
                        if (!tools_is_array) throw std::runtime_error("tools must be an array of function objects");
                        tools_prompt_enabled = !active_tools.empty() && tc_mode != TC_NONE;
                        tool_parse_enabled = tools_prompt_enabled;
                        if (!tok.loaded && (tools_prompt_enabled || !request_tools.empty() || tc_mode == TC_NAMED ||
                                            tc_mode == TC_REQUIRED || has_tool_messages)) {
                            conn_send_json(conn, 400, json_error("--tokenizer is required for tools/tool_choice/tool messages"));
                            return;
                        }
                        if (tok.loaded) {
                            // H10c tokenizer: render Qwen3.5 ChatML chat template and BPE-encode it.
                            bool thinking = true;
                            const JVal* ck = nullptr;
                            if (const JVal* et = root.get("enable_thinking"); et && et->type == JVal::BOOL) thinking = et->b;
                            else if (const JVal* tmp = root.get("chat_template_kwargs"); tmp && tmp->type == JVal::OBJ) {
                                ck = tmp;
                                if (const JVal* et = tmp->get("enable_thinking"); et && et->type == JVal::BOOL) thinking = et->b;
                            }
                            std::string reasoning_effort = "xhigh";
                            if (const JVal* re = root.get("reasoning_effort"); re && re->type == JVal::STR)
                                reasoning_effort = re->str;
                            else if (const JVal* tmp = root.get("chat_template_kwargs"); tmp && tmp->type == JVal::OBJ) {
                                if (const JVal* re = tmp->get("reasoning_effort"); re && re->type == JVal::STR)
                                    reasoning_effort = re->str;
                            }
                            std::string reasoning_instructions;
                            if (tools_prompt_enabled && thinking) {
                                if (reasoning_effort == "xhigh")
                                    reasoning_instructions =
                                        "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
                                else if (reasoning_effort == "low")
                                    reasoning_instructions =
                                        "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.";
                                else if (reasoning_effort != "medium")
                                    throw std::runtime_error("Unexpected reasoning effort " + reasoning_effort +
                                                             ". Supported types are xhigh (default), medium, and low.");
                            }
                            auto role_of = [](const JVal& m) -> std::string {
                                if (m.type != JVal::OBJ) return std::string();
                                const JVal* r = m.get("role");
                                return (r && r->type == JVal::STR) ? r->str : std::string();
                            };
                            std::string chat;
                            const auto& arr = msgs->arr;
                            auto append_msg = [&](std::size_t mi, bool tools_branch) {
                                const JVal& m = arr[mi];
                                if (m.type != JVal::OBJ) return;
                                const std::string role = role_of(m);
                                const std::string text = trim_ws_ascii(extract_content(m.get("content")));
                                if (role == "system" || role == "user") {
                                    if (role == "system" && tools_branch)
                                        throw std::runtime_error("System message must be at the beginning.");
                                    chat += "<|im_start|>" + role + "\n" + text + "<|im_end|>\n";
                                } else if (role == "assistant") {
                                    std::string reasoning;
                                    if (const JVal* rc = m.get("reasoning_content"); rc && rc->type == JVal::STR)
                                        reasoning = trim_ws_ascii(rc->str);
                                    chat += "<|im_start|>assistant\n<think>\n" + reasoning +
                                            "\n</think>\n\n" + text;
                                    chat += render_assistant_tool_calls(m.get("tool_calls"), !text.empty());
                                    chat += "<|im_end|>\n";
                                } else if (role == "tool") {
                                    const bool prev_tool = (mi > 0 && role_of(arr[mi - 1]) == "tool");
                                    const bool next_tool = (mi + 1 < arr.size() && role_of(arr[mi + 1]) == "tool");
                                    if (!prev_tool) chat += "<|im_start|>user";
                                    chat += "\n<tool_response>\n" + text + "\n</tool_response>";
                                    if (!next_tool) chat += "<|im_end|>\n";
                                } else {
                                    throw std::runtime_error("Unexpected message role: " + role);
                                }
                            };
                            if (tools_prompt_enabled) {
                                chat += "<|im_start|>system\n";
                                if (!reasoning_instructions.empty()) chat += reasoning_instructions + "\n\n";
                                chat += "# Tools\n\nYou have access to the following functions:\n\n<tools>";
                                for (const JVal* t : active_tools) {
                                    chat += "\n";
                                    chat += py_tojson(*t, true, true);
                                }
                                chat += "\n</tools>";
                                chat += kQwenToolsInstruction;
                                std::size_t start = 0;
                                if (!arr.empty() && arr[0].type == JVal::OBJ && role_of(arr[0]) == "system") {
                                    const std::string sc = trim_ws_ascii(extract_content(arr[0].get("content")));
                                    if (!sc.empty()) chat += "\n\n" + sc;
                                    start = 1;
                                }
                                chat += "<|im_end|>\n";
                                for (std::size_t mi = start; mi < arr.size(); ++mi) append_msg(mi, true);
                            } else {
                                for (std::size_t mi = 0; mi < arr.size(); ++mi) append_msg(mi, false);
                            }
                            chat += "<|im_start|>assistant\n";
                            chat += thinking ? "<think>\n" : "<think>\n\n</think>\n\n";
                            prompt_ids = tok.encode(chat);
                        } else {
                            for (const auto& m : msgs->arr) {
                                if (m.type != JVal::OBJ) continue;
                                const JVal* c = m.get("content");
                                if (!c) continue;
                                const std::string text = extract_content(c);
                                if (!prompt_ids.empty()) prompt_ids.push_back(999u);
                                for (unsigned char ch : text) prompt_ids.push_back(1000u + uint32_t(ch));
                            }
                        }
                    } else if (const JVal* pr = root.get("prompt"); pr && pr->type == JVal::STR) {
                        if (tok.loaded) {
                            prompt_ids = tok.encode(pr->str);
                        } else {
                            for (unsigned char ch : pr->str) prompt_ids.push_back(1000u + uint32_t(ch));
                        }
                    }
                    if (prompt_ids.empty()) {
                        conn_send_json(conn, 400, json_error("empty prompt: provide prompt_ids or messages"));
                        return;
                    }
                    const uint32_t P = uint32_t(prompt_ids.size());
                    if (P > max_seq) {
                        conn_send_json(conn, 400, json_error("prompt length exceeds max_seq"));
                        return;
                    }
                    for (uint32_t id : prompt_ids) {
                        if (id >= V) {
                            conn_send_json(conn, 400, json_error("prompt token id out of range (must be < vocab " +
                                                           std::to_string(V) + "): " + std::to_string(id)));
                            return;
                        }
                    }
                    // Greedy decoding only: temperature/top_p accepted for API compatibility but ignored
                    // (still validated as finite by the JSON parser).
                    const JVal* temp_v = root.get("temperature");
                    const JVal* topp_v = root.get("top_p");
                    if ((temp_v && temp_v->type == JVal::NUM && !std::isfinite(temp_v->num)) ||
                        (topp_v && topp_v->type == JVal::NUM && !std::isfinite(topp_v->num))) {
                        conn_send_json(conn, 400, json_error("non-finite sampling parameter"));
                        return;
                    }
                    int max_tokens = max_new;
                    const JVal* mct = root.get("max_completion_tokens");
                    const JVal* mt = mct ? mct : root.get("max_tokens");
                    if (mt) {
                        const char* mt_name = mct ? "max_completion_tokens" : "max_tokens";
                        if (mt->type == JVal::NUM) {
                            if (!std::isfinite(mt->num)) {
                                conn_send_json(conn, 400, json_error(std::string("non-finite ") + mt_name));
                                return;
                            }
                            const double clamped = std::clamp(std::floor(mt->num), 1.0, 1000000.0);
                            max_tokens = int(clamped);
                        } else if (mt->type != JVal::NUL) {
                            conn_send_json(conn, 400, json_error(std::string(mt_name) + " must be a number"));
                            return;
                        }
                    }
                    const int max_possible = int(max_seq - P) + 1;  // token0 from prefill, rest at pos P..
                    max_tokens = std::clamp(max_tokens, 1, std::max(1, max_possible));
                    bool stream = false;
                    if (const JVal* st = root.get("stream"); st && st->type == JVal::BOOL) stream = st->b;
                    bool include_usage = false;
                    if (const JVal* so = root.get("stream_options"); so && so->type == JVal::OBJ) {
                        if (const JVal* iu = so->get("include_usage"); iu && iu->type == JVal::BOOL)
                            include_usage = iu->b;
                    }
                    // Stop sequences: match generated token id decimal strings (or integer ids).
                    std::vector<std::string> stop_strings;
                    if (const JVal* sp = root.get("stop"); sp && sp->type != JVal::NUL) {
                        auto add_stop = [&](const JVal& e) -> bool {
                            if (e.type != JVal::STR) return false;
                            if (e.str.size() > 64u || stop_strings.size() >= 32u) return false;
                            stop_strings.push_back(e.str);
                            return true;
                        };
                        bool stop_ok = true;
                        if (sp->type == JVal::STR) stop_ok = add_stop(*sp);
                        else if (sp->type == JVal::ARR) {
                            for (const auto& e : sp->arr) if (!add_stop(e)) { stop_ok = false; break; }
                        } else stop_ok = false;
                        if (!stop_ok) {
                            conn_send_json(conn, 400, json_error("invalid stop: expected string or array of strings (max 32, 64 chars)"));
                            return;
                        }
                    }
                    auto stop_match = [&](uint32_t tk) -> bool {
                        if (stop_strings.empty()) return false;
                        const std::string ts = std::to_string(tk);
                        for (const auto& s : stop_strings) {
                            if (s == ts) return true;
                            if (!s.empty() && s.size() <= 10u) {
                                bool digits = true, fits = true;
                                unsigned long long v = 0;
                                for (char ch : s) {
                                    if (ch < '0' || ch > '9') { digits = false; break; }
                                    v = v * 10u + static_cast<unsigned long long>(ch - '0');
                                    if (v > 4294967295ULL) { fits = false; break; }
                                }
                                if (digits && fits && static_cast<uint32_t>(v) == tk) return true;
                            }
                        }
                        return false;
                    };
                    auto is_stop_eos = [&](uint32_t tk) -> bool {
                        return tk == hdr.eos_token_id || (tok.loaded && tok.im_end_id != 0u && tk == tok.im_end_id);
                    };
                    // Textual stop sequences (non-digit strings) apply to decoded output when the
                    // tokenizer is loaded. Pure-digit stop strings keep the legacy token-id matching.
                    std::vector<std::string> text_stops;
                    if (tok.loaded) {
                        for (const auto& s : stop_strings) if (!s.empty() && !is_ascii_digits(s)) text_stops.push_back(s);
                    }
                    const bool tool_parse_enabled_final = tool_parse_enabled && tok.loaded;

                    // Prefix decision: reuse only if the new prompt strictly extends the snapshot.
                    uint32_t reuse_len = 0;
                    bool reuse_ok = false;
                    if (snap_valid && P > uint32_t(snap_prompt.size())) {
                        bool match = true;
                        for (std::size_t i = 0; i < snap_prompt.size(); ++i)
                            if (prompt_ids[i] != snap_prompt[i]) { match = false; break; }
                        if (match) { reuse_ok = true; reuse_len = uint32_t(snap_prompt.size()); }
                    }
                    const uint32_t suffix_len = P - reuse_len;
                    const bool prefix_reused = (reuse_len > 0);
                    if (reuse_ok) stat_prefix_hits.fetch_add(1); else stat_prefix_misses.fetch_add(1);

                    double ttft_ms = 0.0;
                    if (prefix_reused) restore_snapshot(reuse_len);
                    else reset_gdn_state();
                    for (auto& ly : layers) if (ly.is_linear) ly.cur_slot = 0u;
                    std::memcpy(tok_buf.contents, prompt_ids.data() + reuse_len, std::size_t(suffix_len) * 4u);
                    run_target_all(suffix_len, reuse_len, 0u, false, ttft_ms);
                    uint32_t cur = static_cast<const uint32_t*>(out_tok.contents)[0];
                    double mtp_pf_ms = 0.0;
                    if (mtp.loaded) {
                        // H10c: MTP prefill state for speculative decoding. Main norm_buf holds
                        // final-norm hidden rows [0..suffix_len) for the prefilled suffix.
                        const std::size_t hrow = std::size_t(suffix_len - 1u) * D * 2u;
                        std::memcpy(snap_last_hidden.data(),
                                    static_cast<const char*>(norm_buf.contents) + hrow, std::size_t(D) * 2u);
                        uint32_t* mt = static_cast<uint32_t*>(mtp.tok_buf.contents);
                        char* mh = static_cast<char*>(mtp.h_in_buf.contents);
                        if (prefix_reused) {
                            // MTP rows [0..L-2] restored from snapshot; recompute rows L-1..P-1
                            // (M = suffix_len + 1) with token stream suffix+bonus and hidden rows
                            // [hidden(L-1), hidden(L)..hidden(P-1)].
                            const uint32_t L = reuse_len;
                            for (uint32_t i = 0u; i < suffix_len; ++i) mt[i] = prompt_ids[L + i];
                            mt[suffix_len] = cur;
                            std::memcpy(mh, restored_last_hidden.data(), std::size_t(D) * 2u);
                            std::memcpy(mh + std::size_t(D) * 2u, norm_buf.contents, std::size_t(suffix_len) * D * 2u);
                            mtp.mtp_pos = L - 1u;
                            run_mtp(suffix_len + 1u, mtp_pf_ms);
                        } else {
                            const uint32_t Pp = P;
                            for (uint32_t i = 0u; i + 1u < Pp; ++i) mt[i] = prompt_ids[i + 1u];
                            mt[Pp - 1u] = cur;
                            std::memcpy(mh, norm_buf.contents, std::size_t(Pp) * D * 2u);
                            mtp.mtp_pos = 0u;
                            run_mtp(Pp, mtp_pf_ms);
                        }
                        ttft_ms += mtp_pf_ms;
                    }
                    // Snapshot prompt state at position P BEFORE decode mutates state.
                    save_snapshot(prompt_ids);

                    const uint64_t cid = ++req_counter;
                    const std::string cmpl_id = "chatcmpl-" + std::to_string(cid);
                    const long long created = static_cast<long long>(std::time(nullptr));
                    const char* reused_str = prefix_reused ? "1" : "0";

                    bool send_failed = false;
                    auto send_or_fail = [&](const std::string& s) -> bool {
                        if (send_failed) return false;
                        if (!conn_append(conn, s)) { send_failed = true; return false; }
                        return true;
                    };
                    std::vector<uint32_t> gen;
                    gen.reserve(std::size_t(max_tokens));
                    std::string stream_pending;
                    const bool proc_active = tok.loaded && (tool_parse_enabled || !text_stops.empty());
                    std::string proc_content;
                    std::vector<ToolCallOut> proc_calls;
                    long long proc_token_id = -1;
                    bool proc_token_id_sent = false;
                    auto proc_make_chunk = [&](const std::string& delta_json) -> std::string {
                        std::string tid;
                        if (proc_token_id >= 0 && !proc_token_id_sent) {
                            proc_token_id_sent = true;
                            tid = ",\"token_id\":" + std::to_string(proc_token_id);
                        }
                        return "data: {\"id\":\"" + cmpl_id +
                            "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
                            ",\"model\":\"" + model_id +
                            "\",\"choices\":[{\"index\":0,\"delta\":" + delta_json +
                            ",\"finish_reason\":null}]" + tid + "}\n\n";
                    };
                    ToolOutputProcessor proc;
                    if (proc_active) {
                        proc.tools_enabled = tool_parse_enabled;
                        proc.tools_schema = tool_parse_enabled ? &active_tools : nullptr;
                        proc.text_stops = text_stops;
                        proc.on_content = [&](const std::string& piece) {
                            if (piece.empty()) return;
                            if (!stream) { proc_content += piece; return; }
                            if (send_failed) return;
                            send_or_fail(proc_make_chunk("{\"content\":\"" + json_escape(piece) + "\"}"));
                        };
                        proc.on_tool_call = [&](const ToolCallOut& call) {
                            proc_calls.push_back(call);
                            if (!stream || send_failed) return;
                            const int idx = int(proc_calls.size()) - 1;
                            const std::string call_id = "call_" + std::to_string(cid) + "_" + std::to_string(idx);
                            const std::string& args = call.arguments;
                            std::size_t off = 0;
                            bool first = true;
                            while (first || off < args.size()) {
                                std::size_t cut = std::min(args.size(), off + 48u);
                                if (cut < args.size()) {
                                    while (cut > off && (static_cast<unsigned char>(args[cut]) & 0xC0u) == 0x80u) --cut;
                                    if (cut == off) cut = std::min(args.size(), off + 48u);
                                }
                                const std::string frag = args.substr(off, cut - off);
                                std::string delta;
                                if (first) {
                                    delta = "{\"tool_calls\":[{\"index\":" + std::to_string(idx) + ",\"id\":\"" +
                                            call_id + "\",\"type\":\"function\",\"function\":{\"name\":\"" +
                                            json_escape(call.name) + "\",\"arguments\":\"" + json_escape(frag) + "\"}}]}";
                                    first = false;
                                } else {
                                    delta = "{\"tool_calls\":[{\"index\":" + std::to_string(idx) +
                                            ",\"function\":{\"arguments\":\"" + json_escape(frag) + "\"}}]}";
                                }
                                if (!send_or_fail(proc_make_chunk(delta))) break;
                                off = cut;
                                if (args.empty()) break;
                            }
                        };
                    }
                    auto emit = [&](uint32_t tk) -> bool {
                        gen.push_back(tk);
                        if (proc_active) {
                            proc_token_id = static_cast<long long>(tk);
                            proc_token_id_sent = false;
                            std::string tb;
                            tok.append_token_bytes(tk, tb);
                            stream_pending += tb;
                            const std::string ready = utf8_take_ready(stream_pending, false);
                            if (!ready.empty()) proc.feed(ready, false);
                            if (stream) {
                                if (!proc_token_id_sent && !send_failed)
                                    send_or_fail(proc_make_chunk("{\"content\":\"\"}"));
                                if (send_failed) return false;
                            }
                            return !proc.stop_hit && !send_failed;
                        }
                        if (!stream) return true;
                        std::string content_str;
                        if (tok.loaded) {
                            std::string tb;
                            tok.append_token_bytes(tk, tb);
                            stream_pending += tb;
                            content_str = utf8_take_ready(stream_pending, false);
                        } else {
                            content_str = std::to_string(tk);
                        }
                        const std::string ev = "data: {\"id\":\"" + cmpl_id +
                            "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
                            ",\"model\":\"" + model_id +
                            "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" +
                            json_escape(content_str) + "\"},\"finish_reason\":null}],\"token_id\":" +
                            std::to_string(tk) + "}\n\n";
                        return send_or_fail(ev);
                    };
                    const char* finish_reason = "stop";
                    bool stopped = false;   // stop sequence / EOS / disconnect
                    uint32_t pos = P;

                    auto send_stream_head = [&]() {
                        if (!stream) return;
                        std::ostringstream h;
                        h << "HTTP/1.1 200 OK\r\n"
                          << "Content-Type: text/event-stream\r\n"
                          << "Cache-Control: no-cache\r\n"
                          << "Connection: close\r\n"
                          << "X-Prefix-Reused: " << reused_str << "\r\n\r\n";
                        if (send_or_fail(h.str())) {
                            // Standard OpenAI SSE shape: first chunk carries delta.role = assistant.
                            const std::string role_ev = "data: {\"id\":\"" + cmpl_id +
                                "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
                                ",\"model\":\"" + model_id +
                                "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
                            send_or_fail(role_ev);
                        }
                    };
                    if (!mtp.loaded) {
                        // T25 (b): pipelined decode. Each step is enqueue_decode_m1 (the exact
                        // same M=1 argmax command graph as run_step(1u, pos, false)); CBs are
                        // ordered on queue q, so the token-ring dependency (step s writes
                        // ring[s], step s+1 reads ring[s] as its input token) resolves on GPU.
                        // The host issues up to serve_async_depth steps ahead and only waits
                        // for the oldest CB when it must consume/log/emit that token, so SSE
                        // header/role/content formatting + socket writes overlap GPU decode.
                        const bool prefill_stop = (stop_match(cur) || is_stop_eos(cur));
                        int dec_cap = 0;
                        if (!prefill_stop && max_tokens > 1 && pos < max_seq)
                            dec_cap = std::min(max_tokens - 1, int(max_seq - pos));
                        id<MTLBuffer> dec_ring = nil;
                        uint32_t* dec_rp = nullptr;
                        struct ServeInflight { id<MTLCommandBuffer> cb; int step; };
                        std::vector<ServeInflight> serve_inflight;
                        std::size_t serve_head = 0;
                        int serve_issued = 0;
                        if (dec_cap > 0) {
                            dec_ring = mk(std::max<std::size_t>(16, std::size_t(dec_cap) + 8) * 4);
                            dec_rp = static_cast<uint32_t*>(dec_ring.contents);
                            dec_rp[0] = cur;
                            serve_inflight.reserve(std::size_t(serve_async_depth) + 2);
                            while (serve_issued < dec_cap && serve_issued < serve_async_depth) {
                                id<MTLCommandBuffer> cb = enqueue_decode_m1(pos, dec_ring, NSUInteger(serve_issued) * 4,
                                                                            dec_ring, NSUInteger(serve_issued + 1) * 4);
                                serve_inflight.push_back({cb, serve_issued + 1});
                                ++serve_issued; ++pos;
                            }
                        }
                        send_stream_head();
                        // Prefill token: stop before emitting a matched stop token or EOS.
                        if (prefill_stop) {
                            stopped = true;
                        } else if (!emit(cur)) {
                            stopped = true;
                        }
                        // Consume pipelined tokens in order: top up to depth, wait oldest,
                        // then stop-check/emit (host work overlaps the still-running CBs).
                        while (dec_cap > 0 && !stopped && !send_failed && int(serve_head) < dec_cap) {
                            while (serve_issued < dec_cap && serve_issued - int(serve_head) < serve_async_depth) {
                                id<MTLCommandBuffer> cb = enqueue_decode_m1(pos, dec_ring, NSUInteger(serve_issued) * 4,
                                                                            dec_ring, NSUInteger(serve_issued + 1) * 4);
                                serve_inflight.push_back({cb, serve_issued + 1});
                                ++serve_issued; ++pos;
                            }
                            const ServeInflight d = serve_inflight[serve_head++];
                            [d.cb waitUntilCompleted];
                            const uint32_t tk = dec_rp[d.step];
                            if (stop_match(tk) || is_stop_eos(tk)) { stopped = true; break; }
                            if (!emit(tk)) { stopped = true; break; }
                        }
                        // Join every in-flight decode CB before returning: work buffers and
                        // GDN/KV state are reused by the next (serialized) request.
                        for (; serve_head < serve_inflight.size(); ++serve_head)
                            [serve_inflight[serve_head].cb waitUntilCompleted];
                    } else {
                        // H10c: speculative MTP decode for greedy serve requests. Same adaptive
                        // K in {1,2} round structure as the CLI MTP loop (draft -> target verify
                        // with GDN slot snapshots -> rollback/keep -> catch-up), with server
                        // stop/EOS/max_tokens/streaming/disconnect semantics applied per token.
                        double mtp_rgpu_ms = 0.0;
                        uint32_t mtp_rounds = 0, mtp_accepted = 0, mtp_drafted = 0;
                        send_stream_head();
                        const bool prefill_stop = (stop_match(cur) || is_stop_eos(cur));
                        if (prefill_stop) stopped = true;
                        else if (!emit(cur)) stopped = true;
                        auto emit_checked = [&](uint32_t tk) -> bool {
                            if (int(gen.size()) >= max_tokens) return false;
                            if (stop_match(tk) || is_stop_eos(tk)) { stopped = true; return false; }
                            if (!emit(tk)) { stopped = true; return false; }
                            return true;
                        };
                        uint32_t drafts[3] = {0, 0, 0};
                        while (!stopped && !send_failed && int(gen.size()) < max_tokens &&
                               pos + max_k + 1u <= max_seq) {
                            const uint32_t cur_k = adaptive_k ? adapt_cur_k(mtp.seed_margin, pos) : draft_k;
                            drafts[0] = mtp.seed_token;
                            mtp.round_appended = 0;
                            for (uint32_t j = 1u; j < cur_k; ++j) {
                                static_cast<uint32_t*>(mtp.tok_buf.contents)[0] = drafts[j - 1u];
                                const void* hsrc = (j == 1u) ? mtp.seed_hidden.contents : mtp.out_buf.contents;
                                std::memcpy(mtp.h_in_buf.contents, hsrc, std::size_t(D) * 2u);
                                drafts[j] = run_mtp(1u, mtp_rgpu_ms);
                                ++mtp.round_appended;
                            }
                            const uint32_t Mv = cur_k + 1u;
                            uint32_t* tb = static_cast<uint32_t*>(tok_buf.contents);
                            tb[0] = gen.back();
                            for (uint32_t j = 0u; j < cur_k; ++j) tb[j + 1u] = drafts[j];
                            run_target_all(Mv, pos, 1u, true, mtp_rgpu_ms);
                            const uint32_t* y = static_cast<const uint32_t*>(out_tok.contents);
                            uint32_t accepted = 0;
                            while (accepted < cur_k && y[accepted] == drafts[accepted]) ++accepted;
                            for (auto& ly : layers) if (ly.is_linear) ly.cur_slot = gdn_snap_slots[accepted];
                            pos += accepted + 1u;
                            ++mtp_rounds; mtp_drafted += cur_k; mtp_accepted += accepted;
                            bool cont = true;
                            for (uint32_t j = 0u; j < accepted; ++j) {
                                if (!emit_checked(drafts[j])) { cont = false; break; }
                                if (int(gen.size()) >= max_tokens) { cont = false; break; }
                            }
                            if (cont) {
                                if (!emit_checked(y[accepted])) cont = false;
                            }
                            if (!cont || stopped || send_failed || int(gen.size()) >= max_tokens) break;
                            if (pos + max_k + 1u > max_seq) break;  // remaining positions -> fallback
                            // MTP catch-up: roll back rejected draft rows, append accepted+1 real tokens.
                            const uint32_t keep = std::min(accepted, mtp.round_appended);
                            mtp.mtp_pos -= (mtp.round_appended - keep);
                            uint32_t n_up = 0;
                            uint32_t* mt = static_cast<uint32_t*>(mtp.tok_buf.contents);
                            char* mh = static_cast<char*>(mtp.h_in_buf.contents);
                            const char* vh = static_cast<const char*>(norm_buf.contents);
                            for (uint32_t j = keep; j < accepted; ++j) {
                                mt[n_up] = drafts[j];
                                std::memcpy(mh + std::size_t(n_up) * D * 2u,
                                            vh + std::size_t(j) * D * 2u, std::size_t(D) * 2u);
                                ++n_up;
                            }
                            mt[n_up] = y[accepted];
                            std::memcpy(mh + std::size_t(n_up) * D * 2u,
                                        vh + std::size_t(accepted) * D * 2u, std::size_t(D) * 2u);
                            ++n_up;
                            run_mtp(n_up, mtp_rgpu_ms);
                        }
                        // Near --max-seq boundary fall back to exact base M=1 greedy steps.
                        while (!stopped && !send_failed && int(gen.size()) < max_tokens && pos < max_seq) {
                            static_cast<uint32_t*>(tok_buf.contents)[0] = gen.back();
                            double fgpu = 0.0;
                            run_target_all(1u, pos, 0u, false, fgpu);
                            const uint32_t tk = static_cast<const uint32_t*>(out_tok.contents)[0];
                            ++pos;
                            if (!emit_checked(tk)) break;
                        }
                        if (mtp_rounds > 0u) {
                            std::fprintf(stderr,
                                         "[serve] req#%llu mtp_rounds=%u accept=%u/%u (%.1f%%) mtp_gpu=%.1fms\n",
                                         (unsigned long long)req_counter, mtp_rounds, mtp_accepted, mtp_drafted,
                                         mtp_drafted ? 100.0 * mtp_accepted / mtp_drafted : 0.0, mtp_rgpu_ms);
                            std::fflush(stderr);
                        }
                    }
                    if (proc_active) {
                        proc_token_id = -1;
                        if (!stream || !send_failed) {
                            const std::string tailb = utf8_take_ready(stream_pending, true);
                            if (!tailb.empty()) proc.feed(tailb, false);
                            proc.finalize();
                        }
                    }
                    if (send_failed) finish_reason = "stop";
                    else if (!stopped && int(gen.size()) >= max_tokens) finish_reason = "length";
                    if (proc_active && !proc_calls.empty() && std::string(finish_reason) == "stop")
                        finish_reason = "tool_calls";
                    const char* reason_str = finish_reason;
                    if (stream) {
                        if (!send_failed) {
                            if (!proc_active && tok.loaded && !stream_pending.empty()) {
                                const std::string tail = utf8_take_ready(stream_pending, true);
                                if (!tail.empty()) {
                                    const std::string tev = "data: {\"id\":\"" + cmpl_id +
                                        "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
                                        ",\"model\":\"" + model_id +
                                        "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" +
                                        json_escape(tail) + "\"},\"finish_reason\":null}]}\n\n";
                                    send_or_fail(tev);
                                }
                            }
                            const std::string fin = "data: {\"id\":\"" + cmpl_id +
                                "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
                                ",\"model\":\"" + model_id +
                                "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" + reason_str + "\"}],\"prefix_reused\":" +
                                (prefix_reused ? "true" : "false") + "}\n\n";
                            if (send_or_fail(fin) && include_usage) {
                                const std::string usage = "data: {\"id\":\"" + cmpl_id +
                                    "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
                                    ",\"model\":\"" + model_id +
                                    "\",\"choices\":[],\"usage\":{\"prompt_tokens\":" + std::to_string(P) +
                                    ",\"completion_tokens\":" + std::to_string(gen.size()) +
                                    ",\"total_tokens\":" + std::to_string(std::size_t(P) + gen.size()) +
                                    ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(reuse_len) + "}}}\n\n";
                                send_or_fail(usage);
                            }
                            send_or_fail("data: [DONE]\n\n");
                        }
                    } else {
                        std::ostringstream body;
                        const bool have_tool_calls = proc_active && !proc_calls.empty();
                        body << "{\"id\":\"" << cmpl_id << "\",\"object\":\"chat.completion\",\"created\":"
                             << created << ",\"model\":\"" << model_id
                             << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":";
                        if (proc_active) {
                            if (have_tool_calls && proc_content.empty()) body << "null";
                            else body << "\"" << json_escape(proc_content) << "\"";
                        } else if (tok.loaded) {
                            body << "\"" << json_escape(utf8_sanitize(tok.decode_ids(gen))) << "\"";
                        } else {
                            body << "\"";
                            for (std::size_t i = 0; i < gen.size(); ++i) body << (i ? "," : "") << gen[i];
                            body << "\"";
                        }
                        if (have_tool_calls) {
                            body << ",\"tool_calls\":[";
                            for (std::size_t i = 0; i < proc_calls.size(); ++i) {
                                if (i) body << ",";
                                body << "{\"id\":\"call_" << cid << "_" << i
                                     << "\",\"type\":\"function\",\"function\":{\"name\":\""
                                     << json_escape(proc_calls[i].name) << "\",\"arguments\":\""
                                     << json_escape(proc_calls[i].arguments) << "\"}}";
                            }
                            body << "]";
                        }
                        body << "},\"finish_reason\":\"" << reason_str << "\"}],\"usage\":{\"prompt_tokens\":" << P
                             << ",\"completion_tokens\":" << gen.size()
                             << ",\"total_tokens\":" << (P + gen.size())
                             << ",\"prompt_tokens_details\":{\"cached_tokens\":" << reuse_len << "}}"
                             << ",\"prefix_reused\":" << (prefix_reused ? "true" : "false")
                             << ",\"token_ids\":[";
                        for (std::size_t i = 0; i < gen.size(); ++i) body << (i ? "," : "") << gen[i];
                        body << "]}";
                        conn_send_json(conn, 200, body.str(), std::string("X-Prefix-Reused: ") + reused_str + "\r\n");
                    }
                    std::fprintf(stderr, "[serve] req#%llu prompt=%u reuse=%u suffix=%u max_tokens=%d stream=%d gen=%zu ttft=%.1fms finish=%s client_disconnected=%d stop_seqs=%zu sampling=greedy\n",
                                 (unsigned long long)cid, P, reuse_len, suffix_len, max_tokens, stream ? 1 : 0, gen.size(), ttft_ms,
                                 reason_str, send_failed ? 1 : 0, stop_strings.size());
                    std::fflush(stderr);
                    return;
                }
                conn_send_json(conn, 404, json_error("unknown endpoint: " + path));
            };

            std::signal(SIGPIPE, SIG_IGN);
            const int srv = ::socket(AF_INET, SOCK_STREAM, 0);
            if (srv < 0) throw std::runtime_error("socket() failed");
            const int one = 1;
            ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
            sockaddr_in sa{};
            sa.sin_family = AF_INET;
            sa.sin_port = htons(static_cast<uint16_t>(serve_port));
            if (::inet_pton(AF_INET, bind_addr.c_str(), &sa.sin_addr) != 1) {
                ::close(srv);
                throw std::runtime_error("Invalid --bind address: " + bind_addr);
            }
            if (::bind(srv, reinterpret_cast<sockaddr*>(&sa), sizeof(sa)) < 0) {
                const std::string err = std::strerror(errno);
                ::close(srv);
                throw std::runtime_error("bind() failed: " + err);
            }
            if (::listen(srv, 16) < 0) {
                ::close(srv);
                throw std::runtime_error("listen() failed");
            }
            {
                const int fl = ::fcntl(srv, F_GETFL, 0);
                if (fl >= 0) ::fcntl(srv, F_SETFL, fl | O_NONBLOCK);
            }
            if (mtp.loaded && adaptive_k)
                std::fprintf(stderr, "[serve] MTP speculative decode ENABLED: %s | draft_k=adaptive(1..2, thr=%.2f) | gdn_slots=%u | prefix snapshot includes MTP head state\n",
                             mtp_path.c_str(), adapt_thresh, n_gdn_slots);
            else if (mtp.loaded)
                std::fprintf(stderr, "[serve] MTP speculative decode ENABLED: %s | draft_k=%u | gdn_slots=%u | prefix snapshot includes MTP head state\n",
                             mtp_path.c_str(), draft_k, n_gdn_slots);
            std::fprintf(stderr, "[serve] listening on http://%s:%d (loopback-only) | model=%s | max_seq=%u | body_cap=%zuMiB | decode=%s | OpenAI-compatible greedy SSE\n",
                         bind_addr.c_str(), serve_port, model_id.c_str(), max_seq,
                         kMaxBodyBytes >> 20, mtp.loaded ? "mtp" : "base");
            std::fflush(stderr);

            // ---------------------------------------------------------------
            // W6: decoupled socket I/O thread (poll + non-blocking fds). It owns
            // accept/read/incremental-HTTP parse/flush/close/disconnect detection and
            // pushes parsed requests to the worker; the Metal worker only appends
            // response/SSE bytes to `conn->out` and never blocks on socket writes.
            // ---------------------------------------------------------------
            struct IoShared {
                std::mutex mtx;
                std::condition_variable cv;
                std::deque<std::pair<std::shared_ptr<ServeConn>, HttpRequest>> pending;
            };
            IoShared io;
            int io_wake[2] = {-1, -1};
            if (::pipe(io_wake) != 0) throw std::runtime_error("pipe() for server I/O wake failed");
            for (int k = 0; k < 2; ++k) {
                const int fl = ::fcntl(io_wake[k], F_GETFL, 0);
                if (fl >= 0) ::fcntl(io_wake[k], F_SETFL, fl | O_NONBLOCK);
            }
            std::thread io_thread([&]() {
                std::vector<std::shared_ptr<ServeConn>> conns;
                conns.reserve(64);
                auto err_reply = [&](std::shared_ptr<ServeConn>& c, int st, const std::string& msg) {
                    const std::string resp = json_http_response(st, json_error(msg));
                    {
                        std::lock_guard<std::mutex> lk(c->omtx);
                        c->out += resp;
                        c->worker_done = true;
                        c->close_after_flush = true;
                    }
                    if (c->wake_w >= 0) { const char b = 1; const ssize_t r = ::write(c->wake_w, &b, 1); (void)r; }
                };
                auto close_fd = [&](std::shared_ptr<ServeConn>& c) {
                    if (c->fd >= 0) { ::close(c->fd); c->fd = -1; }
                };
                auto mark_gone = [&](std::shared_ptr<ServeConn>& c) {
                    c->peer_gone.store(true);
                    c->cancel.store(true);
                    close_fd(c);
                    io.cv.notify_all();
                };
                auto try_parse = [&](std::shared_ptr<ServeConn>& c) -> int {
                    // returns: 1 = complete request, 0 = need more bytes, -1 = error/invalid (response queued)
                    if (!c->headers_parsed) {
                        const std::size_t he = c->inbuf.find("\r\n\r\n");
                        if (he == std::string::npos) {
                            if (c->inbuf.size() > kMaxHeaderBytes) {
                                err_reply(c, 431, "request headers too large or too many");
                                c->parse_done = true;
                                return -1;
                            }
                            return 0;
                        }
                        if (he > kMaxHeaderBytes) {
                            err_reply(c, 431, "request headers too large or too many");
                            c->parse_done = true;
                            return -1;
                        }
                        std::size_t clen = 0;
                        bool want100 = false;
                        const int st = parse_http_head(c->inbuf.substr(0, he), c->req, clen, want100);
                        if (st != HR_OK) {
                            if (st == HR_TOO_LARGE)
                                err_reply(c, 413, "request body too large: Content-Length exceeds " +
                                                  std::to_string(kMaxBodyBytes >> 20) + " MiB cap");
                            else if (st == HR_UNSUPPORTED)
                                err_reply(c, 501, "Transfer-Encoding (including chunked) is not supported; send a Content-Length body");
                            else if (st == HR_HEADERS_TOO_LARGE)
                                err_reply(c, 431, "request headers too large or too many");
                            else
                                err_reply(c, 400, "malformed HTTP request (bad request line or Content-Length)");
                            c->parse_done = true;
                            return -1;
                        }
                        c->content_len = clen;
                        c->head_end = he + 4;
                        c->headers_parsed = true;
                        if (want100 && clen > 0 && !c->sent_100) {
                            {
                                std::lock_guard<std::mutex> lk(c->omtx);
                                c->out += "HTTP/1.1 100 Continue\r\n\r\n";
                            }
                            c->sent_100 = true;
                        }
                    }
                    const std::size_t have = (c->inbuf.size() > c->head_end) ? (c->inbuf.size() - c->head_end) : 0;
                    if (have >= c->content_len) {
                        c->req.body.assign(c->inbuf, c->head_end, c->content_len);
                        c->inbuf.clear();
                        c->parse_done = true;
                        return 1;
                    }
                    return 0;
                };
                for (;;) {
                    std::vector<struct pollfd> pfds;
                    std::vector<std::shared_ptr<ServeConn>> act;
                    pfds.reserve(conns.size() + 2);
                    act.reserve(conns.size());
                    pfds.push_back({srv, POLLIN, 0});
                    pfds.push_back({io_wake[0], POLLIN, 0});
                    for (const auto& c : conns) {
                        if (c->fd < 0) continue;
                        short ev = POLLIN;
                        { std::lock_guard<std::mutex> lk(c->omtx); if (!c->out.empty()) ev |= POLLOUT; }
                        pfds.push_back({c->fd, ev, 0});
                        act.push_back(c);
                    }
                    const int pr = ::poll(pfds.data(), pfds.size(), 100);
                    if (pr < 0) { if (errno == EINTR) continue; break; }
                    if (pfds[0].revents & POLLIN) {
                        for (;;) {
                            sockaddr_in ca{};
                            socklen_t cl = sizeof(ca);
                            const int cfd = ::accept(srv, reinterpret_cast<sockaddr*>(&ca), &cl);
                            if (cfd < 0) { if (errno == EINTR) continue; break; }
                            const int fl = ::fcntl(cfd, F_GETFL, 0);
                            if (fl >= 0) ::fcntl(cfd, F_SETFL, fl | O_NONBLOCK);
#ifdef SO_NOSIGPIPE
                            const int nsp = 1;
                            ::setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &nsp, sizeof(nsp));
#endif
                            auto c = std::make_shared<ServeConn>();
                            c->fd = cfd;
                            c->wake_w = io_wake[1];
                            conns.push_back(std::move(c));
                        }
                    }
                    if (pfds[1].revents & POLLIN) {
                        char tmp[256];
                        while (::read(io_wake[0], tmp, sizeof(tmp)) > 0) {}
                    }
                    for (std::size_t i = 0; i < act.size(); ++i) {
                        const int rev = pfds[2 + i].revents;
                        if (!rev) continue;
                        auto& c = act[i];
                        if (c->fd < 0) continue;
                        if (rev & (POLLERR | POLLNVAL)) { mark_gone(c); continue; }
                        if (rev & POLLIN) {
                            if (!c->parse_done) {
                                for (;;) {
                                    char tmp[16384];
                                    const ssize_t n = ::recv(c->fd, tmp, sizeof(tmp), 0);
                                    if (n > 0) {
                                        c->inbuf.append(tmp, std::size_t(n));
                                        if (c->inbuf.size() > kMaxHeaderBytes + kMaxBodyBytes + 65536u) {
                                            mark_gone(c);
                                            break;
                                        }
                                        const int r = try_parse(c);
                                        if (r < 0) break;
                                        if (r == 1) {
                                            std::string rpath = c->req.path;
                                            const std::size_t qp = rpath.find('?');
                                            if (qp != std::string::npos) rpath = rpath.substr(0, qp);
                                            if (rpath == "/v1/async_reasoning/inject" && c->req.method == "POST") {
                                                std::string itext, itgt = ar_inject_target_default;
                                                try {
                                                    const JVal jr = JsonParser(c->req.body).parse();
                                                    if (const JVal* tv = jr.get("text"); tv && tv->type == JVal::STR) itext = tv->str;
                                                    if (const JVal* gv = jr.get("target"); gv && gv->type == JVal::STR && !gv->str.empty()) itgt = gv->str;
                                                } catch (...) {}
                                                if (!itext.empty()) ar_serve_queue.push(std::move(itext), std::move(itgt));
                                                const std::string resp = json_http_response(200, "{\"status\":\"queued\"}");
                                                {
                                                    std::lock_guard<std::mutex> lk(c->omtx);
                                                    c->out += resp;
                                                    c->worker_done = true;
                                                    c->close_after_flush = true;
                                                }
                                                break;
                                            }
                                            {
                                                std::lock_guard<std::mutex> lk(io.mtx);
                                                io.pending.emplace_back(c, c->req);
                                            }
                                            io.cv.notify_all();
                                            break;
                                        }
                                    } else if (n == 0) {
                                        mark_gone(c);
                                        break;
                                    } else {
                                        if (errno == EINTR) continue;
                                        if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                                        mark_gone(c);
                                        break;
                                    }
                                }
                            } else {
                                // Request already complete: detect peer close while worker streams.
                                char pb = 0;
                                const ssize_t n = ::recv(c->fd, &pb, 1, MSG_PEEK);
                                if (n == 0) mark_gone(c);
                                else if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) mark_gone(c);
                            }
                        }
                        if (c->fd >= 0 && (rev & POLLHUP)) {
                            bool has_out = false;
                            { std::lock_guard<std::mutex> lk(c->omtx); has_out = !c->out.empty(); }
                            if (!has_out) mark_gone(c);
                        }
                    }
                    // Flush responses/SSE buffered by the worker; close when done.
                    for (auto& c : conns) {
                        if (c->fd < 0) continue;
                        bool fail = false, close_now = false;
                        {
                            std::lock_guard<std::mutex> lk(c->omtx);
                            std::size_t off = 0;
                            while (off < c->out.size()) {
                                const ssize_t n = ::send(c->fd, c->out.data() + off, c->out.size() - off, 0);
                                if (n > 0) off += std::size_t(n);
                                else if (n < 0 && errno == EINTR) continue;
                                else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) break;
                                else { fail = true; break; }
                            }
                            if (off > 0) c->out.erase(0, off);
                            if (!fail && c->worker_done && c->out.empty()) close_now = true;
                        }
                        if (fail) {
                            c->peer_gone.store(true);
                            c->cancel.store(true);
                            close_fd(c);
                            io.cv.notify_all();
                        } else if (close_now) {
                            close_fd(c);
                        }
                    }
                    conns.erase(std::remove_if(conns.begin(), conns.end(),
                                               [](const std::shared_ptr<ServeConn>& c) { return c->fd < 0; }),
                                conns.end());
                }
            });
            io_thread.detach();

            // Legacy single-slot worker: one queued request at a time; compute path and
            // responses/log format are byte-identical to the pre-W6 server. The I/O thread
            // decouples socket writes/reads and sets conn->cancel on disconnect.
            if (!scheduler_mode) {
                for (;;) {
                    std::pair<std::shared_ptr<ServeConn>, HttpRequest> item;
                    {
                        std::unique_lock<std::mutex> lk(io.mtx);
                        io.cv.wait(lk, [&] { return !io.pending.empty(); });
                        item = std::move(io.pending.front());
                        io.pending.pop_front();
                    }
                    auto conn = item.first;
                    if (conn->cancel.load()) { conn_finish(conn.get()); continue; }
                    const bool is_gen = item.second.path.rfind("/v1/chat/completions", 0) == 0 ||
                                        item.second.path.rfind("/v1/async_reasoning/completions", 0) == 0;
                    if (is_gen) stat_active_slots.store(1);
                    try {
                        handle_http(conn.get(), item.second);
                    } catch (const std::exception& ex) {
                        conn_send_json(conn.get(), 400, json_error(ex.what()));
                    }
                    if (is_gen) stat_active_slots.store(0);
                    conn_finish(conn.get());
                }
            } else {
                // ============================================================
                // W6 scheduler: N independent resident sequence slots sharing
                // read-only weights, LRU forkable in-RAM prefix snapshot pool,
                // non-blocking I/O thread, round-robin one-quantum stepping.
                // ============================================================
                struct GenSpec {
                    std::vector<uint32_t> prompt_ids;
                    uint32_t P = 0;
                    int max_tokens = 64;
                    bool stream = false;
                    bool include_usage = false;
                    std::vector<std::string> stop_strings;
                    std::vector<std::string> text_stops;  // non-digit stop strings (tokenizer path)
                    std::vector<JVal> tool_schema;        // active tools (owned copies of request objects)
                    bool tools_prompt_enabled = false;
                    bool tool_parse_enabled = false;
                };
                struct SchedJob {
                    std::shared_ptr<ServeConn> conn;
                    GenSpec spec;
                    uint32_t P = 0;
                    uint32_t reuse_len = 0, suffix_len = 0;
                    bool prefix_reused = false;
                    uint64_t cid = 0;
                    std::string cmpl_id;
                    long long created = 0;
                    const char* reused_str = "0";
                    uint32_t cur = 0;
                    uint32_t pos = 0;
                    double ttft_ms = 0.0, mtp_pf_ms = 0.0;
                    std::vector<uint32_t> gen;
                    std::string stream_pending;
                    bool send_failed = false;
                    bool stopped = false;
                    const char* finish_reason = "stop";
                    bool logged = false;
                    std::vector<uint8_t> restored_last_hidden;
                    std::vector<uint8_t> snap_last_hidden;
                    // W7-T2: per-job final-norm hidden rows captured right after each prefill
                    // slice (row [0, suffix_len)). The shared norm_buf is reused by other slots'
                    // interleaved prefill/decode steps, so the MTP head prefill must not read it
                    // back later (stale rows corrupted MTP draft KV -> adaptive-K variation ->
                    // near-tie token flips on concurrently decoded streams).
                    std::vector<uint8_t> hiddens;
                    bool pf_started = false, pf_done = false, use_slicing = false, slice_ab_mpp = false;
                    uint32_t pf_consumed = 0;
                    bool post_done = false;
                    id<MTLBuffer> dec_ring = nil;
                    uint32_t* dec_rp = nullptr;
                    struct SchedInflight { id<MTLCommandBuffer> cb; int step; };
                    std::vector<SchedInflight> inflight;
                    std::size_t head = 0;
                    int issued = 0;
                    int dec_cap = 0;
                    double mtp_rgpu_ms = 0.0;
                    uint32_t mtp_rounds = 0, mtp_accepted = 0, mtp_drafted = 0;
                    uint32_t drafts[3] = {0, 0, 0};
                    bool in_mtp_fallback = false;
                    bool needs_rearm = false;  // base pipeline must be re-primed after a batched step
                    // W6-T3 tools/stop output filter (mirrors legacy handle_http path).
                    bool proc_active = false;
                    ToolOutputProcessor proc;
                    std::vector<const JVal*> tool_ptrs;
                    std::string proc_content;
                    std::vector<ToolCallOut> proc_calls;
                    long long proc_token_id = -1;
                    bool proc_token_id_sent = false;
                };
                struct PoolEntry {
                    uint32_t format = 0;
                    uint64_t fp = 0;
                    uint64_t tick = 0;
                    uint32_t hits = 0;  // fork/exact-match reuse count (protects shared prefixes from LRU eviction)
                    std::vector<uint32_t> prompt_ids;
                    uint32_t len = 0;
                    uint32_t next_token = 0;
                    std::size_t bytes = 0;
                    std::vector<uint8_t> last_hidden;
                    id<MTLBuffer> kv_k = nil, kv_v = nil;
                    id<MTLBuffer> gdn_conv = nil, gdn_ssm = nil;
                    id<MTLBuffer> mtp_k = nil, mtp_v = nil;
                };
                struct SchedSlot {
                    bool busy = false;
                    std::shared_ptr<ServeConn> conn;
                    std::unique_ptr<SchedJob> job;
                    // Absolute GDN pool slot holding this sequence's current conv/SSM state
                    // (resident base = slot index s; may temporarily be an MTP scratch slot
                    // in [n_resident_slots, n_gdn_slots) while this slot runs solo MTP).
                    uint32_t gdn_local = 0;
                    uint32_t gdn_alt = 0;   // W7-T3 batched-MTP rollback snapshot slot
                    id<MTLBuffer> mtp_k = nil, mtp_v = nil, mtp_seed_hidden = nil;
                    uint32_t mtp_pos = 0, mtp_seed_token = 0;
                    float mtp_seed_margin = 0.0f;
                    bool mtp_has_seed = false;
                };

                const uint32_t n_slots = uint32_t(serve_slots);
                const bool pool_on = pool_mode && pool_capacity > 0;
                const uint64_t model_fp = pool_on ? model_fingerprint(model_path, hdr) : 0ull;
                std::vector<uint32_t> linear_layers, full_layers;
                for (uint32_t i = 0; i < hdr.num_layers; ++i) {
                    if (layers[i].is_linear) linear_layers.push_back(i);
                    else full_layers.push_back(i);
                }
                std::vector<SchedSlot> slots(n_slots);
                for (uint32_t s = 0; s < n_slots; ++s) {
                    auto& sl = slots[s];
                    sl.gdn_local = s;  // unified global GDN layout: resident base = slot index
                    sl.gdn_alt = gdn_alt_base + s;
                    // FullAttn KV lives in the unified slot-major layers[i].k_cache/v_cache
                    // ([n_resident_slots][max_seq+128][nkv][hd]); bind_slot() addresses slot s
                    // by byte offset (solo path) or b_slots (batched path) - no per-slot copies.
                    if (mtp.loaded) {
                        if (s == 0u) {
                            sl.mtp_k = mtp.k_cache;
                            sl.mtp_v = mtp.v_cache;
                            sl.mtp_seed_hidden = mtp.seed_hidden;
                        } else {
                            const std::size_t mkv = std::size_t(max_seq) * mtp.nkv * mtp.hd * 2u;
                            const std::size_t seedb = std::size_t(D) * 2u;
                            sl.mtp_k = mk(mkv);
                            sl.mtp_v = mk(mkv);
                            sl.mtp_seed_hidden = mk(seedb);
                            std::memset(sl.mtp_k.contents, 0, mkv);
                            std::memset(sl.mtp_v.contents, 0, mkv);
                        }
                    }
                }
                std::vector<std::unique_ptr<PoolEntry>> pool_entries;
                uint64_t pool_tick = 0, pool_bytes_total = 0;
                int active_count = 0;

                int bound_slot = -1;
                auto save_bound_scalars = [&]() {
                    if (bound_slot < 0) return;
                    auto& sl = slots[bound_slot];
                    if (!linear_layers.empty())
                        sl.gdn_local = layers[linear_layers[0]].cur_slot;  // absolute pool slot
                    if (mtp.loaded) {
                        sl.mtp_pos = mtp.mtp_pos;
                        sl.mtp_seed_token = mtp.seed_token;
                        sl.mtp_seed_margin = mtp.seed_margin;
                        sl.mtp_has_seed = mtp.has_seed;
                    }
                };
                auto bind_slot = [&](int s) {
                    if (bound_slot == s) return;
                    save_bound_scalars();
                    bound_slot = s;
                    gdn_slot_base = 0u;
                    auto& sl = slots[s];
                    // Unified slot-major KV: solo paths (prefill/MTP/base decode) address
                    // resident slot s through solo_slot*kv_slice_bytes (enc_q35_attn kv_off);
                    // batched paths pass b_slots explicitly. GDN state pointer = absolute slot.
                    solo_slot = uint32_t(s);
                    for (uint32_t i = 0; i < hdr.num_layers; ++i) {
                        if (layers[i].is_linear) {
                            layers[i].cur_slot = sl.gdn_local;
                        }
                    }
                    if (mtp.loaded) {
                        mtp.k_cache = sl.mtp_k;
                        mtp.v_cache = sl.mtp_v;
                        mtp.seed_hidden = sl.mtp_seed_hidden;
                        mtp.mtp_pos = sl.mtp_pos;
                        mtp.seed_token = sl.mtp_seed_token;
                        mtp.seed_margin = sl.mtp_seed_margin;
                        mtp.has_seed = sl.mtp_has_seed;
                    }
                };
                auto force_bind = [&](uint32_t s) {
                    if (bound_slot == int(s)) bound_slot = -1;
                    bind_slot(int(s));
                };

                auto parse_chat_spec = [&](ServeConn* conn, const HttpRequest& req, GenSpec& spec) -> bool {
                    const JVal root = JsonParser(req.body).parse();
                    auto extract_content = [](const JVal* c) -> std::string {
                        if (!c) return std::string();
                        std::string text;
                        if (c->type == JVal::STR) {
                            text = c->str;
                        } else if (c->type == JVal::ARR) {
                            for (const auto& part : c->arr) {
                                if (part.type == JVal::STR) text += part.str;
                                else if (part.type == JVal::OBJ) {
                                    if (const JVal* t = part.get("text"); t && t->type == JVal::STR) text += t->str;
                                }
                            }
                        }
                        return text;
                    };
                    std::vector<uint32_t> prompt_ids;
                    std::vector<JVal> active_tool_copies;
                    bool tools_prompt_enabled = false;
                    bool tool_parse_enabled = false;
                    const JVal* pids = root.get("prompt_ids");
                    if (pids && pids->type == JVal::ARR) {
                        prompt_ids = json_ids_array(*pids);
                    } else if (const JVal* msgs = root.get("messages"); msgs && msgs->type == JVal::ARR) {
                        // --- W6-T3 tools / tool_choice validation + prompt selection (parity with
                        // the legacy server path; long-lived schema copies stored in GenSpec) ---
                        std::vector<const JVal*> active_tools;
                        bool tools_is_array = true;
                        if (const JVal* tv = root.get("tools"); tv && tv->type != JVal::NUL) {
                            if (tv->type != JVal::ARR) { tools_is_array = false; }
                            else {
                                for (const auto& t : tv->arr) {
                                    if (t.type != JVal::OBJ) { tools_is_array = false; break; }
                                    active_tools.push_back(&t);
                                }
                            }
                        }
                        std::vector<const JVal*> request_tools = active_tools;
                        active_tools.clear();
                        enum { TC_AUTO, TC_NONE, TC_REQUIRED, TC_NAMED } tc_mode = TC_AUTO;
                        std::string tc_name;
                        if (const JVal* tc = root.get("tool_choice"); tc && tc->type != JVal::NUL) {
                            if (tc->type == JVal::STR) {
                                if (tc->str == "auto") tc_mode = TC_AUTO;
                                else if (tc->str == "none") tc_mode = TC_NONE;
                                else if (tc->str == "required") tc_mode = TC_REQUIRED;
                                else throw std::runtime_error("invalid tool_choice: " + tc->str);
                            } else if (tc->type == JVal::OBJ) {
                                const JVal* fn = tc->get("function");
                                const JVal* nm = (fn && fn->type == JVal::OBJ) ? fn->get("name") : tc->get("name");
                                if ((fn && fn->type != JVal::OBJ) || !nm || nm->type != JVal::STR || nm->str.empty())
                                    throw std::runtime_error("tool_choice function.name is required");
                                tc_mode = TC_NAMED;
                                tc_name = nm->str;
                            } else {
                                throw std::runtime_error("tool_choice must be 'auto'|'none'|'required' or a function object");
                            }
                        }
                        auto tool_fn_name_of = [](const JVal* t) -> std::string {
                            if (!t || t->type != JVal::OBJ) return std::string();
                            const JVal* fn = t->get("function");
                            if (!fn || fn->type != JVal::OBJ) return std::string();
                            const JVal* nm = fn->get("name");
                            return (nm && nm->type == JVal::STR) ? nm->str : std::string();
                        };
                        if (tc_mode == TC_NAMED) {
                            for (const JVal* t : request_tools)
                                if (tool_fn_name_of(t) == tc_name) active_tools.push_back(t);
                            if (active_tools.empty())
                                throw std::runtime_error("tool_choice function not found in tools: " + tc_name);
                        } else if (tc_mode != TC_NONE) {
                            active_tools = request_tools;
                        }
                        bool has_tool_messages = false;
                        for (const auto& m : msgs->arr) {
                            if (m.type != JVal::OBJ) continue;
                            const JVal* r = m.get("role");
                            if (r && r->type == JVal::STR && r->str == "tool") has_tool_messages = true;
                            if (r && r->type == JVal::STR && r->str == "assistant") {
                                const JVal* tcs = m.get("tool_calls");
                                if (tcs && tcs->type == JVal::ARR && !tcs->arr.empty()) has_tool_messages = true;
                            }
                        }
                        if (!tools_is_array) throw std::runtime_error("tools must be an array of function objects");
                        tools_prompt_enabled = !active_tools.empty() && tc_mode != TC_NONE;
                        tool_parse_enabled = tools_prompt_enabled;
                        if (!tok.loaded && (tools_prompt_enabled || !request_tools.empty() || tc_mode == TC_NAMED ||
                                            tc_mode == TC_REQUIRED || has_tool_messages)) {
                            throw std::runtime_error("--tokenizer is required for tools/tool_choice/tool messages");
                        }
                        if (tok.loaded) {
                            bool thinking = true;
                            if (const JVal* et = root.get("enable_thinking"); et && et->type == JVal::BOOL) thinking = et->b;
                            else if (const JVal* tmp = root.get("chat_template_kwargs"); tmp && tmp->type == JVal::OBJ) {
                                if (const JVal* et = tmp->get("enable_thinking"); et && et->type == JVal::BOOL) thinking = et->b;
                            }
                            std::string reasoning_effort = "xhigh";
                            if (const JVal* re = root.get("reasoning_effort"); re && re->type == JVal::STR)
                                reasoning_effort = re->str;
                            else if (const JVal* tmp = root.get("chat_template_kwargs"); tmp && tmp->type == JVal::OBJ) {
                                if (const JVal* re = tmp->get("reasoning_effort"); re && re->type == JVal::STR)
                                    reasoning_effort = re->str;
                            }
                            std::string reasoning_instructions;
                            if (tools_prompt_enabled && thinking) {
                                if (reasoning_effort == "xhigh")
                                    reasoning_instructions =
                                        "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
                                else if (reasoning_effort == "low")
                                    reasoning_instructions =
                                        "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.";
                                else if (reasoning_effort != "medium")
                                    throw std::runtime_error("Unexpected reasoning effort " + reasoning_effort +
                                                             ". Supported types are xhigh (default), medium, and low.");
                            }
                            auto role_of = [](const JVal& m) -> std::string {
                                if (m.type != JVal::OBJ) return std::string();
                                const JVal* r = m.get("role");
                                return (r && r->type == JVal::STR) ? r->str : std::string();
                            };
                            std::string chat;
                            const auto& arr = msgs->arr;
                            auto append_msg = [&](std::size_t mi, bool tools_branch) {
                                const JVal& m = arr[mi];
                                if (m.type != JVal::OBJ) return;
                                const std::string role = role_of(m);
                                const std::string text = trim_ws_ascii(extract_content(m.get("content")));
                                if (role == "system" || role == "user") {
                                    if (role == "system" && tools_branch)
                                        throw std::runtime_error("System message must be at the beginning.");
                                    chat += "<|im_start|>" + role + "\n" + text + "<|im_end|>\n";
                                } else if (role == "assistant") {
                                    std::string reasoning;
                                    if (const JVal* rc = m.get("reasoning_content"); rc && rc->type == JVal::STR)
                                        reasoning = trim_ws_ascii(rc->str);
                                    chat += "<|im_start|>assistant\n<think>\n" + reasoning +
                                            "\n</think>\n\n" + text;
                                    chat += render_assistant_tool_calls(m.get("tool_calls"), !text.empty());
                                    chat += "<|im_end|>\n";
                                } else if (role == "tool") {
                                    const bool prev_tool = (mi > 0 && role_of(arr[mi - 1]) == "tool");
                                    const bool next_tool = (mi + 1 < arr.size() && role_of(arr[mi + 1]) == "tool");
                                    if (!prev_tool) chat += "<|im_start|>user";
                                    chat += "\n<tool_response>\n" + text + "\n</tool_response>";
                                    if (!next_tool) chat += "<|im_end|>\n";
                                } else {
                                    throw std::runtime_error("Unexpected message role: " + role);
                                }
                            };
                            if (tools_prompt_enabled) {
                                chat += "<|im_start|>system\n";
                                if (!reasoning_instructions.empty()) chat += reasoning_instructions + "\n\n";
                                chat += "# Tools\n\nYou have access to the following functions:\n\n<tools>";
                                for (const JVal* t : active_tools) {
                                    chat += "\n";
                                    chat += py_tojson(*t, true, true);
                                }
                                chat += "\n</tools>";
                                chat += kQwenToolsInstruction;
                                std::size_t start = 0;
                                if (!arr.empty() && arr[0].type == JVal::OBJ && role_of(arr[0]) == "system") {
                                    const std::string sc = trim_ws_ascii(extract_content(arr[0].get("content")));
                                    if (!sc.empty()) chat += "\n\n" + sc;
                                    start = 1;
                                }
                                chat += "<|im_end|>\n";
                                for (std::size_t mi = start; mi < arr.size(); ++mi) append_msg(mi, true);
                            } else {
                                for (std::size_t mi = 0; mi < arr.size(); ++mi) append_msg(mi, false);
                            }
                            chat += "<|im_start|>assistant\n";
                            chat += thinking ? "<think>\n" : "<think>\n\n</think>\n\n";
                            prompt_ids = tok.encode(chat);
                        } else {
                            for (const auto& m : msgs->arr) {
                                if (m.type != JVal::OBJ) continue;
                                const JVal* c = m.get("content");
                                if (!c) continue;
                                const std::string text = extract_content(c);
                                if (!prompt_ids.empty()) prompt_ids.push_back(999u);
                                for (unsigned char ch : text) prompt_ids.push_back(1000u + uint32_t(ch));
                            }
                        }
                        for (const JVal* t : active_tools) active_tool_copies.push_back(*t);
                    } else if (const JVal* pr = root.get("prompt"); pr && pr->type == JVal::STR) {
                        if (tok.loaded) {
                            prompt_ids = tok.encode(pr->str);
                        } else {
                            for (unsigned char ch : pr->str) prompt_ids.push_back(1000u + uint32_t(ch));
                        }
                    }
                    if (prompt_ids.empty()) {
                        conn_send_json(conn, 400, json_error("empty prompt: provide prompt_ids or messages"));
                        return false;
                    }
                    const uint32_t P = uint32_t(prompt_ids.size());
                    if (P > max_seq) {
                        conn_send_json(conn, 400, json_error("prompt length exceeds max_seq"));
                        return false;
                    }
                    for (uint32_t id : prompt_ids) {
                        if (id >= V) {
                            conn_send_json(conn, 400, json_error("prompt token id out of range (must be < vocab " +
                                                                 std::to_string(V) + "): " + std::to_string(id)));
                            return false;
                        }
                    }
                    const JVal* temp_v = root.get("temperature");
                    const JVal* topp_v = root.get("top_p");
                    if ((temp_v && temp_v->type == JVal::NUM && !std::isfinite(temp_v->num)) ||
                        (topp_v && topp_v->type == JVal::NUM && !std::isfinite(topp_v->num))) {
                        conn_send_json(conn, 400, json_error("non-finite sampling parameter"));
                        return false;
                    }
                    int max_tokens = max_new;
                    const JVal* mct = root.get("max_completion_tokens");
                    if (const JVal* mt = mct ? mct : root.get("max_tokens"); mt) {
                        const char* mt_name = mct ? "max_completion_tokens" : "max_tokens";
                        if (mt->type == JVal::NUM) {
                            if (!std::isfinite(mt->num)) {
                                conn_send_json(conn, 400, json_error(std::string("non-finite ") + mt_name));
                                return false;
                            }
                            const double clamped = std::clamp(std::floor(mt->num), 1.0, 1000000.0);
                            max_tokens = int(clamped);
                        } else if (mt->type != JVal::NUL) {
                            conn_send_json(conn, 400, json_error(std::string(mt_name) + " must be a number"));
                            return false;
                        }
                    }
                    const int max_possible = int(max_seq - P) + 1;
                    max_tokens = std::clamp(max_tokens, 1, std::max(1, max_possible));
                    bool stream = false;
                    if (const JVal* st = root.get("stream"); st && st->type == JVal::BOOL) stream = st->b;
                    bool include_usage = false;
                    if (const JVal* so = root.get("stream_options"); so && so->type == JVal::OBJ) {
                        if (const JVal* iu = so->get("include_usage"); iu && iu->type == JVal::BOOL)
                            include_usage = iu->b;
                    }
                    std::vector<std::string> stop_strings;
                    if (const JVal* sp = root.get("stop"); sp && sp->type != JVal::NUL) {
                        auto add_stop = [&](const JVal& e) -> bool {
                            if (e.type != JVal::STR) return false;
                            if (e.str.size() > 64u || stop_strings.size() >= 32u) return false;
                            stop_strings.push_back(e.str);
                            return true;
                        };
                        bool stop_ok = true;
                        if (sp->type == JVal::STR) stop_ok = add_stop(*sp);
                        else if (sp->type == JVal::ARR) {
                            for (const auto& e : sp->arr) if (!add_stop(e)) { stop_ok = false; break; }
                        } else stop_ok = false;
                        if (!stop_ok) {
                            conn_send_json(conn, 400, json_error("invalid stop: expected string or array of strings (max 32, 64 chars)"));
                            return false;
                        }
                    }
                    spec.prompt_ids = std::move(prompt_ids);
                    spec.P = P;
                    spec.max_tokens = max_tokens;
                    spec.stream = stream;
                    spec.include_usage = include_usage;
                    spec.stop_strings = std::move(stop_strings);
                    spec.text_stops.clear();
                    if (tok.loaded)
                        for (const auto& s : spec.stop_strings)
                            if (!s.empty() && !is_ascii_digits(s)) spec.text_stops.push_back(s);
                    spec.tool_schema = std::move(active_tool_copies);
                    spec.tools_prompt_enabled = tools_prompt_enabled;
                    spec.tool_parse_enabled = tool_parse_enabled;
                    return true;
                };
                auto stop_match_spec = [&](const GenSpec& spec, uint32_t tk) -> bool {
                    if (spec.stop_strings.empty()) return false;
                    const std::string ts = std::to_string(tk);
                    for (const auto& s : spec.stop_strings) {
                        if (s == ts) return true;
                        if (!s.empty() && s.size() <= 10u) {
                            bool digits = true, fits = true;
                            unsigned long long v = 0;
                            for (char ch : s) {
                                if (ch < '0' || ch > '9') { digits = false; break; }
                                v = v * 10u + static_cast<unsigned long long>(ch - '0');
                                if (v > 4294967295ULL) { fits = false; break; }
                            }
                            if (digits && fits && static_cast<uint32_t>(v) == tk) return true;
                        }
                    }
                    return false;
                };
                auto is_stop_eos_l = [&](uint32_t tk) -> bool {
                    return tk == hdr.eos_token_id || (tok.loaded && tok.im_end_id != 0u && tk == tok.im_end_id);
                };

                auto proc_make_chunk = [&](SchedJob& job, const std::string& delta_json) -> std::string {
                    std::string tid;
                    if (job.proc_token_id >= 0 && !job.proc_token_id_sent) {
                        job.proc_token_id_sent = true;
                        tid = ",\"token_id\":" + std::to_string(job.proc_token_id);
                    }
                    return "data: {\"id\":\"" + job.cmpl_id +
                        "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(job.created) +
                        ",\"model\":\"" + model_id +
                        "\",\"choices\":[{\"index\":0,\"delta\":" + delta_json +
                        ",\"finish_reason\":null}]" + tid + "}\n\n";
                };
                auto emit_token = [&](SchedJob& job, uint32_t tk) -> bool {
                    job.gen.push_back(tk);
                    if (job.proc_active) {
                        job.proc_token_id = static_cast<long long>(tk);
                        job.proc_token_id_sent = false;
                        std::string tb;
                        tok.append_token_bytes(tk, tb);
                        job.stream_pending += tb;
                        const std::string ready = utf8_take_ready(job.stream_pending, false);
                        if (!ready.empty()) job.proc.feed(ready, false);
                        if (job.spec.stream && !job.proc_token_id_sent && !job.send_failed) {
                            if (!conn_append(job.conn.get(), proc_make_chunk(job, "{\"content\":\"\"}"))) {
                                job.send_failed = true;
                                return false;
                            }
                        }
                        return !job.proc.stop_hit && !job.send_failed;
                    }
                    if (!job.spec.stream) return true;
                    std::string content_str;
                    if (tok.loaded) {
                        std::string tb;
                        tok.append_token_bytes(tk, tb);
                        job.stream_pending += tb;
                        content_str = utf8_take_ready(job.stream_pending, false);
                    } else {
                        content_str = std::to_string(tk);
                    }
                    const std::string ev = "data: {\"id\":\"" + job.cmpl_id +
                        "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(job.created) +
                        ",\"model\":\"" + model_id +
                        "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" +
                        json_escape(content_str) + "\"},\"finish_reason\":null}],\"token_id\":" +
                        std::to_string(tk) + "}\n\n";
                    if (!conn_append(job.conn.get(), ev)) { job.send_failed = true; return false; }
                    return true;
                };
                auto emit_checked = [&](SchedJob& job, uint32_t tk) -> bool {
                    if (int(job.gen.size()) >= job.spec.max_tokens) return false;
                    if (stop_match_spec(job.spec, tk) || is_stop_eos_l(tk)) { job.stopped = true; return false; }
                    if (!emit_token(job, tk)) { job.stopped = true; return false; }
                    return true;
                };
                auto send_stream_head_job = [&](SchedJob& job) {
                    if (!job.spec.stream) return;
                    std::ostringstream h;
                    h << "HTTP/1.1 200 OK\r\n"
                      << "Content-Type: text/event-stream\r\n"
                      << "Cache-Control: no-cache\r\n"
                      << "Connection: close\r\n"
                      << "X-Prefix-Reused: " << job.reused_str << "\r\n\r\n";
                    if (conn_append(job.conn.get(), h.str())) {
                        const std::string role_ev = "data: {\"id\":\"" + job.cmpl_id +
                            "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(job.created) +
                            ",\"model\":\"" + model_id +
                            "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
                        if (!conn_append(job.conn.get(), role_ev)) job.send_failed = true;
                    } else {
                        job.send_failed = true;
                    }
                };

                auto finish_job = [&](SchedJob& job) {
                    if (job.logged) return;
                    job.logged = true;
                    if (job.proc_active) {
                        job.proc_token_id = -1;
                        if (!job.spec.stream || !job.send_failed) {
                            const std::string tailb = utf8_take_ready(job.stream_pending, true);
                            if (!tailb.empty()) job.proc.feed(tailb, false);
                            job.proc.finalize();
                        }
                    }
                    if (job.send_failed) job.finish_reason = "stop";
                    else if (!job.stopped && int(job.gen.size()) >= job.spec.max_tokens) job.finish_reason = "length";
                    if (job.proc_active && !job.proc_calls.empty() && std::string(job.finish_reason) == "stop")
                        job.finish_reason = "tool_calls";
                    const char* reason_str = job.finish_reason;
                    if (mtp.loaded && job.mtp_rounds > 0u) {
                        std::fprintf(stderr,
                                     "[serve] req#%llu mtp_rounds=%u accept=%u/%u (%.1f%%) mtp_gpu=%.1fms\n",
                                     (unsigned long long)job.cid, job.mtp_rounds, job.mtp_accepted, job.mtp_drafted,
                                     job.mtp_drafted ? 100.0 * job.mtp_accepted / job.mtp_drafted : 0.0, job.mtp_rgpu_ms);
                        std::fflush(stderr);
                    }
                    if (job.spec.stream) {
                        if (!job.send_failed) {
                            auto send_or_fail = [&](const std::string& s) -> bool {
                                if (job.send_failed) return false;
                                if (!conn_append(job.conn.get(), s)) { job.send_failed = true; return false; }
                                return true;
                            };
                            if (!job.proc_active && tok.loaded && !job.stream_pending.empty()) {
                                const std::string tail = utf8_take_ready(job.stream_pending, true);
                                if (!tail.empty()) {
                                    const std::string tev = "data: {\"id\":\"" + job.cmpl_id +
                                        "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(job.created) +
                                        ",\"model\":\"" + model_id +
                                        "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" +
                                        json_escape(tail) + "\"},\"finish_reason\":null}]}\n\n";
                                    send_or_fail(tev);
                                }
                            }
                            const std::string fin = "data: {\"id\":\"" + job.cmpl_id +
                                "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(job.created) +
                                ",\"model\":\"" + model_id +
                                "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" + reason_str + "\"}],\"prefix_reused\":" +
                                (job.prefix_reused ? "true" : "false") + "}\n\n";
                            if (send_or_fail(fin) && job.spec.include_usage) {
                                const std::string usage = "data: {\"id\":\"" + job.cmpl_id +
                                    "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(job.created) +
                                    ",\"model\":\"" + model_id +
                                    "\",\"choices\":[],\"usage\":{\"prompt_tokens\":" + std::to_string(job.P) +
                                    ",\"completion_tokens\":" + std::to_string(job.gen.size()) +
                                    ",\"total_tokens\":" + std::to_string(std::size_t(job.P) + job.gen.size()) +
                                    ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(job.reuse_len) + "}}}\n\n";
                                send_or_fail(usage);
                            }
                            send_or_fail("data: [DONE]\n\n");
                        }
                    } else {
                        std::ostringstream body;
                        const bool have_tool_calls = job.proc_active && !job.proc_calls.empty();
                        body << "{\"id\":\"" << job.cmpl_id << "\",\"object\":\"chat.completion\",\"created\":"
                             << job.created << ",\"model\":\"" << model_id
                             << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":";
                        if (job.proc_active) {
                            if (have_tool_calls && job.proc_content.empty()) body << "null";
                            else body << "\"" << json_escape(job.proc_content) << "\"";
                        } else if (tok.loaded) {
                            body << "\"" << json_escape(utf8_sanitize(tok.decode_ids(job.gen))) << "\"";
                        } else {
                            body << "\"";
                            for (std::size_t i = 0; i < job.gen.size(); ++i) body << (i ? "," : "") << job.gen[i];
                            body << "\"";
                        }
                        if (have_tool_calls) {
                            body << ",\"tool_calls\":[";
                            for (std::size_t i = 0; i < job.proc_calls.size(); ++i) {
                                if (i) body << ",";
                                body << "{\"id\":\"call_" << job.cid << "_" << i
                                     << "\",\"type\":\"function\",\"function\":{\"name\":\""
                                     << json_escape(job.proc_calls[i].name) << "\",\"arguments\":\""
                                     << json_escape(job.proc_calls[i].arguments) << "\"}}";
                            }
                            body << "]";
                        }
                        body << "},\"finish_reason\":\"" << reason_str << "\"}],\"usage\":{\"prompt_tokens\":" << job.P
                             << ",\"completion_tokens\":" << job.gen.size()
                             << ",\"total_tokens\":" << (job.P + job.gen.size())
                             << ",\"prompt_tokens_details\":{\"cached_tokens\":" << job.reuse_len << "}}"
                             << ",\"prefix_reused\":" << (job.prefix_reused ? "true" : "false")
                             << ",\"token_ids\":[";
                        for (std::size_t i = 0; i < job.gen.size(); ++i) body << (i ? "," : "") << job.gen[i];
                        body << "]}";
                        conn_send_json(job.conn.get(), 200, body.str(),
                                       std::string("X-Prefix-Reused: ") + job.reused_str + "\r\n");
                    }
                    std::fprintf(stderr, "[serve] req#%llu prompt=%u reuse=%u suffix=%u max_tokens=%d stream=%d gen=%zu ttft=%.1fms finish=%s client_disconnected=%d stop_seqs=%zu sampling=greedy\n",
                                 (unsigned long long)job.cid, job.P, job.reuse_len, job.suffix_len, job.spec.max_tokens,
                                 job.spec.stream ? 1 : 0, job.gen.size(), job.ttft_ms,
                                 reason_str, job.send_failed ? 1 : 0, job.spec.stop_strings.size());
                    std::fflush(stderr);
                };

                auto serve_prefill_slice = 256u;
                bool serve_slice_explicit = false;
                if (const char* e = std::getenv("BONSAI2_SERVE_SLICE")) {
                    const int v = std::atoi(e);
                    if (v >= 0 && v < 100000) {
                        serve_prefill_slice = (v == 0) ? 0u : uint32_t(std::max(32, v));
                        serve_slice_explicit = true;
                    }
                }
                auto run_prefill_slice = [&](SchedJob& job, uint32_t row_off, uint32_t M_slice, bool is_last, uint32_t pos_base) {
                    std::memcpy(tok_buf.contents, job.spec.prompt_ids.data() + job.reuse_len + row_off,
                                std::size_t(M_slice) * 4u);
                    @autoreleasepool {
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                        enc_embed(e, tok_buf, 0, M_slice);
                        enc_fwht(e, ps, x_buf, emb_signs, x_buf, gs_buf, M_slice, D, hdr.had_block, 1u);
                        enc_layers(e, M_slice, pos_base, 0, 0u);
                        enc_norm_off(e, ps, x_buf, 0, proj_out, 0, final_norm, norm_buf,
                                     NSUInteger(row_off) * D * 2u, M_slice, D, hdr.eps);
                        if (is_last) {
                            const NSUInteger loff = NSUInteger(row_off + M_slice - 1u) * D * 2u;
                            Q35FwhtParams fp{1u, D, hdr.had_block, 0u, 1.0f / std::sqrt(float(hdr.had_block)), 0, 0, 0};
                            [e setComputePipelineState:ps.fwht];
                            [e setBuffer:norm_buf offset:loff atIndex:0]; [e setBuffer:lm_signs offset:0 atIndex:1];
                            [e setBuffer:rot_buf offset:0 atIndex:2]; [e setBuffer:gs_buf offset:0 atIndex:3];
                            [e setBytes:&fp length:sizeof(fp) atIndex:4];
                            [e dispatchThreadgroups:MTLSizeMake(D / hdr.had_block, 1, 1) threadsPerThreadgroup:MTLSizeMake(hdr.had_block >> 2, 1, 1)];
                            enc_lm_arg_m1(e, rot_buf, gs_buf, out_tok, 0);
                        }
                        [e endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        job.ttft_ms += ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
                        if (mtp.loaded) {
                            const std::size_t need = std::size_t(row_off + M_slice) * D * 2u;
                            if (job.hiddens.size() < need) job.hiddens.resize(need);
                            std::memcpy(job.hiddens.data() + std::size_t(row_off) * D * 2u,
                                        static_cast<const char*>(norm_buf.contents) + std::size_t(row_off) * D * 2u,
                                        std::size_t(M_slice) * D * 2u);
                        }
                    }
                };

                auto evict_one = [&]() {
                    if (pool_entries.empty()) return;
                    // Evict never-reused entries first (oldest tick), then true LRU among reused ones,
                    // so hot shared-prefix entries survive while agents fork and save their prompts.
                    std::size_t victim = 0;
                    for (std::size_t i = 1; i < pool_entries.size(); ++i) {
                        const auto& a = *pool_entries[i];
                        const auto& b = *pool_entries[victim];
                        const bool ah = a.hits > 0u, bh = b.hits > 0u;
                        if ((!ah && bh) || (ah == bh && a.tick < b.tick)) victim = i;
                    }
                    pool_bytes_total -= pool_entries[victim]->bytes;
                    pool_entries.erase(pool_entries.begin() + std::ptrdiff_t(victim));
                    stat_pool_entries.store(int(pool_entries.size()));
                    stat_pool_bytes.store(pool_bytes_total);
                };
                auto pool_find_match = [&](const std::vector<uint32_t>& pids) -> int {
                    int best = -1;
                    uint32_t best_len = 0;
                    for (int ei = 0; ei < int(pool_entries.size()); ++ei) {
                        auto& e = *pool_entries[ei];
                        if (e.format != cur_model_format || e.fp != model_fp) continue;
                        if (e.len == 0u || e.len > pids.size()) continue;
                        if (e.len < best_len) continue;
                        bool ok = true;
                        for (uint32_t i = 0; i < e.len; ++i)
                            if (e.prompt_ids[i] != pids[i]) { ok = false; break; }
                        if (!ok) continue;
                        if (e.len > best_len) { best = ei; best_len = e.len; }
                    }
                    return best;
                };
                auto fork_entry_to_slot = [&](const PoolEntry& e, uint32_t s) -> double {
                    if (bound_slot == int(s)) { save_bound_scalars(); bound_slot = -1; }
                    auto& sl = slots[s];
                    const std::size_t kv_row = std::size_t(hdr.nkv) * hdr.hd * 2u;
                    const std::size_t kv_layer = std::size_t(e.len) * kv_row;
                    const std::size_t mtp_kv_row_l = std::size_t(mtp.nkv) * mtp.hd * 2u;
                    const std::size_t mtp_bytes = (mtp.loaded && e.len >= 2u) ? std::size_t(e.len - 1u) * mtp_kv_row_l : 0u;
                    const uint32_t dest_gdn = s;  // unified global GDN pool: resident slot s
                    const NSUInteger kv_dst_off = NSUInteger(s) * kv_slice_bytes;
                    const auto t0 = std::chrono::steady_clock::now();
                    @autoreleasepool {
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
                        for (std::size_t fi = 0; fi < full_layers.size(); ++fi) {
                            const uint32_t i = full_layers[fi];
                            [be copyFromBuffer:e.kv_k sourceOffset:fi * kv_layer toBuffer:layers[i].k_cache
                                destinationOffset:kv_dst_off size:kv_layer];
                            [be copyFromBuffer:e.kv_v sourceOffset:fi * kv_layer toBuffer:layers[i].v_cache
                                destinationOffset:kv_dst_off size:kv_layer];
                        }
                        for (std::size_t li = 0; li < linear_layers.size(); ++li) {
                            const uint32_t i = linear_layers[li];
                            [be copyFromBuffer:e.gdn_conv sourceOffset:li * conv_slot_bytes toBuffer:layers[i].conv_pool
                                destinationOffset:std::size_t(dest_gdn) * conv_slot_bytes size:conv_slot_bytes];
                            [be copyFromBuffer:e.gdn_ssm sourceOffset:li * ssm_slot_bytes toBuffer:layers[i].ssm_pool
                                destinationOffset:std::size_t(dest_gdn) * ssm_slot_bytes size:ssm_slot_bytes];
                        }
                        if (mtp_bytes > 0u) {
                            [be copyFromBuffer:e.mtp_k sourceOffset:0 toBuffer:sl.mtp_k destinationOffset:0 size:mtp_bytes];
                            [be copyFromBuffer:e.mtp_v sourceOffset:0 toBuffer:sl.mtp_v destinationOffset:0 size:mtp_bytes];
                        }
                        [be endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                    }
                    sl.gdn_local = s;
                    sl.gdn_alt = gdn_alt_base + s;
                    if (mtp.loaded) {
                        sl.mtp_pos = (e.len >= 1u) ? (e.len - 1u) : 0u;
                        sl.mtp_seed_token = 0;
                        sl.mtp_seed_margin = 0.0f;
                        sl.mtp_has_seed = false;
                    }
                    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                };
                auto reset_slot_state = [&](uint32_t s) {
                    if (bound_slot == int(s)) { save_bound_scalars(); bound_slot = -1; }
                    auto& sl = slots[s];
                    sl.gdn_local = s;
                    sl.gdn_alt = gdn_alt_base + s;
                    const uint32_t abs = s;
                    for (uint32_t i = 0; i < hdr.num_layers; ++i) {
                        auto& ly = layers[i];
                        if (!ly.is_linear) continue;
                        std::memset(static_cast<char*>(ly.conv_pool.contents) + std::size_t(abs) * conv_slot_bytes,
                                    0, conv_slot_bytes);
                        std::memset(static_cast<char*>(ly.ssm_pool.contents) + std::size_t(abs) * ssm_slot_bytes,
                                    0, ssm_slot_bytes);
                    }
                    if (mtp.loaded) {
                        sl.mtp_pos = 0;
                        sl.mtp_seed_token = 0;
                        sl.mtp_seed_margin = 0.0f;
                        sl.mtp_has_seed = false;
                    }
                };
                auto save_pool_entry = [&](uint32_t s, const std::vector<uint32_t>& pids,
                                           uint32_t next_token, const uint8_t* last_hidden) {
                    if (!pool_on) return;
                    for (auto& up : pool_entries) {
                        auto& e = *up;
                        if (e.format == cur_model_format && e.fp == model_fp &&
                            e.len == pids.size() && e.prompt_ids == pids) {
                            e.tick = ++pool_tick;
                            e.next_token = next_token;
                            if (mtp.loaded && last_hidden) std::memcpy(e.last_hidden.data(), last_hidden, std::size_t(D) * 2u);
                            return;
                        }
                    }
                    uint32_t gdn_cur = slots[s].gdn_local;
                    if (bound_slot == int(s) && !linear_layers.empty())
                        gdn_cur = layers[linear_layers[0]].cur_slot;
                    const uint32_t abs = gdn_cur;
                    const uint32_t len = uint32_t(pids.size());
                    const std::size_t kv_row = std::size_t(hdr.nkv) * hdr.hd * 2u;
                    const std::size_t kv_layer = std::size_t(len) * kv_row;
                    const std::size_t kv_all = kv_layer * full_layers.size();
                    const std::size_t conv_all = conv_slot_bytes * linear_layers.size();
                    const std::size_t ssm_all = ssm_slot_bytes * linear_layers.size();
                    const std::size_t mtp_kv_row_l = std::size_t(mtp.nkv) * mtp.hd * 2u;
                    const std::size_t mtp_bytes = (mtp.loaded && len >= 2u) ? std::size_t(len - 1u) * mtp_kv_row_l : 0u;
                    const std::size_t entry_bytes = 2u * kv_all + conv_all + ssm_all + 2u * mtp_bytes +
                                                    (mtp.loaded ? std::size_t(D) * 2u : 0u);
                    const uint64_t max_bytes = uint64_t(prefix_pool_mb) * 1024ull * 1024ull;
                    while (!pool_entries.empty() &&
                           (int(pool_entries.size()) >= pool_capacity ||
                            (prefix_pool_mb > 0 && pool_bytes_total + entry_bytes > max_bytes))) {
                        evict_one();
                    }
                    auto e = std::make_unique<PoolEntry>();
                    e->format = cur_model_format;
                    e->fp = model_fp;
                    e->tick = ++pool_tick;
                    e->prompt_ids = pids;
                    e->len = len;
                    e->next_token = next_token;
                    e->bytes = entry_bytes;
                    if (mtp.loaded) {
                        e->last_hidden.assign(std::size_t(D) * 2u, 0u);
                        if (last_hidden) std::memcpy(e->last_hidden.data(), last_hidden, std::size_t(D) * 2u);
                    }
                    if (kv_all) { e->kv_k = mk(kv_all); e->kv_v = mk(kv_all); }
                    if (conv_all) { e->gdn_conv = mk(conv_all); e->gdn_ssm = mk(ssm_all); }
                    if (mtp_bytes) { e->mtp_k = mk(mtp_bytes); e->mtp_v = mk(mtp_bytes); }
                    @autoreleasepool {
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
                        const NSUInteger kv_src_off = NSUInteger(s) * kv_slice_bytes;
                        for (std::size_t fi = 0; fi < full_layers.size(); ++fi) {
                            const uint32_t i = full_layers[fi];
                            [be copyFromBuffer:layers[i].k_cache sourceOffset:kv_src_off toBuffer:e->kv_k
                                destinationOffset:fi * kv_layer size:kv_layer];
                            [be copyFromBuffer:layers[i].v_cache sourceOffset:kv_src_off toBuffer:e->kv_v
                                destinationOffset:fi * kv_layer size:kv_layer];
                        }
                        for (std::size_t li = 0; li < linear_layers.size(); ++li) {
                            const uint32_t i = linear_layers[li];
                            [be copyFromBuffer:layers[i].conv_pool sourceOffset:std::size_t(abs) * conv_slot_bytes
                                toBuffer:e->gdn_conv destinationOffset:li * conv_slot_bytes size:conv_slot_bytes];
                            [be copyFromBuffer:layers[i].ssm_pool sourceOffset:std::size_t(abs) * ssm_slot_bytes
                                toBuffer:e->gdn_ssm destinationOffset:li * ssm_slot_bytes size:ssm_slot_bytes];
                        }
                        if (mtp_bytes) {
                            [be copyFromBuffer:slots[s].mtp_k sourceOffset:0 toBuffer:e->mtp_k destinationOffset:0 size:mtp_bytes];
                            [be copyFromBuffer:slots[s].mtp_v sourceOffset:0 toBuffer:e->mtp_v destinationOffset:0 size:mtp_bytes];
                        }
                        [be endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                    }
                    pool_bytes_total += entry_bytes;
                    pool_entries.push_back(std::move(e));
                    stat_pool_entries.store(int(pool_entries.size()));
                    stat_pool_bytes.store(pool_bytes_total);
                };

                auto begin_decode = [&](SchedJob& job) {
                    const GenSpec& sp = job.spec;
                    if (mtp.loaded) {
                        send_stream_head_job(job);
                        const bool prefill_stop = (stop_match_spec(sp, job.cur) || is_stop_eos_l(job.cur));
                        if (prefill_stop) job.stopped = true;
                        else if (!emit_token(job, job.cur)) job.stopped = true;
                        job.in_mtp_fallback = false;
                        return;
                    }
                    const bool prefill_stop = (stop_match_spec(sp, job.cur) || is_stop_eos_l(job.cur));
                    int dec_cap = 0;
                    if (!prefill_stop && sp.max_tokens > 1 && job.pos < max_seq)
                        dec_cap = std::min(sp.max_tokens - 1, int(max_seq - job.pos));
                    job.dec_cap = dec_cap;
                    if (dec_cap > 0) {
                        job.dec_ring = mk(std::max<std::size_t>(16, std::size_t(dec_cap) + 8) * 4);
                        job.dec_rp = static_cast<uint32_t*>(job.dec_ring.contents);
                        job.dec_rp[0] = job.cur;
                        job.inflight.reserve(std::size_t(serve_async_depth) + 2);
                        while (job.issued < dec_cap && job.issued < serve_async_depth) {
                            id<MTLCommandBuffer> cb = enqueue_decode_m1(job.pos, job.dec_ring, NSUInteger(job.issued) * 4,
                                                                        job.dec_ring, NSUInteger(job.issued + 1) * 4);
                            job.inflight.push_back({cb, job.issued + 1});
                            ++job.issued;
                            ++job.pos;
                        }
                    }
                    send_stream_head_job(job);
                    if (prefill_stop) job.stopped = true;
                    else if (!emit_token(job, job.cur)) job.stopped = true;
                };
                auto arm_base_pipeline = [&](SchedJob& job) {
                    const GenSpec& sp = job.spec;
                    job.dec_ring = nil;
                    job.dec_rp = nullptr;
                    job.inflight.clear();
                    job.head = 0;
                    job.issued = 0;
                    job.dec_cap = 0;
                    if (job.stopped || job.send_failed) return;
                    if (sp.max_tokens > int(job.gen.size()) && job.pos < max_seq) {
                        job.dec_cap = std::min(sp.max_tokens - int(job.gen.size()), int(max_seq - job.pos));
                    }
                    if (job.dec_cap <= 0) return;
                    job.dec_ring = mk(std::max<std::size_t>(16, std::size_t(job.dec_cap) + 8) * 4);
                    job.dec_rp = static_cast<uint32_t*>(job.dec_ring.contents);
                    job.dec_rp[0] = job.gen.back();
                    job.inflight.reserve(std::size_t(serve_async_depth) + 2);
                    while (job.issued < job.dec_cap && job.issued < serve_async_depth) {
                        id<MTLCommandBuffer> cb = enqueue_decode_m1(job.pos, job.dec_ring, NSUInteger(job.issued) * 4,
                                                                    job.dec_ring, NSUInteger(job.issued + 1) * 4);
                        job.inflight.push_back({cb, job.issued + 1});
                        ++job.issued;
                        ++job.pos;
                    }
                };
                auto step_base = [&](SchedJob& job) -> bool {
                    auto join_rest = [&]() {
                        for (; job.head < job.inflight.size(); ++job.head)
                            [job.inflight[job.head].cb waitUntilCompleted];
                        job.inflight.clear();
                    };
                    if (job.stopped || job.send_failed || int(job.head) >= job.dec_cap) {
                        join_rest();
                        finish_job(job);
                        return true;
                    }
                    if (job.conn->cancel.load()) {
                        job.send_failed = true;
                        join_rest();
                        finish_job(job);
                        return true;
                    }
                    while (job.issued < job.dec_cap && job.issued - int(job.head) < serve_async_depth) {
                        id<MTLCommandBuffer> cb = enqueue_decode_m1(job.pos, job.dec_ring, NSUInteger(job.issued) * 4,
                                                                    job.dec_ring, NSUInteger(job.issued + 1) * 4);
                        job.inflight.push_back({cb, job.issued + 1});
                        ++job.issued;
                        ++job.pos;
                    }
                    const SchedJob::SchedInflight d = job.inflight[job.head++];
                    [d.cb waitUntilCompleted];
                    const uint32_t tk = job.dec_rp[d.step];
                    if (stop_match_spec(job.spec, tk) || is_stop_eos_l(tk)) {
                        job.stopped = true;
                        join_rest();
                        finish_job(job);
                        return true;
                    }
                    if (!emit_token(job, tk)) {
                        job.stopped = true;
                        join_rest();
                        finish_job(job);
                        return true;
                    }
                    if (int(job.head) >= job.dec_cap) {
                        join_rest();
                        finish_job(job);
                        return true;
                    }
                    return false;
                };
                auto step_mtp = [&](SchedJob& job) -> bool {
                    if (job.stopped || job.send_failed) { finish_job(job); return true; }
                    if (job.conn->cancel.load()) { job.send_failed = true; finish_job(job); return true; }
                    const GenSpec& sp = job.spec;
                    if (job.in_mtp_fallback) {
                        if (!(int(job.gen.size()) < sp.max_tokens && job.pos < max_seq)) {
                            finish_job(job);
                            return true;
                        }
                        static_cast<uint32_t*>(tok_buf.contents)[0] = job.gen.back();
                        double fgpu = 0.0;
                        run_target_all(1u, job.pos, 0u, false, fgpu);
                        const uint32_t tk = static_cast<const uint32_t*>(out_tok.contents)[0];
                        ++job.pos;
                        const bool cont = emit_checked(job, tk);
                        if (!cont || job.stopped || job.send_failed || int(job.gen.size()) >= sp.max_tokens) {
                            finish_job(job);
                            return true;
                        }
                        return false;
                    }
                    if (!(int(job.gen.size()) < sp.max_tokens && job.pos + max_k + 1u <= max_seq)) {
                        job.in_mtp_fallback = true;
                        return false;
                    }
                    const uint32_t cur_k = adaptive_k ? adapt_cur_k(mtp.seed_margin, job.pos) : draft_k;
                    job.drafts[0] = mtp.seed_token;
                    mtp.round_appended = 0;
                    for (uint32_t j = 1u; j < cur_k; ++j) {
                        static_cast<uint32_t*>(mtp.tok_buf.contents)[0] = job.drafts[j - 1u];
                        const void* hsrc = (j == 1u) ? mtp.seed_hidden.contents : mtp.out_buf.contents;
                        std::memcpy(mtp.h_in_buf.contents, hsrc, std::size_t(D) * 2u);
                        job.drafts[j] = run_mtp(1u, job.mtp_rgpu_ms);
                        ++mtp.round_appended;
                    }
                    const uint32_t Mv = cur_k + 1u;
                    uint32_t* tb = static_cast<uint32_t*>(tok_buf.contents);
                    tb[0] = job.gen.back();
                    for (uint32_t j = 0u; j < cur_k; ++j) tb[j + 1u] = job.drafts[j];
                    run_target_all(Mv, job.pos, 1u, true, job.mtp_rgpu_ms);
                    const uint32_t* y = static_cast<const uint32_t*>(out_tok.contents);
                    uint32_t accepted = 0;
                    while (accepted < cur_k && y[accepted] == job.drafts[accepted]) ++accepted;
                    for (auto& ly : layers) if (ly.is_linear) ly.cur_slot = gdn_snap_slots[accepted];
                    job.pos += accepted + 1u;
                    ++job.mtp_rounds;
                    job.mtp_drafted += cur_k;
                    job.mtp_accepted += accepted;
                    bool cont = true;
                    for (uint32_t j = 0u; j < accepted; ++j) {
                        if (!emit_checked(job, job.drafts[j])) { cont = false; break; }
                        if (int(job.gen.size()) >= sp.max_tokens) { cont = false; break; }
                    }
                    if (cont) {
                        if (!emit_checked(job, y[accepted])) cont = false;
                    }
                    if (!cont || job.stopped || job.send_failed || int(job.gen.size()) >= sp.max_tokens) {
                        finish_job(job);
                        return true;
                    }
                    if (job.pos + max_k + 1u > max_seq) {
                        job.in_mtp_fallback = true;
                        return false;
                    }
                    const uint32_t keep = std::min(accepted, mtp.round_appended);
                    mtp.mtp_pos -= (mtp.round_appended - keep);
                    uint32_t n_up = 0;
                    uint32_t* mt = static_cast<uint32_t*>(mtp.tok_buf.contents);
                    char* mh = static_cast<char*>(mtp.h_in_buf.contents);
                    const char* vh = static_cast<const char*>(norm_buf.contents);
                    for (uint32_t j = keep; j < accepted; ++j) {
                        mt[n_up] = job.drafts[j];
                        std::memcpy(mh + std::size_t(n_up) * D * 2u,
                                    vh + std::size_t(j) * D * 2u, std::size_t(D) * 2u);
                        ++n_up;
                    }
                    mt[n_up] = y[accepted];
                    std::memcpy(mh + std::size_t(n_up) * D * 2u,
                                vh + std::size_t(accepted) * D * 2u, std::size_t(D) * 2u);
                    ++n_up;
                    run_mtp(n_up, job.mtp_rgpu_ms);
                    return false;
                };

                auto assign_job = [&](uint32_t s, std::unique_ptr<SchedJob> job_ptr) {
                    SchedJob& job = *job_ptr;
                    slots[s].busy = true;
                    slots[s].conn = job.conn;
                    slots[s].job = std::move(job_ptr);
                    ++active_count;
                    stat_active_slots.store(active_count);
                    // W6-T3 tools / textual-stop output filter setup (same processor as the
                    // legacy server path; schema pointers target GenSpec's owned copies).
                    job.proc_active = tok.loaded && (job.spec.tool_parse_enabled || !job.spec.text_stops.empty());
                    if (job.proc_active) {
                        job.tool_ptrs.clear();
                        for (const auto& t : job.spec.tool_schema) job.tool_ptrs.push_back(&t);
                        job.proc.tools_enabled = job.spec.tool_parse_enabled;
                        job.proc.tools_schema = job.spec.tool_parse_enabled ? &job.tool_ptrs : nullptr;
                        job.proc.text_stops = job.spec.text_stops;
                        job.proc.on_content = [&job, &proc_make_chunk](const std::string& piece) {
                            if (piece.empty()) return;
                            if (!job.spec.stream) { job.proc_content += piece; return; }
                            if (job.send_failed) return;
                            if (!conn_append(job.conn.get(), proc_make_chunk(job, "{\"content\":\"" + json_escape(piece) + "\"}")))
                                job.send_failed = true;
                        };
                        job.proc.on_tool_call = [&job, &proc_make_chunk](const ToolCallOut& call) {
                            job.proc_calls.push_back(call);
                            if (!job.spec.stream || job.send_failed) return;
                            const int idx = int(job.proc_calls.size()) - 1;
                            const std::string call_id = "call_" + std::to_string(job.cid) + "_" + std::to_string(idx);
                            const std::string& args = call.arguments;
                            std::size_t off = 0;
                            bool first = true;
                            while (first || off < args.size()) {
                                std::size_t cut = std::min(args.size(), off + 48u);
                                if (cut < args.size()) {
                                    while (cut > off && (static_cast<unsigned char>(args[cut]) & 0xC0u) == 0x80u) --cut;
                                    if (cut == off) cut = std::min(args.size(), off + 48u);
                                }
                                const std::string frag = args.substr(off, cut - off);
                                std::string delta;
                                if (first) {
                                    delta = "{\"tool_calls\":[{\"index\":" + std::to_string(idx) + ",\"id\":\"" +
                                            call_id + "\",\"type\":\"function\",\"function\":{\"name\":\"" +
                                            json_escape(call.name) + "\",\"arguments\":\"" + json_escape(frag) + "\"}}]}";
                                    first = false;
                                } else {
                                    delta = "{\"tool_calls\":[{\"index\":" + std::to_string(idx) +
                                            ",\"function\":{\"arguments\":\"" + json_escape(frag) + "\"}}]}";
                                }
                                if (!conn_append(job.conn.get(), proc_make_chunk(job, delta))) {
                                    job.send_failed = true;
                                    break;
                                }
                                off = cut;
                                if (args.empty()) break;
                            }
                        };
                    }
                    const auto& pids = job.spec.prompt_ids;
                    const uint32_t P = job.spec.P;
                    job.P = P;
                    if (bound_slot == int(s)) { save_bound_scalars(); bound_slot = -1; }
                    uint32_t reuse_len = 0;
                    double fork_ms = 0.0;
                    if (pool_on) {
                        const int mi = pool_find_match(pids);
                        if (mi >= 0) {
                            auto& e = *pool_entries[mi];
                            e.tick = ++pool_tick;
                            e.hits++;
                            fork_ms = fork_entry_to_slot(e, s);
                            reuse_len = e.len;
                            job.cur = e.next_token;
                            if (mtp.loaded) job.restored_last_hidden = e.last_hidden;
                        }
                    }
                    job.reuse_len = reuse_len;
                    job.suffix_len = P - reuse_len;
                    job.prefix_reused = (reuse_len > 0);
                    if (job.prefix_reused) stat_prefix_hits.fetch_add(1);
                    else { stat_prefix_misses.fetch_add(1); reset_slot_state(s); }
                    job.reused_str = job.prefix_reused ? "1" : "0";
                    job.pos = P;
                    job.ttft_ms = fork_ms;
                    job.pf_done = (job.suffix_len == 0u);
                    force_bind(s);
                };
                auto step_slot = [&](uint32_t s, uint32_t pf_slice_override = 0u) -> bool {
                    SchedJob& job = *slots[s].job;
                    if (job.conn->cancel.load()) {
                        job.send_failed = true;
                        job.stopped = true;
                        finish_job(job);
                        return true;
                    }
                    // Bind this slot only when switching slots: same-slot consecutive steps must
                    // preserve MTP rollback GDN cur_slot (local snapshot index) and mtp scalars.
                    if (bound_slot != int(s)) bind_slot(int(s));
                    if (!job.pf_done) {
                        if (!job.pf_started) {
                            job.pf_started = true;
                            // W7-T2: only slice prefills whose suffix length is a multiple of
                            // 32 (T19 chunk gate analog): every slice then keeps 32-aligned
                            // start/size and bit-exact per-token arithmetic (MPP attention/
                            // GEMM tiles + do_ab branch match the full suffix). Non-multiple
                            // suffixes run the exact single-pass prefill (~0.5 s for 256-400
                            // tokens); unaligned slicing produced rare near-tie token flips.
                            job.use_slicing = (serve_prefill_slice > 0u && job.suffix_len > serve_prefill_slice &&
                                               (job.suffix_len % 32u) == 0u);
                            // Preserve M-dependent kernel branches vs the unsliced prefill: do_ab
                            // selects its MPP FP16 matmul only when M>=32 && M%32==0; every slice
                            // must take the same branch as the full suffix.
                            job.slice_ab_mpp = (job.suffix_len >= 32u && (job.suffix_len % 32u) == 0u);
                        }
                        if (!job.use_slicing) {
                            std::memcpy(tok_buf.contents, job.spec.prompt_ids.data() + job.reuse_len,
                                        std::size_t(job.suffix_len) * 4u);
                            run_target_all(job.suffix_len, job.reuse_len, 0u, false, job.ttft_ms);
                            job.cur = static_cast<const uint32_t*>(out_tok.contents)[0];
                            job.pf_consumed = job.suffix_len;
                            job.pf_done = true;
                            if (mtp.loaded) {
                                job.hiddens.resize(std::size_t(job.suffix_len) * D * 2u);
                                std::memcpy(job.hiddens.data(), norm_buf.contents, job.hiddens.size());
                                const std::size_t hrow = std::size_t(job.suffix_len - 1u) * D * 2u;
                                job.snap_last_hidden.assign(
                                    static_cast<const uint8_t*>(norm_buf.contents) + hrow,
                                    static_cast<const uint8_t*>(norm_buf.contents) + hrow + std::size_t(D) * 2u);
                            }
                        } else {
                            const uint32_t eff_slice = (pf_slice_override > 0u) ? pf_slice_override : serve_prefill_slice;
                            const uint32_t remaining = job.suffix_len - job.pf_consumed;
                            const uint32_t qlim = job.slice_ab_mpp
                                ? std::max<uint32_t>(32u, eff_slice & ~31u)
                                : eff_slice;
                            uint32_t sz = remaining;
                            if (remaining > qlim) {
                                sz = 0u;
                                for (uint32_t cand = qlim; cand >= 32u; --cand) {
                                    const uint32_t tail = remaining - cand;
                                    if (tail < 32u) continue;
                                    if (job.slice_ab_mpp) {
                                        if ((cand % 32u) != 0u || (tail % 32u) != 0u) continue;
                                    } else {
                                        if ((cand % 32u) == 0u || (tail % 32u) == 0u) continue;
                                    }
                                    sz = cand;
                                    break;
                                }
                                if (sz == 0u) sz = qlim;  // defensive fallback
                            }
                            const bool last = (job.pf_consumed + sz >= job.suffix_len);
                            run_prefill_slice(job, job.pf_consumed, sz, last, job.reuse_len + job.pf_consumed);
                            if (last) job.cur = static_cast<const uint32_t*>(out_tok.contents)[0];
                            job.pf_consumed += sz;
                            if (last) {
                                job.pf_done = true;
                                if (mtp.loaded) {
                                    const std::size_t hrow = std::size_t(job.suffix_len - 1u) * D * 2u;
                                    job.snap_last_hidden.assign(
                                        static_cast<const uint8_t*>(norm_buf.contents) + hrow,
                                        static_cast<const uint8_t*>(norm_buf.contents) + hrow + std::size_t(D) * 2u);
                                }
                            }
                        }
                        if (!job.pf_done) return false;
                    }
                    if (!job.post_done) {
                        if (mtp.loaded) {
                            const uint32_t* pids = job.spec.prompt_ids.data();
                            uint32_t* mt = static_cast<uint32_t*>(mtp.tok_buf.contents);
                            char* mh = static_cast<char*>(mtp.h_in_buf.contents);
                            if (job.prefix_reused) {
                                const uint32_t L = job.reuse_len;
                                for (uint32_t i = 0u; i < job.suffix_len; ++i) mt[i] = pids[L + i];
                                mt[job.suffix_len] = job.cur;
                                if (job.restored_last_hidden.size() >= std::size_t(D) * 2u)
                                    std::memcpy(mh, job.restored_last_hidden.data(), std::size_t(D) * 2u);
                                if (job.suffix_len > 0u && job.hiddens.size() >= std::size_t(job.suffix_len) * D * 2u)
                                    std::memcpy(mh + std::size_t(D) * 2u, job.hiddens.data(),
                                                std::size_t(job.suffix_len) * D * 2u);
                                mtp.mtp_pos = (L >= 1u) ? (L - 1u) : 0u;
                                run_mtp(job.suffix_len + 1u, job.mtp_pf_ms);
                            } else {
                                const uint32_t Pp = job.P;
                                for (uint32_t i = 0u; i + 1u < Pp; ++i) mt[i] = pids[i + 1u];
                                mt[Pp - 1u] = job.cur;
                                const char* hsrc = (job.hiddens.size() >= std::size_t(Pp) * D * 2u)
                                    ? reinterpret_cast<const char*>(job.hiddens.data())
                                    : static_cast<const char*>(norm_buf.contents);
                                std::memcpy(mh, hsrc, std::size_t(Pp) * D * 2u);
                                mtp.mtp_pos = 0u;
                                run_mtp(Pp, job.mtp_pf_ms);
                            }
                            if (job.suffix_len == 0u && job.snap_last_hidden.empty())
                                job.snap_last_hidden = job.restored_last_hidden;
                            job.ttft_ms += job.mtp_pf_ms;
                        }
                        if (pool_on) {
                            const uint8_t* lh = job.snap_last_hidden.empty() ? nullptr : job.snap_last_hidden.data();
                            save_pool_entry(s, job.spec.prompt_ids, job.cur, lh);
                        }
                        job.post_done = true;
                        begin_decode(job);
                        if (job.stopped || job.send_failed || int(job.gen.size()) >= job.spec.max_tokens ||
                            (!mtp.loaded && job.dec_cap <= 0)) {
                            finish_job(job);
                            return true;
                        }
                        return false;
                    }
                    if (mtp.loaded) return step_mtp(job);
                    if (job.needs_rearm) { job.needs_rearm = false; arm_base_pipeline(job); }
                    return step_base(job);
                };

                // -------------------------------------------------------------
                // W6-T4: hybrid scheduler for the multi-slot server.
                //   * 1 active decoding slot -> existing solo quantum via
                //     step_slot() (base M=1 pipeline or Adaptive MTP round).
                //   * 2..4 active decoding slots -> one batched M=B target
                //     forward (Track2 run_batched_raw graph): each row is an
                //     independent sequence with own slot KV slice, pos, GDN
                //     conv/SSM state; one token emitted per slot per step.
                //   * Prefill slices are interleaved with decode quanta so the
                //     joining slot's chunks never stall active SSE streams.
                //   * On solo->batch transitions an MTP track's GDN state is
                //     exported from its scratch slot back to its resident slot;
                //     its MTP head state is invalidated and it continues on the
                //     exact base M=1 greedy path after returning to solo (exact
                //     target tokens are unaffected).
                // -------------------------------------------------------------
                auto finish_slot = [&](uint32_t s) {
                    if (!slots[s].busy) return;
                    if (slots[s].job) finish_job(*slots[s].job);
                    conn_finish(slots[s].conn.get());
                    slots[s].busy = false;
                    slots[s].conn.reset();
                    slots[s].job.reset();
                    --active_count;
                    stat_active_slots.store(active_count);
                };
                auto export_slot_gdn_to_base = [&](uint32_t s) {
                    const uint32_t cur = (bound_slot == int(s) && !linear_layers.empty())
                        ? layers[linear_layers[0]].cur_slot : slots[s].gdn_local;
                    if (cur == s) {
                        slots[s].gdn_local = s;
                        slots[s].gdn_alt = gdn_alt_base + s;
                        if (bound_slot == int(s))
                            for (uint32_t i : linear_layers) layers[i].cur_slot = s;
                        return;
                    }
                    for (uint32_t i : linear_layers) {
                        auto& ly = layers[i];
                        std::memcpy(static_cast<char*>(ly.conv_pool.contents) + std::size_t(s) * conv_slot_bytes,
                                    static_cast<const char*>(ly.conv_pool.contents) + std::size_t(cur) * conv_slot_bytes,
                                    conv_slot_bytes);
                        std::memcpy(static_cast<char*>(ly.ssm_pool.contents) + std::size_t(s) * ssm_slot_bytes,
                                    static_cast<const char*>(ly.ssm_pool.contents) + std::size_t(cur) * ssm_slot_bytes,
                                    ssm_slot_bytes);
                        if (bound_slot == int(s)) ly.cur_slot = s;
                    }
                    slots[s].gdn_local = s;
                    slots[s].gdn_alt = gdn_alt_base + s;
                };
                auto drain_base_pipeline = [&](uint32_t s) {
                    SchedJob& job = *slots[s].job;
                    if (job.dec_ring == nil) return;
                    if (job.conn->cancel.load()) {
                        for (; job.head < job.inflight.size(); ++job.head)
                            [job.inflight[job.head].cb waitUntilCompleted];
                        job.head = job.issued;
                        job.send_failed = true;
                        job.stopped = true;
                        return;
                    }
                    for (; job.head < job.inflight.size(); ++job.head) {
                        const SchedJob::SchedInflight d = job.inflight[job.head];
                        [d.cb waitUntilCompleted];
                        if (job.stopped || job.send_failed) continue;
                        if (int(job.gen.size()) >= job.spec.max_tokens) continue;
                        const uint32_t tk = job.dec_rp[d.step];
                        if (stop_match_spec(job.spec, tk) || is_stop_eos_l(tk)) { job.stopped = true; continue; }
                        if (!emit_token(job, tk)) { job.stopped = true; continue; }
                    }
                    job.head = job.issued;
                };
                auto run_batched_server = [&](const std::vector<uint32_t>& sids,
                                              std::vector<uint32_t>& outs, double& ms) {
                    const uint32_t B = uint32_t(sids.size());
                    uint32_t slids[16] = {0}, poss[16] = {0}, intoks[16] = {0};
                    for (uint32_t k = 0; k < B; ++k) {
                        SchedJob& job = *slots[sids[k]].job;
                        intoks[k] = job.gen.back();
                        slids[k] = sids[k];
                        poss[k] = job.pos;
                    }
                    uint32_t* tb = static_cast<uint32_t*>(tok_buf.contents);
                    for (uint32_t k = 0; k < B; ++k) tb[k] = intoks[k];
                    outs.assign(B, 0u);
                    @autoreleasepool {
                        const bool conc = concurrent_gdn_enabled();
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> e = conc
                            ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                            : [cb computeCommandEncoder];
                        enc_embed(e, tok_buf, 0, B);
                        if (conc) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        enc_fwht(e, ps, x_buf, emb_signs, x_buf, gs_buf, B, D, hdr.had_block, 1u);
                        if (conc) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        enc_layers(e, B, 0u, 0, 0u, slids, poss, 0, nullptr, nullptr, conc);
                        enc_norm(e, ps, x_buf, proj_out, final_norm, norm_buf, B, D, hdr.eps);
                        if (conc) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        enc_lm_arg_mt(e, B, conc);
                        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
                        const uint32_t* ot = static_cast<const uint32_t*>(out_tok.contents);
                        for (uint32_t k = 0; k < B; ++k) outs[k] = ot[k];
                    }
                };
                // W7-T3 serve: MTP catch-up for plain M=B batched steps (1 row per slot:
                // target hidden row + emitted token) so per-slot MTP KV stays in sync when
                // speculation is gated off for the current (B, pos) and can re-enable later.
                auto run_mtp_catchup_plane = [&](const std::vector<uint32_t>& ready,
                                                 const std::vector<uint32_t>& toks,
                                                 double& ms) {
                    const uint32_t B = uint32_t(ready.size());
                    std::vector<id<MTLBuffer>> rk, rv, seedh(B);
                    std::vector<uint32_t> rpos;
                    std::vector<int> lastrow(B, -1);
                    uint32_t* mt = static_cast<uint32_t*>(mtp.tok_buf.contents);
                    char* mh = static_cast<char*>(mtp.h_in_buf.contents);
                    const char* vh = static_cast<const char*>(norm_buf.contents);
                    for (uint32_t b = 0u; b < B; ++b) {
                        const uint32_t s = ready[b];
                        auto& sl = slots[s];
                        mt[b] = toks[b];
                        std::memcpy(mh + std::size_t(b) * D * 2u, vh + std::size_t(b) * D * 2u,
                                    std::size_t(D) * 2u);
                        rk.push_back(sl.mtp_k); rv.push_back(sl.mtp_v);
                        rpos.push_back(sl.mtp_pos);
                        lastrow[b] = int(b);
                        seedh[b] = sl.mtp_seed_hidden;
                    }
                    std::vector<uint32_t> nd;
                    run_mtp_batched(B, B, rk, rv, rpos, lastrow, seedh, nd, ms);
                    for (uint32_t b = 0u; b < B; ++b) {
                        auto& sl = slots[ready[b]];
                        sl.mtp_pos += 1u;
                        sl.mtp_seed_token = nd[b];
                        sl.mtp_seed_margin = 0.0f;
                        sl.mtp_has_seed = true;
                    }
                };
                auto run_batch_quantum = [&](std::vector<uint32_t> cand) -> bool {
                    std::vector<uint32_t> ready;
                    for (uint32_t s : cand) {
                        if (!slots[s].busy || !slots[s].job) continue;
                        SchedJob& job = *slots[s].job;
                        if (job.conn->cancel.load()) {
                            job.send_failed = true; job.stopped = true;
                            finish_slot(s);
                            continue;
                        }
                        if (job.stopped || job.send_failed) { finish_slot(s); continue; }
                        if (!job.pf_done || !job.post_done) continue;
                        if (!mtp.loaded || job.in_mtp_fallback) {
                            if (!job.inflight.empty()) {
                                drain_base_pipeline(s);
                                if (job.stopped || job.send_failed || int(job.gen.size()) >= job.spec.max_tokens ||
                                    int(job.head) >= job.dec_cap) {
                                    finish_job(job);
                                    finish_slot(s);
                                    continue;
                                }
                            }
                        }
                        if (!batch_mtp) export_slot_gdn_to_base(s);
                        ready.push_back(s);
                        if (ready.size() >= 16u) break;
                    }
                    if (ready.empty()) return false;
                    if (ready.size() == 1u) {
                        const uint32_t s = ready[0];
                        const bool done = step_slot(s);
                        if (done) finish_slot(s);
                        stat_sched_solo_steps.fetch_add(1);
                        return true;
                    }
                    // Flush any bound-slot scalars (solo MTP state / GDN cur slot) before
                    // reading per-slot state directly for the batched step.
                    if (bound_slot >= 0) { save_bound_scalars(); bound_slot = -1; }
                    uint32_t min_pos = UINT32_MAX;
                    for (uint32_t s : ready) min_pos = std::min<uint32_t>(min_pos, (*slots[s].job).pos);
                    bool use_spec = batch_mtp_allowed(uint32_t(ready.size()), min_pos);
                    if (use_spec) {
                        for (uint32_t s : ready) if (!slots[s].mtp_has_seed) { use_spec = false; break; }
                    }
                    if (use_spec) {
                        const uint32_t B = uint32_t(ready.size());
                        uint32_t row_slots[16] = {0}, row_pos[16] = {0}, pair_alt[8] = {0}, row_toks[16] = {0};
                        uint32_t row_gdn[16] = {0}, gdn_alt_cur[8] = {0}, drafts[8] = {0};
                        // Solo MTP rollback leaves the live GDN state in a shared scratch
                        // slot [n_resident, gdn_alt_base); export it to the resident slot
                        // before joining a batched MTP round so the batch uses the same
                        // resident/alt slot pair as the CLI batched-MTP path and cannot
                        // collide with scratch slots reused by another solo stream.
                        for (uint32_t s : ready) {
                            uint32_t gl = slots[s].gdn_local;
                            if (gl >= n_resident_slots && gl < gdn_alt_base)
                                export_slot_gdn_to_base(s);
                        }
                        for (uint32_t b = 0u; b < B; ++b) {
                            const uint32_t s = ready[b];
                            auto& sl = slots[s];
                            SchedJob& job = *slots[s].job;
                            uint32_t cur = sl.gdn_local;
                            uint32_t alt = sl.gdn_alt;
                            if (alt == cur) {
                                alt = (cur == s) ? (gdn_alt_base + s) : s;
                                sl.gdn_alt = alt;
                            }
                            gdn_alt_cur[b] = alt;
                            drafts[b] = sl.mtp_seed_token;
                            row_slots[2u * b] = s; row_slots[2u * b + 1u] = s;
                            row_pos[2u * b] = job.pos; row_pos[2u * b + 1u] = job.pos + 1u;
                            row_gdn[2u * b] = cur; row_gdn[2u * b + 1u] = cur;
                            pair_alt[b] = alt;
                            row_toks[2u * b] = job.gen.back(); row_toks[2u * b + 1u] = drafts[b];
                        }
                        std::vector<uint32_t> y;
                        double vms = 0.0;
                        {
                            const bool saved_m8 = g_m8_scalar_verify;
                            if (B <= 4u) g_m8_scalar_verify = true;
                            run_batched_pairs(row_slots, row_pos, pair_alt, row_toks, B, y, vms, row_gdn);
                            g_m8_scalar_verify = saved_m8;
                        }
                        std::vector<std::vector<uint32_t>> emitted(B);
                        std::vector<uint32_t> accs(B, 0u);
                        std::vector<id<MTLBuffer>> rk, rv, seedh(B);
                        std::vector<uint32_t> rpos;
                        std::vector<int> lastrow(B, -1);
                        rk.reserve(2u * B); rv.reserve(2u * B); rpos.reserve(2u * B);
                        uint32_t* mt = static_cast<uint32_t*>(mtp.tok_buf.contents);
                        char* mh = static_cast<char*>(mtp.h_in_buf.contents);
                        const char* vh = static_cast<const char*>(norm_buf.contents);
                        uint32_t R = 0u;
                        for (uint32_t b = 0u; b < B; ++b) {
                            const uint32_t s = ready[b];
                            auto& sl = slots[s];
                            const bool acc = (y[2u * b] == drafts[b]);
                            accs[b] = acc ? 1u : 0u;
                            if (acc) emitted[b] = {drafts[b], y[2u * b + 1u]};
                            else { emitted[b] = {y[2u * b]}; std::swap(sl.gdn_local, sl.gdn_alt); }
                            const uint32_t nb = acc ? 2u : 1u;
                            for (uint32_t j = 0u; j < nb; ++j) {
                                const uint32_t tk = acc ? (j == 0u ? drafts[b] : y[2u * b + 1u]) : y[2u * b];
                                const uint32_t hid = acc ? (2u * b + j) : (2u * b);
                                mt[R] = tk;
                                std::memcpy(mh + std::size_t(R) * D * 2u,
                                            vh + std::size_t(hid) * D * 2u, std::size_t(D) * 2u);
                                rk.push_back(sl.mtp_k); rv.push_back(sl.mtp_v);
                                rpos.push_back(sl.mtp_pos + j);
                                if (j + 1u == nb) lastrow[b] = int(R);
                                ++R;
                            }
                            seedh[b] = sl.mtp_seed_hidden;
                        }
                        std::vector<uint32_t> nd;
                        double mms = 0.0;
                        run_mtp_batched(R, B, rk, rv, rpos, lastrow, seedh, nd, mms);
                        for (uint32_t b = 0u; b < B; ++b) {
                            auto& sl = slots[ready[b]];
                            sl.mtp_pos += accs[b] ? 2u : 1u;
                            sl.mtp_seed_token = nd[b];
                            sl.mtp_seed_margin = 0.0f;
                            sl.mtp_has_seed = true;
                        }
                        stat_sched_batched_steps.fetch_add(1);
                        stat_sched_batch_tokens.fetch_add(B * 2u);
                        {
                            int prev = stat_sched_max_b.load();
                            while (int(B) > prev && !stat_sched_max_b.compare_exchange_weak(prev, int(B))) {}
                        }
                        for (uint32_t b = 0u; b < B; ++b) {
                            const uint32_t s = ready[b];
                            SchedJob& job = *slots[s].job;
                            job.pos += accs[b] + 1u;
                            ++job.mtp_rounds;
                            job.mtp_drafted += 1u;
                            job.mtp_accepted += accs[b];
                            bool cont = true;
                            for (uint32_t tk : emitted[b]) {
                                if (int(job.gen.size()) >= job.spec.max_tokens) { cont = false; break; }
                                if (stop_match_spec(job.spec, tk) || is_stop_eos_l(tk)) { job.stopped = true; cont = false; break; }
                                if (!emit_token(job, tk)) { job.stopped = true; cont = false; break; }
                            }
                            if (!cont || int(job.gen.size()) >= job.spec.max_tokens || job.pos >= max_seq) {
                                finish_job(job);
                                finish_slot(s);
                            }
                        }
                        return true;
                    }
                    // Plain M=B batched step. With --batch-mtp keep per-slot MTP state in
                    // sync via a 1-row catch-up per slot (no speculation this step).
                    bool mtp_sync = batch_mtp && mtp.loaded;
                    if (mtp_sync) {
                        for (uint32_t s : ready) if (!slots[s].mtp_has_seed) { mtp_sync = false; break; }
                    }
                    if (mtp.loaded && !mtp_sync)
                        for (uint32_t s : ready) (*slots[s].job).in_mtp_fallback = true;
                    // Plain batched fallback (e.g. B>4, B=3 below the auto-gate threshold,
                    // or --batch-mtp gated off): run_batched_server indexes GDN state by
                    // resident slot id, so export any solo-MTP scratch state first too.
                    for (uint32_t s : ready) export_slot_gdn_to_base(s);
                    std::vector<uint32_t> toks;
                    double ms = 0.0;
                    run_batched_server(ready, toks, ms);
                    if (mtp_sync) run_mtp_catchup_plane(ready, toks, ms);
                    stat_sched_batched_steps.fetch_add(1);
                    stat_sched_batch_tokens.fetch_add(ready.size());
                    {
                        int prev = stat_sched_max_b.load();
                        while (int(ready.size()) > prev &&
                               !stat_sched_max_b.compare_exchange_weak(prev, int(ready.size()))) {}
                    }
                    for (std::size_t k = 0; k < ready.size(); ++k) {
                        const uint32_t s = ready[k];
                        SchedJob& job = *slots[s].job;
                        const uint32_t tk = toks[k];
                        ++job.pos;
                        if (!mtp.loaded) job.needs_rearm = true;
                        bool cont = true;
                        if (stop_match_spec(job.spec, tk) || is_stop_eos_l(tk)) { job.stopped = true; cont = false; }
                        else if (!emit_token(job, tk)) { job.stopped = true; cont = false; }
                        if (!cont || int(job.gen.size()) >= job.spec.max_tokens || job.pos >= max_seq) {
                            finish_job(job);
                            finish_slot(s);
                        }
                    }
                    return true;
                };

                std::deque<std::unique_ptr<SchedJob>> queued_jobs;
                uint32_t rr = 0;
                bool last_was_prefill = false;
                for (;;) {
                    std::vector<std::pair<std::shared_ptr<ServeConn>, HttpRequest>> batch;
                    {
                        std::unique_lock<std::mutex> lk(io.mtx);
                        if (active_count == 0 && queued_jobs.empty() && io.pending.empty())
                            io.cv.wait(lk, [&] { return !io.pending.empty(); });
                        while (!io.pending.empty()) {
                            batch.push_back(std::move(io.pending.front()));
                            io.pending.pop_front();
                        }
                    }
                    for (auto& it : batch) {
                        auto conn = it.first;
                        if (conn->cancel.load()) { conn_finish(conn.get()); continue; }
                        std::string path = it.second.path;
                        const std::size_t qpos = path.find('?');
                        if (qpos != std::string::npos) path = path.substr(0, qpos);
                        const std::string& method = it.second.method;
                        if (path == "/health" && method == "GET") {
                            conn_send_json(conn.get(), 200, build_health_json());
                            conn_finish(conn.get());
                            continue;
                        }
                        if (path == "/v1/models" && method == "GET") {
                            const long long created = static_cast<long long>(std::time(nullptr));
                            std::ostringstream body;
                            body << "{\"object\":\"list\",\"data\":[{\"id\":\"" << model_id
                                 << "\",\"object\":\"model\",\"created\":" << created
                                 << ",\"owned_by\":\"ternary-metal-engine\""
                                 << ",\"model_format\":\"" << cur_model_format_name << "\""
                                 << ",\"slots\":" << serve_slots << "}]}";
                            conn_send_json(conn.get(), 200, body.str());
                            conn_finish(conn.get());
                            continue;
                        }
                        if (path.rfind("/v1/models/", 0) == 0) {
                            if (method != "GET") {
                                conn_send_json(conn.get(), 405, json_error("method not allowed; use GET"));
                                conn_finish(conn.get());
                                continue;
                            }
                            const std::string id = path.substr(std::string("/v1/models/").size());
                            if (id != model_id) {
                                conn_send_json(conn.get(), 404, json_error("model not found: " + id));
                                conn_finish(conn.get());
                                continue;
                            }
                            const long long created = static_cast<long long>(std::time(nullptr));
                            conn_send_json(conn.get(), 200, "{\"id\":\"" + model_id + "\",\"object\":\"model\",\"created\":" +
                                            std::to_string(created) + ",\"owned_by\":\"ternary-metal-engine\""
                                            ",\"model_format\":\"" + cur_model_format_name + "\"}");
                            conn_finish(conn.get());
                            continue;
                        }
                        if (path == "/v1/chat/completions") {
                            if (method != "POST") {
                                conn_send_json(conn.get(), 405, json_error("method not allowed; use POST"));
                                conn_finish(conn.get());
                                continue;
                            }
                            GenSpec spec;
                            try {
                                if (!parse_chat_spec(conn.get(), it.second, spec)) {
                                    conn_finish(conn.get());
                                    continue;
                                }
                            } catch (const std::exception& ex) {
                                conn_send_json(conn.get(), 400, json_error(ex.what()));
                                conn_finish(conn.get());
                                continue;
                            }
                            auto job = std::make_unique<SchedJob>();
                            job->conn = conn;
                            job->spec = std::move(spec);
                            job->cid = ++req_counter;
                            job->cmpl_id = "chatcmpl-" + std::to_string(job->cid);
                            job->created = static_cast<long long>(std::time(nullptr));
                            queued_jobs.push_back(std::move(job));
                            continue;
                        }
                        conn_send_json(conn.get(), 404, json_error("unknown endpoint: " + path));
                        conn_finish(conn.get());
                    }
                    while (!queued_jobs.empty()) {
                        int free_s = -1;
                        for (uint32_t s = 0; s < n_slots; ++s)
                            if (!slots[s].busy) { free_s = int(s); break; }
                        if (free_s < 0) break;
                        auto job = std::move(queued_jobs.front());
                        queued_jobs.pop_front();
                        if (job->conn->cancel.load()) { conn_finish(job->conn.get()); continue; }
                        assign_job(uint32_t(free_s), std::move(job));
                    }
                    // Run exactly ONE quantum per outer iteration, then loop back to drain
                    // pending I/O (control endpoints stay responsive between quanta).
                    // Hybrid W6-T4/W7-T2 scheduler: gather decoding slots (prefill finished)
                    // in round-robin order; 1 decoder -> solo step_slot; 2..8 decoders -> one
                    // batched M=B weight pass. Joining prefills (<=256-token slices) alternate
                    // with decode quanta so active SSE streams keep flowing.
                    if (active_count > 0) {
                        std::vector<uint32_t> dec, pf;
                        for (uint32_t k = 0; k < n_slots; ++k) {
                            const uint32_t s = (rr + k) % n_slots;
                            if (!slots[s].busy || !slots[s].job) continue;
                            const SchedJob& job = *slots[s].job;
                            if (job.pf_done && job.post_done) dec.push_back(s);
                            else pf.push_back(s);
                        }
                        static const bool sched_dbg = (std::getenv("BONSAI2_SCHED_DEBUG") != nullptr);
                        if (sched_dbg) {
                            std::fprintf(stderr, "[sched] dec=%zu pf=%zu lastpf=%d", dec.size(), pf.size(), int(last_was_prefill));
                            for (uint32_t s : dec) std::fprintf(stderr, " d%u(gen=%zu,pos=%u,fb=%d)", s,
                                slots[s].job->gen.size(), slots[s].job->pos, int(slots[s].job->in_mtp_fallback));
                            std::fprintf(stderr, "\n");
                        }
                        bool do_prefill = false;
                        if (pf.empty()) do_prefill = false;
                        else if (dec.empty()) do_prefill = true;
                        else do_prefill = !last_was_prefill;  // interleave prefill chunk / decode step
                        if (do_prefill) {
                            const uint32_t s = pf[0];
                            // W9-2 H2c: when no decoding slots are active, use 1024-token prefill
                            // slices (multiple of 32; hits v2 slab + gdn_rec_split and reads
                            // weights 4x less often). Revert to serve_prefill_slice (256) whenever
                            // any decoding slot is active for smooth SSE interleaving.
                            const uint32_t no_dec_slice = (gdn_split_cap >= 32u)
                                ? std::min<uint32_t>(1024u, gdn_split_cap) : 1024u;
                            const uint32_t pf_slice = (!serve_slice_explicit && dec.empty() && serve_prefill_slice > 0u)
                                ? std::max<uint32_t>(serve_prefill_slice, no_dec_slice) : 0u;
                            const bool done = step_slot(s, pf_slice);
                            if (done) finish_slot(s);
                            stat_sched_prefill_quanta.fetch_add(1);
                            last_was_prefill = true;
                            rr = (s + 1u) % n_slots;
                        } else if (!dec.empty()) {
                            if (dec.size() >= 2u) {
                                run_batch_quantum(dec);
                                const uint32_t last = dec[std::min<size_t>(dec.size(), 8u) - 1u];
                                rr = (last + 1u) % n_slots;
                            } else {
                                const uint32_t s = dec[0];
                                const bool done = step_slot(s);
                                if (done) finish_slot(s);
                                stat_sched_solo_steps.fetch_add(1);
                                rr = (s + 1u) % n_slots;
                            }
                            last_was_prefill = false;
                        }
                    }
                }
            }
        }

        // Sync CoT NDJSON streaming CLI mode (--prompt <text> --tokenizer <tok> --ar-events)
        if (ar_events && !async_reasoning && serve_port == 0 && tok.loaded) {
            const auto t_start = std::chrono::steady_clock::now();
            auto elapsed_ms = [&]() {
                return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
            };
            double kv_mb = 0.0;
            for (const auto& ly : layers)
                if (!ly.is_linear) kv_mb += double(ly.k_cache.length + ly.v_cache.length) / (1024.0 * 1024.0);
            std::printf("{\"type\":\"init\",\"mode\":\"sync_cot\",\"model\":\"%s\",\"kv_rss_mb\":%.3f,\"kv_overhead_mb\":0.000,\"kv_bytes_copied\":0}\n",
                        tme::ar_json_escape(model_path).c_str(), kv_mb);
            std::fflush(stdout);
            std::memcpy(tok_buf.contents, prompt.data(), prompt.size() * 4);
            double gpu_ms = 0.0;
            uint32_t pos_s = uint32_t(prompt.size());
            run_target_all(pos_s, 0u, 0u, false, gpu_ms);
            uint32_t cur = static_cast<const uint32_t*>(out_tok.contents)[0];
            uint32_t think_end_id = 0xFFFFFFFFu;
            { auto ids = tok.encode("</think>"); if (ids.size() == 1u) think_end_id = ids[0]; }
            bool in_think = true, eos_hit = false;
            double ttft_t = -1.0, ttfa = -1.0;
            int n_think = 0, n_write = 0;
            std::string t_buf, w_buf;
            for (int step = 0; step < max_new; ++step) {
                if (cur == hdr.eos_token_id || (tok.im_end_id != 0u && cur == tok.im_end_id)) { eos_hit = true; break; }
                const double el = elapsed_ms();
                if (in_think && cur == think_end_id) {
                    in_think = false;
                } else {
                    std::string raw; tok.append_token_bytes(cur, raw);
                    std::string piece = utf8_sanitize(raw);
                    const char* st_name = in_think ? "thinker" : "writer";
                    if (in_think) {
                        if (ttft_t < 0.0) ttft_t = el;
                        ++n_think; t_buf += piece;
                    } else {
                        if (ttfa < 0.0) ttfa = el;
                        ++n_write; w_buf += piece;
                    }
                    std::printf("{\"type\":\"token\",\"stream\":\"%s\",\"token_id\":%u,\"text\":\"%s\",\"step\":%d,\"elapsed_ms\":%.3f,\"ttfa_ms\":%.3f}\n",
                                st_name, cur, tme::ar_json_escape(piece).c_str(), step, el, ttfa);
                    std::fflush(stdout);
                }
                if (step + 1 >= max_new || pos_s + 1u >= max_seq) break;
                static_cast<uint32_t*>(tok_buf.contents)[0] = cur;
                run_target_all(1u, pos_s++, 0u, false, gpu_ms);
                cur = static_cast<const uint32_t*>(out_tok.contents)[0];
            }
            const double wall = elapsed_ms();
            const int tot = n_think + n_write;
            std::printf("{\"type\":\"done\",\"mode\":\"sync_cot\",\"ttfa_ms\":%.3f,\"ttft_thinker_ms\":%.3f,\"wall_ms\":%.3f,\"gpu_ms\":%.3f,"
                        "\"thinker_tokens\":%d,\"writer_tokens\":%d,\"total_tokens\":%d,\"tok_s\":%.3f,"
                        "\"kv_rss_mb\":%.3f,\"kv_overhead_mb\":0.000,\"kv_bytes_copied\":0,"
                        "\"mode_checks\":0,\"mode_yes\":0,\"mode_no\":0,\"injections_applied\":0,\"eos\":%s,"
                        "\"writer_text\":\"%s\",\"thinker_text\":\"%s\"}\n",
                        ttfa, ttft_t, wall, gpu_ms, n_think, n_write, tot,
                        wall > 0.0 ? 1000.0 * double(tot) / wall : 0.0,
                        kv_mb, eos_hit ? "true" : "false",
                        tme::ar_json_escape(w_buf).c_str(), tme::ar_json_escape(t_buf).c_str());
            std::fflush(stdout);
            return 0;
        }

        std::mt19937 rng(seed);
        std::memcpy(tok_buf.contents, prompt.data(), prompt.size() * 4);
        double ttft_ms = 0.0;
        std::vector<uint32_t> gen;
        double gpu_sum = 0.0, wall_sum = 0.0; int dsteps = 0; uint32_t pos = uint32_t(prompt.size());
        if (mtp.loaded && !top5 && temp == 0.0f) {
            const uint32_t P = uint32_t(prompt.size());
            run_target_all(P, 0u, 0u, false, ttft_ms);
            uint32_t bonus = static_cast<const uint32_t*>(out_tok.contents)[0];
            gen.push_back(bonus);
            std::vector<uint32_t> mt_toks(P);
            for (uint32_t i = 0; i + 1u < P; ++i) mt_toks[i] = prompt[i + 1u];
            mt_toks[P - 1u] = bonus;
            std::memcpy(mtp.tok_buf.contents, mt_toks.data(), P * 4);
            std::memcpy(mtp.h_in_buf.contents, norm_buf.contents, std::size_t(P) * D * 2);
            double mtp_pf_ms = 0.0;
            run_mtp(P, mtp_pf_ms);
            ttft_ms += mtp_pf_ms;

            uint32_t rounds = 0, r_k1 = 0, r_k2 = 0, total_drafted = 0, total_accepted = 0;
            uint32_t drafts[3] = {0, 0, 0};
            while (int(gen.size()) < max_new && pos + max_k + 1u <= max_seq && gen.back() != hdr.eos_token_id) {
                auto tw0 = std::chrono::steady_clock::now();
                double rgpu = 0.0;
                const uint32_t cur_k = adaptive_k ? adapt_cur_k(mtp.seed_margin, pos) : draft_k;
                if (cur_k == 1u) ++r_k1; else if (cur_k == 2u) ++r_k2;
                drafts[0] = mtp.seed_token;
                mtp.round_appended = 0;
                for (uint32_t j = 1u; j < cur_k; ++j) {
                    static_cast<uint32_t*>(mtp.tok_buf.contents)[0] = drafts[j - 1u];
                    const void* hsrc = (j == 1u) ? mtp.seed_hidden.contents : mtp.out_buf.contents;
                    std::memcpy(mtp.h_in_buf.contents, hsrc, std::size_t(D) * 2);
                    drafts[j] = run_mtp(1u, rgpu);
                    ++mtp.round_appended;
                }
                const uint32_t Mv = cur_k + 1u;
                uint32_t* tb = static_cast<uint32_t*>(tok_buf.contents);
                tb[0] = gen.back();
                for (uint32_t j = 0u; j < cur_k; ++j) tb[j + 1u] = drafts[j];
                run_target_all(Mv, pos, 1u, true, rgpu);
                const uint32_t* y = static_cast<const uint32_t*>(out_tok.contents);
                uint32_t accepted = 0;
                while (accepted < cur_k && y[accepted] == drafts[accepted]) ++accepted;
                for (auto& ly : layers) if (ly.is_linear) ly.cur_slot = gdn_snap_slots[accepted];
                pos += accepted + 1u;
                const std::size_t prev_sz = gen.size();
                for (uint32_t j = 0u; j < accepted && int(gen.size()) < max_new; ++j) gen.push_back(drafts[j]);
                if (int(gen.size()) < max_new && gen.back() != hdr.eos_token_id) gen.push_back(y[accepted]);
                const int emitted = int(gen.size() - prev_sz);
                total_drafted += cur_k; total_accepted += accepted; ++rounds;
                if (int(gen.size()) >= max_new || gen.back() == hdr.eos_token_id || pos + max_k + 1u > max_seq) {
                    wall_sum += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
                    gpu_sum += rgpu; dsteps += emitted; break;
                }
                const uint32_t keep = std::min(accepted, mtp.round_appended);
                mtp.mtp_pos -= (mtp.round_appended - keep);
                uint32_t n_up = 0;
                uint32_t* mt = static_cast<uint32_t*>(mtp.tok_buf.contents);
                char* mh = static_cast<char*>(mtp.h_in_buf.contents);
                const char* vh = static_cast<const char*>(norm_buf.contents);
                for (uint32_t j = keep; j < accepted; ++j) {
                    mt[n_up] = drafts[j];
                    std::memcpy(mh + std::size_t(n_up) * D * 2, vh + std::size_t(j) * D * 2, std::size_t(D) * 2);
                    ++n_up;
                }
                mt[n_up] = y[accepted];
                std::memcpy(mh + std::size_t(n_up) * D * 2, vh + std::size_t(accepted) * D * 2, std::size_t(D) * 2);
                ++n_up;
                run_mtp(n_up, rgpu);
                wall_sum += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
                gpu_sum += rgpu; dsteps += emitted;
            }
            if (adaptive_k)
                std::fprintf(stderr, "MTP (adaptive 1..2, thr=%.2f): rounds=%u (k1=%u, k2=%u) | accept=%u/%u (%.1f%%) | %.2f tok/round\n",
                             adapt_thresh, rounds, r_k1, r_k2, total_accepted, total_drafted,
                             total_drafted ? 100.0 * total_accepted / total_drafted : 0.0,
                             rounds ? double(dsteps) / rounds : 0.0);
            else
                std::fprintf(stderr, "MTP (k=%u): rounds=%u | accept=%u/%u (%.1f%%) | %.2f tok/round\n",
                             draft_k, rounds, total_accepted, total_drafted,
                             total_drafted ? 100.0 * total_accepted / total_drafted : 0.0,
                             rounds ? double(dsteps) / rounds : 0.0);
        } else if (mtp.loaded && temp > 0.0f && !top5) {
            const uint32_t P = uint32_t(prompt.size());
            run_target_all(P, 0u, 0u, false, ttft_ms, true);
            uint32_t bonus = sample_dist(build_top_p_dist(static_cast<const float*>(logits.contents), V, temp, top_p), rng);
            gen.push_back(bonus);
            std::vector<uint32_t> mt_toks(P);
            for (uint32_t i = 0; i + 1u < P; ++i) mt_toks[i] = prompt[i + 1u];
            mt_toks[P - 1u] = bonus;
            std::memcpy(mtp.tok_buf.contents, mt_toks.data(), P * 4);
            std::memcpy(mtp.h_in_buf.contents, norm_buf.contents, std::size_t(P) * D * 2);
            double mtp_pf_ms = 0.0;
            run_mtp(P, mtp_pf_ms);
            ttft_ms += mtp_pf_ms;
            ProbDist q_dist = build_top_p_dist(static_cast<const float*>(logits.contents), V, temp, top_p);
            uint32_t rounds = 0, total_accepted = 0;
            std::uniform_real_distribution<float> u01(0.0f, 1.0f);
            while (int(gen.size()) < max_new && pos + 2u <= max_seq && gen.back() != hdr.eos_token_id) {
                auto tw0 = std::chrono::steady_clock::now();
                double rgpu = 0.0;
                const uint32_t d0 = sample_dist(q_dist, rng);
                uint32_t* tb = static_cast<uint32_t*>(tok_buf.contents);
                tb[0] = gen.back(); tb[1] = d0;
                run_target_all(2u, pos, 1u, true, rgpu, true);
                const float* p_all = static_cast<const float*>(logits_m2.contents);
                const ProbDist p0 = build_top_p_dist(p_all, V, temp, top_p);
                const float ratio = p0.lookup(d0) / std::max(q_dist.lookup(d0), 1e-12f);
                const uint32_t accepted = (u01(rng) < std::min(1.0f, ratio)) ? 1u : 0u;
                const uint32_t y_next = accepted
                    ? sample_dist(build_top_p_dist(p_all + V, V, temp, top_p), rng)
                    : sample_residual(p0, q_dist, rng);
                for (auto& ly : layers) if (ly.is_linear) ly.cur_slot = gdn_snap_slots[accepted];
                pos += accepted + 1u;
                const std::size_t prev_sz = gen.size();
                if (accepted) gen.push_back(d0);
                if (int(gen.size()) < max_new && gen.back() != hdr.eos_token_id) gen.push_back(y_next);
                const int emitted = int(gen.size() - prev_sz);
                total_accepted += accepted; ++rounds;
                if (int(gen.size()) >= max_new || gen.back() == hdr.eos_token_id || pos + 2u > max_seq) {
                    wall_sum += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
                    gpu_sum += rgpu; dsteps += emitted; break;
                }
                uint32_t* mt = static_cast<uint32_t*>(mtp.tok_buf.contents);
                char* mh = static_cast<char*>(mtp.h_in_buf.contents);
                const char* vh = static_cast<const char*>(norm_buf.contents);
                uint32_t n_up = 0;
                if (accepted) { mt[n_up] = d0; std::memcpy(mh, vh, std::size_t(D) * 2); ++n_up; }
                mt[n_up] = y_next;
                std::memcpy(mh + std::size_t(n_up) * D * 2, vh + std::size_t(accepted) * D * 2, std::size_t(D) * 2);
                ++n_up;
                run_mtp(n_up, rgpu);
                q_dist = build_top_p_dist(static_cast<const float*>(logits.contents), V, temp, top_p);
                wall_sum += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
                gpu_sum += rgpu; dsteps += emitted;
            }
            std::fprintf(stderr, "MTP-Sample (k=1, T=%.2f, p=%.2f): rounds=%u | accept=%u/%u (%.1f%%) | %.2f tok/round\n",
                         temp, top_p, rounds, total_accepted, rounds,
                         rounds ? 100.0 * total_accepted / rounds : 0.0,
                         rounds ? double(dsteps) / rounds : 0.0);
        } else {
            const uint32_t P = uint32_t(prompt.size());
            uint32_t prefill_M = P, prefill_pos = 0u;
            double prefix_load_ms = 0.0, prefix_file_mb = 0.0;
            // Computed lazily only when prefix snapshots are used, so the normal CLI path is untouched.
            uint64_t model_fp = 0u;
            if (!load_prefix_path.empty() || !save_prefix_path.empty())
                model_fp = model_fingerprint(model_path, hdr);
            if (!load_prefix_path.empty()) {
                PrefixRestoreInfo pi = load_prefix_snapshot(load_prefix_path, hdr, layers, flags, prompt, max_seq, model_fp);
                prefill_M = P - pi.prefix_len;
                prefill_pos = pi.prefix_len;
                prefix_load_ms = pi.load_ms;
                prefix_file_mb = pi.file_mb;
                std::memcpy(tok_buf.contents, prompt.data() + pi.prefix_len, std::size_t(prefill_M) * 4u);
            }
            bool want_l = (temp > 0.0f) || top5 || !dump_logits_path.empty();
            if (!save_prefix_path.empty()) {
                double pf_ms = 0.0;
                run_step(P, 0u, pf_ms, false);
                write_prefix_snapshot(save_prefix_path, hdr, layers, flags, prompt, max_seq, P, model_fp);
                std::fprintf(stderr, "PREFIX saved pos=%u -> %s (%.1f MB) | prefill %.2f ms\n",
                             P, save_prefix_path.c_str(), file_size_mb(save_prefix_path), pf_ms);
                std::fprintf(stderr, "TTFT (%zu prompt tok): %.2f ms | Decode (0 tok): 0.00 ms/tok GPU (0.0 tok/s) | 0.00 ms/tok wall (0.0 tok/s)\n",
                             prompt.size(), pf_ms);
                return 0;
            }
            double prefill_gpu_ms = 0.0;
            uint32_t next_tok = run_step(prefill_M, prefill_pos, prefill_gpu_ms, want_l);
            ttft_ms = prefix_load_ms + prefill_gpu_ms;
            if (!load_prefix_path.empty())
                std::fprintf(stderr, "PREFIX restored pos=%u from %s (%.1f MB) in %.2f ms | suffix %u tok prefill %.2f ms | total TTFT %.2f ms\n",
                             prefill_pos, load_prefix_path.c_str(), prefix_file_mb, prefix_load_ms,
                             prefill_M, prefill_gpu_ms, ttft_ms);
            if (want_l) {
                const float* lp = static_cast<const float*>(logits.contents);
                if (top5) {
                    std::vector<uint32_t> ord(V); for (uint32_t i = 0; i < V; ++i) ord[i] = i;
                    std::partial_sort(ord.begin(), ord.begin() + 5, ord.end(), [&](uint32_t a, uint32_t b) { return lp[a] > lp[b]; });
                    std::fprintf(stderr, "TOP-5:");
                    for (int k = 0; k < 5; ++k) std::fprintf(stderr, " (%u: %.3f)", ord[k], lp[ord[k]]);
                    std::fprintf(stderr, "\n");
                    next_tok = ord[0];
                } else if (temp > 0.0f) next_tok = sample_dist(build_top_p_dist(lp, V, temp, top_p), rng);
                if (!dump_logits_path.empty()) {
                    // Audit-only: dump final-token logits as raw native float32 [V]; greedy argmax
                    // (lowest id on ties) feeds the normal decode path when temp<=0 and !top5.
                    uint32_t am = 0u; float best = lp[0];
                    for (uint32_t i = 1u; i < V; ++i)
                        if (lp[i] > best || (lp[i] == best && i < am)) { best = lp[i]; am = i; }
                    std::ofstream ofs(dump_logits_path, std::ios::binary | std::ios::trunc);
                    if (!ofs) throw std::runtime_error("Cannot open --dump-logits file for write: " + dump_logits_path);
                    ofs.write(reinterpret_cast<const char*>(lp), std::streamsize(std::size_t(V) * sizeof(float)));
                    ofs.flush();
                    if (!ofs) throw std::runtime_error("Failed writing --dump-logits file: " + dump_logits_path);
                    if (!top5 && temp <= 0.0f) next_tok = am;
                    std::fprintf(stderr, "LOGITS dumped V=%u float32 (%.2f MB) -> %s | greedy_argmax=%u (%.4f)\n",
                                 V, double(std::size_t(V) * sizeof(float)) / 1e6, dump_logits_path.c_str(), am, best);
                }
            }
            gen.push_back(next_tok);
            if (temp <= 0.0f && async_depth >= 2 && next_tok != hdr.eos_token_id && max_new > 1) {
                id<MTLBuffer> tok_ring = mk(std::max<std::size_t>(16, std::size_t(max_new + 8)) * 4);
                uint32_t* rp = static_cast<uint32_t*>(tok_ring.contents);
                rp[0] = next_tok;
                struct InflightCb { id<MTLCommandBuffer> cb; int step; };
                std::vector<InflightCb> inflight; inflight.reserve(async_depth + 2);
                std::size_t head = 0; bool hit_eos = false;
                const auto wt0 = std::chrono::steady_clock::now(); auto wt1 = wt0;
                for (int s = 1; s < max_new && pos < max_seq && !hit_eos; ++s) {
                    id<MTLCommandBuffer> cb = enqueue_decode_m1(pos, tok_ring, NSUInteger(s - 1) * 4, tok_ring, NSUInteger(s) * 4);
                    inflight.push_back({cb, s}); ++pos;
                    if (int(inflight.size() - head) >= async_depth) {
                        InflightCb d = inflight[head++]; [d.cb waitUntilCompleted];
                        const uint32_t tk = rp[d.step];
                        gpu_sum += ([d.cb GPUEndTime] - [d.cb GPUStartTime]) * 1e3;
                        ++dsteps; gen.push_back(tk); wt1 = std::chrono::steady_clock::now();
                        if (tk == hdr.eos_token_id) hit_eos = true;
                    }
                }
                while (head < inflight.size()) {
                    InflightCb d = inflight[head++]; [d.cb waitUntilCompleted];
                    if (!hit_eos) {
                        const uint32_t tk = rp[d.step];
                        gpu_sum += ([d.cb GPUEndTime] - [d.cb GPUStartTime]) * 1e3;
                        ++dsteps; gen.push_back(tk); wt1 = std::chrono::steady_clock::now();
                        if (tk == hdr.eos_token_id) hit_eos = true;
                    }
                }
                wall_sum = std::chrono::duration<double, std::milli>(wt1 - wt0).count();
            } else {
                for (int s = 1; s < max_new && pos < max_seq; ++s) {
                    if (next_tok == hdr.eos_token_id) break;
                    static_cast<uint32_t*>(tok_buf.contents)[0] = next_tok;
                    double dt = 0.0; auto tw0 = std::chrono::steady_clock::now();
                    next_tok = run_step(1u, pos, dt, temp > 0.0f);
                    if (temp > 0.0f) next_tok = sample_dist(build_top_p_dist(static_cast<const float*>(logits.contents), V, temp, top_p), rng);
                    wall_sum += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
                    gpu_sum += dt; ++dsteps; ++pos; gen.push_back(next_tok);
                }
            }
        }
        std::fprintf(stderr, "TTFT (%zu prompt tok): %.2f ms | Decode (%d tok): %.2f ms/tok GPU (%.1f tok/s) | %.2f ms/tok wall (%.1f tok/s)\n",
                     prompt.size(), ttft_ms, dsteps,
                     dsteps ? gpu_sum / dsteps : 0.0, dsteps ? 1000.0 * dsteps / gpu_sum : 0.0,
                     dsteps ? wall_sum / dsteps : 0.0, dsteps ? 1000.0 * dsteps / wall_sum : 0.0);
        if (profile) {
            auto tcb = [&](auto&& fn) {
                double s = 0;
                for (int r = 0; r < 6; ++r) @autoreleasepool {
                    id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                    fn(e); [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    if (r >= 2) s += ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
                }
                return s / 4.0;
            };
            double ms_gdn  = tcb([&](id<MTLComputeCommandEncoder> e) { enc_layers(e, 1u, pos, 1); });
            double ms_attn = tcb([&](id<MTLComputeCommandEncoder> e) { enc_layers(e, 1u, pos, 2); });
            double ms_lm   = tcb([&](id<MTLComputeCommandEncoder> e) {
                uint32_t vp[2] = {V, D};
                [e setComputePipelineState:ps.lm_arg];
                [e setBuffer:rot_buf offset:0 atIndex:0]; [e setBuffer:lm_h.w offset:0 atIndex:1];
                [e setBuffer:lm_h.s offset:0 atIndex:2]; [e setBuffer:tg_v offset:0 atIndex:3];
                [e setBuffer:tg_i offset:0 atIndex:4]; [e setBuffer:gs_buf offset:0 atIndex:5];
                [e setBytes:vp length:sizeof(vp) atIndex:6];
                [e dispatchThreadgroups:MTLSizeMake(lm_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [e setComputePipelineState:ps.arg_red];
                [e setBuffer:tg_v offset:0 atIndex:0]; [e setBuffer:tg_i offset:0 atIndex:1];
                [e setBuffer:out_tok offset:0 atIndex:2]; [e setBytes:&lm_tgs length:sizeof(lm_tgs) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            });
            std::fprintf(stderr, "PROFILE (pos=%u): GDN-layers=%.2f ms | FullAttn-layers=%.2f ms | lm_head(248k)=%.2f ms | sum=%.2f ms\n",
                         pos, ms_gdn, ms_attn, ms_lm, ms_gdn + ms_attn + ms_lm);
            for (uint32_t pm = 2u; pm <= lm_mt_mult; ++pm) {
                double pg = tcb([&](id<MTLComputeCommandEncoder> e) { enc_layers(e, pm, pos, 1, 1u); });
                double pa = tcb([&](id<MTLComputeCommandEncoder> e) { enc_layers(e, pm, pos, 2, 1u); });
                double pl = tcb([&](id<MTLComputeCommandEncoder> e) { enc_lm_arg_mt(e, pm); });
                std::fprintf(stderr, "PROFILE M=%u: GDN=%.2f ms | Attn=%.2f ms | lm_head=%.2f ms | sum=%.2f ms\n",
                             pm, pg, pa, pl, pg + pa + pl);
            }
        }
        for (std::size_t i = 0; i < gen.size(); ++i) std::printf("%s%u", i ? "," : "", gen[i]);
        std::printf("\n");
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "Fatal: %s\n", ex.what()); return 1;
    }
} }
