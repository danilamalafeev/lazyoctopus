#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <thread>
#include <fcntl.h>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include "bonsai2_mtp.hpp"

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
struct Q35NormParams   { uint32_t M, D; float eps; uint32_t pad; };
struct Q35FwhtParams   { uint32_t M, D, block, inverse; float inv_sqrt_b; uint32_t p0, p1, p2; };
struct Q35GdnParams    { uint32_t M, nk, nv, dk, dv, conv_k; float eps; uint32_t pad; };
struct Q35AttnParams   { uint32_t M, nh, nkv, hd, rotary_dim, pos, max_seq, pad; float eps, theta, scale, pad2; };
struct Q35FusedParams  { uint32_t M, D, flags, pad; float inv_sqrt_b, eps, pad2, pad3; };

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
    id<MTLComputePipelineState> q2_b243_pair_m2 = nil, q2_b243_pair_m3 = nil;
    id<MTLComputePipelineState> lm_arg_b243_m2 = nil, lm_arg_b243_m3 = nil, lm_arg_b243_m4 = nil;
    id<MTLComputePipelineState> lm_b243 = nil, lm_top2_b243 = nil;
    id<MTLComputePipelineState> q2_b243_int8_mpp = nil, q2_b243_int8_mpp128 = nil;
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

static void enc_q2(id<MTLComputeCommandEncoder> e, const Q35Psos& ps, id<MTLBuffer> x, id<MTLBuffer> gs,
                   id<MTLBuffer> xq, id<MTLBuffer> sx, const Q2Proj& pr, id<MTLBuffer> y, uint32_t M,
                   bool prefill_fp16 = false) {
    const uint32_t ng = pr.K >> 7;
    if (pr.b243) {
        // Base-243 opt-in layout. M>=8 prefill: W8A8 int8 OTF MPP (bit-exact B_tg bytes).
        if (M >= 8u) {
            if (!prefill_fp16 && ps.q2_int8_mpp != nil && ps.q2_b243_int8_mpp != nil &&
                ps.q2_quant != nil && (ng & 1u) == 0u && pr.sma != nil) {
                uint32_t qp[4] = {M, pr.K, ng, 0u};
                [e setComputePipelineState:ps.q2_quant];
                [e setBuffer:x offset:0 atIndex:0];
                [e setBuffer:xq offset:0 atIndex:1];
                [e setBuffer:sx offset:0 atIndex:2];
                [e setBytes:qp length:sizeof(qp) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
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
        // M=1..7 decode/verify: m4 blocks + m1/m2/m3 remainder (same arithmetic order as v1).
        const uint32_t full4 = M >> 2;
        if (full4 > 0u) {
            for (uint32_t mb = 0u; mb < full4; ++mb) {
                const uint32_t m0 = mb * 4u;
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
            }
        }
        const uint32_t rem = M & 3u;
        if (rem > 0u) {
            const uint32_t done = full4 * 4u;
            const uint32_t n_tg = (pr.N + 7u) / 8u;
            Q35LinearParams lp{rem, pr.N, pr.K, ng};
            id<MTLComputePipelineState> p = (rem == 1u) ? ps.q2_b243_m1 : (rem == 2u) ? ps.q2_b243_m2 : ps.q2_b243_m3;
            [e setComputePipelineState:p];
            [e setBuffer:x offset:NSUInteger(done) * pr.K * 2 atIndex:0];
            [e setBuffer:pr.wa offset:0 atIndex:1]; [e setBuffer:pr.wb offset:0 atIndex:2];
            [e setBuffer:pr.s offset:0 atIndex:3];
            [e setBuffer:y offset:NSUInteger(done) * pr.N * 2 atIndex:4];
            [e setBuffer:gs offset:NSUInteger(done) * ng * 4 atIndex:5];
            [e setBytes:&lp length:sizeof(lp) atIndex:6];
            [e setBuffer:g_b243_lut offset:0 atIndex:7];
            [e dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
        return;
    }
    if (M >= 8u && ps.q2_mpp32 != nil) {
        if (!prefill_fp16 && ps.q2_int8_mpp != nil && ps.q2_quant != nil && (ng & 1u) == 0u && pr.sma != nil) {
            uint32_t qp[4] = {M, pr.K, ng, 0u};
            [e setComputePipelineState:ps.q2_quant];
            [e setBuffer:x offset:0 atIndex:0];
            [e setBuffer:xq offset:0 atIndex:1];
            [e setBuffer:sx offset:0 atIndex:2];
            [e setBytes:qp length:sizeof(qp) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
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
    const uint32_t full4 = M >> 2;
    if (full4 > 0u) {
        const uint32_t n_tg_xs = (pr.N + R - 1u) / R;
        for (uint32_t mb = 0u; mb < full4; ++mb) {
            const uint32_t m0 = mb * 4u;
            Q35LinearParams lp{4u, pr.N, pr.K, ng};
            [e setComputePipelineState:ps.q2_xs4];
            [e setBuffer:x offset:NSUInteger(m0) * pr.K * 2 atIndex:0]; [e setBuffer:pr.w offset:0 atIndex:1];
            [e setBuffer:pr.s offset:0 atIndex:2];
            [e setBuffer:y offset:NSUInteger(m0) * pr.N * 2 atIndex:3];
            [e setBuffer:gs offset:NSUInteger(m0) * ng * 4 atIndex:4]; [e setBytes:&lp length:sizeof(lp) atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake(n_tg_xs, 1, 1) threadsPerThreadgroup:MTLSizeMake(R * 8u, 1, 1)];
        }
    }
    const uint32_t rem = M & 3u;
    if (rem > 0u) {
        const uint32_t done = full4 * 4u;
        const uint32_t n_tg = (pr.N + 7u) / 8u;
        Q35LinearParams lp{rem, pr.N, pr.K, ng};
        id<MTLComputePipelineState> p = (rem == 1u) ? ps.q2_m1 : (rem == 2u) ? ps.q2_m2 : ps.q2_m3;
        [e setComputePipelineState:p];
        [e setBuffer:x offset:NSUInteger(done) * pr.K * 2 atIndex:0]; [e setBuffer:pr.w offset:0 atIndex:1];
        [e setBuffer:pr.s offset:0 atIndex:2];
        [e setBuffer:y offset:NSUInteger(done) * pr.N * 2 atIndex:3];
        [e setBuffer:gs offset:NSUInteger(done) * ng * 4 atIndex:4]; [e setBytes:&lp length:sizeof(lp) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
}

// H2: fused norm/fwht/quant + pre-quantized W8A8 GEMM helpers (exact same dispatches
// as enc_q2's int8 branch, minus the separate quantize dispatch).
static void enc_q2_preq(id<MTLComputeCommandEncoder> e, const Q35Psos& ps, id<MTLBuffer> xq, id<MTLBuffer> sx,
                        const Q2Proj& pr, id<MTLBuffer> y, uint32_t M) {
    const uint32_t ng = pr.K >> 7;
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
                        const Q2Proj& pr2, id<MTLBuffer> y2, uint32_t M, bool prefill_fp16 = false) {
    if (pr1.b243 || pr2.b243) {
        if (!pr1.b243 || !pr2.b243 || pr1.K != pr2.K)
            throw std::runtime_error("BQ350002 Base-243: pair kernel requires matched Base-243 projections");
        if (M >= 1u && M <= 3u) {
            const uint32_t ng = pr1.K >> 7;
            Q35LinearParams lp{M, pr1.N, pr1.K, ng};
            uint32_t N2 = pr2.N;
            const uint32_t n_tg = (pr1.N + pr2.N + 7u) / 8u;
            id<MTLComputePipelineState> p = (M == 1u) ? ps.q2_b243_pair_m1
                : (M == 2u) ? ps.q2_b243_pair_m2 : ps.q2_b243_pair_m3;
            [e setComputePipelineState:p];
            [e setBuffer:x offset:0 atIndex:0];
            [e setBuffer:pr1.wa offset:0 atIndex:1]; [e setBuffer:pr1.wb offset:0 atIndex:2];
            [e setBuffer:pr1.s offset:0 atIndex:3]; [e setBuffer:y1 offset:0 atIndex:4];
            [e setBuffer:pr2.wa offset:0 atIndex:5]; [e setBuffer:pr2.wb offset:0 atIndex:6];
            [e setBuffer:pr2.s offset:0 atIndex:7]; [e setBuffer:y2 offset:0 atIndex:8];
            [e setBuffer:gs offset:0 atIndex:9]; [e setBytes:&lp length:sizeof(lp) atIndex:10];
            [e setBytes:&N2 length:sizeof(N2) atIndex:11];
            [e setBuffer:g_b243_lut offset:0 atIndex:12];
            [e dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            return;
        }
        enc_q2(e, ps, x, gs, xq, sx, pr1, y1, M, prefill_fp16);
        enc_q2(e, ps, x, gs, xq, sx, pr2, y2, M, prefill_fp16);
        return;
    }
    if (!prefill_fp16 && M >= 1u && M <= 3u && pr1.K == pr2.K) {
        const uint32_t ng = pr1.K >> 7;
        Q35LinearParams lp{M, pr1.N, pr1.K, ng};
        uint32_t N2 = pr2.N;
        id<MTLComputePipelineState> p = (M == 1u) ? ps.q2_pair_m1 : (M == 2u) ? ps.q2_pair_m2 : ps.q2_pair_m3;
        const uint32_t n_tg = (pr1.N + pr2.N + 7u) / 8u;
        [e setComputePipelineState:p];
        [e setBuffer:x offset:0 atIndex:0];
        [e setBuffer:pr1.w offset:0 atIndex:1]; [e setBuffer:pr1.s offset:0 atIndex:2]; [e setBuffer:y1 offset:0 atIndex:3];
        [e setBuffer:pr2.w offset:0 atIndex:4]; [e setBuffer:pr2.s offset:0 atIndex:5]; [e setBuffer:y2 offset:0 atIndex:6];
        [e setBuffer:gs offset:0 atIndex:7]; [e setBytes:&lp length:sizeof(lp) atIndex:8];
        [e setBytes:&N2 length:sizeof(N2) atIndex:9];
        [e dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        return;
    }
    enc_q2(e, ps, x, gs, xq, sx, pr1, y1, M, prefill_fp16);
    enc_q2(e, ps, x, gs, xq, sx, pr2, y2, M, prefill_fp16);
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

static void enc_q35_attn(id<MTLComputeCommandEncoder> e, const Q35Psos& ps, const Bq35Header& hdr,
                         const Q35Layer& ly, id<MTLBuffer> qkv, id<MTLBuffer> attn_out,
                         uint32_t M, uint32_t pos, uint32_t max_seq,
                         id<MTLBuffer> q_rot, id<MTLBuffer> part) {
    const uint32_t qkv_stride = hdr.nh * 512u + 2u * hdr.nkv * 256u;
    const uint32_t o_stride   = hdr.nh * 256u;
    if (M >= 8u) {
        Q35AttnParams ap{M, hdr.nh, hdr.nkv, hdr.hd, hdr.rotary_dim, pos, max_seq, 0u,
                         hdr.eps, hdr.rope_theta, 1.0f / std::sqrt(float(hdr.hd)), 0.0f};
        [e setComputePipelineState:ps.attn_kv];
        [e setBuffer:qkv offset:0 atIndex:0];
        [e setBuffer:ly.k_cache offset:0 atIndex:1]; [e setBuffer:ly.v_cache offset:0 atIndex:2];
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
            [e setBuffer:ly.k_cache offset:0 atIndex:1]; [e setBuffer:ly.v_cache offset:0 atIndex:2];
            [e setBuffer:attn_out offset:0 atIndex:3];
            [e setBuffer:q_rot offset:0 atIndex:4];
            [e setBytes:&ap length:sizeof(ap) atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake((M + 15u) / 16u, hdr.nh, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        const bool use_bq16 = (hdr.hd == 256u && hdr.rotary_dim == 64u && ps.attn_prefill16 != nil);
        [e setComputePipelineState:use_bq16 ? ps.attn_prefill16 : ps.attn_prefill];
        [e setBuffer:qkv offset:0 atIndex:0];
        [e setBuffer:ly.k_cache offset:0 atIndex:1]; [e setBuffer:ly.v_cache offset:0 atIndex:2];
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
        [e setBuffer:ly.k_cache offset:0 atIndex:1]; [e setBuffer:ly.v_cache offset:0 atIndex:2];
        [e setBuffer:q_rot offset:0 atIndex:3];
        [e setBuffer:ly.q_norm offset:0 atIndex:4]; [e setBuffer:ly.k_norm offset:0 atIndex:5];
        [e setBytes:&ap length:sizeof(ap) atIndex:6];
        [e dispatchThreadgroups:MTLSizeMake(hdr.nh, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        const bool use_mh = (hdr.nh == 6u * hdr.nkv && ps.split_mh1 != nil);
        const uint32_t nsplits = use_mh ? q35_split_n(pos) : 16u;
        if (use_mh) {
            [e setComputePipelineState:(M == 1u) ? ps.split_mh1
                                  : (M == 2u) ? ps.split_mh2
                                  : (M == 3u) ? ps.split_mh3 : ps.split_mh4];
            [e setBuffer:q_rot offset:0 atIndex:0];
            [e setBuffer:ly.k_cache offset:0 atIndex:1]; [e setBuffer:ly.v_cache offset:0 atIndex:2];
            [e setBuffer:part offset:0 atIndex:3];
            [e setBytes:&ap length:sizeof(ap) atIndex:4];
            const uint32_t ns = nsplits;
            [e setBytes:&ns length:sizeof(ns) atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake(hdr.nkv, nsplits, 1) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];
        } else {
            [e setComputePipelineState:(M == 1u) ? ps.split_stage1
                                  : (M == 2u) ? ps.split_stage1_b2
                                  : (M == 3u) ? ps.split_stage1_b3 : ps.split_stage1_b4];
            [e setBuffer:q_rot offset:0 atIndex:0];
            [e setBuffer:ly.k_cache offset:0 atIndex:1]; [e setBuffer:ly.v_cache offset:0 atIndex:2];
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
        [e setBuffer:ly.k_cache offset:0 atIndex:1]; [e setBuffer:ly.v_cache offset:0 atIndex:2];
        [e setBuffer:attn_out offset:NSUInteger(m) * o_stride * 2 atIndex:3];
        [e setBuffer:ly.q_norm offset:0 atIndex:4]; [e setBuffer:ly.k_norm offset:0 atIndex:5];
        [e setBytes:&ap length:sizeof(ap) atIndex:6];
        [e dispatchThreadgroups:MTLSizeMake(hdr.nh, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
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
    uint32_t reserved;
    uint64_t model_fingerprint; // FNV-1a 64 over model header/size/sampled weight bytes
};
#pragma pack(pop)
static_assert(sizeof(PrefixHeader) == 104, "PrefixHeader must be 104 bytes");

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
    ph.prefix_len = prefix_len; ph.max_seq = max_seq; ph.conv_dim = conv_dim; ph.reserved = 0u;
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
        ph.conv_dim != conv_dim || ph.reserved != 0u ||
        std::memcmp(&ph.eps, &hdr.eps, 4) != 0 || std::memcmp(&ph.rope_theta, &hdr.rope_theta, 4) != 0)
        throw std::runtime_error("Prefix snapshot model/shape mismatch");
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
            p += std::size_t(endp - start);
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

static void send_json(int fd, int status, const std::string& body, const std::string& extra_headers = "") {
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
    send_str(fd, h.str());
    send_str(fd, body);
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
        int prefill_chunk = 1024;  // T19/W2: auto-chunk prefill M > C (0 disables; --prefill-chunk overrides)
        std::string bind_addr = "127.0.0.1";
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--model" && i + 1 < argc) model_path = argv[++i];
            else if (a == "--mtp" && i + 1 < argc) mtp_path = argv[++i];
            else if (a == "--draft-k" && i + 1 < argc) draft_k = static_cast<uint32_t>(std::clamp(std::atoi(argv[++i]), 0, 3));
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
            else if (a == "--prefill-chunk" && i + 1 < argc) prefill_chunk = std::max(0, std::atoi(argv[++i]));
            else if (a == "--prefill-fp16") prefill_fp16 = true;  // audit: force FP16 OTF MPP prefill (skip T21 INT8)
            else if (a == "--dump-logits") {
                if (i + 1 >= argc) throw std::runtime_error("--dump-logits requires a file path");
                dump_logits_path = argv[++i];
            }
            else if (a == "--bind" && i + 1 < argc) bind_addr = argv[++i];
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
        }
        auto prompt = parse_ids(prompt_csv);
        if (prompt.empty()) throw std::runtime_error("Empty prompt");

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
        ps.q2_b243_pair_m2 = make_pso(dev, lib, "gemv_b243_pair_q35_m2");
        ps.q2_b243_pair_m3 = make_pso(dev, lib, "gemv_b243_pair_q35_m3");
        ps.lm_arg_b243_m2 = make_pso(dev, lib, "lm_head_b243_m2_argmax_q35");
        ps.lm_arg_b243_m3 = make_pso(dev, lib, "lm_head_b243_m3_argmax_q35");
        ps.lm_arg_b243_m4 = make_pso(dev, lib, "lm_head_b243_m4_argmax_q35");
        ps.lm_b243 = make_pso(dev, lib, "lm_head_b243_logits_q35");
        ps.lm_top2_b243 = make_pso(dev, lib, "lm_head_b243_m1_top2_q35");
        g_b243_lut = make_b243_lut(dev);
        g_b243_code_lut = make_b243_code_lut(dev);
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
                            ps.attn_prefill_mpp = make_pso(dev, mlib, "qwen35_attn_prefill_mpp");
                            ps.f16_dense_ab = make_pso(dev, mlib, "q35_f16_dense_ab_mpp");
                            mpp_ok = (ps.q2_mpp32 != nil);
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
        const uint32_t n_gdn_slots = mtp_path.empty() ? 1u : (max_k + 2u);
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
                ly.conv_pool = [dev newBufferWithLength:n_gdn_slots * 3ULL * conv_dim * 2 options:MTLResourceStorageModeShared];
                ly.ssm_pool  = [dev newBufferWithLength:std::size_t(n_gdn_slots) * hdr.nv * hdr.dv * hdr.dk * 4 options:MTLResourceStorageModeShared];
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
                const std::size_t kv_bytes = std::size_t(max_seq + 128u) * hdr.nkv * hdr.hd * 2;
                ly.k_cache = [dev newBufferWithLength:kv_bytes options:MTLResourceStorageModeShared];
                ly.v_cache = [dev newBufferWithLength:kv_bytes options:MTLResourceStorageModeShared];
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
        if (profile_kernels == "decode" || profile_kernels == "verify")
            max_m = std::max<uint32_t>(max_m, std::max<uint32_t>(profile_pos, 4u));
        if (profile_kernels == "prefill")
            max_m = std::max<uint32_t>(max_m, uint32_t(prompt.size()));
        auto mk = [&](std::size_t n) { return [dev newBufferWithLength:n options:MTLResourceStorageModeShared]; };
        // T19: when chunked prefill is enabled (plain CLI non-MTP path with M multiple of 256),
        // per-token work buffers only need one chunk's rows (max chunk length <= prefill_chunk),
        // cutting peak scratchpad RAM ~8x at pp4096/C=512. tok_buf still holds all prompt tokens
        // (embed reads chunk k at byte offset start*4).
        const bool can_shrink_work = (prefill_chunk > 0) && profile_kernels != "decode" && profile_kernels != "verify" &&
            mtp_path.empty() && serve_port == 0 && load_prefix_path.empty() &&
            (uint32_t(prefill_chunk) % 256u == 0u) && (uint32_t(prompt.size()) % 256u == 0u);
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
        id<MTLBuffer> logits = mk(std::size_t(V) * 4), out_tok = mk(32);
        id<MTLBuffer> attn_qrot = mk(std::size_t(std::max<uint32_t>(work_m + 32u, 4u)) * hdr.nh * hdr.hd * 2);
        id<MTLBuffer> attn_part = mk(std::size_t(4u) * hdr.nh * 32u * 260u * 4);
        const uint32_t lm_tgs = (V + 7u) / 8u;
        const uint32_t lm_mt_mult = mtp_path.empty() ? 1u : (max_k + 1u);
        id<MTLBuffer> tg_v = mk(std::size_t(lm_mt_mult) * lm_tgs * 4);
        id<MTLBuffer> tg_i = mk(std::size_t(lm_mt_mult) * lm_tgs * 4);
        id<MTLBuffer> logits_m2 = (!mtp_path.empty() && temp > 0.0f) ? mk(std::size_t(2u) * V * 4) : nil;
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
        // T19: chunked prefill gate. Chunk lengths and M must both be multiples of 256 so the
        // MPP kernel dispatch (bm256_bk256 vs bm128) and K-tile accumulation order stay identical
        // to the unchunked baseline per token -> exact greedy parity.
        auto chunk_enabled_for = [&](uint32_t M) -> bool {
            return prefill_chunk > 0 && (uint32_t(prefill_chunk) % 256u == 0u) &&
                   (M > uint32_t(prefill_chunk)) && (M % 256u == 0u);
        };
        auto enc_layers = [&](id<MTLComputeCommandEncoder> e, uint32_t M, uint32_t pos, int mode, uint32_t snap_mode = 0u) {
            bool saved_snaps = false;
            const float inv_sqrt_had = 1.0f / std::sqrt(float(hdr.had_block));
            const bool fuse_base = (mode == 0) && (M >= 8u) && !prefill_fp16 &&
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
            auto do_conv_rec = [&](id<MTLComputeCommandEncoder> e, const Q35Layer& ly, uint32_t Mm, uint32_t snap_mode, bool& saved_snaps) {
                uint32_t so[4] = {ly.cur_slot, ly.cur_slot, ly.cur_slot, ly.cur_slot};
                if (snap_mode != 0u) {
                    uint32_t k = 0;
                    for (uint32_t sl = 0; sl < n_gdn_slots && k < 4u; ++sl) if (sl != ly.cur_slot) so[k++] = sl;
                    if (!saved_snaps) { std::memcpy(gdn_snap_slots, so, sizeof(so)); saved_snaps = true; }
                }
                uint32_t cp[4] = {Mm, conv_dim, snap_mode, ly.cur_slot};
                const bool conv_par = (snap_mode == 0u && Mm >= 8u && ps.gdn_conv_par != nil);
                [e setComputePipelineState:conv_par ? ps.gdn_conv_par : ps.gdn_conv];
                [e setBuffer:qkv_buf offset:0 atIndex:0]; [e setBuffer:ly.conv_w offset:0 atIndex:1];
                [e setBuffer:ly.conv_pool offset:0 atIndex:2]; [e setBuffer:conv_out offset:0 atIndex:3];
                [e setBytes:cp length:sizeof(cp) atIndex:4]; [e setBytes:so length:sizeof(so) atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake((conv_dim + 255u) / 256u, conv_par ? (Mm + 3u) / 4u : 1u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                Q35GdnParams gp{Mm, hdr.nk, hdr.nv, hdr.dk, hdr.dv, hdr.conv_k, hdr.eps, ly.cur_slot | (snap_mode << 16)};
                [e setComputePipelineState:ps.gdn_rec];
                [e setBuffer:conv_out offset:0 atIndex:0]; [e setBuffer:z_buf offset:0 atIndex:1];
                [e setBuffer:a_buf offset:0 atIndex:2]; [e setBuffer:b_buf offset:0 atIndex:3];
                [e setBuffer:ly.A_log offset:0 atIndex:4]; [e setBuffer:ly.dt_bias offset:0 atIndex:5];
                [e setBuffer:ly.gdn_norm offset:0 atIndex:6]; [e setBuffer:ly.ssm_pool offset:0 atIndex:7];
                [e setBuffer:attn_out offset:0 atIndex:8]; [e setBytes:&gp length:sizeof(gp) atIndex:9];
                [e setBytes:so length:sizeof(so) atIndex:10];
                [e dispatchThreadgroups:MTLSizeMake(hdr.nv, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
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
                        do_conv_rec(e, ly, M, snap_mode, saved_snaps);
                        enc_fused_fwht_q(e, ps, attn_out, ly.out_signs, xq_buf, sx_buf, gs_buf, M, vd, inv_sqrt_had);
                        enc_q2_preq(e, ps, xq_buf, sx_buf, ly.out_proj, proj_out, M);
                    } else {
                        enc_q2_preq(e, ps, xq_buf, sx_buf, ly.qkv_proj, qkv_buf, M);
                        enc_q35_attn(e, ps, hdr, ly, qkv_buf, attn_out, M, pos, max_seq, attn_qrot, attn_part);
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
                if (ly.is_linear) {
                    enc_fwht(e, ps, norm_buf, ly.gdn_signs, rot_buf, gs_buf, M, D, hdr.had_block, 0u);
                    enc_q2_pair(e, ps, rot_buf, gs_buf, xq_buf, sx_buf, ly.in_qkv, qkv_buf, ly.in_z, z_buf, M, prefill_fp16);
                    do_ab(e, ly, M);
                    do_conv_rec(e, ly, M, snap_mode, saved_snaps);
                    enc_fwht(e, ps, attn_out, ly.out_signs, rot_buf, gs_buf, M, vd, hdr.had_block, 0u);
                    enc_q2(e, ps, rot_buf, gs_buf, xq_buf, sx_buf, ly.out_proj, proj_out, M, prefill_fp16);
                } else {
                    enc_fwht(e, ps, norm_buf, ly.qkv_signs, rot_buf, gs_buf, M, D, hdr.had_block, 0u);
                    enc_q2(e, ps, rot_buf, gs_buf, xq_buf, sx_buf, ly.qkv_proj, qkv_buf, M, prefill_fp16);
                    enc_q35_attn(e, ps, hdr, ly, qkv_buf, attn_out, M, pos, max_seq, attn_qrot, attn_part);
                    enc_fwht(e, ps, attn_out, ly.o_signs, rot_buf, gs_buf, M, hdr.nh * hdr.hd, hdr.had_block, 0u);
                    enc_q2(e, ps, rot_buf, gs_buf, xq_buf, sx_buf, ly.o_proj, proj_out, M, prefill_fp16);
                }
                enc_norm(e, ps, x_buf, proj_out, ly.post_norm, norm_buf, M, D, hdr.eps);
                enc_fwht(e, ps, norm_buf, ly.gu_signs, rot_buf, gs_buf, M, D, hdr.had_block, 0u);
                enc_q2(e, ps, rot_buf, gs_buf, xq_buf, sx_buf, ly.gu_proj, gu_buf, M, prefill_fp16);
                {
                    Q35FwhtParams fp{M, Dff, hdr.had_block, 0u, inv_sqrt_had, 0, 0, 0};
                    [e setComputePipelineState:ps.swiglu_fwht];
                    [e setBuffer:gu_buf offset:0 atIndex:0]; [e setBuffer:ly.down_signs offset:0 atIndex:1];
                    [e setBuffer:rot_buf offset:0 atIndex:2]; [e setBuffer:gs_buf offset:0 atIndex:3];
                    [e setBytes:&fp length:sizeof(fp) atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(Dff / hdr.had_block, M, 1) threadsPerThreadgroup:MTLSizeMake(hdr.had_block >> 2, 1, 1)];
                }
                enc_q2(e, ps, rot_buf, gs_buf, xq_buf, sx_buf, ly.down_proj, proj_out, M, prefill_fp16);
            }
        };

        auto enc_lm_arg_mt = [&](id<MTLComputeCommandEncoder> e, uint32_t M) {
            enc_fwht(e, ps, norm_buf, lm_signs, rot_buf, gs_buf, M, D, hdr.had_block, 0u);
            uint32_t vp[2] = {V, D};
            const uint32_t rpt = (M == 2u) ? 16u : 8u;
            const uint32_t ntgs = (V + rpt - 1u) / rpt;
            if (lm_h.b243) {
                id<MTLComputePipelineState> lmp = (M == 2u) ? ps.lm_arg_b243_m2 : (M == 3u) ? ps.lm_arg_b243_m3 : ps.lm_arg_b243_m4;
                [e setComputePipelineState:lmp];
                [e setBuffer:rot_buf offset:0 atIndex:0]; [e setBuffer:lm_h.wa offset:0 atIndex:1];
                [e setBuffer:lm_h.wb offset:0 atIndex:2]; [e setBuffer:lm_h.s offset:0 atIndex:3];
                [e setBuffer:tg_v offset:0 atIndex:4]; [e setBuffer:tg_i offset:0 atIndex:5];
                [e setBuffer:gs_buf offset:0 atIndex:6]; [e setBytes:vp length:sizeof(vp) atIndex:7];
                [e setBuffer:g_b243_lut offset:0 atIndex:8];
            } else {
                id<MTLComputePipelineState> lmp = (M == 2u) ? ps.lm2 : (M == 3u) ? ps.lm3 : ps.lm4;
                [e setComputePipelineState:lmp];
                [e setBuffer:rot_buf offset:0 atIndex:0]; [e setBuffer:lm_h.w offset:0 atIndex:1];
                [e setBuffer:lm_h.s offset:0 atIndex:2]; [e setBuffer:tg_v offset:0 atIndex:3];
                [e setBuffer:tg_i offset:0 atIndex:4]; [e setBuffer:gs_buf offset:0 atIndex:5];
                [e setBytes:vp length:sizeof(vp) atIndex:6];
            }
            [e dispatchThreadgroups:MTLSizeMake(ntgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(rpt * 8u, 1, 1)];
            [e setComputePipelineState:ps.arg_red_mt];
            [e setBuffer:tg_v offset:0 atIndex:0]; [e setBuffer:tg_i offset:0 atIndex:1];
            [e setBuffer:out_tok offset:0 atIndex:2]; [e setBytes:&ntgs length:sizeof(ntgs) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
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
            auto prof_q2 = [&](const std::string& nm, id<MTLBuffer> x, id<MTLBuffer> gs,
                               id<MTLBuffer> xq, id<MTLBuffer> sx, const Q2Proj& pr,
                               id<MTLBuffer> y, uint32_t M_p) {
                const uint32_t ng = pr.K >> 7;
                const uint64_t wb = wbytes(pr);
                const uint64_t fl = 2ull * uint64_t(M_p) * pr.N * pr.K;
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
                                uint32_t k = 0;
                                for (uint32_t sl = 0; sl < n_gdn_slots && k < 4u; ++sl) if (sl != ly.cur_slot) so[k++] = sl;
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
                            const uint64_t b1 = uint64_t(ly.in_qkv.w.length) + uint64_t(ly.in_qkv.s.length);
                            const uint64_t b2 = uint64_t(ly.in_z.w.length) + uint64_t(ly.in_z.s.length);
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
                            uint32_t k = 0;
                            for (uint32_t sl = 0; sl < n_gdn_slots && k < 4u; ++sl) if (sl != ly.cur_slot) so[k++] = sl;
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
                    uint32_t ep[4] = {1u, D, V, 0};
                    prof.op("embed", uint64_t(D) * 2u + uint64_t(D / 16u) * 4u, 0u, [&](id<MTLComputeCommandEncoder> e) {
                        [e setComputePipelineState:ps.embed];
                        [e setBuffer:tok_buf offset:0 atIndex:0]; [e setBuffer:emb.w offset:0 atIndex:1];
                        [e setBuffer:emb.s offset:0 atIndex:2]; [e setBuffer:x_buf offset:0 atIndex:3];
                        [e setBytes:ep length:sizeof(ep) atIndex:4];
                        [e dispatchThreadgroups:MTLSizeMake(((D / 16u) + 127u) / 128u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    });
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
                    uint32_t vp[2] = {V, D};
                    prof.op("lm_head.gemv_argmax", uint64_t(lm_h.w.length) + uint64_t(lm_h.s.length),
                        2ull * uint64_t(V) * D, [&](id<MTLComputeCommandEncoder> e) {
                        [e setComputePipelineState:ps.lm_arg];
                        [e setBuffer:rot_buf offset:0 atIndex:0]; [e setBuffer:lm_h.w offset:0 atIndex:1];
                        [e setBuffer:lm_h.s offset:0 atIndex:2]; [e setBuffer:tg_v offset:0 atIndex:3];
                        [e setBuffer:tg_i offset:0 atIndex:4]; [e setBuffer:gs_buf offset:0 atIndex:5];
                        [e setBytes:vp length:sizeof(vp) atIndex:6];
                        [e dispatchThreadgroups:MTLSizeMake(lm_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    });
                    prof.op("argmax_reduce", uint64_t(lm_tgs) * 8u, 0u, [&](id<MTLComputeCommandEncoder> e) {
                        [e setComputePipelineState:ps.arg_red];
                        [e setBuffer:tg_v offset:0 atIndex:0]; [e setBuffer:tg_i offset:0 atIndex:1];
                        [e setBuffer:out_tok offset:0 atIndex:2]; [e setBytes:&lm_tgs length:sizeof(lm_tgs) atIndex:3];
                        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    });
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
                    uint32_t ep[4] = {M_p, D, V, 0};
                    prof.op("embed", uint64_t(M_p) * D * 2u + uint64_t(M_p) * (D / 16u) * 4u, 0u, [&](id<MTLComputeCommandEncoder> e) {
                        [e setComputePipelineState:ps.embed];
                        [e setBuffer:tok_buf offset:0 atIndex:0]; [e setBuffer:emb.w offset:0 atIndex:1];
                        [e setBuffer:emb.s offset:0 atIndex:2]; [e setBuffer:x_buf offset:0 atIndex:3];
                        [e setBytes:ep length:sizeof(ep) atIndex:4];
                        [e dispatchThreadgroups:MTLSizeMake(((D / 16u) + 127u) / 128u, M_p, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    });
                    prof_fwht("FWHT.embed", x_buf, emb_signs, x_buf, gs_buf, M_p, D, hdr.had_block, 1u);
                    prof_layers(M_p, profile_pos, 1u);
                    prof.op("Norm.final", uint64_t(M_p) * D * 2u * 3u, 0u, [&](id<MTLComputeCommandEncoder> e) {
                        enc_norm(e, ps, x_buf, proj_out, final_norm, norm_buf, M_p, D, hdr.eps);
                    });
                    prof_fwht("FWHT.lm_head", norm_buf, lm_signs, rot_buf, gs_buf, M_p, D, hdr.had_block, 0u);
                    uint32_t vp[2] = {V, D};
                    id<MTLComputePipelineState> lmp = (M_p == 2u) ? ps.lm2 : (M_p == 3u) ? ps.lm3 : ps.lm4;
                    const uint32_t rpt = (M_p == 2u) ? 16u : 8u;
                    const uint32_t ntgs = (V + rpt - 1u) / rpt;
                    prof.op("lm_head.mt_m" + std::to_string(M_p), uint64_t(lm_h.w.length) + uint64_t(lm_h.s.length),
                        2ull * M_p * V * D, [&](id<MTLComputeCommandEncoder> e) {
                        [e setComputePipelineState:lmp];
                        [e setBuffer:rot_buf offset:0 atIndex:0]; [e setBuffer:lm_h.w offset:0 atIndex:1];
                        [e setBuffer:lm_h.s offset:0 atIndex:2]; [e setBuffer:tg_v offset:0 atIndex:3];
                        [e setBuffer:tg_i offset:0 atIndex:4]; [e setBuffer:gs_buf offset:0 atIndex:5];
                        [e setBytes:vp length:sizeof(vp) atIndex:6];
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
                        uint32_t ep[4] = {clen, D, V, 0};
                        prof.op("embed", uint64_t(clen) * D * 2u + uint64_t(clen) * (D / 16u) * 4u, 0u,
                            [&](id<MTLComputeCommandEncoder> e) {
                            [e setComputePipelineState:ps.embed];
                            [e setBuffer:tok_buf offset:NSUInteger(c0) * 4u atIndex:0];
                            [e setBuffer:emb.w offset:0 atIndex:1]; [e setBuffer:emb.s offset:0 atIndex:2];
                            [e setBuffer:x_buf offset:0 atIndex:3]; [e setBytes:ep length:sizeof(ep) atIndex:4];
                            [e dispatchThreadgroups:MTLSizeMake(((D / 16u) + 127u) / 128u, clen, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        });
                        prof_fwht("FWHT.embed", x_buf, emb_signs, x_buf, gs_buf, clen, D, hdr.had_block, 1u);
                        prof_layers(clen, c0, 0u);
                        std::fprintf(stderr, "PROF_CHUNK idx=%u c0=%u clen=%u sum_kernel_ms=%.3f\n",
                                     c0 / C, c0, clen, prof.total_ms - chunk_sum_before);
                    }
                } else {
                    uint32_t ep[4] = {M_p, D, V, 0};
                    prof.op("embed", uint64_t(M_p) * D * 2u + uint64_t(M_p) * (D / 16u) * 4u, 0u, [&](id<MTLComputeCommandEncoder> e) {
                        [e setComputePipelineState:ps.embed];
                        [e setBuffer:tok_buf offset:0 atIndex:0]; [e setBuffer:emb.w offset:0 atIndex:1];
                        [e setBuffer:emb.s offset:0 atIndex:2]; [e setBuffer:x_buf offset:0 atIndex:3];
                        [e setBytes:ep length:sizeof(ep) atIndex:4];
                        [e dispatchThreadgroups:MTLSizeMake(((D / 16u) + 127u) / 128u, M_p, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    });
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
                uint32_t vp[2] = {V, D};
                prof.op("Tail.lm_head.gemv_argmax", uint64_t(lm_h.w.length) + uint64_t(lm_h.s.length),
                    2ull * uint64_t(V) * D, [&](id<MTLComputeCommandEncoder> e) {
                    [e setComputePipelineState:ps.lm_arg];
                    [e setBuffer:rot_buf offset:0 atIndex:0]; [e setBuffer:lm_h.w offset:0 atIndex:1];
                    [e setBuffer:lm_h.s offset:0 atIndex:2]; [e setBuffer:tg_v offset:0 atIndex:3];
                    [e setBuffer:tg_i offset:0 atIndex:4]; [e setBuffer:gs_buf offset:0 atIndex:5];
                    [e setBytes:vp length:sizeof(vp) atIndex:6];
                    [e dispatchThreadgroups:MTLSizeMake(lm_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                });
                prof.op("Tail.argmax_reduce", uint64_t(lm_tgs) * 8u, 0u, [&](id<MTLComputeCommandEncoder> e) {
                    [e setComputePipelineState:ps.arg_red];
                    [e setBuffer:tg_v offset:0 atIndex:0]; [e setBuffer:tg_i offset:0 atIndex:1];
                    [e setBuffer:out_tok offset:0 atIndex:2]; [e setBytes:&lm_tgs length:sizeof(lm_tgs) atIndex:3];
                    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                });
                char lbl[160];
                std::snprintf(lbl, sizeof(lbl), "prefill M=%u chunk=%d ref_single_cb=%.3fms kernel_sum=%.3fms gap=%.3fms",
                              M_p, chunk_enabled_for(M_p) ? prefill_chunk : 0, ref_ms, prof.total_ms, ref_ms - prof.total_ms);
                prof.print(lbl);
                return 0;
            }
            throw std::runtime_error("Unknown --profile-kernels mode: " + profile_kernels + " (use decode|verify|prefill)");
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
            struct LayerSnap { id<MTLBuffer> k = nil, v = nil, conv = nil, ssm = nil; };
            std::vector<LayerSnap> snaps(hdr.num_layers);
            const std::size_t conv_slot_bytes = std::size_t(3u) * conv_dim * 2u;
            const std::size_t ssm_slot_bytes  = std::size_t(hdr.nv) * hdr.dv * hdr.dk * 4u;
            const std::size_t kv_slot_bytes   = std::size_t(max_seq) * hdr.nkv * hdr.hd * 2u;
            for (uint32_t i = 0; i < hdr.num_layers; ++i) {
                auto& sn = snaps[i];
                if (layers[i].is_linear) { sn.conv = mk(conv_slot_bytes); sn.ssm = mk(ssm_slot_bytes); }
                else { sn.k = mk(kv_slot_bytes); sn.v = mk(kv_slot_bytes); }
            }
            std::vector<uint32_t> snap_prompt;
            bool snap_valid = false;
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

            auto handle_http = [&](int cfd, const HttpRequest& req) {
                std::string path = req.path;
                const std::size_t qpos = path.find('?');
                if (qpos != std::string::npos) path = path.substr(0, qpos);

                if (path == "/health" && req.method == "GET") {
                    send_json(cfd, 200, "{\"status\":\"ok\",\"model\":\"" + model_id + "\"}");
                    return;
                }
                if (path == "/v1/models" && req.method == "GET") {
                    const long long created = static_cast<long long>(std::time(nullptr));
                    std::ostringstream body;
                    body << "{\"object\":\"list\",\"data\":[{\"id\":\"" << model_id
                         << "\",\"object\":\"model\",\"created\":" << created
                         << ",\"owned_by\":\"ternary-metal-engine\"}]}";
                    send_json(cfd, 200, body.str());
                    return;
                }
                if (path.rfind("/v1/models/", 0) == 0) {
                    if (req.method != "GET") {
                        send_json(cfd, 405, json_error("method not allowed; use GET"));
                        return;
                    }
                    const std::string id = path.substr(std::string("/v1/models/").size());
                    if (id != model_id) {
                        send_json(cfd, 404, json_error("model not found: " + id));
                        return;
                    }
                    const long long created = static_cast<long long>(std::time(nullptr));
                    send_json(cfd, 200, "{\"id\":\"" + model_id + "\",\"object\":\"model\",\"created\":" +
                                        std::to_string(created) + ",\"owned_by\":\"ternary-metal-engine\"}");
                    return;
                }
                if (path == "/v1/chat/completions") {
                    if (req.method != "POST") {
                        send_json(cfd, 405, json_error("method not allowed; use POST"));
                        return;
                    }
                    const JVal root = JsonParser(req.body).parse();

                    std::vector<uint32_t> prompt_ids;
                    const JVal* pids = root.get("prompt_ids");
                    if (pids && pids->type == JVal::ARR) {
                        prompt_ids = json_ids_array(*pids);
                    } else if (const JVal* msgs = root.get("messages"); msgs && msgs->type == JVal::ARR) {
                        for (const auto& m : msgs->arr) {
                            if (m.type != JVal::OBJ) continue;
                            const JVal* c = m.get("content");
                            if (!c) continue;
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
                            if (!prompt_ids.empty()) prompt_ids.push_back(999u);
                            for (unsigned char ch : text) prompt_ids.push_back(1000u + uint32_t(ch));
                        }
                    } else if (const JVal* pr = root.get("prompt"); pr && pr->type == JVal::STR) {
                        for (unsigned char ch : pr->str) prompt_ids.push_back(1000u + uint32_t(ch));
                    }
                    if (prompt_ids.empty()) {
                        send_json(cfd, 400, json_error("empty prompt: provide prompt_ids or messages"));
                        return;
                    }
                    const uint32_t P = uint32_t(prompt_ids.size());
                    if (P > max_seq) {
                        send_json(cfd, 400, json_error("prompt length exceeds max_seq"));
                        return;
                    }
                    for (uint32_t id : prompt_ids) {
                        if (id >= V) {
                            send_json(cfd, 400, json_error("prompt token id out of range (must be < vocab " +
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
                        send_json(cfd, 400, json_error("non-finite sampling parameter"));
                        return;
                    }
                    int max_tokens = max_new;
                    if (const JVal* mt = root.get("max_tokens"); mt) {
                        if (mt->type == JVal::NUM) {
                            if (!std::isfinite(mt->num)) {
                                send_json(cfd, 400, json_error("non-finite max_tokens"));
                                return;
                            }
                            const double clamped = std::clamp(std::floor(mt->num), 1.0, 1000000.0);
                            max_tokens = int(clamped);
                        } else if (mt->type != JVal::NUL) {
                            send_json(cfd, 400, json_error("max_tokens must be a number"));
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
                            send_json(cfd, 400, json_error("invalid stop: expected string or array of strings (max 32, 64 chars)"));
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

                    // Prefix decision: reuse only if the new prompt strictly extends the snapshot.
                    uint32_t reuse_len = 0;
                    if (snap_valid && P > uint32_t(snap_prompt.size())) {
                        bool match = true;
                        for (std::size_t i = 0; i < snap_prompt.size(); ++i)
                            if (prompt_ids[i] != snap_prompt[i]) { match = false; break; }
                        if (match) reuse_len = uint32_t(snap_prompt.size());
                    }
                    const uint32_t suffix_len = P - reuse_len;
                    const bool prefix_reused = (reuse_len > 0);

                    double ttft_ms = 0.0;
                    if (prefix_reused) restore_snapshot(reuse_len);
                    else reset_gdn_state();
                    for (auto& ly : layers) if (ly.is_linear) ly.cur_slot = 0u;
                    std::memcpy(tok_buf.contents, prompt_ids.data() + reuse_len, std::size_t(suffix_len) * 4u);
                    run_target_all(suffix_len, reuse_len, 0u, false, ttft_ms);
                    uint32_t cur = static_cast<const uint32_t*>(out_tok.contents)[0];
                    // Snapshot prompt state at position P BEFORE decode mutates state.
                    save_snapshot(prompt_ids);

                    const uint64_t cid = ++req_counter;
                    const std::string cmpl_id = "chatcmpl-" + std::to_string(cid);
                    const long long created = static_cast<long long>(std::time(nullptr));
                    const char* reused_str = prefix_reused ? "1" : "0";

                    bool send_failed = false;
                    auto send_or_fail = [&](const std::string& s) -> bool {
                        if (send_failed) return false;
                        if (!send_all(cfd, s.data(), s.size())) { send_failed = true; return false; }
                        return true;
                    };
                    std::vector<uint32_t> gen;
                    gen.reserve(std::size_t(max_tokens));
                    auto emit = [&](uint32_t tk) -> bool {
                        gen.push_back(tk);
                        if (!stream) return true;
                        const std::string ev = "data: {\"id\":\"" + cmpl_id +
                            "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
                            ",\"model\":\"" + model_id +
                            "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" +
                            std::to_string(tk) + "\"},\"finish_reason\":null}],\"token_id\":" +
                            std::to_string(tk) + "}\n\n";
                        return send_or_fail(ev);
                    };
                    const char* finish_reason = "stop";
                    bool stopped = false;   // stop sequence / EOS / disconnect
                    uint32_t pos = P;

                    // T25 (b): pipelined decode. Each step is enqueue_decode_m1 (the exact
                    // same M=1 argmax command graph as run_step(1u, pos, false)); CBs are
                    // ordered on queue q, so the token-ring dependency (step s writes
                    // ring[s], step s+1 reads ring[s] as its input token) resolves on GPU.
                    // The host issues up to serve_async_depth steps ahead and only waits
                    // for the oldest CB when it must consume/log/emit that token, so SSE
                    // header/role/content formatting + socket writes overlap GPU decode.
                    const bool prefill_stop = (stop_match(cur) || cur == hdr.eos_token_id);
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
                    if (stream) {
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
                    }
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
                        if (stop_match(tk) || tk == hdr.eos_token_id) { stopped = true; break; }
                        if (!emit(tk)) { stopped = true; break; }
                    }
                    // Join every in-flight decode CB before returning: work buffers and
                    // GDN/KV state are reused by the next (serialized) request.
                    for (; serve_head < serve_inflight.size(); ++serve_head)
                        [serve_inflight[serve_head].cb waitUntilCompleted];
                    if (send_failed) finish_reason = "stop";
                    else if (!stopped && int(gen.size()) >= max_tokens) finish_reason = "length";
                    const char* reason_str = finish_reason;
                    if (stream) {
                        if (!send_failed) {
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
                                    ",\"total_tokens\":" + std::to_string(std::size_t(P) + gen.size()) + "}}\n\n";
                                send_or_fail(usage);
                            }
                            send_or_fail("data: [DONE]\n\n");
                        }
                    } else {
                        std::ostringstream body;
                        body << "{\"id\":\"" << cmpl_id << "\",\"object\":\"chat.completion\",\"created\":"
                             << created << ",\"model\":\"" << model_id
                             << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"";
                        for (std::size_t i = 0; i < gen.size(); ++i) body << (i ? "," : "") << gen[i];
                        body << "\"},\"finish_reason\":\"" << reason_str << "\"}],\"usage\":{\"prompt_tokens\":" << P
                             << ",\"completion_tokens\":" << gen.size()
                             << ",\"total_tokens\":" << (P + gen.size())
                             << "},\"prefix_reused\":" << (prefix_reused ? "true" : "false")
                             << ",\"token_ids\":[";
                        for (std::size_t i = 0; i < gen.size(); ++i) body << (i ? "," : "") << gen[i];
                        body << "]}";
                        send_json(cfd, 200, body.str(), std::string("X-Prefix-Reused: ") + reused_str + "\r\n");
                    }
                    std::fprintf(stderr, "[serve] req#%llu prompt=%u reuse=%u suffix=%u max_tokens=%d stream=%d gen=%zu ttft=%.1fms finish=%s client_disconnected=%d stop_seqs=%zu sampling=greedy\n",
                                 (unsigned long long)cid, P, reuse_len, suffix_len, max_tokens, stream ? 1 : 0, gen.size(), ttft_ms,
                                 reason_str, send_failed ? 1 : 0, stop_strings.size());
                    std::fflush(stderr);
                    return;
                }
                send_json(cfd, 404, json_error("unknown endpoint: " + path));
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
            std::fprintf(stderr, "[serve] listening on http://%s:%d (loopback-only) | model=%s | max_seq=%u | body_cap=%zuMiB | decode=base%s | OpenAI-compatible greedy SSE\n",
                         bind_addr.c_str(), serve_port, model_id.c_str(), max_seq,
                         kMaxBodyBytes >> 20, mtp.loaded ? " (--mtp loaded; server uses base run_step path)" : "");
            std::fflush(stderr);

            for (;;) {
                sockaddr_in ca{};
                socklen_t cl = sizeof(ca);
                const int cfd = ::accept(srv, reinterpret_cast<sockaddr*>(&ca), &cl);
                if (cfd < 0) { if (errno == EINTR) continue; break; }
                const timeval rtv{120, 0};
                const timeval stv{30, 0};
                ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &rtv, sizeof(rtv));
                ::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &stv, sizeof(stv));
#ifdef SO_NOSIGPIPE
                const int nsp = 1;
                ::setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &nsp, sizeof(nsp));
#endif
                try {
                    HttpRequest req;
                    const int rs = read_http_request(cfd, req);
                    if (rs == HR_OK) {
                        handle_http(cfd, req);
                    } else if (rs == HR_TOO_LARGE) {
                        send_json(cfd, 413, json_error("request body too large: Content-Length exceeds " +
                                                       std::to_string(kMaxBodyBytes >> 20) + " MiB cap"));
                    } else if (rs == HR_UNSUPPORTED) {
                        send_json(cfd, 501, json_error("Transfer-Encoding (including chunked) is not supported; send a Content-Length body"));
                    } else if (rs == HR_HEADERS_TOO_LARGE) {
                        send_json(cfd, 431, json_error("request headers too large or too many"));
                    } else if (rs == HR_BAD_REQUEST) {
                        send_json(cfd, 400, json_error("malformed HTTP request (bad request line or Content-Length)"));
                    }
                } catch (const std::exception& ex) {
                    send_json(cfd, 400, json_error(ex.what()));
                }
                ::close(cfd);
            }
            wait_snap();
            ::close(srv);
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
                const uint32_t cur_k = adaptive_k ? ((mtp.seed_margin >= adapt_thresh) ? 2u : 1u) : draft_k;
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
