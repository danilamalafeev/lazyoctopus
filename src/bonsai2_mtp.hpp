#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <exception>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <fcntl.h>
#include <unistd.h>

struct Q4Proj {
    uint32_t N = 0, K = 0;
    id<MTLBuffer> w = nil, s = nil, b = nil;
};

#pragma pack(push, 1)
struct Bm2Header {
    char magic[8];
    uint32_t version, D, dff, nh, nkv, hd;
};
#pragma pack(pop)
static_assert(sizeof(Bm2Header) == 32, "Bm2Header must be 32 bytes");

struct MtpHead {
    bool loaded = false;
    uint32_t D = 0, dff = 0, nh = 0, nkv = 0, hd = 0, max_seq = 0;
    id<MTLBuffer> enorm = nil, hnorm = nil, shared_norm = nil;
    id<MTLBuffer> attn_norm = nil, post_norm = nil, q_norm = nil, k_norm = nil;
    Q4Proj eh_proj, qkv_proj, o_proj, gu_proj, down_proj;
    id<MTLBuffer> k_cache = nil, v_cache = nil;
    // Scratch buffers (allocated for max_m)
    id<MTLBuffer> tok_buf = nil, emb_buf = nil, h_in_buf = nil, cat_buf = nil;
    id<MTLBuffer> x_buf = nil, norm_buf = nil, qkv_buf = nil, attn_buf = nil;
    id<MTLBuffer> proj_buf = nil, gu_buf = nil, act_buf = nil, out_buf = nil;
    id<MTLBuffer> seed_hidden = nil; // [1, D] FP16
    uint32_t seed_token = 0, mtp_pos = 0, round_appended = 0;
    float seed_margin = 0.0f;
    bool has_seed = false;
};

static inline id<MTLBuffer> bm2_read_buf(id<MTLDevice> dev, std::ifstream& ifs, std::size_t nbytes) {
    id<MTLBuffer> b = [dev newBufferWithLength:std::max<std::size_t>(16, nbytes) options:MTLResourceStorageModeShared];
    ifs.read(static_cast<char*>(b.contents), nbytes);
    if (!ifs) throw std::runtime_error("Truncated .bm2 read");
    return b;
}

struct Bm2CopyJob { void* dst; std::size_t len; off_t off; };
static inline id<MTLBuffer> bm2_read_queued(id<MTLDevice> dev, std::ifstream& ifs,
                                            std::size_t nbytes, int fd,
                                            std::vector<Bm2CopyJob>& jobs) {
    if (fd < 0) return bm2_read_buf(dev, ifs, nbytes);
    const std::streamoff off = ifs.tellg();
    if (off < 0) throw std::runtime_error("Truncated .bm2 read");
    id<MTLBuffer> b = [dev newBufferWithLength:std::max<std::size_t>(16, nbytes) options:MTLResourceStorageModeShared];
    jobs.push_back(Bm2CopyJob{b.contents, nbytes, static_cast<off_t>(off)});
    ifs.seekg(static_cast<std::streamoff>(nbytes), std::ios::cur);
    if (!ifs) throw std::runtime_error("Truncated .bm2 read");
    return b;
}

static inline Q4Proj bm2_read_q4(id<MTLDevice> dev, std::ifstream& ifs, int fd,
                                 std::vector<Bm2CopyJob>& jobs) {
    Q4Proj p;
    ifs.read(reinterpret_cast<char*>(&p.N), 4);
    ifs.read(reinterpret_cast<char*>(&p.K), 4);
    if (!ifs || (p.K & 31u) != 0u) throw std::runtime_error("Invalid Q4Proj header in .bm2");
    p.w = bm2_read_queued(dev, ifs, std::size_t(p.N) * (p.K / 8) * 4, fd, jobs);
    p.s = bm2_read_queued(dev, ifs, std::size_t(p.N) * (p.K / 32) * 2, fd, jobs);
    p.b = bm2_read_queued(dev, ifs, std::size_t(p.N) * (p.K / 32) * 2, fd, jobs);
    return p;
}

static inline void bm2_run_copy_jobs(int fd, std::vector<Bm2CopyJob>& jobs) {
    if (jobs.empty()) return;
    if (fd < 0) { jobs.clear(); return; }
    unsigned hw = std::thread::hardware_concurrency();
    const unsigned nt = std::min<unsigned>(8u, std::max<unsigned>(1u, hw ? hw : 4u));
    std::atomic<std::size_t> next{0};
    std::vector<std::exception_ptr> errs(nt);
    auto run = [&](unsigned tid) {
        try {
            for (;;) {
                const std::size_t i = next.fetch_add(1u, std::memory_order_relaxed);
                if (i >= jobs.size()) break;
                const Bm2CopyJob& j = jobs[i];
                char* dst = static_cast<char*>(j.dst);
                std::size_t done = 0;
                while (done < j.len) {
                    const ssize_t r = pread(fd, dst + done, j.len - done, j.off + static_cast<off_t>(done));
                    if (r < 0 && errno == EINTR) continue;
                    if (r <= 0) throw std::runtime_error("Short pread while loading MTP weights");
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
    jobs.clear();
    for (auto& e : errs) if (e) std::rethrow_exception(e);
}

static inline MtpHead load_mtp_head(id<MTLDevice> dev, const std::string& path, uint32_t max_seq, uint32_t max_m) {
    const int load_fd = open(path.c_str(), O_RDONLY);
    std::vector<Bm2CopyJob> copy_jobs;
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) { if (load_fd >= 0) close(load_fd); throw std::runtime_error("Cannot open MTP file: " + path); }
    Bm2Header h{};
    ifs.read(reinterpret_cast<char*>(&h), sizeof(h));
    if (std::memcmp(h.magic, "BM2MTP01", 8) != 0) throw std::runtime_error("Bad .bm2 magic");
    MtpHead m;
    m.loaded = true; m.D = h.D; m.dff = h.dff; m.nh = h.nh; m.nkv = h.nkv; m.hd = h.hd; m.max_seq = max_seq;
    m.enorm = bm2_read_buf(dev, ifs, std::size_t(h.D) * 2);
    m.hnorm = bm2_read_buf(dev, ifs, std::size_t(h.D) * 2);
    m.shared_norm = bm2_read_buf(dev, ifs, std::size_t(h.D) * 2);
    m.attn_norm = bm2_read_buf(dev, ifs, std::size_t(h.D) * 2);
    m.post_norm = bm2_read_buf(dev, ifs, std::size_t(h.D) * 2);
    m.q_norm = bm2_read_buf(dev, ifs, std::size_t(h.hd) * 2);
    m.k_norm = bm2_read_buf(dev, ifs, std::size_t(h.hd) * 2);
    m.eh_proj = bm2_read_q4(dev, ifs, load_fd, copy_jobs);
    m.qkv_proj = bm2_read_q4(dev, ifs, load_fd, copy_jobs);
    m.o_proj = bm2_read_q4(dev, ifs, load_fd, copy_jobs);
    m.gu_proj = bm2_read_q4(dev, ifs, load_fd, copy_jobs);
    m.down_proj = bm2_read_q4(dev, ifs, load_fd, copy_jobs);

    bm2_run_copy_jobs(load_fd, copy_jobs);
    if (load_fd >= 0) close(load_fd);
    auto mk = [&](std::size_t n) { return [dev newBufferWithLength:std::max<std::size_t>(16, n) options:MTLResourceStorageModeShared]; };
    m.k_cache = mk(std::size_t(max_seq) * h.nkv * h.hd * 2);
    m.v_cache = mk(std::size_t(max_seq) * h.nkv * h.hd * 2);
    m.tok_buf = mk(std::size_t(max_m) * 4);
    m.emb_buf = mk(std::size_t(max_m) * h.D * 2);
    m.h_in_buf = mk(std::size_t(max_m) * h.D * 2);
    m.cat_buf = mk(std::size_t(max_m) * 2u * h.D * 2);
    m.x_buf = mk(std::size_t(max_m) * h.D * 2);
    m.norm_buf = mk(std::size_t(max_m) * h.D * 2);
    m.qkv_buf = mk(std::size_t(max_m) * (h.nh * 512u + 2u * h.nkv * 256u) * 2);
    m.attn_buf = mk(std::size_t(max_m) * h.nh * h.hd * 2);
    m.proj_buf = mk(std::size_t(max_m) * h.D * 2);
    m.gu_buf = mk(std::size_t(max_m) * 2u * h.dff * 2);
    m.act_buf = mk(std::size_t(max_m) * h.dff * 2);
    m.out_buf = mk(std::size_t(max_m) * h.D * 2);
    m.seed_hidden = mk(std::size_t(h.D) * 2);
    return m;
}

static inline void enc_q4(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> pso,
                          id<MTLComputePipelineState> pso_m2,
                          id<MTLBuffer> x, const Q4Proj& pr, id<MTLBuffer> y, uint32_t M) {
    const uint32_t pairs = M >> 1;
    if (pairs > 0u) {
        struct LP { uint32_t M, N, K, num_g; } lp{pairs * 2u, pr.N, pr.K, pr.K >> 5};
        [e setComputePipelineState:pso_m2];
        [e setBuffer:x offset:0 atIndex:0]; [e setBuffer:pr.w offset:0 atIndex:1];
        [e setBuffer:pr.s offset:0 atIndex:2]; [e setBuffer:pr.b offset:0 atIndex:3];
        [e setBuffer:y offset:0 atIndex:4]; [e setBytes:&lp length:sizeof(lp) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake((pr.N + 7u) / 8u, pairs, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
    if (M & 1u) {
        const uint32_t off = pairs * 2u;
        struct LP { uint32_t M, N, K, num_g; } lp{1u, pr.N, pr.K, pr.K >> 5};
        [e setComputePipelineState:pso];
        [e setBuffer:x offset:NSUInteger(off) * pr.K * 2 atIndex:0]; [e setBuffer:pr.w offset:0 atIndex:1];
        [e setBuffer:pr.s offset:0 atIndex:2]; [e setBuffer:pr.b offset:0 atIndex:3];
        [e setBuffer:y offset:NSUInteger(off) * pr.N * 2 atIndex:4]; [e setBytes:&lp length:sizeof(lp) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake((pr.N + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
}


// W7-T3: multi-row Q4 GEMV dispatch for the batched MTP draft head (rows M <= 8 in one
// weight pass using gemv_q4_g32_q35_m4 / _m8; M=1/2 keep the m1/m2 kernels unchanged).
static inline void enc_q4_mt(id<MTLComputeCommandEncoder> e,
                             id<MTLComputePipelineState> pso,
                             id<MTLComputePipelineState> pso_m2,
                             id<MTLComputePipelineState> pso_m4,
                             id<MTLComputePipelineState> pso_m8,
                             id<MTLBuffer> x, const Q4Proj& pr, id<MTLBuffer> y, uint32_t M) {
    struct LP { uint32_t M, N, K, num_g; };
    if (M == 0u) return;
    if (M == 1u) {
        LP lp{1u, pr.N, pr.K, pr.K >> 5};
        [e setComputePipelineState:pso];
        [e setBuffer:x offset:0 atIndex:0]; [e setBuffer:pr.w offset:0 atIndex:1];
        [e setBuffer:pr.s offset:0 atIndex:2]; [e setBuffer:pr.b offset:0 atIndex:3];
        [e setBuffer:y offset:0 atIndex:4]; [e setBytes:&lp length:sizeof(lp) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake((pr.N + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        return;
    }
    if (M == 2u) {
        LP lp{2u, pr.N, pr.K, pr.K >> 5};
        [e setComputePipelineState:pso_m2];
        [e setBuffer:x offset:0 atIndex:0]; [e setBuffer:pr.w offset:0 atIndex:1];
        [e setBuffer:pr.s offset:0 atIndex:2]; [e setBuffer:pr.b offset:0 atIndex:3];
        [e setBuffer:y offset:0 atIndex:4]; [e setBytes:&lp length:sizeof(lp) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake((pr.N + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        return;
    }
    LP lp{M, pr.N, pr.K, pr.K >> 5};
    [e setComputePipelineState:(M <= 4u) ? pso_m4 : pso_m8];
    [e setBuffer:x offset:0 atIndex:0]; [e setBuffer:pr.w offset:0 atIndex:1];
    [e setBuffer:pr.s offset:0 atIndex:2]; [e setBuffer:pr.b offset:0 atIndex:3];
    [e setBuffer:y offset:0 atIndex:4]; [e setBytes:&lp length:sizeof(lp) atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake((pr.N + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

// W7-T3: batched MTP draft forward. R rows (<=8) belong to different active slots; each
// row has its own MTP KV buffer (row_k/row_v) and draft position (row_pos) so attention
// is strictly per-slot (zero cross-slot KV sharing). Rows of one slot are ordered
// causally (row0 appended before row1's attention dispatch). Q4 projections run batched
// across all R rows in one weight pass.
template <typename EncFwht, typename EncNorm>
static inline void enc_mtp_forward_batched(
    id<MTLComputeCommandEncoder> e, MtpHead& m, uint32_t R,
    const id<MTLBuffer>* row_k, const id<MTLBuffer>* row_v, const uint32_t* row_pos,
    id<MTLComputePipelineState> p_embed, id<MTLComputePipelineState> p_cat2,
    id<MTLComputePipelineState> p_q4, id<MTLComputePipelineState> p_q4_m2,
    id<MTLComputePipelineState> p_q4_m4, id<MTLComputePipelineState> p_q4_m8,
    id<MTLComputePipelineState> p_attn, id<MTLComputePipelineState> p_swiglu,
    id<MTLComputePipelineState> p_fused_add_rms,
    id<MTLBuffer> emb_w, id<MTLBuffer> emb_s, id<MTLBuffer> emb_signs, uint32_t V,
    uint32_t had_block, uint32_t rotary_dim, float eps, float rope_theta,
    id<MTLBuffer> gs_scratch, EncFwht&& enc_fwht, EncNorm&& enc_norm,
    id<MTLComputePipelineState> p_attn_prep,
    id<MTLComputePipelineState> p_split_mh1,
    id<MTLComputePipelineState> p_split_red32,
    id<MTLBuffer> q_rot, id<MTLBuffer> part,
    id<MTLComputePipelineState> p_embed_b243,
    id<MTLBuffer> emb_wa, id<MTLBuffer> emb_wb) {
    const uint32_t M = R;
    uint32_t ep[4] = {M, m.D, V, 0};
    if (p_embed_b243 != nil) {
        [e setComputePipelineState:p_embed_b243];
        [e setBuffer:m.tok_buf offset:0 atIndex:0]; [e setBuffer:emb_wa offset:0 atIndex:1];
        [e setBuffer:emb_wb offset:0 atIndex:2]; [e setBuffer:emb_s offset:0 atIndex:3];
        [e setBuffer:m.emb_buf offset:0 atIndex:4];
        [e setBytes:ep length:sizeof(ep) atIndex:5];
    } else {
        [e setComputePipelineState:p_embed];
        [e setBuffer:m.tok_buf offset:0 atIndex:0]; [e setBuffer:emb_w offset:0 atIndex:1];
        [e setBuffer:emb_s offset:0 atIndex:2]; [e setBuffer:m.emb_buf offset:0 atIndex:3];
        [e setBytes:ep length:sizeof(ep) atIndex:4];
    }
    [e dispatchThreadgroups:MTLSizeMake(((m.D / 16u) + 127u) / 128u, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    enc_fwht(e, m.emb_buf, emb_signs, m.emb_buf, gs_scratch, M, m.D, had_block, 1u);

    struct NP { uint32_t M, D; float eps; uint32_t pad; } np{M, m.D, eps, 0};
    [e setComputePipelineState:p_cat2];
    [e setBuffer:m.emb_buf offset:0 atIndex:0]; [e setBuffer:m.enorm offset:0 atIndex:1];
    [e setBuffer:m.h_in_buf offset:0 atIndex:2]; [e setBuffer:m.hnorm offset:0 atIndex:3];
    [e setBuffer:m.cat_buf offset:0 atIndex:4]; [e setBytes:&np length:sizeof(np) atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake(M, 2, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    enc_q4_mt(e, p_q4, p_q4_m2, p_q4_m4, p_q4_m8, m.cat_buf, m.eh_proj, m.x_buf, M);
    enc_norm(e, m.x_buf, nil, m.attn_norm, m.norm_buf, M, m.D, eps);
    enc_q4_mt(e, p_q4, p_q4_m2, p_q4_m4, p_q4_m8, m.norm_buf, m.qkv_proj, m.qkv_buf, M);

    const uint32_t qkv_stride = m.nh * 512u + 2u * m.nkv * 256u;
    const uint32_t o_stride = m.nh * 256u;
    struct AP { uint32_t M, nh, nkv, hd, rotary_dim, pos, max_seq, pad; float eps, theta, scale, pad2; };
    const float attn_scale = 1.0f / std::sqrt(float(m.hd));
    const bool split_ok = (m.hd == 256u && m.nh == 6u * m.nkv && m.max_seq > 0u &&
                           p_attn_prep != nil && p_split_mh1 != nil && p_split_red32 != nil &&
                           q_rot != nil && part != nil);
    for (uint32_t r = 0u; r < R; ++r) {
        const uint32_t cur_pos = row_pos[r];
        if (split_ok && cur_pos >= 256u) {
            AP ap{1u, m.nh, m.nkv, m.hd, rotary_dim, cur_pos, m.max_seq, 0u, eps, rope_theta, attn_scale, 0.0f};
            [e setComputePipelineState:p_attn_prep];
            [e setBuffer:m.qkv_buf offset:NSUInteger(r) * qkv_stride * 2 atIndex:0];
            [e setBuffer:row_k[r] offset:0 atIndex:1]; [e setBuffer:row_v[r] offset:0 atIndex:2];
            [e setBuffer:q_rot offset:0 atIndex:3];
            [e setBuffer:m.q_norm offset:0 atIndex:4]; [e setBuffer:m.k_norm offset:0 atIndex:5];
            [e setBytes:&ap length:sizeof(ap) atIndex:6];
            [e dispatchThreadgroups:MTLSizeMake(m.nh, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            const uint32_t nsplits = 32u;
            [e setComputePipelineState:p_split_mh1];
            [e setBuffer:q_rot offset:0 atIndex:0];
            [e setBuffer:row_k[r] offset:0 atIndex:1]; [e setBuffer:row_v[r] offset:0 atIndex:2];
            [e setBuffer:part offset:0 atIndex:3];
            [e setBytes:&ap length:sizeof(ap) atIndex:4];
            [e setBytes:&nsplits length:sizeof(nsplits) atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake(m.nkv, nsplits, 1) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];
            [e setComputePipelineState:p_split_red32];
            [e setBuffer:part offset:0 atIndex:0];
            [e setBuffer:m.qkv_buf offset:NSUInteger(r) * qkv_stride * 2 atIndex:1];
            [e setBuffer:m.attn_buf offset:NSUInteger(r) * o_stride * 2 atIndex:2];
            const uint32_t nh = m.nh, mv = 1u, stride = qkv_stride;
            [e setBytes:&nh length:sizeof(nh) atIndex:3];
            [e setBytes:&mv length:sizeof(mv) atIndex:4];
            [e setBytes:&stride length:sizeof(stride) atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake(m.nh, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else {
            AP ap{1u, m.nh, m.nkv, m.hd, rotary_dim, cur_pos, m.max_seq, 0u, eps, rope_theta, attn_scale, 0.0f};
            [e setComputePipelineState:p_attn];
            [e setBuffer:m.qkv_buf offset:NSUInteger(r) * qkv_stride * 2 atIndex:0];
            [e setBuffer:row_k[r] offset:0 atIndex:1]; [e setBuffer:row_v[r] offset:0 atIndex:2];
            [e setBuffer:m.attn_buf offset:NSUInteger(r) * o_stride * 2 atIndex:3];
            [e setBuffer:m.q_norm offset:0 atIndex:4]; [e setBuffer:m.k_norm offset:0 atIndex:5];
            [e setBytes:&ap length:sizeof(ap) atIndex:6];
            [e dispatchThreadgroups:MTLSizeMake(m.nh, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }
    enc_q4_mt(e, p_q4, p_q4_m2, p_q4_m4, p_q4_m8, m.attn_buf, m.o_proj, m.proj_buf, M);
    enc_norm(e, m.x_buf, m.proj_buf, m.post_norm, m.norm_buf, M, m.D, eps);
    enc_q4_mt(e, p_q4, p_q4_m2, p_q4_m4, p_q4_m8, m.norm_buf, m.gu_proj, m.gu_buf, M);
    {
        uint32_t sp[2] = {M, m.dff};
        [e setComputePipelineState:p_swiglu];
        [e setBuffer:m.gu_buf offset:0 atIndex:0]; [e setBuffer:m.act_buf offset:0 atIndex:1];
        [e setBytes:sp length:sizeof(sp) atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake((m.dff + 15u) / 16u, M, 1) threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];
    }
    enc_q4_mt(e, p_q4, p_q4_m2, p_q4_m4, p_q4_m8, m.act_buf, m.down_proj, m.proj_buf, M);
    enc_norm(e, m.x_buf, m.proj_buf, m.shared_norm, m.out_buf, M, m.D, eps);
    (void)p_fused_add_rms;
}

template <typename EncFwht, typename EncNorm>
static inline void enc_mtp_forward(
    id<MTLComputeCommandEncoder> e, MtpHead& m,
    id<MTLComputePipelineState> p_embed, id<MTLComputePipelineState> p_cat2,
    id<MTLComputePipelineState> p_q4, id<MTLComputePipelineState> p_q4_m2,
    id<MTLComputePipelineState> p_attn, id<MTLComputePipelineState> p_swiglu,
    id<MTLComputePipelineState> p_kv_prolog, id<MTLComputePipelineState> p_fused_add_rms,
    id<MTLBuffer> emb_w, id<MTLBuffer> emb_s, id<MTLBuffer> emb_signs, uint32_t V,
    uint32_t had_block, uint32_t rotary_dim, float eps, float rope_theta,
    id<MTLBuffer> gs_scratch, uint32_t M, uint32_t start_pos,
    EncFwht&& enc_fwht, EncNorm&& enc_norm,
    id<MTLComputePipelineState> p_attn_prep = nil,
    id<MTLComputePipelineState> p_split_mh1 = nil,
    id<MTLComputePipelineState> p_split_red32 = nil,
    id<MTLBuffer> q_rot = nil, id<MTLBuffer> part = nil,
    id<MTLComputePipelineState> p_embed_b243 = nil,
    id<MTLBuffer> emb_wa = nil, id<MTLBuffer> emb_wb = nil
) {
    // 1. Target Hadamard embed_lookup for m.tok_buf[0..M-1] -> m.emb_buf
    uint32_t ep[4] = {M, m.D, V, 0};
    if (p_embed_b243 != nil) {
        [e setComputePipelineState:p_embed_b243];
        [e setBuffer:m.tok_buf offset:0 atIndex:0]; [e setBuffer:emb_wa offset:0 atIndex:1];
        [e setBuffer:emb_wb offset:0 atIndex:2]; [e setBuffer:emb_s offset:0 atIndex:3];
        [e setBuffer:m.emb_buf offset:0 atIndex:4];
        [e setBytes:ep length:sizeof(ep) atIndex:5];
    } else {
        [e setComputePipelineState:p_embed];
        [e setBuffer:m.tok_buf offset:0 atIndex:0]; [e setBuffer:emb_w offset:0 atIndex:1];
        [e setBuffer:emb_s offset:0 atIndex:2]; [e setBuffer:m.emb_buf offset:0 atIndex:3];
        [e setBytes:ep length:sizeof(ep) atIndex:4];
    }
    [e dispatchThreadgroups:MTLSizeMake(((m.D / 16u) + 127u) / 128u, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    enc_fwht(e, m.emb_buf, emb_signs, m.emb_buf, gs_scratch, M, m.D, had_block, 1u);

    // 2. concat([rmsnorm(emb, enorm), rmsnorm(h_in, hnorm)]) -> cat_buf [M, 2*D]
    struct NP { uint32_t M, D; float eps; uint32_t pad; } np{M, m.D, eps, 0};
    [e setComputePipelineState:p_cat2];
    [e setBuffer:m.emb_buf offset:0 atIndex:0]; [e setBuffer:m.enorm offset:0 atIndex:1];
    [e setBuffer:m.h_in_buf offset:0 atIndex:2]; [e setBuffer:m.hnorm offset:0 atIndex:3];
    [e setBuffer:m.cat_buf offset:0 atIndex:4]; [e setBytes:&np length:sizeof(np) atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake(M, 2, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    // 3. eh_proj -> m.x_buf, attn_norm -> m.norm_buf
    enc_q4(e, p_q4, p_q4_m2, m.cat_buf, m.eh_proj, m.x_buf, M);
    enc_norm(e, m.x_buf, nil, m.attn_norm, m.norm_buf, M, m.D, eps);

    // 4. Q4 QKV -> attention / KV cache -> Q4 O
    enc_q4(e, p_q4, p_q4_m2, m.norm_buf, m.qkv_proj, m.qkv_buf, M);
    const uint32_t qkv_stride = m.nh * 512u + 2u * m.nkv * 256u;
    const uint32_t o_stride = m.nh * 256u;
    struct AP { uint32_t M, nh, nkv, hd, rotary_dim, pos, max_seq, pad; float eps, theta, scale, pad2; };
    const float attn_scale = 1.0f / std::sqrt(float(m.hd));
    // H8a: for long-context MTP draft steps use the head-group Split-KV path (32 splits, 6
    // query heads/TG share K/V through L1) instead of the scalar qwen35_full_attn loop.
    // Draft-only math (FP32 reduction order differs from full_attn; greedy target verify keeps
    // exact output parity because every emitted token is confirmed by the target model).
    const bool split_ok = (m.hd == 256u && m.nh == 6u * m.nkv && m.max_seq > 0u &&
                           p_attn_prep != nil && p_split_mh1 != nil && p_split_red32 != nil &&
                           q_rot != nil && part != nil);
    auto enc_mtp_attn_one = [&](uint32_t i) {
        const uint32_t cur_pos = start_pos + i;
        if (split_ok && cur_pos >= 256u) {
            AP ap{1u, m.nh, m.nkv, m.hd, rotary_dim, cur_pos, m.max_seq, 0u, eps, rope_theta, attn_scale, 0.0f};
            [e setComputePipelineState:p_attn_prep];
            [e setBuffer:m.qkv_buf offset:NSUInteger(i) * qkv_stride * 2 atIndex:0];
            [e setBuffer:m.k_cache offset:0 atIndex:1]; [e setBuffer:m.v_cache offset:0 atIndex:2];
            [e setBuffer:q_rot offset:0 atIndex:3];
            [e setBuffer:m.q_norm offset:0 atIndex:4]; [e setBuffer:m.k_norm offset:0 atIndex:5];
            [e setBytes:&ap length:sizeof(ap) atIndex:6];
            [e dispatchThreadgroups:MTLSizeMake(m.nh, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            const uint32_t nsplits = 32u;
            [e setComputePipelineState:p_split_mh1];
            [e setBuffer:q_rot offset:0 atIndex:0];
            [e setBuffer:m.k_cache offset:0 atIndex:1]; [e setBuffer:m.v_cache offset:0 atIndex:2];
            [e setBuffer:part offset:0 atIndex:3];
            [e setBytes:&ap length:sizeof(ap) atIndex:4];
            [e setBytes:&nsplits length:sizeof(nsplits) atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake(m.nkv, nsplits, 1) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];
            [e setComputePipelineState:p_split_red32];
            [e setBuffer:part offset:0 atIndex:0];
            [e setBuffer:m.qkv_buf offset:NSUInteger(i) * qkv_stride * 2 atIndex:1];
            [e setBuffer:m.attn_buf offset:NSUInteger(i) * o_stride * 2 atIndex:2];
            const uint32_t nh = m.nh, mv = 1u, stride = qkv_stride;
            [e setBytes:&nh length:sizeof(nh) atIndex:3];
            [e setBytes:&mv length:sizeof(mv) atIndex:4];
            [e setBytes:&stride length:sizeof(stride) atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake(m.nh, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            return;
        }
        [e setComputePipelineState:p_attn];
        AP ap{1u, m.nh, m.nkv, m.hd, rotary_dim, cur_pos, m.max_seq, 0u, eps, rope_theta, attn_scale, 0.0f};
        [e setBuffer:m.qkv_buf offset:NSUInteger(i) * qkv_stride * 2 atIndex:0];
        [e setBuffer:m.k_cache offset:0 atIndex:1]; [e setBuffer:m.v_cache offset:0 atIndex:2];
        [e setBuffer:m.attn_buf offset:NSUInteger(i) * o_stride * 2 atIndex:3];
        [e setBuffer:m.q_norm offset:0 atIndex:4]; [e setBuffer:m.k_norm offset:0 atIndex:5];
        [e setBytes:&ap length:sizeof(ap) atIndex:6];
        [e dispatchThreadgroups:MTLSizeMake(m.nh, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    };
    if (M < 8u) {
        for (uint32_t i = 0; i < M; ++i) enc_mtp_attn_one(i);
        enc_q4(e, p_q4, p_q4_m2, m.attn_buf, m.o_proj, m.proj_buf, M);

        // 5. Fused residual + post_norm -> Q4 Gate+Up -> SwiGLU -> Q4 Down -> Fused residual + shared_head_norm
        enc_norm(e, m.x_buf, m.proj_buf, m.post_norm, m.norm_buf, M, m.D, eps);
        enc_q4(e, p_q4, p_q4_m2, m.norm_buf, m.gu_proj, m.gu_buf, M);
        uint32_t sp[2] = {M, m.dff};
        [e setComputePipelineState:p_swiglu];
        [e setBuffer:m.gu_buf offset:0 atIndex:0]; [e setBuffer:m.act_buf offset:0 atIndex:1];
        [e setBytes:sp length:sizeof(sp) atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake((m.dff + 15u) / 16u, M, 1) threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];
        enc_q4(e, p_q4, p_q4_m2, m.act_buf, m.down_proj, m.proj_buf, M);
        enc_norm(e, m.x_buf, m.proj_buf, m.shared_norm, m.out_buf, M, m.D, eps);
        return;
    }

    // Prefill path (M >= 8): only the last output row is consumed downstream (seed hidden /
    // lm_head row M-1); earlier rows' attention outputs are discarded, while their K/V cache
    // rows are still required by future draft steps. Write every K/V row with one bit-identical
    // prolog dispatch, compute attention outputs only for the tail row (tail pair when M is even,
    // preserving the original pair-GEMV arithmetic), and run the o_proj -> FFN chain on just
    // those rows. Bit-exact with the all-M path.
    {
        AP kp{M, m.nh, m.nkv, m.hd, rotary_dim, start_pos, m.max_seq, 0u, eps, rope_theta, attn_scale, 0.0f};
        [e setComputePipelineState:p_kv_prolog];
        [e setBuffer:m.qkv_buf offset:0 atIndex:0];
        [e setBuffer:m.k_cache offset:0 atIndex:1];
        [e setBuffer:m.v_cache offset:0 atIndex:2];
        [e setBuffer:m.k_norm offset:0 atIndex:3];
        [e setBytes:&kp length:sizeof(kp) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(m.nkv, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    const bool even_m = ((M & 1u) == 0u);
    const uint32_t t0 = even_m ? (M - 2u) : (M - 1u);
    const uint32_t tn = even_m ? 2u : 1u;
    for (uint32_t i = t0; i < M; ++i) enc_mtp_attn_one(i);
    auto enc_tail_gemv = [&](id<MTLBuffer> x, NSUInteger x_row, const Q4Proj& pr, id<MTLBuffer> y, NSUInteger y_row) {
        struct LP { uint32_t M, N, K, num_g; };
        if (even_m) {
            LP lp{2u, pr.N, pr.K, pr.K >> 5};
            [e setComputePipelineState:p_q4_m2];
            [e setBuffer:x offset:x_row * NSUInteger(pr.K) * 2 atIndex:0];
            [e setBuffer:pr.w offset:0 atIndex:1]; [e setBuffer:pr.s offset:0 atIndex:2]; [e setBuffer:pr.b offset:0 atIndex:3];
            [e setBuffer:y offset:y_row * NSUInteger(pr.N) * 2 atIndex:4];
            [e setBytes:&lp length:sizeof(lp) atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake((pr.N + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
            LP lp{1u, pr.N, pr.K, pr.K >> 5};
            [e setComputePipelineState:p_q4];
            [e setBuffer:x offset:x_row * NSUInteger(pr.K) * 2 atIndex:0];
            [e setBuffer:pr.w offset:0 atIndex:1]; [e setBuffer:pr.s offset:0 atIndex:2]; [e setBuffer:pr.b offset:0 atIndex:3];
            [e setBuffer:y offset:y_row * NSUInteger(pr.N) * 2 atIndex:4];
            [e setBytes:&lp length:sizeof(lp) atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake((pr.N + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
    };
    auto enc_tail_norm = [&](id<MTLBuffer> y, id<MTLBuffer> r, id<MTLBuffer> w, id<MTLBuffer> o) {
        struct NP { uint32_t M, D; float eps; uint32_t pad; } np{tn, m.D, eps, 0};
        [e setComputePipelineState:p_fused_add_rms];
        [e setBuffer:y offset:NSUInteger(t0) * m.D * 2 atIndex:0];
        [e setBuffer:r offset:NSUInteger(t0) * m.D * 2 atIndex:1];
        [e setBuffer:w offset:0 atIndex:2];
        [e setBuffer:o offset:NSUInteger(t0) * m.D * 2 atIndex:3];
        [e setBytes:&np length:sizeof(np) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(tn, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    };
    enc_tail_gemv(m.attn_buf, t0, m.o_proj, m.proj_buf, t0);
    enc_tail_norm(m.x_buf, m.proj_buf, m.post_norm, m.norm_buf);
    enc_tail_gemv(m.norm_buf, t0, m.gu_proj, m.gu_buf, t0);
    {
        uint32_t sp[2] = {tn, m.dff};
        [e setComputePipelineState:p_swiglu];
        [e setBuffer:m.gu_buf offset:NSUInteger(t0) * 2u * m.dff * 2 atIndex:0];
        [e setBuffer:m.act_buf offset:NSUInteger(t0) * m.dff * 2 atIndex:1];
        [e setBytes:sp length:sizeof(sp) atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake((m.dff + 15u) / 16u, tn, 1) threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];
    }
    enc_tail_gemv(m.act_buf, t0, m.down_proj, m.proj_buf, t0);
    enc_tail_norm(m.x_buf, m.proj_buf, m.shared_norm, m.out_buf);
}
