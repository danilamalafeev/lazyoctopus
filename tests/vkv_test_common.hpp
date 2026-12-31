#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "ternary/virtual_kv.hpp"

namespace vkv_test {

struct Q35AttnParams {
    uint32_t M, nh, nkv, hd, rotary_dim, pos, max_seq, pad;
    float eps, theta, scale, pad2;
};

struct Q35GdnParams {
    uint32_t M, nk, nv, dk, dv, conv_k;
    float eps;
    uint32_t pad;
};

struct MetalCtx {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> q = nil;
    id<MTLLibrary> lib = nil;
    id<MTLComputePipelineState> full_attn = nil, vkv_prep = nil, vkv_attn = nil;
    id<MTLComputePipelineState> vkv_split_s1 = nil, split_reduce32 = nil;
    id<MTLComputePipelineState> gdn_rec = nil, gdn_aff_init = nil, gdn_aff_accum = nil, gdn_aff_apply = nil;

    static id<MTLComputePipelineState> pso(id<MTLDevice> d, id<MTLLibrary> l, const char* nm) {
        NSError* err = nil;
        id<MTLFunction> fn = [l newFunctionWithName:[NSString stringWithUTF8String:nm]];
        if (!fn) throw std::runtime_error(std::string("Missing Metal kernel: ") + nm);
        id<MTLComputePipelineState> p = [d newComputePipelineStateWithFunction:fn error:&err];
        if (!p) throw std::runtime_error(std::string("PSO error for ") + nm);
        return p;
    }

    MetalCtx() {
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) throw std::runtime_error("No Metal device");
        q = [dev newCommandQueue];
        std::ifstream fs("shaders/qwen35_ops.metal");
        if (!fs) throw std::runtime_error("Cannot open shaders/qwen35_ops.metal");
        std::stringstream ss; ss << fs.rdbuf();
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion3_1;
        opts.mathMode = MTLMathModeFast;
        NSError* err = nil;
        lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:ss.str().c_str()] options:opts error:&err];
        if (!lib) throw std::runtime_error(err ? [[err localizedDescription] UTF8String] : "Metal compile error");
        full_attn      = pso(dev, lib, "qwen35_full_attn");
        vkv_prep       = pso(dev, lib, "qwen35_vkv_prep");
        vkv_attn       = pso(dev, lib, "qwen35_vkv_attn");
        vkv_split_s1   = pso(dev, lib, "qwen35_vkv_split_stage1");
        split_reduce32 = pso(dev, lib, "qwen35_split_kv_reduce_s32");
        gdn_rec        = pso(dev, lib, "gdn_recurrent_norm_q35");
        gdn_aff_init   = pso(dev, lib, "gdn_affine_init_q35");
        gdn_aff_accum  = pso(dev, lib, "gdn_affine_accum_q35");
        gdn_aff_apply  = pso(dev, lib, "gdn_affine_apply_q35");
    }

    id<MTLBuffer> mk(std::size_t bytes) const {
        id<MTLBuffer> b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        std::memset(b.contents, 0, bytes);
        return b;
    }
};

inline void fill_rand_f16(__fp16* dst, std::size_t n, std::mt19937& rng, float scale = 0.5f) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    for (std::size_t i = 0; i < n; ++i) dst[i] = static_cast<__fp16>(dist(rng));
}

inline float max_diff_f16(const __fp16* a, const __fp16* b, std::size_t n) {
    float md = 0.0f;
    for (std::size_t i = 0; i < n; ++i) {
        const float fa = float(a[i]), fb = float(b[i]);
        if (!std::isfinite(fa) || !std::isfinite(fb)) return 1e30f;
        md = std::max(md, std::fabs(fa - fb));
    }
    return md;
}

inline std::vector<__fp16> run_contig_attn(const MetalCtx& ctx,
                                           const std::vector<__fp16>& qkv_data,
                                           uint32_t M, uint32_t nh, uint32_t nkv,
                                           id<MTLBuffer> qn, id<MTLBuffer> kn,
                                           uint32_t max_seq) {
    const uint32_t hd = 256u, rdim = 64u;
    const uint32_t qkv_stride = nh * 512u + 2u * nkv * hd;
    id<MTLBuffer> qkv = ctx.mk(std::size_t(M) * qkv_stride * 2u);
    std::memcpy(qkv.contents, qkv_data.data(), qkv_data.size() * 2u);
    id<MTLBuffer> kc = ctx.mk(std::size_t(max_seq) * nkv * hd * 2u);
    id<MTLBuffer> vc = ctx.mk(std::size_t(max_seq) * nkv * hd * 2u);
    id<MTLBuffer> out = ctx.mk(std::size_t(M) * nh * hd * 2u);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:ctx.full_attn];
        for (uint32_t t = 0u; t < M; ++t) {
            Q35AttnParams ap{1u, nh, nkv, hd, rdim, t, max_seq, 0u, 1e-6f, 1e7f, 1.0f / 16.0f, 0.0f};
            [e setBuffer:qkv offset:NSUInteger(t) * qkv_stride * 2u atIndex:0];
            [e setBuffer:kc offset:0 atIndex:1];
            [e setBuffer:vc offset:0 atIndex:2];
            [e setBuffer:out offset:NSUInteger(t) * nh * hd * 2u atIndex:3];
            [e setBuffer:qn offset:0 atIndex:4];
            [e setBuffer:kn offset:0 atIndex:5];
            [e setBytes:&ap length:sizeof(ap) atIndex:6];
            [e dispatchThreadgroups:MTLSizeMake(nh, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
    }
    const __fp16* p = static_cast<const __fp16*>(out.contents);
    return std::vector<__fp16>(p, p + std::size_t(M) * nh * hd);
}

inline void enc_vkv_step(id<MTLComputeCommandEncoder> e, const MetalCtx& ctx,
                         id<MTLBuffer> qkv, id<MTLBuffer> kp, id<MTLBuffer> vp_b,
                         id<MTLBuffer> q_rot, id<MTLBuffer> part, id<MTLBuffer> out,
                         id<MTLBuffer> qn, id<MTLBuffer> kn, id<MTLBuffer> views_b,
                         uint32_t M, uint32_t nh, uint32_t nkv, uint32_t pool_cap,
                         bool multi_worker, bool force_split) {
    const uint32_t hd = 256u, qkv_stride = nh * 512u + 2u * nkv * hd;
    const uint32_t nsplits = force_split ? 32u : 1u;
    tme::Q35VirtualAttnParams p{M, nh, nkv, hd, 64u, pool_cap, multi_worker ? 1u : 0u, nsplits,
                                1e-6f, 1e7f, 1.0f / 16.0f, 0.0f};
    [e setComputePipelineState:ctx.vkv_prep];
    [e setBuffer:qkv offset:0 atIndex:0]; [e setBuffer:kp offset:0 atIndex:1];
    [e setBuffer:vp_b offset:0 atIndex:2]; [e setBuffer:q_rot offset:0 atIndex:3];
    [e setBuffer:qn offset:0 atIndex:4]; [e setBuffer:kn offset:0 atIndex:5];
    [e setBuffer:views_b offset:0 atIndex:6]; [e setBytes:&p length:sizeof(p) atIndex:7];
    [e dispatchThreadgroups:MTLSizeMake(nh, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    if (force_split) {
        [e setComputePipelineState:ctx.vkv_split_s1];
        [e setBuffer:q_rot offset:0 atIndex:0]; [e setBuffer:kp offset:0 atIndex:1];
        [e setBuffer:vp_b offset:0 atIndex:2]; [e setBuffer:part offset:0 atIndex:3];
        [e setBuffer:views_b offset:0 atIndex:4]; [e setBytes:&p length:sizeof(p) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake(nkv, nsplits, M) threadsPerThreadgroup:MTLSizeMake((nh / nkv) * 32u, 1, 1)];
        [e setComputePipelineState:ctx.split_reduce32];
        [e setBuffer:part offset:0 atIndex:0]; [e setBuffer:qkv offset:0 atIndex:1];
        [e setBuffer:out offset:0 atIndex:2];
        [e setBytes:&nh length:sizeof(nh) atIndex:3]; [e setBytes:&M length:sizeof(M) atIndex:4];
        [e setBytes:&qkv_stride length:sizeof(qkv_stride) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake(nh, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    } else {
        [e setComputePipelineState:ctx.vkv_attn];
        [e setBuffer:q_rot offset:0 atIndex:0]; [e setBuffer:kp offset:0 atIndex:1];
        [e setBuffer:vp_b offset:0 atIndex:2]; [e setBuffer:qkv offset:0 atIndex:3];
        [e setBuffer:out offset:0 atIndex:4]; [e setBuffer:views_b offset:0 atIndex:5];
        [e setBytes:&p length:sizeof(p) atIndex:6];
        [e dispatchThreadgroups:MTLSizeMake(nh, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

inline int run_full_model_oracle(const char* suite_name) {
    const char* env_m = std::getenv("VKV_ORACLE_MODEL");
    const std::string model = env_m ? env_m : "models/bonsai-2-4b.bq35";
    std::ifstream mf(model, std::ios::binary);
    if (!mf) {
        std::fprintf(stderr, "[oracle] Model %s not found; skipping full-model stage.\n", model.c_str());
        return 0;
    }
    const std::string cmd = "./build/bonsai2_llm --model \"" + model + "\" --max-seq 1024 --vkv-oracle " + suite_name;
    const int rc = std::system(cmd.c_str());
    return (rc == 0) ? 0 : 1;
}

} // namespace vkv_test
