#include "vkv_test_common.hpp"
#include <array>

using namespace vkv_test;

static bool test_shader_midprefix_injection(const MetalCtx& ctx) {
    const uint32_t nh = 16u, nkv = 4u, hd = 256u, pool_cap = 512u;
    const uint32_t stride = nh * 512u + 2u * nkv * hd;
    std::mt19937 rng(777);
    id<MTLBuffer> qn = ctx.mk(hd * 2u), kn = ctx.mk(hd * 2u);
    fill_rand_f16(static_cast<__fp16*>(qn.contents), hd, rng, 1.0f);
    fill_rand_f16(static_cast<__fp16*>(kn.contents), hd, rng, 1.0f);

    const uint32_t lP = 24u, lT = 30u, lU = 17u, lT2 = 8u;
    std::vector<__fp16> sP(lP * stride), sT(lT * stride), sU(lU * stride), sT2(lT2 * stride);
    fill_rand_f16(sP.data(), sP.size(), rng, 0.4f);
    fill_rand_f16(sT.data(), sT.size(), rng, 0.4f);
    fill_rand_f16(sU.data(), sU.size(), rng, 0.4f);
    fill_rand_f16(sT2.data(), sT2.size(), rng, 0.4f);

    tme::VirtualKVPool pool(pool_cap);
    tme::LogicalKVBlock bP{}, bU{}, bT{};
    id<MTLBuffer> kp = ctx.mk(std::size_t(pool_cap) * nkv * hd * 2u);
    id<MTLBuffer> vp = ctx.mk(std::size_t(pool_cap) * nkv * hd * 2u);
    id<MTLBuffer> qrot = ctx.mk(std::size_t(64u) * nh * hd * 2u);
    id<MTLBuffer> part = ctx.mk(std::size_t(4u) * nh * 32u * 260u * 4u);
    id<MTLBuffer> views_b = ctx.mk(std::size_t(2u) * sizeof(tme::VirtualKVViewDesc));
    id<MTLBuffer> qkv_b = ctx.mk(std::size_t(64u) * stride * 2u);
    id<MTLBuffer> out_b = ctx.mk(std::size_t(64u) * nh * hd * 2u);

    auto run_step = [&](const std::vector<__fp16>& data, uint32_t len, const tme::VirtualKVViewDesc& vd) {
        std::memcpy(qkv_b.contents, data.data(), data.size() * 2u);
        std::memcpy(views_b.contents, &vd, sizeof(vd));
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            enc_vkv_step(e, ctx, qkv_b, kp, vp, qrot, part, out_b, qn, kn, views_b,
                         len, nh, nkv, pool_cap, false, false);
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
    };

    // 1. Prefill Prompt (phys 0..24) and Thinker (phys 64..94) via bump allocator.
    const uint32_t pP = pool.alloc_for_block(bP, lP);
    { tme::VirtualKVViewDesc vd{}; const tme::LogicalKVBlock* ps[1] = {&bP};
      tme::VirtualKVPool::build_view(vd, ps, 1u, 0u, pP); run_step(sP, lP, vd); }
    const uint32_t pT = pool.alloc_for_block(bT, lT);
    { tme::VirtualKVViewDesc vd{}; const tme::LogicalKVBlock* ps[2] = {&bP, &bT};
      tme::VirtualKVPool::build_view(vd, ps, 2u, lP, pT); run_step(sT, lT, vd); }

    // Snapshot raw physical K/V bytes of P and T to prove 0 mutation & 0 copy during injection!
    const std::size_t row_b = std::size_t(nkv) * hd * 2u;
    std::vector<uint8_t> snapK(std::size_t(pT + lT) * row_b);
    std::memcpy(snapK.data(), kp.contents, snapK.size());

    // 2. Inject UserInput mid-thought into its OWN new physical page (phys 128..145).
    const uint32_t pU = pool.alloc_for_block(bU, lU);
    { tme::VirtualKVViewDesc vd{}; const tme::LogicalKVBlock* ps[2] = {&bP, &bU};
      tme::VirtualKVPool::build_view(vd, ps, 2u, lP, pU); run_step(sU, lU, vd); }
    const bool immut = (std::memcmp(snapK.data(), kp.contents, snapK.size()) == 0);

    // 3. Continue Thinker (sT2) attending to shifted view [Prompt, UserInput, Thinker] (0 B copied!).
    const uint32_t pT2 = pool.alloc_for_block(bT, lT2);
    { tme::VirtualKVViewDesc vd{}; const tme::LogicalKVBlock* ps[3] = {&bP, &bU, &bT};
      tme::VirtualKVPool::build_view(vd, ps, 3u, lP + lU + lT, pT2); run_step(sT2, lT2, vd); }

    // Reference: fresh contiguous concatenation [P, U, T, T2].
    std::vector<__fp16> full;
    full.insert(full.end(), sP.begin(), sP.end());
    full.insert(full.end(), sU.begin(), sU.end());
    full.insert(full.end(), sT.begin(), sT.end());
    full.insert(full.end(), sT2.begin(), sT2.end());
    auto ref = run_contig_attn(ctx, full, lP + lU + lT + lT2, nh, nkv, qn, kn, pool_cap);

    const float md = max_diff_f16(
        ref.data() + std::size_t(lP + lU + lT) * nh * hd,
        static_cast<const __fp16*>(out_b.contents),
        std::size_t(lT2) * nh * hd);
    const bool pass = immut && (md < 1e-3f) && (pool.kv_bytes_copied() == 0u);
    std::fprintf(stderr, "[shader] midprefix_inject_[P,U,T,T2] immut=%d max_diff=%.3e kv_copied=%llu %s\n",
                 immut ? 1 : 0, md, (unsigned long long)pool.kv_bytes_copied(), pass ? "PASS" : "FAIL");
    return pass;
}

static bool test_shader_gdn_affine_composition(const MetalCtx& ctx) {
    const uint32_t nk = 4u, nv = 8u, dk = 128u, dv = 128u;
    const uint32_t kd = nk * dk, vd = nv * dv, conv_dim = 2u * kd + vd;
    const uint32_t lP = 12u, lU = 9u, lT = 15u;
    const uint32_t tot = lP + lU + lT;
    std::mt19937 rng(999);

    id<MTLBuffer> qkv = ctx.mk(std::size_t(tot) * conv_dim * 2u);
    id<MTLBuffer> zb  = ctx.mk(std::size_t(tot) * vd * 2u);
    id<MTLBuffer> ab  = ctx.mk(std::size_t(tot) * nv * 2u);
    id<MTLBuffer> bb  = ctx.mk(std::size_t(tot) * nv * 2u);
    id<MTLBuffer> Alog = ctx.mk(nv * 4u), dtb = ctx.mk(nv * 4u), nw = ctx.mk(dv * 2u);
    fill_rand_f16(static_cast<__fp16*>(qkv.contents), std::size_t(tot) * conv_dim, rng, 0.3f);
    fill_rand_f16(static_cast<__fp16*>(zb.contents),  std::size_t(tot) * vd, rng, 0.3f);
    fill_rand_f16(static_cast<__fp16*>(ab.contents),  std::size_t(tot) * nv, rng, 0.5f);
    fill_rand_f16(static_cast<__fp16*>(bb.contents),  std::size_t(tot) * nv, rng, 0.5f);
    fill_rand_f16(static_cast<__fp16*>(nw.contents),  dv, rng, 1.0f);
    for (uint32_t i = 0; i < nv; ++i) {
        static_cast<float*>(Alog.contents)[i] = -1.2f - 0.1f * float(i);
        static_cast<float*>(dtb.contents)[i]  = -0.5f + 0.05f * float(i);
    }

    const std::size_t st_elems = std::size_t(nv) * dv * dk;
    id<MTLBuffer> s_pool = ctx.mk(4u * st_elems * 4u); // slot 0=ref, 1=P, 2=PU, 3=composed PUT
    id<MTLBuffer> A_T = ctx.mk(st_elems * 4u), B_T = ctx.mk(st_elems * 4u);
    id<MTLBuffer> out_b = ctx.mk(std::size_t(tot) * vd * 2u);

    @autoreleasepool {
        id<MTLCommandBuffer> cb = [ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        auto run_rec = [&](uint32_t m0, uint32_t M, uint32_t s_in, uint32_t s_out) {
            Q35GdnParams gp{M, nk, nv, dk, dv, 4u, 1e-6f, s_in};
            uint32_t so[4] = {s_out, s_out, s_out, s_out};
            [e setComputePipelineState:ctx.gdn_rec];
            [e setBuffer:qkv offset:NSUInteger(m0) * conv_dim * 2u atIndex:0];
            [e setBuffer:zb  offset:NSUInteger(m0) * vd * 2u atIndex:1];
            [e setBuffer:ab  offset:NSUInteger(m0) * nv * 2u atIndex:2];
            [e setBuffer:bb  offset:NSUInteger(m0) * nv * 2u atIndex:3];
            [e setBuffer:Alog offset:0 atIndex:4]; [e setBuffer:dtb offset:0 atIndex:5];
            [e setBuffer:nw offset:0 atIndex:6]; [e setBuffer:s_pool offset:0 atIndex:7];
            [e setBuffer:out_b offset:0 atIndex:8]; [e setBytes:&gp length:sizeof(gp) atIndex:9];
            [e setBytes:so length:sizeof(so) atIndex:10];
            [e dispatchThreadgroups:MTLSizeMake(nv, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        };
        // Ref: direct [P, U, T] -> slot 0
        run_rec(0u, tot, 0u, 0u);
        // Split: P -> slot 1, U from slot 1 -> slot 2
        run_rec(0u, lP, 1u, 1u);
        run_rec(lP, lU, 1u, 2u);
        // Accumulate affine (A_T, B_T) purely from T tokens (no S_U dependency!)
        [e setComputePipelineState:ctx.gdn_aff_init];
        [e setBuffer:A_T offset:0 atIndex:0]; [e setBuffer:B_T offset:0 atIndex:1];
        [e setBytes:&nv length:sizeof(nv) atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake(nv, 128, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        Q35GdnParams gpa{lT, nk, nv, dk, dv, 4u, 1e-6f, 0u};
        [e setComputePipelineState:ctx.gdn_aff_accum];
        [e setBuffer:qkv offset:NSUInteger(lP + lU) * conv_dim * 2u atIndex:0];
        [e setBuffer:ab  offset:NSUInteger(lP + lU) * nv * 2u atIndex:1];
        [e setBuffer:bb  offset:NSUInteger(lP + lU) * nv * 2u atIndex:2];
        [e setBuffer:Alog offset:0 atIndex:3]; [e setBuffer:dtb offset:0 atIndex:4];
        [e setBuffer:A_T offset:0 atIndex:5]; [e setBuffer:B_T offset:0 atIndex:6];
        [e setBytes:&gpa length:sizeof(gpa) atIndex:7];
        [e dispatchThreadgroups:MTLSizeMake(nv * 2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        // Compose slot 3 = slot 2 @ A_T + B_T
        uint32_t ap[4] = {nv, 2u, 3u, 0u};
        [e setComputePipelineState:ctx.gdn_aff_apply];
        [e setBuffer:s_pool offset:0 atIndex:0]; [e setBuffer:A_T offset:0 atIndex:1];
        [e setBuffer:B_T offset:0 atIndex:2]; [e setBytes:ap length:sizeof(ap) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(nv, 16, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
    }

    const float* sp = static_cast<const float*>(s_pool.contents);
    const float* s_ref = sp;
    const float* s_cmp = sp + 3u * st_elems;
    float md = 0.0f;
    for (std::size_t i = 0; i < st_elems; ++i) md = std::max(md, std::fabs(s_ref[i] - s_cmp[i]));
    const bool pass = std::isfinite(md) && (md < 1e-4f);
    std::fprintf(stderr, "[shader] gdn_affine_compose_[P,U,T] max_state_diff=%.3e %s\n", md, pass ? "PASS" : "FAIL");
    return pass;
}

int main() {
    try {
        MetalCtx ctx;
        bool ok = true;
        ok &= test_shader_midprefix_injection(ctx);
        ok &= test_shader_gdn_affine_composition(ctx);
        if (!ok) return 1;
        return run_full_model_oracle("user_injection_parity");
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "FATAL: %s\n", ex.what());
        return 1;
    }
}
