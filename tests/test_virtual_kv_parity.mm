#include "vkv_test_common.hpp"
#include <array>

using namespace vkv_test;

static bool test_3seg_permutations(const MetalCtx& ctx) {
    const uint32_t nh = 16u, nkv = 4u, hd = 256u, pool_cap = 512u;
    const uint32_t stride = nh * 512u + 2u * nkv * hd;
    std::mt19937 rng(42);
    id<MTLBuffer> qn = ctx.mk(hd * 2u), kn = ctx.mk(hd * 2u);
    fill_rand_f16(static_cast<__fp16*>(qn.contents), hd, rng, 1.0f);
    fill_rand_f16(static_cast<__fp16*>(kn.contents), hd, rng, 1.0f);

    const uint32_t lens[3] = {19u, 27u, 23u};
    const uint32_t phys_offs[3] = {280u, 32u, 160u};
    std::array<std::vector<__fp16>, 3> segs;
    for (int i = 0; i < 3; ++i) {
        segs[i].resize(std::size_t(lens[i]) * stride);
        fill_rand_f16(segs[i].data(), segs[i].size(), rng, 0.4f);
    }

    // Populate each segment ONCE into physical pool (unrotated K) at scrambled offsets!
    tme::VirtualKVPool pool(pool_cap);
    tme::LogicalKVBlock blks[3]{};
    id<MTLBuffer> kp = ctx.mk(std::size_t(pool_cap) * nkv * hd * 2u);
    id<MTLBuffer> vp = ctx.mk(std::size_t(pool_cap) * nkv * hd * 2u);
    id<MTLBuffer> qrot = ctx.mk(std::size_t(64u) * nh * hd * 2u);
    id<MTLBuffer> part = ctx.mk(std::size_t(4u) * nh * 32u * 260u * 4u);
    id<MTLBuffer> views_b = ctx.mk(std::size_t(2u) * sizeof(tme::VirtualKVViewDesc));
    id<MTLBuffer> qkv_b = ctx.mk(std::size_t(64u) * stride * 2u);
    id<MTLBuffer> out_b = ctx.mk(std::size_t(64u) * nh * hd * 2u);

    for (int i = 0; i < 3; ++i) {
        pool.place_block_at(blks[i], phys_offs[i], lens[i]);
        tme::VirtualKVViewDesc vd{};
        const tme::LogicalKVBlock* ptr[1] = {&blks[i]};
        tme::VirtualKVPool::build_view(vd, ptr, 1u, 0u, phys_offs[i]);
        std::memcpy(qkv_b.contents, segs[i].data(), segs[i].size() * 2u);
        std::memcpy(views_b.contents, &vd, sizeof(vd));
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            enc_vkv_step(e, ctx, qkv_b, kp, vp, qrot, part, out_b, qn, kn, views_b,
                         lens[i], nh, nkv, pool_cap, false, false);
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
    }

    // Test all 6 permutations of [0, 1, 2] WITHOUT copying or rewriting physical K/V!
    std::array<int, 3> perm = {0, 1, 2};
    bool ok = true;
    do {
        const uint32_t total = lens[perm[0]] + lens[perm[1]] + lens[perm[2]];
        std::vector<__fp16> concat;
        concat.reserve(std::size_t(total) * stride);
        for (int k = 0; k < 3; ++k) concat.insert(concat.end(), segs[perm[k]].begin(), segs[perm[k]].end());
        auto ref = run_contig_attn(ctx, concat, total, nh, nkv, qn, kn, pool_cap);

        const tme::LogicalKVBlock* order[3] = {&blks[perm[0]], &blks[perm[1]], &blks[perm[2]]};
        tme::VirtualKVViewDesc vd{};
        const uint32_t last_start = lens[perm[0]] + lens[perm[1]];
        const uint32_t last_len = lens[perm[2]];
        tme::VirtualKVPool::build_view(vd, order, 3u, last_start, 0xFFFFFFFFu); // read-only query!
        std::memcpy(qkv_b.contents, segs[perm[2]].data(), segs[perm[2]].size() * 2u);
        std::memcpy(views_b.contents, &vd, sizeof(vd));
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            enc_vkv_step(e, ctx, qkv_b, kp, vp, qrot, part, out_b, qn, kn, views_b,
                         last_len, nh, nkv, pool_cap, false, false);
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        const float md = max_diff_f16(
            ref.data() + std::size_t(last_start) * nh * hd,
            static_cast<const __fp16*>(out_b.contents),
            std::size_t(last_len) * nh * hd);
        const bool pass = (md < 1e-3f) && (pool.kv_bytes_copied() == 0u);
        std::fprintf(stderr, "[shader] perm=[%d,%d,%d] max_diff=%.3e kv_copied=%llu %s\n",
                     perm[0], perm[1], perm[2], md, (unsigned long long)pool.kv_bytes_copied(),
                     pass ? "PASS" : "FAIL");
        ok &= pass;
    } while (std::next_permutation(perm.begin(), perm.end()));
    return ok;
}

static bool test_split_and_dual_worker(const MetalCtx& ctx) {
    const uint32_t nh = 24u, nkv = 4u, hd = 256u, pool_cap = 640u; // 27B geometry (kv_group=6, 192T)
    const uint32_t stride = nh * 512u + 2u * nkv * hd;
    std::mt19937 rng(123);
    id<MTLBuffer> qn = ctx.mk(hd * 2u), kn = ctx.mk(hd * 2u);
    fill_rand_f16(static_cast<__fp16*>(qn.contents), hd, rng, 1.0f);
    fill_rand_f16(static_cast<__fp16*>(kn.contents), hd, rng, 1.0f);

    const uint32_t lP = 180u, lT = 95u, lW = 75u; // total >= 256 triggers Split-KV!
    std::vector<__fp16> sP(lP * stride), sT(lT * stride), sW(lW * stride);
    fill_rand_f16(sP.data(), sP.size(), rng, 0.35f);
    fill_rand_f16(sT.data(), sT.size(), rng, 0.35f);
    fill_rand_f16(sW.data(), sW.size(), rng, 0.35f);

    tme::VirtualKVPool pool(pool_cap);
    tme::LogicalKVBlock bP{}, bT{}, bW{};
    pool.place_block_at(bP, 300u, lP);
    pool.place_block_at(bT, 10u, lT);
    pool.place_block_at(bW, 140u, lW);

    id<MTLBuffer> kp = ctx.mk(std::size_t(pool_cap) * nkv * hd * 2u);
    id<MTLBuffer> vp = ctx.mk(std::size_t(pool_cap) * nkv * hd * 2u);
    id<MTLBuffer> qrot = ctx.mk(std::size_t(200u) * nh * hd * 2u);
    id<MTLBuffer> part = ctx.mk(std::size_t(4u) * nh * 32u * 260u * 4u);
    id<MTLBuffer> views_b = ctx.mk(std::size_t(2u) * sizeof(tme::VirtualKVViewDesc));
    id<MTLBuffer> qkv_b = ctx.mk(std::size_t(200u) * stride * 2u);
    id<MTLBuffer> out_b = ctx.mk(std::size_t(200u) * nh * hd * 2u);

    auto write_blk = [&](const tme::LogicalKVBlock& blk, uint32_t off, const std::vector<__fp16>& data, uint32_t len) {
        tme::VirtualKVViewDesc vd{}; const tme::LogicalKVBlock* p[1] = {&blk};
        tme::VirtualKVPool::build_view(vd, p, 1u, 0u, off);
        std::memcpy(qkv_b.contents, data.data(), data.size() * 2u);
        std::memcpy(views_b.contents, &vd, sizeof(vd));
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            enc_vkv_step(e, ctx, qkv_b, kp, vp, qrot, part, out_b, qn, kn, views_b, len, nh, nkv, pool_cap, false, false);
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
    };
    write_blk(bP, 300u, sP, lP); write_blk(bT, 10u, sT, lT); write_blk(bW, 140u, sW, lW);

    // Reference: Thinker attends [P, T] at last token of T; Writer attends [P, T, W] at last token of W.
    std::vector<__fp16> cPT = sP; cPT.insert(cPT.end(), sT.begin(), sT.end());
    std::vector<__fp16> cPTW = cPT; cPTW.insert(cPTW.end(), sW.begin(), sW.end());
    auto refPT  = run_contig_attn(ctx, cPT,  lP + lT,      nh, nkv, qn, kn, pool_cap);
    auto refPTW = run_contig_attn(ctx, cPTW, lP + lT + lW, nh, nkv, qn, kn, pool_cap);

    // Dual-worker B=2 Split-KV dispatch!
    auto* vds = static_cast<tme::VirtualKVViewDesc*>(views_b.contents);
    const tme::LogicalKVBlock* ordT[2] = {&bP, &bT};
    const tme::LogicalKVBlock* ordW[3] = {&bP, &bT, &bW};
    tme::VirtualKVPool::build_view(vds[0], ordT, 2u, lP + lT - 1u, 0xFFFFFFFFu);
    tme::VirtualKVPool::build_view(vds[1], ordW, 3u, lP + lT + lW - 1u, 0xFFFFFFFFu);
    std::memcpy(static_cast<__fp16*>(qkv_b.contents), sT.data() + std::size_t(lT - 1u) * stride, stride * 2u);
    std::memcpy(static_cast<__fp16*>(qkv_b.contents) + stride, sW.data() + std::size_t(lW - 1u) * stride, stride * 2u);

    @autoreleasepool {
        id<MTLCommandBuffer> cb = [ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        enc_vkv_step(e, ctx, qkv_b, kp, vp, qrot, part, out_b, qn, kn, views_b, 2u, nh, nkv, pool_cap, true, true);
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
    }
    const __fp16* ob = static_cast<const __fp16*>(out_b.contents);
    const float mdT = max_diff_f16(refPT.data()  + std::size_t(lP + lT - 1u) * nh * hd,      ob,           nh * hd);
    const float mdW = max_diff_f16(refPTW.data() + std::size_t(lP + lT + lW - 1u) * nh * hd, ob + nh * hd, nh * hd);
    const bool pass = (mdT < 1e-3f) && (mdW < 1e-3f) && (pool.kv_bytes_copied() == 0u);
    std::fprintf(stderr, "[shader] dual_B2_split27B mdT=%.3e mdW=%.3e %s\n", mdT, mdW, pass ? "PASS" : "FAIL");
    return pass;
}

int main() {
    try {
        MetalCtx ctx;
        bool ok = true;
        ok &= test_3seg_permutations(ctx);
        ok &= test_split_and_dual_worker(ctx);
        if (!ok) return 1;
        return run_full_model_oracle("virtual_kv_parity");
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "FATAL: %s\n", ex.what());
        return 1;
    }
}
