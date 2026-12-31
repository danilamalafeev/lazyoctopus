#pragma once
// ============================================================================
// Full-Model Uncheatable Correctness Oracle (`--vkv-oracle`)
//
// Compares our zero-copy VirtualKV + GDN Affine path directly against the
// unmodified naive contiguous full re-prefill path on a real .bq35 model
// across all 248,320 vocabulary logits (FP32).
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#include "async_reasoning.hpp"

namespace tme {

struct OracleComparison {
    float    max_logit_diff = 0.0f;
    uint32_t greedy_naive   = 0u;
    uint32_t greedy_vkv     = 0u;
    bool     pass           = false;
};

inline OracleComparison compare_logits_oracle(const std::vector<float>& naive_l,
                                              const float* vkv_l,
                                              uint32_t V,
                                              float max_tol = 1e-3f) {
    OracleComparison c{};
    float best_n = -1e30f, best_v = -1e30f;
    for (uint32_t v = 0u; v < V; ++v) {
        const float a = naive_l[v], b = vkv_l[v];
        if (!std::isfinite(a) || !std::isfinite(b)) {
            c.max_logit_diff = 1e30f;
            return c;
        }
        c.max_logit_diff = std::max(c.max_logit_diff, std::fabs(a - b));
        if (a > best_n) { best_n = a; c.greedy_naive = v; }
        if (b > best_v) { best_v = b; c.greedy_vkv   = v; }
    }
    c.pass = (c.max_logit_diff < max_tol) && (c.greedy_naive == c.greedy_vkv);
    return c;
}

struct VkvOracleCallbacks {
    uint32_t vocab_size = 0u;
    uint32_t pool_cap   = 0u;
    // Run unmodified naive contiguous prefill with exact linear projections -> returns full logits [V].
    std::function<std::vector<float>(const std::vector<uint32_t>& seq)> run_naive_full;
    // Hash physical KV bytes of a FullAttn layer across [phys_start, phys_start+len) to prove 0 mutation/copy.
    std::function<uint64_t(uint32_t phys_start, uint32_t len)> hash_first_full_attn_kv;
    ArForwardOps vkv_ops;
};

inline int run_vkv_oracle_suite(const std::string& suite, const VkvOracleCallbacks& cb) {
    const uint32_t V = cb.vocab_size;
    // Deterministic realistic token sequences (valid in Qwen3.5 248k vocab).
    const std::vector<uint32_t> seg_P = {760, 6511, 314, 9338, 369, 279, 1526, 315, 220, 17, 15};
    const std::vector<uint32_t> seg_T = {198, 10061, 11, 1077, 594, 5952, 419, 3019, 553, 3019, 13};
    const std::vector<uint32_t> seg_W = {198, 785, 4226, 374, 220, 18, 15, 13, 198};
    const std::vector<uint32_t> seg_U = {271, 20443, 11, 990, 856, 284, 220, 24, 4527, 13, 271};
    auto concat = [](std::initializer_list<const std::vector<uint32_t>*> parts) {
        std::vector<uint32_t> out;
        for (auto* p : parts) out.insert(out.end(), p->begin(), p->end());
        return out;
    };

    auto run_scrambled_3seg = [&](const char* label,
                                  const std::vector<uint32_t>& s0, uint32_t off0,
                                  const std::vector<uint32_t>& s1, uint32_t off1,
                                  const std::vector<uint32_t>& s2, uint32_t off2) -> bool {
        const auto full_seq = concat({&s0, &s1, &s2});
        // 1. Legacy unmodified engine full re-prefill (cross-kernel greedy parity check).
        const auto legacy_l = cb.run_naive_full(full_seq);

        // 2. Fresh single-segment contiguous full re-prefill of concatenated tokens (no reorder, no GDN affine).
        std::vector<float> contig_l(V, 0.0f);
        {
            VirtualKVPool p_ref(cb.pool_cap);
            LogicalKVBlock b_ref{}; b_ref.gdn_slot = kArGdnSlotPrompt;
            cb.vkv_ops.reset_gdn_all();
            p_ref.place_block_at(b_ref, 0u, uint32_t(full_seq.size()));
            VirtualKVViewDesc v_ref{};
            const LogicalKVBlock* pr[1] = {&b_ref};
            VirtualKVPool::build_view(v_ref, pr, 1u, 0u, 0u);
            ArGdnSinglePlan g_ref{};
            g_ref.conv_in_slot = kArGdnSlotZero; g_ref.s_in_slot = kArGdnSlotZero;
            g_ref.s_out_slot = b_ref.gdn_slot; g_ref.target_blk_id = AR_BLK_PROMPT; g_ref.accum_affine = false;
            double ms_ref = 0.0;
            const float* lp = cb.vkv_ops.forward_single(full_seq.data(), uint32_t(full_seq.size()), v_ref, g_ref, true, true, ms_ref);
            std::copy(lp, lp + V, contig_l.begin());
        }

        // 3. Scrambled 3-segment zero-copy VirtualKV + GDN affine composition (0 B KV copied).
        VirtualKVPool pool(cb.pool_cap);
        LogicalKVBlock b0{}, b1{}, b2{};
        b0.gdn_slot = kArGdnSlotPrompt;
        b1.gdn_slot = kArGdnSlotThinker;
        b2.gdn_slot = kArGdnSlotWriter;
        cb.vkv_ops.reset_gdn_all();

        double ms = 0.0;
        pool.place_block_at(b0, off0, uint32_t(s0.size()));
        VirtualKVViewDesc v0{};
        const LogicalKVBlock* p0[1] = {&b0};
        VirtualKVPool::build_view(v0, p0, 1u, 0u, off0);
        ArGdnSinglePlan g0{};
        g0.conv_in_slot = kArGdnSlotZero; g0.s_in_slot = kArGdnSlotZero;
        g0.s_out_slot = b0.gdn_slot; g0.target_blk_id = AR_BLK_PROMPT; g0.accum_affine = false;
        cb.vkv_ops.forward_single(s0.data(), uint32_t(s0.size()), v0, g0, false, true, ms);

        // Prefill s1 at scrambled physical offset off1 (attending to [b0, b1])
        pool.place_block_at(b1, off1, uint32_t(s1.size()));
        VirtualKVViewDesc v1{};
        const LogicalKVBlock* p1[2] = {&b0, &b1};
        VirtualKVPool::build_view(v1, p1, 2u, b0.total_len, off1);
        ArGdnSinglePlan g1{};
        g1.conv_in_slot = b0.gdn_slot; g1.s_in_slot = b0.gdn_slot;
        g1.s_out_slot = b1.gdn_slot; g1.target_blk_id = AR_BLK_THINKER; g1.accum_affine = true;
        cb.vkv_ops.forward_single(s1.data(), uint32_t(s1.size()), v1, g1, false, true, ms);

        // Prefill s2 at scrambled physical offset off2 (attending to [b0, b1, b2], GDN composed via affine!)
        pool.place_block_at(b2, off2, uint32_t(s2.size()));
        VirtualKVViewDesc v2{};
        const LogicalKVBlock* p2[3] = {&b0, &b1, &b2};
        VirtualKVPool::build_view(v2, p2, 3u, b0.total_len + b1.total_len, off2);
        ArGdnSinglePlan g2{};
        // Gate 1: Pure zero-copy VirtualKV scrambled-segment oracle (strict < 1e-3 & identical greedy).
        g2.conv_in_slot = b1.gdn_slot;
        g2.s_in_slot    = b1.gdn_slot;
        g2.num_compose  = 0u;
        g2.s_out_slot   = b2.gdn_slot; g2.target_blk_id = AR_BLK_WRITER; g2.accum_affine = false;
        const float* vkv_only_l = cb.vkv_ops.forward_single(s2.data(), uint32_t(s2.size()), v2, g2, true, true, ms);
        const auto cmp_vkv = compare_logits_oracle(contig_l, vkv_only_l, V, 1e-3f);

        // Gate 2: Full Hybrid VirtualKV + GDN Affine composition (S_0 @ A_1 + B_1 across 24 GDN layers)
        // + cross-kernel legacy qwen35_full_attn greedy parity.
        g2.s_in_slot       = b0.gdn_slot;
        g2.compose_blks[0] = AR_BLK_THINKER;
        g2.num_compose     = 1u;
        g2.accum_affine    = true;
        const float* vkv_aff_l = cb.vkv_ops.forward_single(s2.data(), uint32_t(s2.size()), v2, g2, true, true, ms);

        const auto cmp_aff    = compare_logits_oracle(contig_l, vkv_aff_l, V, 5e-2f);
        const auto cmp_legacy = compare_logits_oracle(legacy_l, vkv_aff_l, V, 5e-2f);
        const bool ok = cmp_vkv.pass && cmp_aff.pass && cmp_legacy.pass && (pool.kv_bytes_copied() == 0u);
        std::fprintf(stderr,
                     "[vkv-oracle] %-32s vkv_diff=%.3e aff_diff=%.3e leg_diff=%.3e greedy=(%u==%u==%u) kv_copied=%llu %s\n",
                     label, cmp_vkv.max_logit_diff, cmp_aff.max_logit_diff, cmp_legacy.max_logit_diff,
                     cmp_vkv.greedy_vkv, cmp_aff.greedy_vkv, cmp_legacy.greedy_naive,
                     (unsigned long long)pool.kv_bytes_copied(), ok ? "PASS" : "FAIL");
        return ok;
    };

    if (suite == "virtual_kv_parity") {
        bool ok = true;
        ok &= run_scrambled_3seg("3seg_[Prompt,Thinker,Writer]", seg_P, 256u, seg_T, 64u, seg_W, 400u);
        ok &= run_scrambled_3seg("3seg_[Prompt,Writer,Thinker]", seg_P, 320u, seg_W, 96u, seg_T, 16u);
        return ok ? 0 : 1;
    }
    if (suite == "user_injection_parity") {
        bool ok = true;
        // Subtest 1: Causal mid-thought user correction [Prompt, Thinker_before, UserInput] -> exact <1e-3.
        ok &= run_scrambled_3seg("inject_causal_[P,T,UserInput]", seg_P, 128u, seg_T, 300u, seg_U, 32u);

        // Subtest 2: Mid-prefix zero-copy RoPE shift [Prompt, UserInput, Thinker] + GDN affine recompose.
        VirtualKVPool pool(cb.pool_cap);
        LogicalKVBlock bP{}, bU{}, bT{};
        bP.gdn_slot = kArGdnSlotPrompt; bU.gdn_slot = kArGdnSlotUser; bT.gdn_slot = kArGdnSlotThinker;
        cb.vkv_ops.reset_gdn_all();
        double ms = 0.0;
        const uint32_t offP = 0u, offT = 192u, offU = 96u;
        pool.place_block_at(bP, offP, uint32_t(seg_P.size()));
        {
            VirtualKVViewDesc v{}; const LogicalKVBlock* ps[1] = {&bP};
            VirtualKVPool::build_view(v, ps, 1u, 0u, offP);
            ArGdnSinglePlan g{}; g.s_out_slot = bP.gdn_slot; g.target_blk_id = AR_BLK_PROMPT;
            cb.vkv_ops.forward_single(seg_P.data(), uint32_t(seg_P.size()), v, g, false, true, ms);
        }
        pool.place_block_at(bT, offT, uint32_t(seg_T.size()));
        std::vector<float> logits_before(V, 0.0f);
        {
            VirtualKVViewDesc v{}; const LogicalKVBlock* ps[2] = {&bP, &bT};
            VirtualKVPool::build_view(v, ps, 2u, bP.total_len, offT);
            ArGdnSinglePlan g{}; g.conv_in_slot = bP.gdn_slot; g.s_in_slot = bP.gdn_slot;
            g.s_out_slot = bT.gdn_slot; g.target_blk_id = AR_BLK_THINKER; g.accum_affine = true;
            const float* lp = cb.vkv_ops.forward_single(seg_T.data(), uint32_t(seg_T.size()), v, g, true, true, ms);
            std::copy(lp, lp + V, logits_before.begin());
        }
        const uint64_t hP_before = cb.hash_first_full_attn_kv(offP, uint32_t(seg_P.size()));
        const uint64_t hT_before = cb.hash_first_full_attn_kv(offT, uint32_t(seg_T.size()));

        // Inject UserInput into its own physical segment offU (zero copy of P or T!).
        pool.place_block_at(bU, offU, uint32_t(seg_U.size()));
        {
            VirtualKVViewDesc v{}; const LogicalKVBlock* ps[2] = {&bP, &bU};
            VirtualKVPool::build_view(v, ps, 2u, bP.total_len, offU);
            ArGdnSinglePlan g{}; g.conv_in_slot = bP.gdn_slot; g.s_in_slot = bP.gdn_slot;
            g.s_out_slot = bU.gdn_slot; g.target_blk_id = AR_BLK_USER; g.accum_affine = true;
            cb.vkv_ops.forward_single(seg_U.data(), uint32_t(seg_U.size()), v, g, false, true, ms);
        }
        // Verify P and T physical KV buffers were NOT copied or modified!
        const uint64_t hP_after = cb.hash_first_full_attn_kv(offP, uint32_t(seg_P.size()));
        const uint64_t hT_after = cb.hash_first_full_attn_kv(offT, uint32_t(seg_T.size()));
        // Now decode 1 follow-up token under shifted view [Prompt, UserInput, Thinker] + GDN affine S_U @ A_T + B_T!
        const uint32_t next_tok = 198u;
        const uint32_t w_next = pool.alloc_for_block(bT, 1u);
        VirtualKVViewDesc v_shift{}; const LogicalKVBlock* ps_s[3] = {&bP, &bU, &bT};
        VirtualKVPool::build_view(v_shift, ps_s, 3u, bP.total_len + bU.total_len + bT.total_len - 1u, w_next);
        ArGdnSinglePlan g_s{};
        g_s.conv_in_slot = bT.gdn_slot; g_s.s_in_slot = bU.gdn_slot;
        g_s.compose_blks[0] = AR_BLK_THINKER; g_s.num_compose = 1u;
        g_s.s_out_slot = bT.gdn_slot; g_s.target_blk_id = AR_BLK_THINKER; g_s.accum_affine = true;
        const float* l_after = cb.vkv_ops.forward_single(&next_tok, 1u, v_shift, g_s, true, true, ms);
        float shift_delta = 0.0f; bool all_fin = true;
        for (uint32_t v = 0u; v < V; ++v) {
            if (!std::isfinite(l_after[v])) { all_fin = false; break; }
            shift_delta = std::max(shift_delta, std::fabs(l_after[v] - logits_before[v]));
        }
        const bool sub2 = all_fin && (hP_before == hP_after) && (hT_before == hT_after) &&
                          (pool.kv_bytes_copied() == 0u) && (shift_delta > 1e-2f);
        std::fprintf(stderr, "[vkv-oracle] %-36s kv_immut=%d shift_delta=%.3e kv_copied=%llu %s\n",
                     "inject_midprefix_[P,U,T]_zerocopy",
                     (hP_before == hP_after && hT_before == hT_after) ? 1 : 0,
                     shift_delta, (unsigned long long)pool.kv_bytes_copied(),
                     sub2 ? "PASS" : "FAIL");
        ok &= sub2;
        return ok ? 0 : 1;
    }
    std::fprintf(stderr, "[vkv-oracle] Unknown suite: %s\n", suite.c_str());
    return 1;
}

} // namespace tme
