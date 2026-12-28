// Wave 9 Track 3 (w9_gdn_wy_prefill): H4 C=32 3-kernel Register-S Pure-TG Chunkwise WY DeltaNet
// using Metal 4.0 MPP matmul2d (half x half -> float) with FP32 S_acc in registers!
//
// Why C=32 crushes C=64 on M5 Pro:
//   1. 25% fewer total FLOPs (K@K^T, Q@K^T, T@Kb, T@Vb, P@U are 2x cheaper; invert32 is 4x cheaper).
//   2. Kernel 2 fuses invert32 (4.2KB TG) + T_tg (2KB) + KV_tg (8KB) -> W, U in ONE kernel
//      (total static TG 15.0KB -> 30.0KB <= 32KB Metal 4.0 2x cap). Zero global T/K_beta/V_beta!
//   3. Kernel 3 (grid=(nv*4, 1) = 192 TGs, BV=32 dv rows/TG):
//      - S_acc (32x128 FP32) stays 100% IN REGISTERS (32 floats/thread) across all chunks!
//      - S_tg[32*128] (8KB) + U_tg[32*32] (2KB) + Y_tg[32*32] (4KB) = 14.5KB TG (29KB <= 32KB)!
//      - ZERO mem_device barriers inside the entire chunk loop! Zero S_pool traffic per chunk!
//      - op_tn (mode::multiply_accumulate) updates S_acc IN-PLACE in registers!
//   4. Workspace for MB=8 chunks (256 tokens) is only 12.3 MB (6.15 MB for MB=4) -> 100% L2-resident!
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct Q35GdnWy32Params {
    uint M;
    uint m_off;
    uint mb_len;
    uint n_ch;   // 1..8
    uint nk;
    uint nv;
    uint s_in;
    uint s_out;
};

constant constexpr uint WY32_C  = 32u;
constant constexpr uint WY32_MB = 8u;

struct Wy32Ws {
    device half*   Q;     // [8, nk, 32, 128]  (4096 halfs/chunk-head)
    device half*   K;     // [8, nk, 32, 128]
    device half*   KK;    // [8, nk, 32, 32]   (1024 halfs/chunk-head)
    device half*   QK;    // [8, nk, 32, 32]
    device half*   P;     // [8, nv, 32, 32]   (1024 halfs/chunk-head)
    device half*   W;     // [8, nv, 32, 128]  (4096 halfs/chunk-head)
    device half*   U;     // [8, nv, 32, 128]
    device half*   Kdec;  // [8, nv, 32, 128]
    device float*  Gexp;  // [8, nv, 32]       (64 halfs/chunk-head)
    device float4* meta;  // [8, nv]           (.x=w_scale, .y=u0_scale, .z=g_end, .w=0)
};

inline Wy32Ws wy32_ws_ptrs(device half* base, uint nk, uint nv) {
    Wy32Ws w;
    ulong off = 0ul;
    w.Q    = base + off; off += ulong(WY32_MB) * nk * 4096ul;
    w.K    = base + off; off += ulong(WY32_MB) * nk * 4096ul;
    w.KK   = base + off; off += ulong(WY32_MB) * nk * 1024ul;
    w.QK   = base + off; off += ulong(WY32_MB) * nk * 1024ul;
    w.P    = base + off; off += ulong(WY32_MB) * nv * 1024ul;
    w.W    = base + off; off += ulong(WY32_MB) * nv * 4096ul;
    w.U    = base + off; off += ulong(WY32_MB) * nv * 4096ul;
    w.Kdec = base + off; off += ulong(WY32_MB) * nv * 4096ul;
    w.Gexp = reinterpret_cast<device float*>(base + off); off += ulong(WY32_MB) * nv * 64ul;
    w.meta = reinterpret_cast<device float4*>(base + off);
    return w;
}

inline float tg_max128(float v, threadgroup float* sm, uint sgid, uint lane) {
    v = simd_max(v);
    if (lane == 0u) sm[sgid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float m = max(max(sm[0], sm[1]), max(sm[2], sm[3]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return m;
}

// Kernel 1: Normalize Q, K (unit L2 norm) and compute KK^T, QK^T (32x32) per (hk, ch).
// grid = (nk, n_ch, 1), tg = (128, 1, 1).
kernel void gdn_wy32_prep_qk_q35(
    device const half*         qkv_conv [[buffer(0)]],
    device half*               ws_base  [[buffer(1)]],
    constant Q35GdnWy32Params& p        [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    const uint hk = tgid.x, ch = tgid.y;
    if (hk >= p.nk || ch >= p.n_ch) return;
    const uint kd = p.nk * 128u;
    const uint conv_dim = 2u * kd + p.nv * 128u;
    const float inv_s = rsqrt(128.0f);
    const float rms_eps = 1e-6f * (inv_s * inv_s);
    const uint m0  = p.m_off + ch * WY32_C;
    const uint len = min(WY32_C, p.mb_len - ch * WY32_C);

    Wy32Ws ws = wy32_ws_ptrs(ws_base, p.nk, p.nv);
    const ulong idx_qk = ulong(ch) * p.nk + hk;
    device half* Q_h  = ws.Q  + idx_qk * 4096ul;
    device half* K_h  = ws.K  + idx_qk * 4096ul;
    device half* KK_h = ws.KK + idx_qk * 1024ul;
    device half* QK_h = ws.QK + idx_qk * 1024ul;

    device half4* Qh4 = reinterpret_cast<device half4*>(Q_h);
    device half4* Kh4 = reinterpret_cast<device half4*>(K_h);
    const uint grp8 = tid >> 3, gl = tid & 7u;
    for (uint it = 0u; it < 2u; ++it) {
        const uint t = it * 16u + grp8;
        const uint ro4 = t * 32u;
        if (t < len) {
            device const half* row = qkv_conv + ulong(m0 + t) * conv_dim;
            device const half4* hq   = reinterpret_cast<device const half4*>(row + hk * 128u);
            device const half4* hk_p = reinterpret_cast<device const half4*>(row + kd + hk * 128u);
            const float4 q0 = float4(hq[gl]),      q1 = float4(hq[8u + gl]);
            const float4 q2 = float4(hq[16u + gl]), q3 = float4(hq[24u + gl]);
            float qss = dot(q0, q0) + dot(q1, q1) + dot(q2, q2) + dot(q3, q3);
            qss += simd_shuffle_xor(qss, 4u); qss += simd_shuffle_xor(qss, 2u); qss += simd_shuffle_xor(qss, 1u);
            const float qs = inv_s * rsqrt(qss / 128.0f + rms_eps);
            Qh4[ro4 + gl] = half4(q0 * qs); Qh4[ro4 + 8u + gl] = half4(q1 * qs);
            Qh4[ro4 + 16u + gl] = half4(q2 * qs); Qh4[ro4 + 24u + gl] = half4(q3 * qs);

            const float4 k0 = float4(hk_p[gl]),      k1 = float4(hk_p[8u + gl]);
            const float4 k2 = float4(hk_p[16u + gl]), k3 = float4(hk_p[24u + gl]);
            float kss = dot(k0, k0) + dot(k1, k1) + dot(k2, k2) + dot(k3, k3);
            kss += simd_shuffle_xor(kss, 4u); kss += simd_shuffle_xor(kss, 2u); kss += simd_shuffle_xor(kss, 1u);
            const float ks = inv_s * rsqrt(kss / 128.0f + rms_eps);
            Kh4[ro4 + gl] = half4(k0 * ks); Kh4[ro4 + 8u + gl] = half4(k1 * ks);
            Kh4[ro4 + 16u + gl] = half4(k2 * ks); Kh4[ro4 + 24u + gl] = half4(k3 * ks);
        } else {
            const half4 z = half4(0.0h);
            Qh4[ro4 + gl] = z; Qh4[ro4 + 8u + gl] = z; Qh4[ro4 + 16u + gl] = z; Qh4[ro4 + 24u + gl] = z;
            Kh4[ro4 + gl] = z; Kh4[ro4 + 8u + gl] = z; Kh4[ro4 + 16u + gl] = z; Kh4[ro4 + 24u + gl] = z;
        }
    }
    threadgroup_barrier(mem_flags::mem_device);

    auto tQ  = tensor<device half, dextents<int32_t, 2>, tensor_inline>(Q_h,  dextents<int32_t, 2>(128, 32));
    auto tK  = tensor<device half, dextents<int32_t, 2>, tensor_inline>(K_h,  dextents<int32_t, 2>(128, 32));
    auto tKK = tensor<device half, dextents<int32_t, 2>, tensor_inline>(KK_h, dextents<int32_t, 2>(32, 32));
    auto tQK = tensor<device half, dextents<int32_t, 2>, tensor_inline>(QK_h, dextents<int32_t, 2>(32, 32));
    constexpr auto desc = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto acc_kk = op.template get_destination_cooperative_tensor<decltype(tK), decltype(tK), float>();
    op.run(tK, tK, acc_kk);
    auto out_kk = op.template get_destination_cooperative_tensor<decltype(tK), decltype(tK), half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc_kk.get_capacity(); ++i)
        if (acc_kk.is_valid_element(i)) out_kk[i] = half(acc_kk[i]);
    out_kk.store(tKK);

    auto acc_qk = op.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
    op.run(tQ, tK, acc_qk);
    auto out_qk = op.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc_qk.get_capacity(); ++i)
        if (acc_qk.is_valid_element(i)) out_qk[i] = half(acc_qk[i]);
    out_qk.store(tQK);
}

// Kernel 2: Fused pure-TG 32x32 FP32 inversion + W = T@K_beta + U = T@V_beta + P + Kdec.
// grid = (nv, n_ch, 1), tg = (128, 1, 1). Zero global T/K_beta/V_beta, zero mem_device barriers!
// Static TG: M_tg(4224) + T_tg(2048) + KV_tg(8192) + vecs(400) = 14864 B (29728 B <= 32768 B @ 2x).
kernel void gdn_wy32_wu_q35(
    device const half*         qkv_conv [[buffer(0)]],
    device const half*         a_buf    [[buffer(1)]],
    device const half*         b_buf    [[buffer(2)]],
    device const float*        A_log    [[buffer(3)]],
    device const float*        dt_bias  [[buffer(4)]],
    device half*               ws_base  [[buffer(5)]],
    constant Q35GdnWy32Params& p        [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const uint hv = tgid.x, ch = tgid.y;
    if (hv >= p.nv || ch >= p.n_ch) return;
    const uint hk = hv / (p.nv / p.nk);
    const uint kd = p.nk * 128u;
    const uint conv_dim = 2u * kd + p.nv * 128u;
    const float A_exp = exp(A_log[hv]);
    const float dt_b  = dt_bias[hv];
    const uint m0  = p.m_off + ch * WY32_C;
    const uint len = min(WY32_C, p.mb_len - ch * WY32_C);

    Wy32Ws ws = wy32_ws_ptrs(ws_base, p.nk, p.nv);
    const ulong idx_qk = ulong(ch) * p.nk + hk;
    const ulong idx_v  = ulong(ch) * p.nv + hv;
    device const half* K_h  = ws.K  + idx_qk * 4096ul;
    device const half* KK_h = ws.KK + idx_qk * 1024ul;
    device const half* QK_h = ws.QK + idx_qk * 1024ul;
    device half* P_h    = ws.P    + idx_v * 1024ul;
    device half* W_h    = ws.W    + idx_v * 4096ul;
    device half* U_h    = ws.U    + idx_v * 4096ul;
    device half* Kdec_h = ws.Kdec + idx_v * 4096ul;
    device float* Gexp  = ws.Gexp + idx_v * 32ul;

    constexpr uint STR = 33u;
    threadgroup float M_tg[32 * STR];
    threadgroup half  T_tg[32 * 32];
    threadgroup half  KV_tg[32 * 128];
    threadgroup float G_tg[32];
    threadgroup float beta_tg[32];
    threadgroup float exp_G_tg[32];
    threadgroup float sm_tg[4];

    // 1. Single-warp cumulative log-decay G_tg[0..31] and beta_tg[0..31]
    if (sgid == 0u) {
        float lg = 0.0f;
        if (lane < len) {
            const uint m = m0 + lane;
            const float ax = float(a_buf[ulong(m) * p.nv + hv]) + dt_b;
            const float sp = (ax > 20.0f) ? ax : log(1.0f + exp(ax));
            lg = -A_exp * sp;
            beta_tg[lane] = 1.0f / (1.0f + exp(-float(b_buf[ulong(m) * p.nv + hv])));
        } else {
            beta_tg[lane] = 0.0f;
        }
        const float g_cum = simd_prefix_inclusive_sum(lg);
        G_tg[lane] = g_cum;
        const float eg = exp(g_cum);
        exp_G_tg[lane] = eg;
        Gexp[lane] = eg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Build strictly-lower A in M_tg (32x32) and write causal P_h (8 elems/thread)
    constexpr float LOG2E = 1.4426950408889634f;
    for (uint it = 0u; it < 8u; ++it) {
        const uint idx = it * 128u + tid;
        const uint r = idx >> 5, c = idx & 31u;
        if (c <= r) {
            const float egrc = exp2((G_tg[r] - G_tg[c]) * LOG2E);
            P_h[idx] = half(egrc * float(QK_h[idx]));
            M_tg[r * STR + c] = (c < r) ? (beta_tg[r] * egrc * float(KK_h[idx])) : 0.0f;
        } else {
            P_h[idx] = half(0.0h);
            M_tg[r * STR + c] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. In-place 32x32 FP32 inversion in M_tg (~168 FMAs, 4 TG barriers, 0 mem_device!)
    {
        float col[16];
        if (sgid < 2u) {
            const uint lb = sgid * 16u;
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 16u; ++r) col[r] = (r == lane) ? 1.0f : 0.0f;
            for (uint i = 1u; i < 16u; ++i) {
                const float my_a = (lane < i) ? M_tg[(lb + i) * STR + (lb + lane)] : 0.0f;
                float acc = 0.0f;
                for (uint k = 0u; k < i; ++k) {
                    const float aik = simd_shuffle(my_a, k);
                    acc = fma(-aik, col[k], acc);
                }
                if (lane < i) col[i] = acc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid < 2u && lane < 16u) {
            const uint lb = sgid * 16u;
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 16u; ++r) M_tg[(lb + r) * STR + (lb + lane)] = col[r];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Merge 16 -> 32: T_10 = -T_11 * A_10 * T_00 (128T -> 2 elems/thread)
    {
        const uint r = tid >> 3, c0 = (tid & 7u) * 2u;
        float x0 = 0.0f, x1 = 0.0f;
        for (uint k = 0u; k < 16u; ++k) {
            const float a = M_tg[(16u + r) * STR + k];
            x0 = fma(a, M_tg[k * STR + (c0 + 0u)], x0);
            x1 = fma(a, M_tg[k * STR + (c0 + 1u)], x1);
        }
        M_tg[r * STR + (16u + c0 + 0u)] = x0;
        M_tg[r * STR + (16u + c0 + 1u)] = x1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float t0 = 0.0f, t1 = 0.0f;
        for (uint k = 0u; k <= r; ++k) {
            const float tv = M_tg[(16u + r) * STR + (16u + k)];
            t0 = fma(-tv, M_tg[k * STR + (16u + c0 + 0u)], t0);
            t1 = fma(-tv, M_tg[k * STR + (16u + c0 + 1u)], t1);
        }
        M_tg[(16u + r) * STR + (c0 + 0u)] = t0;
        M_tg[(16u + r) * STR + (c0 + 1u)] = t1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Scale lower-tri M_tg -> T_tg (2KB half) with t_max
    float t_lm = 0.0f;
    for (uint it = 0u; it < 8u; ++it) {
        const uint idx = it * 128u + tid;
        const uint r = idx >> 5, c = idx & 31u;
        if (c <= r) t_lm = max(t_lm, abs(M_tg[r * STR + c]));
    }
    const float t_max = tg_max128(t_lm, sm_tg, sgid, lane);
    const float inv_tm = (t_max > 1e-30f) ? (1.0f / t_max) : 0.0f;
    for (uint it = 0u; it < 8u; ++it) {
        const uint idx = it * 128u + tid;
        const uint r = idx >> 5, c = idx & 31u;
        T_tg[idx] = (c <= r) ? half(M_tg[r * STR + c] * inv_tm) : half(0.0h);
    }

    // 5. Stage K_beta in KV_tg (8KB) + write Kdec_h; compute W = T_tg @ KV_tg -> W_h
    device const half4* Kh4 = reinterpret_cast<device const half4*>(K_h);
    device half4* Kd4 = reinterpret_cast<device half4*>(Kdec_h);
    threadgroup half4* KV4 = reinterpret_cast<threadgroup half4*>(KV_tg);
    const float g_end_log = G_tg[31];
    for (uint it = 0u; it < 8u; ++it) {
        const uint idx4 = it * 128u + tid;
        const uint t = idx4 >> 5;
        const float4 kv = float4(Kh4[idx4]);
        KV4[idx4] = half4(kv * (beta_tg[t] * exp_G_tg[t]));
        Kd4[idx4] = half4(kv * exp(g_end_log - G_tg[t]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tT  = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(T_tg,  dextents<int32_t, 2>(32, 32));
    auto tKV = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(KV_tg, dextents<int32_t, 2>(128, 32));
    auto tW  = tensor<device half, dextents<int32_t, 2>, tensor_inline>(W_h, dextents<int32_t, 2>(128, 32));
    auto tU  = tensor<device half, dextents<int32_t, 2>, tensor_inline>(U_h, dextents<int32_t, 2>(128, 32));
    constexpr auto desc = matmul2d_descriptor(32, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(tT), decltype(tKV), float>();
    auto out = op.template get_destination_cooperative_tensor<decltype(tT), decltype(tKV), half>();

    op.run(tT, tKV, acc);
    float wm_l = 0.0f;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) wm_l = max(wm_l, abs(acc[i]));
    const float wm = tg_max128(wm_l, sm_tg, sgid, lane);
    const float inv_wm = (wm > 1e-30f) ? (1.0f / wm) : 0.0f;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) out[i] = half(acc[i] * inv_wm);
    out.store(tW);

    // 6. Stage V_beta in KV_tg (8KB); compute U = T_tg @ KV_tg -> U_h
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint it = 0u; it < 8u; ++it) {
        const uint idx4 = it * 128u + tid;
        const uint t = idx4 >> 5, c4 = idx4 & 31u;
        if (t < len) {
            device const half4* vp = reinterpret_cast<device const half4*>(
                qkv_conv + ulong(m0 + t) * conv_dim + 2u * kd + hv * 128u);
            KV4[idx4] = half4(float4(vp[c4]) * beta_tg[t]);
        } else {
            KV4[idx4] = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    op.run(tT, tKV, acc);
    float um_l = 0.0f;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) um_l = max(um_l, abs(acc[i]));
    const float um = tg_max128(um_l, sm_tg, sgid, lane);
    const float inv_um = (um > 1e-30f) ? (1.0f / um) : 0.0f;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) out[i] = half(acc[i] * inv_um);
    out.store(tU);

    if (tid == 0u) ws.meta[idx_v] = float4(t_max * wm, t_max * um, exp_G_tg[31], 0.0f);
}

// Kernel 3: Register-resident FP32 S_acc + pure-TG S_tg(8KB) + U_tg(2KB) + Y_tg(4KB).
// grid = (nv * 4, 1, 1) = 192 TGs (BV=32 dv rows/TG), tg = (128, 1, 1).
// ZERO mem_device barriers inside the chunk loop! ZERO S_pool traffic between chunks!
kernel void gdn_wy32_rec_q35(
    device half*               ws_base [[buffer(0)]],
    device float*              y_out   [[buffer(1)]],
    device float*              S_pool  [[buffer(2)]],
    constant Q35GdnWy32Params& p       [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const uint hv = tgid.x >> 2, slice = tgid.x & 3u;
    if (hv >= p.nv || p.n_ch == 0u) return;
    const uint r0 = slice * 32u;
    const uint hk = hv / (p.nv / p.nk);
    const uint vd = p.nv * 128u;
    const float inv_s = rsqrt(128.0f);

    const ulong slot_st  = ulong(p.nv) * 16384ul;
    const ulong tile_off = ulong(hv) * 16384ul + ulong(r0) * 128ul;
    device const float* S_in_tile = S_pool + ulong(p.s_in)  * slot_st + tile_off;
    device float*      S_out_tile = S_pool + ulong(p.s_out) * slot_st + tile_off;

    Wy32Ws ws = wy32_ws_ptrs(ws_base, p.nk, p.nv);

    threadgroup half  S_tg[32 * 128]; // 8192 B
    threadgroup half  U_tg[32 * 32];  // 2048 B
    threadgroup float Y_tg[32 * 32];  // 4096 B
    threadgroup float Gexp_tg[32];    //  128 B
    threadgroup float sm_tg[4];       //   16 B -> total 14480 B (28960 B <= 32768 B @ 2x)

    auto tStg = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(S_tg, dextents<int32_t, 2>(128, 32));
    auto tUtg = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(U_tg, dextents<int32_t, 2>(32, 32));
    auto tK0  = tensor<device half, dextents<int32_t, 2>, tensor_inline>(ws.Kdec, dextents<int32_t, 2>(128, 32));

    constexpr auto desc_nt = matmul2d_descriptor(32, 32, 128, false, true,  false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_nn = matmul2d_descriptor(32, 32, 32,  false, false, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_tn = matmul2d_descriptor(32, 128, 32, true,  false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_nt, execution_simdgroups<4>> op_nt;
    matmul2d<desc_nn, execution_simdgroups<4>> op_nn;
    matmul2d<desc_tn, execution_simdgroups<4>> op_tn;

    // Load S_in_tile ONCE into persistent FP32 cooperative tensor S_acc (32 floats/thread) + stage S_tg
    auto S_acc = op_tn.template get_destination_cooperative_tensor<decltype(tUtg), decltype(tK0), float>();
    float s_lm0 = 0.0f;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < S_acc.get_capacity(); ++i) {
        if (S_acc.is_valid_element(i)) {
            auto idx = S_acc.get_multidimensional_index(i);
            const float sv = S_in_tile[uint(idx[1]) * 128u + uint(idx[0])];
            S_acc[i] = sv;
            s_lm0 = max(s_lm0, abs(sv));
        }
    }
    float s_max = tg_max128(s_lm0, sm_tg, sgid, lane);
    {
        const float inv_sm = (s_max > 1e-30f) ? (1.0f / s_max) : 0.0f;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < S_acc.get_capacity(); ++i) {
            if (S_acc.is_valid_element(i)) {
                auto idx = S_acc.get_multidimensional_index(i);
                S_tg[uint(idx[1]) * 128u + uint(idx[0])] = half(S_acc[i] * inv_sm);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint ch = 0u; ch < p.n_ch; ++ch) {
        const uint m0  = p.m_off + ch * WY32_C;
        const uint len = min(WY32_C, p.mb_len - ch * WY32_C);
        const ulong idx_qk = ulong(ch) * p.nk + hk;
        const ulong idx_v  = ulong(ch) * p.nv + hv;

        const float4 mt = ws.meta[idx_v];
        const float w_scale = mt.x, u0_scale = mt.y, g_end = mt.z;
        if (tid < 32u) Gexp_tg[tid] = ws.Gexp[idx_v * 32ul + tid];

        device half* Q_h    = ws.Q    + idx_qk * 4096ul;
        device half* W_h    = ws.W    + idx_v  * 4096ul;
        device half* U_h    = ws.U    + idx_v  * 4096ul;
        device half* P_h    = ws.P    + idx_v  * 1024ul;
        device half* Kdec_h = ws.Kdec + idx_v  * 4096ul;

        auto tQ    = tensor<device half, dextents<int32_t, 2>, tensor_inline>(Q_h,    dextents<int32_t, 2>(128, 32));
        auto tW    = tensor<device half, dextents<int32_t, 2>, tensor_inline>(W_h,    dextents<int32_t, 2>(128, 32));
        auto tP    = tensor<device half, dextents<int32_t, 2>, tensor_inline>(P_h,    dextents<int32_t, 2>(32, 32));
        auto tKdec = tensor<device half, dextents<int32_t, 2>, tensor_inline>(Kdec_h, dextents<int32_t, 2>(128, 32));

        // 1. U_corr = U - W @ S_tg^T -> U_tg (2KB TG)
        auto acc_ws = op_nt.template get_destination_cooperative_tensor<decltype(tW), decltype(tStg), float>();
        op_nt.run(tW, tStg, acc_ws);
        const float ws_sc = w_scale * s_max;
        float lm = 0.0f;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc_ws.get_capacity(); ++i) {
            if (acc_ws.is_valid_element(i)) {
                auto idx = acc_ws.get_multidimensional_index(i);
                const uint n = uint(idx[0]), m = uint(idx[1]);
                const float uv = fma(-acc_ws[i], ws_sc, float(U_h[m * 128u + r0 + n]) * u0_scale);
                acc_ws[i] = uv;
                lm = max(lm, abs(uv));
            }
        }
        const float u_max = tg_max128(lm, sm_tg, sgid, lane);
        const float inv_um = (u_max > 1e-30f) ? (1.0f / u_max) : 0.0f;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc_ws.get_capacity(); ++i) {
            if (acc_ws.is_valid_element(i)) {
                auto idx = acc_ws.get_multidimensional_index(i);
                U_tg[uint(idx[1]) * 32u + uint(idx[0])] = half(acc_ws[i] * inv_um);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Output Y = Q @ S_tg^T * (inv_s*s_max*exp(G_m)) + P @ U_tg * (inv_s*u_max) in Y_tg (4KB TG)
        auto acc_qs = op_nt.template get_destination_cooperative_tensor<decltype(tQ), decltype(tStg), float>();
        op_nt.run(tQ, tStg, acc_qs);
        const float qs_base = inv_s * s_max;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc_qs.get_capacity(); ++i) {
            if (acc_qs.is_valid_element(i)) {
                auto idx = acc_qs.get_multidimensional_index(i);
                const uint n = uint(idx[0]), m = uint(idx[1]);
                Y_tg[m * 32u + n] = acc_qs[i] * (qs_base * Gexp_tg[m]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto acc_pu = op_nn.template get_destination_cooperative_tensor<decltype(tP), decltype(tUtg), float>();
        op_nn.run(tP, tUtg, acc_pu);
        const float pu_sc = inv_s * u_max;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc_pu.get_capacity(); ++i) {
            if (acc_pu.is_valid_element(i)) {
                auto idx = acc_pu.get_multidimensional_index(i);
                Y_tg[uint(idx[1]) * 32u + uint(idx[0])] += acc_pu[i] * pu_sc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Coalesced float4 write Y_tg -> y_out (only 2 float4 stores/thread!)
        threadgroup const float4* Y4 = reinterpret_cast<threadgroup const float4*>(Y_tg);
        for (uint it = 0u; it < 2u; ++it) {
            const uint idx4 = it * 128u + tid;
            const uint t = idx4 >> 3, c4 = idx4 & 7u;
            if (t < len) {
                reinterpret_cast<device float4*>(y_out + ulong(m0 + t) * vd + ulong(hv) * 128u + r0)[c4] = Y4[idx4];
            }
        }

        // 3. In-place register state update: S_acc = g_end * S_acc + u_max * (U_tg^T @ K_dec)
        float s_lm = 0.0f;
        if (u_max > 1e-15f && (g_end * s_max) < 1e15f * u_max) {
            const float pre_sc = g_end * inv_um;
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < S_acc.get_capacity(); ++i)
                if (S_acc.is_valid_element(i)) S_acc[i] *= pre_sc;
            op_tn.run(tUtg, tKdec, S_acc);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < S_acc.get_capacity(); ++i) {
                if (S_acc.is_valid_element(i)) {
                    const float sv = S_acc[i] * u_max;
                    S_acc[i] = sv;
                    s_lm = max(s_lm, abs(sv));
                }
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < S_acc.get_capacity(); ++i) {
                if (S_acc.is_valid_element(i)) {
                    const float sv = S_acc[i] * g_end;
                    S_acc[i] = sv;
                    s_lm = max(s_lm, abs(sv));
                }
            }
        }
        if (ch + 1u < p.n_ch) {
            s_max = tg_max128(s_lm, sm_tg, sgid, lane);
            const float inv_sm = (s_max > 1e-30f) ? (1.0f / s_max) : 0.0f;
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < S_acc.get_capacity(); ++i) {
                if (S_acc.is_valid_element(i)) {
                    auto idx = S_acc.get_multidimensional_index(i);
                    S_tg[uint(idx[1]) * 128u + uint(idx[0])] = half(S_acc[i] * inv_sm);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Write final FP32 S_acc ONCE to S_pool!
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < S_acc.get_capacity(); ++i) {
        if (S_acc.is_valid_element(i)) {
            auto idx = S_acc.get_multidimensional_index(i);
            S_out_tile[uint(idx[1]) * 128u + uint(idx[0])] = S_acc[i];
        }
    }
}
