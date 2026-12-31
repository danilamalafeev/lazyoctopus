#include <metal_stdlib>
using namespace metal;

// -----------------------------------------------------------------------------
// PrismML Ternary-Bonsai 2 / 2.5 (prism_hadamard_qwen35) Metal kernels
// Supports: FWHT (block 512 / 1024), symmetric 2-bit g128 GEMV (M=1..4),
//           Gated DeltaNet (conv1d k=4 + L2 norm + delta state + RMSNormGated),
//           gated Full Attention (hd=256, partial RoPE=64, sigmoid gate),
//           Hadamard g128 embedding & 248k LM head + fused TG argmax.
// -----------------------------------------------------------------------------

struct Q35LinearParams { uint M, N, K, num_g; };
struct Q35NormParams   { uint M, D; float eps; uint pad; };
struct Q35FwhtParams   { uint M, D, block, inverse; float inv_sqrt_b; uint p0, p1, p2; };
struct Q35GdnParams    { uint M, nk, nv, dk, dv, conv_k; float eps; uint pad; };
struct Q35AttnParams   { uint M, nh, nkv, hd, rotary_dim, pos, max_seq, pad; float eps, theta, scale, pad2; };

// 1. 1-barrier SIMD+Register Block FWHT (B=512 -> 128T, B=1024 -> 256T; 4 elems/thread)
//    forward (inverse==0): FWHT(x * signs) / sqrt(B)
//    inverse (inverse==1): (FWHT(x) / sqrt(B)) * signs
kernel void fwht_block_f16(
    device const half*      X       [[buffer(0)]],
    device const half*      signs   [[buffer(1)]],
    device half*            Out     [[buffer(2)]],
    device float*           grp_sum [[buffer(3)]],
    constant Q35FwhtParams& p       [[buffer(4)]],
    uint2                   tgid    [[threadgroup_position_in_grid]],
    uint                    tid     [[thread_index_in_threadgroup]],
    uint                    sg      [[simdgroup_index_in_threadgroup]],
    uint                    lane    [[thread_index_in_simdgroup]]
) {
    const uint b_idx = tgid.x, m = tgid.y, B = p.block;
    if (m >= p.M || (b_idx + 1u) * B > p.D || (B != 512u && B != 1024u)) return;
    const ulong off4 = (ulong(m) * p.D + b_idx * B) >> 2;
    const uint  soff4 = (b_idx * B) >> 2;
    device const half4* x4 = reinterpret_cast<device const half4*>(X) + off4;
    device const half4* g4 = reinterpret_cast<device const half4*>(signs) + soff4;
    device half4*       o4 = reinterpret_cast<device half4*>(Out) + off4;

    float4 v = float4(x4[tid]);
    if (p.inverse == 0u) v *= float4(g4[tid]);
    // 2 in-register stages (stride 1, 2)
    float a0 = v.x + v.y, b0 = v.x - v.y, a1 = v.z + v.w, b1 = v.z - v.w;
    v = float4(a0 + a1, b0 + b1, a0 - a1, b0 - b1);
    // 5 in-warp SIMD stages (stride 4..64) -> each SG holds a 128-elem FWHT block!
    #pragma clang loop unroll(full)
    for (uint d = 1u; d < 32u; d <<= 1) {
        const float4 o = simd_shuffle_xor(v, d);
        v = ((lane & d) == 0u) ? (v + o) : (o - v);
    }

    threadgroup float4 s[256];
    s[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Remaining cross-SG stages: 2 stages for B=512 (4 SGs), 3 stages for B=1024 (8 SGs)
    if (B == 512u) {
        float4 t0 = s[lane], t1 = s[32u + lane], t2 = s[64u + lane], t3 = s[96u + lane];
        float4 u0 = t0 + t1, u1 = t0 - t1, u2 = t2 + t3, u3 = t2 - t3;
        float4 r = (sg == 0u) ? (u0 + u2) : (sg == 1u) ? (u1 + u3) : (sg == 2u) ? (u0 - u2) : (u1 - u3);
        r *= p.inv_sqrt_b;
        if (p.inverse != 0u) r *= float4(g4[tid]);
        const half4 hr = half4(r);
        o4[tid] = hr;
        if (p.inverse == 0u) {
            const float gs = simd_sum(float(hr.x + hr.y) + float(hr.z + hr.w));
            if (lane == 0u) grp_sum[ulong(m) * (p.D >> 7) + b_idx * (B >> 7) + sg] = gs;
        }
    } else {
        float4 t[8];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) t[k] = s[k * 32u + lane];
        // Cross-SG FWHT of size 8 (direct butterfly on this SG's row `sg`)
        #pragma clang loop unroll(full)
        for (uint h = 1u; h < 8u; h <<= 1) {
            float4 nxt[8];
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) {
                nxt[k] = ((k & h) == 0u) ? (t[k] + t[k ^ h]) : (t[k ^ h] - t[k]);
            }
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) t[k] = nxt[k];
        }
        float4 r = t[sg] * p.inv_sqrt_b;
        if (p.inverse != 0u) r *= float4(g4[tid]);
        const half4 hr = half4(r);
        o4[tid] = hr;
        if (p.inverse == 0u) {
            const float gs = simd_sum(float(hr.x + hr.y) + float(hr.z + hr.w));
            if (lane == 0u) grp_sum[ulong(m) * (p.D >> 7) + b_idx * (B >> 7) + sg] = gs;
        }
    }
}

// 2. RMSNorm (and fused residual_add + RMSNorm + optional FWHT!)
kernel void rmsnorm_f16_q35(
    device const half*      X   [[buffer(0)]],
    device const half*      W   [[buffer(1)]],
    device half*            Out [[buffer(2)]],
    constant Q35NormParams& p   [[buffer(3)]],
    uint                    tid [[thread_index_in_threadgroup]],
    uint                    sg  [[simdgroup_index_in_threadgroup]],
    uint                    ln  [[thread_index_in_simdgroup]],
    uint                    row [[threadgroup_position_in_grid]]
) {
    if (row >= p.M) return;
    const uint d4 = p.D >> 2;
    device const half4* x4 = reinterpret_cast<device const half4*>(X + ulong(row) * p.D);
    device const half4* w4 = reinterpret_cast<device const half4*>(W);
    device half4*       o4 = reinterpret_cast<device half4*>(Out + ulong(row) * p.D);
    float ss = 0.0f;
    {
        uint i = tid;
        // 4x batched loads (same accumulation order i, i+128, i+256, i+384)
        for (; i + 384u < d4; i += 512u) {
            const float4 a = float4(x4[i]);          const float4 b = float4(x4[i + 128u]);
            const float4 c = float4(x4[i + 256u]);   const float4 d = float4(x4[i + 384u]);
            ss += dot(a, a); ss += dot(b, b); ss += dot(c, c); ss += dot(d, d);
        }
        for (; i < d4; i += 128u) { float4 xv = float4(x4[i]); ss += dot(xv, xv); }
    }
    threadgroup float sr[4];
    float sv = simd_sum(ss);
    if (ln == 0u) sr[sg] = sv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) sr[0] = rsqrt(((sr[0] + sr[1]) + (sr[2] + sr[3])) / float(p.D) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float ir = sr[0];
    {
        uint i = tid;
        for (; i + 384u < d4; i += 512u) {
            const float4 xa = float4(x4[i]),        wa = float4(w4[i]);
            const float4 xb = float4(x4[i + 128u]), wb = float4(w4[i + 128u]);
            const float4 xc = float4(x4[i + 256u]), wc = float4(w4[i + 256u]);
            const float4 xd = float4(x4[i + 384u]), wd = float4(w4[i + 384u]);
            o4[i]        = half4(xa * ir * wa);
            o4[i + 128u] = half4(xb * ir * wb);
            o4[i + 256u] = half4(xc * ir * wc);
            o4[i + 384u] = half4(xd * ir * wd);
        }
        for (; i < d4; i += 128u) o4[i] = half4(float4(x4[i]) * ir * float4(w4[i]));
    }
}

kernel void fused_add_rmsnorm_f16_q35(
    device half*            Y   [[buffer(0)]],
    device const half*      R   [[buffer(1)]],
    device const half*      W   [[buffer(2)]],
    device half*            Out [[buffer(3)]],
    constant Q35NormParams& p   [[buffer(4)]],
    uint                    tid [[thread_index_in_threadgroup]],
    uint                    sg  [[simdgroup_index_in_threadgroup]],
    uint                    ln  [[thread_index_in_simdgroup]],
    uint                    row [[threadgroup_position_in_grid]]
) {
    if (row >= p.M) return;
    const uint d4 = p.D >> 2;
    device half4*       y4 = reinterpret_cast<device half4*>(Y + ulong(row) * p.D);
    device const half4* r4 = reinterpret_cast<device const half4*>(R + ulong(row) * p.D);
    device const half4* w4 = reinterpret_cast<device const half4*>(W);
    device half4*       o4 = reinterpret_cast<device half4*>(Out + ulong(row) * p.D);
    float ss = 0.0f;
    {
        uint i = tid;
        for (; i + 384u < d4; i += 512u) {
            const float4 sa = float4(y4[i]) + float4(r4[i]);
            const float4 sb = float4(y4[i + 128u]) + float4(r4[i + 128u]);
            const float4 sc = float4(y4[i + 256u]) + float4(r4[i + 256u]);
            const float4 sd = float4(y4[i + 384u]) + float4(r4[i + 384u]);
            y4[i] = half4(sa); y4[i + 128u] = half4(sb);
            y4[i + 256u] = half4(sc); y4[i + 384u] = half4(sd);
            ss += dot(sa, sa); ss += dot(sb, sb); ss += dot(sc, sc); ss += dot(sd, sd);
        }
        for (; i < d4; i += 128u) {
            const float4 s = float4(y4[i]) + float4(r4[i]);
            y4[i] = half4(s);
            ss += dot(s, s);
        }
    }
    threadgroup float sr[4];
    float sv = simd_sum(ss);
    if (ln == 0u) sr[sg] = sv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) sr[0] = rsqrt(((sr[0] + sr[1]) + (sr[2] + sr[3])) / float(p.D) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float ir = sr[0];
    {
        uint i = tid;
        for (; i + 384u < d4; i += 512u) {
            const float4 ya = float4(y4[i]),        wa = float4(w4[i]);
            const float4 yb = float4(y4[i + 128u]), wb = float4(w4[i + 128u]);
            const float4 yc = float4(y4[i + 256u]), wc = float4(w4[i + 256u]);
            const float4 yd = float4(y4[i + 384u]), wd = float4(w4[i + 384u]);
            o4[i]        = half4(ya * ir * wa);
            o4[i + 128u] = half4(yb * ir * wb);
            o4[i + 256u] = half4(yc * ir * wc);
            o4[i + 384u] = half4(yd * ir * wd);
        }
        for (; i < d4; i += 128u) o4[i] = half4(float4(y4[i]) * ir * float4(w4[i]));
    }
}

// 3. Small dense FP16 matvec/matmul for GDN in_proj_a & in_proj_b ([nv, D])
kernel void dense_matvec_f16_q35(
    device const half*     X   [[buffer(0)]], // [M, K]
    device const half*     W   [[buffer(1)]], // [N, K]
    device half*           Y   [[buffer(2)]], // [M, N]
    constant Q35LinearParams& p [[buffer(3)]],
    uint2                  tg  [[threadgroup_position_in_grid]],
    uint                   sg  [[simdgroup_index_in_threadgroup]],
    uint                   ln  [[thread_index_in_simdgroup]]
) {
    const uint n = tg.x * 4u + sg;
    const uint m = tg.y;
    if (m >= p.M || n >= p.N) return;
    const uint k4 = p.K >> 2;
    device const half4* x4 = reinterpret_cast<device const half4*>(X + ulong(m) * p.K);
    device const half4* w4 = reinterpret_cast<device const half4*>(W + ulong(n) * p.K);
    float acc = 0.0f;
    for (uint i = ln; i < k4; i += 32u) acc += dot(float4(x4[i]), float4(w4[i]));
    const float s = simd_sum(acc);
    if (ln == 0u) Y[ulong(m) * p.N + n] = half(s);
}

// 3b. Fused pair of GDN in_proj_a & in_proj_b ([nv, D]) in one dispatch.
// Grid: ((N+3)/4, M, 2); tg.z selects (W0,Y0) vs (W1,Y1). Exact same per-row dot
// order and 32-lane simd_sum as dense_matvec_f16_q35 -> bitwise identical outputs.
kernel void dense_matvec2_f16_q35(
    device const half*     X   [[buffer(0)]], // [M, K]
    device const half*     W0  [[buffer(1)]], // [N, K]
    device const half*     W1  [[buffer(2)]], // [N, K]
    device half*           Y0  [[buffer(3)]], // [M, N]
    device half*           Y1  [[buffer(4)]], // [M, N]
    constant Q35LinearParams& p [[buffer(5)]],
    uint3                  tg  [[threadgroup_position_in_grid]],
    uint                   sg  [[simdgroup_index_in_threadgroup]],
    uint                   ln  [[thread_index_in_simdgroup]]
) {
    const uint n = tg.x * 4u + sg;
    const uint m = tg.y;
    if (m >= p.M || n >= p.N) return;
    const bool second = (tg.z != 0u);
    device const half* W = second ? W1 : W0;
    device half*       Y = second ? Y1 : Y0;
    const uint k4 = p.K >> 2;
    device const half4* x4 = reinterpret_cast<device const half4*>(X + ulong(m) * p.K);
    device const half4* w4 = reinterpret_cast<device const half4*>(W + ulong(n) * p.K);
    float acc = 0.0f;
    uint i = ln;
    // 4x batched loads to overlap global-load latency; accumulation order is
    // identical to the scalar loop (i, i+32, i+64, i+96) -> bitwise same acc.
    for (; i + 96u < k4; i += 128u) {
        const float4 xa = float4(x4[i]);       const float4 wa = float4(w4[i]);
        const float4 xb = float4(x4[i + 32u]); const float4 wb = float4(w4[i + 32u]);
        const float4 xc = float4(x4[i + 64u]); const float4 wc = float4(w4[i + 64u]);
        const float4 xd = float4(x4[i + 96u]); const float4 wd = float4(w4[i + 96u]);
        acc += dot(xa, wa);
        acc += dot(xb, wb);
        acc += dot(xc, wc);
        acc += dot(xd, wd);
    }
    for (; i < k4; i += 32u) acc += dot(float4(x4[i]), float4(w4[i]));
    const float s = simd_sum(acc);
    if (ln == 0u) Y[ulong(m) * p.N + n] = half(s);
}

// 3c. Row-blocked variant: 4 n-rows per SIMD group sharing the X half4 loads across rows.
// Same per-row half4 accumulation order and 32-lane simd_sum as dense_matvec2_f16_q35
// -> bitwise identical outputs (host guarantees N % 16 == 0).
kernel void dense_matvec2_b4_f16_q35(
    device const half*     X   [[buffer(0)]], // [M, K]
    device const half*     W0  [[buffer(1)]], // [N, K]
    device const half*     W1  [[buffer(2)]], // [N, K]
    device half*           Y0  [[buffer(3)]], // [M, N]
    device half*           Y1  [[buffer(4)]], // [M, N]
    constant Q35LinearParams& p [[buffer(5)]],
    uint3                  tg  [[threadgroup_position_in_grid]],
    uint                   sg  [[simdgroup_index_in_threadgroup]],
    uint                   ln  [[thread_index_in_simdgroup]]
) {
    const uint n0 = tg.x * 16u + sg * 4u;
    const uint m = tg.y;
    if (m >= p.M) return;
    const bool second = (tg.z != 0u);
    device const half* W = second ? W1 : W0;
    device half*       Y = second ? Y1 : Y0;
    const uint k4 = p.K >> 2;
    const ulong ws = ulong(k4);
    device const half4* x4 = reinterpret_cast<device const half4*>(X + ulong(m) * p.K);
    device const half4* w0 = reinterpret_cast<device const half4*>(W + ulong(n0) * p.K);
    device const half4* w1 = w0 + ws;
    device const half4* w2 = w1 + ws;
    device const half4* w3 = w2 + ws;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    uint i = ln;
    for (; i + 96u < k4; i += 128u) {
        const float4 xa = float4(x4[i]);        const float4 xb = float4(x4[i + 32u]);
        const float4 xc = float4(x4[i + 64u]);  const float4 xd = float4(x4[i + 96u]);
        a0 += dot(xa, float4(w0[i])); a0 += dot(xb, float4(w0[i + 32u]));
        a0 += dot(xc, float4(w0[i + 64u])); a0 += dot(xd, float4(w0[i + 96u]));
        a1 += dot(xa, float4(w1[i])); a1 += dot(xb, float4(w1[i + 32u]));
        a1 += dot(xc, float4(w1[i + 64u])); a1 += dot(xd, float4(w1[i + 96u]));
        a2 += dot(xa, float4(w2[i])); a2 += dot(xb, float4(w2[i + 32u]));
        a2 += dot(xc, float4(w2[i + 64u])); a2 += dot(xd, float4(w2[i + 96u]));
        a3 += dot(xa, float4(w3[i])); a3 += dot(xb, float4(w3[i + 32u]));
        a3 += dot(xc, float4(w3[i + 64u])); a3 += dot(xd, float4(w3[i + 96u]));
    }
    for (; i < k4; i += 32u) {
        const float4 xv = float4(x4[i]);
        a0 += dot(xv, float4(w0[i])); a1 += dot(xv, float4(w1[i]));
        a2 += dot(xv, float4(w2[i])); a3 += dot(xv, float4(w3[i]));
    }
    const float s0 = simd_sum(a0), s1 = simd_sum(a1), s2 = simd_sum(a2), s3 = simd_sum(a3);
    if (ln == 0u) {
        device half* yrow = Y + ulong(m) * p.N + n0;
        yrow[0] = half(s0); yrow[1] = half(s1); yrow[2] = half(s2); yrow[3] = half(s3);
    }
}

// 4. SwiGLU for fused Gate+Up [M, 2 * D_ff] -> [M, D_ff]
kernel void swiglu_f16_q35(
    device const half* GU  [[buffer(0)]],
    device half*       Out [[buffer(1)]],
    constant uint2&    p   [[buffer(2)]], // .x=M, .y=D_ff
    uint2              gid [[thread_position_in_grid]]
) {
    const uint d = gid.x, m = gid.y;
    if (m >= p.x || d >= p.y) return;
    const ulong row_in = ulong(m) * (2u * p.y);
    const float g = float(GU[row_in + d]);
    const float u = float(GU[row_in + p.y + d]);
    Out[ulong(m) * p.y + d] = half((g / (1.0f + exp(-g))) * u);
}

// 4b. Fused SwiGLU(gate,up) + forward block FWHT (down_proj input) in one dispatch.
// Grid: (D/B, M), tg (B/4) threads. Output and group sums are bitwise identical to
// swiglu_f16_q35 followed by fwht_block_f16(inverse=0) (same per-element math, same
// butterfly order, same signs and grp_sum layout).
kernel void swiglu_fwht_block_f16(
    device const half*      GU       [[buffer(0)]], // [M, 2*Dff]
    device const half*      signs    [[buffer(1)]], // [Dff]
    device half*            Out      [[buffer(2)]], // [M, Dff]
    device float*           grp_sum  [[buffer(3)]], // [M, Dff/128]
    constant Q35FwhtParams& p        [[buffer(4)]], // D = Dff, block = had_block
    uint2                   tgid     [[threadgroup_position_in_grid]],
    uint                    tid      [[thread_index_in_threadgroup]],
    uint                    sg       [[simdgroup_index_in_threadgroup]],
    uint                    lane     [[thread_index_in_simdgroup]]
) {
    const uint b_idx = tgid.x, m = tgid.y, B = p.block, D = p.D;
    if (m >= p.M || (b_idx + 1u) * B > D || (B != 512u && B != 1024u)) return;
    const ulong off4 = (ulong(m) * D + b_idx * B) >> 2;
    const uint  soff4 = (b_idx * B) >> 2;
    device const half* gu_row = GU + ulong(m) * (2u * D) + b_idx * B;
    half hv[4];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        const uint d = tid * 4u + j;
        const float g = float(gu_row[d]);
        const float u = float(gu_row[D + d]);
        hv[j] = half((g / (1.0f + exp(-g))) * u);
    }
    device const half4* g4 = reinterpret_cast<device const half4*>(signs) + soff4;
    device half4*       o4 = reinterpret_cast<device half4*>(Out) + off4;
    float4 v = float4(half4(hv[0], hv[1], hv[2], hv[3]));
    v *= float4(g4[tid]);
    float a0 = v.x + v.y, b0 = v.x - v.y, a1 = v.z + v.w, b1 = v.z - v.w;
    v = float4(a0 + a1, b0 + b1, a0 - a1, b0 - b1);
    #pragma clang loop unroll(full)
    for (uint d = 1u; d < 32u; d <<= 1) {
        const float4 o = simd_shuffle_xor(v, d);
        v = ((lane & d) == 0u) ? (v + o) : (o - v);
    }
    threadgroup float4 s[256];
    s[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (B == 512u) {
        float4 t0 = s[lane], t1 = s[32u + lane], t2 = s[64u + lane], t3 = s[96u + lane];
        float4 u0 = t0 + t1, u1 = t0 - t1, u2 = t2 + t3, u3 = t2 - t3;
        float4 r = (sg == 0u) ? (u0 + u2) : (sg == 1u) ? (u1 + u3) : (sg == 2u) ? (u0 - u2) : (u1 - u3);
        r *= p.inv_sqrt_b;
        const half4 hr = half4(r);
        o4[tid] = hr;
        const float gs = simd_sum(float(hr.x + hr.y) + float(hr.z + hr.w));
        if (lane == 0u) grp_sum[ulong(m) * (D >> 7) + b_idx * (B >> 7) + sg] = gs;
    } else {
        float4 t[8];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) t[k] = s[k * 32u + lane];
        #pragma clang loop unroll(full)
        for (uint h = 1u; h < 8u; h <<= 1) {
            float4 nxt[8];
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) {
                nxt[k] = ((k & h) == 0u) ? (t[k] + t[k ^ h]) : (t[k ^ h] - t[k]);
            }
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) t[k] = nxt[k];
        }
        float4 r = t[sg] * p.inv_sqrt_b;
        const half4 hr = half4(r);
        o4[tid] = hr;
        const float gs = simd_sum(float(hr.x + hr.y) + float(hr.z + hr.w));
        if (lane == 0u) grp_sum[ulong(m) * (D >> 7) + b_idx * (B >> 7) + sg] = gs;
    }
}

// 4c. Fused {optional RMSNorm(+residual)} + block-1024 FWHT + row-wise INT8 quantization.
// One TG (256 threads) per row; block-1024 FWHT results are held in threadgroup memory
// (up to 13 blocks) or per-thread registers (remaining blocks) so the intermediate
// half buffer never round-trips through global memory. All arithmetic (norm reduction
// order, butterfly order, absmax, scale_h, rint/clamp) is bitwise identical to the
// separate rmsnorm/fused_add_rmsnorm -> fwht_block_f16 -> q35_quantize_x_row_int8 chain.
// MODE: 0 = FWHT(X)+quant, 1 = rpmnorm/RMSNorm(X[,R])+FWHT+quant, 2 = SwiGLU(GU)+FWHT+quant.
// flags: bit0 = add residual (MODE 1), bit1 = write NormOut (MODE 1).
struct Q35FusedParams { uint M, D, flags, pad; float inv_sqrt_b, eps, pad2, pad3; };

inline half4 q35_fwht_b1024_h4(float4 v, threadgroup float4* s, uint tid, uint sg, uint lane, float inv_sqrt_b) {
    float a0 = v.x + v.y, b0 = v.x - v.y, a1 = v.z + v.w, b1 = v.z - v.w;
    v = float4(a0 + a1, b0 + b1, a0 - a1, b0 - b1);
    #pragma clang loop unroll(full)
    for (uint d = 1u; d < 32u; d <<= 1) {
        const float4 o = simd_shuffle_xor(v, d);
        v = ((lane & d) == 0u) ? (v + o) : (o - v);
    }
    s[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 t[8];
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 8u; ++k) t[k] = s[k * 32u + lane];
    #pragma clang loop unroll(full)
    for (uint h = 1u; h < 8u; h <<= 1) {
        float4 nxt[8];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k)
            nxt[k] = ((k & h) == 0u) ? (t[k] + t[k ^ h]) : (t[k ^ h] - t[k]);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) t[k] = nxt[k];
    }
    const float4 r = t[sg] * inv_sqrt_b;
    return half4(r);
}

template <int MODE, int NB, int NB_TG>
inline void q35_fused_fwht_quant_impl(
    device half* X, device const half* R, device const half* Wn, device const half* signs,
    device int8_t* Xq, device half* SX, device float* gs, device half* NormOut,
    constant Q35FusedParams& p, threadgroup float4* s, threadgroup half4* res,
    threadgroup float* red, uint m, uint tid, uint sg, uint lane
) {
    const uint D = p.D;
    half4 rreg[NB - NB_TG > 0 ? NB - NB_TG : 1];
    if (MODE == 1) {
        const bool add_res = (p.flags & 1u) != 0u;
        const bool keep_norm = (p.flags & 2u) != 0u;
        constexpr uint KSTEP = uint(NB) * 2u;
        device const half4* x4 = reinterpret_cast<device const half4*>(X + ulong(m) * D);
        device const half4* r4 = reinterpret_cast<device const half4*>(R + ulong(m) * D);
        device half4* y4 = reinterpret_cast<device half4*>(X + ulong(m) * D);
        if (tid < 128u) {
            float ss = 0.0f;
            for (uint k = 0u; k < KSTEP; ++k) {
                const uint idx = tid + 128u * k;
                const half4 xh = x4[idx];
                if (add_res) {
                    const float4 sa = float4(xh) + float4(r4[idx]);
                    const half4 sq = half4(sa);
                    y4[idx] = sq;
                    res[idx] = sq;
                    ss += dot(sa, sa);
                } else {
                    res[idx] = xh;
                    const float4 xv = float4(xh);
                    ss += dot(xv, xv);
                }
            }
            const float sv = simd_sum(ss);
            if (lane == 0u) red[sg] = sv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) red[0] = rsqrt(((red[0] + red[1]) + (red[2] + red[3])) / float(D) + p.eps);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 128u) {
            const float ir = red[0];
            device const half4* w4 = reinterpret_cast<device const half4*>(Wn);
            device half4* no4 = reinterpret_cast<device half4*>(NormOut + ulong(m) * D);
            for (uint k = 0u; k < KSTEP; ++k) {
                const uint idx = tid + 128u * k;
                const half4 yh = res[idx];
                const half4 o = half4(float4(yh) * ir * float4(w4[idx]));
                if (keep_norm) no4[idx] = o;
                res[idx] = o;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float amax = 0.0f;
    device const half4* g4 = reinterpret_cast<device const half4*>(signs);
    #pragma clang loop unroll(full)
    for (int b = 0; b < NB; ++b) {
        float4 v;
        if (MODE == 0) {
            device const half4* x4 = reinterpret_cast<device const half4*>(X + ulong(m) * D);
            v = float4(x4[uint(b) * 256u + tid]);
            v *= float4(g4[uint(b) * 256u + tid]);
        } else if (MODE == 1) {
            v = float4(res[uint(b) * 256u + tid]);
            v *= float4(g4[uint(b) * 256u + tid]);
        } else {
            device const half* gu_row = X + ulong(m) * (2ul * D) + uint(b) * 1024u;
            half hv[4];
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const uint d = tid * 4u + j;
                const float g = float(gu_row[d]);
                const float u = float(gu_row[D + d]);
                hv[j] = half((g / (1.0f + exp(-g))) * u);
            }
            v = float4(half4(hv[0], hv[1], hv[2], hv[3]));
            v *= float4(g4[uint(b) * 256u + tid]);
        }
        const half4 hr = q35_fwht_b1024_h4(v, s, tid, sg, lane, p.inv_sqrt_b);
        const float gsv = simd_sum(float(hr.x + hr.y) + float(hr.z + hr.w));
        if (lane == 0u) gs[ulong(m) * (D >> 7) + uint(b) * 8u + sg] = gsv;
        const float4 hf = float4(hr);
        amax = max(amax, max(max(fabs(hf.x), fabs(hf.y)), max(fabs(hf.z), fabs(hf.w))));
        if (b < NB_TG) res[uint(b) * 256u + tid] = hr;
        else rreg[b - NB_TG] = hr;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float lmax = simd_max(amax);
    if (lane == 0u) red[sg] = lmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = red[0];
    #pragma clang loop unroll(full)
    for (int i = 1; i < 8; ++i) rmax = max(rmax, red[i]);
    const half scale_h = half(rmax * (1.0f / 127.0f));
    if (tid == 0u) SX[m] = scale_h;
    const float inv_s = (float(scale_h) > 0.0f) ? (1.0f / float(scale_h)) : 0.0f;
    device char4* q4 = reinterpret_cast<device char4*>(Xq + ulong(m) * D);
    #pragma clang loop unroll(full)
    for (int b = 0; b < NB; ++b) {
        const half4 hr = (b < NB_TG) ? res[uint(b) * 256u + tid] : rreg[b - NB_TG];
        const float4 a = clamp(rint(float4(hr) * inv_s), -127.0f, 127.0f);
        q4[uint(b) * 256u + tid] = char4(int4(a));
    }
}

#define Q35_FUSED_KERNEL_ARGS \
    device half* X [[buffer(0)]], device const half* R [[buffer(1)]], device const half* Wn [[buffer(2)]], \
    device const half* signs [[buffer(3)]], device int8_t* Xq [[buffer(4)]], device half* SX [[buffer(5)]], \
    device float* gs [[buffer(6)]], device half* NormOut [[buffer(7)]], \
    constant Q35FusedParams& p [[buffer(8)]], \
    uint m [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]

kernel void fused_norm_fwht_quant_nb5(Q35_FUSED_KERNEL_ARGS) {
    threadgroup float4 s[256];
    threadgroup half4 res[5 * 256];
    threadgroup float red[8];
    if (m >= p.M) return;
    q35_fused_fwht_quant_impl<1, 5, 5>(X, R, Wn, signs, Xq, SX, gs, NormOut, p, s, res, red, m, tid, sg, lane);
}

#define Q35_FUSED_FWHT_ARGS \
    device half* X [[buffer(0)]], device const half* signs [[buffer(1)]], device int8_t* Xq [[buffer(2)]], \
    device half* SX [[buffer(3)]], device float* gs [[buffer(4)]], constant Q35FusedParams& p [[buffer(5)]], \
    uint m [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]

kernel void fused_fwht_quant_nb5(Q35_FUSED_FWHT_ARGS) {
    threadgroup float4 s[256];
    threadgroup half4 res[5 * 256];
    threadgroup float red[8];
    if (m >= p.M) return;
    q35_fused_fwht_quant_impl<0, 5, 5>(X, X, X, signs, Xq, SX, gs, X, p, s, res, red, m, tid, sg, lane);
}

kernel void fused_fwht_quant_nb6(Q35_FUSED_FWHT_ARGS) {
    threadgroup float4 s[256];
    threadgroup half4 res[3 * 256];
    threadgroup float red[8];
    if (m >= p.M) return;
    q35_fused_fwht_quant_impl<0, 6, 3>(X, X, X, signs, Xq, SX, gs, X, p, s, res, red, m, tid, sg, lane);
}

kernel void fused_swiglu_quant_nb17(Q35_FUSED_FWHT_ARGS) {
    threadgroup float4 s[256];
    threadgroup half4 res[3 * 256];
    threadgroup float red[8];
    if (m >= p.M) return;
    q35_fused_fwht_quant_impl<2, 17, 3>(X, X, X, signs, Xq, SX, gs, X, p, s, res, red, m, tid, sg, lane);
}

// 5. Hadamard g128 Embedding lookup (dequant + write raw; caller runs fwht_block_f16 inverse=1)
kernel void embed_lookup_2bit_g128_q35(
    device const uint*  ids    [[buffer(0)]],
    device const uint*  W_q2   [[buffer(1)]],
    device const half*  scales [[buffer(2)]],
    device half*        Out    [[buffer(3)]],
    constant uint4&     ep     [[buffer(4)]], // .x=M, .y=D, .z=V
    uint2               gid    [[thread_position_in_grid]]
) {
    const uint g = gid.x, m = gid.y;
    const uint M = ep.x, D = ep.y, V = ep.z, d16 = D >> 4;
    if (m >= M || g >= d16) return;
    const uint tid_tok = min(ids[m], V - 1u);
    const uint u = W_q2[ulong(tid_tok) * d16 + g];
    const half s = scales[ulong(tid_tok) * (D >> 7) + (g >> 3)];
    device half4* o4 = reinterpret_cast<device half4*>(Out + ulong(m) * D + g * 16u);
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) o4[j] = (half4(as_type<uchar4>((u >> (2u * j)) & 0x03030303u)) - 1.0h) * s;
}


// 6. Group-128 symmetric ternary 2-bit GEMV (specialized zero-branch m1..m4, NOSX + ONEW)
// W4 exact-parity fix: shared group term helper with reassociation/contraction disabled.
// Under mathMode fast the MT=1 and MT>1 code paths compiled the group reduction with
// different half-pair-add / float-reassociation choices, producing 1-ULP differences on
// rare rows (e.g. gu_proj row 8897 at M=2) that flipped near-tie greedy tokens in MTP
// verify vs M=1 Base decode. Forcing identical strict-fp arithmetic in one helper makes
// every M>1 GEMV row bit-identical to the M=1 kernel (verified across all 27B shapes and
// in-model row0/row1 hidden parity), with no measurable speed loss.
inline float gemv_g128_group_term(half4 h, float gs, float sg) {
#pragma clang fp reassociate(off) contract(off)
    const half sxy = h.x + h.y;
    const half szw = h.z + h.w;
    const float raw = float(sxy) + float(szw);
    const float dotf = raw - gs;
    return dotf * sg;
}

// Shared strict-fp final terms for the lm_head logits kernels (h0/h1 even-odd chunk
// accumulation + sx group-sum path of lm_head_gemv_2bit_g128_q35 / lm_head_b243_logits_q35).
inline half4 gemv_g128_logits_delta(half4 h0, half4 h1, half4 sx) {
#pragma clang fp reassociate(off) contract(off)
    return (h0 + h1) - sx;
}

inline float gemv_g128_logits_term(half4 d, float sg) {
#pragma clang fp reassociate(off) contract(off)
    return (float(d.x + d.y) + float(d.z + d.w)) * sg;
}

template <uint MT>
inline void gemv_2bit_g128_q35_impl(
    device const half*        X,
    device const float*       GS,
    device const uint4*       W_row,
    device const half*        S_row,
    device half*              Y,
    constant Q35LinearParams& p,
    uint N_eff, uint row, uint sl, uint m_base
) {
    const uint num_g = p.num_g;
    float acc[MT];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < MT; ++m) acc[m] = 0.0f;

    if (row < N_eff) {
        for (uint g = sl; g < num_g; g += 8u) {
            const uint4 r0 = W_row[g * 2u + 0u];
            const uint4 r1 = W_row[g * 2u + 1u];
            const float sg = float(S_row[g]);
            if (MT == 1u) {
                half4 h = 0.0h;
                device const half4* xp = reinterpret_cast<device const half4*>(X + ulong(m_base) * p.K + g * 128u);
                #pragma clang loop unroll(full)
                for (uint hi = 0u; hi < 2u; ++hi) {
                    const uint4 rr = (hi == 0u) ? r0 : r1;
                    device const half4* xh = xp + hi * 16u;
                    #pragma clang loop unroll(full)
                    for (uint c = 0u; c < 4u; ++c) {
                        const uint u = rr[c];
                        #pragma clang loop unroll(full)
                        for (uint j = 0u; j < 4u; ++j) {
                            const half4 w = half4(as_type<uchar4>((u >> (j * 2u)) & 0x03030303u));
                            h = fma(w, xh[c * 4u + j], h);
                        }
                    }
                }
                acc[0] += gemv_g128_group_term(h, GS[ulong(m_base) * num_g + g], sg);
            } else {
                half4 h[MT];
                #pragma clang loop unroll(full)
                for (uint m = 0u; m < MT; ++m) h[m] = 0.0h;
                #pragma clang loop unroll(full)
                for (uint hi = 0u; hi < 2u; ++hi) {
                    const uint4 rr = (hi == 0u) ? r0 : r1;
                    #pragma clang loop unroll(full)
                    for (uint c = 0u; c < 4u; ++c) {
                        const uint u = rr[c];
                        const uint k_off = g * 128u + hi * 64u + c * 16u;
                        #pragma clang loop unroll(full)
                        for (uint j = 0u; j < 4u; ++j) {
                            const half4 w = half4(as_type<uchar4>((u >> (j * 2u)) & 0x03030303u));
                            #pragma clang loop unroll(full)
                            for (uint m = 0u; m < MT; ++m) {
                                const half4 xv = reinterpret_cast<device const half4*>(X + ulong(m_base + m) * p.K + k_off)[j];
                                h[m] = fma(w, xv, h[m]);
                            }
                        }
                    }
                }
                #pragma clang loop unroll(full)
                for (uint m = 0u; m < MT; ++m) {
                    acc[m] += gemv_g128_group_term(h[m], GS[ulong(m_base + m) * num_g + g], sg);
                }
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < MT; ++m) {
        float v = acc[m];
        v += simd_shuffle_xor(v, 4u); v += simd_shuffle_xor(v, 2u); v += simd_shuffle_xor(v, 1u);
        if (sl == 0u && row < N_eff) Y[ulong(m_base + m) * N_eff + row] = half(v);
    }
}

#define DEF_Q2_M(nm, MT) \
kernel void nm( \
    device const half* X [[buffer(0)]], device const uint4* W [[buffer(1)]], \
    device const half* scales [[buffer(2)]], device half* Y [[buffer(3)]], \
    device const float* GS [[buffer(4)]], constant Q35LinearParams& p [[buffer(5)]], \
    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], \
    uint2 tg_pos [[threadgroup_position_in_grid]]) { \
    const uint row = tg_pos.x * 8u + sg_id * 4u + (lane >> 3); \
    const uint sl  = lane & 7u; \
    const uint m_base = (MT == 4u) ? (tg_pos.y * 4u) : 0u; \
    gemv_2bit_g128_q35_impl<MT>(X, GS, W + ulong(row) * (p.num_g * 2u), scales + ulong(row) * p.num_g, Y, p, p.N, row, sl, m_base); \
}

DEF_Q2_M(gemv_2bit_g128_q35_m1, 1u)
DEF_Q2_M(gemv_2bit_g128_q35_m2, 2u)
DEF_Q2_M(gemv_2bit_g128_q35_m3, 3u)
DEF_Q2_M(gemv_2bit_g128_q35_m4, 4u)

// 6b. H4 X-sharing row-tile GEMV: R rows per TG (8 lanes/row, R*8 threads), X K-tile
//     [MT, G*128] staged once in threadgroup memory and shared across the R output rows.
//     Preserves the exact arithmetic order of gemv_2bit_g128_q35_impl<MT>: sl=lane&7,
//     g=sl..ng step 8 ascending, identical half4 FMA chain, identical reduction expression
//     and xor-4/2/1 shuffle order -> bit-exact output.
template <uint MT, uint R, uint G>
inline void gemv_2bit_g128_q35_xs_impl(
    device const half*        X,
    device const float*       GS,
    device const uint4*       W_row,
    device const half*        S_row,
    device half*              Y,
    constant Q35LinearParams& p,
    threadgroup half4*        xtg,
    uint row, uint sl, uint tid
) {
    const uint num_g = p.num_g;
    const uint K4 = p.K >> 2;
    const uint T = R * 8u;
    constexpr uint HALF4_PER_TOK = G * 32u;      // G groups x 128 half = G*32 half4
    constexpr uint TOTAL4 = MT * HALF4_PER_TOK;
    const bool valid = (row < p.N);
    device const half4* X4 = reinterpret_cast<device const half4*>(X);
    float acc[MT];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < MT; ++m) acc[m] = 0.0f;

    const uint ngc = (num_g + G - 1u) / G;
    for (uint ch = 0u; ch < ngc; ++ch) {
        const uint g0 = ch * G;
        for (uint idx = tid; idx < TOTAL4; idx += T) {
            const uint m = idx / HALF4_PER_TOK;
            const uint rem = idx % HALF4_PER_TOK;
            const uint gg = rem >> 5;
            const uint pos = rem & 31u;
            const uint k4 = g0 * 32u + rem;
            xtg[m * HALF4_PER_TOK + pos * G + gg] =
                (g0 + gg < num_g && k4 < K4) ? X4[m * K4 + k4] : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid) {
            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < G / 8u; ++kk) {
                const uint gg = sl + kk * 8u;
                const uint g = g0 + gg;
                if (g < num_g) {
                    const uint4 r0 = W_row[g * 2u + 0u];
                    const uint4 r1 = W_row[g * 2u + 1u];
                    const float sg = float(S_row[g]);
                    half4 h[MT];
                    #pragma clang loop unroll(full)
                    for (uint m = 0u; m < MT; ++m) h[m] = 0.0h;
                    #pragma clang loop unroll(full)
                    for (uint hi = 0u; hi < 2u; ++hi) {
                        const uint4 rr = (hi == 0u) ? r0 : r1;
                        #pragma clang loop unroll(full)
                        for (uint cc = 0u; cc < 4u; ++cc) {
                            const uint u = rr[cc];
                            const uint xo = hi * 16u + cc * 4u;
                            #pragma clang loop unroll(full)
                            for (uint j = 0u; j < 4u; ++j) {
                                const half4 w = half4(as_type<uchar4>((u >> (j * 2u)) & 0x03030303u));
                                const uint xp = (xo + j) * G + gg;
                                #pragma clang loop unroll(full)
                                for (uint m = 0u; m < MT; ++m) {
                                    const half4 xv = xtg[m * HALF4_PER_TOK + xp];
                                    h[m] = fma(w, xv, h[m]);
                                }
                            }
                        }
                    }
                    #pragma clang loop unroll(full)
                    for (uint m = 0u; m < MT; ++m) {
                        acc[m] += gemv_g128_group_term(h[m], GS[m * num_g + g], sg);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < MT; ++m) {
        float v = acc[m];
        v += simd_shuffle_xor(v, 4u); v += simd_shuffle_xor(v, 2u); v += simd_shuffle_xor(v, 1u);
        if (sl == 0u && valid) Y[ulong(m) * p.N + row] = half(v);
    }
}

#define DEF_Q2_XS(nm, MT, R, G) \
kernel void nm( \
    device const half* X [[buffer(0)]], device const uint4* W [[buffer(1)]], \
    device const half* scales [[buffer(2)]], device half* Y [[buffer(3)]], \
    device const float* GS [[buffer(4)]], constant Q35LinearParams& p [[buffer(5)]], \
    uint tid [[thread_index_in_threadgroup]], \
    uint2 tg_pos [[threadgroup_position_in_grid]]) { \
    threadgroup half4 xtg[MT * G * 32u]; \
    const uint row = tg_pos.x * R + (tid >> 3); \
    const uint sl = tid & 7u; \
    gemv_2bit_g128_q35_xs_impl<MT, R, G>(X, GS, W + ulong(row) * (p.num_g * 2u), \
        scales + ulong(row) * p.num_g, Y, p, xtg, row, sl, tid); \
}

DEF_Q2_XS(gemv_2bit_g128_q35_xs_m4, 4u, 32u, 8u)
// 6b. Fused pair of two GDN projections sharing X/GROUP-SUMS (in_qkv + in_z).
// Rows [0,N1) use (W1,S1,Y1); rows [N1,N1+N2) use (W2,S2,Y2). Each row keeps the
// exact same 8-lane/row group order and reduction as gemv_2bit_g128_q35_m{1,2,3}.
template <uint MT>
inline void gemv_2bit_g128_pair_impl(
    device const half* X, device const float* GS,
    device const uint4* W1, device const half* S1, device half* Y1, uint N1,
    device const uint4* W2, device const half* S2, device half* Y2, uint N2,
    constant Q35LinearParams& p, uint row, uint sl, uint m_base
) {
    if (row < N1) {
        gemv_2bit_g128_q35_impl<MT>(X, GS, W1 + ulong(row) * (p.num_g * 2u), S1 + ulong(row) * p.num_g, Y1, p, N1, row, sl, m_base);
    } else {
        const uint r2 = row - N1;
        gemv_2bit_g128_q35_impl<MT>(X, GS, W2 + ulong(r2) * (p.num_g * 2u), S2 + ulong(r2) * p.num_g, Y2, p, N2, r2, sl, m_base);
    }
}

#define DEF_Q2_PAIR(nm, MT) \
kernel void nm( \
    device const half* X [[buffer(0)]], \
    device const uint4* W1 [[buffer(1)]], device const half* S1 [[buffer(2)]], device half* Y1 [[buffer(3)]], \
    device const uint4* W2 [[buffer(4)]], device const half* S2 [[buffer(5)]], device half* Y2 [[buffer(6)]], \
    device const float* GS [[buffer(7)]], constant Q35LinearParams& p [[buffer(8)]], \
    constant uint& N2 [[buffer(9)]], \
    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], \
    uint2 tg_pos [[threadgroup_position_in_grid]]) { \
    const uint row = tg_pos.x * 8u + sg_id * 4u + (lane >> 3); \
    const uint sl  = lane & 7u; \
    const uint N1 = p.N; \
    if (row < N1 + N2) gemv_2bit_g128_pair_impl<MT>(X, GS, W1, S1, Y1, N1, W2, S2, Y2, N2, p, row, sl, 0u); \
}

DEF_Q2_PAIR(gemv_2bit_g128_pair_q35_m1, 1u)
DEF_Q2_PAIR(gemv_2bit_g128_pair_q35_m2, 2u)
DEF_Q2_PAIR(gemv_2bit_g128_pair_q35_m3, 3u)


// 7. 248k-vocab g128 LM head (+ fused TG argmax)
kernel void lm_head_gemv_2bit_g128_q35(
    device const half*  x      [[buffer(0)]],
    device const uint4* W_q2   [[buffer(1)]],
    device const half*  scales [[buffer(2)]],
    device float*       logits [[buffer(3)]],
    constant uint2&     vp     [[buffer(4)]],
    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint tg_id [[threadgroup_position_in_grid]]
) {
    const uint v = tg_id * 4u + sg_id;
    if (v >= vp.x) return;
    const uint num_g = vp.y >> 7;
    device const half4* x4 = reinterpret_cast<device const half4*>(x);
    device const uint4* w4 = W_q2 + ulong(v) * (num_g * 2u);
    device const half*  sr = scales + ulong(v) * num_g;
    float acc = 0.0f;
    for (uint g = lane; g < num_g; g += 32u) {
        const uint4 r0 = w4[g * 2u + 0u], r1 = w4[g * 2u + 1u];
        device const half4* xp = x4 + g * 32u;
        half4 h0 = 0.0h, h1 = 0.0h, sx = 0.0h;
        #pragma clang loop unroll(full)
        for (uint hi = 0u; hi < 2u; ++hi) {
            const uint4 rr = (hi == 0u) ? r0 : r1;
            device const half4* xh = xp + hi * 16u;
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 4u; ++c) {
                const uint u = rr[c];
                const half4 x0=xh[c*4+0], x1=xh[c*4+1], x2=xh[c*4+2], x3=xh[c*4+3];
                h0 = fma(half4(as_type<uchar4>((u >> 0) & 0x03030303u)), x0, h0);
                h1 = fma(half4(as_type<uchar4>((u >> 2) & 0x03030303u)), x1, h1);
                h0 = fma(half4(as_type<uchar4>((u >> 4) & 0x03030303u)), x2, h0);
                h1 = fma(half4(as_type<uchar4>((u >> 6) & 0x03030303u)), x3, h1);
                sx += (x0 + x1) + (x2 + x3);
            }
        }
        const half4 d = gemv_g128_logits_delta(h0, h1, sx);
        acc += gemv_g128_logits_term(d, float(sr[g]));
    }
    const float sum = simd_sum(acc);
    if (lane == 0u) logits[v] = sum;
}

kernel void lm_head_gemv_2bit_g128_q35_argmax(
    device const half*  x       [[buffer(0)]],
    device const uint4* W_q2    [[buffer(1)]],
    device const half*  scales  [[buffer(2)]],
    device float*       tg_vals [[buffer(3)]],
    device uint*        tg_idxs [[buffer(4)]],
    device const float* GS      [[buffer(5)]],
    constant uint2&     vp      [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]], uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint tg_id [[threadgroup_position_in_grid]]
) {
    const uint r = lane >> 3, sl = lane & 7u, v = tg_id * 8u + sg_id * 4u + r;
    float sum = -INFINITY;
    if (v < vp.x) {
        const uint num_g = vp.y >> 7;
        device const half4* x4 = reinterpret_cast<device const half4*>(x);
        device const uint4* w4 = W_q2 + ulong(v) * (num_g * 2u);
        device const half*  sr = scales + ulong(v) * num_g;
        float acc = 0.0f;
        for (uint g = sl; g < num_g; g += 8u) {
            const uint4 r0 = w4[g * 2u + 0u], r1 = w4[g * 2u + 1u];
            device const half4* xp = x4 + g * 32u;
            half4 h = 0.0h;
            #pragma clang loop unroll(full)
            for (uint hi = 0u; hi < 2u; ++hi) {
                const uint4 rr = (hi == 0u) ? r0 : r1;
                device const half4* xh = xp + hi * 16u;
                #pragma clang loop unroll(full)
                for (uint c = 0u; c < 4u; ++c) {
                    const uint u = rr[c];
                    h = fma(half4(as_type<uchar4>((u >> 0) & 0x03030303u)), xh[c*4+0], h);
                    h = fma(half4(as_type<uchar4>((u >> 2) & 0x03030303u)), xh[c*4+1], h);
                    h = fma(half4(as_type<uchar4>((u >> 4) & 0x03030303u)), xh[c*4+2], h);
                    h = fma(half4(as_type<uchar4>((u >> 6) & 0x03030303u)), xh[c*4+3], h);
                }
            }
            acc += gemv_g128_group_term(h, GS[g], float(sr[g]));
        }
        acc += simd_shuffle_xor(acc, 4u); acc += simd_shuffle_xor(acc, 2u); acc += simd_shuffle_xor(acc, 1u);
        sum = acc;
    }
    threadgroup float sv[8]; threadgroup uint si[8];
    if (sl == 0u) { sv[sg_id * 4u + r] = sum; si[sg_id * 4u + r] = v; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = sv[0]; uint bi = si[0];
        for (uint i = 1u; i < 8u; ++i) if (sv[i] > bv || (sv[i] == bv && si[i] < bi)) { bv = sv[i]; bi = si[i]; }
        tg_vals[tg_id] = bv; tg_idxs[tg_id] = bi;
    }
}

template <uint MT, uint SG>
inline void lm_head_mt_nosx(
    device const half* X, device const float* GS, device const uint4* W, device const half* S,
    device float* tv, device uint* ti, constant uint2& vp,
    threadgroup float* sv, threadgroup uint* si, uint tid, uint sg_id, uint lane, uint tg_id
) {
    constexpr uint RPT = SG * 4u;
    const uint r = lane >> 3, sl = lane & 7u, v = tg_id * RPT + sg_id * 4u + r;
    const uint ng = vp.y >> 7;
    float sum[MT];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < MT; ++m) sum[m] = -INFINITY;
    if (v < vp.x) {
        device const uint4* Wr = W + ulong(v) * (ng * 2u);
        device const half*  Sr = S + ulong(v) * ng;
        float acc[MT];
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < MT; ++m) acc[m] = 0.0f;
        for (uint g = sl; g < ng; g += 8u) {
            const uint4 r0 = Wr[g * 2u + 0u], r1 = Wr[g * 2u + 1u];
            const float sg = float(Sr[g]);
            half4 h[MT];
            #pragma clang loop unroll(full)
            for (uint m = 0u; m < MT; ++m) h[m] = 0.0h;
            #pragma clang loop unroll(full)
            for (uint hi = 0u; hi < 2u; ++hi) {
                const uint4 rr = (hi == 0u) ? r0 : r1;
                #pragma clang loop unroll(full)
                for (uint c = 0u; c < 4u; ++c) {
                    const uint u = rr[c], ko = g * 128u + hi * 64u + c * 16u;
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < 4u; ++j) {
                        const half4 w = half4(as_type<uchar4>((u >> (j * 2u)) & 0x03030303u));
                        #pragma clang loop unroll(full)
                        for (uint m = 0u; m < MT; ++m) {
                            const half4 xv = reinterpret_cast<device const half4*>(X + ulong(m) * vp.y + ko)[j];
                            h[m] = fma(w, xv, h[m]);
                        }
                    }
                }
            }
            #pragma clang loop unroll(full)
            for (uint m = 0u; m < MT; ++m) {
                acc[m] += gemv_g128_group_term(h[m], GS[ulong(m) * ng + g], sg);
            }
        }
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < MT; ++m) {
            float a = acc[m];
            a += simd_shuffle_xor(a, 4u); a += simd_shuffle_xor(a, 2u); a += simd_shuffle_xor(a, 1u);
            sum[m] = a;
        }
    }
    if (sl == 0u) {
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < MT; ++m) { sv[m * RPT + sg_id * 4u + r] = sum[m]; si[m * RPT + sg_id * 4u + r] = v; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n_tgs = (vp.x + RPT - 1u) / RPT;
    if (tid < MT) {
        float bv = sv[tid * RPT]; uint bi = si[tid * RPT];
        for (uint i = 1u; i < RPT; ++i)
            if (sv[tid * RPT + i] > bv || (sv[tid * RPT + i] == bv && si[tid * RPT + i] < bi)) { bv = sv[tid * RPT + i]; bi = si[tid * RPT + i]; }
        tv[ulong(tid) * n_tgs + tg_id] = bv; ti[ulong(tid) * n_tgs + tg_id] = bi;
    }
}

#define DEF_LM_MT(nm, MT, SG) \
kernel void nm(device const half* X[[buffer(0)]], device const uint4* W[[buffer(1)]], \
    device const half* S[[buffer(2)]], device float* tv[[buffer(3)]], device uint* ti[[buffer(4)]], \
    device const float* GS[[buffer(5)]], constant uint2& vp[[buffer(6)]], \
    uint tid[[thread_index_in_threadgroup]], uint sg[[simdgroup_index_in_threadgroup]], \
    uint ln[[thread_index_in_simdgroup]], uint tg[[threadgroup_position_in_grid]]) { \
    threadgroup float sv[MT * SG * 4u]; threadgroup uint si[MT * SG * 4u]; \
    lm_head_mt_nosx<MT, SG>(X, GS, W, S, tv, ti, vp, sv, si, tid, sg, ln, tg); }

DEF_LM_MT(lm_head_m2_argmax_q35, 2u, 4u)
DEF_LM_MT(lm_head_m3_argmax_q35, 3u, 2u)
DEF_LM_MT(lm_head_m4_argmax_q35, 4u, 2u)

// 8. Gated DeltaNet depthwise causal conv1d (k=4) + SiLU (slot-indexed state pool)
//    grid = ((conv_dim + 255) / 256, 1, 1), tg = (256, 1, 1)
//    p.z = snap_mode (0: overwrite out[s_out.x] at end; 1: save post-step m into s_out[m])
kernel void gdn_conv_silu_q35(
    device const half*  qkv       [[buffer(0)]], // [M, conv_dim]
    device const float* conv_w    [[buffer(1)]], // [conv_dim, 4]
    device half*        conv_pool [[buffer(2)]], // [n_slots, 3, conv_dim]
    device half*        out       [[buffer(3)]], // [M, conv_dim]
    constant uint4&     p         [[buffer(4)]], // .x=M, .y=conv_dim, .z=snap_mode, .w=s_in
    constant uint4&     s_out     [[buffer(5)]], // output slots for m=0..3
    uint                c         [[thread_position_in_grid]]
) {
    const uint M = p.x, C = p.y, snap = p.z;
    if (c >= C) return;
    const ulong slot_stride = 3ul * ulong(C);
    device const half* ci = conv_pool + ulong(p.w) * slot_stride;
    float s0 = float(ci[0u * C + c]);
    float s1 = float(ci[1u * C + c]);
    float s2 = float(ci[2u * C + c]);
    const float w0 = conv_w[ulong(c) * 4u + 0u];
    const float w1 = conv_w[ulong(c) * 4u + 1u];
    const float w2 = conv_w[ulong(c) * 4u + 2u];
    const float w3 = conv_w[ulong(c) * 4u + 3u];
    for (uint m = 0u; m < M; ++m) {
        const float x = float(qkv[ulong(m) * C + c]);
        const float y = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        out[ulong(m) * C + c] = half(y / (1.0f + exp(-y)));
        s0 = s1; s1 = s2; s2 = x;
        if (snap != 0u && m < 4u) {
            device half* co = conv_pool + ulong(s_out[m]) * slot_stride;
            co[0u * C + c] = half(s0);
            co[1u * C + c] = half(s1);
            co[2u * C + c] = half(s2);
        }
    }
    if (snap == 0u) {
        device half* co = conv_pool + ulong(s_out[0]) * slot_stride;
        co[0u * C + c] = half(s0);
        co[1u * C + c] = half(s1);
        co[2u * C + c] = half(s2);
    }
}

// 8b. W2 H7: M-parallel causal conv1d k=4 + SiLU for prefill (snap_mode == 0, M >= 8).
// The conv state carry is a pure 4-tap FIR over qkv rows (m-3..m), so outputs are
// independent across m: grid = (ceil(conv_dim/256), ceil(M/4)), 256 threads, each thread
// computes 4 consecutive tokens for one channel (7 input loads, 1 weight load) with the
// exact same float expression order `s0*w0 + s1*w1 + s2*w2 + x*w3` and `y/(1+exp(-y))`
// as gdn_conv_silu_q35 -> bitwise identical outputs + carryover pool. The last block
// writes the carryover pool rows (get_x(M-3..M-1)) bitwise identical to the serial kernel.
kernel void gdn_conv_silu_par_q35(
    device const half*  qkv       [[buffer(0)]], // [M, conv_dim]
    device const float* conv_w    [[buffer(1)]], // [conv_dim, 4]
    device half*        conv_pool [[buffer(2)]], // [n_slots, 3, conv_dim]
    device half*        out       [[buffer(3)]], // [M, conv_dim]
    constant uint4&     p         [[buffer(4)]], // .x=M, .y=conv_dim, .z=snap, .w=s_in
    constant uint4&     s_out     [[buffer(5)]], // output slot for carryover (snap==0)
    uint2               tgid      [[threadgroup_position_in_grid]],
    uint                tid       [[thread_index_in_threadgroup]]
) {
    const uint M = p.x, C = p.y;
    const uint c = tgid.x * 256u + tid;
    const uint m0 = tgid.y * 4u;
    if (c >= C || m0 >= M) return;
    const ulong slot_stride = 3ul * ulong(C);
    device const half* ci = conv_pool + ulong(p.w) * slot_stride;
    const bool sim_race = (p.z & 0x80000000u) != 0u; // debug: simulate pre-fix last-block-first race
    const float w0 = conv_w[ulong(c) * 4u + 0u];
    const float w1 = conv_w[ulong(c) * 4u + 1u];
    const float w2 = conv_w[ulong(c) * 4u + 2u];
    const float w3 = conv_w[ulong(c) * 4u + 3u];
    // x for rows m0-3 .. m0+3 (rows < 0 come from pool slot rows 0..2; rows >= M unused)
    half xh[7];
    #pragma clang loop unroll(full)
    for (int k = 0; k < 7; ++k) {
        const int mi = int(m0) - 3 + k;
        if (mi < 0) {
            if (sim_race) xh[k] = qkv[ulong(uint(int(M) - 3 + k)) * C + c];
            else xh[k] = ci[uint(3 + mi) * C + c];
        } else if (uint(mi) < M) xh[k] = qkv[ulong(mi) * C + c];
        else xh[k] = half(0.0h);
    }
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        if (m0 + j >= M) break;
        const float s0 = float(xh[j]), s1 = float(xh[j + 1u]), s2 = float(xh[j + 2u]), x = float(xh[j + 3u]);
        const float y = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        out[ulong(m0 + j) * C + c] = half(y / (1.0f + exp(-y)));
    }
    // Only the m0=0 block touches conv_pool (reads the old carry before this write), so
    // there is no cross-threadgroup read/write race on the carryover pool. The new
    // carryover is just the last 3 conv inputs qkv[M-3..M-1] (M >= 8 in this path).
    if (m0 == 0u) {
        device half* co = conv_pool + ulong(s_out[0]) * slot_stride;
        #pragma clang loop unroll(full)
        for (int k = 0; k < 3; ++k) {
            const int idx = int(M) - 3 + k;
            half v;
            if (idx < 0) v = ci[uint(3 + idx) * C + c];
            else v = qkv[ulong(idx) * C + c];
            co[uint(k) * C + c] = v;
        }
    }
}

// 8c. W6-T2: batched multi-slot causal conv1d k=4 + SiLU. Row b is an independent
//     sequence whose conv history lives in conv_pool[slot_ids[b]] (read + rewritten in
//     place, one token per row). Same float expression order as gdn_conv_silu_q35 with
//     M=1 and s_in=s_out=slot -> bit-identical per-row arithmetic. Never touches other slots.
//     grid = ((conv_dim + 255) / 256, 1, 1), tg = (256, 1, 1)
kernel void gdn_conv_silu_batched_q35(
    device const half*  qkv       [[buffer(0)]], // [B, conv_dim]
    device const float* conv_w    [[buffer(1)]], // [conv_dim, 4]
    device half*        conv_pool [[buffer(2)]], // [n_slots, 3, conv_dim]
    device half*        out       [[buffer(3)]], // [B, conv_dim]
    constant uint4&     p         [[buffer(4)]], // .x=B, .y=conv_dim
    constant uint*      slot_ids  [[buffer(5)]], // per-row state slot (b=0..7)
    uint                c         [[thread_position_in_grid]]
) {
    const uint B = p.x, C = p.y;
    if (c >= C) return;
    const ulong slot_stride = 3ul * ulong(C);
    const float w0 = conv_w[ulong(c) * 4u + 0u];
    const float w1 = conv_w[ulong(c) * 4u + 1u];
    const float w2 = conv_w[ulong(c) * 4u + 2u];
    const float w3 = conv_w[ulong(c) * 4u + 3u];
    for (uint b = 0u; b < B; ++b) {
        const ulong so_off = ulong(slot_ids[b]) * slot_stride;
        device half* ci = conv_pool + so_off;
        const float s0 = float(ci[0u * C + c]);
        const float s1 = float(ci[1u * C + c]);
        const float s2 = float(ci[2u * C + c]);
        const float x = float(qkv[ulong(b) * C + c]);
        const float y = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        out[ulong(b) * C + c] = half(y / (1.0f + exp(-y)));
        ci[0u * C + c] = half(s1);
        ci[1u * C + c] = half(s2);
        ci[2u * C + c] = half(x);
    }
}

// 9. Fused Gated DeltaNet recurrent step + L2 normalize_qk + RMSNormGated(y, z)
//    grid = (nv, 1, 1), tg = (256, 1, 1) (8 SG x 32 lanes; lane holds float4 of dk=128)
kernel void gdn_recurrent_norm_q35(
    device const half*     qkv_conv [[buffer(0)]], // [M, conv_dim]
    device const half*     z_buf    [[buffer(1)]], // [M, nv * dv]
    device const half*     a_buf    [[buffer(2)]], // [M, nv]
    device const half*     b_buf    [[buffer(3)]], // [M, nv]
    device const float*    A_log    [[buffer(4)]], // [nv]
    device const float*    dt_bias  [[buffer(5)]], // [nv]
    device const half*     norm_w   [[buffer(6)]], // [dv]
    device float*          S_pool   [[buffer(7)]], // [n_slots, nv, dv, dk] FP32
    device half*           out      [[buffer(8)]], // [M, nv * dv]
    constant Q35GdnParams& p        [[buffer(9)]], // pad = s_in | (snap_mode << 16)
    constant uint4&        s_out    [[buffer(10)]],
    uint hv   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (hv >= p.nv || p.dk != 128u || p.dv != 128u) return;
    const uint kd = p.nk * 128u;
    const uint vd = p.nv * 128u;
    const uint conv_dim = 2u * kd + vd;
    const uint hk = hv / (p.nv / p.nk);
    const float inv_s = rsqrt(128.0f);
    const float rms_eps = 1e-6f * (inv_s * inv_s);
    const float A_exp = exp(A_log[hv]);
    const float dt_b  = dt_bias[hv];
    const uint s_in = p.pad & 0xFFFFu;
    const uint snap = p.pad >> 16;
    const ulong slot_st4 = ulong(p.nv) * 128u * 32u;
    const ulong hv_off4  = ulong(hv) * 128u * 32u;
    device float4* pool4 = reinterpret_cast<device float4*>(S_pool);
    device const float4* Si = pool4 + ulong(s_in) * slot_st4 + hv_off4;

    threadgroup float y_tg[128];
    threadgroup float sg_ss[8];
    // W5: normalized q/k are identical for every warp/row-group in the TG (same head), so
    // warp 0 normalizes q and warp 1 normalizes k into threadgroup memory; all warps then
    // load their 8 float4 slices from TG instead of each of 8 warps redoing 8 global half4
    // loads + norm reduction + 8 float4 scales (~95 warp-instr/warp/token saved). Arithmetic
    // and 8-lane xor reduction order are identical to the per-warp version -> bit-identical q/k.
    threadgroup float qk_tg[256];
    threadgroup float4* qk_tg4 = reinterpret_cast<threadgroup float4*>(qk_tg);

    // 8-lane/row recurrence geometry + register-resident state: each warp is 4 row-groups of
    // 8 lanes; a lane owns 4 strided float4 chunks of dk=128 (float4 indices gl, 8+gl, 16+gl,
    // 24+gl) for 4 rows (16 float4 = 64 floats). State is read from S_pool once and written back
    // only for snapshot slots / at the end; global layout S_pool[n_slots,nv,dv,dk] is unchanged
    // (snapshot B2PFX002-compatible). Dot reduction is a 3-step xor tree inside the 8-lane group.
    const uint grp = lane >> 3;   // row group within warp (0..3)
    const uint gl  = lane & 7u;   // lane within 8-lane row group
    float4 S0[4], S1[4], S2[4], S3[4];
    #pragma clang loop unroll(full)
    for (uint it = 0u; it < 4u; ++it) {
        const uint r = ((it * 8u) + sgid) * 4u + grp;
        device const float4* si_r = Si + ulong(r) * 32u;
        S0[it] = si_r[gl];
        S1[it] = si_r[8u + gl];
        S2[it] = si_r[16u + gl];
        S3[it] = si_r[24u + gl];
    }
    for (uint m = 0u; m < p.M; ++m) {
        device const half* row = qkv_conv + ulong(m) * conv_dim;
        if (sgid < 2u) {
            const bool isk = (sgid == 1u);
            device const half4* h = reinterpret_cast<device const half4*>(row + (isk ? kd : 0u) + hk * 128u);
            const float4 q0 = float4(h[gl]);
            const float4 q1 = float4(h[8u + gl]);
            const float4 q2 = float4(h[16u + gl]);
            const float4 q3 = float4(h[24u + gl]);
            float ss = dot(q0, q0) + dot(q1, q1) + dot(q2, q2) + dot(q3, q3);
            ss += simd_shuffle_xor(ss, 4u); ss += simd_shuffle_xor(ss, 2u); ss += simd_shuffle_xor(ss, 1u);
            const float s = isk ? (inv_s * rsqrt(ss / 128.0f + rms_eps))
                                : ((inv_s * inv_s) * rsqrt(ss / 128.0f + rms_eps));
            if (grp == 0u) {
                threadgroup float4* dst = qk_tg4 + (isk ? 32u : 0u);
                dst[gl] = q0 * s; dst[8u + gl] = q1 * s;
                dst[16u + gl] = q2 * s; dst[24u + gl] = q3 * s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float4 q0s = qk_tg4[gl];
        const float4 q1s = qk_tg4[8u + gl];
        const float4 q2s = qk_tg4[16u + gl];
        const float4 q3s = qk_tg4[24u + gl];
        const float4 k0s = qk_tg4[32u + gl];
        const float4 k1s = qk_tg4[40u + gl];
        const float4 k2s = qk_tg4[48u + gl];
        const float4 k3s = qk_tg4[56u + gl];

        const float ax = float(a_buf[ulong(m) * p.nv + hv]) + dt_b;
        const float sp = (ax > 20.0f) ? ax : log(1.0f + exp(ax));
        const float g    = exp(-A_exp * sp);
        const float beta = 1.0f / (1.0f + exp(-float(b_buf[ulong(m) * p.nv + hv])));

        device const half* v_row = row + 2u * kd + hv * 128u;
        float my_y_ss = 0.0f;
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < 4u; ++it) {
            const uint r = ((it * 8u) + sgid) * 4u + grp;
            float4 s0 = S0[it] * g;
            float4 s1 = S1[it] * g;
            float4 s2 = S2[it] * g;
            float4 s3 = S3[it] * g;
            float kv_mem = dot(s0, k0s) + dot(s1, k1s) + dot(s2, k2s) + dot(s3, k3s);
            kv_mem += simd_shuffle_xor(kv_mem, 4u); kv_mem += simd_shuffle_xor(kv_mem, 2u); kv_mem += simd_shuffle_xor(kv_mem, 1u);
            const float delta = (float(v_row[r]) - kv_mem) * beta;
            s0 = fma(k0s, delta, s0); s1 = fma(k1s, delta, s1); s2 = fma(k2s, delta, s2); s3 = fma(k3s, delta, s3);
            S0[it] = s0; S1[it] = s1; S2[it] = s2; S3[it] = s3;
            float yr = dot(s0, q0s) + dot(s1, q1s) + dot(s2, q2s) + dot(s3, q3s);
            yr += simd_shuffle_xor(yr, 4u); yr += simd_shuffle_xor(yr, 2u); yr += simd_shuffle_xor(yr, 1u);
            if (gl == 0u) { y_tg[r] = yr; my_y_ss += yr * yr; }
        }
        if (snap != 0u) {
            const uint so_slot = (m < 4u) ? s_out[m] : s_out[0];
            device float4* So = pool4 + ulong(so_slot) * slot_st4 + hv_off4;
            #pragma clang loop unroll(full)
            for (uint it = 0u; it < 4u; ++it) {
                const uint r = ((it * 8u) + sgid) * 4u + grp;
                device float4* so_r = So + ulong(r) * 32u;
                so_r[gl] = S0[it]; so_r[8u + gl] = S1[it];
                so_r[16u + gl] = S2[it]; so_r[24u + gl] = S3[it];
            }
        }
        my_y_ss += simd_shuffle_xor(my_y_ss, 8u);
        my_y_ss += simd_shuffle_xor(my_y_ss, 16u);
        if (lane == 0u) sg_ss[sgid] = my_y_ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 128u) {
            const float s0 = sg_ss[0] + sg_ss[4];
            const float s1 = sg_ss[1] + sg_ss[5];
            const float s2 = sg_ss[2] + sg_ss[6];
            const float s3 = sg_ss[3] + sg_ss[7];
            const float y_ir = rsqrt(((s0 + s1) + (s2 + s3)) / 128.0f + p.eps);
            const float yv = y_tg[tid] * y_ir * float(norm_w[tid]);
            const float zv = float(z_buf[ulong(m) * vd + hv * 128u + tid]);
            out[ulong(m) * vd + hv * 128u + tid] = half(yv * (zv / (1.0f + exp(-zv))));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (snap == 0u && p.M > 0u) {
        device float4* So = pool4 + ulong(s_out[0]) * slot_st4 + hv_off4;
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < 4u; ++it) {
            const uint r = ((it * 8u) + sgid) * 4u + grp;
            device float4* so_r = So + ulong(r) * 32u;
            so_r[gl] = S0[it]; so_r[8u + gl] = S1[it];
            so_r[16u + gl] = S2[it]; so_r[24u + gl] = S3[it];
        }
    }
}

// 9b. W5: row-split GDN recurrence for prefill (snap_mode == 0, M <= chunk). Two TGs per head
// (64 dv rows each -> 32 state floats/thread, 96 TGs total), double-buffered qk/gb threadgroup
// slots (one barrier/token), q/k normalized once by warp0/warp1, g/beta once by warp2, and a
// two-phase k-then-q state loop that drops k slices before loading q slices (lower live regs).
// Per-row recurrence math is unchanged -> each row's raw y is bit-identical to
// gdn_recurrent_norm_q35; raw y (FP32) is written to rot_buf scratch and gdn_gate_norm_q35
// applies the exact same RMSNormGated arithmetic afterwards.
kernel void gdn_recurrent_split_q35(
    device const half*     qkv_conv [[buffer(0)]],
    device const half*     a_buf    [[buffer(1)]],
    device const half*     b_buf    [[buffer(2)]],
    device const float*    A_log    [[buffer(3)]],
    device const float*    dt_bias  [[buffer(4)]],
    device float*          y_out    [[buffer(5)]],
    device float*          S_pool   [[buffer(6)]],
    constant Q35GdnParams& p        [[buffer(7)]],
    constant uint4&        s_out    [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint hv = tgid.x >> 1, side = tgid.x & 1u;
    if (hv >= p.nv || side > 1u || p.dk != 128u || p.dv != 128u) return;
    const uint kd = p.nk * 128u;
    const uint vd = p.nv * 128u;
    const uint conv_dim = 2u * kd + vd;
    const uint hk = hv / (p.nv / p.nk);
    const float inv_s = rsqrt(128.0f);
    const float rms_eps = 1e-6f * (inv_s * inv_s);
    const float A_exp = exp(A_log[hv]);
    const float dt_b  = dt_bias[hv];
    const uint s_in = p.pad & 0xFFFFu;
    const ulong slot_st4 = ulong(p.nv) * 128u * 32u;
    const ulong hv_off4  = ulong(hv) * 128u * 32u;
    device float4* pool4 = reinterpret_cast<device float4*>(S_pool);
    device const float4* Si = pool4 + ulong(s_in) * slot_st4 + hv_off4;
    threadgroup float qk_tg[2 * 256];
    threadgroup float4* qk_tg4 = reinterpret_cast<threadgroup float4*>(qk_tg);
    threadgroup float gb_tg[4];
    const uint grp = lane >> 3;
    const uint gl  = lane & 7u;
    const uint row_base = side * 64u;
    float4 S0[2], S1[2], S2[2], S3[2];
    #pragma clang loop unroll(full)
    for (uint it = 0u; it < 2u; ++it) {
        const uint r = row_base + ((it * 8u) + sgid) * 4u + grp;
        device const float4* si_r = Si + ulong(r) * 32u;
        S0[it] = si_r[gl]; S1[it] = si_r[8u + gl];
        S2[it] = si_r[16u + gl]; S3[it] = si_r[24u + gl];
    }
    uint buf = 0u;
    for (uint m = 0u; m < p.M; ++m, buf ^= 1u) {
        device const half* row = qkv_conv + ulong(m) * conv_dim;
        threadgroup float4* qk_cur = qk_tg4 + (buf ? 64u : 0u);
        if (sgid < 2u) {
            const bool isk = (sgid == 1u);
            device const half4* h = reinterpret_cast<device const half4*>(row + (isk ? kd : 0u) + hk * 128u);
            const float4 q0 = float4(h[gl]);
            const float4 q1 = float4(h[8u + gl]);
            const float4 q2 = float4(h[16u + gl]);
            const float4 q3 = float4(h[24u + gl]);
            float ss = dot(q0, q0) + dot(q1, q1) + dot(q2, q2) + dot(q3, q3);
            ss += simd_shuffle_xor(ss, 4u); ss += simd_shuffle_xor(ss, 2u); ss += simd_shuffle_xor(ss, 1u);
            const float s = isk ? (inv_s * rsqrt(ss / 128.0f + rms_eps))
                                : ((inv_s * inv_s) * rsqrt(ss / 128.0f + rms_eps));
            if (grp == 0u) {
                threadgroup float4* dst = qk_cur + (isk ? 32u : 0u);
                dst[gl] = q0 * s; dst[8u + gl] = q1 * s;
                dst[16u + gl] = q2 * s; dst[24u + gl] = q3 * s;
            }
        }
        else if (sgid == 2u && lane == 0u) {
            const float ax = float(a_buf[ulong(m) * p.nv + hv]) + dt_b;
            const float sp = (ax > 20.0f) ? ax : log(1.0f + exp(ax));
            gb_tg[buf * 2u + 0u] = exp(-A_exp * sp);
            gb_tg[buf * 2u + 1u] = 1.0f / (1.0f + exp(-float(b_buf[ulong(m) * p.nv + hv])));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float4 k0s = qk_cur[32u + gl];
        const float4 k1s = qk_cur[40u + gl];
        const float4 k2s = qk_cur[48u + gl];
        const float4 k3s = qk_cur[56u + gl];
        const float g = gb_tg[buf * 2u + 0u];
        const float beta = gb_tg[buf * 2u + 1u];
        device const half* v_row = row + 2u * kd + hv * 128u;
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < 2u; ++it) {
            const uint r = row_base + ((it * 8u) + sgid) * 4u + grp;
            float4 s0 = S0[it] * g;
            float4 s1 = S1[it] * g;
            float4 s2 = S2[it] * g;
            float4 s3 = S3[it] * g;
            float kv_mem = dot(s0, k0s) + dot(s1, k1s) + dot(s2, k2s) + dot(s3, k3s);
            kv_mem += simd_shuffle_xor(kv_mem, 4u); kv_mem += simd_shuffle_xor(kv_mem, 2u); kv_mem += simd_shuffle_xor(kv_mem, 1u);
            const float delta = (float(v_row[r]) - kv_mem) * beta;
            S0[it] = fma(k0s, delta, s0); S1[it] = fma(k1s, delta, s1);
            S2[it] = fma(k2s, delta, s2); S3[it] = fma(k3s, delta, s3);
        }
        const float4 q0s = qk_cur[gl];
        const float4 q1s = qk_cur[8u + gl];
        const float4 q2s = qk_cur[16u + gl];
        const float4 q3s = qk_cur[24u + gl];
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < 2u; ++it) {
            const uint r = row_base + ((it * 8u) + sgid) * 4u + grp;
            float yr = dot(S0[it], q0s) + dot(S1[it], q1s) + dot(S2[it], q2s) + dot(S3[it], q3s);
            yr += simd_shuffle_xor(yr, 4u); yr += simd_shuffle_xor(yr, 2u); yr += simd_shuffle_xor(yr, 1u);
            if (gl == 0u) y_out[ulong(m) * vd + ulong(hv) * 128u + r] = yr;
        }
    }
    device float4* So = pool4 + ulong(s_out[0]) * slot_st4 + hv_off4;
    #pragma clang loop unroll(full)
    for (uint it = 0u; it < 2u; ++it) {
        const uint r = row_base + ((it * 8u) + sgid) * 4u + grp;
        device float4* so_r = So + ulong(r) * 32u;
        so_r[gl] = S0[it]; so_r[8u + gl] = S1[it];
        so_r[16u + gl] = S2[it]; so_r[24u + gl] = S3[it];
    }
}

// 9c. W5: GDN RMSNormGated epilogue for row-split recurrence. grid = (nv, M), tg = (128,1,1).
// Reads FP32 raw y, z_buf, norm_w; reproduces the baseline sumsq reduction tree order
// (row-group it 0..3 accumulation, (v0+v1)+(v2+v3) per SG, (s0+s1)+(s2+s3) across SGs).
kernel void gdn_gate_norm_q35(
    device const float*    y_in    [[buffer(0)]], // [M, nv*dv]
    device const half*     z_buf   [[buffer(1)]], // [M, nv*dv]
    device const half*     norm_w  [[buffer(2)]], // [dv]
    device half*           out     [[buffer(3)]], // [M, nv*dv]
    constant Q35GdnParams& p       [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint hv = tgid.x, m = tgid.y;
    if (hv >= p.nv || m >= p.M || p.dv != 128u) return;
    const uint vd = p.nv * 128u;
    const ulong off = ulong(m) * vd + ulong(hv) * 128u;
    threadgroup float y_tg[128];
    threadgroup float y_ss[1];
    const float yv = y_in[off + tid];
    y_tg[tid] = yv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        const uint sj = tid >> 2;
        const uint grp = tid & 3u;
        float v = 0.0f;
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < 4u; ++it) {
            const uint r = ((it * 8u) + sj) * 4u + grp;
            const float yr = y_tg[r];
            v += yr * yr;
        }
        v += simd_shuffle_xor(v, 1u);
        v += simd_shuffle_xor(v, 2u);
        v += simd_shuffle_xor(v, 16u);
        v += simd_shuffle_xor(v, 4u);
        v += simd_shuffle_xor(v, 8u);
        if (tid == 0u) y_ss[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float y_ir = rsqrt(y_ss[0] / 128.0f + p.eps);
    const float yv2 = yv * y_ir * float(norm_w[tid]);
    const float zv = float(z_buf[off + tid]);
    out[off + tid] = half(yv2 * (zv / (1.0f + exp(-zv))));
}

// 10. Qwen3.5 Gated Full Attention (hd=256, q_proj=[nh, 2*256] -> (Q, gate), partial RoPE=64)
//     grid = (nh, M, 1), tg = (128, 1, 1) (4 SG x 32 lanes; lane holds 2x float4 = 8 elems of hd=256)
kernel void qwen35_full_attn(
    device const half*     QKV     [[buffer(0)]], // [M, nh*512 + 2*nkv*256]
    device half*           K_cache [[buffer(1)]], // [max_seq, nkv*256]
    device half*           V_cache [[buffer(2)]], // [max_seq, nkv*256]
    device half*           O       [[buffer(3)]], // [M, nh*256]
    device const half*     q_norm  [[buffer(4)]], // [256]
    device const half*     k_norm  [[buffer(5)]], // [256]
    constant Q35AttnParams& p      [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]]
) {
    const uint h = tgid.x, m = tgid.y;
    if (h >= p.nh || m >= p.M || p.hd != 256u) return;
    const uint hd = 256u, rdim = p.rotary_dim, half_r = rdim >> 1;
    const uint q_tot = p.nh * 512u, kv_dim = p.nkv * 256u, qkv_stride = q_tot + 2u * kv_dim;
    const uint kv_group = p.nh / p.nkv, kv_h = h / kv_group;
    const uint cur_pos = p.pos + m;
    const float scale_log2e = p.scale * 1.4426950408889634f;

    threadgroup half  q_tg[256], k_tg[256];
    threadgroup float sg_qss[4], sg_kss[4], sg_m[4], sg_l[4], sg_acc[4 * 256];

    device const half* row = QKV + ulong(m) * qkv_stride;
    device const half* qs  = row + h * 512u;
    device const half* gs  = qs + 256u;
    device const half* ks  = row + q_tot + kv_h * 256u;
    device const half* vs  = row + q_tot + kv_dim + kv_h * 256u;

    const float qa = float(qs[tid]), qb = float(qs[tid + 128u]);
    const float ka = float(ks[tid]), kb = float(ks[tid + 128u]);
    const float qss = simd_sum(qa * qa + qb * qb);
    const float kss = simd_sum(ka * ka + kb * kb);
    if (lane == 0u) { sg_qss[sgid] = qss; sg_kss[sgid] = kss; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float q_ir = rsqrt(((sg_qss[0] + sg_qss[1]) + (sg_qss[2] + sg_qss[3])) / 256.0f + p.eps);
    const float k_ir = rsqrt(((sg_kss[0] + sg_kss[1]) + (sg_kss[2] + sg_kss[3])) / 256.0f + p.eps);
    q_tg[tid]        = half(qa * q_ir * float(q_norm[tid]));
    q_tg[tid + 128u] = half(qb * q_ir * float(q_norm[tid + 128u]));
    k_tg[tid]        = half(ka * k_ir * float(k_norm[tid]));
    k_tg[tid + 128u] = half(kb * k_ir * float(k_norm[tid + 128u]));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < half_r) {
        const float freq = float(cur_pos) * pow(p.theta, -float(tid * 2u) / float(rdim));
        float c, s = sincos(freq, c);
        const float q0 = float(q_tg[tid]), q1 = float(q_tg[tid + half_r]);
        q_tg[tid] = half(q0 * c - q1 * s); q_tg[tid + half_r] = half(q0 * s + q1 * c);
        const float k0 = float(k_tg[tid]), k1 = float(k_tg[tid + half_r]);
        k_tg[tid] = half(k0 * c - k1 * s); k_tg[tid + half_r] = half(k0 * s + k1 * c);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((h % kv_group) == 0u && cur_pos < p.max_seq) {
        const ulong dst_o = (ulong(cur_pos) * ulong(p.nkv) + ulong(kv_h)) * hd;
        K_cache[dst_o + tid]        = k_tg[tid];
        K_cache[dst_o + tid + 128u] = k_tg[tid + 128u];
        V_cache[dst_o + tid]        = vs[tid];
        V_cache[dst_o + tid + 128u] = vs[tid + 128u];
    }

    const float4 q0 = float4(reinterpret_cast<threadgroup const half4*>(q_tg)[lane]) * scale_log2e;
    const float4 q1 = float4(reinterpret_cast<threadgroup const half4*>(q_tg)[32u + lane]) * scale_log2e;
    device const half* kb_ptr = K_cache + ulong(kv_h) * hd;
    device const half* vb_ptr = V_cache + ulong(kv_h) * hd;
    float4 a0 = 0.0f, a1 = 0.0f; float m_i = -INFINITY, l_i = 0.0f;
    for (uint t = sgid; t < min(cur_pos, p.max_seq); t += 4u) {
        device const half4* k4 = reinterpret_cast<device const half4*>(kb_ptr + ulong(t) * kv_dim);
        device const half4* v4 = reinterpret_cast<device const half4*>(vb_ptr + ulong(t) * kv_dim);
        const float score = simd_sum(dot(q0, float4(k4[lane])) + dot(q1, float4(k4[32u + lane])));
        const float mn = max(m_i, score);
        const float al = (l_i == 0.0f) ? 0.0f : exp2(m_i - mn);
        const float pv = exp2(score - mn);
        l_i = l_i * al + pv; m_i = mn;
        a0 = a0 * al + pv * float4(v4[lane]); a1 = a1 * al + pv * float4(v4[32u + lane]);
    }
    if (sgid == 0u && cur_pos < p.max_seq) {
        const float4 kc0 = float4(reinterpret_cast<threadgroup const half4*>(k_tg)[lane]);
        const float4 kc1 = float4(reinterpret_cast<threadgroup const half4*>(k_tg)[32u + lane]);
        const float4 vc0 = float4(reinterpret_cast<device const half4*>(vs)[lane]);
        const float4 vc1 = float4(reinterpret_cast<device const half4*>(vs)[32u + lane]);
        const float score = simd_sum(dot(q0, kc0) + dot(q1, kc1));
        const float mn = max(m_i, score);
        const float al = (l_i == 0.0f) ? 0.0f : exp2(m_i - mn);
        const float pv = exp2(score - mn);
        l_i = l_i * al + pv; m_i = mn;
        a0 = a0 * al + pv * vc0; a1 = a1 * al + pv * vc1;
    }
    if (lane == 0u) { sg_m[sgid] = m_i; sg_l[sgid] = l_i; }
    threadgroup float4* s4 = reinterpret_cast<threadgroup float4*>(sg_acc);
    s4[sgid * 64u + lane]       = a0;
    s4[sgid * 64u + 32u + lane] = a1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        const float gm = max(max(sg_m[0], sg_m[1]), max(sg_m[2], sg_m[3]));
        const float w0 = (sg_l[0] > 0.0f) ? exp2(sg_m[0] - gm) : 0.0f;
        const float w1 = (sg_l[1] > 0.0f) ? exp2(sg_m[1] - gm) : 0.0f;
        const float w2 = (sg_l[2] > 0.0f) ? exp2(sg_m[2] - gm) : 0.0f;
        const float w3 = (sg_l[3] > 0.0f) ? exp2(sg_m[3] - gm) : 0.0f;
        const float gl = w0 * sg_l[0] + w1 * sg_l[1] + w2 * sg_l[2] + w3 * sg_l[3];
        const float il = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        const float4 o0 = (w0*s4[lane]     + w1*s4[64u+lane]     + w2*s4[128u+lane]     + w3*s4[192u+lane]) * il;
        const float4 o1 = (w0*s4[32u+lane] + w1*s4[96u+lane]     + w2*s4[160u+lane]     + w3*s4[224u+lane]) * il;
        const float4 g0 = float4(reinterpret_cast<device const half4*>(gs)[lane]);
        const float4 g1 = float4(reinterpret_cast<device const half4*>(gs)[32u + lane]);
        device half4* oh = reinterpret_cast<device half4*>(O + ulong(m) * (p.nh * hd) + ulong(h) * hd);
        oh[lane]       = half4(o0 / (1.0f + exp(-g0)));
        oh[32u + lane] = half4(o1 / (1.0f + exp(-g1)));
    }
}

// 10a. Prefill K/V prolog: RMSNorm + partial RoPE on K, append K/V to cache for all M tokens.
//      grid = (nkv, M, 1), tg = (128, 1, 1). Bit-identical to the cache write inside qwen35_full_attn.
kernel void qwen35_attn_kv_prolog(
    device const half*     QKV     [[buffer(0)]], // [M, nh*512 + 2*nkv*256]
    device half*           K_cache [[buffer(1)]], // [max_seq, nkv*256]
    device half*           V_cache [[buffer(2)]], // [max_seq, nkv*256]
    device const half*     k_norm  [[buffer(3)]], // [256]
    constant Q35AttnParams& p      [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]]
) {
    const uint kv_h = tgid.x, m = tgid.y;
    if (m >= p.M || kv_h >= p.nkv || p.hd != 256u) return;
    const uint hd = 256u, rdim = p.rotary_dim, half_r = rdim >> 1;
    const uint q_tot = p.nh * 512u, kv_dim = p.nkv * 256u, qkv_stride = q_tot + 2u * kv_dim;
    const uint cur_pos = p.pos + m;
    if (cur_pos >= p.max_seq) return;
    threadgroup half k_tg[256];
    threadgroup float sg_kss[4];
    device const half* row = QKV + ulong(m) * qkv_stride;
    device const half* ks  = row + q_tot + kv_h * 256u;
    const float ka = float(ks[tid]), kb = float(ks[tid + 128u]);
    const float kss = simd_sum(ka * ka + kb * kb);
    if (lane == 0u) sg_kss[sgid] = kss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float k_ir = rsqrt(((sg_kss[0] + sg_kss[1]) + (sg_kss[2] + sg_kss[3])) / 256.0f + p.eps);
    k_tg[tid]        = half(ka * k_ir * float(k_norm[tid]));
    k_tg[tid + 128u] = half(kb * k_ir * float(k_norm[tid + 128u]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < half_r) {
        const float freq = float(cur_pos) * pow(p.theta, -float(tid * 2u) / float(rdim));
        float c, s = sincos(freq, c);
        const float k0 = float(k_tg[tid]), k1 = float(k_tg[tid + half_r]);
        k_tg[tid] = half(k0 * c - k1 * s); k_tg[tid + half_r] = half(k0 * s + k1 * c);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ulong dst_o = (ulong(cur_pos) * ulong(p.nkv) + ulong(kv_h)) * hd;
    K_cache[dst_o + tid]        = k_tg[tid];
    K_cache[dst_o + tid + 128u] = k_tg[tid + 128u];
    device const half* vs = row + q_tot + kv_dim + kv_h * 256u;
    V_cache[dst_o + tid]        = vs[tid];
    V_cache[dst_o + tid + 128u] = vs[tid + 128u];
}

// 10a2. Prefill Q prolog for MPP FlashAttention: Q RMSNorm + partial RoPE on Q for all M tokens,
//       stored as half into Qrot [M, nh, 256] (row stride nh*256). grid = (nh, M, 1), tg = (128,1,1).
//       Same per-element math as the Q path inside qwen35_full_attn (float norm -> half -> RoPE -> half).
kernel void qwen35_attn_qrot_prefill(
    device const half*     QKV     [[buffer(0)]], // [M, nh*512 + 2*nkv*256]
    device half*           Qrot    [[buffer(1)]], // [M, nh, 256]
    device const half*     q_norm  [[buffer(2)]], // [256]
    constant Q35AttnParams& p      [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]]
) {
    const uint h = tgid.x, m = tgid.y;
    if (h >= p.nh || m >= p.M || p.hd != 256u) return;
    const uint hd = 256u, rdim = p.rotary_dim, half_r = rdim >> 1;
    const uint q_tot = p.nh * 512u, kv_dim = p.nkv * 256u, qkv_stride = q_tot + 2u * kv_dim;
    const uint cur_pos = p.pos + m;
    threadgroup half q_tg[256];
    threadgroup float sg_qss[4];
    device const half* qs = QKV + ulong(m) * qkv_stride + h * 512u;
    const float qa = float(qs[tid]), qb = float(qs[tid + 128u]);
    const float qss = simd_sum(qa * qa + qb * qb);
    if (lane == 0u) sg_qss[sgid] = qss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float q_ir = rsqrt(((sg_qss[0] + sg_qss[1]) + (sg_qss[2] + sg_qss[3])) / 256.0f + p.eps);
    q_tg[tid]        = half(qa * q_ir * float(q_norm[tid]));
    q_tg[tid + 128u] = half(qb * q_ir * float(q_norm[tid + 128u]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < half_r) {
        const float freq = float(cur_pos) * pow(p.theta, -float(tid * 2u) / float(rdim));
        float c, s = sincos(freq, c);
        const float q0 = float(q_tg[tid]), q1 = float(q_tg[tid + half_r]);
        q_tg[tid] = half(q0 * c - q1 * s); q_tg[tid + half_r] = half(q0 * s + q1 * c);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device half* dst = Qrot + (ulong(m) * ulong(p.nh) + ulong(h)) * hd;
    dst[tid]        = q_tg[tid];
    dst[tid + 128u] = q_tg[tid + 128u];
}

// 10b. Prefill tiled attention: BQ=4 query tokens per TG share each K/V load.
//      grid = (nh, ceil(M/4), 1), tg = (128, 1, 1). Per-token FP32 online-softmax math
//      (same t order, same SG reduction, same sigmoid gate) as qwen35_full_attn -> bit-exact.
#define Q35_PREFILL_BQ 4u
kernel void qwen35_full_attn_prefill(
    device const half*     QKV     [[buffer(0)]],
    device const half*     K_cache [[buffer(1)]],
    device const half*     V_cache [[buffer(2)]],
    device half*           O       [[buffer(3)]],
    device const half*     q_norm  [[buffer(4)]],
    device const half*     k_norm  [[buffer(5)]],
    constant Q35AttnParams& p      [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]]
) {
    const uint h = tgid.x, m0 = tgid.y * Q35_PREFILL_BQ;
    if (h >= p.nh || m0 >= p.M || p.hd != 256u) return;
    const uint hd = 256u, rdim = p.rotary_dim, half_r = rdim >> 1;
    const uint q_tot = p.nh * 512u, kv_dim = p.nkv * 256u, qkv_stride = q_tot + 2u * kv_dim;
    const uint kv_group = p.nh / p.nkv, kv_h = h / kv_group;
    const float scale_log2e = p.scale * 1.4426950408889634f;
    const uint jn = min(Q35_PREFILL_BQ, p.M - m0);

    threadgroup half  q_tg[Q35_PREFILL_BQ][256];
    threadgroup float sg_qss[Q35_PREFILL_BQ * 4u];
    threadgroup float sg_m[4], sg_l[4];
    threadgroup float sg_acc[4 * 256];

    uint cl[Q35_PREFILL_BQ];
    float qa[Q35_PREFILL_BQ], qb[Q35_PREFILL_BQ];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < Q35_PREFILL_BQ; ++j) {
        const bool valid = (j < jn);
        cl[j] = valid ? min(p.pos + m0 + j, p.max_seq) : 0u;
        if (valid) {
            device const half* row = QKV + ulong(m0 + j) * qkv_stride;
            device const half* qs  = row + h * 512u;
            qa[j] = float(qs[tid]); qb[j] = float(qs[tid + 128u]);
            const float qss = simd_sum(qa[j] * qa[j] + qb[j] * qb[j]);
            if (lane == 0u) sg_qss[j * 4u + sgid] = qss;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < Q35_PREFILL_BQ; ++j) {
        if (j < jn) {
            const float q_ir = rsqrt(((sg_qss[j * 4u + 0u] + sg_qss[j * 4u + 1u])
                                    + (sg_qss[j * 4u + 2u] + sg_qss[j * 4u + 3u])) / 256.0f + p.eps);
            q_tg[j][tid]        = half(qa[j] * q_ir * float(q_norm[tid]));
            q_tg[j][tid + 128u] = half(qb[j] * q_ir * float(q_norm[tid + 128u]));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < half_r) {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < Q35_PREFILL_BQ; ++j) {
            if (j < jn) {
                const uint cur_pos = p.pos + m0 + j;
                const float freq = float(cur_pos) * pow(p.theta, -float(tid * 2u) / float(rdim));
                float c, s = sincos(freq, c);
                const float q0 = float(q_tg[j][tid]), q1 = float(q_tg[j][tid + half_r]);
                q_tg[j][tid] = half(q0 * c - q1 * s); q_tg[j][tid + half_r] = half(q0 * s + q1 * c);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 q0v[Q35_PREFILL_BQ], q1v[Q35_PREFILL_BQ], a0v[Q35_PREFILL_BQ], a1v[Q35_PREFILL_BQ];
    float mi[Q35_PREFILL_BQ], li[Q35_PREFILL_BQ];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < Q35_PREFILL_BQ; ++j) {
        q0v[j] = float4(reinterpret_cast<threadgroup const half4*>(q_tg[j])[lane]) * scale_log2e;
        q1v[j] = float4(reinterpret_cast<threadgroup const half4*>(q_tg[j])[32u + lane]) * scale_log2e;
        a0v[j] = 0.0f; a1v[j] = 0.0f; mi[j] = -INFINITY; li[j] = 0.0f;
    }
    device const half* kb_ptr = K_cache + ulong(kv_h) * hd;
    device const half* vb_ptr = V_cache + ulong(kv_h) * hd;
    const uint t_limit_all = min(p.pos + m0 + jn - 1u, p.max_seq);
    for (uint t = sgid; t < t_limit_all; t += 4u) {
        device const half4* k4 = reinterpret_cast<device const half4*>(kb_ptr + ulong(t) * kv_dim);
        device const half4* v4 = reinterpret_cast<device const half4*>(vb_ptr + ulong(t) * kv_dim);
        const float4 kf0 = float4(k4[lane]), kf1 = float4(k4[32u + lane]);
        const float4 vf0 = float4(v4[lane]), vf1 = float4(v4[32u + lane]);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < Q35_PREFILL_BQ; ++j) {
            if (t < cl[j]) {
                const float score = simd_sum(dot(q0v[j], kf0) + dot(q1v[j], kf1));
                const float mn = max(mi[j], score);
                const float al = (li[j] == 0.0f) ? 0.0f : exp2(mi[j] - mn);
                const float pv = exp2(score - mn);
                li[j] = li[j] * al + pv; mi[j] = mn;
                a0v[j] = a0v[j] * al + pv * vf0; a1v[j] = a1v[j] * al + pv * vf1;
            }
        }
    }
    if (sgid == 0u) {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < Q35_PREFILL_BQ; ++j) {
            const uint cur_pos = p.pos + m0 + j;
            if (j < jn && cur_pos < p.max_seq) {
                const ulong ko = (ulong(cur_pos) * ulong(p.nkv) + ulong(kv_h)) * hd;
                device const half4* kc = reinterpret_cast<device const half4*>(K_cache + ko);
                device const half4* vc = reinterpret_cast<device const half4*>(V_cache + ko);
                const float score = simd_sum(dot(q0v[j], float4(kc[lane])) + dot(q1v[j], float4(kc[32u + lane])));
                const float mn = max(mi[j], score);
                const float al = (li[j] == 0.0f) ? 0.0f : exp2(mi[j] - mn);
                const float pv = exp2(score - mn);
                li[j] = li[j] * al + pv; mi[j] = mn;
                a0v[j] = a0v[j] * al + pv * float4(vc[lane]);
                a1v[j] = a1v[j] * al + pv * float4(vc[32u + lane]);
            }
        }
    }
    threadgroup float4* s4 = reinterpret_cast<threadgroup float4*>(sg_acc);
    for (uint j = 0u; j < jn; ++j) {
        const uint m = m0 + j;
        if (lane == 0u) { sg_m[sgid] = mi[j]; sg_l[sgid] = li[j]; }
        s4[sgid * 64u + lane]       = a0v[j];
        s4[sgid * 64u + 32u + lane] = a1v[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid == 0u) {
            const float gm = max(max(sg_m[0], sg_m[1]), max(sg_m[2], sg_m[3]));
            const float w0 = (sg_l[0] > 0.0f) ? exp2(sg_m[0] - gm) : 0.0f;
            const float w1 = (sg_l[1] > 0.0f) ? exp2(sg_m[1] - gm) : 0.0f;
            const float w2 = (sg_l[2] > 0.0f) ? exp2(sg_m[2] - gm) : 0.0f;
            const float w3 = (sg_l[3] > 0.0f) ? exp2(sg_m[3] - gm) : 0.0f;
            const float gl = w0 * sg_l[0] + w1 * sg_l[1] + w2 * sg_l[2] + w3 * sg_l[3];
            const float il = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
            const float4 o0 = (w0*s4[lane]     + w1*s4[64u+lane]     + w2*s4[128u+lane]     + w3*s4[192u+lane]) * il;
            const float4 o1 = (w0*s4[32u+lane] + w1*s4[96u+lane]     + w2*s4[160u+lane]     + w3*s4[224u+lane]) * il;
            device const half* gs = QKV + ulong(m) * qkv_stride + h * 512u + 256u;
            const float4 g0 = float4(reinterpret_cast<device const half4*>(gs)[lane]);
            const float4 g1 = float4(reinterpret_cast<device const half4*>(gs)[32u + lane]);
            device half4* oh = reinterpret_cast<device half4*>(O + ulong(m) * (p.nh * hd) + ulong(h) * hd);
            oh[lane]       = half4(o0 / (1.0f + exp(-g0)));
            oh[32u + lane] = half4(o1 / (1.0f + exp(-g1)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#undef Q35_PREFILL_BQ

// 10c. Tiled causal prefill BQ=8 / BK=8, HALF-WARP 16-lane-per-query mapping
//      (hd=256, rotary_dim=64): 4 warps; each warp splits into two 16-lane halves,
//      each half owns one query (16 dims/lane = 4 float4). 16-lane xor reductions cut
//      score-reduction cost (4 shuffle+add vs 10 for full-warp simd_sum) and both
//      queries' softmax run in parallel across the two halves. K/V 8-row tiles (8 KB)
//      staged in TG and shared by all 8 queries; block online softmax (1 rescale per 8 keys).
//      grid = (nh, ceil(M/8), 1), tg = (128, 1, 1).
#define Q35_PFBQ 8u
#define Q35_PFBK 8u
static inline float q35_hsum16(float v) {
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}
kernel void qwen35_full_attn_prefill_tiled(
    device const half*     QKV     [[buffer(0)]],
    device const half*     K_cache [[buffer(1)]],
    device const half*     V_cache [[buffer(2)]],
    device half*           O       [[buffer(3)]],
    device const half*     q_norm  [[buffer(4)]],
    device const half*     k_norm  [[buffer(5)]],
    constant Q35AttnParams& p      [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]]
) {
    const uint h = tgid.x, m0 = tgid.y * Q35_PFBQ;
    if (h >= p.nh || m0 >= p.M || p.hd != 256u || p.rotary_dim != 64u) return;
    const uint hd = 256u, rdim = 64u;
    const uint q_tot = p.nh * 512u, kv_dim = p.nkv * 256u, qkv_stride = q_tot + 2u * kv_dim;
    const uint kv_group = p.nh / p.nkv, kv_h = h / kv_group;
    const float scale_log2e = p.scale * 1.4426950408889634f;
    const uint jn = min(Q35_PFBQ, p.M - m0);
    const uint half_id = lane >> 4;
    const uint ll = lane & 15u;
    const uint j = sgid * 2u + half_id;
    const bool jvalid = (j < jn);
    const uint mrow = m0 + (jvalid ? j : 0u);

    threadgroup half k_tg[Q35_PFBK * 256u];
    threadgroup half v_tg[Q35_PFBK * 256u];
    threadgroup half4* k4tg = reinterpret_cast<threadgroup half4*>(k_tg);
    threadgroup half4* v4tg = reinterpret_cast<threadgroup half4*>(v_tg);

    // Phase 1: Q RMSNorm + partial RoPE (all lanes execute reductions uniformly).
    device const half4* qn4 = reinterpret_cast<device const half4*>(q_norm);
    const float4 qw0 = float4(qn4[ll * 4u + 0u]), qw1 = float4(qn4[ll * 4u + 1u]);
    const float4 qw2 = float4(qn4[ll * 4u + 2u]), qw3 = float4(qn4[ll * 4u + 3u]);
    device const half4* qs4 = reinterpret_cast<device const half4*>(QKV + ulong(mrow) * qkv_stride + h * 512u);
    float4 x0 = float4(qs4[ll * 4u + 0u]), x1 = float4(qs4[ll * 4u + 1u]);
    float4 x2 = float4(qs4[ll * 4u + 2u]), x3 = float4(qs4[ll * 4u + 3u]);
    const float qss = q35_hsum16(dot(x0, x0) + dot(x1, x1) + dot(x2, x2) + dot(x3, x3));
    const float q_ir = rsqrt(qss / 256.0f + p.eps);
    x0 *= q_ir * qw0; x1 *= q_ir * qw1; x2 *= q_ir * qw2; x3 *= q_ir * qw3;
    // RoPE partner = lane xor 2 (ll ^ 2: dims 0..15 <-> 32..47, 16..31 <-> 48..63).
    float4 xp0 = float4(simd_shuffle_xor(x0.x, 2u), simd_shuffle_xor(x0.y, 2u), simd_shuffle_xor(x0.z, 2u), simd_shuffle_xor(x0.w, 2u));
    float4 xp1 = float4(simd_shuffle_xor(x1.x, 2u), simd_shuffle_xor(x1.y, 2u), simd_shuffle_xor(x1.z, 2u), simd_shuffle_xor(x1.w, 2u));
    float4 xp2 = float4(simd_shuffle_xor(x2.x, 2u), simd_shuffle_xor(x2.y, 2u), simd_shuffle_xor(x2.z, 2u), simd_shuffle_xor(x2.w, 2u));
    float4 xp3 = float4(simd_shuffle_xor(x3.x, 2u), simd_shuffle_xor(x3.y, 2u), simd_shuffle_xor(x3.z, 2u), simd_shuffle_xor(x3.w, 2u));
    if (ll < 4u) {
        const uint ibase = (ll & 1u) * 16u;
        const float freq = float(p.pos + mrow);
        float cc[16], ss[16];
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 16u; ++r) {
            const float th = pow(p.theta, -float((ibase + r) * 2u) / float(rdim));
            ss[r] = sincos(freq * th, cc[r]);
        }
        float4
            a0 = x0, a1 = x1, a2 = x2, a3 = x3;
        if (ll < 2u) {
            a0 = float4(x0.x*cc[0]-xp0.x*ss[0], x0.y*cc[1]-xp0.y*ss[1], x0.z*cc[2]-xp0.z*ss[2], x0.w*cc[3]-xp0.w*ss[3]);
            a1 = float4(x1.x*cc[4]-xp1.x*ss[4], x1.y*cc[5]-xp1.y*ss[5], x1.z*cc[6]-xp1.z*ss[6], x1.w*cc[7]-xp1.w*ss[7]);
            a2 = float4(x2.x*cc[8]-xp2.x*ss[8], x2.y*cc[9]-xp2.y*ss[9], x2.z*cc[10]-xp2.z*ss[10], x2.w*cc[11]-xp2.w*ss[11]);
            a3 = float4(x3.x*cc[12]-xp3.x*ss[12], x3.y*cc[13]-xp3.y*ss[13], x3.z*cc[14]-xp3.z*ss[14], x3.w*cc[15]-xp3.w*ss[15]);
        } else {
            a0 = float4(xp0.x*ss[0]+x0.x*cc[0], xp0.y*ss[1]+x0.y*cc[1], xp0.z*ss[2]+x0.z*cc[2], xp0.w*ss[3]+x0.w*cc[3]);
            a1 = float4(xp1.x*ss[4]+x1.x*cc[4], xp1.y*ss[5]+x1.y*cc[5], xp1.z*ss[6]+x1.z*cc[6], xp1.w*ss[7]+x1.w*cc[7]);
            a2 = float4(xp2.x*ss[8]+x2.x*cc[8], xp2.y*ss[9]+x2.y*cc[9], xp2.z*ss[10]+x2.z*cc[10], xp2.w*ss[11]+x2.w*cc[11]);
            a3 = float4(xp3.x*ss[12]+x3.x*cc[12], xp3.y*ss[13]+x3.y*cc[13], xp3.z*ss[14]+x3.z*cc[14], xp3.w*ss[15]+x3.w*cc[15]);
        }
        x0 = a0; x1 = a1; x2 = a2; x3 = a3;
    }
    const float4 qx0 = x0 * scale_log2e, qx1 = x1 * scale_log2e;
    const float4 qx2 = x2 * scale_log2e, qx3 = x3 * scale_log2e;
    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
    float mi = -INFINITY, li = 0.0f;

    const uint t_end_tg = min(p.pos + m0 + jn, p.max_seq);
    const uint n_tiles = (t_end_tg + Q35_PFBK - 1u) / Q35_PFBK;
    device const half* kb_base = K_cache + ulong(kv_h) * hd;
    device const half* vb_base = V_cache + ulong(kv_h) * hd;
    for (uint ti = 0u; ti < n_tiles; ++ti) {
        const uint tb = ti * Q35_PFBK;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
            const uint idx = tid + r * 128u;
            const uint tr = idx >> 6;
            const uint c = idx & 63u;
            const uint t = tb + tr;
            half4 kv = half4(0.0h), vv = half4(0.0h);
            if (t < t_end_tg) {
                kv = reinterpret_cast<device const half4*>(kb_base + ulong(t) * kv_dim)[c];
                vv = reinterpret_cast<device const half4*>(vb_base + ulong(t) * kv_dim)[c];
            }
            k4tg[idx] = kv;
            v4tg[idx] = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float sc[Q35_PFBK];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < Q35_PFBK; ++k) {
            const float4 kf0 = float4(k4tg[(k * 64u) + ll * 4u + 0u]);
            const float4 kf1 = float4(k4tg[(k * 64u) + ll * 4u + 1u]);
            const float4 kf2 = float4(k4tg[(k * 64u) + ll * 4u + 2u]);
            const float4 kf3 = float4(k4tg[(k * 64u) + ll * 4u + 3u]);
            const float ds = q35_hsum16(dot(qx0, kf0) + dot(qx1, kf1) + dot(qx2, kf2) + dot(qx3, kf3));
            const uint t = tb + k;
            const bool valid = jvalid && (t < t_end_tg) && (t <= p.pos + mrow);
            sc[k] = valid ? ds : -INFINITY;
        }
        float mx = -INFINITY;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < Q35_PFBK; ++k) mx = max(mx, sc[k]);
        if (jvalid && mx > -INFINITY) {
            const float nm = max(mi, mx);
            const float al = (li == 0.0f) ? 0.0f : exp2(mi - nm);
            a0 *= al; a1 *= al; a2 *= al; a3 *= al; li *= al;
            float lsum = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < Q35_PFBK; ++k) {
                const float pv = (sc[k] == -INFINITY) ? 0.0f : exp2(sc[k] - nm);
                lsum += pv;
                sc[k] = pv;
            }
            li += lsum;
            mi = nm;
        } else {
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < Q35_PFBK; ++k) sc[k] = 0.0f;
        }
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < Q35_PFBK; ++k) {
            const float pv = sc[k];
            const float4 vf0 = float4(v4tg[(k * 64u) + ll * 4u + 0u]);
            const float4 vf1 = float4(v4tg[(k * 64u) + ll * 4u + 1u]);
            const float4 vf2 = float4(v4tg[(k * 64u) + ll * 4u + 2u]);
            const float4 vf3 = float4(v4tg[(k * 64u) + ll * 4u + 3u]);
            a0 = fma(pv, vf0, a0); a1 = fma(pv, vf1, a1);
            a2 = fma(pv, vf2, a2); a3 = fma(pv, vf3, a3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (jvalid) {
        const float il = (li > 0.0f) ? (1.0f / li) : 0.0f;
        device const half4* gs4 = reinterpret_cast<device const half4*>(QKV + ulong(mrow) * qkv_stride + h * 512u + 256u);
        device half4* oh4 = reinterpret_cast<device half4*>(O + ulong(mrow) * (p.nh * hd) + ulong(h) * hd);
        const float4 g0 = float4(gs4[ll * 4u + 0u]), g1 = float4(gs4[ll * 4u + 1u]);
        const float4 g2 = float4(gs4[ll * 4u + 2u]), g3 = float4(gs4[ll * 4u + 3u]);
        oh4[ll * 4u + 0u] = half4((a0 * il) / (1.0f + exp(-g0)));
        oh4[ll * 4u + 1u] = half4((a1 * il) / (1.0f + exp(-g1)));
        oh4[ll * 4u + 2u] = half4((a2 * il) / (1.0f + exp(-g2)));
        oh4[ll * 4u + 3u] = half4((a3 * il) / (1.0f + exp(-g3)));
    }
}
#undef Q35_PFBQ
#undef Q35_PFBK

kernel void argmax_reduce_q35(
    device const float* tg_vals [[buffer(0)]], device const uint* tg_idxs [[buffer(1)]],
    device uint* out_tok [[buffer(2)]], constant uint& count [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    float bv = -INFINITY; uint bi = 0xFFFFFFFFu;
    for (uint i = tid; i < count; i += 256u) {
        if (tg_vals[i] > bv || (tg_vals[i] == bv && tg_idxs[i] < bi)) { bv = tg_vals[i]; bi = tg_idxs[i]; }
    }
    threadgroup float sv[8]; threadgroup uint si[8];
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_xor(bv, off); uint oi = simd_shuffle_xor(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if ((tid & 31u) == 0u) { sv[tid >> 5] = bv; si[tid >> 5] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float fv = sv[0]; uint fi = si[0];
        for (uint s = 1u; s < 8u; ++s) if (sv[s] > fv || (sv[s] == fv && si[s] < fi)) { fv = sv[s]; fi = si[s]; }
        out_tok[0] = fi;
    }
}


// 11. Affine Q4 group-32 GEMV for Bonsai 2.5 MTP v2 draft head (1 uint4 = 32 nibbles)
//     SWAR uint32 order: (u >> 0) & 0x0F0F0F0Fu -> elems [0..3], (u >> 4) -> elems [4..7].
//     grid = ((N + 7) / 8, M, 1), tg = (64, 1, 1) -> 2 SGs x 4 rows x 8 lanes = 8 rows/TG.
kernel void gemv_q4_g32_q35(
    device const half*        X      [[buffer(0)]],
    device const uint4*       W      [[buffer(1)]], // [N, K/32]
    device const half*        scales [[buffer(2)]], // [N, K/32]
    device const half*        biases [[buffer(3)]], // [N, K/32]
    device half*              Y      [[buffer(4)]], // [M, N]
    constant Q35LinearParams& p      [[buffer(5)]], // num_g = K / 32
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint2 tg    [[threadgroup_position_in_grid]]
) {
    const uint row = tg.x * 8u + sg_id * 4u + (lane >> 3);
    const uint sl  = lane & 7u;
    const uint m   = tg.y;
    if (row >= p.N || m >= p.M) return;
    const uint ng = p.num_g;
    device const uint4* Wr = W + ulong(row) * ng;
    device const half*  Sr = scales + ulong(row) * ng;
    device const half*  Br = biases + ulong(row) * ng;
    device const half4* X4 = reinterpret_cast<device const half4*>(X + ulong(m) * p.K);

    float acc = 0.0f;
    for (uint g = sl; g < ng; g += 8u) {
        const uint4 raw = Wr[g];
        device const half4* xp = X4 + g * 8u;
        half4 h0 = half4(0.0h), h1 = half4(0.0h), sx = half4(0.0h);
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            const uint u = raw[c];
            const half4 x0 = xp[c * 2u + 0u], x1 = xp[c * 2u + 1u];
            h0 = fma(half4(as_type<uchar4>(u & 0x0F0F0F0Fu)), x0, h0);
            h1 = fma(half4(as_type<uchar4>((u >> 4) & 0x0F0F0F0Fu)), x1, h1);
            sx += x0 + x1;
        }
        const half4 qd = h0 + h1;
        const float dot_q = float(qd.x + qd.y) + float(qd.z + qd.w);
        const float sum_x = float(sx.x + sx.y) + float(sx.z + sx.w);
        acc += fma(dot_q, float(Sr[g]), sum_x * float(Br[g]));
    }
    acc += simd_shuffle_xor(acc, 4u);
    acc += simd_shuffle_xor(acc, 2u);
    acc += simd_shuffle_xor(acc, 1u);
    if (sl == 0u) Y[ulong(m) * p.N + row] = half(acc);
}

// 12. Fused RMSNorm(A, wA) || RMSNorm(B, wB) -> Out [M, 2*D] for MTP eh_proj input
kernel void rmsnorm_concat2_f16_q35(
    device const half*      A   [[buffer(0)]],
    device const half*      wA  [[buffer(1)]],
    device const half*      B   [[buffer(2)]],
    device const half*      wB  [[buffer(3)]],
    device half*            Out [[buffer(4)]],
    constant Q35NormParams& p   [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint ln  [[thread_index_in_simdgroup]], uint2 tgid [[threadgroup_position_in_grid]]
) {
    const uint row = tgid.x, part = tgid.y; // part=0 -> A->[0:D], part=1 -> B->[D:2D]
    if (row >= p.M) return;
    const uint d4 = p.D >> 2;
    device const half4* x4 = reinterpret_cast<device const half4*>((part == 0u ? A : B) + ulong(row) * p.D);
    device const half4* w4 = reinterpret_cast<device const half4*>(part == 0u ? wA : wB);
    device half4*       o4 = reinterpret_cast<device half4*>(Out + ulong(row) * (2u * p.D) + part * p.D);
    float ss = 0.0f;
    {
        uint i = tid;
        // 4x batched loads (same accumulation order i, i+128, i+256, i+384)
        for (; i + 384u < d4; i += 512u) {
            const float4 a = float4(x4[i]);          const float4 b = float4(x4[i + 128u]);
            const float4 c = float4(x4[i + 256u]);   const float4 d = float4(x4[i + 384u]);
            ss += dot(a, a); ss += dot(b, b); ss += dot(c, c); ss += dot(d, d);
        }
        for (; i < d4; i += 128u) { float4 xv = float4(x4[i]); ss += dot(xv, xv); }
    }
    threadgroup float sr[4];
    float sv = simd_sum(ss);
    if (ln == 0u) sr[sg] = sv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) sr[0] = rsqrt(((sr[0] + sr[1]) + (sr[2] + sr[3])) / float(p.D) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float ir = sr[0];
    {
        uint i = tid;
        for (; i + 384u < d4; i += 512u) {
            const float4 xa = float4(x4[i]),        wa = float4(w4[i]);
            const float4 xb = float4(x4[i + 128u]), wb = float4(w4[i + 128u]);
            const float4 xc = float4(x4[i + 256u]), wc = float4(w4[i + 256u]);
            const float4 xd = float4(x4[i + 384u]), wd = float4(w4[i + 384u]);
            o4[i]        = half4(xa * ir * wa);
            o4[i + 128u] = half4(xb * ir * wb);
            o4[i + 256u] = half4(xc * ir * wc);
            o4[i + 384u] = half4(xd * ir * wd);
        }
        for (; i < d4; i += 128u) o4[i] = half4(float4(x4[i]) * ir * float4(w4[i]));
    }
}

// 13. Multi-row argmax reduction: grid=(M,1,1), tg=(256,1,1) -> out_tok[0..M-1]
kernel void argmax_reduce_mt_q35(
    device const float* tg_vals [[buffer(0)]], device const uint* tg_idxs [[buffer(1)]],
    device uint* out_tok [[buffer(2)]], constant uint& count [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]], uint m [[threadgroup_position_in_grid]]
) {
    device const float* vr = tg_vals + ulong(m) * count;
    device const uint*  ir = tg_idxs + ulong(m) * count;
    float bv = -INFINITY; uint bi = 0xFFFFFFFFu;
    for (uint i = tid; i < count; i += 256u) {
        if (vr[i] > bv || (vr[i] == bv && ir[i] < bi)) { bv = vr[i]; bi = ir[i]; }
    }
    threadgroup float sv[8]; threadgroup uint si[8];
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_xor(bv, off); uint oi = simd_shuffle_xor(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if ((tid & 31u) == 0u) { sv[tid >> 5] = bv; si[tid >> 5] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float fv = sv[0]; uint fi = si[0];
        for (uint s = 1u; s < 8u; ++s) if (sv[s] > fv || (sv[s] == fv && si[s] < fi)) { fv = sv[s]; fi = si[s]; }
        out_tok[m] = fi;
    }
}

// 14. Weight-reusing M=2 affine Q4 group-32 GEMV for MTP catch-up / prefill pairs
kernel void gemv_q4_g32_q35_m2(
    device const half*        X      [[buffer(0)]],
    device const uint4*       W      [[buffer(1)]],
    device const half*        scales [[buffer(2)]],
    device const half*        biases [[buffer(3)]],
    device half*              Y      [[buffer(4)]],
    constant Q35LinearParams& p      [[buffer(5)]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint2 tg    [[threadgroup_position_in_grid]]
) {
    const uint row = tg.x * 8u + sg_id * 4u + (lane >> 3);
    const uint sl  = lane & 7u;
    const uint m0  = tg.y * 2u;
    if (row >= p.N || m0 + 1u >= p.M) return;
    const uint ng = p.num_g;
    device const uint4* Wr = W + ulong(row) * ng;
    device const half*  Sr = scales + ulong(row) * ng;
    device const half*  Br = biases + ulong(row) * ng;
    device const half4* X0 = reinterpret_cast<device const half4*>(X + ulong(m0) * p.K);
    device const half4* X1 = reinterpret_cast<device const half4*>(X + ulong(m0 + 1u) * p.K);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint g = sl; g < ng; g += 8u) {
        const uint4 raw = Wr[g];
        const float sv = float(Sr[g]), bv = float(Br[g]);
        half4 h0 = 0.0h, h1 = 0.0h, sx0 = 0.0h, sx1 = 0.0h;
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            const uint u = raw[c];
            const half4 w0 = half4(as_type<uchar4>(u & 0x0F0F0F0Fu));
            const half4 w1 = half4(as_type<uchar4>((u >> 4) & 0x0F0F0F0Fu));
            const half4 a0 = X0[g * 8u + c * 2u], a1 = X0[g * 8u + c * 2u + 1u];
            const half4 b0 = X1[g * 8u + c * 2u], b1 = X1[g * 8u + c * 2u + 1u];
            h0 = fma(w0, a0, h0); h0 = fma(w1, a1, h0); sx0 += a0 + a1;
            h1 = fma(w0, b0, h1); h1 = fma(w1, b1, h1); sx1 += b0 + b1;
        }
        acc0 += fma(float(h0.x + h0.y) + float(h0.z + h0.w), sv, (float(sx0.x + sx0.y) + float(sx0.z + sx0.w)) * bv);
        acc1 += fma(float(h1.x + h1.y) + float(h1.z + h1.w), sv, (float(sx1.x + sx1.y) + float(sx1.z + sx1.w)) * bv);
    }
    acc0 += simd_shuffle_xor(acc0, 4u); acc0 += simd_shuffle_xor(acc0, 2u); acc0 += simd_shuffle_xor(acc0, 1u);
    acc1 += simd_shuffle_xor(acc1, 4u); acc1 += simd_shuffle_xor(acc1, 2u); acc1 += simd_shuffle_xor(acc1, 1u);
    if (sl == 0u) {
        Y[ulong(m0) * p.N + row] = half(acc0);
        Y[ulong(m0 + 1u) * p.N + row] = half(acc1);
    }
}

// 15. M=1 LM Head + per-TG Top-2 (zero extra DRAM reads) for adaptive MTP K in {1, 2}
kernel void lm_head_m1_top2_q35(
    device const half*  x       [[buffer(0)]],
    device const uint4* W_q2    [[buffer(1)]],
    device const half*  scales  [[buffer(2)]],
    device float*       tg_vals [[buffer(3)]], // [2 * n_tgs]
    device uint*        tg_idxs [[buffer(4)]], // [2 * n_tgs]
    device const float* GS      [[buffer(5)]],
    constant uint2&     vp      [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]], uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint tg_id [[threadgroup_position_in_grid]]
) {
    const uint r = lane >> 3, sl = lane & 7u, v = tg_id * 8u + sg_id * 4u + r;
    float sum = -INFINITY;
    if (v < vp.x) {
        const uint num_g = vp.y >> 7;
        device const half4* x4 = reinterpret_cast<device const half4*>(x);
        device const uint4* w4 = W_q2 + ulong(v) * (num_g * 2u);
        device const half*  sr = scales + ulong(v) * num_g;
        float acc = 0.0f;
        for (uint g = sl; g < num_g; g += 8u) {
            const uint4 r0 = w4[g * 2u + 0u], r1 = w4[g * 2u + 1u];
            device const half4* xp = x4 + g * 32u;
            half4 h = 0.0h;
            #pragma clang loop unroll(full)
            for (uint hi = 0u; hi < 2u; ++hi) {
                const uint4 rr = (hi == 0u) ? r0 : r1;
                device const half4* xh = xp + hi * 16u;
                #pragma clang loop unroll(full)
                for (uint c = 0u; c < 4u; ++c) {
                    const uint u = rr[c];
                    h = fma(half4(as_type<uchar4>((u >> 0) & 0x03030303u)), xh[c*4+0], h);
                    h = fma(half4(as_type<uchar4>((u >> 2) & 0x03030303u)), xh[c*4+1], h);
                    h = fma(half4(as_type<uchar4>((u >> 4) & 0x03030303u)), xh[c*4+2], h);
                    h = fma(half4(as_type<uchar4>((u >> 6) & 0x03030303u)), xh[c*4+3], h);
                }
            }
            acc += gemv_g128_group_term(h, GS[g], float(sr[g]));
        }
        acc += simd_shuffle_xor(acc, 4u); acc += simd_shuffle_xor(acc, 2u); acc += simd_shuffle_xor(acc, 1u);
        sum = acc;
    }
    threadgroup float sv[8]; threadgroup uint si[8];
    if (sl == 0u) { sv[sg_id * 4u + r] = sum; si[sg_id * 4u + r] = v; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float b1 = -INFINITY, b2 = -INFINITY; uint i1 = 0xFFFFFFFFu, i2 = 0xFFFFFFFFu;
        for (uint i = 0u; i < 8u; ++i) {
            const float val = sv[i]; const uint idx = si[i];
            if (val > b1 || (val == b1 && idx < i1)) { b2 = b1; i2 = i1; b1 = val; i1 = idx; }
            else if (val > b2 || (val == b2 && idx < i2)) { b2 = val; i2 = idx; }
        }
        const uint n_tgs = (vp.x + 7u) / 8u;
        tg_vals[tg_id] = b1; tg_idxs[tg_id] = i1;
        tg_vals[n_tgs + tg_id] = b2; tg_idxs[n_tgs + tg_id] = i2;
    }
}

kernel void top2_reduce_q35(
    device const float* tg_vals [[buffer(0)]], device const uint* tg_idxs [[buffer(1)]],
    device uint* out_tok [[buffer(2)]], constant uint& count [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint total = count * 2u;
    float b1 = -INFINITY, b2 = -INFINITY; uint i1 = 0xFFFFFFFFu, i2 = 0xFFFFFFFFu;
    for (uint i = tid; i < total; i += 256u) {
        const float val = tg_vals[i]; const uint idx = tg_idxs[i];
        if (val > b1 || (val == b1 && idx < i1)) { b2 = b1; i2 = i1; b1 = val; i1 = idx; }
        else if (val > b2 || (val == b2 && idx < i2)) { b2 = val; i2 = idx; }
    }
    threadgroup float s1v[8], s2v[8]; threadgroup uint s1i[8], s2i[8];
    const uint sg = tid >> 5, ln = tid & 31u;
    // Store each thread's top-2 via simple serial per-lane scan inside TG
    threadgroup float t1v[256], t2v[256]; threadgroup uint t1i[256], t2i[256];
    t1v[tid] = b1; t1i[tid] = i1; t2v[tid] = b2; t2i[tid] = i2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ln == 0u) {
        float sb1 = -INFINITY, sb2 = -INFINITY; uint si1 = 0xFFFFFFFFu, si2 = 0xFFFFFFFFu;
        const uint base = sg * 32u;
        for (uint k = 0u; k < 32u; ++k) {
            const float v_a = t1v[base + k]; const uint id_a = t1i[base + k];
            if (v_a > sb1 || (v_a == sb1 && id_a < si1)) { sb2 = sb1; si2 = si1; sb1 = v_a; si1 = id_a; }
            else if (v_a > sb2 || (v_a == sb2 && id_a < si2)) { sb2 = v_a; si2 = id_a; }
            const float v_b = t2v[base + k]; const uint id_b = t2i[base + k];
            if (v_b > sb1 || (v_b == sb1 && id_b < si1)) { sb2 = sb1; si2 = si1; sb1 = v_b; si1 = id_b; }
            else if (v_b > sb2 || (v_b == sb2 && id_b < si2)) { sb2 = v_b; si2 = id_b; }
        }
        s1v[sg] = sb1; s1i[sg] = si1; s2v[sg] = sb2; s2i[sg] = si2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float fb1 = -INFINITY, fb2 = -INFINITY; uint fi1 = 0xFFFFFFFFu, fi2 = 0xFFFFFFFFu;
        for (uint s = 0u; s < 8u; ++s) {
            const float v_a = s1v[s]; const uint id_a = s1i[s];
            if (v_a > fb1 || (v_a == fb1 && id_a < fi1)) { fb2 = fb1; fi2 = fi1; fb1 = v_a; fi1 = id_a; }
            else if (v_a > fb2 || (v_a == fb2 && id_a < fi2)) { fb2 = v_a; fi2 = id_a; }
            const float v_b = s2v[s]; const uint id_b = s2i[s];
            if (v_b > fb1 || (v_b == fb1 && id_b < fi1)) { fb2 = fb1; fi2 = fi1; fb1 = v_b; fi1 = id_b; }
            else if (v_b > fb2 || (v_b == fb2 && id_b < fi2)) { fb2 = v_b; fi2 = id_b; }
        }
        out_tok[0] = fi1;
        out_tok[1] = as_type<uint>(fb1 - fb2);
    }
}

// 17. Qwen3.5 hd=256 Split-KV Flash-Decoding for M=1..4, pos >= 256 (16 splits per head)
//     prep:   grid=(nh, M, 1), tg=(128, 1, 1) -> q_rot[M, nh, 256], appends K/V[pos+m]
//     stage1: grid=(nh, 16, M), tg=(128, 1, 1) -> part[M, nh, 16, 260] FP32 (0..255 acc, 256 m, 257 l, 258/259 pad)
//     reduce: grid=(nh, M, 1), tg=(32, 1, 1)  -> O[M, nh, 256] * sigmoid(gate)
//     NOTE: 260-float stride keeps every split 16-byte aligned for float4 access.
kernel void qwen35_attn_prep_m1(
    device const half*      QKV     [[buffer(0)]],
    device half*            K_cache [[buffer(1)]],
    device half*            V_cache [[buffer(2)]],
    device half*            q_rot   [[buffer(3)]],
    device const half*      q_norm  [[buffer(4)]],
    device const half*      k_norm  [[buffer(5)]],
    constant Q35AttnParams& p       [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sgid [[simdgroup_index_in_threadgroup]]
) {
    const uint h = tgid.x, m = tgid.y;
    if (h >= p.nh || m >= p.M || p.hd != 256u) return;
    const uint hd = 256u, rdim = p.rotary_dim, half_r = rdim >> 1;
    const uint q_tot = p.nh * 512u, kv_dim = p.nkv * 256u, qkv_stride = q_tot + 2u * kv_dim;
    const uint kv_group = p.nh / p.nkv, kv_h = h / kv_group;
    const uint cur_pos = p.pos + m;
    threadgroup half q_tg[256], k_tg[256];
    threadgroup float sg_qss[4], sg_kss[4];

    device const half* row = QKV + ulong(m) * qkv_stride;
    device const half* qs = row + h * 512u;
    device const half* ks = row + q_tot + kv_h * 256u;
    device const half* vs = row + q_tot + kv_dim + kv_h * 256u;
    const float qa = float(qs[tid]), qb = float(qs[tid + 128u]);
    const float ka = float(ks[tid]), kb = float(ks[tid + 128u]);
    const float qss = simd_sum(qa * qa + qb * qb);
    const float kss = simd_sum(ka * ka + kb * kb);
    if (lane == 0u) { sg_qss[sgid] = qss; sg_kss[sgid] = kss; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float q_ir = rsqrt(((sg_qss[0] + sg_qss[1]) + (sg_qss[2] + sg_qss[3])) / 256.0f + p.eps);
    const float k_ir = rsqrt(((sg_kss[0] + sg_kss[1]) + (sg_kss[2] + sg_kss[3])) / 256.0f + p.eps);
    q_tg[tid]        = half(qa * q_ir * float(q_norm[tid]));
    q_tg[tid + 128u] = half(qb * q_ir * float(q_norm[tid + 128u]));
    k_tg[tid]        = half(ka * k_ir * float(k_norm[tid]));
    k_tg[tid + 128u] = half(kb * k_ir * float(k_norm[tid + 128u]));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < half_r) {
        const float freq = float(cur_pos) * pow(p.theta, -float(tid * 2u) / float(rdim));
        float c, s = sincos(freq, c);
        const float q0 = float(q_tg[tid]), q1 = float(q_tg[tid + half_r]);
        q_tg[tid] = half(q0 * c - q1 * s); q_tg[tid + half_r] = half(q0 * s + q1 * c);
        const float k0 = float(k_tg[tid]), k1 = float(k_tg[tid + half_r]);
        k_tg[tid] = half(k0 * c - k1 * s); k_tg[tid + half_r] = half(k0 * s + k1 * c);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device half* qr_out = q_rot + (ulong(m) * p.nh + ulong(h)) * hd;
    qr_out[tid] = q_tg[tid]; qr_out[tid + 128u] = q_tg[tid + 128u];
    if ((h % kv_group) == 0u && cur_pos < p.max_seq) {
        const ulong dst_o = (ulong(cur_pos) * ulong(p.nkv) + ulong(kv_h)) * hd;
        K_cache[dst_o + tid]        = k_tg[tid];
        K_cache[dst_o + tid + 128u] = k_tg[tid + 128u];
        V_cache[dst_o + tid]        = vs[tid];
        V_cache[dst_o + tid + 128u] = vs[tid + 128u];
    }
}

kernel void qwen35_split_kv_stage1(
    device const half*      q_rot   [[buffer(0)]],
    device const half*      K_cache [[buffer(1)]],
    device const half*      V_cache [[buffer(2)]],
    device float*           part    [[buffer(3)]],
    constant Q35AttnParams& p       [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sgid [[simdgroup_index_in_threadgroup]]
) {
    const uint h = tgid.x, split_id = tgid.y, m = tgid.z;
    if (h >= p.nh || m >= p.M || p.hd != 256u || p.nkv == 0u) return;
    const uint seq_len = (p.max_seq > 0u) ? min(p.pos + m + 1u, p.max_seq) : 0u;
    const uint chunk = (seq_len + 15u) >> 4;
    const uint t_start = split_id * chunk;
    const uint t_end = min(seq_len, t_start + chunk);
    device float* out_p = part + ((ulong(m) * p.nh + ulong(h)) * 16u + ulong(split_id)) * 260u;
    if (t_start >= t_end) {
        if (sgid == 0u && lane == 0u) { out_p[256u] = -INFINITY; out_p[257u] = 0.0f; }
        return;
    }

    const uint kv_dim = p.nkv * 256u, kv_h = h / (p.nh / p.nkv);
    const float scale_log2e = p.scale * 1.4426950408889634f;
    device const half4* qr4 = reinterpret_cast<device const half4*>(q_rot + (ulong(m) * p.nh + ulong(h)) * 256u);
    const float4 q0 = float4(qr4[lane]) * scale_log2e;
    const float4 q1 = float4(qr4[32u + lane]) * scale_log2e;
    device const half* kb = K_cache + ulong(kv_h) * 256u;
    device const half* vb = V_cache + ulong(kv_h) * 256u;

    float4 a0 = 0.0f, a1 = 0.0f; float m_i = -INFINITY, l_i = 0.0f;
    for (uint t = t_start + sgid; t < t_end; t += 4u) {
        device const half4* k4 = reinterpret_cast<device const half4*>(kb + ulong(t) * kv_dim);
        device const half4* v4 = reinterpret_cast<device const half4*>(vb + ulong(t) * kv_dim);
        const float score = simd_sum(dot(q0, float4(k4[lane])) + dot(q1, float4(k4[32u + lane])));
        const float mn = max(m_i, score);
        const float al = (l_i == 0.0f) ? 0.0f : exp2(m_i - mn);
        const float pv = exp2(score - mn);
        l_i = l_i * al + pv; m_i = mn;
        a0 = a0 * al + pv * float4(v4[lane]); a1 = a1 * al + pv * float4(v4[32u + lane]);
    }
    threadgroup float sg_m[4], sg_l[4], sg_acc[4 * 256];
    if (lane == 0u) { sg_m[sgid] = m_i; sg_l[sgid] = l_i; }
    threadgroup float4* s4 = reinterpret_cast<threadgroup float4*>(sg_acc);
    s4[sgid * 64u + lane] = a0; s4[sgid * 64u + 32u + lane] = a1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        const float gm = max(max(sg_m[0], sg_m[1]), max(sg_m[2], sg_m[3]));
        const float w0 = (sg_l[0] > 0.0f) ? exp2(sg_m[0] - gm) : 0.0f;
        const float w1 = (sg_l[1] > 0.0f) ? exp2(sg_m[1] - gm) : 0.0f;
        const float w2 = (sg_l[2] > 0.0f) ? exp2(sg_m[2] - gm) : 0.0f;
        const float w3 = (sg_l[3] > 0.0f) ? exp2(sg_m[3] - gm) : 0.0f;
        const float gl = w0 * sg_l[0] + w1 * sg_l[1] + w2 * sg_l[2] + w3 * sg_l[3];
        device float4* op4 = reinterpret_cast<device float4*>(out_p);
        op4[lane]       = w0*s4[lane]     + w1*s4[64u+lane]     + w2*s4[128u+lane]     + w3*s4[192u+lane];
        op4[32u + lane] = w0*s4[32u+lane] + w1*s4[96u+lane]     + w2*s4[160u+lane]     + w3*s4[224u+lane];
        if (lane == 0u) { out_p[256u] = gm; out_p[257u] = gl; }
    }
}

// 17a. Shared-K/V single-pass batched Split-KV stage1 for M=2..4: one TG per (head, split)
//      scans K/V cache once and updates MT online-softmax accumulators with per-query causal bounds.
template <uint MT>
static void q35_split_kv_stage1_batched_impl(
    device const half*      q_rot,
    device const half*      K_cache,
    device const half*      V_cache,
    device float*           part,
    constant Q35AttnParams& p,
    uint3 tgid, uint lane, uint sgid,
    threadgroup float* sg_m, threadgroup float* sg_l, threadgroup float* sg_acc
) {
    const uint h = tgid.x, split_id = tgid.y;
    if (h >= p.nh || p.hd != 256u || p.nkv == 0u || p.M != MT) return;
    uint seqm[MT];
    #pragma clang loop unroll(full)
    for (uint mm = 0u; mm < MT; ++mm)
        seqm[mm] = (p.max_seq > 0u) ? min(p.pos + mm + 1u, p.max_seq) : 0u;
    const uint seq_max = seqm[MT - 1u];
    const uint chunk = (seq_max + 15u) >> 4;
    const uint t_start = split_id * chunk;
    const uint t_end = min(seq_max, t_start + chunk);
    if (t_start >= t_end) {
        if (sgid == 0u && lane == 0u) {
            #pragma clang loop unroll(full)
            for (uint mm = 0u; mm < MT; ++mm) {
                device float* op = part + ((ulong(mm) * p.nh + ulong(h)) * 16u + ulong(split_id)) * 260u;
                op[256u] = -INFINITY; op[257u] = 0.0f;
            }
        }
        return;
    }

    const uint kv_dim = p.nkv * 256u, kv_h = h / (p.nh / p.nkv);
    const float scale_log2e = p.scale * 1.4426950408889634f;
    float4 q0[MT], q1[MT];
    #pragma clang loop unroll(full)
    for (uint mm = 0u; mm < MT; ++mm) {
        device const half4* qr4 = reinterpret_cast<device const half4*>(
            q_rot + (ulong(mm) * p.nh + ulong(h)) * 256u);
        q0[mm] = float4(qr4[lane]) * scale_log2e;
        q1[mm] = float4(qr4[32u + lane]) * scale_log2e;
    }
    device const half* kb = K_cache + ulong(kv_h) * 256u;
    device const half* vb = V_cache + ulong(kv_h) * 256u;
    float4 a0[MT], a1[MT];
    float mi[MT], li[MT];
    #pragma clang loop unroll(full)
    for (uint mm = 0u; mm < MT; ++mm) {
        a0[mm] = 0.0f; a1[mm] = 0.0f; mi[mm] = -INFINITY; li[mm] = 0.0f;
    }
    for (uint t = t_start + sgid; t < t_end; t += 4u) {
        device const half4* k4 = reinterpret_cast<device const half4*>(kb + ulong(t) * kv_dim);
        device const half4* v4 = reinterpret_cast<device const half4*>(vb + ulong(t) * kv_dim);
        const float4 k0 = float4(k4[lane]), k1 = float4(k4[32u + lane]);
        const float4 v0 = float4(v4[lane]), v1 = float4(v4[32u + lane]);
        #pragma clang loop unroll(full)
        for (uint mm = 0u; mm < MT; ++mm) {
            if (t < seqm[mm]) {
                const float score = simd_sum(dot(q0[mm], k0) + dot(q1[mm], k1));
                const float mn = max(mi[mm], score);
                const float al = (li[mm] == 0.0f) ? 0.0f : exp2(mi[mm] - mn);
                const float pv = exp2(score - mn);
                li[mm] = li[mm] * al + pv; mi[mm] = mn;
                a0[mm] = a0[mm] * al + pv * v0; a1[mm] = a1[mm] * al + pv * v1;
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint mm = 0u; mm < MT; ++mm) {
        if (lane == 0u) { sg_m[mm * 4u + sgid] = mi[mm]; sg_l[mm * 4u + sgid] = li[mm]; }
    }
    threadgroup float4* s4 = reinterpret_cast<threadgroup float4*>(sg_acc);
    #pragma clang loop unroll(full)
    for (uint mm = 0u; mm < MT; ++mm) {
        s4[mm * 256u + sgid * 64u + lane]       = a0[mm];
        s4[mm * 256u + sgid * 64u + 32u + lane] = a1[mm];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        #pragma clang loop unroll(full)
        for (uint mm = 0u; mm < MT; ++mm) {
            const uint base = mm * 4u;
            const float gm = max(max(sg_m[base], sg_m[base + 1u]), max(sg_m[base + 2u], sg_m[base + 3u]));
            const float w0 = (sg_l[base] > 0.0f) ? exp2(sg_m[base] - gm) : 0.0f;
            const float w1 = (sg_l[base + 1u] > 0.0f) ? exp2(sg_m[base + 1u] - gm) : 0.0f;
            const float w2 = (sg_l[base + 2u] > 0.0f) ? exp2(sg_m[base + 2u] - gm) : 0.0f;
            const float w3 = (sg_l[base + 3u] > 0.0f) ? exp2(sg_m[base + 3u] - gm) : 0.0f;
            const float gl = w0 * sg_l[base] + w1 * sg_l[base + 1u] + w2 * sg_l[base + 2u] + w3 * sg_l[base + 3u];
            device float* out_p = part + ((ulong(mm) * p.nh + ulong(h)) * 16u + ulong(split_id)) * 260u;
            const uint sb = mm * 256u;
            device float4* op4 = reinterpret_cast<device float4*>(out_p);
            op4[lane]       = w0 * s4[sb + lane]           + w1 * s4[sb + 64u + lane]
                            + w2 * s4[sb + 128u + lane]    + w3 * s4[sb + 192u + lane];
            op4[32u + lane] = w0 * s4[sb + 32u + lane]     + w1 * s4[sb + 96u + lane]
                            + w2 * s4[sb + 160u + lane]    + w3 * s4[sb + 224u + lane];
            if (lane == 0u) { out_p[256u] = gm; out_p[257u] = gl; }
        }
    }
}

kernel void qwen35_split_kv_stage1_b2(
    device const half* q_rot [[buffer(0)]], device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]], device float* part [[buffer(3)]],
    constant Q35AttnParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sgid [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sg_m[2 * 4], sg_l[2 * 4], sg_acc[2 * 4 * 256];
    q35_split_kv_stage1_batched_impl<2>(q_rot, K_cache, V_cache, part, p, tgid, lane, sgid, sg_m, sg_l, sg_acc);
}

kernel void qwen35_split_kv_stage1_b3(
    device const half* q_rot [[buffer(0)]], device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]], device float* part [[buffer(3)]],
    constant Q35AttnParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sgid [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sg_m[3 * 4], sg_l[3 * 4], sg_acc[3 * 4 * 256];
    q35_split_kv_stage1_batched_impl<3>(q_rot, K_cache, V_cache, part, p, tgid, lane, sgid, sg_m, sg_l, sg_acc);
}

kernel void qwen35_split_kv_stage1_b4(
    device const half* q_rot [[buffer(0)]], device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]], device float* part [[buffer(3)]],
    constant Q35AttnParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sgid [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sg_m[4 * 4], sg_l[4 * 4], sg_acc[4 * 4 * 256];
    q35_split_kv_stage1_batched_impl<4>(q_rot, K_cache, V_cache, part, p, tgid, lane, sgid, sg_m, sg_l, sg_acc);
}

// 17a2. W6-T2: batched multi-slot attention prep. Row b is an independent sequence at
//       position positions[b] whose KV cache slice starts at slot_ids[b] * p.pad (p.pad =
//       slot stride in halfs of the [n_slots, max_seq+128, nkv, hd] cache). grid=(nh, B, 1),
//       tg=(128,1,1). Same per-element math as qwen35_attn_prep_m1 at m=0 -> bit-identical
//       per-row; each row only reads/writes its own slot slice.
kernel void qwen35_attn_prep_batched(
    device const half*      QKV      [[buffer(0)]],
    device half*            K_cache  [[buffer(1)]],
    device half*            V_cache  [[buffer(2)]],
    device half*            q_rot    [[buffer(3)]],
    device const half*      q_norm   [[buffer(4)]],
    device const half*      k_norm   [[buffer(5)]],
    constant Q35AttnParams& p        [[buffer(6)]], // .pad = kv slot stride (halfs), .pos unused
    constant uint*          slot_ids [[buffer(7)]],  // per-row slot (b=0..7)
    constant uint*          positions [[buffer(8)]], // per-row position (b=0..7)
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sgid [[simdgroup_index_in_threadgroup]]
) {
    const uint h = tgid.x, b = tgid.y;
    if (h >= p.nh || b >= p.M || p.hd != 256u) return;
    const uint hd = 256u, rdim = p.rotary_dim, half_r = rdim >> 1;
    const uint q_tot = p.nh * 512u, kv_dim = p.nkv * 256u, qkv_stride = q_tot + 2u * kv_dim;
    const uint kv_group = p.nh / p.nkv, kv_h = h / kv_group;
    const uint cur_pos = positions[b];
    const ulong slot_base = ulong(slot_ids[b]) * ulong(p.pad);
    threadgroup half q_tg[256], k_tg[256];
    threadgroup float sg_qss[4], sg_kss[4];

    device const half* row = QKV + ulong(b) * qkv_stride;
    device const half* qs = row + h * 512u;
    device const half* ks = row + q_tot + kv_h * 256u;
    device const half* vs = row + q_tot + kv_dim + kv_h * 256u;
    const float qa = float(qs[tid]), qb = float(qs[tid + 128u]);
    const float ka = float(ks[tid]), kb = float(ks[tid + 128u]);
    const float qss = simd_sum(qa * qa + qb * qb);
    const float kss = simd_sum(ka * ka + kb * kb);
    if (lane == 0u) { sg_qss[sgid] = qss; sg_kss[sgid] = kss; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float q_ir = rsqrt(((sg_qss[0] + sg_qss[1]) + (sg_qss[2] + sg_qss[3])) / 256.0f + p.eps);
    const float k_ir = rsqrt(((sg_kss[0] + sg_kss[1]) + (sg_kss[2] + sg_kss[3])) / 256.0f + p.eps);
    q_tg[tid]        = half(qa * q_ir * float(q_norm[tid]));
    q_tg[tid + 128u] = half(qb * q_ir * float(q_norm[tid + 128u]));
    k_tg[tid]        = half(ka * k_ir * float(k_norm[tid]));
    k_tg[tid + 128u] = half(kb * k_ir * float(k_norm[tid + 128u]));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < half_r) {
        const float freq = float(cur_pos) * pow(p.theta, -float(tid * 2u) / float(rdim));
        float c, s = sincos(freq, c);
        const float q0 = float(q_tg[tid]), q1 = float(q_tg[tid + half_r]);
        q_tg[tid] = half(q0 * c - q1 * s); q_tg[tid + half_r] = half(q0 * s + q1 * c);
        const float k0 = float(k_tg[tid]), k1 = float(k_tg[tid + half_r]);
        k_tg[tid] = half(k0 * c - k1 * s); k_tg[tid + half_r] = half(k0 * s + k1 * c);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device half* qr_out = q_rot + (ulong(b) * p.nh + ulong(h)) * hd;
    qr_out[tid] = q_tg[tid]; qr_out[tid + 128u] = q_tg[tid + 128u];
    if ((h % kv_group) == 0u && cur_pos < p.max_seq) {
        const ulong dst_o = slot_base + (ulong(cur_pos) * ulong(p.nkv) + ulong(kv_h)) * hd;
        K_cache[dst_o + tid]        = k_tg[tid];
        K_cache[dst_o + tid + 128u] = k_tg[tid + 128u];
        V_cache[dst_o + tid]        = vs[tid];
        V_cache[dst_o + tid + 128u] = vs[tid + 128u];
    }
}

// 17a3. W6-T2: per-slot head-group Split-KV stage1. grid=(nkv, nsplits, B), tg=(192,1,1)
//       (6 warps, one query head each, H8a geometry). Row b scans its own KV slice
//       slot_ids[b]*p.pad for t in [0, min(positions[b]+1, max_seq)) with its own RoPE
//       position/query; partial layout is the existing [B, nh, nsplits, 260] so
//       qwen35_split_kv_reduce_s32 (M=B) merges rows unchanged. Same arithmetic/order as
//       qwen35_split_kv_stage1_mh1 at M=1 -> bit-identical per-row.
kernel void qwen35_split_kv_stage1_slot_mh(
    device const half*      q_rot    [[buffer(0)]],
    device const half*      K_cache  [[buffer(1)]],
    device const half*      V_cache  [[buffer(2)]],
    device float*           part     [[buffer(3)]],
    constant Q35AttnParams& p        [[buffer(4)]], // .M = B, .pad = kv slot stride (halfs)
    constant uint&          nsplits  [[buffer(5)]],
    constant uint*          slot_ids [[buffer(6)]],  // per-row slot (b=0..7)
    constant uint*          positions [[buffer(7)]], // per-row position (b=0..7)
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sgid [[simdgroup_index_in_threadgroup]]
) {
    const uint kv_h = tgid.x, split_id = tgid.y, b = tgid.z;
    const uint kv_group = p.nh / p.nkv;
    if (kv_h >= p.nkv || b >= p.M || p.hd != 256u || kv_group != 6u || split_id >= nsplits) return;
    const uint h = kv_h * 6u + sgid;
    const uint seq_len = (p.max_seq > 0u) ? min(positions[b] + 1u, p.max_seq) : 0u;
    const uint chunk = (seq_len + nsplits - 1u) / nsplits;
    const uint t_start = split_id * chunk;
    const uint t_end = min(seq_len, t_start + chunk);
    device float* out_p = part + ((ulong(b) * p.nh + ulong(h)) * ulong(nsplits) + ulong(split_id)) * 260u;
    if (t_start >= t_end) {
        if (lane == 0u) { out_p[256u] = -INFINITY; out_p[257u] = 0.0f; }
        return;
    }
    const uint kv_dim = p.nkv * 256u;
    const float scale_log2e = p.scale * 1.4426950408889634f;
    device const half4* qr4 = reinterpret_cast<device const half4*>(q_rot + (ulong(b) * p.nh + ulong(h)) * 256u);
    const float4 q0 = float4(qr4[lane]) * scale_log2e;
    const float4 q1 = float4(qr4[32u + lane]) * scale_log2e;
    const ulong slot_base = ulong(slot_ids[b]) * ulong(p.pad);
    device const half* kb = K_cache + slot_base + ulong(kv_h) * 256u;
    device const half* vb = V_cache + slot_base + ulong(kv_h) * 256u;
    float4 a0 = 0.0f, a1 = 0.0f;
    float mi = -INFINITY, li = 0.0f;
    for (uint t = t_start; t < t_end; ++t) {
        device const half4* k4 = reinterpret_cast<device const half4*>(kb + ulong(t) * kv_dim);
        device const half4* v4 = reinterpret_cast<device const half4*>(vb + ulong(t) * kv_dim);
        const float4 k0 = float4(k4[lane]), k1 = float4(k4[32u + lane]);
        const float4 v0 = float4(v4[lane]), v1 = float4(v4[32u + lane]);
        const float score = simd_sum(dot(q0, k0) + dot(q1, k1));
        const float mn = max(mi, score);
        const float al = (li == 0.0f) ? 0.0f : exp2(mi - mn);
        const float pv = exp2(score - mn);
        li = li * al + pv; mi = mn;
        a0 = a0 * al + pv * v0;
        a1 = a1 * al + pv * v1;
    }
    device float4* op4 = reinterpret_cast<device float4*>(out_p);
    op4[lane] = a0;
    op4[32u + lane] = a1;
    if (lane == 0u) { out_p[256u] = mi; out_p[257u] = li; }
}

// 17b. H8: head-group Split-KV stage1 — one TG per (kv_h, split) with kv_group warps;
//      each warp owns one query head and scans the SAME token range, so the nkv-grouped
//      heads share K/V rows through the core's L1 (6x less L2/DRAM traffic on 27B).
//      Each warp writes its own partial[s] directly (no intra-TG combine): reduce over nsplits.
template <uint MT>
static void q35_split_kv_stage1_mh_impl(
    device const half*      q_rot,
    device const half*      K_cache,
    device const half*      V_cache,
    device float*           part,
    constant Q35AttnParams& p,
    uint nsplits,
    uint3 tgid, uint lane, uint sgid
) {
    const uint kv_h = tgid.x, split_id = tgid.y;
    const uint kv_group = p.nh / p.nkv;
    if (kv_h >= p.nkv || p.hd != 256u || p.M != MT || kv_group != 6u || split_id >= nsplits) return;
    const uint h = kv_h * 6u + sgid;
    uint seqm[MT];
    #pragma clang loop unroll(full)
    for (uint mm = 0u; mm < MT; ++mm)
        seqm[mm] = (p.max_seq > 0u) ? min(p.pos + mm + 1u, p.max_seq) : 0u;
    const uint seq_max = seqm[MT - 1u];
    const uint chunk = (seq_max + nsplits - 1u) / nsplits;
    const uint t_start = split_id * chunk;
    const uint t_end = min(seq_max, t_start + chunk);
    if (t_start >= t_end) {
        if (lane == 0u) {
            #pragma clang loop unroll(full)
            for (uint mm = 0u; mm < MT; ++mm) {
                device float* op = part + ((ulong(mm) * p.nh + ulong(h)) * ulong(nsplits) + ulong(split_id)) * 260u;
                op[256u] = -INFINITY; op[257u] = 0.0f;
            }
        }
        return;
    }
    const uint kv_dim = p.nkv * 256u;
    const float scale_log2e = p.scale * 1.4426950408889634f;
    float4 q0[MT], q1[MT];
    #pragma clang loop unroll(full)
    for (uint mm = 0u; mm < MT; ++mm) {
        device const half4* qr4 = reinterpret_cast<device const half4*>(
            q_rot + (ulong(mm) * p.nh + ulong(h)) * 256u);
        q0[mm] = float4(qr4[lane]) * scale_log2e;
        q1[mm] = float4(qr4[32u + lane]) * scale_log2e;
    }
    device const half* kb = K_cache + ulong(kv_h) * 256u;
    device const half* vb = V_cache + ulong(kv_h) * 256u;
    float4 a0[MT], a1[MT];
    float mi[MT], li[MT];
    #pragma clang loop unroll(full)
    for (uint mm = 0u; mm < MT; ++mm) {
        a0[mm] = 0.0f; a1[mm] = 0.0f; mi[mm] = -INFINITY; li[mm] = 0.0f;
    }
    for (uint t = t_start; t < t_end; ++t) {
        device const half4* k4 = reinterpret_cast<device const half4*>(kb + ulong(t) * kv_dim);
        device const half4* v4 = reinterpret_cast<device const half4*>(vb + ulong(t) * kv_dim);
        const float4 k0 = float4(k4[lane]), k1 = float4(k4[32u + lane]);
        const float4 v0 = float4(v4[lane]), v1 = float4(v4[32u + lane]);
        #pragma clang loop unroll(full)
        for (uint mm = 0u; mm < MT; ++mm) {
            if (t < seqm[mm]) {
                const float score = simd_sum(dot(q0[mm], k0) + dot(q1[mm], k1));
                const float mn = max(mi[mm], score);
                const float al = (li[mm] == 0.0f) ? 0.0f : exp2(mi[mm] - mn);
                const float pv = exp2(score - mn);
                li[mm] = li[mm] * al + pv; mi[mm] = mn;
                a0[mm] = a0[mm] * al + pv * v0; a1[mm] = a1[mm] * al + pv * v1;
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint mm = 0u; mm < MT; ++mm) {
        device float* out_p = part + ((ulong(mm) * p.nh + ulong(h)) * ulong(nsplits) + ulong(split_id)) * 260u;
        device float4* op4 = reinterpret_cast<device float4*>(out_p);
        op4[lane] = a0[mm];
        op4[32u + lane] = a1[mm];
        if (lane == 0u) { out_p[256u] = mi[mm]; out_p[257u] = li[mm]; }
    }
}

#define Q35_DEF_SPLIT_MH(MT, NAME) \
kernel void NAME( \
    device const half* q_rot [[buffer(0)]], device const half* K_cache [[buffer(1)]], \
    device const half* V_cache [[buffer(2)]], device float* part [[buffer(3)]], \
    constant Q35AttnParams& p [[buffer(4)]], constant uint& nsplits [[buffer(5)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint lane [[thread_index_in_simdgroup]], uint sgid [[simdgroup_index_in_threadgroup]] \
) { \
    q35_split_kv_stage1_mh_impl<MT>(q_rot, K_cache, V_cache, part, p, nsplits, tgid, lane, sgid); \
}

Q35_DEF_SPLIT_MH(1, qwen35_split_kv_stage1_mh1)
Q35_DEF_SPLIT_MH(2, qwen35_split_kv_stage1_mh2)
Q35_DEF_SPLIT_MH(3, qwen35_split_kv_stage1_mh3)
Q35_DEF_SPLIT_MH(4, qwen35_split_kv_stage1_mh4)

// Static-S variant (S=32) fully unrolled: issues all split header/partial loads with ILP
// so the 24-warp reduce kernel is not serialized by global-load latency.
template <uint S>
static void q35_split_kv_reduce_static_impl(
    device const float* part,
    device const half*  QKV,
    device half*        O,
    constant uint& nh, constant uint& M, constant uint& stride,
    uint2 tgid, uint lane
) {
    const uint h = tgid.x, mq = tgid.y;
    if (h >= nh || mq >= M) return;
    device const float* p_h = part + (ulong(mq) * nh + ulong(h)) * (S * 260u);
    float sm[S], sl[S], gm = -INFINITY;
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < S; ++s) {
        sm[s] = p_h[s * 260u + 256u]; sl[s] = p_h[s * 260u + 257u]; gm = max(gm, sm[s]);
    }
    float gl = 0.0f; float4 o0 = 0.0f, o1 = 0.0f;
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < S; ++s) {
        const float ws = (sl[s] > 0.0f) ? exp2(sm[s] - gm) : 0.0f;
        if (ws > 0.0f) {
            gl += ws * sl[s];
            device const float4* sp4 = reinterpret_cast<device const float4*>(p_h + s * 260u);
            o0 += ws * sp4[lane]; o1 += ws * sp4[32u + lane];
        }
    }
    const float il = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    device const half4* g4 = reinterpret_cast<device const half4*>(QKV + ulong(mq) * stride + ulong(h) * 512u + 256u);
    device half4* oh = reinterpret_cast<device half4*>(O + (ulong(mq) * nh + ulong(h)) * 256u);
    oh[lane]       = half4((o0 * il) / (1.0f + exp(-float4(g4[lane]))));
    oh[32u + lane] = half4((o1 * il) / (1.0f + exp(-float4(g4[32u + lane]))));
}

kernel void qwen35_split_kv_reduce_s32(
    device const float* part [[buffer(0)]],
    device const half*  QKV  [[buffer(1)]],
    device half*        O    [[buffer(2)]],
    constant uint&      nh   [[buffer(3)]],
    constant uint&      M    [[buffer(4)]],
    constant uint&      stride [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    q35_split_kv_reduce_static_impl<32>(part, QKV, O, nh, M, stride, tgid, lane);
}

kernel void qwen35_split_kv_reduce(
    device const float* part [[buffer(0)]],
    device const half*  QKV  [[buffer(1)]],
    device half*        O    [[buffer(2)]],
    constant uint&      nh   [[buffer(3)]],
    constant uint&      M    [[buffer(4)]],
    constant uint&      stride [[buffer(5)]],
    constant uint&      nsplits [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint h = tgid.x, mq = tgid.y;
    if (h >= nh || mq >= M || nsplits == 0u) return;
    device const float* p_h = part + (ulong(mq) * nh + ulong(h)) * (ulong(nsplits) * 260u);
    float gm = -INFINITY;
    for (uint s = 0u; s < nsplits; ++s) gm = max(gm, p_h[s * 260u + 256u]);
    float gl = 0.0f; float4 o0 = 0.0f, o1 = 0.0f;
    for (uint s = 0u; s < nsplits; ++s) {
        const float sm = p_h[s * 260u + 256u], sl = p_h[s * 260u + 257u];
        const float ws = (sl > 0.0f) ? exp2(sm - gm) : 0.0f;
        if (ws > 0.0f) {
            gl += ws * sl;
            device const float4* sp4 = reinterpret_cast<device const float4*>(p_h + s * 260u);
            o0 += ws * sp4[lane]; o1 += ws * sp4[32u + lane];
        }
    }
    const float il = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    device const half4* g4 = reinterpret_cast<device const half4*>(QKV + ulong(mq) * stride + ulong(h) * 512u + 256u);
    device half4* oh = reinterpret_cast<device half4*>(O + (ulong(mq) * nh + ulong(h)) * 256u);
    oh[lane]       = half4((o0 * il) / (1.0f + exp(-float4(g4[lane]))));
    oh[32u + lane] = half4((o1 * il) / (1.0f + exp(-float4(g4[32u + lane]))));
}

// =============================================================================
// Base-243 (5 trits/byte, BQ35 v2) decode GEMV (M=1). Single-layout opt-in:
// g128 groups = 26 bytes: A = 24 bytes (6 uint32 = 120 trits) + B = 2 bytes
// (trits 120..127 as uint16); scales identical g128 FP16. Codes = trit+1 in {0,1,2};
// dot(codes, x) - GS[g] == dot(trits, x). Same ascending-k half4 FMA chain as the
// 2bit_g128 m1 kernel -> bit-identical outputs. LUT (device, L1-cached) maps a byte
// -> 5 half codes (uint4: 4 halfs + 5th half in .z low16).
// =============================================================================
inline void b243_word4(uint4 L0, uint4 L1, uint4 L2, uint4 L3,
    thread half4& w0, thread half4& w1, thread half4& w2, thread half4& w3, thread half4& w4) {
    const half4 lo0 = as_type<half4>(uint2(L0.x, L0.y)); const half hi0 = as_type<half>(ushort(L0.z & 0xffffu));
    const half4 lo1 = as_type<half4>(uint2(L1.x, L1.y)); const half hi1 = as_type<half>(ushort(L1.z & 0xffffu));
    const half4 lo2 = as_type<half4>(uint2(L2.x, L2.y)); const half hi2 = as_type<half>(ushort(L2.z & 0xffffu));
    const half4 lo3 = as_type<half4>(uint2(L3.x, L3.y)); const half hi3 = as_type<half>(ushort(L3.z & 0xffffu));
    w0 = lo0;
    w1 = half4(hi0, lo1.x, lo1.y, lo1.z);
    w2 = half4(lo1.w, hi1, lo2.x, lo2.y);
    w3 = half4(lo2.z, lo2.w, hi2, lo3.x);
    w4 = half4(lo3.y, lo3.z, lo3.w, hi3);
}

inline void gemv_b243_row_m1(
    device const half4* x4, device const uint4* lut, device const float* GS,
    device const uint2* rowA, device const ushort* rowB, device const half* rowS,
    device half* Y, uint N_out, uint row, uint sl, uint ng
) {
    float acc = 0.0f;
    for (uint g = sl; g < ng; g += 8u) {
        const uint2 q0 = rowA[g * 3u + 0u];
        const uint2 q1 = rowA[g * 3u + 1u];
        const uint2 q2 = rowA[g * 3u + 2u];
        const uint words[6] = { q0.x, q0.y, q1.x, q1.y, q2.x, q2.y };
        const uint tail = uint(rowB[g]);
        const uint xbase = g * 32u;
        half4 h = 0.0h;
        #pragma clang loop unroll(full)
        for (uint wi = 0u; wi < 6u; ++wi) {
            const uint u = words[wi];
            const uchar4 b = as_type<uchar4>(u);
            const uint4 L0 = lut[b.x], L1 = lut[b.y], L2 = lut[b.z], L3 = lut[b.w];
            half4 w0, w1, w2, w3, w4;
            b243_word4(L0, L1, L2, L3, w0, w1, w2, w3, w4);
            const uint xi = xbase + wi * 5u;
            h = fma(w0, x4[xi + 0u], h); h = fma(w1, x4[xi + 1u], h);
            h = fma(w2, x4[xi + 2u], h); h = fma(w3, x4[xi + 3u], h);
            h = fma(w4, x4[xi + 4u], h);
        }
        {
            const uint b0 = tail & 0xffu, b1 = (tail >> 8) & 0xffu;
            const uint4 L0 = lut[b0], L1 = lut[b1];
            const half4 lo0 = as_type<half4>(uint2(L0.x, L0.y));
            const half hi0 = as_type<half>(ushort(L0.z & 0xffffu));
            const half4 lo1 = as_type<half4>(uint2(L1.x, L1.y));
            h = fma(lo0, x4[xbase + 30u], h);
            h = fma(half4(hi0, lo1.x, lo1.y, lo1.z), x4[xbase + 31u], h);
        }
        const float sg = float(rowS[g]);
        acc += gemv_g128_group_term(h, GS[g], sg);
    }
    acc += simd_shuffle_xor(acc, 4u); acc += simd_shuffle_xor(acc, 2u); acc += simd_shuffle_xor(acc, 1u);
    if (sl == 0u) Y[row] = half(acc);
}

kernel void gemv_b243_q35_m1(
    device const half* X [[buffer(0)]], device const uint2* WA [[buffer(1)]],
    device const ushort* WB [[buffer(2)]], device const half* scales [[buffer(3)]],
    device half* Y [[buffer(4)]], device const float* GS [[buffer(5)]],
    constant Q35LinearParams& p [[buffer(6)]], device const uint4* lut [[buffer(7)]],
    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    const uint row = tg_pos.x * 8u + sg_id * 4u + (lane >> 3);
    const uint sl = lane & 7u;
    const uint ng = p.num_g;
    if (row >= p.N) return;
    device const half4* x4 = reinterpret_cast<device const half4*>(X);
    gemv_b243_row_m1(x4, lut, GS, WA + ulong(row) * (ng * 3u), WB + ulong(row) * ng,
                     scales + ulong(row) * ng, Y, p.N, row, sl, ng);
}

kernel void gemv_b243_pair_q35_m1(
    device const half* X [[buffer(0)]],
    device const uint2* WA1 [[buffer(1)]], device const ushort* WB1 [[buffer(2)]],
    device const half* S1 [[buffer(3)]], device half* Y1 [[buffer(4)]],
    device const uint2* WA2 [[buffer(5)]], device const ushort* WB2 [[buffer(6)]],
    device const half* S2 [[buffer(7)]], device half* Y2 [[buffer(8)]],
    device const float* GS [[buffer(9)]], constant Q35LinearParams& p [[buffer(10)]],
    constant uint& N2 [[buffer(11)]], device const uint4* lut [[buffer(12)]],
    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    const uint row = tg_pos.x * 8u + sg_id * 4u + (lane >> 3);
    const uint sl = lane & 7u;
    const uint ng = p.num_g;
    const uint N1 = p.N;
    if (row >= N1 + N2) return;
    device const half4* x4 = reinterpret_cast<device const half4*>(X);
    if (row < N1) {
        gemv_b243_row_m1(x4, lut, GS, WA1 + ulong(row) * (ng * 3u), WB1 + ulong(row) * ng,
                         S1 + ulong(row) * ng, Y1, N1, row, sl, ng);
    } else {
        const uint r2 = row - N1;
        gemv_b243_row_m1(x4, lut, GS, WA2 + ulong(r2) * (ng * 3u), WB2 + ulong(r2) * ng,
                         S2 + ulong(r2) * ng, Y2, N2, r2, sl, ng);
    }
}

kernel void lm_head_b243_argmax_q35(
    device const half* x [[buffer(0)]], device const uint2* WA [[buffer(1)]],
    device const ushort* WB [[buffer(2)]], device const half* scales [[buffer(3)]],
    device float* tg_vals [[buffer(4)]], device uint* tg_idxs [[buffer(5)]],
    device const float* GS [[buffer(6)]], constant uint2& vp [[buffer(7)]],
    device const uint4* lut [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]], uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint tg_id [[threadgroup_position_in_grid]]
) {
    const uint r = lane >> 3, sl = lane & 7u, v = tg_id * 8u + sg_id * 4u + r;
    float sum = -INFINITY;
    if (v < vp.x) {
        const uint ng = vp.y >> 7;
        device const half4* x4 = reinterpret_cast<device const half4*>(x);
        device const uint2* rowA = WA + ulong(v) * (ng * 3u);
        device const ushort* rowB = WB + ulong(v) * ng;
        device const half* sr = scales + ulong(v) * ng;
        float acc = 0.0f;
        for (uint g = sl; g < ng; g += 8u) {
            const uint2 q0 = rowA[g * 3u + 0u];
            const uint2 q1 = rowA[g * 3u + 1u];
            const uint2 q2 = rowA[g * 3u + 2u];
            const uint words[6] = { q0.x, q0.y, q1.x, q1.y, q2.x, q2.y };
            const uint tail = uint(rowB[g]);
            const uint xbase = g * 32u;
            half4 h = 0.0h;
            #pragma clang loop unroll(full)
            for (uint wi = 0u; wi < 6u; ++wi) {
                const uint u = words[wi];
                const uchar4 b = as_type<uchar4>(u);
                const uint4 L0 = lut[b.x], L1 = lut[b.y], L2 = lut[b.z], L3 = lut[b.w];
                half4 w0, w1, w2, w3, w4;
                b243_word4(L0, L1, L2, L3, w0, w1, w2, w3, w4);
                const uint xi = xbase + wi * 5u;
                h = fma(w0, x4[xi + 0u], h); h = fma(w1, x4[xi + 1u], h);
                h = fma(w2, x4[xi + 2u], h); h = fma(w3, x4[xi + 3u], h);
                h = fma(w4, x4[xi + 4u], h);
            }
            {
                const uint b0 = tail & 0xffu, b1 = (tail >> 8) & 0xffu;
                const uint4 L0 = lut[b0], L1 = lut[b1];
                const half4 lo0 = as_type<half4>(uint2(L0.x, L0.y));
                const half hi0 = as_type<half>(ushort(L0.z & 0xffffu));
                const half4 lo1 = as_type<half4>(uint2(L1.x, L1.y));
                h = fma(lo0, x4[xbase + 30u], h);
                h = fma(half4(hi0, lo1.x, lo1.y, lo1.z), x4[xbase + 31u], h);
            }
            acc += gemv_g128_group_term(h, GS[g], float(sr[g]));
        }
        acc += simd_shuffle_xor(acc, 4u); acc += simd_shuffle_xor(acc, 2u); acc += simd_shuffle_xor(acc, 1u);
        sum = acc;
    }
    threadgroup float sv[8]; threadgroup uint si[8];
    if (sl == 0u) { sv[sg_id * 4u + r] = sum; si[sg_id * 4u + r] = v; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = sv[0]; uint bi = si[0];
        for (uint i = 1u; i < 8u; ++i) if (sv[i] > bv || (sv[i] == bv && si[i] < bi)) { bv = sv[i]; bi = si[i]; }
        tg_vals[tg_id] = bv; tg_idxs[tg_id] = bi;
    }
}

inline uint b243_digit_code(uint b, uint d) {
    const uint q0 = (b * 171u) >> 9;
    const uint q1 = (b * 57u) >> 9;
    const uint q2 = (b * 19u) >> 9;
    const uint q3 = (b * 203u) >> 14;
    return (d == 0u) ? (b - 3u * q0) : (d == 1u) ? (q0 - 3u * q1) : (d == 2u) ? (q1 - 3u * q2)
         : (d == 3u) ? (q2 - 3u * q3) : q3;
}

kernel void embed_lookup_b243_q35(
    device const uint*   ids    [[buffer(0)]],
    device const uint2*  WA     [[buffer(1)]],
    device const ushort* WB     [[buffer(2)]],
    device const half*   scales [[buffer(3)]],
    device half*         Out    [[buffer(4)]],
    constant uint4&      ep     [[buffer(5)]], // .x=M, .y=D, .z=V
    uint2                gid    [[thread_position_in_grid]]
) {
    const uint g = gid.x, m = gid.y;
    const uint M = ep.x, D = ep.y, V = ep.z, d16 = D >> 4;
    if (m >= M || g >= d16) return;
    const uint tid_tok = min(ids[m], V - 1u);
    const uint ng = D >> 7;
    const uint gg = g >> 3;
    const uint p0 = (g & 7u) * 16u;
    device const uint2* rowA = WA + ulong(tid_tok) * (ng * 3u) + ulong(gg) * 3u;
    const uint2 q0 = rowA[0], q1 = rowA[1], q2 = rowA[2];
    const uint words[6] = { q0.x, q0.y, q1.x, q1.y, q2.x, q2.y };
    const uint tail = uint(WB[ulong(tid_tok) * ng + gg]);
    const half s = scales[ulong(tid_tok) * ng + gg];
    uint codes[16];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 16u; ++i) {
        const uint p = p0 + i;
        uint j, d;
        if (p < 125u) { j = p / 5u; d = p - 5u * j; }
        else { j = 25u; d = p - 125u; }
        uint bv;
        if (j < 24u) bv = (words[j >> 2] >> (8u * (j & 3u))) & 0xffu;
        else bv = (j == 24u) ? (tail & 0xffu) : ((tail >> 8) & 0xffu);
        codes[i] = b243_digit_code(bv, d);
    }
    device half4* o4 = reinterpret_cast<device half4*>(Out + ulong(m) * D + g * 16u);
    #pragma clang loop unroll(full)
    for (uint jj = 0u; jj < 4u; ++jj) {
        const half4 c = half4(half(codes[jj * 4u + 0u]), half(codes[jj * 4u + 1u]),
                              half(codes[jj * 4u + 2u]), half(codes[jj * 4u + 3u]));
        o4[jj] = (c - 1.0h) * s;
    }
}

// =============================================================================
// Base-243 (BQ350002) multi-token (M=2..4) GEMV / pair / lm_head variants.
// Same ascending-k half4 FMA chain and 8-lane group order as the 2bit_g128
// m{2,3,4}, pair m{2,3}, lm_head_m* and top2 kernels -> bit-identical outputs.
// =============================================================================
#define B243_MT_APPLY(WW, XI) \
    if (MT >= 1u) h0 = fma((WW), xp0[(XI)], h0); \
    if (MT >= 2u) h1 = fma((WW), xp1[(XI)], h1); \
    if (MT >= 3u) h2 = fma((WW), xp2[(XI)], h2); \
    if (MT >= 4u) h3 = fma((WW), xp3[(XI)], h3); \
    if (MT >= 5u) h4 = fma((WW), xp4[(XI)], h4); \
    if (MT >= 6u) h5 = fma((WW), xp5[(XI)], h5); \
    if (MT >= 7u) h6 = fma((WW), xp6[(XI)], h6); \
    if (MT >= 8u) h7 = fma((WW), xp7[(XI)], h7);

template <uint MT>
inline void gemv_b243_row_mt(
    device const half4* x4_blk, device const uint4* lut, device const float* GS_blk,
    device const uint2* rowA, device const ushort* rowB, device const half* rowS,
    device half* Y_blk, uint N_out, uint row, uint sl, uint ng, uint K4
) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    device const half4* const xp0 = x4_blk;
    device const half4* const xp1 = x4_blk + ((MT >= 2u) ? K4 : 0u);
    device const half4* const xp2 = x4_blk + ((MT >= 3u) ? 2u * K4 : 0u);
    device const half4* const xp3 = x4_blk + ((MT >= 4u) ? 3u * K4 : 0u);
    device const half4* const xp4 = x4_blk + ((MT >= 5u) ? 4u * K4 : 0u);
    device const half4* const xp5 = x4_blk + ((MT >= 6u) ? 5u * K4 : 0u);
    device const half4* const xp6 = x4_blk + ((MT >= 7u) ? 6u * K4 : 0u);
    device const half4* const xp7 = x4_blk + ((MT >= 8u) ? 7u * K4 : 0u);
    if (row < N_out) {
        for (uint g = sl; g < ng; g += 8u) {
            const uint2 q0 = rowA[g * 3u + 0u];
            const uint2 q1 = rowA[g * 3u + 1u];
            const uint2 q2 = rowA[g * 3u + 2u];
            const uint words[6] = { q0.x, q0.y, q1.x, q1.y, q2.x, q2.y };
            const uint tail = uint(rowB[g]);
            const uint xbase = g * 32u;
            half4 h0 = 0.0h, h1 = 0.0h, h2 = 0.0h, h3 = 0.0h;
            half4 h4 = 0.0h, h5 = 0.0h, h6 = 0.0h, h7 = 0.0h;
            #pragma clang loop unroll(full)
            for (uint wi = 0u; wi < 6u; ++wi) {
                const uint u = words[wi];
                const uchar4 b = as_type<uchar4>(u);
                const uint4 L0 = lut[b.x], L1 = lut[b.y], L2 = lut[b.z], L3 = lut[b.w];
                half4 w0, w1, w2, w3, w4;
                b243_word4(L0, L1, L2, L3, w0, w1, w2, w3, w4);
                const uint xi = xbase + wi * 5u;
                B243_MT_APPLY(w0, xi + 0u)
                B243_MT_APPLY(w1, xi + 1u)
                B243_MT_APPLY(w2, xi + 2u)
                B243_MT_APPLY(w3, xi + 3u)
                B243_MT_APPLY(w4, xi + 4u)
            }
            {
                const uint b0 = tail & 0xffu, b1 = (tail >> 8) & 0xffu;
                const uint4 L0 = lut[b0], L1 = lut[b1];
                const half4 lo0 = as_type<half4>(uint2(L0.x, L0.y));
                const half hi0 = as_type<half>(ushort(L0.z & 0xffffu));
                const half4 lo1 = as_type<half4>(uint2(L1.x, L1.y));
                const half4 wt0 = lo0;
                const half4 wt1 = half4(hi0, lo1.x, lo1.y, lo1.z);
                B243_MT_APPLY(wt0, xbase + 30u)
                B243_MT_APPLY(wt1, xbase + 31u)
            }
            const float sg = float(rowS[g]);
            if (MT >= 1u) a0 += gemv_g128_group_term(h0, GS_blk[g], sg);
            if (MT >= 2u) a1 += gemv_g128_group_term(h1, GS_blk[1u * ng + g], sg);
            if (MT >= 3u) a2 += gemv_g128_group_term(h2, GS_blk[2u * ng + g], sg);
            if (MT >= 4u) a3 += gemv_g128_group_term(h3, GS_blk[3u * ng + g], sg);
            if (MT >= 5u) a4 += gemv_g128_group_term(h4, GS_blk[4u * ng + g], sg);
            if (MT >= 6u) a5 += gemv_g128_group_term(h5, GS_blk[5u * ng + g], sg);
            if (MT >= 7u) a6 += gemv_g128_group_term(h6, GS_blk[6u * ng + g], sg);
            if (MT >= 8u) a7 += gemv_g128_group_term(h7, GS_blk[7u * ng + g], sg);
        }
    }
    {
        float v0 = a0, v1 = a1, v2 = a2, v3 = a3;
        float v4 = a4, v5 = a5, v6 = a6, v7 = a7;
        if (MT >= 1u) { v0 += simd_shuffle_xor(v0, 4u); v0 += simd_shuffle_xor(v0, 2u); v0 += simd_shuffle_xor(v0, 1u); }
        if (MT >= 2u) { v1 += simd_shuffle_xor(v1, 4u); v1 += simd_shuffle_xor(v1, 2u); v1 += simd_shuffle_xor(v1, 1u); }
        if (MT >= 3u) { v2 += simd_shuffle_xor(v2, 4u); v2 += simd_shuffle_xor(v2, 2u); v2 += simd_shuffle_xor(v2, 1u); }
        if (MT >= 4u) { v3 += simd_shuffle_xor(v3, 4u); v3 += simd_shuffle_xor(v3, 2u); v3 += simd_shuffle_xor(v3, 1u); }
        if (MT >= 5u) { v4 += simd_shuffle_xor(v4, 4u); v4 += simd_shuffle_xor(v4, 2u); v4 += simd_shuffle_xor(v4, 1u); }
        if (MT >= 6u) { v5 += simd_shuffle_xor(v5, 4u); v5 += simd_shuffle_xor(v5, 2u); v5 += simd_shuffle_xor(v5, 1u); }
        if (MT >= 7u) { v6 += simd_shuffle_xor(v6, 4u); v6 += simd_shuffle_xor(v6, 2u); v6 += simd_shuffle_xor(v6, 1u); }
        if (MT >= 8u) { v7 += simd_shuffle_xor(v7, 4u); v7 += simd_shuffle_xor(v7, 2u); v7 += simd_shuffle_xor(v7, 1u); }
        if (sl == 0u && row < N_out) {
            if (MT >= 1u) Y_blk[row] = half(v0);
            if (MT >= 2u) Y_blk[1u * N_out + row] = half(v1);
            if (MT >= 3u) Y_blk[2u * N_out + row] = half(v2);
            if (MT >= 4u) Y_blk[3u * N_out + row] = half(v3);
            if (MT >= 5u) Y_blk[4u * N_out + row] = half(v4);
            if (MT >= 6u) Y_blk[5u * N_out + row] = half(v5);
            if (MT >= 7u) Y_blk[6u * N_out + row] = half(v6);
            if (MT >= 8u) Y_blk[7u * N_out + row] = half(v7);
        }
    }
}
#undef B243_MT_APPLY

#define DEF_B243_MT(nm, MT) \
kernel void nm( \
    device const half* X [[buffer(0)]], device const uint2* WA [[buffer(1)]], \
    device const ushort* WB [[buffer(2)]], device const half* scales [[buffer(3)]], \
    device half* Y [[buffer(4)]], device const float* GS [[buffer(5)]], \
    constant Q35LinearParams& p [[buffer(6)]], device const uint4* lut [[buffer(7)]], \
    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], \
    uint2 tg_pos [[threadgroup_position_in_grid]]) { \
    const uint row = tg_pos.x * 8u + sg_id * 4u + (lane >> 3); \
    const uint sl = lane & 7u; \
    const uint ng = p.num_g; \
    if (row >= p.N) return; \
    gemv_b243_row_mt<MT>(reinterpret_cast<device const half4*>(X), lut, GS, \
        WA + ulong(row) * (ng * 3u), WB + ulong(row) * ng, scales + ulong(row) * ng, \
        Y, p.N, row, sl, ng, p.K >> 2); \
}

DEF_B243_MT(gemv_b243_q35_m2, 2u)
DEF_B243_MT(gemv_b243_q35_m3, 3u)
DEF_B243_MT(gemv_b243_q35_m4, 4u)
// W7-T1: single-pass M=5..8 decode GEMVs (for batched B=5..8 decode): one weight
// read / LUT unpack pass for all M rows instead of full4 + remainder (which reads
// weights twice for B=5..7) or two m4 passes (B=8). Per-row arithmetic order is
// identical to m1..m4 (same 8-lane/group chain, group term, shuffle tree) ->
// bit-exact vs M=1. Micro (gu_proj shape): M=8 is 1.14x more efficient per token
// than M=4 (5.49 vs 4.81 TOP/s) by amortizing LUT/unpack over 8 rows.
DEF_B243_MT(gemv_b243_q35_m5, 5u)
DEF_B243_MT(gemv_b243_q35_m6, 6u)
DEF_B243_MT(gemv_b243_q35_m7, 7u)
DEF_B243_MT(gemv_b243_q35_m8, 8u)

inline void b243_word4_old(const device uint4* lut, uint u,
    thread half4& w0, thread half4& w1, thread half4& w2, thread half4& w3, thread half4& w4) {
    const uchar4 b = as_type<uchar4>(u);
    const uint4 L0 = lut[b.x], L1 = lut[b.y], L2 = lut[b.z], L3 = lut[b.w];
    b243_word4(L0, L1, L2, L3, w0, w1, w2, w3, w4);
}
inline void b243_tail2_old(const device uint4* lut, uint tail, thread half4& wA, thread half4& wB) {
    const uint b0 = tail & 0xffu, b1 = (tail >> 8) & 0xffu;
    const uint4 L0 = lut[b0], L1 = lut[b1];
    const half4 lo0 = as_type<half4>(uint2(L0.x, L0.y));
    const half hi0 = as_type<half>(ushort(L0.z & 0xffffu));
    const half4 lo1 = as_type<half4>(uint2(L1.x, L1.y));
    wA = lo0;
    wB = half4(hi0, lo1.x, lo1.y, lo1.z);
}

// R2 X-reuse variant for M=2/M=3 Base-243 verify GEMV (experiment): each lane
// processes two adjacent output rows for the same group g, loading each X half4
// once and applying it to both rows' weight vectors (halves X load instructions;
// unpack/FMA totals unchanged). Explicit scalar accumulators only.
#define B243_R2_APPLY(WA_, WB_, XI) \
    if (MT >= 1u) { const half4 xv = xp0[(XI)]; h0 = fma((WA_), xv, h0); k0 = fma((WB_), xv, k0); } \
    if (MT >= 2u) { const half4 xv = xp1[(XI)]; h1 = fma((WA_), xv, h1); k1 = fma((WB_), xv, k1); } \
    if (MT >= 3u) { const half4 xv = xp2[(XI)]; h2 = fma((WA_), xv, h2); k2 = fma((WB_), xv, k2); } \
    if (MT >= 4u) { const half4 xv = xp3[(XI)]; h3 = fma((WA_), xv, h3); k3 = fma((WB_), xv, k3); }
#define B243_R2_WORD_APPLY(U0, U1, OFF) do { \
    half4 w0, w1, w2, w3, w4, z0, z1, z2, z3, z4; \
    b243_word4_old(lut, (U0), w0, w1, w2, w3, w4); \
    b243_word4_old(lut, (U1), z0, z1, z2, z3, z4); \
    const uint xi = xbase + (OFF); \
    B243_R2_APPLY(w0, z0, xi + 0u); \
    B243_R2_APPLY(w1, z1, xi + 1u); \
    B243_R2_APPLY(w2, z2, xi + 2u); \
    B243_R2_APPLY(w3, z3, xi + 3u); \
    B243_R2_APPLY(w4, z4, xi + 4u); \
} while (0)

template <uint MT>
inline void gemv_b243_row_mt_r2(
    device const half4* x4_blk, device const uint4* lut, device const float* GS_blk,
    device const uint2* rowA0, device const ushort* rowB0, device const half* rowS0,
    device const uint2* rowA1, device const ushort* rowB1, device const half* rowS1,
    device half* Y0_blk, uint N0, uint out0, device half* Y1_blk, uint N1, uint out1,
    bool valid1, uint sl, uint ng, uint K4
) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    device const half4* const xp0 = x4_blk;
    device const half4* const xp1 = x4_blk + ((MT >= 2u) ? K4 : 0u);
    device const half4* const xp2 = x4_blk + ((MT >= 3u) ? 2u * K4 : 0u);
    device const half4* const xp3 = x4_blk + ((MT >= 4u) ? 3u * K4 : 0u);
    for (uint g = sl; g < ng; g += 8u) {
        const uint2 p0 = rowA0[g * 3u + 0u], p1 = rowA0[g * 3u + 1u], p2 = rowA0[g * 3u + 2u];
        const uint2 q0 = rowA1[g * 3u + 0u], q1 = rowA1[g * 3u + 1u], q2 = rowA1[g * 3u + 2u];
        const uint tail0 = uint(rowB0[g]), tail1 = uint(rowB1[g]);
        const uint xbase = g * 32u;
        half4 h0 = 0.0h, h1 = 0.0h, h2 = 0.0h, h3 = 0.0h;
        half4 k0 = 0.0h, k1 = 0.0h, k2 = 0.0h, k3 = 0.0h;
        B243_R2_WORD_APPLY(p0.x, q0.x, 0u);
        B243_R2_WORD_APPLY(p0.y, q0.y, 5u);
        B243_R2_WORD_APPLY(p1.x, q1.x, 10u);
        B243_R2_WORD_APPLY(p1.y, q1.y, 15u);
        B243_R2_WORD_APPLY(p2.x, q2.x, 20u);
        B243_R2_WORD_APPLY(p2.y, q2.y, 25u);
        {
            half4 wt0, wt1, zt0, zt1;
            b243_tail2_old(lut, tail0, wt0, wt1);
            b243_tail2_old(lut, tail1, zt0, zt1);
            B243_R2_APPLY(wt0, zt0, xbase + 30u);
            B243_R2_APPLY(wt1, zt1, xbase + 31u);
        }
        const float sg0 = float(rowS0[g]), sg1 = float(rowS1[g]);
        if (MT >= 1u) {
            a0 += gemv_g128_group_term(h0, GS_blk[g], sg0);
            c0 += gemv_g128_group_term(k0, GS_blk[g], sg1);
        }
        if (MT >= 2u) {
            a1 += gemv_g128_group_term(h1, GS_blk[1u * ng + g], sg0);
            c1 += gemv_g128_group_term(k1, GS_blk[1u * ng + g], sg1);
        }
        if (MT >= 3u) {
            a2 += gemv_g128_group_term(h2, GS_blk[2u * ng + g], sg0);
            c2 += gemv_g128_group_term(k2, GS_blk[2u * ng + g], sg1);
        }
        if (MT >= 4u) {
            a3 += gemv_g128_group_term(h3, GS_blk[3u * ng + g], sg0);
            c3 += gemv_g128_group_term(k3, GS_blk[3u * ng + g], sg1);
        }
    }
    {
        float v0 = a0, v1 = a1, v2 = a2, v3 = a3, u0 = c0, u1 = c1, u2 = c2, u3 = c3;
        if (MT >= 1u) { v0 += simd_shuffle_xor(v0, 4u); v0 += simd_shuffle_xor(v0, 2u); v0 += simd_shuffle_xor(v0, 1u);
                        u0 += simd_shuffle_xor(u0, 4u); u0 += simd_shuffle_xor(u0, 2u); u0 += simd_shuffle_xor(u0, 1u); }
        if (MT >= 2u) { v1 += simd_shuffle_xor(v1, 4u); v1 += simd_shuffle_xor(v1, 2u); v1 += simd_shuffle_xor(v1, 1u);
                        u1 += simd_shuffle_xor(u1, 4u); u1 += simd_shuffle_xor(u1, 2u); u1 += simd_shuffle_xor(u1, 1u); }
        if (MT >= 3u) { v2 += simd_shuffle_xor(v2, 4u); v2 += simd_shuffle_xor(v2, 2u); v2 += simd_shuffle_xor(v2, 1u);
                        u2 += simd_shuffle_xor(u2, 4u); u2 += simd_shuffle_xor(u2, 2u); u2 += simd_shuffle_xor(u2, 1u); }
        if (MT >= 4u) { v3 += simd_shuffle_xor(v3, 4u); v3 += simd_shuffle_xor(v3, 2u); v3 += simd_shuffle_xor(v3, 1u);
                        u3 += simd_shuffle_xor(u3, 4u); u3 += simd_shuffle_xor(u3, 2u); u3 += simd_shuffle_xor(u3, 1u); }
        if (sl == 0u) {
            if (MT >= 1u) { Y0_blk[out0] = half(v0); if (valid1) Y1_blk[out1] = half(u0); }
            if (MT >= 2u) { Y0_blk[1u * N0 + out0] = half(v1); if (valid1) Y1_blk[1u * N1 + out1] = half(u1); }
            if (MT >= 3u) { Y0_blk[2u * N0 + out0] = half(v2); if (valid1) Y1_blk[2u * N1 + out1] = half(u2); }
            if (MT >= 4u) { Y0_blk[3u * N0 + out0] = half(v3); if (valid1) Y1_blk[3u * N1 + out1] = half(u3); }
        }
    }
}
#undef B243_R2_WORD_APPLY
#undef B243_R2_APPLY

#define DEF_B243_MT_R2(nm, MT) \
kernel void nm( \
    device const half* X [[buffer(0)]], device const uint2* WA [[buffer(1)]], \
    device const ushort* WB [[buffer(2)]], device const half* scales [[buffer(3)]], \
    device half* Y [[buffer(4)]], device const float* GS [[buffer(5)]], \
    constant Q35LinearParams& p [[buffer(6)]], device const uint4* lut [[buffer(7)]], \
    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], \
    uint2 tg_pos [[threadgroup_position_in_grid]]) { \
    const uint row0 = (tg_pos.x * 8u + sg_id * 4u + (lane >> 3)) * 2u; \
    const uint sl = lane & 7u; \
    const uint ng = p.num_g; \
    if (row0 >= p.N) return; \
    const bool valid1 = (row0 + 1u < p.N); \
    const uint row1 = valid1 ? (row0 + 1u) : row0; \
    gemv_b243_row_mt_r2<MT>(reinterpret_cast<device const half4*>(X), lut, GS, \
        WA + ulong(row0) * (ng * 3u), WB + ulong(row0) * ng, scales + ulong(row0) * ng, \
        WA + ulong(row1) * (ng * 3u), WB + ulong(row1) * ng, scales + ulong(row1) * ng, \
        Y, p.N, row0, Y, p.N, row1, valid1, sl, ng, p.K >> 2); \
}

DEF_B243_MT_R2(gemv_b243_q35_m2_r2, 2u)
DEF_B243_MT_R2(gemv_b243_q35_m3_r2, 3u)

template <uint MT>
inline void gemv_b243_pair_mt_r2_impl(
    device const half4* x4, device const uint4* lut, device const float* GS,
    device const uint2* WA1, device const ushort* WB1, device const half* S1, device half* Y1, uint N1,
    device const uint2* WA2, device const ushort* WB2, device const half* S2, device half* Y2, uint N2,
    uint ng, uint K4, uint row0, uint sl
) {
    const uint total = N1 + N2;
    if (row0 >= total) return;
    const bool valid1 = (row0 + 1u < total);
    const uint row1 = valid1 ? (row0 + 1u) : row0;
    device const uint2 *ra0, *ra1; device const ushort *rb0, *rb1;
    device const half *rs0, *rs1; device half *yo0, *yo1;
    uint n0, n1, o0, o1;
    if (row0 < N1) {
        ra0 = WA1 + ulong(row0) * (ng * 3u); rb0 = WB1 + ulong(row0) * ng; rs0 = S1 + ulong(row0) * ng;
        yo0 = Y1; n0 = N1; o0 = row0;
    } else {
        const uint r = row0 - N1;
        ra0 = WA2 + ulong(r) * (ng * 3u); rb0 = WB2 + ulong(r) * ng; rs0 = S2 + ulong(r) * ng;
        yo0 = Y2; n0 = N2; o0 = r;
    }
    if (row1 < N1) {
        ra1 = WA1 + ulong(row1) * (ng * 3u); rb1 = WB1 + ulong(row1) * ng; rs1 = S1 + ulong(row1) * ng;
        yo1 = Y1; n1 = N1; o1 = row1;
    } else {
        const uint r = row1 - N1;
        ra1 = WA2 + ulong(r) * (ng * 3u); rb1 = WB2 + ulong(r) * ng; rs1 = S2 + ulong(r) * ng;
        yo1 = Y2; n1 = N2; o1 = r;
    }
    gemv_b243_row_mt_r2<MT>(x4, lut, GS, ra0, rb0, rs0, ra1, rb1, rs1,
                            yo0, n0, o0, yo1, n1, o1, valid1, sl, ng, K4);
}

#define DEF_B243_PAIR_R2(nm, MT) \
kernel void nm( \
    device const half* X [[buffer(0)]], \
    device const uint2* WA1 [[buffer(1)]], device const ushort* WB1 [[buffer(2)]], \
    device const half* S1 [[buffer(3)]], device half* Y1 [[buffer(4)]], \
    device const uint2* WA2 [[buffer(5)]], device const ushort* WB2 [[buffer(6)]], \
    device const half* S2 [[buffer(7)]], device half* Y2 [[buffer(8)]], \
    device const float* GS [[buffer(9)]], constant Q35LinearParams& p [[buffer(10)]], \
    constant uint& N2 [[buffer(11)]], device const uint4* lut [[buffer(12)]], \
    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], \
    uint2 tg_pos [[threadgroup_position_in_grid]]) { \
    const uint pair = tg_pos.x * 8u + sg_id * 4u + (lane >> 3); \
    const uint sl = lane & 7u; \
    gemv_b243_pair_mt_r2_impl<MT>(reinterpret_cast<device const half4*>(X), lut, GS, \
        WA1, WB1, S1, Y1, p.N, WA2, WB2, S2, Y2, N2, p.num_g, p.K >> 2, pair * 2u, sl); \
}

DEF_B243_PAIR_R2(gemv_b243_pair_q35_m3_r2, 3u)


template <uint MT>
inline void gemv_b243_pair_mt_impl(
    device const half4* x4, device const uint4* lut, device const float* GS,
    device const uint2* WA1, device const ushort* WB1, device const half* S1, device half* Y1, uint N1,
    device const uint2* WA2, device const ushort* WB2, device const half* S2, device half* Y2, uint N2,
    uint ng, uint K4, uint row, uint sl
) {
    if (row < N1) {
        gemv_b243_row_mt<MT>(x4, lut, GS, WA1 + ulong(row) * (ng * 3u), WB1 + ulong(row) * ng,
                             S1 + ulong(row) * ng, Y1, N1, row, sl, ng, K4);
    } else {
        const uint r2 = row - N1;
        gemv_b243_row_mt<MT>(x4, lut, GS, WA2 + ulong(r2) * (ng * 3u), WB2 + ulong(r2) * ng,
                             S2 + ulong(r2) * ng, Y2, N2, r2, sl, ng, K4);
    }
}

#define DEF_B243_PAIR(nm, MT) \
kernel void nm( \
    device const half* X [[buffer(0)]], \
    device const uint2* WA1 [[buffer(1)]], device const ushort* WB1 [[buffer(2)]], \
    device const half* S1 [[buffer(3)]], device half* Y1 [[buffer(4)]], \
    device const uint2* WA2 [[buffer(5)]], device const ushort* WB2 [[buffer(6)]], \
    device const half* S2 [[buffer(7)]], device half* Y2 [[buffer(8)]], \
    device const float* GS [[buffer(9)]], constant Q35LinearParams& p [[buffer(10)]], \
    constant uint& N2 [[buffer(11)]], device const uint4* lut [[buffer(12)]], \
    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], \
    uint2 tg_pos [[threadgroup_position_in_grid]]) { \
    const uint row = tg_pos.x * 8u + sg_id * 4u + (lane >> 3); \
    const uint sl = lane & 7u; \
    const uint N1 = p.N; \
    if (row < N1 + N2) gemv_b243_pair_mt_impl<MT>(reinterpret_cast<device const half4*>(X), lut, GS, \
        WA1, WB1, S1, Y1, N1, WA2, WB2, S2, Y2, N2, p.num_g, p.K >> 2, row, sl); \
}

DEF_B243_PAIR(gemv_b243_pair_q35_m2, 2u)
DEF_B243_PAIR(gemv_b243_pair_q35_m3, 3u)

#define B243_LM_APPLY(WW, XI) \
    if (MT >= 1u) h0 = fma((WW), xp0[(XI)], h0); \
    if (MT >= 2u) h1 = fma((WW), xp1[(XI)], h1); \
    if (MT >= 3u) h2 = fma((WW), xp2[(XI)], h2); \
    if (MT >= 4u) h3 = fma((WW), xp3[(XI)], h3); \
    if (MT >= 5u) h4 = fma((WW), xp4[(XI)], h4); \
    if (MT >= 6u) h5 = fma((WW), xp5[(XI)], h5); \
    if (MT >= 7u) h6 = fma((WW), xp6[(XI)], h6); \
    if (MT >= 8u) h7 = fma((WW), xp7[(XI)], h7);

template <uint MT, uint SG>
inline void lm_head_b243_mt_impl(
    device const half* X, device const float* GS,
    device const uint2* WA, device const ushort* WB, device const half* S,
    device float* tv, device uint* ti, constant uint2& vp, device const uint4* lut,
    threadgroup float* sv, threadgroup uint* si, uint tid, uint sg_id, uint lane, uint tg_id
) {
    constexpr uint RPT = SG * 4u;
    const uint r = lane >> 3, sl = lane & 7u, v = tg_id * RPT + sg_id * 4u + r;
    const uint ng = vp.y >> 7;
    const uint K4 = vp.y >> 2;
    float s0 = -INFINITY, s1 = -INFINITY, s2 = -INFINITY, s3 = -INFINITY;
    float s4 = -INFINITY, s5 = -INFINITY, s6 = -INFINITY, s7 = -INFINITY;
    if (v < vp.x) {
        device const half4* const xp0 = reinterpret_cast<device const half4*>(X);
        device const half4* const xp1 = xp0 + ((MT >= 2u) ? K4 : 0u);
        device const half4* const xp2 = xp0 + ((MT >= 3u) ? 2u * K4 : 0u);
        device const half4* const xp3 = xp0 + ((MT >= 4u) ? 3u * K4 : 0u);
        device const half4* const xp4 = xp0 + ((MT >= 5u) ? 4u * K4 : 0u);
        device const half4* const xp5 = xp0 + ((MT >= 6u) ? 5u * K4 : 0u);
        device const half4* const xp6 = xp0 + ((MT >= 7u) ? 6u * K4 : 0u);
        device const half4* const xp7 = xp0 + ((MT >= 8u) ? 7u * K4 : 0u);
        device const uint2* rowA = WA + ulong(v) * (ng * 3u);
        device const ushort* rowB = WB + ulong(v) * ng;
        device const half* sr = S + ulong(v) * ng;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        for (uint g = sl; g < ng; g += 8u) {
            const uint2 q0 = rowA[g * 3u + 0u];
            const uint2 q1 = rowA[g * 3u + 1u];
            const uint2 q2 = rowA[g * 3u + 2u];
            const uint words[6] = { q0.x, q0.y, q1.x, q1.y, q2.x, q2.y };
            const uint tail = uint(rowB[g]);
            const uint xbase = g * 32u;
            half4 h0 = 0.0h, h1 = 0.0h, h2 = 0.0h, h3 = 0.0h;
            half4 h4 = 0.0h, h5 = 0.0h, h6 = 0.0h, h7 = 0.0h;
            #pragma clang loop unroll(full)
            for (uint wi = 0u; wi < 6u; ++wi) {
                const uint u = words[wi];
                const uchar4 b = as_type<uchar4>(u);
                const uint4 L0 = lut[b.x], L1 = lut[b.y], L2 = lut[b.z], L3 = lut[b.w];
                half4 w0, w1, w2, w3, w4;
                b243_word4(L0, L1, L2, L3, w0, w1, w2, w3, w4);
                const uint xi = xbase + wi * 5u;
                B243_LM_APPLY(w0, xi + 0u)
                B243_LM_APPLY(w1, xi + 1u)
                B243_LM_APPLY(w2, xi + 2u)
                B243_LM_APPLY(w3, xi + 3u)
                B243_LM_APPLY(w4, xi + 4u)
            }
            {
                const uint b0 = tail & 0xffu, b1 = (tail >> 8) & 0xffu;
                const uint4 L0 = lut[b0], L1 = lut[b1];
                const half4 lo0 = as_type<half4>(uint2(L0.x, L0.y));
                const half hi0 = as_type<half>(ushort(L0.z & 0xffffu));
                const half4 lo1 = as_type<half4>(uint2(L1.x, L1.y));
                const half4 wt0 = lo0;
                const half4 wt1 = half4(hi0, lo1.x, lo1.y, lo1.z);
                B243_LM_APPLY(wt0, xbase + 30u)
                B243_LM_APPLY(wt1, xbase + 31u)
            }
            const float sg = float(sr[g]);
            if (MT >= 1u) a0 += gemv_g128_group_term(h0, GS[g], sg);
            if (MT >= 2u) a1 += gemv_g128_group_term(h1, GS[1u * ng + g], sg);
            if (MT >= 3u) a2 += gemv_g128_group_term(h2, GS[2u * ng + g], sg);
            if (MT >= 4u) a3 += gemv_g128_group_term(h3, GS[3u * ng + g], sg);
            if (MT >= 5u) a4 += gemv_g128_group_term(h4, GS[4u * ng + g], sg);
            if (MT >= 6u) a5 += gemv_g128_group_term(h5, GS[5u * ng + g], sg);
            if (MT >= 7u) a6 += gemv_g128_group_term(h6, GS[6u * ng + g], sg);
            if (MT >= 8u) a7 += gemv_g128_group_term(h7, GS[7u * ng + g], sg);
        }
        if (MT >= 1u) { s0 = a0; s0 += simd_shuffle_xor(s0, 4u); s0 += simd_shuffle_xor(s0, 2u); s0 += simd_shuffle_xor(s0, 1u); }
        if (MT >= 2u) { s1 = a1; s1 += simd_shuffle_xor(s1, 4u); s1 += simd_shuffle_xor(s1, 2u); s1 += simd_shuffle_xor(s1, 1u); }
        if (MT >= 3u) { s2 = a2; s2 += simd_shuffle_xor(s2, 4u); s2 += simd_shuffle_xor(s2, 2u); s2 += simd_shuffle_xor(s2, 1u); }
        if (MT >= 4u) { s3 = a3; s3 += simd_shuffle_xor(s3, 4u); s3 += simd_shuffle_xor(s3, 2u); s3 += simd_shuffle_xor(s3, 1u); }
        if (MT >= 5u) { s4 = a4; s4 += simd_shuffle_xor(s4, 4u); s4 += simd_shuffle_xor(s4, 2u); s4 += simd_shuffle_xor(s4, 1u); }
        if (MT >= 6u) { s5 = a5; s5 += simd_shuffle_xor(s5, 4u); s5 += simd_shuffle_xor(s5, 2u); s5 += simd_shuffle_xor(s5, 1u); }
        if (MT >= 7u) { s6 = a6; s6 += simd_shuffle_xor(s6, 4u); s6 += simd_shuffle_xor(s6, 2u); s6 += simd_shuffle_xor(s6, 1u); }
        if (MT >= 8u) { s7 = a7; s7 += simd_shuffle_xor(s7, 4u); s7 += simd_shuffle_xor(s7, 2u); s7 += simd_shuffle_xor(s7, 1u); }
    }
    if (sl == 0u) {
        if (MT >= 1u) { sv[0u * RPT + sg_id * 4u + r] = s0; si[0u * RPT + sg_id * 4u + r] = v; }
        if (MT >= 2u) { sv[1u * RPT + sg_id * 4u + r] = s1; si[1u * RPT + sg_id * 4u + r] = v; }
        if (MT >= 3u) { sv[2u * RPT + sg_id * 4u + r] = s2; si[2u * RPT + sg_id * 4u + r] = v; }
        if (MT >= 4u) { sv[3u * RPT + sg_id * 4u + r] = s3; si[3u * RPT + sg_id * 4u + r] = v; }
        if (MT >= 5u) { sv[4u * RPT + sg_id * 4u + r] = s4; si[4u * RPT + sg_id * 4u + r] = v; }
        if (MT >= 6u) { sv[5u * RPT + sg_id * 4u + r] = s5; si[5u * RPT + sg_id * 4u + r] = v; }
        if (MT >= 7u) { sv[6u * RPT + sg_id * 4u + r] = s6; si[6u * RPT + sg_id * 4u + r] = v; }
        if (MT >= 8u) { sv[7u * RPT + sg_id * 4u + r] = s7; si[7u * RPT + sg_id * 4u + r] = v; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n_tgs = (vp.x + RPT - 1u) / RPT;
    if (tid < MT) {
        float bv = sv[tid * RPT]; uint bi = si[tid * RPT];
        for (uint i = 1u; i < RPT; ++i)
            if (sv[tid * RPT + i] > bv || (sv[tid * RPT + i] == bv && si[tid * RPT + i] < bi)) { bv = sv[tid * RPT + i]; bi = si[tid * RPT + i]; }
        tv[ulong(tid) * n_tgs + tg_id] = bv; ti[ulong(tid) * n_tgs + tg_id] = bi;
    }
}
#undef B243_LM_APPLY

#define DEF_LM_MT_B243(nm, MT, SG) \
kernel void nm(device const half* X[[buffer(0)]], device const uint2* WA[[buffer(1)]], \
    device const ushort* WB[[buffer(2)]], device const half* S[[buffer(3)]], \
    device float* tv[[buffer(4)]], device uint* ti[[buffer(5)]], \
    device const float* GS[[buffer(6)]], constant uint2& vp[[buffer(7)]], device const uint4* lut[[buffer(8)]], \
    uint tid[[thread_index_in_threadgroup]], uint sg[[simdgroup_index_in_threadgroup]], \
    uint ln[[thread_index_in_simdgroup]], uint tg[[threadgroup_position_in_grid]]) { \
    threadgroup float sv[MT * SG * 4u]; threadgroup uint si[MT * SG * 4u]; \
    lm_head_b243_mt_impl<MT, SG>(X, GS, WA, WB, S, tv, ti, vp, lut, sv, si, tid, sg, ln, tg); }

DEF_LM_MT_B243(lm_head_b243_m2_argmax_q35, 2u, 4u)
DEF_LM_MT_B243(lm_head_b243_m3_argmax_q35, 3u, 2u)
DEF_LM_MT_B243(lm_head_b243_m4_argmax_q35, 4u, 2u)
// W7-T1: multi-row (M=5..8) fused lm_head argmax for batched B=5..8 decode
// (SG=2 -> RPT=8 vocab rows/TG, 64T, 8-row*8-float TG scratch <= 512 B).
DEF_LM_MT_B243(lm_head_b243_m5_argmax_q35, 5u, 2u)
DEF_LM_MT_B243(lm_head_b243_m6_argmax_q35, 6u, 2u)
DEF_LM_MT_B243(lm_head_b243_m7_argmax_q35, 7u, 2u)
DEF_LM_MT_B243(lm_head_b243_m8_argmax_q35, 8u, 2u)

// R2 X-reuse variant for M=2/M=3 Base-243 lm_head argmax (experiment).
#define LM_R2_APPLY(WA_, WB_, XI) \
    if (MT >= 1u) { const half4 xv = xp0[(XI)]; h0 = fma((WA_), xv, h0); k0 = fma((WB_), xv, k0); } \
    if (MT >= 2u) { const half4 xv = xp1[(XI)]; h1 = fma((WA_), xv, h1); k1 = fma((WB_), xv, k1); } \
    if (MT >= 3u) { const half4 xv = xp2[(XI)]; h2 = fma((WA_), xv, h2); k2 = fma((WB_), xv, k2); } \
    if (MT >= 4u) { const half4 xv = xp3[(XI)]; h3 = fma((WA_), xv, h3); k3 = fma((WB_), xv, k3); }
#define LM_R2_WORD(U0, U1, OFF) do { \
    half4 w0, w1, w2, w3, w4, z0, z1, z2, z3, z4; \
    b243_word4_old(lut, (U0), w0, w1, w2, w3, w4); \
    b243_word4_old(lut, (U1), z0, z1, z2, z3, z4); \
    const uint xi = xbase + (OFF); \
    LM_R2_APPLY(w0, z0, xi + 0u); \
    LM_R2_APPLY(w1, z1, xi + 1u); \
    LM_R2_APPLY(w2, z2, xi + 2u); \
    LM_R2_APPLY(w3, z3, xi + 3u); \
    LM_R2_APPLY(w4, z4, xi + 4u); \
} while (0)

template <uint MT, uint SG>
inline void lm_head_b243_mt_r2_impl(
    device const half* X, device const float* GS,
    device const uint2* WA, device const ushort* WB, device const half* S,
    device float* tv, device uint* ti, constant uint2& vp, device const uint4* lut,
    threadgroup float* sv, threadgroup uint* si, uint tid, uint sg_id, uint lane, uint tg_id
) {
    constexpr uint RPT = SG * 4u;
    const uint r = lane >> 3, sl = lane & 7u;
    const uint v0 = tg_id * (2u * RPT) + sg_id * 4u + r;
    const uint v1 = v0 + RPT;
    const uint ng = vp.y >> 7;
    const uint K4 = vp.y >> 2;
    float s0 = -INFINITY, s1 = -INFINITY, s2 = -INFINITY, s3 = -INFINITY;
    float t0 = -INFINITY, t1 = -INFINITY, t2 = -INFINITY, t3 = -INFINITY;
    if (v0 < vp.x) {
        const bool valid1 = (v1 < vp.x);
        const uint row1c = valid1 ? v1 : v0;
        device const half4* const xp0 = reinterpret_cast<device const half4*>(X);
        device const half4* const xp1 = xp0 + ((MT >= 2u) ? K4 : 0u);
        device const half4* const xp2 = xp0 + ((MT >= 3u) ? 2u * K4 : 0u);
        device const half4* const xp3 = xp0 + ((MT >= 4u) ? 3u * K4 : 0u);
        device const uint2* rowA0 = WA + ulong(v0) * (ng * 3u);
        device const ushort* rowB0 = WB + ulong(v0) * ng;
        device const half* sr0 = S + ulong(v0) * ng;
        device const uint2* rowA1 = WA + ulong(row1c) * (ng * 3u);
        device const ushort* rowB1 = WB + ulong(row1c) * ng;
        device const half* sr1 = S + ulong(row1c) * ng;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        for (uint g = sl; g < ng; g += 8u) {
            const uint2 p0 = rowA0[g * 3u + 0u], p1 = rowA0[g * 3u + 1u], p2 = rowA0[g * 3u + 2u];
            const uint2 q0 = rowA1[g * 3u + 0u], q1 = rowA1[g * 3u + 1u], q2 = rowA1[g * 3u + 2u];
            const uint tail0 = uint(rowB0[g]), tail1 = uint(rowB1[g]);
            const uint xbase = g * 32u;
            half4 h0 = 0.0h, h1 = 0.0h, h2 = 0.0h, h3 = 0.0h;
            half4 k0 = 0.0h, k1 = 0.0h, k2 = 0.0h, k3 = 0.0h;
            LM_R2_WORD(p0.x, q0.x, 0u);
            LM_R2_WORD(p0.y, q0.y, 5u);
            LM_R2_WORD(p1.x, q1.x, 10u);
            LM_R2_WORD(p1.y, q1.y, 15u);
            LM_R2_WORD(p2.x, q2.x, 20u);
            LM_R2_WORD(p2.y, q2.y, 25u);
            {
                half4 wt0, wt1, zt0, zt1;
                b243_tail2_old(lut, tail0, wt0, wt1);
                b243_tail2_old(lut, tail1, zt0, zt1);
                LM_R2_APPLY(wt0, zt0, xbase + 30u);
                LM_R2_APPLY(wt1, zt1, xbase + 31u);
            }
            const float sg0 = float(sr0[g]), sg1 = float(sr1[g]);
            if (MT >= 1u) { a0 += gemv_g128_group_term(h0, GS[g], sg0); c0 += gemv_g128_group_term(k0, GS[g], sg1); }
            if (MT >= 2u) { a1 += gemv_g128_group_term(h1, GS[1u * ng + g], sg0); c1 += gemv_g128_group_term(k1, GS[1u * ng + g], sg1); }
            if (MT >= 3u) { a2 += gemv_g128_group_term(h2, GS[2u * ng + g], sg0); c2 += gemv_g128_group_term(k2, GS[2u * ng + g], sg1); }
            if (MT >= 4u) { a3 += gemv_g128_group_term(h3, GS[3u * ng + g], sg0); c3 += gemv_g128_group_term(k3, GS[3u * ng + g], sg1); }
        }
        float q0 = a0, q1 = a1, q2 = a2, q3 = a3, r0 = c0, r1 = c1, r2 = c2, r3 = c3;
        if (MT >= 1u) { q0 += simd_shuffle_xor(q0, 4u); q0 += simd_shuffle_xor(q0, 2u); q0 += simd_shuffle_xor(q0, 1u);
                        r0 += simd_shuffle_xor(r0, 4u); r0 += simd_shuffle_xor(r0, 2u); r0 += simd_shuffle_xor(r0, 1u); }
        if (MT >= 2u) { q1 += simd_shuffle_xor(q1, 4u); q1 += simd_shuffle_xor(q1, 2u); q1 += simd_shuffle_xor(q1, 1u);
                        r1 += simd_shuffle_xor(r1, 4u); r1 += simd_shuffle_xor(r1, 2u); r1 += simd_shuffle_xor(r1, 1u); }
        if (MT >= 3u) { q2 += simd_shuffle_xor(q2, 4u); q2 += simd_shuffle_xor(q2, 2u); q2 += simd_shuffle_xor(q2, 1u);
                        r2 += simd_shuffle_xor(r2, 4u); r2 += simd_shuffle_xor(r2, 2u); r2 += simd_shuffle_xor(r2, 1u); }
        if (MT >= 4u) { q3 += simd_shuffle_xor(q3, 4u); q3 += simd_shuffle_xor(q3, 2u); q3 += simd_shuffle_xor(q3, 1u);
                        r3 += simd_shuffle_xor(r3, 4u); r3 += simd_shuffle_xor(r3, 2u); r3 += simd_shuffle_xor(r3, 1u); }
        s0 = q0; s1 = q1; s2 = q2; s3 = q3;
        if (valid1) { t0 = r0; t1 = r1; t2 = r2; t3 = r3; }
    }
    if (sl == 0u) {
        const uint base = sg_id * 4u + r;
        if (MT >= 1u) { sv[0u * 2u * RPT + base] = s0; si[0u * 2u * RPT + base] = v0;
                        sv[0u * 2u * RPT + RPT + base] = t0; si[0u * 2u * RPT + RPT + base] = v1; }
        if (MT >= 2u) { sv[1u * 2u * RPT + base] = s1; si[1u * 2u * RPT + base] = v0;
                        sv[1u * 2u * RPT + RPT + base] = t1; si[1u * 2u * RPT + RPT + base] = v1; }
        if (MT >= 3u) { sv[2u * 2u * RPT + base] = s2; si[2u * 2u * RPT + base] = v0;
                        sv[2u * 2u * RPT + RPT + base] = t2; si[2u * 2u * RPT + RPT + base] = v1; }
        if (MT >= 4u) { sv[3u * 2u * RPT + base] = s3; si[3u * 2u * RPT + base] = v0;
                        sv[3u * 2u * RPT + RPT + base] = t3; si[3u * 2u * RPT + RPT + base] = v1; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n_tgs = (vp.x + 2u * RPT - 1u) / (2u * RPT);
    if (tid < MT) {
        float bv = sv[tid * 2u * RPT]; uint bi = si[tid * 2u * RPT];
        for (uint i = 1u; i < 2u * RPT; ++i) {
            const float val = sv[tid * 2u * RPT + i]; const uint idx = si[tid * 2u * RPT + i];
            if (val > bv || (val == bv && idx < bi)) { bv = val; bi = idx; }
        }
        tv[ulong(tid) * n_tgs + tg_id] = bv; ti[ulong(tid) * n_tgs + tg_id] = bi;
    }
}
#undef LM_R2_WORD
#undef LM_R2_APPLY

#define DEF_LM_MT_B243_R2(nm, MT, SG) \
kernel void nm(device const half* X[[buffer(0)]], device const uint2* WA[[buffer(1)]], \
    device const ushort* WB[[buffer(2)]], device const half* S[[buffer(3)]], \
    device float* tv[[buffer(4)]], device uint* ti[[buffer(5)]], \
    device const float* GS[[buffer(6)]], constant uint2& vp[[buffer(7)]], device const uint4* lut[[buffer(8)]], \
    uint tid[[thread_index_in_threadgroup]], uint sg[[simdgroup_index_in_threadgroup]], \
    uint ln[[thread_index_in_simdgroup]], uint tg[[threadgroup_position_in_grid]]) { \
    threadgroup float sv[MT * 2u * SG * 4u]; threadgroup uint si[MT * 2u * SG * 4u]; \
    lm_head_b243_mt_r2_impl<MT, SG>(X, GS, WA, WB, S, tv, ti, vp, lut, sv, si, tid, sg, ln, tg); }

DEF_LM_MT_B243_R2(lm_head_b243_m2_argmax_r2_q35, 2u, 4u)
DEF_LM_MT_B243_R2(lm_head_b243_m3_argmax_r2_q35, 3u, 2u)

// M=1 lm_head + per-TG top-2 (adaptive MTP margin), Base-243 weights.
kernel void lm_head_b243_m1_top2_q35(
    device const half*  x       [[buffer(0)]],
    device const uint2* WA      [[buffer(1)]],
    device const ushort* WB     [[buffer(2)]],
    device const half*  scales  [[buffer(3)]],
    device float*       tg_vals [[buffer(4)]],
    device uint*        tg_idxs [[buffer(5)]],
    device const float* GS      [[buffer(6)]],
    constant uint2&     vp      [[buffer(7)]],
    device const uint4* lut     [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]], uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint tg_id [[threadgroup_position_in_grid]]
) {
    const uint r = lane >> 3, sl = lane & 7u, v = tg_id * 8u + sg_id * 4u + r;
    float sum = -INFINITY;
    if (v < vp.x) {
        const uint ng = vp.y >> 7;
        device const half4* x4 = reinterpret_cast<device const half4*>(x);
        device const uint2* rowA = WA + ulong(v) * (ng * 3u);
        device const ushort* rowB = WB + ulong(v) * ng;
        device const half* sr = scales + ulong(v) * ng;
        float acc = 0.0f;
        for (uint g = sl; g < ng; g += 8u) {
            const uint2 q0 = rowA[g * 3u + 0u];
            const uint2 q1 = rowA[g * 3u + 1u];
            const uint2 q2 = rowA[g * 3u + 2u];
            const uint words[6] = { q0.x, q0.y, q1.x, q1.y, q2.x, q2.y };
            const uint tail = uint(rowB[g]);
            const uint xbase = g * 32u;
            half4 h = 0.0h;
            #pragma clang loop unroll(full)
            for (uint wi = 0u; wi < 6u; ++wi) {
                const uint u = words[wi];
                const uchar4 b = as_type<uchar4>(u);
                const uint4 L0 = lut[b.x], L1 = lut[b.y], L2 = lut[b.z], L3 = lut[b.w];
                half4 w0, w1, w2, w3, w4;
                b243_word4(L0, L1, L2, L3, w0, w1, w2, w3, w4);
                const uint xi = xbase + wi * 5u;
                h = fma(w0, x4[xi + 0u], h); h = fma(w1, x4[xi + 1u], h);
                h = fma(w2, x4[xi + 2u], h); h = fma(w3, x4[xi + 3u], h);
                h = fma(w4, x4[xi + 4u], h);
            }
            {
                const uint b0 = tail & 0xffu, b1 = (tail >> 8) & 0xffu;
                const uint4 L0 = lut[b0], L1 = lut[b1];
                const half4 lo0 = as_type<half4>(uint2(L0.x, L0.y));
                const half hi0 = as_type<half>(ushort(L0.z & 0xffffu));
                const half4 lo1 = as_type<half4>(uint2(L1.x, L1.y));
                h = fma(lo0, x4[xbase + 30u], h);
                h = fma(half4(hi0, lo1.x, lo1.y, lo1.z), x4[xbase + 31u], h);
            }
            acc += gemv_g128_group_term(h, GS[g], float(sr[g]));
        }
        acc += simd_shuffle_xor(acc, 4u); acc += simd_shuffle_xor(acc, 2u); acc += simd_shuffle_xor(acc, 1u);
        sum = acc;
    }
    threadgroup float sv[8]; threadgroup uint si[8];
    if (sl == 0u) { sv[sg_id * 4u + r] = sum; si[sg_id * 4u + r] = v; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float b1 = -INFINITY, b2 = -INFINITY; uint i1 = 0xFFFFFFFFu, i2 = 0xFFFFFFFFu;
        for (uint i = 0u; i < 8u; ++i) {
            const float val = sv[i]; const uint idx = si[i];
            if (val > b1 || (val == b1 && idx < i1)) { b2 = b1; i2 = i1; b1 = val; i1 = idx; }
            else if (val > b2 || (val == b2 && idx < i2)) { b2 = val; i2 = idx; }
        }
        const uint n_tgs = (vp.x + 7u) / 8u;
        tg_vals[tg_id] = b1; tg_idxs[tg_id] = i1;
        tg_vals[n_tgs + tg_id] = b2; tg_idxs[n_tgs + tg_id] = i2;
    }
}

// Full-vocab logits (--dump-logits / top5 / temp>0) with Base-243 weights.
// Matches lm_head_gemv_2bit_g128_q35 exactly: same 32-lane group loop, same
// h0/h1 even-odd chunk FMA order, same sx grouping, same simd_sum.
kernel void lm_head_b243_logits_q35(
    device const half*  x      [[buffer(0)]],
    device const uint2* WA     [[buffer(1)]],
    device const ushort* WB    [[buffer(2)]],
    device const half*  scales [[buffer(3)]],
    device float*       logits [[buffer(4)]],
    constant uint2&     vp     [[buffer(5)]],
    device const uint4* lut    [[buffer(6)]],
    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint tg_id [[threadgroup_position_in_grid]]
) {
    const uint v = tg_id * 4u + sg_id;
    if (v >= vp.x) return;
    const uint ng = vp.y >> 7;
    device const half4* x4 = reinterpret_cast<device const half4*>(x);
    device const uint2* rowA = WA + ulong(v) * (ng * 3u);
    device const ushort* rowB = WB + ulong(v) * ng;
    device const half* sr = scales + ulong(v) * ng;
    float acc = 0.0f;
    for (uint g = lane; g < ng; g += 32u) {
        const uint2 q0 = rowA[g * 3u + 0u];
        const uint2 q1 = rowA[g * 3u + 1u];
        const uint2 q2 = rowA[g * 3u + 2u];
        const uint words[6] = { q0.x, q0.y, q1.x, q1.y, q2.x, q2.y };
        const uint tail = uint(rowB[g]);
        const uint xbase = g * 32u;
        half4 h0 = 0.0h, h1 = 0.0h, sx = 0.0h;
        uint ch = 0u;
        #pragma clang loop unroll(full)
        for (uint wi = 0u; wi < 6u; ++wi) {
            const uint u = words[wi];
            const uchar4 b = as_type<uchar4>(u);
            const uint4 L0 = lut[b.x], L1 = lut[b.y], L2 = lut[b.z], L3 = lut[b.w];
            half4 w0, w1, w2, w3, w4;
            b243_word4(L0, L1, L2, L3, w0, w1, w2, w3, w4);
            const half4 wv[5] = { w0, w1, w2, w3, w4 };
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < 5u; ++t) {
                const half4 xv = x4[xbase + ch];
                if ((ch & 1u) == 0u) h0 = fma(wv[t], xv, h0); else h1 = fma(wv[t], xv, h1);
                ++ch;
            }
        }
        {
            const uint b0 = tail & 0xffu, b1 = (tail >> 8) & 0xffu;
            const uint4 L0 = lut[b0], L1 = lut[b1];
            const half4 lo0 = as_type<half4>(uint2(L0.x, L0.y));
            const half hi0 = as_type<half>(ushort(L0.z & 0xffffu));
            const half4 lo1 = as_type<half4>(uint2(L1.x, L1.y));
            const half4 wt0 = lo0;
            const half4 wt1 = half4(hi0, lo1.x, lo1.y, lo1.z);
            h0 = fma(wt0, x4[xbase + 30u], h0);
            h1 = fma(wt1, x4[xbase + 31u], h1);
        }
        #pragma clang loop unroll(full)
        for (uint hi = 0u; hi < 2u; ++hi) {
            device const half4* xh = x4 + xbase + hi * 16u;
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 4u; ++c) {
                const half4 x0 = xh[c * 4u + 0u], x1 = xh[c * 4u + 1u];
                const half4 x2 = xh[c * 4u + 2u], x3 = xh[c * 4u + 3u];
                sx += (x0 + x1) + (x2 + x3);
            }
        }
        const half4 d = gemv_g128_logits_delta(h0, h1, sx);
        acc += gemv_g128_logits_term(d, float(sr[g]));
    }
    const float sum = simd_sum(acc);
    if (lane == 0u) logits[v] = sum;
}

// ============================================================================
// W7-T3: batched K=1 speculative decode (B=2..4 -> verify M=2B in {4,6,8}).
//   1) exact multi-row GEMV / lm_head for M=6,8 (per-row arithmetic identical to
//      the M=1/4 kernels: same g-order, half4 FMA chain, strict-fp group term and
//      xor-4/2/1 reduction -> bit-exact per-row logits).
//   2) multi-row Q4 GEMV for the batched MTP draft head (rows 2/4/8 in one weight pass).
//   3) paired per-slot attention (2 causal rows per slot) + conv pair snapshot.
// ============================================================================

// 1a. v1 2bit_g128 GEMV M=6 / M=8 (template impl is generic over MT).
DEF_Q2_M(gemv_2bit_g128_q35_m6, 6u)
DEF_Q2_M(gemv_2bit_g128_q35_m8, 8u)

// 1b. v1 lm_head argmax M=6 / M=8.
DEF_LM_MT(lm_head_m6_argmax_q35, 6u, 2u)
DEF_LM_MT(lm_head_m8_argmax_q35, 8u, 2u)

// 2. Multi-row Q4 GEMV (draft head): explicit scalar rows (MT=2/4/8, single weight pass)
kernel void gemv_q4_g32_q35_m4(
    device const half* X [[buffer(0)]], device const uint4* W [[buffer(1)]],
    device const half* scales [[buffer(2)]], device const half* biases [[buffer(3)]],
    device half* Y [[buffer(4)]], constant Q35LinearParams& p [[buffer(5)]],
    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
    const uint row = tg.x * 8u + sg_id * 4u + (lane >> 3);
    const uint sl = lane & 7u;
    if (row >= p.N) return;
    const uint ng = p.num_g;
    device const uint4* Wr = W + ulong(row) * ng;
    device const half* Sr = scales + ulong(row) * ng;
    device const half* Br = biases + ulong(row) * ng;
    device const half4* xp0 = reinterpret_cast<device const half4*>(X);
    device const half4* xp1 = xp0 + 1u * (p.K >> 2);
    device const half4* xp2 = xp0 + 2u * (p.K >> 2);
    device const half4* xp3 = xp0 + 3u * (p.K >> 2);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint g = sl; g < ng; g += 8u) {
        const uint4 raw = Wr[g];
        const float sv = float(Sr[g]), bv = float(Br[g]);
        half4 h0 = 0.0h, s0 = 0.0h, h1 = 0.0h, s1 = 0.0h, h2 = 0.0h, s2 = 0.0h, h3 = 0.0h, s3 = 0.0h;
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            const uint u = raw[c];
            const half4 w0 = half4(as_type<uchar4>(u & 0x0F0F0F0Fu));
            const half4 w1 = half4(as_type<uchar4>((u >> 4) & 0x0F0F0F0Fu));
            { const half4 a0 = xp0[g * 8u + c * 2u], a1 = xp0[g * 8u + c * 2u + 1u];
              h0 = fma(w0, a0, h0); h0 = fma(w1, a1, h0); s0 += a0 + a1; }
            { const half4 a0 = xp1[g * 8u + c * 2u], a1 = xp1[g * 8u + c * 2u + 1u];
              h1 = fma(w0, a0, h1); h1 = fma(w1, a1, h1); s1 += a0 + a1; }
            { const half4 a0 = xp2[g * 8u + c * 2u], a1 = xp2[g * 8u + c * 2u + 1u];
              h2 = fma(w0, a0, h2); h2 = fma(w1, a1, h2); s2 += a0 + a1; }
            { const half4 a0 = xp3[g * 8u + c * 2u], a1 = xp3[g * 8u + c * 2u + 1u];
              h3 = fma(w0, a0, h3); h3 = fma(w1, a1, h3); s3 += a0 + a1; }
        }
        a0 += fma(float(h0.x + h0.y) + float(h0.z + h0.w), sv, (float(s0.x + s0.y) + float(s0.z + s0.w)) * bv);
        a1 += fma(float(h1.x + h1.y) + float(h1.z + h1.w), sv, (float(s1.x + s1.y) + float(s1.z + s1.w)) * bv);
        a2 += fma(float(h2.x + h2.y) + float(h2.z + h2.w), sv, (float(s2.x + s2.y) + float(s2.z + s2.w)) * bv);
        a3 += fma(float(h3.x + h3.y) + float(h3.z + h3.w), sv, (float(s3.x + s3.y) + float(s3.z + s3.w)) * bv);
    }
    { float a = a0; a += simd_shuffle_xor(a, 4u); a += simd_shuffle_xor(a, 2u); a += simd_shuffle_xor(a, 1u); if (sl == 0u) Y[0u * p.N + row] = half(a); }
    { float a = a1; a += simd_shuffle_xor(a, 4u); a += simd_shuffle_xor(a, 2u); a += simd_shuffle_xor(a, 1u); if (sl == 0u) Y[1u * p.N + row] = half(a); }
    { float a = a2; a += simd_shuffle_xor(a, 4u); a += simd_shuffle_xor(a, 2u); a += simd_shuffle_xor(a, 1u); if (sl == 0u) Y[2u * p.N + row] = half(a); }
    { float a = a3; a += simd_shuffle_xor(a, 4u); a += simd_shuffle_xor(a, 2u); a += simd_shuffle_xor(a, 1u); if (sl == 0u) Y[3u * p.N + row] = half(a); }
}

kernel void gemv_q4_g32_q35_m8(
    device const half* X [[buffer(0)]], device const uint4* W [[buffer(1)]],
    device const half* scales [[buffer(2)]], device const half* biases [[buffer(3)]],
    device half* Y [[buffer(4)]], constant Q35LinearParams& p [[buffer(5)]],
    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
    const uint row = tg.x * 8u + sg_id * 4u + (lane >> 3);
    const uint sl = lane & 7u;
    if (row >= p.N) return;
    const uint ng = p.num_g;
    device const uint4* Wr = W + ulong(row) * ng;
    device const half* Sr = scales + ulong(row) * ng;
    device const half* Br = biases + ulong(row) * ng;
    device const half4* xp0 = reinterpret_cast<device const half4*>(X);
    device const half4* xp1 = xp0 + 1u * (p.K >> 2);
    device const half4* xp2 = xp0 + 2u * (p.K >> 2);
    device const half4* xp3 = xp0 + 3u * (p.K >> 2);
    device const half4* xp4 = xp0 + 4u * (p.K >> 2);
    device const half4* xp5 = xp0 + 5u * (p.K >> 2);
    device const half4* xp6 = xp0 + 6u * (p.K >> 2);
    device const half4* xp7 = xp0 + 7u * (p.K >> 2);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint g = sl; g < ng; g += 8u) {
        const uint4 raw = Wr[g];
        const float sv = float(Sr[g]), bv = float(Br[g]);
        half4 h0 = 0.0h, s0 = 0.0h, h1 = 0.0h, s1 = 0.0h, h2 = 0.0h, s2 = 0.0h, h3 = 0.0h, s3 = 0.0h, h4 = 0.0h, s4 = 0.0h, h5 = 0.0h, s5 = 0.0h, h6 = 0.0h, s6 = 0.0h, h7 = 0.0h, s7 = 0.0h;
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            const uint u = raw[c];
            const half4 w0 = half4(as_type<uchar4>(u & 0x0F0F0F0Fu));
            const half4 w1 = half4(as_type<uchar4>((u >> 4) & 0x0F0F0F0Fu));
            { const half4 a0 = xp0[g * 8u + c * 2u], a1 = xp0[g * 8u + c * 2u + 1u];
              h0 = fma(w0, a0, h0); h0 = fma(w1, a1, h0); s0 += a0 + a1; }
            { const half4 a0 = xp1[g * 8u + c * 2u], a1 = xp1[g * 8u + c * 2u + 1u];
              h1 = fma(w0, a0, h1); h1 = fma(w1, a1, h1); s1 += a0 + a1; }
            { const half4 a0 = xp2[g * 8u + c * 2u], a1 = xp2[g * 8u + c * 2u + 1u];
              h2 = fma(w0, a0, h2); h2 = fma(w1, a1, h2); s2 += a0 + a1; }
            { const half4 a0 = xp3[g * 8u + c * 2u], a1 = xp3[g * 8u + c * 2u + 1u];
              h3 = fma(w0, a0, h3); h3 = fma(w1, a1, h3); s3 += a0 + a1; }
            { const half4 a0 = xp4[g * 8u + c * 2u], a1 = xp4[g * 8u + c * 2u + 1u];
              h4 = fma(w0, a0, h4); h4 = fma(w1, a1, h4); s4 += a0 + a1; }
            { const half4 a0 = xp5[g * 8u + c * 2u], a1 = xp5[g * 8u + c * 2u + 1u];
              h5 = fma(w0, a0, h5); h5 = fma(w1, a1, h5); s5 += a0 + a1; }
            { const half4 a0 = xp6[g * 8u + c * 2u], a1 = xp6[g * 8u + c * 2u + 1u];
              h6 = fma(w0, a0, h6); h6 = fma(w1, a1, h6); s6 += a0 + a1; }
            { const half4 a0 = xp7[g * 8u + c * 2u], a1 = xp7[g * 8u + c * 2u + 1u];
              h7 = fma(w0, a0, h7); h7 = fma(w1, a1, h7); s7 += a0 + a1; }
        }
        a0 += fma(float(h0.x + h0.y) + float(h0.z + h0.w), sv, (float(s0.x + s0.y) + float(s0.z + s0.w)) * bv);
        a1 += fma(float(h1.x + h1.y) + float(h1.z + h1.w), sv, (float(s1.x + s1.y) + float(s1.z + s1.w)) * bv);
        a2 += fma(float(h2.x + h2.y) + float(h2.z + h2.w), sv, (float(s2.x + s2.y) + float(s2.z + s2.w)) * bv);
        a3 += fma(float(h3.x + h3.y) + float(h3.z + h3.w), sv, (float(s3.x + s3.y) + float(s3.z + s3.w)) * bv);
        a4 += fma(float(h4.x + h4.y) + float(h4.z + h4.w), sv, (float(s4.x + s4.y) + float(s4.z + s4.w)) * bv);
        a5 += fma(float(h5.x + h5.y) + float(h5.z + h5.w), sv, (float(s5.x + s5.y) + float(s5.z + s5.w)) * bv);
        a6 += fma(float(h6.x + h6.y) + float(h6.z + h6.w), sv, (float(s6.x + s6.y) + float(s6.z + s6.w)) * bv);
        a7 += fma(float(h7.x + h7.y) + float(h7.z + h7.w), sv, (float(s7.x + s7.y) + float(s7.z + s7.w)) * bv);
    }
    { float a = a0; a += simd_shuffle_xor(a, 4u); a += simd_shuffle_xor(a, 2u); a += simd_shuffle_xor(a, 1u); if (sl == 0u) Y[0u * p.N + row] = half(a); }
    { float a = a1; a += simd_shuffle_xor(a, 4u); a += simd_shuffle_xor(a, 2u); a += simd_shuffle_xor(a, 1u); if (sl == 0u) Y[1u * p.N + row] = half(a); }
    { float a = a2; a += simd_shuffle_xor(a, 4u); a += simd_shuffle_xor(a, 2u); a += simd_shuffle_xor(a, 1u); if (sl == 0u) Y[2u * p.N + row] = half(a); }
    { float a = a3; a += simd_shuffle_xor(a, 4u); a += simd_shuffle_xor(a, 2u); a += simd_shuffle_xor(a, 1u); if (sl == 0u) Y[3u * p.N + row] = half(a); }
    { float a = a4; a += simd_shuffle_xor(a, 4u); a += simd_shuffle_xor(a, 2u); a += simd_shuffle_xor(a, 1u); if (sl == 0u) Y[4u * p.N + row] = half(a); }
    { float a = a5; a += simd_shuffle_xor(a, 4u); a += simd_shuffle_xor(a, 2u); a += simd_shuffle_xor(a, 1u); if (sl == 0u) Y[5u * p.N + row] = half(a); }
    { float a = a6; a += simd_shuffle_xor(a, 4u); a += simd_shuffle_xor(a, 2u); a += simd_shuffle_xor(a, 1u); if (sl == 0u) Y[6u * p.N + row] = half(a); }
    { float a = a7; a += simd_shuffle_xor(a, 4u); a += simd_shuffle_xor(a, 2u); a += simd_shuffle_xor(a, 1u); if (sl == 0u) Y[7u * p.N + row] = half(a); }
}

// 3a. W7/W9: batched attention prep for up to 16 rows (row slot/pos tables passed as 32 uints).
struct Q35RowSlots { uint slot[16]; uint pos[16]; };
kernel void qwen35_attn_prep_batched8(
    device const half*      QKV      [[buffer(0)]],
    device half*            K_cache  [[buffer(1)]],
    device half*            V_cache  [[buffer(2)]],
    device half*            q_rot    [[buffer(3)]],
    device const half*      q_norm   [[buffer(4)]],
    device const half*      k_norm   [[buffer(5)]],
    constant Q35AttnParams& p        [[buffer(6)]],
    constant Q35RowSlots&   rows     [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sgid [[simdgroup_index_in_threadgroup]]
) {
    const uint h = tgid.x, b = tgid.y;
    if (h >= p.nh || b >= p.M || p.hd != 256u) return;
    const uint hd = 256u, rdim = p.rotary_dim, half_r = rdim >> 1;
    const uint q_tot = p.nh * 512u, kv_dim = p.nkv * 256u, qkv_stride = q_tot + 2u * kv_dim;
    const uint kv_group = p.nh / p.nkv, kv_h = h / kv_group;
    const uint cur_pos = rows.pos[b];
    const ulong slot_base = ulong(rows.slot[b]) * ulong(p.pad);
    threadgroup half q_tg[256], k_tg[256];
    threadgroup float sg_qss[4], sg_kss[4];

    device const half* row = QKV + ulong(b) * qkv_stride;
    device const half* qs = row + h * 512u;
    device const half* ks = row + q_tot + kv_h * 256u;
    device const half* vs = row + q_tot + kv_dim + kv_h * 256u;
    const float qa = float(qs[tid]), qb = float(qs[tid + 128u]);
    const float ka = float(ks[tid]), kb = float(ks[tid + 128u]);
    const float qss = simd_sum(qa * qa + qb * qb);
    const float kss = simd_sum(ka * ka + kb * kb);
    if (lane == 0u) { sg_qss[sgid] = qss; sg_kss[sgid] = kss; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float q_ir = rsqrt(((sg_qss[0] + sg_qss[1]) + (sg_qss[2] + sg_qss[3])) / 256.0f + p.eps);
    const float k_ir = rsqrt(((sg_kss[0] + sg_kss[1]) + (sg_kss[2] + sg_kss[3])) / 256.0f + p.eps);
    q_tg[tid]        = half(qa * q_ir * float(q_norm[tid]));
    q_tg[tid + 128u] = half(qb * q_ir * float(q_norm[tid + 128u]));
    k_tg[tid]        = half(ka * k_ir * float(k_norm[tid]));
    k_tg[tid + 128u] = half(kb * k_ir * float(k_norm[tid + 128u]));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < half_r) {
        const float freq = float(cur_pos) * pow(p.theta, -float(tid * 2u) / float(rdim));
        float c, s = sincos(freq, c);
        const float q0 = float(q_tg[tid]), q1 = float(q_tg[tid + half_r]);
        q_tg[tid] = half(q0 * c - q1 * s); q_tg[tid + half_r] = half(q0 * s + q1 * c);
        const float k0 = float(k_tg[tid]), k1 = float(k_tg[tid + half_r]);
        k_tg[tid] = half(k0 * c - k1 * s); k_tg[tid + half_r] = half(k0 * s + k1 * c);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device half* qr_out = q_rot + (ulong(b) * p.nh + ulong(h)) * hd;
    qr_out[tid] = q_tg[tid]; qr_out[tid + 128u] = q_tg[tid + 128u];
    if ((h % kv_group) == 0u && cur_pos < p.max_seq) {
        const ulong dst_o = slot_base + (ulong(cur_pos) * ulong(p.nkv) + ulong(kv_h)) * hd;
        K_cache[dst_o + tid]        = k_tg[tid];
        K_cache[dst_o + tid + 128u] = k_tg[tid + 128u];
        V_cache[dst_o + tid]        = vs[tid];
        V_cache[dst_o + tid + 128u] = vs[tid + 128u];
    }
}

// 3b. Paired per-slot Split-KV stage1 for 2 causal rows per slot (row 2p at pos, row
//     2p+1 at pos+1, same KV slice). Chunk = ceil((pos[2p+1]+1)/nsplits) and per-row
//     causal bound t < pos[r]+1 exactly match the B=1 M=2 verify kernel
//     qwen35_split_kv_stage1_mh2 per row -> bit-identical partials per row.
kernel void qwen35_split_kv_stage1_pair_slot_mh(
    device const half*      q_rot    [[buffer(0)]],
    device const half*      K_cache  [[buffer(1)]],
    device const half*      V_cache  [[buffer(2)]],
    device float*           part     [[buffer(3)]],
    constant Q35AttnParams& p        [[buffer(4)]],
    constant uint&          nsplits  [[buffer(5)]],
    constant Q35RowSlots&   rows     [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sgid [[simdgroup_index_in_threadgroup]]
) {
    const uint kv_h = tgid.x, split_id = tgid.y, b = tgid.z;
    const uint kv_group = p.nh / p.nkv;
    if (kv_h >= p.nkv || b >= p.M || p.hd != 256u || kv_group != 6u || split_id >= nsplits) return;
    const uint h = kv_h * 6u + sgid;
    // Per-row chunk = ceil((pos+1)/nsplits) exactly matching the B=1 M=1 base decode
    // kernel qwen35_split_kv_stage1_mh1 for this row's position (bit-identical partials
    // and reduction order per row, independent of the pair's second position).
    const uint seqm = (p.max_seq > 0u) ? min(rows.pos[b] + 1u, p.max_seq) : 0u;
    const uint chunk = (seqm + nsplits - 1u) / nsplits;
    const uint t_start = split_id * chunk;
    const uint t_end = min(seqm, t_start + chunk);
    device float* out_p = part + ((ulong(b) * p.nh + ulong(h)) * ulong(nsplits) + ulong(split_id)) * 260u;
    if (t_start >= t_end) {
        device float4* op4 = reinterpret_cast<device float4*>(out_p);
        op4[lane] = 0.0f;
        op4[32u + lane] = 0.0f;
        if (lane == 0u) { out_p[256u] = -INFINITY; out_p[257u] = 0.0f; }
        return;
    }
    const uint kv_dim = p.nkv * 256u;
    const float scale_log2e = p.scale * 1.4426950408889634f;
    device const half4* qr4 = reinterpret_cast<device const half4*>(q_rot + (ulong(b) * p.nh + ulong(h)) * 256u);
    const float4 q0 = float4(qr4[lane]) * scale_log2e;
    const float4 q1 = float4(qr4[32u + lane]) * scale_log2e;
    const ulong slot_base = ulong(rows.slot[b]) * ulong(p.pad);
    device const half* kb = K_cache + slot_base + ulong(kv_h) * 256u;
    device const half* vb = V_cache + slot_base + ulong(kv_h) * 256u;
    float4 a0 = 0.0f, a1 = 0.0f;
    float mi = -INFINITY, li = 0.0f;
    for (uint t = t_start; t < t_end; ++t) {
        device const half4* k4 = reinterpret_cast<device const half4*>(kb + ulong(t) * kv_dim);
        device const half4* v4 = reinterpret_cast<device const half4*>(vb + ulong(t) * kv_dim);
        const float4 k0 = float4(k4[lane]), k1 = float4(k4[32u + lane]);
        const float4 v0 = float4(v4[lane]), v1 = float4(v4[32u + lane]);
        const float score = simd_sum(dot(q0, k0) + dot(q1, k1));
        const float mn = max(mi, score);
        const float al = (li == 0.0f) ? 0.0f : exp2(mi - mn);
        const float pv = exp2(score - mn);
        li = li * al + pv; mi = mn;
        a0 = a0 * al + pv * v0;
        a1 = a1 * al + pv * v1;
    }
    device float4* op4 = reinterpret_cast<device float4*>(out_p);
    op4[lane] = a0;
    op4[32u + lane] = a1;
    if (lane == 0u) { out_p[256u] = mi; out_p[257u] = li; }
}

// 3c. W7: batched paired causal conv1d + SiLU with per-pair rollback snapshot. Rows r
//     are processed sequentially; rows 2p (pos p) and 2p+1 share pool slot slots[2p].
//     After row 2p the updated state is also written to alt[p] so a rejected draft can
//     roll back by swapping slot pointers (state values bit-identical to the B=1 M=2
//     conv snapshot path with s_out = {alt, cur}).
kernel void gdn_conv_silu_batched8_q35(
    device const half*  qkv       [[buffer(0)]], // [M, conv_dim]
    device const float* conv_w    [[buffer(1)]],
    device half*        conv_pool [[buffer(2)]],
    device half*        out       [[buffer(3)]],
    constant uint4&     p0        [[buffer(4)]], // {M, C, paired, 0}
    constant uint4&     p1        [[buffer(5)]], // slots[0..3]
    constant uint4&     p2        [[buffer(6)]], // slots[4..7]
    constant uint4&     p3        [[buffer(7)]], // alt[0..3]
    uint                c         [[thread_position_in_grid]]
) {
    const uint M = p0.x, C = p0.y, paired = p0.z;
    if (c >= C) return;
    const uint slots[8] = {p1.x, p1.y, p1.z, p1.w, p2.x, p2.y, p2.z, p2.w};
    const uint alts[4] = {p3.x, p3.y, p3.z, p3.w};
    const ulong slot_stride = 3ul * ulong(C);
    const float w0 = conv_w[ulong(c) * 4u + 0u];
    const float w1 = conv_w[ulong(c) * 4u + 1u];
    const float w2 = conv_w[ulong(c) * 4u + 2u];
    const float w3 = conv_w[ulong(c) * 4u + 3u];
    for (uint r = 0u; r < M; ++r) {
        const ulong so_off = ulong(slots[r]) * slot_stride;
        device half* ci = conv_pool + so_off;
        const float s0 = float(ci[0u * C + c]);
        const float s1 = float(ci[1u * C + c]);
        const float s2 = float(ci[2u * C + c]);
        const float x = float(qkv[ulong(r) * C + c]);
        const float y = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        out[ulong(r) * C + c] = half(y / (1.0f + exp(-y)));
        ci[0u * C + c] = half(s1);
        ci[1u * C + c] = half(s2);
        ci[2u * C + c] = half(x);
        if (paired != 0u && (r & 1u) == 0u) {
            device half* ca = conv_pool + ulong(alts[r >> 1]) * slot_stride;
            ca[0u * C + c] = half(s1);
            ca[1u * C + c] = half(s2);
            ca[2u * C + c] = half(x);
        }
    }
}

// 3d. W9-5: batched paired causal conv1d + SiLU for up to 16 rows (npairs <= 8).
struct Q35ConvPair16 { uint slots[16]; uint alts[8]; };
kernel void gdn_conv_silu_batched16_q35(
    device const half*       qkv       [[buffer(0)]], // [M, conv_dim]
    device const float*      conv_w    [[buffer(1)]],
    device half*             conv_pool [[buffer(2)]],
    device half*             out       [[buffer(3)]],
    constant uint4&          p0        [[buffer(4)]], // {M, C, paired, 0}
    constant Q35ConvPair16&  meta      [[buffer(5)]],
    uint                     c         [[thread_position_in_grid]]
) {
    const uint M = p0.x, C = p0.y, paired = p0.z;
    if (c >= C) return;
    const ulong slot_stride = 3ul * ulong(C);
    const float w0 = conv_w[ulong(c) * 4u + 0u];
    const float w1 = conv_w[ulong(c) * 4u + 1u];
    const float w2 = conv_w[ulong(c) * 4u + 2u];
    const float w3 = conv_w[ulong(c) * 4u + 3u];
    for (uint r = 0u; r < M; ++r) {
        const ulong so_off = ulong(meta.slots[r]) * slot_stride;
        device half* ci = conv_pool + so_off;
        const float s0 = float(ci[0u * C + c]);
        const float s1 = float(ci[1u * C + c]);
        const float s2 = float(ci[2u * C + c]);
        const float x = float(qkv[ulong(r) * C + c]);
        const float y = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        out[ulong(r) * C + c] = half(y / (1.0f + exp(-y)));
        ci[0u * C + c] = half(s1);
        ci[1u * C + c] = half(s2);
        ci[2u * C + c] = half(x);
        if (paired != 0u && (r & 1u) == 0u) {
            device half* ca = conv_pool + ulong(meta.alts[r >> 1]) * slot_stride;
            ca[0u * C + c] = half(s1);
            ca[1u * C + c] = half(s2);
            ca[2u * C + c] = half(x);
        }
    }
}


// =============================================================================
// AsyncReasoning: Zero-Copy Virtual-KV Attention (On-the-Fly Key RoPE) &
//                 GDN Affine State Composition (Metal 3.1)
// =============================================================================
struct VirtualKVSegment {
    uint phys_start;
    uint len;
    uint virtual_pos_offset;
    uint pad;
};

struct VirtualKVViewDesc {
    uint num_segs;
    uint total_len;
    uint query_vpos_base;
    uint write_phys_base;
    VirtualKVSegment segs[128];
};

struct Q35VirtualAttnParams {
    uint  M, nh, nkv, hd;
    uint  rotary_dim, pool_cap, is_multi_worker, nsplits;
    float eps, theta, scale, pad2;
};

inline float4 vkv_precompute_inv_freq(uint lane, float theta, uint rdim) {
    if (lane >= 16u) return float4(0.0f);
    const uint rbase = (lane & 7u) * 4u;
    return float4(
        pow(theta, -float((rbase + 0u) * 2u) / float(rdim)),
        pow(theta, -float((rbase + 1u) * 2u) / float(rdim)),
        pow(theta, -float((rbase + 2u) * 2u) / float(rdim)),
        pow(theta, -float((rbase + 3u) * 2u) / float(rdim))
    );
}

// On-the-fly partial RoPE (rotary_dim=64) using precomputed (cc, ss) for lane < 16.
// simd_shuffle_xor executes unconditionally across all 32 lanes (zero divergence).
inline float4 vkv_rope_k0_cs(float4 k0, uint lane, float4 cc, float4 ss) {
    const float4 kp = float4(
        simd_shuffle_xor(k0.x, 8u),
        simd_shuffle_xor(k0.y, 8u),
        simd_shuffle_xor(k0.z, 8u),
        simd_shuffle_xor(k0.w, 8u)
    );
    if (lane < 16u) {
        const float4 kr = (lane < 8u) ? (k0 * cc - kp * ss) : (kp * ss + k0 * cc);
        return float4(half4(kr));
    }
    return k0;
}

inline void vkv_sincos_vec(float4 ang, thread float4& cc, thread float4& ss) {
    float c0, c1, c2, c3;
    const float s0 = sincos(ang.x, c0);
    const float s1 = sincos(ang.y, c1);
    const float s2 = sincos(ang.z, c2);
    const float s3 = sincos(ang.w, c3);
    cc = float4(c0, c1, c2, c3);
    ss = float4(s0, s1, s2, s3);
}

inline void vkv_rot_step(thread float4& cc, thread float4& ss, float4 dc, float4 ds) {
    const float4 nc = cc * dc - ss * ds;
    const float4 ns = ss * dc + cc * ds;
    cc = nc; ss = ns;
}

// VKV-1: Q RMSNorm + partial RoPE(q_vpos) -> q_rot; K RMSNorm (UNROTATED) -> K_pool[w_phys];
//        V -> V_pool[w_phys]. grid = (nh, M, 1), tg = (128, 1, 1).
kernel void qwen35_vkv_prep(
    device const half*              QKV    [[buffer(0)]],
    device half*                    K_pool [[buffer(1)]],
    device half*                    V_pool [[buffer(2)]],
    device half*                    q_rot  [[buffer(3)]],
    device const half*              q_norm [[buffer(4)]],
    device const half*              k_norm [[buffer(5)]],
    device const VirtualKVViewDesc* views  [[buffer(6)]],
    constant Q35VirtualAttnParams&  p      [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]]
) {
    const uint h = tgid.x, m = tgid.y;
    if (h >= p.nh || m >= p.M || p.hd != 256u) return;
    const uint hd = 256u, rdim = p.rotary_dim, half_r = rdim >> 1;
    const uint q_tot = p.nh * 512u, kv_dim = p.nkv * 256u, qkv_stride = q_tot + 2u * kv_dim;
    const uint kv_group = p.nh / p.nkv, kv_h = h / kv_group;
    const bool is_k_leader = ((h % kv_group) == 0u);
    const uint vi = (p.is_multi_worker == 2u) ? (m >> 1) : ((p.is_multi_worker != 0u) ? m : 0u);
    const uint sub = (p.is_multi_worker == 2u) ? (m & 1u) : ((p.is_multi_worker != 0u) ? 0u : m);
    const uint q_vpos = views[vi].query_vpos_base + sub;
    const uint w_base = views[vi].write_phys_base;
    const uint w_phys = (w_base == 0xFFFFFFFFu) ? 0xFFFFFFFFu : (w_base + sub);

    threadgroup half q_tg[256];
    threadgroup float sg_qss[4], sg_kss[4];

    device const half* row = QKV + ulong(m) * qkv_stride;
    device const half* qs = row + h * 512u;
    const float qa = float(qs[tid]), qb = float(qs[tid + 128u]);
    const float qss = simd_sum(qa * qa + qb * qb);
    if (lane == 0u) sg_qss[sgid] = qss;
    if (is_k_leader && w_phys < p.pool_cap) {
        device const half* ks = row + q_tot + kv_h * 256u;
        device const half* vs = row + q_tot + kv_dim + kv_h * 256u;
        const float ka = float(ks[tid]), kb = float(ks[tid + 128u]);
        const float kss = simd_sum(ka * ka + kb * kb);
        if (lane == 0u) sg_kss[sgid] = kss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float k_ir = rsqrt(((sg_kss[0] + sg_kss[1]) + (sg_kss[2] + sg_kss[3])) / 256.0f + p.eps);
        const ulong dst_o = (ulong(w_phys) * ulong(p.nkv) + ulong(kv_h)) * hd;
        K_pool[dst_o + tid]        = half(ka * k_ir * float(k_norm[tid]));
        K_pool[dst_o + tid + 128u] = half(kb * k_ir * float(k_norm[tid + 128u]));
        V_pool[dst_o + tid]        = vs[tid];
        V_pool[dst_o + tid + 128u] = vs[tid + 128u];
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float q_ir = rsqrt(((sg_qss[0] + sg_qss[1]) + (sg_qss[2] + sg_qss[3])) / 256.0f + p.eps);
    q_tg[tid]        = half(qa * q_ir * float(q_norm[tid]));
    q_tg[tid + 128u] = half(qb * q_ir * float(q_norm[tid + 128u]));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < half_r) {
        const float freq = float(q_vpos) * pow(p.theta, -float(tid * 2u) / float(rdim));
        float c, s = sincos(freq, c);
        const float q0 = float(q_tg[tid]), q1 = float(q_tg[tid + half_r]);
        q_tg[tid] = half(q0 * c - q1 * s); q_tg[tid + half_r] = half(q0 * s + q1 * c);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device half* qr_out = q_rot + (ulong(m) * p.nh + ulong(h)) * hd;
    qr_out[tid] = q_tg[tid]; qr_out[tid + 128u] = q_tg[tid + 128u];
}

// VKV-2: Unified Virtual-KV online-softmax attention over segmented physical pool.
//        Applies partial RoPE at virtual_pos on the fly for K. Supports M>=1 & B=2 workers.
//        grid = (nh, M, 1), tg = (128, 1, 1).
kernel void qwen35_vkv_attn(
    device const half*              q_rot  [[buffer(0)]],
    device const half*              K_pool [[buffer(1)]],
    device const half*              V_pool [[buffer(2)]],
    device const half*              QKV    [[buffer(3)]],
    device half*                    O      [[buffer(4)]],
    device const VirtualKVViewDesc* views  [[buffer(5)]],
    constant Q35VirtualAttnParams&  p      [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]]
) {
    const uint h = tgid.x, m = tgid.y;
    if (h >= p.nh || m >= p.M || p.hd != 256u || p.rotary_dim != 64u) return;
    const uint hd = 256u, kv_dim = p.nkv * 256u;
    const uint q_tot = p.nh * 512u, qkv_stride = q_tot + 2u * kv_dim;
    const uint kv_h = h / (p.nh / p.nkv);
    const uint vi = (p.is_multi_worker == 2u) ? (m >> 1) : ((p.is_multi_worker != 0u) ? m : 0u);
    const uint sub = (p.is_multi_worker == 2u) ? (m & 1u) : ((p.is_multi_worker != 0u) ? 0u : m);
    const uint q_vpos = views[vi].query_vpos_base + sub;
    const uint nsegs = views[vi].num_segs;
    const float scale_log2e = p.scale * 1.4426950408889634f;
    const float4 inv_f = vkv_precompute_inv_freq(lane, p.theta, p.rotary_dim);
    float4 dc4 = 1.0f, ds4 = 0.0f;
    if (lane < 16u) vkv_sincos_vec(4.0f * inv_f, dc4, ds4);

    device const half4* qr4 = reinterpret_cast<device const half4*>(q_rot + (ulong(m) * p.nh + ulong(h)) * hd);
    const float4 q0 = float4(qr4[lane]) * scale_log2e;
    const float4 q1 = float4(qr4[32u + lane]) * scale_log2e;
    device const half* kb_ptr = K_pool + ulong(kv_h) * hd;
    device const half* vb_ptr = V_pool + ulong(kv_h) * hd;

    float4 a0 = 0.0f, a1 = 0.0f; float m_i = -INFINITY, l_i = 0.0f;
    uint self_phys = 0xFFFFFFFFu;
    for (uint s = 0u; s < nsegs; ++s) {
        const VirtualKVSegment seg = views[vi].segs[s];
        if (seg.len == 0u) continue;
        if (seg.virtual_pos_offset > q_vpos) break;
        const uint valid_len = min(seg.len, q_vpos - seg.virtual_pos_offset + 1u);
        const bool has_self = (seg.virtual_pos_offset + valid_len - 1u == q_vpos);
        const uint prev_len = has_self ? (valid_len - 1u) : valid_len;
        if (has_self) self_phys = seg.phys_start + prev_len;
        const uint first = (sgid - (seg.virtual_pos_offset & 3u)) & 3u;
        float4 cc = 1.0f, ss = 0.0f;
        uint step_cnt = 0u;
        for (uint loc = first; loc < prev_len; loc += 4u) {
            const uint phys_t = seg.phys_start + loc;
            const uint virt_t = seg.virtual_pos_offset + loc;
            if (lane < 16u) {
                vkv_sincos_vec(float(virt_t) * inv_f, cc, ss);
            }
            ++step_cnt;
            device const half4* k4 = reinterpret_cast<device const half4*>(kb_ptr + ulong(phys_t) * kv_dim);
            device const half4* v4 = reinterpret_cast<device const half4*>(vb_ptr + ulong(phys_t) * kv_dim);
            const float4 k0 = vkv_rope_k0_cs(float4(k4[lane]), lane, cc, ss);
            const float4 k1 = float4(k4[32u + lane]);
            const float score = simd_sum(dot(q0, k0) + dot(q1, k1));
            const float mn = max(m_i, score);
            const float al = (l_i == 0.0f) ? 0.0f : exp2(m_i - mn);
            const float pv = exp2(score - mn);
            l_i = l_i * al + pv; m_i = mn;
            a0 = a0 * al + pv * float4(v4[lane]);
            a1 = a1 * al + pv * float4(v4[32u + lane]);
        }
    }
    if (sgid == 0u && self_phys != 0xFFFFFFFFu) {
        device const half4* k4 = reinterpret_cast<device const half4*>(kb_ptr + ulong(self_phys) * kv_dim);
        device const half4* v4 = reinterpret_cast<device const half4*>(vb_ptr + ulong(self_phys) * kv_dim);
        float4 cc = 1.0f, ss = 0.0f;
        if (lane < 16u) vkv_sincos_vec(float(q_vpos) * inv_f, cc, ss);
        const float4 k0 = vkv_rope_k0_cs(float4(k4[lane]), lane, cc, ss);
        const float4 k1 = float4(k4[32u + lane]);
        const float score = simd_sum(dot(q0, k0) + dot(q1, k1));
        const float mn = max(m_i, score);
        const float al = (l_i == 0.0f) ? 0.0f : exp2(m_i - mn);
        const float pv = exp2(score - mn);
        l_i = l_i * al + pv; m_i = mn;
        a0 = a0 * al + pv * float4(v4[lane]);
        a1 = a1 * al + pv * float4(v4[32u + lane]);
    }
    threadgroup float sg_m[4], sg_l[4], sg_acc[4 * 256];
    if (lane == 0u) { sg_m[sgid] = m_i; sg_l[sgid] = l_i; }
    threadgroup float4* s4 = reinterpret_cast<threadgroup float4*>(sg_acc);
    s4[sgid * 64u + lane] = a0; s4[sgid * 64u + 32u + lane] = a1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        const float gm = max(max(sg_m[0], sg_m[1]), max(sg_m[2], sg_m[3]));
        const float w0 = (sg_l[0] > 0.0f) ? exp2(sg_m[0] - gm) : 0.0f;
        const float w1 = (sg_l[1] > 0.0f) ? exp2(sg_m[1] - gm) : 0.0f;
        const float w2 = (sg_l[2] > 0.0f) ? exp2(sg_m[2] - gm) : 0.0f;
        const float w3 = (sg_l[3] > 0.0f) ? exp2(sg_m[3] - gm) : 0.0f;
        const float gl = w0 * sg_l[0] + w1 * sg_l[1] + w2 * sg_l[2] + w3 * sg_l[3];
        const float il = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        const float4 o0 = (w0*s4[lane]     + w1*s4[64u+lane]     + w2*s4[128u+lane]     + w3*s4[192u+lane]) * il;
        const float4 o1 = (w0*s4[32u+lane] + w1*s4[96u+lane]     + w2*s4[160u+lane]     + w3*s4[224u+lane]) * il;
        device const half4* gs4 = reinterpret_cast<device const half4*>(QKV + ulong(m) * qkv_stride + ulong(h) * 512u + 256u);
        device half4* oh = reinterpret_cast<device half4*>(O + (ulong(m) * p.nh + ulong(h)) * hd);
        oh[lane]       = half4(o0 / (1.0f + exp(-float4(gs4[lane]))));
        oh[32u + lane] = half4(o1 / (1.0f + exp(-float4(gs4[32u + lane]))));
    }
}

// VKV-3: Head-group Split-KV Flash-Decoding over VirtualKVViewDesc segments (M<=4, total_len>=256).
//        grid = (nkv, nsplits, M), tg = (kv_group * 32, 1, 1) -> works for 4B (128T) and 27B (192T).
//        Writes [M, nh, nsplits, 260] partials consumed directly by qwen35_split_kv_reduce_s32.
kernel void qwen35_vkv_split_stage1(
    device const half*              q_rot  [[buffer(0)]],
    device const half*              K_pool [[buffer(1)]],
    device const half*              V_pool [[buffer(2)]],
    device float*                   part   [[buffer(3)]],
    device const VirtualKVViewDesc* views  [[buffer(4)]],
    constant Q35VirtualAttnParams&  p      [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]]
) {
    const uint kv_h = tgid.x, split_id = tgid.y, m = tgid.z;
    const uint kv_group = (p.nkv > 0u) ? (p.nh / p.nkv) : 0u;
    if (kv_h >= p.nkv || sgid >= kv_group || m >= p.M || p.hd != 256u || split_id >= p.nsplits) return;
    const uint h = kv_h * kv_group + sgid;
    device float* out_p = part + ((ulong(m) * p.nh + ulong(h)) * ulong(p.nsplits) + ulong(split_id)) * 260u;
    if (p.rotary_dim != 64u) {
        if (lane == 0u) { out_p[256u] = -INFINITY; out_p[257u] = 0.0f; }
        return;
    }
    const uint vi = (p.is_multi_worker == 2u) ? (m >> 1) : ((p.is_multi_worker != 0u) ? m : 0u);
    const uint sub = (p.is_multi_worker == 2u) ? (m & 1u) : ((p.is_multi_worker != 0u) ? 0u : m);
    const uint q_vpos = views[vi].query_vpos_base + sub;
    const uint seq_len = min(views[vi].total_len, q_vpos + 1u);
    const uint chunk = (seq_len + p.nsplits - 1u) / p.nsplits;
    const uint t_start = split_id * chunk;
    const uint t_end = min(seq_len, t_start + chunk);
    if (t_start >= t_end) {
        if (lane == 0u) { out_p[256u] = -INFINITY; out_p[257u] = 0.0f; }
        return;
    }
    const uint kv_dim = p.nkv * 256u;
    const float scale_log2e = p.scale * 1.4426950408889634f;
    const float4 inv_f = vkv_precompute_inv_freq(lane, p.theta, p.rotary_dim);
    float4 dc1 = 1.0f, ds1 = 0.0f;
    if (lane < 16u) vkv_sincos_vec(inv_f, dc1, ds1);
    device const half4* qr4 = reinterpret_cast<device const half4*>(q_rot + (ulong(m) * p.nh + ulong(h)) * 256u);
    const float4 q0 = float4(qr4[lane]) * scale_log2e;
    const float4 q1 = float4(qr4[32u + lane]) * scale_log2e;
    device const half* kb = K_pool + ulong(kv_h) * 256u;
    device const half* vb = V_pool + ulong(kv_h) * 256u;

    float4 a0 = 0.0f, a1 = 0.0f; float mi = -INFINITY, li = 0.0f;
    const uint nsegs = views[vi].num_segs;
    for (uint s = 0u; s < nsegs; ++s) {
        const VirtualKVSegment seg = views[vi].segs[s];
        if (seg.len == 0u) continue;
        const uint seg_start = seg.virtual_pos_offset;
        const uint seg_end = seg_start + seg.len;
        if (seg_end <= t_start) continue;
        if (seg_start >= t_end) break;
        const uint lo = (t_start > seg_start) ? (t_start - seg_start) : 0u;
        const uint hi = min(seg.len, t_end - seg_start);
        float4 cc = 1.0f, ss = 0.0f;
        uint step_cnt = 0u;
        for (uint loc = lo; loc < hi; ++loc) {
            const uint phys_t = seg.phys_start + loc;
            const uint virt_t = seg_start + loc;
            if (lane < 16u) {
                vkv_sincos_vec(float(virt_t) * inv_f, cc, ss);
            }
            ++step_cnt;
            device const half4* k4 = reinterpret_cast<device const half4*>(kb + ulong(phys_t) * kv_dim);
            device const half4* v4 = reinterpret_cast<device const half4*>(vb + ulong(phys_t) * kv_dim);
            const float4 k0 = vkv_rope_k0_cs(float4(k4[lane]), lane, cc, ss);
            const float4 k1 = float4(k4[32u + lane]);
            const float score = simd_sum(dot(q0, k0) + dot(q1, k1));
            const float mn = max(mi, score);
            const float al = (li == 0.0f) ? 0.0f : exp2(mi - mn);
            const float pv = exp2(score - mn);
            li = li * al + pv; mi = mn;
            a0 = a0 * al + pv * float4(v4[lane]);
            a1 = a1 * al + pv * float4(v4[32u + lane]);
        }
    }
    device float4* op4 = reinterpret_cast<device float4*>(out_p);
    op4[lane] = a0; op4[32u + lane] = a1;
    if (lane == 0u) { out_p[256u] = mi; out_p[257u] = li; }
}

// VKV-4: Query-tiled (BQ=8) TG-shared Virtual-KV attention for M > 4 (e.g. ModeChk M=61).
//        Loads & RoPE-rotates 8 K/V rows ONCE into 8 KB TG memory shared across 8 warps/queries.
//        grid = (nh, (M + 7) / 8, 1), tg = (256, 1, 1).
kernel void qwen35_vkv_attn_qtile(
    device const half*              q_rot  [[buffer(0)]],
    device const half*              K_pool [[buffer(1)]],
    device const half*              V_pool [[buffer(2)]],
    device const half*              QKV    [[buffer(3)]],
    device half*                    O      [[buffer(4)]],
    device const VirtualKVViewDesc* views  [[buffer(5)]],
    constant Q35VirtualAttnParams&  p      [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]]
) {
    const uint h = tgid.x, m_base = tgid.y * 8u, m = m_base + sgid;
    if (h >= p.nh || p.hd != 256u || p.rotary_dim != 64u || m_base >= p.M) return;
    const bool valid_m = (m < p.M);
    const uint kv_dim = p.nkv * 256u, q_tot = p.nh * 512u, qkv_stride = q_tot + 2u * kv_dim;
    const uint kv_h = h / (p.nh / p.nkv);
    const uint q_vpos_base = views[0].query_vpos_base;
    const uint q_vpos = q_vpos_base + m;
    const uint q_max = q_vpos_base + min(p.M - 1u, m_base + 7u);
    const uint nsegs = views[0].num_segs;
    const float scale_log2e = p.scale * 1.4426950408889634f;
    const float4 inv_f = vkv_precompute_inv_freq(lane, p.theta, p.rotary_dim);
    float4 dc8 = 1.0f, ds8 = 0.0f;
    if (lane < 16u) vkv_sincos_vec(8.0f * inv_f, dc8, ds8);

    float4 q0 = 0.0f, q1 = 0.0f;
    if (valid_m) {
        device const half4* qr4 = reinterpret_cast<device const half4*>(q_rot + (ulong(m) * p.nh + ulong(h)) * 256u);
        q0 = float4(qr4[lane]) * scale_log2e;
        q1 = float4(qr4[32u + lane]) * scale_log2e;
    }
    device const half* kb = K_pool + ulong(kv_h) * 256u;
    device const half* vb = V_pool + ulong(kv_h) * 256u;
    threadgroup half4 K4[8u * 64u], V4[8u * 64u]; // 8 KB + 8 KB = 16 KB TG

    float4 a0 = 0.0f, a1 = 0.0f; float m_i = -INFINITY, l_i = 0.0f;
    for (uint s = 0u; s < nsegs; ++s) {
        const VirtualKVSegment seg = views[0].segs[s];
        if (seg.len == 0u) continue;
        if (seg.virtual_pos_offset > q_max) break;
        const uint seg_v0 = seg.virtual_pos_offset;
        const uint valid_seg = min(seg.len, q_max - seg_v0 + 1u);
        float4 cc = 1.0f, ss = 0.0f;
        uint tile_idx = 0u;
        for (uint loc0 = 0u; loc0 < valid_seg; loc0 += 8u) {
            const uint tlen = min(8u, valid_seg - loc0);
            if (lane < 16u) {
                vkv_sincos_vec(float(seg_v0 + loc0 + sgid) * inv_f, cc, ss);
            }
            ++tile_idx;
            if (sgid < tlen) {
                const uint phys_t = seg.phys_start + loc0 + sgid;
                device const half4* k4 = reinterpret_cast<device const half4*>(kb + ulong(phys_t) * kv_dim);
                device const half4* v4 = reinterpret_cast<device const half4*>(vb + ulong(phys_t) * kv_dim);
                K4[sgid * 64u + lane]       = half4(vkv_rope_k0_cs(float4(k4[lane]), lane, cc, ss));
                K4[sgid * 64u + 32u + lane] = k4[32u + lane];
                V4[sgid * 64u + lane]       = v4[lane];
                V4[sgid * 64u + 32u + lane] = v4[32u + lane];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (valid_m && seg_v0 + loc0 <= q_vpos) {
                const uint lim = min(tlen, q_vpos - (seg_v0 + loc0) + 1u);
                for (uint j = 0u; j < lim; ++j) {
                    const float score = simd_sum(dot(q0, float4(K4[j * 64u + lane])) +
                                                 dot(q1, float4(K4[j * 64u + 32u + lane])));
                    const float mn = max(m_i, score);
                    const float al = (l_i == 0.0f) ? 0.0f : exp2(m_i - mn);
                    const float pv = exp2(score - mn);
                    l_i = l_i * al + pv; m_i = mn;
                    a0 = a0 * al + pv * float4(V4[j * 64u + lane]);
                    a1 = a1 * al + pv * float4(V4[j * 64u + 32u + lane]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (valid_m) {
        const float il = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        device const half4* gs4 = reinterpret_cast<device const half4*>(QKV + ulong(m) * qkv_stride + ulong(h) * 512u + 256u);
        device half4* oh = reinterpret_cast<device half4*>(O + (ulong(m) * p.nh + ulong(h)) * 256u);
        oh[lane]       = half4((a0 * il) / (1.0f + exp(-float4(gs4[lane]))));
        oh[32u + lane] = half4((a1 * il) / (1.0f + exp(-float4(gs4[32u + lane]))));
    }
}

// GDN-AFF-1: Initialize per-block GDN affine summary (A_hat = I, B_hat = 0).
//            grid = (nv, 128, 1), tg = (128, 1, 1).
kernel void gdn_affine_init_q35(
    device float*  A_hat [[buffer(0)]],
    device float*  B_hat [[buffer(1)]],
    constant uint& nv    [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint hv = tgid.x, r = tgid.y, c = tid;
    if (hv >= nv || r >= 128u || c >= 128u) return;
    const ulong idx = (ulong(hv) * 128ul + ulong(r)) * 128ul + ulong(c);
    A_hat[idx] = (r == c) ? 1.0f : 0.0f;
    B_hat[idx] = 0.0f;
}

// GDN-AFF-2: Accumulate M tokens' rank-1 GDN updates into (A_hat, B_hat) in place.
//            Exact 8-lane/row register-resident match to gdn_recurrent_norm_q35.
//            grid = (nv * 2, 1, 1), tg = (256, 1, 1).
kernel void gdn_affine_accum_q35(
    device const half*     qkv_conv [[buffer(0)]],
    device const half*     a_buf    [[buffer(1)]],
    device const half*     b_buf    [[buffer(2)]],
    device const float*    A_log    [[buffer(3)]],
    device const float*    dt_bias  [[buffer(4)]],
    device float*          A_hat    [[buffer(5)]],
    device float*          B_hat    [[buffer(6)]],
    constant Q35GdnParams& p        [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint hv = tgid >> 1, is_B = tgid & 1u;
    if (hv >= p.nv || p.dk != 128u || p.dv != 128u || p.M == 0u) return;
    const uint kd = p.nk * 128u, vd = p.nv * 128u, conv_dim = 2u * kd + vd;
    const uint hk = hv / (p.nv / p.nk);
    const float inv_s = rsqrt(128.0f);
    const float rms_eps = 1e-6f * (inv_s * inv_s);
    const float A_exp = exp(A_log[hv]);
    const float dt_b = dt_bias[hv];
    const ulong hv_off4 = ulong(hv) * 128ul * 32ul;
    device float4* mat4 = reinterpret_cast<device float4*>(is_B ? B_hat : A_hat) + hv_off4;
    threadgroup float k_tg[128];
    threadgroup float4* k_tg4 = reinterpret_cast<threadgroup float4*>(k_tg);
    const uint grp = lane >> 3, gl = lane & 7u;
    float4 S0[4], S1[4], S2[4], S3[4];
    #pragma clang loop unroll(full)
    for (uint it = 0u; it < 4u; ++it) {
        const uint r = ((it * 8u) + sgid) * 4u + grp;
        device const float4* sr = mat4 + ulong(r) * 32u;
        S0[it] = sr[gl]; S1[it] = sr[8u + gl]; S2[it] = sr[16u + gl]; S3[it] = sr[24u + gl];
    }
    for (uint m = 0u; m < p.M; ++m) {
        device const half* row = qkv_conv + ulong(m) * conv_dim;
        if (sgid == 0u) {
            device const half4* h = reinterpret_cast<device const half4*>(row + kd + hk * 128u);
            const float4 k0 = float4(h[gl]), k1 = float4(h[8u + gl]);
            const float4 k2 = float4(h[16u + gl]), k3 = float4(h[24u + gl]);
            float ss = dot(k0, k0) + dot(k1, k1) + dot(k2, k2) + dot(k3, k3);
            ss += simd_shuffle_xor(ss, 4u); ss += simd_shuffle_xor(ss, 2u); ss += simd_shuffle_xor(ss, 1u);
            const float s = inv_s * rsqrt(ss / 128.0f + rms_eps);
            if (grp == 0u) {
                k_tg4[gl] = k0 * s; k_tg4[8u + gl] = k1 * s;
                k_tg4[16u + gl] = k2 * s; k_tg4[24u + gl] = k3 * s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float4 k0s = k_tg4[gl], k1s = k_tg4[8u + gl];
        const float4 k2s = k_tg4[16u + gl], k3s = k_tg4[24u + gl];
        const float ax = float(a_buf[ulong(m) * p.nv + hv]) + dt_b;
        const float sp = (ax > 20.0f) ? ax : log(1.0f + exp(ax));
        const float g = exp(-A_exp * sp);
        const float beta = 1.0f / (1.0f + exp(-float(b_buf[ulong(m) * p.nv + hv])));
        device const half* v_row = row + 2u * kd + hv * 128u;
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < 4u; ++it) {
            const uint r = ((it * 8u) + sgid) * 4u + grp;
            float4 s0 = S0[it] * g, s1 = S1[it] * g, s2 = S2[it] * g, s3 = S3[it] * g;
            float kv_mem = dot(s0, k0s) + dot(s1, k1s) + dot(s2, k2s) + dot(s3, k3s);
            kv_mem += simd_shuffle_xor(kv_mem, 4u); kv_mem += simd_shuffle_xor(kv_mem, 2u); kv_mem += simd_shuffle_xor(kv_mem, 1u);
            const float target_v = is_B ? float(v_row[r]) : 0.0f;
            const float delta = (target_v - kv_mem) * beta;
            S0[it] = fma(k0s, delta, s0); S1[it] = fma(k1s, delta, s1);
            S2[it] = fma(k2s, delta, s2); S3[it] = fma(k3s, delta, s3);
        }
        if (m + 1u < p.M) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for (uint it = 0u; it < 4u; ++it) {
        const uint r = ((it * 8u) + sgid) * 4u + grp;
        device float4* sr = mat4 + ulong(r) * 32u;
        sr[gl] = S0[it]; sr[8u + gl] = S1[it]; sr[16u + gl] = S2[it]; sr[24u + gl] = S3[it];
    }
}

// GDN-AFF-3: Compose GDN state S_pool[s_out] = S_pool[s_in] @ A_hat + B_hat (FP32 exact).
//            4 dv-rows per warp sharing A4 loads in L1 -> 4x less A_hat L2 traffic.
//            grid = (nv, 4, 1), tg = (256, 1, 1).
kernel void gdn_affine_apply_q35(
    device float*       S_pool [[buffer(0)]],
    device const float* A_hat  [[buffer(1)]],
    device const float* B_hat  [[buffer(2)]],
    constant uint4&     ap     [[buffer(3)]], // .x=nv, .y=s_in, .z=s_out
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint hv = tgid.x, r_base = tgid.y * 32u + sgid * 4u;
    const uint nv = ap.x, s_in = ap.y, s_out = ap.z;
    if (hv >= nv || r_base >= 128u) return;
    const ulong slot_st4 = ulong(nv) * 128ul * 32ul;
    const ulong hv_off4  = ulong(hv) * 128ul * 32ul;
    device float4* pool4 = reinterpret_cast<device float4*>(S_pool);
    device const float4* A4 = reinterpret_cast<device const float4*>(A_hat) + hv_off4;
    device const float4* B4 = reinterpret_cast<device const float4*>(B_hat) + hv_off4;
    device const float4* sin4[4];
    float4 acc[4];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        const ulong ro = ulong(r_base + j) * 32ul;
        sin4[j] = pool4 + ulong(s_in) * slot_st4 + hv_off4 + ro;
        acc[j] = B4[ro + lane];
    }
    for (uint k4 = 0u; k4 < 32u; ++k4) {
        const uint kb = k4 * 4u;
        const float4 a0 = A4[ulong(kb + 0u) * 32ul + lane];
        const float4 a1 = A4[ulong(kb + 1u) * 32ul + lane];
        const float4 a2 = A4[ulong(kb + 2u) * 32ul + lane];
        const float4 a3 = A4[ulong(kb + 3u) * 32ul + lane];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            const float4 sv = sin4[j][k4];
            acc[j] = fma(sv.x, a0, acc[j]);
            acc[j] = fma(sv.y, a1, acc[j]);
            acc[j] = fma(sv.z, a2, acc[j]);
            acc[j] = fma(sv.w, a3, acc[j]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        pool4[ulong(s_out) * slot_st4 + hv_off4 + ulong(r_base + j) * 32ul + lane] = acc[j];
    }
}

// LM-SUB-1: Bit-exact 2bit_g128 lm_head evaluation for a small subset of token IDs (e.g. ModeChk yes/no).
//           grid = (n_ids, 1, 1), tg = (32, 1, 1). Matches lm_head_gemv_2bit_g128_q35 bit-for-bit.
kernel void lm_head_subset_q35(
    device const half*  x      [[buffer(0)]],
    device const uint4* W_q2   [[buffer(1)]],
    device const half*  scales [[buffer(2)]],
    device const uint*  ids    [[buffer(3)]],
    device float*       out    [[buffer(4)]],
    constant uint3&     vpn    [[buffer(5)]], // .x=V, .y=D, .z=n_ids
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tgid >= vpn.z) return;
    const uint v = ids[tgid];
    if (v >= vpn.x) { if (lane == 0u) out[tgid] = -1e30f; return; }
    const uint num_g = vpn.y >> 7;
    device const half4* x4 = reinterpret_cast<device const half4*>(x);
    device const uint4* w4 = W_q2 + ulong(v) * (num_g * 2u);
    device const half*  sr = scales + ulong(v) * num_g;
    float acc = 0.0f;
    for (uint g = lane; g < num_g; g += 32u) {
        const uint4 r0 = w4[g * 2u + 0u], r1 = w4[g * 2u + 1u];
        device const half4* xp = x4 + g * 32u;
        half4 h0 = 0.0h, h1 = 0.0h, sx = 0.0h;
        #pragma clang loop unroll(full)
        for (uint hi = 0u; hi < 2u; ++hi) {
            const uint4 rr = (hi == 0u) ? r0 : r1;
            device const half4* xh = xp + hi * 16u;
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 4u; ++c) {
                const uint u = rr[c];
                const half4 x0=xh[c*4+0], x1=xh[c*4+1], x2=xh[c*4+2], x3=xh[c*4+3];
                h0 = fma(half4(as_type<uchar4>((u >> 0) & 0x03030303u)), x0, h0);
                h1 = fma(half4(as_type<uchar4>((u >> 2) & 0x03030303u)), x1, h1);
                h0 = fma(half4(as_type<uchar4>((u >> 4) & 0x03030303u)), x2, h0);
                h1 = fma(half4(as_type<uchar4>((u >> 6) & 0x03030303u)), x3, h1);
                sx += (x0 + x1) + (x2 + x3);
            }
        }
        const half4 d = gemv_g128_logits_delta(h0, h1, sx);
        acc += gemv_g128_logits_term(d, float(sr[g]));
    }
    const float sum = simd_sum(acc);
    if (lane == 0u) out[tgid] = sum;
}

// LM-SUB-2: Bit-exact Base-243 lm_head evaluation for a small subset of token IDs.
//           grid = (n_ids, 1, 1), tg = (32, 1, 1). Matches lm_head_b243_logits_q35 bit-for-bit.
kernel void lm_head_subset_b243_q35(
    device const half*   x      [[buffer(0)]],
    device const uint2*  WA     [[buffer(1)]],
    device const ushort* WB     [[buffer(2)]],
    device const half*   scales [[buffer(3)]],
    device const uint*   ids    [[buffer(4)]],
    device float*        out    [[buffer(5)]],
    constant uint3&      vpn    [[buffer(6)]], // .x=V, .y=D, .z=n_ids
    device const uint4*  lut    [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tgid >= vpn.z) return;
    const uint v = ids[tgid];
    if (v >= vpn.x) { if (lane == 0u) out[tgid] = -1e30f; return; }
    const uint ng = vpn.y >> 7;
    device const half4* x4 = reinterpret_cast<device const half4*>(x);
    device const uint2* rowA = WA + ulong(v) * (ng * 3u);
    device const ushort* rowB = WB + ulong(v) * ng;
    device const half* sr = scales + ulong(v) * ng;
    float acc = 0.0f;
    for (uint g = lane; g < ng; g += 32u) {
        const uint2 q0 = rowA[g * 3u + 0u], q1 = rowA[g * 3u + 1u], q2 = rowA[g * 3u + 2u];
        const uint words[6] = { q0.x, q0.y, q1.x, q1.y, q2.x, q2.y };
        const uint tail = uint(rowB[g]);
        const uint xbase = g * 32u;
        half4 h0 = 0.0h, h1 = 0.0h, sx = 0.0h;
        uint ch = 0u;
        #pragma clang loop unroll(full)
        for (uint wi = 0u; wi < 6u; ++wi) {
            const uchar4 b = as_type<uchar4>(words[wi]);
            half4 w0, w1, w2, w3, w4;
            b243_word4(lut[b.x], lut[b.y], lut[b.z], lut[b.w], w0, w1, w2, w3, w4);
            const half4 wv[5] = { w0, w1, w2, w3, w4 };
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < 5u; ++t) {
                const half4 xv = x4[xbase + ch];
                if ((ch & 1u) == 0u) h0 = fma(wv[t], xv, h0); else h1 = fma(wv[t], xv, h1);
                ++ch;
            }
        }
        {
            const uint4 L0 = lut[tail & 0xffu], L1 = lut[(tail >> 8) & 0xffu];
            const half4 lo0 = as_type<half4>(uint2(L0.x, L0.y));
            const half  hi0 = as_type<half>(ushort(L0.z & 0xffffu));
            const half4 lo1 = as_type<half4>(uint2(L1.x, L1.y));
            h0 = fma(lo0, x4[xbase + 30u], h0);
            h1 = fma(half4(hi0, lo1.x, lo1.y, lo1.z), x4[xbase + 31u], h1);
        }
        #pragma clang loop unroll(full)
        for (uint hi = 0u; hi < 2u; ++hi) {
            device const half4* xh = x4 + xbase + hi * 16u;
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 4u; ++c) {
                sx += (xh[c * 4u + 0u] + xh[c * 4u + 1u]) + (xh[c * 4u + 2u] + xh[c * 4u + 3u]);
            }
        }
        acc += gemv_g128_logits_term(gemv_g128_logits_delta(h0, h1, sx), float(sr[g]));
    }
    const float sum = simd_sum(acc);
    if (lane == 0u) out[tgid] = sum;
}

// GDN-AFF-4: Fused (optional) S_in @ A_hat + B_hat -> optional pend_M k/v/a/b replay (no Q/out)
//            -> 1 live token full GDN step with RMSNormGated -> optional S_out store -> optional record.
//            Exact 8-lane/row geometry matching gdn_recurrent_norm_q35 & gdn_affine_apply_q35.
//            grid = (nv, 1, 1), tg = (256, 1, 1).
struct GdnAffRecParams {
    uint  nk, nv, s_in, s_out;
    uint  has_affine, pend_M, skip_store, rec_idx;
    float eps, pad0, pad1, pad2;
};

kernel void gdn_affine_apply_rec_q35(
    device const half*       qkv_conv  [[buffer(0)]],
    device const half*       z_buf     [[buffer(1)]],
    device const half*       a_buf     [[buffer(2)]],
    device const half*       b_buf     [[buffer(3)]],
    device const float*      A_log     [[buffer(4)]],
    device const float*      dt_bias   [[buffer(5)]],
    device const half*       norm_w    [[buffer(6)]],
    device float*            S_pool    [[buffer(7)]],
    device half*             out       [[buffer(8)]],
    device const float*      A_hat     [[buffer(9)]],
    device const float*      B_hat     [[buffer(10)]],
    device half*             pend_conv [[buffer(11)]],
    device half*             pend_a    [[buffer(12)]],
    device half*             pend_b    [[buffer(13)]],
    constant GdnAffRecParams& p        [[buffer(14)]],
    uint hv   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (hv >= p.nv) return;
    const uint kd = p.nk * 128u, vd = p.nv * 128u, conv_dim = 2u * kd + vd;
    const uint h_per_k = p.nv / p.nk, hk = hv / h_per_k;
    const float inv_s = rsqrt(128.0f), rms_eps = 1e-6f * (inv_s * inv_s);
    const float A_exp = exp(A_log[hv]), dt_b = dt_bias[hv];
    const ulong slot_st4 = ulong(p.nv) * 128ul * 32ul, hv_off4 = ulong(hv) * 128ul * 32ul;
    device float4* pool4 = reinterpret_cast<device float4*>(S_pool);
    device const float4* Si = pool4 + ulong(p.s_in) * slot_st4 + hv_off4;
    const uint grp = lane >> 3, gl = lane & 7u;
    float4 S0[4], S1[4], S2[4], S3[4];
    if (p.has_affine != 0u) {
        device const float4* A4 = reinterpret_cast<device const float4*>(A_hat) + hv_off4;
        device const float4* B4 = reinterpret_cast<device const float4*>(B_hat) + hv_off4;
        device const float4* sin4_ptrs[4];
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < 4u; ++it) {
            const uint r = ((it * 8u) + sgid) * 4u + grp;
            const ulong br = ulong(r) * 32ul;
            S0[it] = B4[br + gl]; S1[it] = B4[br + 8u + gl];
            S2[it] = B4[br + 16u + gl]; S3[it] = B4[br + 24u + gl];
            sin4_ptrs[it] = Si + br;
        }
        for (uint k4 = 0u; k4 < 32u; ++k4) {
            const float4 sv0 = sin4_ptrs[0][k4], sv1 = sin4_ptrs[1][k4];
            const float4 sv2 = sin4_ptrs[2][k4], sv3 = sin4_ptrs[3][k4];
            const uint kb = k4 * 4u;
            #pragma clang loop unroll(full)
            for (uint sub = 0u; sub < 4u; ++sub) {
                device const float4* ak = A4 + ulong(kb + sub) * 32ul;
                const float4 a0 = ak[gl], a1 = ak[8u + gl], a2 = ak[16u + gl], a3 = ak[24u + gl];
                const float s0 = sv0[sub], s1 = sv1[sub], s2 = sv2[sub], s3 = sv3[sub];
                S0[0] = fma(s0, a0, S0[0]); S1[0] = fma(s0, a1, S1[0]); S2[0] = fma(s0, a2, S2[0]); S3[0] = fma(s0, a3, S3[0]);
                S0[1] = fma(s1, a0, S0[1]); S1[1] = fma(s1, a1, S1[1]); S2[1] = fma(s1, a2, S2[1]); S3[1] = fma(s1, a3, S3[1]);
                S0[2] = fma(s2, a0, S0[2]); S1[2] = fma(s2, a1, S1[2]); S2[2] = fma(s2, a2, S2[2]); S3[2] = fma(s2, a3, S3[2]);
                S0[3] = fma(s3, a0, S0[3]); S1[3] = fma(s3, a1, S1[3]); S2[3] = fma(s3, a2, S2[3]); S3[3] = fma(s3, a3, S3[3]);
            }
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < 4u; ++it) {
            const uint r = ((it * 8u) + sgid) * 4u + grp;
            device const float4* sr = Si + ulong(r) * 32ul;
            S0[it] = sr[gl]; S1[it] = sr[8u + gl]; S2[it] = sr[16u + gl]; S3[it] = sr[24u + gl];
        }
    }
    threadgroup float qk_tg[256], y_tg[128], sg_ss[8];
    threadgroup float4* qk_tg4 = reinterpret_cast<threadgroup float4*>(qk_tg);
    // Optional replay of pending Writer tokens (k/v/a/b update only; skips Q/y/out).
    for (uint m = 0u; m < p.pend_M; ++m) {
        device const half* row = pend_conv + ulong(m) * conv_dim;
        if (sgid == 0u) {
            device const half4* h = reinterpret_cast<device const half4*>(row + kd + hk * 128u);
            const float4 k0 = float4(h[gl]), k1 = float4(h[8u + gl]), k2 = float4(h[16u + gl]), k3 = float4(h[24u + gl]);
            float ss = dot(k0, k0) + dot(k1, k1) + dot(k2, k2) + dot(k3, k3);
            ss += simd_shuffle_xor(ss, 4u); ss += simd_shuffle_xor(ss, 2u); ss += simd_shuffle_xor(ss, 1u);
            const float s = inv_s * rsqrt(ss / 128.0f + rms_eps);
            if (grp == 0u) { qk_tg4[32u + gl] = k0 * s; qk_tg4[40u + gl] = k1 * s; qk_tg4[48u + gl] = k2 * s; qk_tg4[56u + gl] = k3 * s; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float4 k0s = qk_tg4[32u + gl], k1s = qk_tg4[40u + gl], k2s = qk_tg4[48u + gl], k3s = qk_tg4[56u + gl];
        const float ax = float(pend_a[ulong(m) * p.nv + hv]) + dt_b;
        const float g = exp(-A_exp * ((ax > 20.0f) ? ax : log(1.0f + exp(ax))));
        const float beta = 1.0f / (1.0f + exp(-float(pend_b[ulong(m) * p.nv + hv])));
        device const half* v_row = row + 2u * kd + hv * 128u;
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < 4u; ++it) {
            const uint r = ((it * 8u) + sgid) * 4u + grp;
            float4 s0 = S0[it] * g, s1 = S1[it] * g, s2 = S2[it] * g, s3 = S3[it] * g;
            float kv_mem = dot(s0, k0s) + dot(s1, k1s) + dot(s2, k2s) + dot(s3, k3s);
            kv_mem += simd_shuffle_xor(kv_mem, 4u); kv_mem += simd_shuffle_xor(kv_mem, 2u); kv_mem += simd_shuffle_xor(kv_mem, 1u);
            const float delta = (float(v_row[r]) - kv_mem) * beta;
            S0[it] = fma(k0s, delta, s0); S1[it] = fma(k1s, delta, s1);
            S2[it] = fma(k2s, delta, s2); S3[it] = fma(k3s, delta, s3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Live token: exact Q/K norm + state update + y + RMSNormGated -> out.
    if (sgid < 2u) {
        const bool isk = (sgid == 1u);
        device const half4* h = reinterpret_cast<device const half4*>(qkv_conv + (isk ? kd : 0u) + hk * 128u);
        const float4 q0 = float4(h[gl]), q1 = float4(h[8u + gl]), q2 = float4(h[16u + gl]), q3 = float4(h[24u + gl]);
        float ss = dot(q0, q0) + dot(q1, q1) + dot(q2, q2) + dot(q3, q3);
        ss += simd_shuffle_xor(ss, 4u); ss += simd_shuffle_xor(ss, 2u); ss += simd_shuffle_xor(ss, 1u);
        const float s = isk ? (inv_s * rsqrt(ss / 128.0f + rms_eps)) : ((inv_s * inv_s) * rsqrt(ss / 128.0f + rms_eps));
        if (grp == 0u) {
            threadgroup float4* dst = qk_tg4 + (isk ? 32u : 0u);
            dst[gl] = q0 * s; dst[8u + gl] = q1 * s; dst[16u + gl] = q2 * s; dst[24u + gl] = q3 * s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float4 q0s = qk_tg4[gl], q1s = qk_tg4[8u + gl], q2s = qk_tg4[16u + gl], q3s = qk_tg4[24u + gl];
    const float4 k0s = qk_tg4[32u + gl], k1s = qk_tg4[40u + gl], k2s = qk_tg4[48u + gl], k3s = qk_tg4[56u + gl];
    const float ax = float(a_buf[hv]) + dt_b;
    const float g = exp(-A_exp * ((ax > 20.0f) ? ax : log(1.0f + exp(ax))));
    const float beta = 1.0f / (1.0f + exp(-float(b_buf[hv])));
    device const half* v_row = qkv_conv + 2u * kd + hv * 128u;
    float my_y_ss = 0.0f;
    #pragma clang loop unroll(full)
    for (uint it = 0u; it < 4u; ++it) {
        const uint r = ((it * 8u) + sgid) * 4u + grp;
        float4 s0 = S0[it] * g, s1 = S1[it] * g, s2 = S2[it] * g, s3 = S3[it] * g;
        float kv_mem = dot(s0, k0s) + dot(s1, k1s) + dot(s2, k2s) + dot(s3, k3s);
        kv_mem += simd_shuffle_xor(kv_mem, 4u); kv_mem += simd_shuffle_xor(kv_mem, 2u); kv_mem += simd_shuffle_xor(kv_mem, 1u);
        const float delta = (float(v_row[r]) - kv_mem) * beta;
        s0 = fma(k0s, delta, s0); s1 = fma(k1s, delta, s1); s2 = fma(k2s, delta, s2); s3 = fma(k3s, delta, s3);
        S0[it] = s0; S1[it] = s1; S2[it] = s2; S3[it] = s3;
        float yr = dot(s0, q0s) + dot(s1, q1s) + dot(s2, q2s) + dot(s3, q3s);
        yr += simd_shuffle_xor(yr, 4u); yr += simd_shuffle_xor(yr, 2u); yr += simd_shuffle_xor(yr, 1u);
        if (gl == 0u) { y_tg[r] = yr; my_y_ss += yr * yr; }
    }
    if (p.skip_store == 0u) {
        device float4* So = pool4 + ulong(p.s_out) * slot_st4 + hv_off4;
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < 4u; ++it) {
            const uint r = ((it * 8u) + sgid) * 4u + grp;
            device float4* so_r = So + ulong(r) * 32u;
            so_r[gl] = S0[it]; so_r[8u + gl] = S1[it]; so_r[16u + gl] = S2[it]; so_r[24u + gl] = S3[it];
        }
    }
    my_y_ss += simd_shuffle_xor(my_y_ss, 8u); my_y_ss += simd_shuffle_xor(my_y_ss, 16u);
    if (lane == 0u) sg_ss[sgid] = my_y_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128u) {
        const float y_ir = rsqrt((((sg_ss[0] + sg_ss[4]) + (sg_ss[1] + sg_ss[5])) +
                                  ((sg_ss[2] + sg_ss[6]) + (sg_ss[3] + sg_ss[7]))) / 128.0f + p.eps);
        const float zv = float(z_buf[hv * 128u + tid]);
        out[hv * 128u + tid] = half((y_tg[tid] * y_ir * float(norm_w[tid])) * (zv / (1.0f + exp(-zv))));
    }
    if (p.rec_idx < 32u && tid < 128u) {
        device half* pdst = pend_conv + ulong(p.rec_idx) * conv_dim;
        pdst[2u * kd + hv * 128u + tid] = v_row[tid];
        if ((hv % h_per_k) == 0u) pdst[kd + hk * 128u + tid] = qkv_conv[kd + hk * 128u + tid];
        if (tid == 0u) {
            pend_a[ulong(p.rec_idx) * p.nv + hv] = a_buf[hv];
            pend_b[ulong(p.rec_idx) * p.nv + hv] = b_buf[hv];
        }
    }
}

// GDN-AFF-6: Fused affine apply + pending replay + 2 live tokens (DualB2 MTP Writer rows 2,3).
//            Reads A_hat/B_hat and replays pend_M ONCE for both tokens; skips S_out store.
struct GdnAffRecM2Params {
    uint  nk, nv, s_in, has_affine;
    uint  pend_M, rec_base, pend_cap, pad0;
    float eps, p0, p1, p2;
};

kernel void gdn_affine_apply_rec_m2_q35(
    device const half*         qkv_conv  [[buffer(0)]],
    device const half*         z_buf     [[buffer(1)]],
    device const half*         a_buf     [[buffer(2)]],
    device const half*         b_buf     [[buffer(3)]],
    device const float*        A_log     [[buffer(4)]],
    device const float*        dt_bias   [[buffer(5)]],
    device const half*         norm_w    [[buffer(6)]],
    device float*              S_pool    [[buffer(7)]],
    device half*               out       [[buffer(8)]],
    device const float*        A_hat     [[buffer(9)]],
    device const float*        B_hat     [[buffer(10)]],
    device half*               pend_conv [[buffer(11)]],
    device half*               pend_a    [[buffer(12)]],
    device half*               pend_b    [[buffer(13)]],
    constant GdnAffRecM2Params& p        [[buffer(14)]],
    uint hv   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (hv >= p.nv) return;
    const uint kd = p.nk * 128u, vd = p.nv * 128u, conv_dim = 2u * kd + vd;
    const uint h_per_k = p.nv / p.nk, hk = hv / h_per_k;
    const float inv_s = rsqrt(128.0f), rms_eps = 1e-6f * (inv_s * inv_s);
    const float A_exp = exp(A_log[hv]), dt_b = dt_bias[hv];
    const ulong slot_st4 = ulong(p.nv) * 128ul * 32ul, hv_off4 = ulong(hv) * 128ul * 32ul;
    device float4* pool4 = reinterpret_cast<device float4*>(S_pool);
    device const float4* Si = pool4 + ulong(p.s_in) * slot_st4 + hv_off4;
    const uint grp = lane >> 3, gl = lane & 7u;
    float4 S0[4], S1[4], S2[4], S3[4];
    if (p.has_affine != 0u) {
        device const float4* A4 = reinterpret_cast<device const float4*>(A_hat) + hv_off4;
        device const float4* B4 = reinterpret_cast<device const float4*>(B_hat) + hv_off4;
        device const float4* sin4_ptrs[4];
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < 4u; ++it) {
            const uint r = ((it * 8u) + sgid) * 4u + grp;
            const ulong br = ulong(r) * 32ul;
            S0[it] = B4[br + gl]; S1[it] = B4[br + 8u + gl];
            S2[it] = B4[br + 16u + gl]; S3[it] = B4[br + 24u + gl];
            sin4_ptrs[it] = Si + br;
        }
        for (uint k4 = 0u; k4 < 32u; ++k4) {
            const float4 sv0 = sin4_ptrs[0][k4], sv1 = sin4_ptrs[1][k4];
            const float4 sv2 = sin4_ptrs[2][k4], sv3 = sin4_ptrs[3][k4];
            const uint kb = k4 * 4u;
            #pragma clang loop unroll(full)
            for (uint sub = 0u; sub < 4u; ++sub) {
                device const float4* ak = A4 + ulong(kb + sub) * 32ul;
                const float4 a0 = ak[gl], a1 = ak[8u + gl], a2 = ak[16u + gl], a3 = ak[24u + gl];
                const float s0 = sv0[sub], s1 = sv1[sub], s2 = sv2[sub], s3 = sv3[sub];
                S0[0] = fma(s0, a0, S0[0]); S1[0] = fma(s0, a1, S1[0]); S2[0] = fma(s0, a2, S2[0]); S3[0] = fma(s0, a3, S3[0]);
                S0[1] = fma(s1, a0, S0[1]); S1[1] = fma(s1, a1, S1[1]); S2[1] = fma(s1, a2, S2[1]); S3[1] = fma(s1, a3, S3[1]);
                S0[2] = fma(s2, a0, S0[2]); S1[2] = fma(s2, a1, S1[2]); S2[2] = fma(s2, a2, S2[2]); S3[2] = fma(s2, a3, S3[2]);
                S0[3] = fma(s3, a0, S0[3]); S1[3] = fma(s3, a1, S1[3]); S2[3] = fma(s3, a2, S2[3]); S3[3] = fma(s3, a3, S3[3]);
            }
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < 4u; ++it) {
            const uint r = ((it * 8u) + sgid) * 4u + grp;
            device const float4* sr = Si + ulong(r) * 32ul;
            S0[it] = sr[gl]; S1[it] = sr[8u + gl]; S2[it] = sr[16u + gl]; S3[it] = sr[24u + gl];
        }
    }
    threadgroup float qk_tg[256], y_tg[128], sg_ss[8];
    threadgroup float4* qk_tg4 = reinterpret_cast<threadgroup float4*>(qk_tg);
    for (uint m = 0u; m < p.pend_M; ++m) {
        device const half* row = pend_conv + ulong(m) * conv_dim;
        if (sgid == 0u) {
            device const half4* h = reinterpret_cast<device const half4*>(row + kd + hk * 128u);
            const float4 k0 = float4(h[gl]), k1 = float4(h[8u + gl]), k2 = float4(h[16u + gl]), k3 = float4(h[24u + gl]);
            float ss = dot(k0, k0) + dot(k1, k1) + dot(k2, k2) + dot(k3, k3);
            ss += simd_shuffle_xor(ss, 4u); ss += simd_shuffle_xor(ss, 2u); ss += simd_shuffle_xor(ss, 1u);
            const float s = inv_s * rsqrt(ss / 128.0f + rms_eps);
            if (grp == 0u) { qk_tg4[32u + gl] = k0 * s; qk_tg4[40u + gl] = k1 * s; qk_tg4[48u + gl] = k2 * s; qk_tg4[56u + gl] = k3 * s; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float4 k0s = qk_tg4[32u + gl], k1s = qk_tg4[40u + gl], k2s = qk_tg4[48u + gl], k3s = qk_tg4[56u + gl];
        const float ax = float(pend_a[ulong(m) * p.nv + hv]) + dt_b;
        const float g = exp(-A_exp * ((ax > 20.0f) ? ax : log(1.0f + exp(ax))));
        const float beta = 1.0f / (1.0f + exp(-float(pend_b[ulong(m) * p.nv + hv])));
        device const half* v_row = row + 2u * kd + hv * 128u;
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < 4u; ++it) {
            const uint r = ((it * 8u) + sgid) * 4u + grp;
            float4 s0 = S0[it] * g, s1 = S1[it] * g, s2 = S2[it] * g, s3 = S3[it] * g;
            float kv_mem = dot(s0, k0s) + dot(s1, k1s) + dot(s2, k2s) + dot(s3, k3s);
            kv_mem += simd_shuffle_xor(kv_mem, 4u); kv_mem += simd_shuffle_xor(kv_mem, 2u); kv_mem += simd_shuffle_xor(kv_mem, 1u);
            const float delta = (float(v_row[r]) - kv_mem) * beta;
            S0[it] = fma(k0s, delta, s0); S1[it] = fma(k1s, delta, s1);
            S2[it] = fma(k2s, delta, s2); S3[it] = fma(k3s, delta, s3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint lm = 0u; lm < 2u; ++lm) {
        device const half* row = qkv_conv + ulong(lm) * conv_dim;
        if (sgid < 2u) {
            const bool isk = (sgid == 1u);
            device const half4* h = reinterpret_cast<device const half4*>(row + (isk ? kd : 0u) + hk * 128u);
            const float4 q0 = float4(h[gl]), q1 = float4(h[8u + gl]), q2 = float4(h[16u + gl]), q3 = float4(h[24u + gl]);
            float ss = dot(q0, q0) + dot(q1, q1) + dot(q2, q2) + dot(q3, q3);
            ss += simd_shuffle_xor(ss, 4u); ss += simd_shuffle_xor(ss, 2u); ss += simd_shuffle_xor(ss, 1u);
            const float s = isk ? (inv_s * rsqrt(ss / 128.0f + rms_eps)) : ((inv_s * inv_s) * rsqrt(ss / 128.0f + rms_eps));
            if (grp == 0u) {
                threadgroup float4* dst = qk_tg4 + (isk ? 32u : 0u);
                dst[gl] = q0 * s; dst[8u + gl] = q1 * s; dst[16u + gl] = q2 * s; dst[24u + gl] = q3 * s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float4 q0s = qk_tg4[gl], q1s = qk_tg4[8u + gl], q2s = qk_tg4[16u + gl], q3s = qk_tg4[24u + gl];
        const float4 k0s = qk_tg4[32u + gl], k1s = qk_tg4[40u + gl], k2s = qk_tg4[48u + gl], k3s = qk_tg4[56u + gl];
        const float ax = float(a_buf[ulong(lm) * p.nv + hv]) + dt_b;
        const float g = exp(-A_exp * ((ax > 20.0f) ? ax : log(1.0f + exp(ax))));
        const float beta = 1.0f / (1.0f + exp(-float(b_buf[ulong(lm) * p.nv + hv])));
        device const half* v_row = row + 2u * kd + hv * 128u;
        float my_y_ss = 0.0f;
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < 4u; ++it) {
            const uint r = ((it * 8u) + sgid) * 4u + grp;
            float4 s0 = S0[it] * g, s1 = S1[it] * g, s2 = S2[it] * g, s3 = S3[it] * g;
            float kv_mem = dot(s0, k0s) + dot(s1, k1s) + dot(s2, k2s) + dot(s3, k3s);
            kv_mem += simd_shuffle_xor(kv_mem, 4u); kv_mem += simd_shuffle_xor(kv_mem, 2u); kv_mem += simd_shuffle_xor(kv_mem, 1u);
            const float delta = (float(v_row[r]) - kv_mem) * beta;
            s0 = fma(k0s, delta, s0); s1 = fma(k1s, delta, s1); s2 = fma(k2s, delta, s2); s3 = fma(k3s, delta, s3);
            S0[it] = s0; S1[it] = s1; S2[it] = s2; S3[it] = s3;
            float yr = dot(s0, q0s) + dot(s1, q1s) + dot(s2, q2s) + dot(s3, q3s);
            yr += simd_shuffle_xor(yr, 4u); yr += simd_shuffle_xor(yr, 2u); yr += simd_shuffle_xor(yr, 1u);
            if (gl == 0u) { y_tg[r] = yr; my_y_ss += yr * yr; }
        }
        my_y_ss += simd_shuffle_xor(my_y_ss, 8u); my_y_ss += simd_shuffle_xor(my_y_ss, 16u);
        if (lane == 0u) sg_ss[sgid] = my_y_ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 128u) {
            const float y_ir = rsqrt((((sg_ss[0] + sg_ss[4]) + (sg_ss[1] + sg_ss[5])) +
                                      ((sg_ss[2] + sg_ss[6]) + (sg_ss[3] + sg_ss[7]))) / 128.0f + p.eps);
            const float zv = float(z_buf[ulong(lm) * vd + hv * 128u + tid]);
            out[ulong(lm) * vd + hv * 128u + tid] = half((y_tg[tid] * y_ir * float(norm_w[tid])) * (zv / (1.0f + exp(-zv))));
        }
        const uint ridx = p.rec_base + lm;
        if (ridx < p.pend_cap && tid < 128u) {
            device half* pdst = pend_conv + ulong(ridx) * conv_dim;
            pdst[2u * kd + hv * 128u + tid] = v_row[tid];
            if ((hv % h_per_k) == 0u) pdst[kd + hk * 128u + tid] = row[kd + hk * 128u + tid];
            if (tid == 0u) {
                pend_a[ulong(ridx) * p.nv + hv] = a_buf[ulong(lm) * p.nv + hv];
                pend_b[ulong(ridx) * p.nv + hv] = b_buf[ulong(lm) * p.nv + hv];
            }
        }
        if (lm == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// GDN-AFF-5: Record M (<=4) rows of (k, v, a, b) into lazy affine pending ring buffer after MTP verify.
//            grid = (nv, M, 1), tg = (128, 1, 1).
kernel void gdn_aff_record_mv_q35(
    device const half* qkv_conv  [[buffer(0)]],
    device const half* a_buf     [[buffer(1)]],
    device const half* b_buf     [[buffer(2)]],
    device half*       pend_conv [[buffer(3)]],
    device half*       pend_a    [[buffer(4)]],
    device half*       pend_b    [[buffer(5)]],
    constant uint4&    rp        [[buffer(6)]], // .x=nk, .y=nv, .z=rec_base, .w=pend_cap
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    const uint hv = tgid.x, m = tgid.y;
    const uint nk = rp.x, nv = rp.y, dst_row = rp.z + m;
    if (hv >= nv || tid >= 128u || dst_row >= rp.w) return;
    const uint kd = nk * 128u, vd = nv * 128u, conv_dim = 2u * kd + vd;
    const uint h_per_k = nv / nk, hk = hv / h_per_k;
    device const half* src = qkv_conv + ulong(m) * conv_dim;
    device half* dst = pend_conv + ulong(dst_row) * conv_dim;
    dst[2u * kd + hv * 128u + tid] = src[2u * kd + hv * 128u + tid];
    if ((hv % h_per_k) == 0u) dst[kd + hk * 128u + tid] = src[kd + hk * 128u + tid];
    if (tid == 0u) {
        pend_a[ulong(dst_row) * nv + hv] = a_buf[ulong(m) * nv + hv];
        pend_b[ulong(dst_row) * nv + hv] = b_buf[ulong(m) * nv + hv];
    }
}
