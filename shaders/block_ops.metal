#include <metal_stdlib>
using namespace metal;

// -----------------------------------------------------------------------------
// Parameter structures (16-byte aligned POD) for TernaryTransformerBlock ops
// -----------------------------------------------------------------------------
struct BlockOpParams {
    uint  M;
    uint  D;
    float eps;
    uint  pad;
};

struct RopeParams {
    uint  M;
    uint  n_heads;
    uint  n_kv_heads;
    uint  head_dim;
    uint  pos_offset;
    float theta;
    uint  pad0;
    uint  pad1;
};

struct AttnParams {
    uint  M;
    uint  n_heads;
    uint  n_kv_heads;
    uint  head_dim;
    uint  pos_offset;
    uint  max_seq;
    float scale;
    uint  pad;
};

struct FfnParams {
    uint M;
    uint D_ff;
    uint act_mode; // 0 = SwiGLU, 1 = ReLU2
    uint pad;
};

// -----------------------------------------------------------------------------
// 1. rmsnorm_f16
//    grid = (M, 1, 1) threadgroups, tg = (128, 1, 1) threads
// -----------------------------------------------------------------------------
kernel void rmsnorm_f16(
    device const half*      X    [[buffer(0)]],
    device const half*      W    [[buffer(1)]],
    device half*            Y    [[buffer(2)]],
    constant BlockOpParams& p    [[buffer(3)]],
    uint                    tgid [[threadgroup_position_in_grid]],
    uint                    tid  [[thread_index_in_threadgroup]],
    uint                    lane [[thread_index_in_simdgroup]],
    uint                    sgid [[simdgroup_index_in_threadgroup]]
) {
    uint m = tgid;
    if (m >= p.M || p.D == 0u) return;

    ulong row_off = ulong(m) * ulong(p.D);
    device const half* x_row = X + row_off;
    device half*       y_row = Y + row_off;

    float sum_sq = 0.0f;
    bool vec4_ok = ((p.D & 3u) == 0u);
    if (vec4_ok) {
        uint D4 = p.D >> 2;
        device const half4* x4 = reinterpret_cast<device const half4*>(x_row);
        for (uint i = tid; i < D4; i += 128u) {
            float4 v = float4(x4[i]);
            sum_sq += dot(v, v);
        }
    } else {
        for (uint d = tid; d < p.D; d += 128u) {
            float v = float(x_row[d]);
            sum_sq += v * v;
        }
    }

    threadgroup float sg_sum[4];
    float sg_s = simd_sum(sum_sq);
    if (lane == 0u) sg_sum[sgid] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        float total = (lane < 4u) ? sg_sum[lane] : 0.0f;
        total = simd_sum(total);
        if (lane == 0u) {
            float denom = total / float(p.D) + p.eps;
            sg_sum[0] = (denom > 0.0f) ? rsqrt(denom) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sum[0];

    if (vec4_ok) {
        uint D4 = p.D >> 2;
        device const half4* x4 = reinterpret_cast<device const half4*>(x_row);
        device const half4* w4 = reinterpret_cast<device const half4*>(W);
        device half4*       y4 = reinterpret_cast<device half4*>(y_row);
        for (uint i = tid; i < D4; i += 128u) {
            float4 v = float4(x4[i]) * inv_rms * float4(w4[i]);
            y4[i] = half4(v);
        }
    } else {
        for (uint d = tid; d < p.D; d += 128u) {
            y_row[d] = half(float(x_row[d]) * inv_rms * float(W[d]));
        }
    }
}

// Group-128 activation sums for NOSX multi-row GEMV: GS[m*ng + g] = sum of X[m, g*128..+127].
kernel void gs_g128_f16(
    device const half*      X  [[buffer(0)]],
    device float*           GS [[buffer(1)]],
    constant BlockOpParams& p  [[buffer(2)]],
    uint2                   tg [[threadgroup_position_in_grid]],
    uint                    lane [[thread_index_in_simdgroup]]
) {
    const uint g = tg.x, m = tg.y;
    const uint ng = p.D >> 7;
    if (m >= p.M || g >= ng) return;
    const half4 xv = reinterpret_cast<device const half4*>(X + ulong(m) * ulong(p.D))[g * 32u + lane];
    float s = simd_sum(float(xv.x) + float(xv.y) + float(xv.z) + float(xv.w));
    if (lane == 0u) GS[ulong(m) * ulong(ng) + g] = s;
}

// -----------------------------------------------------------------------------
// 2. rmsnorm_quantize_int8 (fused RMSNorm + symmetric per-row INT8 quantize)
//    Two L1-cached passes without any D limit; half4/char4 when (D & 3) == 0.
//    grid = (M, 1, 1) threadgroups, tg = (128, 1, 1) threads
// -----------------------------------------------------------------------------
kernel void rmsnorm_quantize_int8(
    device const half*      X       [[buffer(0)]],
    device const half*      W       [[buffer(1)]],
    device int8_t*          X_q     [[buffer(2)]],
    device half*            x_scale [[buffer(3)]],
    constant BlockOpParams& p       [[buffer(4)]],
    uint                    tgid    [[threadgroup_position_in_grid]],
    uint                    tid     [[thread_index_in_threadgroup]],
    uint                    lane    [[thread_index_in_simdgroup]],
    uint                    sgid    [[simdgroup_index_in_threadgroup]]
) {
    uint m = tgid;
    if (m >= p.M) return;
    if (p.D == 0u) {
        if (tid == 0u) x_scale[m] = 0.0h;
        return;
    }

    ulong row_off = ulong(m) * ulong(p.D);
    device const half* x_row = X + row_off;
    device int8_t*     q_row = X_q + row_off;

    float sum_sq = 0.0f;
    float absmax = 0.0f;
    bool vec4_ok = ((p.D & 3u) == 0u);
    if (vec4_ok) {
        uint D4 = p.D >> 2;
        device const half4* x4 = reinterpret_cast<device const half4*>(x_row);
        device const half4* w4 = reinterpret_cast<device const half4*>(W);
        for (uint i = tid; i < D4; i += 128u) {
            float4 xv = float4(x4[i]);
            float4 wv = float4(w4[i]);
            sum_sq += dot(xv, xv);
            float4 a = abs(xv * wv);
            absmax = max(absmax, max(max(a.x, a.y), max(a.z, a.w)));
        }
    } else {
        for (uint d = tid; d < p.D; d += 128u) {
            float xv = float(x_row[d]);
            float wv = float(W[d]);
            sum_sq += xv * xv;
            absmax = max(absmax, abs(xv * wv));
        }
    }

    threadgroup float sg_sum[4];
    threadgroup float sg_max[4];
    float sg_s = simd_sum(sum_sq);
    float sg_m = simd_max(absmax);
    if (lane == 0u) {
        sg_sum[sgid] = sg_s;
        sg_max[sgid] = sg_m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        float total_sq = simd_sum((lane < 4u) ? sg_sum[lane] : 0.0f);
        float total_mx = simd_max((lane < 4u) ? sg_max[lane] : 0.0f);
        if (lane == 0u) {
            float denom = total_sq / float(p.D) + p.eps;
            float inv_rms = (denom > 0.0f) ? rsqrt(denom) : 0.0f;
            float absmax_norm = total_mx * inv_rms;
            if (isfinite(absmax_norm) && absmax_norm > 0.0f) {
                float raw_scale = min(absmax_norm * (1.0f / 127.0f), 65504.0f);
                half  scale_h   = half(raw_scale);
                float eff_scale = float(scale_h);
                if (eff_scale > 0.0f && isfinite(eff_scale)) {
                    x_scale[m] = scale_h;
                    sg_sum[0]  = inv_rms / eff_scale;
                } else {
                    x_scale[m] = 0.0h;
                    sg_sum[0]  = 0.0f;
                }
            } else {
                x_scale[m] = 0.0h;
                sg_sum[0]  = 0.0f;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale_mul = sg_sum[0];
    if (vec4_ok) {
        uint D4 = p.D >> 2;
        device const half4* x4 = reinterpret_cast<device const half4*>(x_row);
        device const half4* w4 = reinterpret_cast<device const half4*>(W);
        device char4*       q4 = reinterpret_cast<device char4*>(q_row);
        if (scale_mul == 0.0f) {
            for (uint i = tid; i < D4; i += 128u) {
                q4[i] = char4(0);
            }
        } else {
            for (uint i = tid; i < D4; i += 128u) {
                float4 v = float4(x4[i]) * float4(w4[i]) * scale_mul;
                q4[i] = char4(int4(clamp(rint(v), -127.0f, 127.0f)));
            }
        }
    } else {
        if (scale_mul == 0.0f) {
            for (uint d = tid; d < p.D; d += 128u) {
                q_row[d] = 0;
            }
        } else {
            for (uint d = tid; d < p.D; d += 128u) {
                float v = float(x_row[d]) * float(W[d]) * scale_mul;
                q_row[d] = int8_t(int(clamp(rint(v), -127.0f, 127.0f)));
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 3. rope_inplace_f16 (half-split Llama/BitNet RoPE on Q and K)
//    Pairs (i, i + head_dim/2) for 0 <= i < head_dim/2.
//    grid = (n_heads + n_kv_heads, M, 1) threadgroups, tg = (64, 1, 1) threads
// -----------------------------------------------------------------------------
kernel void rope_inplace_f16(
    device half*         Q    [[buffer(0)]],
    device half*         K    [[buffer(1)]],
    constant RopeParams& p    [[buffer(2)]],
    uint2                tgid [[threadgroup_position_in_grid]],
    uint                 tid  [[thread_index_in_threadgroup]]
) {
    uint h_idx = tgid.x;
    uint m     = tgid.y;
    uint half_dim = p.head_dim >> 1;
    if (m >= p.M || h_idx >= (p.n_heads + p.n_kv_heads) || half_dim == 0u) return;

    device half* head_ptr;
    if (h_idx < p.n_heads) {
        head_ptr = Q + (ulong(m) * ulong(p.n_heads) + ulong(h_idx)) * ulong(p.head_dim);
    } else {
        uint kv_h = h_idx - p.n_heads;
        head_ptr = K + (ulong(m) * ulong(p.n_kv_heads) + ulong(kv_h)) * ulong(p.head_dim);
    }

    float pos     = float(p.pos_offset + m);
    float inv_dim = -2.0f / float(p.head_dim);
    for (uint i = tid; i < half_dim; i += 64u) {
        float freq = pos * pow(p.theta, inv_dim * float(i));
        float c;
        float s = sincos(freq, c);
        float x0 = float(head_ptr[i]);
        float x1 = float(head_ptr[i + half_dim]);
        head_ptr[i]            = half(x0 * c - x1 * s);
        head_ptr[i + half_dim] = half(x0 * s + x1 * c);
    }
}

kernel void rope_kv_append_f16(
    device half*         Q       [[buffer(0)]],
    device const half*   K       [[buffer(1)]],
    device const half*   V       [[buffer(2)]],
    device half*         K_cache [[buffer(3)]],
    device half*         V_cache [[buffer(4)]],
    constant AttnParams& p       [[buffer(5)]],
    constant float&      theta   [[buffer(6)]],
    uint2                tgid    [[threadgroup_position_in_grid]],
    uint                 tid     [[thread_index_in_threadgroup]]
) {
    const uint h_idx    = tgid.x;
    const uint m        = tgid.y;
    const uint half_dim = p.head_dim >> 1;
    const uint dst_p    = p.pos_offset + m;
    if (m >= p.M || h_idx >= (p.n_heads + p.n_kv_heads) || half_dim == 0u) return;

    const float pos     = float(dst_p);
    const float inv_dim = -2.0f / float(p.head_dim);
    if (h_idx < p.n_heads) {
        device half* q_ptr = Q + (ulong(m) * ulong(p.n_heads) + ulong(h_idx)) * ulong(p.head_dim);
        for (uint i = tid; i < half_dim; i += 64u) {
            float freq = pos * pow(theta, inv_dim * float(i));
            float c, s = sincos(freq, c);
            float x0 = float(q_ptr[i]);
            float x1 = float(q_ptr[i + half_dim]);
            q_ptr[i]            = half(x0 * c - x1 * s);
            q_ptr[i + half_dim] = half(x0 * s + x1 * c);
        }
    } else if (dst_p < p.max_seq) {
        const uint kv_h   = h_idx - p.n_heads;
        const ulong src_o = (ulong(m)     * ulong(p.n_kv_heads) + ulong(kv_h)) * ulong(p.head_dim);
        const ulong dst_o = (ulong(dst_p) * ulong(p.n_kv_heads) + ulong(kv_h)) * ulong(p.head_dim);
        device const half* k_src = K + src_o;
        device const half* v_src = V + src_o;
        device half*       k_dst = K_cache + dst_o;
        device half*       v_dst = V_cache + dst_o;
        for (uint i = tid; i < half_dim; i += 64u) {
            float freq = pos * pow(theta, inv_dim * float(i));
            float c, s = sincos(freq, c);
            float x0 = float(k_src[i]);
            float x1 = float(k_src[i + half_dim]);
            k_dst[i]            = half(x0 * c - x1 * s);
            k_dst[i + half_dim] = half(x0 * s + x1 * c);
            v_dst[i]            = v_src[i];
            v_dst[i + half_dim] = v_src[i + half_dim];
        }
    }
}

// -----------------------------------------------------------------------------
// 4a. kv_cache_append_f16 (race-free append of K, V into KV cache)
//     grid = ((n_kv_heads * head_dim + 255) / 256, M, 1), tg = (256, 1, 1)
// -----------------------------------------------------------------------------
kernel void kv_cache_append_f16(
    device const half*   K       [[buffer(0)]],
    device const half*   V       [[buffer(1)]],
    device half*         K_cache [[buffer(2)]],
    device half*         V_cache [[buffer(3)]],
    constant AttnParams& p       [[buffer(4)]],
    uint2                gid     [[thread_position_in_grid]]
) {
    uint col    = gid.x;
    uint m      = gid.y;
    uint kv_dim = p.n_kv_heads * p.head_dim;
    uint dst_p  = p.pos_offset + m;
    if (m >= p.M || col >= kv_dim || dst_p >= p.max_seq) return;

    ulong src_idx = ulong(m) * ulong(kv_dim) + ulong(col);
    ulong dst_idx = ulong(dst_p) * ulong(kv_dim) + ulong(col);
    K_cache[dst_idx] = K[src_idx];
    V_cache[dst_idx] = V[src_idx];
}

// -----------------------------------------------------------------------------
// 4b. gqa_causal_attn_f16 (online softmax in FP32, split-KV across 4 simdgroups)
//     Supports head_dim <= 256 (specialized unrolled paths for 64, 128, 256).
//     Zero O(S) device or threadgroup memory.
//     grid = (n_heads, M, 1) threadgroups, tg = (128, 1, 1) threads
// -----------------------------------------------------------------------------
template <uint CHUNKS, bool EXACT>
inline void gqa_causal_attn_impl(
    device const half*  q_ptr,
    device const half*  k_base,
    device const half*  v_base,
    device half*        o_ptr,
    uint                D,
    uint                kv_dim,
    uint                seq_len,
    float               scale_log2e,
    uint                lane,
    uint                sgid,
    threadgroup float*  sg_m,
    threadgroup float*  sg_l,
    threadgroup float*  sg_acc
) {
    float q_reg[CHUNKS];
    float acc[CHUNKS];
    #pragma unroll
    for (uint k = 0; k < CHUNKS; ++k) {
        uint d = lane + k * 32u;
        q_reg[k] = (EXACT || d < D) ? (float(q_ptr[d]) * scale_log2e) : 0.0f;
        acc[k]   = 0.0f;
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;

    for (uint t = sgid; t < seq_len; t += 4u) {
        device const half* k_t = k_base + ulong(t) * ulong(kv_dim);
        device const half* v_t = v_base + ulong(t) * ulong(kv_dim);

        float partial = 0.0f;
        #pragma unroll
        for (uint k = 0; k < CHUNKS; ++k) {
            uint d = lane + k * 32u;
            if (EXACT || d < D) {
                partial += q_reg[k] * float(k_t[d]);
            }
        }
        float score = simd_sum(partial);
        float m_new = max(m_i, score);
        float alpha = (l_i == 0.0f) ? 0.0f : exp2(m_i - m_new);
        float p_val = exp2(score - m_new);
        l_i = l_i * alpha + p_val;
        m_i = m_new;

        #pragma unroll
        for (uint k = 0; k < CHUNKS; ++k) {
            uint d = lane + k * 32u;
            if (EXACT || d < D) {
                acc[k] = acc[k] * alpha + p_val * float(v_t[d]);
            }
        }
    }

    if (lane == 0u) {
        sg_m[sgid] = m_i;
        sg_l[sgid] = l_i;
    }
    uint sg_off = sgid * 256u;
    #pragma unroll
    for (uint k = 0; k < CHUNKS; ++k) {
        uint d = lane + k * 32u;
        if (EXACT || d < D) {
            sg_acc[sg_off + d] = acc[k];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        float g_m = max(max(sg_m[0], sg_m[1]), max(sg_m[2], sg_m[3]));
        float w0 = (sg_l[0] > 0.0f) ? exp2(sg_m[0] - g_m) : 0.0f;
        float w1 = (sg_l[1] > 0.0f) ? exp2(sg_m[1] - g_m) : 0.0f;
        float w2 = (sg_l[2] > 0.0f) ? exp2(sg_m[2] - g_m) : 0.0f;
        float w3 = (sg_l[3] > 0.0f) ? exp2(sg_m[3] - g_m) : 0.0f;
        float g_l = w0 * sg_l[0] + w1 * sg_l[1] + w2 * sg_l[2] + w3 * sg_l[3];
        float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;

        #pragma unroll
        for (uint k = 0; k < CHUNKS; ++k) {
            uint d = lane + k * 32u;
            if (EXACT || d < D) {
                float o = (w0 * sg_acc[d]
                         + w1 * sg_acc[256u + d]
                         + w2 * sg_acc[512u + d]
                         + w3 * sg_acc[768u + d]) * inv_l;
                o_ptr[d] = half(o);
            }
        }
    }
}

kernel void gqa_causal_attn_f16(
    device const half*   Q       [[buffer(0)]],
    device const half*   K_cache [[buffer(1)]],
    device const half*   V_cache [[buffer(2)]],
    device half*         O       [[buffer(3)]],
    constant AttnParams& p       [[buffer(4)]],
    uint2                tgid    [[threadgroup_position_in_grid]],
    uint                 tid     [[thread_index_in_threadgroup]],
    uint                 lane    [[thread_index_in_simdgroup]],
    uint                 sgid    [[simdgroup_index_in_threadgroup]]
) {
    uint h = tgid.x;
    uint m = tgid.y;
    if (m >= p.M || h >= p.n_heads || p.n_kv_heads == 0u ||
        p.head_dim == 0u || p.head_dim > 256u) {
        return;
    }

    uint D      = p.head_dim;
    uint q_dim  = p.n_heads * D;
    uint kv_dim = p.n_kv_heads * D;
    device half* o_ptr = O + ulong(m) * ulong(q_dim) + ulong(h) * ulong(D);

    uint q_pos   = p.pos_offset + m;
    uint seq_len = (p.max_seq > 0u) ? min(q_pos + 1u, p.max_seq) : 0u;
    if (seq_len == 0u) {
        for (uint d = tid; d < D; d += 128u) o_ptr[d] = 0.0h;
        return;
    }

    uint kv_group = p.n_heads / p.n_kv_heads;
    uint kv_h     = (kv_group > 0u) ? (h / kv_group) : 0u;
    if (kv_h >= p.n_kv_heads) kv_h = p.n_kv_heads - 1u;

    device const half* q_ptr  = Q       + ulong(m) * ulong(q_dim) + ulong(h) * ulong(D);
    device const half* k_base = K_cache + ulong(kv_h) * ulong(D);
    device const half* v_base = V_cache + ulong(kv_h) * ulong(D);
    float scale_log2e = p.scale * 1.4426950408889634f;

    threadgroup float sg_m[4];
    threadgroup float sg_l[4];
    threadgroup float sg_acc[4 * 256];

    if (D == 128u) {
        // Vectorized half4 fast path: 32 lanes x half4 = 128 elements in 1 load!
        device const half4* q4 = reinterpret_cast<device const half4*>(q_ptr);
        const float4 qr = float4(q4[lane]) * scale_log2e;
        float4 acc = float4(0.0f);
        float m_i = -INFINITY;
        float l_i = 0.0f;
        for (uint t = sgid; t < seq_len; t += 4u) {
            device const half4* k4 = reinterpret_cast<device const half4*>(k_base + ulong(t) * ulong(kv_dim));
            device const half4* v4 = reinterpret_cast<device const half4*>(v_base + ulong(t) * ulong(kv_dim));
            const float score = simd_sum(dot(qr, float4(k4[lane])));
            const float m_new = max(m_i, score);
            const float alpha = (l_i == 0.0f) ? 0.0f : exp2(m_i - m_new);
            const float p_val = exp2(score - m_new);
            l_i = l_i * alpha + p_val;
            m_i = m_new;
            acc = acc * alpha + p_val * float4(v4[lane]);
        }
        if (lane == 0u) { sg_m[sgid] = m_i; sg_l[sgid] = l_i; }
        reinterpret_cast<threadgroup float4*>(sg_acc)[sgid * 32u + lane] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid == 0u) {
            const float g_m = max(max(sg_m[0], sg_m[1]), max(sg_m[2], sg_m[3]));
            const float w0 = (sg_l[0] > 0.0f) ? exp2(sg_m[0] - g_m) : 0.0f;
            const float w1 = (sg_l[1] > 0.0f) ? exp2(sg_m[1] - g_m) : 0.0f;
            const float w2 = (sg_l[2] > 0.0f) ? exp2(sg_m[2] - g_m) : 0.0f;
            const float w3 = (sg_l[3] > 0.0f) ? exp2(sg_m[3] - g_m) : 0.0f;
            const float g_l = w0 * sg_l[0] + w1 * sg_l[1] + w2 * sg_l[2] + w3 * sg_l[3];
            const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
            threadgroup float4* s4 = reinterpret_cast<threadgroup float4*>(sg_acc);
            const float4 o = (w0 * s4[lane] + w1 * s4[32u + lane] + w2 * s4[64u + lane] + w3 * s4[96u + lane]) * inv_l;
            reinterpret_cast<device half4*>(o_ptr)[lane] = half4(o);
        }
    } else if (D == 64u) {
        gqa_causal_attn_impl<2, true>(q_ptr, k_base, v_base, o_ptr, D, kv_dim, seq_len,
                                      scale_log2e, lane, sgid, sg_m, sg_l, sg_acc);
    } else if (D == 256u) {
        gqa_causal_attn_impl<8, true>(q_ptr, k_base, v_base, o_ptr, D, kv_dim, seq_len,
                                      scale_log2e, lane, sgid, sg_m, sg_l, sg_acc);
    } else {
        gqa_causal_attn_impl<8, false>(q_ptr, k_base, v_base, o_ptr, D, kv_dim, seq_len,
                                       scale_log2e, lane, sgid, sg_m, sg_l, sg_acc);
    }
}

// -----------------------------------------------------------------------------
// 5. ffn_act_mul_f16 (act_mode: 0 = SwiGLU, 1 = BitNet ReLU^2)
//    grid = ((D_ff + 255) / 256, M, 1), tg = (256, 1, 1)
// -----------------------------------------------------------------------------
kernel void ffn_act_mul_f16(
    device const half*  GU  [[buffer(0)]],
    device half*        Out [[buffer(1)]],
    constant FfnParams& p   [[buffer(2)]],
    uint2               gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint m   = gid.y;
    if (m >= p.M || col >= p.D_ff) return;

    ulong gu_base = ulong(m) * (ulong(p.D_ff) << 1);
    float g = float(GU[gu_base + col]);
    float u = float(GU[gu_base + p.D_ff + col]);
    float act;
    if (p.act_mode == 0u) {
        act = g / (1.0f + exp(-g));
    } else {
        float r = max(g, 0.0f);
        act = r * r;
    }
    Out[ulong(m) * ulong(p.D_ff) + ulong(col)] = half(act * u);
}

// -----------------------------------------------------------------------------
// 6. residual_add_f16 (in-place X[i] += R[i] in FP32)
//    grid = ((count + 255) / 256, 1, 1), tg = (256, 1, 1)
// -----------------------------------------------------------------------------
kernel void residual_add_f16(
    device half*       X     [[buffer(0)]],
    device const half* R     [[buffer(1)]],
    constant uint&     count [[buffer(2)]],
    uint               gid   [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    X[gid] = half(float(X[gid]) + float(R[gid]));
}

// 8. Split fused QKV [M, q_dim + 2*kv_dim] -> contiguous Q [M, q_dim], K [M, kv_dim], V [M, kv_dim]
struct SplitQkvParams {
    uint M;
    uint q_dim;
    uint kv_dim;
    uint pad;
};

kernel void split_qkv_f16(
    device const half*     QKV [[buffer(0)]],
    device half*           Q   [[buffer(1)]],
    device half*           K   [[buffer(2)]],
    device half*           V   [[buffer(3)]],
    constant SplitQkvParams& p [[buffer(4)]],
    uint2                  gid [[thread_position_in_grid]]
) {
    const uint m = gid.y;
    const uint col = gid.x;
    const uint qkv_dim = p.q_dim + 2u * p.kv_dim;
    if (m >= p.M || col >= qkv_dim) return;
    const half val = QKV[m * qkv_dim + col];
    if (col < p.q_dim) {
        Q[m * p.q_dim + col] = val;
    } else if (col < p.q_dim + p.kv_dim) {
        K[m * p.kv_dim + (col - p.q_dim)] = val;
    } else {
        V[m * p.kv_dim + (col - p.q_dim - p.kv_dim)] = val;
    }
}

// 9. GPU residual copy/init: dst[i] = src[i] (keeps encode() 100% GPU-only, zero CPU memcpy!)
kernel void copy_f16(
    device const half* src   [[buffer(0)]],
    device half*       dst   [[buffer(1)]],
    constant uint&     count [[buffer(2)]],
    uint               gid   [[thread_position_in_grid]]
) {
    if (gid < count) dst[gid] = src[gid];
}

// 10. Embedding lookup: out[m, d] = table[token_ids[m], d]
struct EmbedParams {
    uint M;
    uint D;
    uint vocab_size;
    uint pad;
};

kernel void embed_lookup_f16(
    device const uint*  token_ids [[buffer(0)]],
    device const half*  table     [[buffer(1)]],
    device half*        out       [[buffer(2)]],
    constant EmbedParams& p       [[buffer(3)]],
    uint2               gid       [[thread_position_in_grid]]
) {
    const uint m = gid.y;
    const uint d = gid.x;
    if (m >= p.M || d >= p.D) return;
    const uint tid = token_ids[m];
    out[m * p.D + d] = (tid < p.vocab_size) ? table[ulong(tid) * p.D + d] : 0.0h;
}

// 11. Tied FP16 LM Head GEMV: logits[v] = dot(x[D], W[v, D]) accumulated in FP32
//     4 simdgroups / TG -> 4 vocab rows / TG, coalesced half4 loads
kernel void lm_head_gemv_f16(
    device const half*  x      [[buffer(0)]],
    device const half*  W      [[buffer(1)]],
    device float*       logits [[buffer(2)]],
    constant uint2&     vp     [[buffer(3)]], // .x = vocab_size, .y = D
    uint                sg_id  [[simdgroup_index_in_threadgroup]],
    uint                lane   [[thread_index_in_simdgroup]],
    uint                tg_id  [[threadgroup_position_in_grid]]
) {
    const uint v = tg_id * 4u + sg_id;
    const uint V = vp.x;
    const uint D = vp.y;
    if (v >= V) return;

    const uint d4 = D >> 2;
    device const half4* x4 = reinterpret_cast<device const half4*>(x);
    device const half4* w4 = reinterpret_cast<device const half4*>(W + ulong(v) * D);

    float acc = 0.0f;
    for (uint i = lane; i < d4; i += 32u) {
        const float4 xv = float4(x4[i]);
        const float4 wv = float4(w4[i]);
        acc += dot(xv, wv);
    }
    const float sum = simd_sum(acc);
    if (lane == 0u) {
        logits[v] = sum;
    }
}

// 12. GPU greedy argmax over logits[V] -> out_token[0]
kernel void argmax_f32(
    device const float* logits    [[buffer(0)]],
    device uint*        out_token [[buffer(1)]],
    constant uint&      V         [[buffer(2)]],
    uint                tid       [[thread_index_in_threadgroup]]
) {
    float best_v = -INFINITY;
    uint  best_i = 0u;
    for (uint i = tid; i < V; i += 256u) {
        const float val = logits[i];
        if (val > best_v) {
            best_v = val;
            best_i = i;
        }
    }
    threadgroup float sg_v[8];
    threadgroup uint  sg_i[8];
    const uint sg   = tid >> 5;
    const uint lane = tid & 31u;
    for (uint off = 16u; off > 0u; off >>= 1) {
        const float ov = simd_shuffle_xor(best_v, off);
        const uint  oi = simd_shuffle_xor(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0u) {
        sg_v[sg] = best_v;
        sg_i[sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float fv = sg_v[0];
        uint  fi = sg_i[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (sg_v[s] > fv || (sg_v[s] == fv && sg_i[s] < fi)) {
                fv = sg_v[s];
                fi = sg_i[s];
            }
        }
        out_token[0] = fi;
    }
}

// 13. Fused FFN activation (SwiGLU / ReLU2) + SubLN RMSNorm computed strictly in FP32
//     Prevents FP16 overflow when BitNet ReLU2 activations reach >1e9 before ffn_sub_norm!
struct FfnSubNormParams {
    uint  M;
    uint  D_ff;
    uint  act_mode; // 0 = SwiGLU, 1 = ReLU2
    float eps;
};

kernel void ffn_act_subnorm_f16(
    device const half*         GU   [[buffer(0)]], // [M, 2 * D_ff]
    device const half*         W    [[buffer(1)]], // [D_ff] ffn_sub_norm weight
    device half*               Out  [[buffer(2)]], // [M, D_ff]
    constant FfnSubNormParams& p    [[buffer(3)]],
    uint                       tid  [[thread_index_in_threadgroup]],
    uint                       sg   [[simdgroup_index_in_threadgroup]],
    uint                       lane [[thread_index_in_simdgroup]],
    uint                       row  [[threadgroup_position_in_grid]]
) {
    if (row >= p.M) return;
    device const half* g_ptr = GU + ulong(row) * (2u * p.D_ff);
    device const half* u_ptr = g_ptr + p.D_ff;
    device half*       o_ptr = Out + ulong(row) * p.D_ff;

    // Single-pass load into threadgroup SRAM (up to D_ff=7680 -> 30 KB FP32)
    // Eliminates 2x redundant DRAM/L2 reads and 2x redundant ReLU2/SiLU evals!
    threadgroup float buf[7680];
    threadgroup float sg_red[8];

    if (p.D_ff <= 7680u && (p.D_ff & 3u) == 0u) {
        const uint d4 = p.D_ff >> 2;
        device const half4* g4 = reinterpret_cast<device const half4*>(g_ptr);
        device const half4* u4 = reinterpret_cast<device const half4*>(u_ptr);
        device const half4* w4 = reinterpret_cast<device const half4*>(W);
        device half4*       o4 = reinterpret_cast<device half4*>(o_ptr);

        float local_max = 0.0f;
        for (uint i = tid; i < d4; i += 256u) {
            const float4 gv = float4(g4[i]);
            const float4 uv = float4(u4[i]);
            const float4 av = (p.act_mode == 0u)
                ? (gv / (1.0f + exp(-gv)))
                : (max(gv, 0.0f) * max(gv, 0.0f));
            const float4 vv = av * uv;
            const uint base = i << 2;
            buf[base + 0u] = vv.x; buf[base + 1u] = vv.y;
            buf[base + 2u] = vv.z; buf[base + 3u] = vv.w;
            local_max = max(local_max, max(max(fabs(vv.x), fabs(vv.y)), max(fabs(vv.z), fabs(vv.w))));
        }
        float mv = simd_max(local_max);
        if (lane == 0u) sg_red[sg] = mv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float m0 = max(max(sg_red[0], sg_red[1]), max(sg_red[2], sg_red[3]));
            float m1 = max(max(sg_red[4], sg_red[5]), max(sg_red[6], sg_red[7]));
            sg_red[0] = max(m0, m1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float amax = sg_red[0];
        const float inv_amax = (amax > 0.0f) ? (1.0f / amax) : 0.0f;

        float sum_sq = 0.0f;
        for (uint i = tid; i < d4; i += 256u) {
            const uint base = i << 2;
            const float4 vn = float4(buf[base], buf[base+1], buf[base+2], buf[base+3]) * inv_amax;
            sum_sq += dot(vn, vn);
        }
        float sv = simd_sum(sum_sq);
        if (lane == 0u) sg_red[sg] = sv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot = (sg_red[0] + sg_red[1] + sg_red[2] + sg_red[3]) +
                        (sg_red[4] + sg_red[5] + sg_red[6] + sg_red[7]);
            const float mean_sq = tot / float(p.D_ff);
            const float scaled_eps = p.eps * inv_amax * inv_amax;
            sg_red[0] = (amax > 0.0f) ? (inv_amax * rsqrt(mean_sq + scaled_eps)) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = sg_red[0];

        for (uint i = tid; i < d4; i += 256u) {
            const uint base = i << 2;
            const float4 vv = float4(buf[base], buf[base+1], buf[base+2], buf[base+3]);
            o4[i] = half4(vv * inv_rms * float4(w4[i]));
        }
        return;
    }

    // Fallback for D_ff > 7680
    float local_max = 0.0f;
    for (uint i = tid; i < p.D_ff; i += 256u) {
        const float g = float(g_ptr[i]), u = float(u_ptr[i]);
        const float a = (p.act_mode == 0u) ? (g / (1.0f + exp(-g))) : (max(g, 0.0f) * max(g, 0.0f));
        local_max = max(local_max, fabs(a * u));
    }
    float m_val = simd_max(local_max);
    if (lane == 0u) sg_red[sg] = m_val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) sg_red[0] = max(max(max(sg_red[0], sg_red[1]), max(sg_red[2], sg_red[3])), max(max(sg_red[4], sg_red[5]), max(sg_red[6], sg_red[7])));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float amax = sg_red[0];
    const float inv_amax = (amax > 0.0f) ? (1.0f / amax) : 0.0f;

    float sum_sq = 0.0f;
    for (uint i = tid; i < p.D_ff; i += 256u) {
        const float g = float(g_ptr[i]), u = float(u_ptr[i]);
        const float a = (p.act_mode == 0u) ? (g / (1.0f + exp(-g))) : (max(g, 0.0f) * max(g, 0.0f));
        const float vn = (a * u) * inv_amax;
        sum_sq += vn * vn;
    }
    float s_val = simd_sum(sum_sq);
    if (lane == 0u) sg_red[sg] = s_val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        const float mean_sq = ((sg_red[0]+sg_red[1]+sg_red[2]+sg_red[3]) + (sg_red[4]+sg_red[5]+sg_red[6]+sg_red[7])) / float(p.D_ff);
        sg_red[0] = (amax > 0.0f) ? (inv_amax * rsqrt(mean_sq + p.eps * inv_amax * inv_amax)) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = sg_red[0];
    for (uint i = tid; i < p.D_ff; i += 256u) {
        const float g = float(g_ptr[i]), u = float(u_ptr[i]);
        const float a = (p.act_mode == 0u) ? (g / (1.0f + exp(-g))) : (max(g, 0.0f) * max(g, 0.0f));
        o_ptr[i] = half((a * u) * inv_rms * float(W[i]));
    }
}

// 16. Fused residual_add (in-place Y += R) + RMSNorm (out = rmsnorm(Y) * W)
//     Saves 1 kernel dispatch + 1 DRAM round-trip per transformer residual boundary!
kernel void fused_add_rmsnorm_f16(
    device half*            Y    [[buffer(0)]], // [M, D] updated in-place: Y += R
    device const half*      R    [[buffer(1)]], // [M, D]
    device const half*      W    [[buffer(2)]], // [D]
    device half*            Out  [[buffer(3)]], // [M, D]
    constant BlockOpParams& p    [[buffer(4)]],
    uint                    tid  [[thread_index_in_threadgroup]],
    uint                    sg   [[simdgroup_index_in_threadgroup]],
    uint                    lane [[thread_index_in_simdgroup]],
    uint                    row  [[threadgroup_position_in_grid]]
) {
    if (row >= p.M) return;
    const uint d4 = p.D >> 2;
    device half4*       y4 = reinterpret_cast<device half4*>(Y + ulong(row) * p.D);
    device const half4* r4 = reinterpret_cast<device const half4*>(R + ulong(row) * p.D);
    device const half4* w4 = reinterpret_cast<device const half4*>(W);
    device half4*       o4 = reinterpret_cast<device half4*>(Out + ulong(row) * p.D);

    float sum_sq = 0.0f;
    for (uint i = tid; i < d4; i += 128u) {
        const float4 s = float4(y4[i]) + float4(r4[i]);
        y4[i] = half4(s);
        sum_sq += dot(s, s);
    }
    threadgroup float sg_sum[4];
    float sv = simd_sum(sum_sq);
    if (lane == 0u) sg_sum[sg] = sv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        const float mean_sq = (sg_sum[0] + sg_sum[1] + sg_sum[2] + sg_sum[3]) / float(p.D);
        sg_sum[0] = (mean_sq + p.eps > 0.0f) ? rsqrt(mean_sq + p.eps) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = sg_sum[0];
    for (uint i = tid; i < d4; i += 128u) {
        o4[i] = half4(float4(y4[i]) * inv_rms * float4(w4[i]));
    }
}

// 14. Tied Q8 (per-row int8 + half scale) LM Head GEMV: 2x less DRAM than FP16 lm_head!
//     4 simdgroups / TG -> 4 vocab rows / TG, coalesced char4 x half4 dot in FP32.
kernel void lm_head_gemv_q8(
    device const half*   x      [[buffer(0)]], // [D]
    device const char4*  W_q8   [[buffer(1)]], // [V, D/4] int8 packed
    device const half*   scales [[buffer(2)]], // [V] row scale
    device float*        logits [[buffer(3)]], // [V]
    constant uint2&      vp     [[buffer(4)]], // .x = vocab_size, .y = D
    uint                 sg_id  [[simdgroup_index_in_threadgroup]],
    uint                 lane   [[thread_index_in_simdgroup]],
    uint                 tg_id  [[threadgroup_position_in_grid]]
) {
    const uint v = tg_id * 4u + sg_id;
    const uint V = vp.x;
    const uint D = vp.y;
    if (v >= V) return;

    const uint d4 = D >> 2;
    device const half4* x4 = reinterpret_cast<device const half4*>(x);
    device const char4* w4 = W_q8 + ulong(v) * d4;

    float acc = 0.0f;
    for (uint i = lane; i < d4; i += 32u) {
        acc += dot(float4(x4[i]), float4(w4[i]));
    }
    const float sum = simd_sum(acc) * float(scales[v]);
    if (lane == 0u) {
        logits[v] = sum;
    }
}

// 15. Tied Q4 (SWAR per-row signed int4 [-7..7] + half scale) LM Head GEMV:
//     uint4 coalesced loads (32 weights/load) + half4 dot, 4 rows/TG (32 lanes/row).
kernel void lm_head_gemv_q4(
    device const half*  x      [[buffer(0)]], // [D]
    device const uint4* W_q4   [[buffer(1)]], // [V, D/32] SWAR uint4
    device const half*  scales [[buffer(2)]], // [V] row scale
    device float*       logits [[buffer(3)]], // [V]
    constant uint2&     vp     [[buffer(4)]], // .x = vocab_size, .y = D
    uint                sg_id  [[simdgroup_index_in_threadgroup]],
    uint                lane   [[thread_index_in_simdgroup]],
    uint                tg_id  [[threadgroup_position_in_grid]]
) {
    const uint v = tg_id * 4u + sg_id;
    const uint V = vp.x;
    const uint D = vp.y;
    if (v >= V) return;

    const uint d32 = D >> 5;
    device const half4* x4 = reinterpret_cast<device const half4*>(x);
    device const uint4* w4 = W_q4 + ulong(v) * d32;

    float acc = 0.0f;
    for (uint i = lane; i < d32; i += 32u) {
        const uint4 raw = w4[i];
        device const half4* xp = x4 + i * 8u;
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            const uint u = raw[c];
            const half4 w0 = half4(as_type<uchar4>(u & 0x0F0F0F0Fu)) - 8.0h;
            const half4 w1 = half4(as_type<uchar4>((u >> 4) & 0x0F0F0F0Fu)) - 8.0h;
            acc += float(dot(w0, xp[c * 2u + 0u])) + float(dot(w1, xp[c * 2u + 1u]));
        }
    }
    const float sum = simd_sum(acc) * float(scales[v]);
    if (lane == 0u) {
        logits[v] = sum;
    }
}

// 15b. Fused Q4 LM Head + TG Argmax (skips 513 KB logits DRAM write for greedy decode!)
//      grid = ((V + 15) / 16, 1, 1), tg = (128, 1, 1) -> 4 simdgroups x 4 rows (8 lanes/row) = 16 rows/TG
kernel void lm_head_gemv_q4_argmax(
    device const half*  x       [[buffer(0)]],
    device const uint4* W_q4    [[buffer(1)]],
    device const half*  scales  [[buffer(2)]],
    device float*       tg_vals [[buffer(3)]],
    device uint*        tg_idxs [[buffer(4)]],
    constant uint2&     vp      [[buffer(5)]], // .x = vocab_size, .y = D
    uint                tid     [[thread_index_in_threadgroup]],
    uint                sg_id   [[simdgroup_index_in_threadgroup]],
    uint                lane    [[thread_index_in_simdgroup]],
    uint                tg_id   [[threadgroup_position_in_grid]]
) {
    const uint row_in_sg = lane >> 3;
    const uint sl        = lane & 7u;
    const uint v         = tg_id * 16u + sg_id * 4u + row_in_sg;
    const uint V         = vp.x;
    const uint D         = vp.y;

    float sum = -INFINITY;
    if (v < V) {
        const uint d32 = D >> 5;
        device const half4* x4 = reinterpret_cast<device const half4*>(x);
        device const uint4* w4 = W_q4 + ulong(v) * d32;
        float acc = 0.0f;
        for (uint i = sl; i < d32; i += 8u) {
            const uint4 raw = w4[i];
            device const half4* xp = x4 + i * 8u;
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 4u; ++c) {
                const uint u = raw[c];
                const half4 w0 = half4(as_type<uchar4>(u & 0x0F0F0F0Fu)) - 8.0h;
                const half4 w1 = half4(as_type<uchar4>((u >> 4) & 0x0F0F0F0Fu)) - 8.0h;
                acc += float(dot(w0, xp[c * 2u + 0u])) + float(dot(w1, xp[c * 2u + 1u]));
            }
        }
        acc += simd_shuffle_xor(acc, 4u);
        acc += simd_shuffle_xor(acc, 2u);
        acc += simd_shuffle_xor(acc, 1u);
        sum = acc * float(scales[v]);
    }

    threadgroup float s_v[16];
    threadgroup uint  s_i[16];
    if (sl == 0u) {
        s_v[sg_id * 4u + row_in_sg] = sum;
        s_i[sg_id * 4u + row_in_sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = s_v[0];
        uint  bi = s_i[0];
        for (uint r = 1u; r < 16u; ++r) {
            if (s_v[r] > bv || (s_v[r] == bv && s_i[r] < bi)) {
                bv = s_v[r];
                bi = s_i[r];
            }
        }
        tg_vals[tg_id] = bv;
        tg_idxs[tg_id] = bi;
    }
}

// 15c. Second-stage argmax over (tg_vals, tg_idxs) pairs -> out_token[0]
kernel void argmax_reduce_f32(
    device const float* tg_vals   [[buffer(0)]],
    device const uint*  tg_idxs   [[buffer(1)]],
    device uint*        out_token [[buffer(2)]],
    constant uint&      count     [[buffer(3)]],
    uint                tid       [[thread_index_in_threadgroup]]
) {
    float best_v = -INFINITY;
    uint  best_i = 0xFFFFFFFFu;
    for (uint i = tid; i < count; i += 256u) {
        const float val = tg_vals[i];
        const uint  idx = tg_idxs[i];
        if (val > best_v || (val == best_v && idx < best_i)) {
            best_v = val;
            best_i = idx;
        }
    }
    threadgroup float sg_v[8];
    threadgroup uint  sg_i[8];
    const uint sg   = tid >> 5;
    const uint lane = tid & 31u;
    for (uint off = 16u; off > 0u; off >>= 1) {
        const float ov = simd_shuffle_xor(best_v, off);
        const uint  oi = simd_shuffle_xor(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0u) {
        sg_v[sg] = best_v;
        sg_i[sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float fv = sg_v[0];
        uint  fi = sg_i[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (sg_v[s] > fv || (sg_v[s] == fv && sg_i[s] < fi)) {
                fv = sg_v[s];
                fi = sg_i[s];
            }
        }
        out_token[0] = fi;
    }
}

// -----------------------------------------------------------------------------
// 17. Fused RoPE + KV-cache append + GQA causal attention for M == 1 (D == 128)
//     grid = (n_heads, 1, 1) (20 TGs = 1 TG/core on M5 Pro!), tg = (128, 1, 1)
//     Eliminates rope_kv_append dispatch + global barrier + Q/K/V DRAM bounce!
// -----------------------------------------------------------------------------
kernel void fused_rope_kv_gqa_m1(
    device const half*   QKV     [[buffer(0)]], // [q_dim + 2*kv_dim]
    device half*         K_cache [[buffer(1)]], // [max_seq, kv_dim]
    device half*         V_cache [[buffer(2)]], // [max_seq, kv_dim]
    device half*         O       [[buffer(3)]], // [q_dim]
    constant AttnParams& p       [[buffer(4)]],
    constant float&      theta   [[buffer(5)]],
    uint                 h       [[threadgroup_position_in_grid]],
    uint                 tid     [[thread_index_in_threadgroup]],
    uint                 lane    [[thread_index_in_simdgroup]],
    uint                 sgid    [[simdgroup_index_in_threadgroup]]
) {
    if (h >= p.n_heads || p.head_dim != 128u) return;
    const uint D        = 128u;
    const uint half_dim = 64u;
    const uint q_dim    = p.n_heads * D;
    const uint kv_dim   = p.n_kv_heads * D;
    const uint kv_group = p.n_heads / p.n_kv_heads;
    const uint kv_h     = h / kv_group;
    const uint pos      = p.pos_offset;
    const float scale_log2e = p.scale * 1.4426950408889634f;

    threadgroup half  q_tg[128];
    threadgroup half  k_cur[128];
    threadgroup half  v_cur[128];
    threadgroup float sg_m[4];
    threadgroup float sg_l[4];
    threadgroup float sg_acc[4 * 128];

    // 1. Rotate Q[h] and K[kv_h] into threadgroup SRAM, load V[kv_h] into v_cur
    if (tid < half_dim) {
        const float freq = float(pos) * pow(theta, (-2.0f / 128.0f) * float(tid));
        float c, s = sincos(freq, c);

        device const half* q_src = QKV + h * D;
        const float q0 = float(q_src[tid]);
        const float q1 = float(q_src[tid + half_dim]);
        q_tg[tid]            = half(q0 * c - q1 * s);
        q_tg[tid + half_dim] = half(q0 * s + q1 * c);

        device const half* k_src = QKV + q_dim + kv_h * D;
        const float k0 = float(k_src[tid]);
        const float k1 = float(k_src[tid + half_dim]);
        const half kr0 = half(k0 * c - k1 * s);
        const half kr1 = half(k0 * s + k1 * c);
        k_cur[tid]            = kr0;
        k_cur[tid + half_dim] = kr1;

        device const half* v_src = QKV + q_dim + kv_dim + kv_h * D;
        const half vr0 = v_src[tid];
        const half vr1 = v_src[tid + half_dim];
        v_cur[tid]            = vr0;
        v_cur[tid + half_dim] = vr1;

        // Leader TG for this KV head writes K/V directly to cache (race-free!)
        if ((h % kv_group) == 0u && pos < p.max_seq) {
            const ulong dst_o = (ulong(pos) * ulong(p.n_kv_heads) + ulong(kv_h)) * D;
            K_cache[dst_o + tid]            = kr0;
            K_cache[dst_o + tid + half_dim] = kr1;
            V_cache[dst_o + tid]            = vr0;
            V_cache[dst_o + tid + half_dim] = vr1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Online softmax over cached past tokens t = 0..pos-1 + current token in threadgroup
    const float4 qr = float4(reinterpret_cast<threadgroup const half4*>(q_tg)[lane]) * scale_log2e;
    device const half* k_base = K_cache + ulong(kv_h) * D;
    device const half* v_base = V_cache + ulong(kv_h) * D;

    float4 acc = float4(0.0f);
    float m_i = -INFINITY;
    float l_i = 0.0f;
    const uint past_len = min(pos, p.max_seq);
    for (uint t = sgid; t < past_len; t += 4u) {
        device const half4* k4 = reinterpret_cast<device const half4*>(k_base + ulong(t) * kv_dim);
        device const half4* v4 = reinterpret_cast<device const half4*>(v_base + ulong(t) * kv_dim);
        const float score = simd_sum(dot(qr, float4(k4[lane])));
        const float m_new = max(m_i, score);
        const float alpha = (l_i == 0.0f) ? 0.0f : exp2(m_i - m_new);
        const float p_val = exp2(score - m_new);
        l_i = l_i * alpha + p_val;
        m_i = m_new;
        acc = acc * alpha + p_val * float4(v4[lane]);
    }
    if (sgid == 0u && pos < p.max_seq) {
        const float4 kc = float4(reinterpret_cast<threadgroup const half4*>(k_cur)[lane]);
        const float4 vc = float4(reinterpret_cast<threadgroup const half4*>(v_cur)[lane]);
        const float score = simd_sum(dot(qr, kc));
        const float m_new = max(m_i, score);
        const float alpha = (l_i == 0.0f) ? 0.0f : exp2(m_i - m_new);
        const float p_val = exp2(score - m_new);
        l_i = l_i * alpha + p_val;
        m_i = m_new;
        acc = acc * alpha + p_val * vc;
    }

    if (lane == 0u) { sg_m[sgid] = m_i; sg_l[sgid] = l_i; }
    reinterpret_cast<threadgroup float4*>(sg_acc)[sgid * 32u + lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        const float g_m = max(max(sg_m[0], sg_m[1]), max(sg_m[2], sg_m[3]));
        const float w0 = (sg_l[0] > 0.0f) ? exp2(sg_m[0] - g_m) : 0.0f;
        const float w1 = (sg_l[1] > 0.0f) ? exp2(sg_m[1] - g_m) : 0.0f;
        const float w2 = (sg_l[2] > 0.0f) ? exp2(sg_m[2] - g_m) : 0.0f;
        const float w3 = (sg_l[3] > 0.0f) ? exp2(sg_m[3] - g_m) : 0.0f;
        const float g_l = w0 * sg_l[0] + w1 * sg_l[1] + w2 * sg_l[2] + w3 * sg_l[3];
        const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
        threadgroup float4* s4 = reinterpret_cast<threadgroup float4*>(sg_acc);
        const float4 o = (w0 * s4[lane] + w1 * s4[32u + lane] + w2 * s4[64u + lane] + w3 * s4[96u + lane]) * inv_l;
        reinterpret_cast<device half4*>(O + ulong(h) * D)[lane] = half4(o);
    }
}


// -----------------------------------------------------------------------------
// 18. Stage 3 M==1 epilogue-xsum kernels (emit aux[0] = sum(Out) for free!)
// -----------------------------------------------------------------------------
kernel void rmsnorm_m1_f16(
    device const half*      X    [[buffer(0)]],
    device const half*      W    [[buffer(1)]],
    device half*            Out  [[buffer(2)]],
    device float*           aux  [[buffer(3)]],
    constant BlockOpParams& p    [[buffer(4)]],
    uint                    tid  [[thread_index_in_threadgroup]],
    uint                    sg   [[simdgroup_index_in_threadgroup]],
    uint                    lane [[thread_index_in_simdgroup]]
) {
    const uint d4 = p.D >> 2;
    device const half4* x4 = reinterpret_cast<device const half4*>(X);
    device const half4* w4 = reinterpret_cast<device const half4*>(W);
    device half4*       o4 = reinterpret_cast<device half4*>(Out);

    float sum_sq = 0.0f;
    for (uint i = tid; i < d4; i += 128u) {
        const float4 xv = float4(x4[i]);
        sum_sq += dot(xv, xv);
    }
    threadgroup float sg_red[4];
    float sv = simd_sum(sum_sq);
    if (lane == 0u) sg_red[sg] = sv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        const float mean_sq = (sg_red[0] + sg_red[1] + sg_red[2] + sg_red[3]) / float(p.D);
        sg_red[0] = (mean_sq + p.eps > 0.0f) ? rsqrt(mean_sq + p.eps) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = sg_red[0];

    float sx = 0.0f;
    for (uint i = tid; i < d4; i += 128u) {
        const float4 ov = float4(x4[i]) * inv_rms * float4(w4[i]);
        const half4 oh = half4(ov);
        o4[i] = oh;
        sx += (float(oh.x) + float(oh.y)) + (float(oh.z) + float(oh.w));
    }
    sv = simd_sum(sx);
    if (lane == 0u) sg_red[sg] = sv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) aux[0] = (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3]);
}

kernel void fused_add_rmsnorm_m1(
    device half*            Y    [[buffer(0)]],
    device const half*      R    [[buffer(1)]],
    device const half*      W    [[buffer(2)]],
    device half*            Out  [[buffer(3)]],
    device float*           aux  [[buffer(4)]],
    constant BlockOpParams& p    [[buffer(5)]],
    uint                    tid  [[thread_index_in_threadgroup]],
    uint                    sg   [[simdgroup_index_in_threadgroup]],
    uint                    lane [[thread_index_in_simdgroup]]
) {
    const uint d4 = p.D >> 2;
    device half4*       y4 = reinterpret_cast<device half4*>(Y);
    device const half4* r4 = reinterpret_cast<device const half4*>(R);
    device const half4* w4 = reinterpret_cast<device const half4*>(W);
    device half4*       o4 = reinterpret_cast<device half4*>(Out);

    float sum_sq = 0.0f;
    for (uint i = tid; i < d4; i += 128u) {
        const float4 s = float4(y4[i]) + float4(r4[i]);
        y4[i] = half4(s);
        sum_sq += dot(s, s);
    }
    threadgroup float sg_red[4];
    float sv = simd_sum(sum_sq);
    if (lane == 0u) sg_red[sg] = sv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        const float mean_sq = (sg_red[0] + sg_red[1] + sg_red[2] + sg_red[3]) / float(p.D);
        sg_red[0] = (mean_sq + p.eps > 0.0f) ? rsqrt(mean_sq + p.eps) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = sg_red[0];

    float sx = 0.0f;
    for (uint i = tid; i < d4; i += 128u) {
        const float4 ov = float4(y4[i]) * inv_rms * float4(w4[i]);
        const half4 oh = half4(ov);
        o4[i] = oh;
        sx += (float(oh.x) + float(oh.y)) + (float(oh.z) + float(oh.w));
    }
    sv = simd_sum(sx);
    if (lane == 0u) sg_red[sg] = sv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) aux[0] = (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3]);
}

// 512 threads, float4 reg[4] (no 30 KB threadgroup buf, D_ff <= 8192)
kernel void ffn_act_subnorm_m1(
    device const half*         GU   [[buffer(0)]],
    device const half*         W    [[buffer(1)]],
    device half*               Out  [[buffer(2)]],
    device float*              aux  [[buffer(3)]],
    constant FfnSubNormParams& p    [[buffer(4)]],
    uint                       tid  [[thread_index_in_threadgroup]],
    uint                       sg   [[simdgroup_index_in_threadgroup]],
    uint                       lane [[thread_index_in_simdgroup]]
) {
    const uint d4 = p.D_ff >> 2;
    device const half4* g4 = reinterpret_cast<device const half4*>(GU);
    device const half4* u4 = reinterpret_cast<device const half4*>(GU + p.D_ff);
    device const half4* w4 = reinterpret_cast<device const half4*>(W);
    device half4*       o4 = reinterpret_cast<device half4*>(Out);

    float4 reg[4];
    threadgroup float sg_red[16];
    float local_max = 0.0f;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
        const uint i = k * 512u + tid;
        float4 v = float4(0.0f);
        if (i < d4) {
            const float4 gv = float4(g4[i]);
            const float4 uv = float4(u4[i]);
            const float4 av = (p.act_mode == 0u)
                ? (gv / (1.0f + exp(-gv)))
                : (max(gv, 0.0f) * max(gv, 0.0f));
            v = av * uv;
            local_max = max(local_max, max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w))));
        }
        reg[k] = v;
    }
    float mv = simd_max(local_max);
    if (lane == 0u) sg_red[sg] = mv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float m = 0.0f;
        for (uint s = 0u; s < 16u; ++s) m = max(m, sg_red[s]);
        sg_red[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float amax = sg_red[0];
    const float inv_amax = (amax > 0.0f) ? (1.0f / amax) : 0.0f;

    float sum_sq = 0.0f;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
        const float4 vn = reg[k] * inv_amax;
        sum_sq += dot(vn, vn);
    }
    float sv = simd_sum(sum_sq);
    if (lane == 0u) sg_red[sg] = sv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint s = 0u; s < 16u; ++s) tot += sg_red[s];
        const float mean_sq = tot / float(p.D_ff);
        sg_red[0] = (amax > 0.0f) ? (inv_amax * rsqrt(mean_sq + p.eps * inv_amax * inv_amax)) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = sg_red[0];

    float sx = 0.0f;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
        const uint i = k * 512u + tid;
        if (i < d4) {
            const float4 ov = reg[k] * inv_rms * float4(w4[i]);
            const half4 oh = half4(ov);
            o4[i] = oh;
            sx += (float(oh.x) + float(oh.y)) + (float(oh.z) + float(oh.w));
        }
    }
    sv = simd_sum(sx);
    if (lane == 0u) sg_red[sg] = sv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint s = 0u; s < 16u; ++s) tot += sg_red[s];
        aux[0] = tot;
    }
}


// -----------------------------------------------------------------------------
// 19. Fused RoPE + KV-cache + GQA M==1 (D==128) + SubLN partial stats (aux[1+h], aux[33+h])
// -----------------------------------------------------------------------------
kernel void fused_rope_kv_gqa_subln_m1(
    device const half*   QKV     [[buffer(0)]],
    device half*         K_cache [[buffer(1)]],
    device half*         V_cache [[buffer(2)]],
    device half*         O       [[buffer(3)]],
    device const half*   w_sub   [[buffer(4)]], // [q_dim] attn_sub_norm weight
    device float*        aux     [[buffer(5)]], // aux[1+h] = head_ss, aux[33+h] = head_xsum
    constant AttnParams& p       [[buffer(6)]],
    constant float&      theta   [[buffer(7)]],
    uint                 h       [[threadgroup_position_in_grid]],
    uint                 tid     [[thread_index_in_threadgroup]],
    uint                 lane    [[thread_index_in_simdgroup]],
    uint                 sgid    [[simdgroup_index_in_threadgroup]]
) {
    if (h >= p.n_heads || p.head_dim != 128u) return;
    const uint D        = 128u;
    const uint half_dim = 64u;
    const uint q_dim    = p.n_heads * D;
    const uint kv_dim   = p.n_kv_heads * D;
    const uint kv_group = p.n_heads / p.n_kv_heads;
    const uint kv_h     = h / kv_group;
    const uint pos      = p.pos_offset;
    const float scale_log2e = p.scale * 1.4426950408889634f;

    threadgroup half  q_tg[128];
    threadgroup half  k_cur[128];
    threadgroup half  v_cur[128];
    threadgroup float sg_m[4];
    threadgroup float sg_l[4];
    threadgroup float sg_acc[4 * 128];

    if (tid < half_dim) {
        const float freq = float(pos) * pow(theta, (-2.0f / 128.0f) * float(tid));
        float c, s = sincos(freq, c);

        device const half* q_src = QKV + h * D;
        const float q0 = float(q_src[tid]);
        const float q1 = float(q_src[tid + half_dim]);
        q_tg[tid]            = half(q0 * c - q1 * s);
        q_tg[tid + half_dim] = half(q0 * s + q1 * c);

        device const half* k_src = QKV + q_dim + kv_h * D;
        const float k0 = float(k_src[tid]);
        const float k1 = float(k_src[tid + half_dim]);
        const half kr0 = half(k0 * c - k1 * s);
        const half kr1 = half(k0 * s + k1 * c);
        k_cur[tid]            = kr0;
        k_cur[tid + half_dim] = kr1;

        device const half* v_src = QKV + q_dim + kv_dim + kv_h * D;
        const half vr0 = v_src[tid];
        const half vr1 = v_src[tid + half_dim];
        v_cur[tid]            = vr0;
        v_cur[tid + half_dim] = vr1;

        if ((h % kv_group) == 0u && pos < p.max_seq) {
            const ulong dst_o = (ulong(pos) * ulong(p.n_kv_heads) + ulong(kv_h)) * D;
            K_cache[dst_o + tid]            = kr0;
            K_cache[dst_o + tid + half_dim] = kr1;
            V_cache[dst_o + tid]            = vr0;
            V_cache[dst_o + tid + half_dim] = vr1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float4 qr = float4(reinterpret_cast<threadgroup const half4*>(q_tg)[lane]) * scale_log2e;
    device const half* k_base = K_cache + ulong(kv_h) * D;
    device const half* v_base = V_cache + ulong(kv_h) * D;

    float4 acc = float4(0.0f);
    float m_i = -INFINITY;
    float l_i = 0.0f;
    const uint past_len = min(pos, p.max_seq);
    for (uint t = sgid; t < past_len; t += 4u) {
        device const half4* k4 = reinterpret_cast<device const half4*>(k_base + ulong(t) * kv_dim);
        device const half4* v4 = reinterpret_cast<device const half4*>(v_base + ulong(t) * kv_dim);
        const float score = simd_sum(dot(qr, float4(k4[lane])));
        const float m_new = max(m_i, score);
        const float alpha = (l_i == 0.0f) ? 0.0f : exp2(m_i - m_new);
        const float p_val = exp2(score - m_new);
        l_i = l_i * alpha + p_val;
        m_i = m_new;
        acc = acc * alpha + p_val * float4(v4[lane]);
    }
    if (sgid == 0u && pos < p.max_seq) {
        const float4 kc = float4(reinterpret_cast<threadgroup const half4*>(k_cur)[lane]);
        const float4 vc = float4(reinterpret_cast<threadgroup const half4*>(v_cur)[lane]);
        const float score = simd_sum(dot(qr, kc));
        const float m_new = max(m_i, score);
        const float alpha = (l_i == 0.0f) ? 0.0f : exp2(m_i - m_new);
        const float p_val = exp2(score - m_new);
        l_i = l_i * alpha + p_val;
        m_i = m_new;
        acc = acc * alpha + p_val * vc;
    }

    if (lane == 0u) { sg_m[sgid] = m_i; sg_l[sgid] = l_i; }
    reinterpret_cast<threadgroup float4*>(sg_acc)[sgid * 32u + lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        const float g_m = max(max(sg_m[0], sg_m[1]), max(sg_m[2], sg_m[3]));
        const float w0 = (sg_l[0] > 0.0f) ? exp2(sg_m[0] - g_m) : 0.0f;
        const float w1 = (sg_l[1] > 0.0f) ? exp2(sg_m[1] - g_m) : 0.0f;
        const float w2 = (sg_l[2] > 0.0f) ? exp2(sg_m[2] - g_m) : 0.0f;
        const float w3 = (sg_l[3] > 0.0f) ? exp2(sg_m[3] - g_m) : 0.0f;
        const float g_l = w0 * sg_l[0] + w1 * sg_l[1] + w2 * sg_l[2] + w3 * sg_l[3];
        const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
        threadgroup float4* s4 = reinterpret_cast<threadgroup float4*>(sg_acc);
        const float4 o = (w0 * s4[lane] + w1 * s4[32u + lane] + w2 * s4[64u + lane] + w3 * s4[96u + lane]) * inv_l;
        const float ss = simd_sum(dot(o, o));
        device const half4* ws4 = reinterpret_cast<device const half4*>(w_sub + ulong(h) * D);
        const half4 owh = half4(o * float4(ws4[lane]));
        reinterpret_cast<device half4*>(O + ulong(h) * D)[lane] = owh;
        const float xs = simd_sum((float(owh.x) + float(owh.y)) + (float(owh.z) + float(owh.w)));
        if (lane == 0u) {
            aux[1u + h]  = ss;
            aux[33u + h] = xs;
        }
    }
}

// -----------------------------------------------------------------------------
// 20. Zero-subtract Q4 LM Head + TG Argmax (subtracts 8.0f * xsum[0] once at epilogue)
// -----------------------------------------------------------------------------
kernel void lm_head_gemv_q4_argmax_nosx(
    device const half*  x       [[buffer(0)]],
    device const uint4* W_q4    [[buffer(1)]],
    device const half*  scales  [[buffer(2)]],
    device const float* xsum    [[buffer(3)]],
    device float*       tg_vals [[buffer(4)]],
    device uint*        tg_idxs [[buffer(5)]],
    constant uint2&     vp      [[buffer(6)]],
    uint                tid     [[thread_index_in_threadgroup]],
    uint                sg_id   [[simdgroup_index_in_threadgroup]],
    uint                lane    [[thread_index_in_simdgroup]],
    uint                tg_id   [[threadgroup_position_in_grid]]
) {
    const uint row_in_sg = lane >> 3;
    const uint sl        = lane & 7u;
    const uint v         = tg_id * 16u + sg_id * 4u + row_in_sg;
    const uint V         = vp.x;
    const uint D         = vp.y;

    float sum = -INFINITY;
    if (v < V) {
        const uint d32 = D >> 5;
        device const half4* x4 = reinterpret_cast<device const half4*>(x);
        device const uint4* w4 = W_q4 + ulong(v) * d32;
        half4 h0 = half4(0.0h), h1 = half4(0.0h);
        for (uint i = sl; i < d32; i += 8u) {
            const uint4 raw = w4[i];
            device const half4* xp = x4 + i * 8u;
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 4u; ++c) {
                const uint u = raw[c];
                h0 = fma(half4(as_type<uchar4>(u & 0x0F0F0F0Fu)), xp[c * 2u + 0u], h0);
                h1 = fma(half4(as_type<uchar4>((u >> 4) & 0x0F0F0F0Fu)), xp[c * 2u + 1u], h1);
            }
        }
        const half4 d = h0 + h1;
        float acc = float(d.x + d.y) + float(d.z + d.w);
        acc += simd_shuffle_xor(acc, 4u);
        acc += simd_shuffle_xor(acc, 2u);
        acc += simd_shuffle_xor(acc, 1u);
        sum = (acc - 8.0f * xsum[0]) * float(scales[v]);
    }

    threadgroup float s_v[16];
    threadgroup uint  s_i[16];
    if (sl == 0u) {
        s_v[sg_id * 4u + row_in_sg] = sum;
        s_i[sg_id * 4u + row_in_sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = s_v[0];
        uint  bi = s_i[0];
        for (uint r = 1u; r < 16u; ++r) {
            if (s_v[r] > bv || (s_v[r] == bv && s_i[r] < bi)) {
                bv = s_v[r];
                bi = s_i[r];
            }
        }
        tg_vals[tg_id] = bv;
        tg_idxs[tg_id] = bi;
    }
}


// -----------------------------------------------------------------------------
// 21. Group-128 symmetric ternary 2-bit Embedding & LM Head (Ternary-Bonsai)
//     SWAR uint32 order: (u >> (2*j)) & 0x03030303u maps directly to xp[c*4+j].
// -----------------------------------------------------------------------------
kernel void embed_lookup_2bit_g128(
    device const uint*  ids    [[buffer(0)]], // [M]
    device const uint*  W_q2   [[buffer(1)]], // [V, D/16] SWAR 2-bit
    device const half*  scales [[buffer(2)]], // [V, D/128] FP16
    device half*        Out    [[buffer(3)]], // [M, D]
    constant uint4&     ep     [[buffer(4)]], // .x=M, .y=D, .z=V
    uint2               gid    [[thread_position_in_grid]]
) {
    const uint g = gid.x; // 1 thread per 16-weight uint32
    const uint m = gid.y;
    const uint M = ep.x, D = ep.y, V = ep.z;
    const uint d16 = D >> 4;
    if (m >= M || g >= d16) return;
    const uint tid_tok = min(ids[m], V - 1u);
    const uint u = W_q2[ulong(tid_tok) * d16 + g];
    const half s = scales[ulong(tid_tok) * (D >> 7) + (g >> 3)];
    device half4* o4 = reinterpret_cast<device half4*>(Out + ulong(m) * D + g * 16u);
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        const half4 q = half4(as_type<uchar4>((u >> (2u * j)) & 0x03030303u)) - 1.0h;
        o4[j] = q * s;
    }
}

kernel void lm_head_gemv_2bit_g128(
    device const half*  x      [[buffer(0)]], // [D]
    device const uint4* W_q2   [[buffer(1)]], // [V, D/64] uint4
    device const half*  scales [[buffer(2)]], // [V, D/128] half
    device float*       logits [[buffer(3)]], // [V]
    constant uint2&     vp     [[buffer(4)]], // .x=V, .y=D
    uint                sg_id  [[simdgroup_index_in_threadgroup]],
    uint                lane   [[thread_index_in_simdgroup]],
    uint                tg_id  [[threadgroup_position_in_grid]]
) {
    const uint v = tg_id * 4u + sg_id;
    const uint V = vp.x, D = vp.y;
    if (v >= V) return;
    const uint num_g = D >> 7;
    device const half4* x4 = reinterpret_cast<device const half4*>(x);
    device const uint4* w4 = W_q2 + ulong(v) * (num_g * 2u);
    device const half*  sr = scales + ulong(v) * num_g;
    float acc = 0.0f;
    for (uint g = lane; g < num_g; g += 32u) {
        const uint4 r0 = w4[g * 2u + 0u];
        const uint4 r1 = w4[g * 2u + 1u];
        device const half4* xp = x4 + g * 32u;
        half4 h0 = half4(0.0h), h1 = half4(0.0h), sx = half4(0.0h);
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            const uint u0 = r0[c];
            const half4 x0 = xp[c*4+0], x1 = xp[c*4+1], x2 = xp[c*4+2], x3 = xp[c*4+3];
            h0 = fma(half4(as_type<uchar4>((u0 >> 0) & 0x03030303u)), x0, h0);
            h1 = fma(half4(as_type<uchar4>((u0 >> 2) & 0x03030303u)), x1, h1);
            h0 = fma(half4(as_type<uchar4>((u0 >> 4) & 0x03030303u)), x2, h0);
            h1 = fma(half4(as_type<uchar4>((u0 >> 6) & 0x03030303u)), x3, h1);
            sx += (x0 + x1) + (x2 + x3);
        }
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            const uint u1 = r1[c];
            const half4 x0 = xp[16+c*4+0], x1 = xp[16+c*4+1], x2 = xp[16+c*4+2], x3 = xp[16+c*4+3];
            h0 = fma(half4(as_type<uchar4>((u1 >> 0) & 0x03030303u)), x0, h0);
            h1 = fma(half4(as_type<uchar4>((u1 >> 2) & 0x03030303u)), x1, h1);
            h0 = fma(half4(as_type<uchar4>((u1 >> 4) & 0x03030303u)), x2, h0);
            h1 = fma(half4(as_type<uchar4>((u1 >> 6) & 0x03030303u)), x3, h1);
            sx += (x0 + x1) + (x2 + x3);
        }
        const half4 d = (h0 + h1) - sx;
        acc += (float(d.x + d.y) + float(d.z + d.w)) * float(sr[g]);
    }
    const float sum = simd_sum(acc);
    if (lane == 0u) logits[v] = sum;
}

// Multi-row LM head: reads vocabulary weights ONCE for M activation rows (M <= 8 per pass).
// Per-row arithmetic matches lm_head_gemv_2bit_g128 exactly; writes float logits [M, V].
struct LmHeadMG128Params {
    uint M;
    uint V;
    uint D;
    uint pad;
};

// Compile-time-M variant: weight unpack/masks computed once and shared across all M rows.
// Per-row accumulation order is identical to lm_head_gemv_2bit_g128 (bit-exact logits).
template <uint MT>
inline void lm_head_g128_mt_impl(
    device const half*   x,
    device const uint4*  W_q2,
    device const half*   scales,
    device float*        logits,
    constant LmHeadMG128Params& p,
    uint v,
    uint lane
) {
    const uint V = p.V, D = p.D;
    const uint num_g = D >> 7;
    const uint stride4 = num_g * 32u;
    device const half4* x4 = reinterpret_cast<device const half4*>(x);
    device const uint4* w4 = W_q2 + ulong(v) * (num_g * 2u);
    device const half*  sr = scales + ulong(v) * num_g;
    float acc[MT];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < MT; ++m) acc[m] = 0.0f;
    for (uint g = lane; g < num_g; g += 32u) {
        const uint4 r0 = w4[g * 2u + 0u];
        const uint4 r1 = w4[g * 2u + 1u];
        const float sg = float(sr[g]);
        half4 h0[MT], h1[MT], sx[MT];
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < MT; ++m) { h0[m] = half4(0.0h); h1[m] = half4(0.0h); sx[m] = half4(0.0h); }
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            const uint u0 = r0[c];
            const half4 a0 = half4(as_type<uchar4>((u0 >> 0u) & 0x03030303u));
            const half4 a1 = half4(as_type<uchar4>((u0 >> 2u) & 0x03030303u));
            const half4 a2 = half4(as_type<uchar4>((u0 >> 4u) & 0x03030303u));
            const half4 a3 = half4(as_type<uchar4>((u0 >> 6u) & 0x03030303u));
            #pragma clang loop unroll(full)
            for (uint m = 0u; m < MT; ++m) {
                device const half4* xp = x4 + ulong(m) * stride4 + g * 32u + c * 4u;
                const half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                h0[m] = fma(a0, x0, h0[m]);
                h1[m] = fma(a1, x1, h1[m]);
                h0[m] = fma(a2, x2, h0[m]);
                h1[m] = fma(a3, x3, h1[m]);
                sx[m] += (x0 + x1) + (x2 + x3);
            }
        }
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            const uint u1 = r1[c];
            const half4 a0 = half4(as_type<uchar4>((u1 >> 0u) & 0x03030303u));
            const half4 a1 = half4(as_type<uchar4>((u1 >> 2u) & 0x03030303u));
            const half4 a2 = half4(as_type<uchar4>((u1 >> 4u) & 0x03030303u));
            const half4 a3 = half4(as_type<uchar4>((u1 >> 6u) & 0x03030303u));
            #pragma clang loop unroll(full)
            for (uint m = 0u; m < MT; ++m) {
                device const half4* xp = x4 + ulong(m) * stride4 + g * 32u + 16u + c * 4u;
                const half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                h0[m] = fma(a0, x0, h0[m]);
                h1[m] = fma(a1, x1, h1[m]);
                h0[m] = fma(a2, x2, h0[m]);
                h1[m] = fma(a3, x3, h1[m]);
                sx[m] += (x0 + x1) + (x2 + x3);
            }
        }
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < MT; ++m) {
            const half4 d = (h0[m] + h1[m]) - sx[m];
            acc[m] += (float(d.x + d.y) + float(d.z + d.w)) * sg;
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < MT; ++m) {
        const float sum = simd_sum(acc[m]);
        if (lane == 0u) logits[ulong(m) * ulong(V) + v] = sum;
    }
}

#define DEF_LM_HEAD_MT(NAME, MT)                                                            \
kernel void NAME(                                                                           \
    device const half*      x      [[buffer(0)]],                                           \
    device const uint4*     W_q2   [[buffer(1)]],                                           \
    device const half*      scales [[buffer(2)]],                                           \
    device float*           logits [[buffer(3)]],                                           \
    constant LmHeadMG128Params& p [[buffer(4)]],                                            \
    uint                    sg_id  [[simdgroup_index_in_threadgroup]],                       \
    uint                    lane   [[thread_index_in_simdgroup]],                            \
    uint                    tg_id  [[threadgroup_position_in_grid]]                          \
) {                                                                                         \
    const uint v = tg_id * 4u + sg_id;                                                      \
    if (v >= p.V) return;                                                                    \
    lm_head_g128_mt_impl<MT>(x, W_q2, scales, logits, p, v, lane);                          \
}

DEF_LM_HEAD_MT(lm_head_gemv_2bit_g128_m2, 2u)
DEF_LM_HEAD_MT(lm_head_gemv_2bit_g128_m3, 3u)
DEF_LM_HEAD_MT(lm_head_gemv_2bit_g128_m4, 4u)
DEF_LM_HEAD_MT(lm_head_gemv_2bit_g128_m5, 5u)
#undef DEF_LM_HEAD_MT

kernel void lm_head_gemv_2bit_g128_m(
    device const half*      x      [[buffer(0)]], // [M, D]
    device const uint4*     W_q2   [[buffer(1)]], // [V, D/64] uint4
    device const half*      scales [[buffer(2)]], // [V, D/128] half
    device float*           logits [[buffer(3)]], // [M, V]
    constant LmHeadMG128Params& p [[buffer(4)]],
    uint                    sg_id  [[simdgroup_index_in_threadgroup]],
    uint                    lane   [[thread_index_in_simdgroup]],
    uint                    tg_id  [[threadgroup_position_in_grid]]
) {
    const uint v = tg_id * 4u + sg_id;
    const uint V = p.V, D = p.D;
    if (v >= V) return;
    const uint num_g = D >> 7;
    const uint stride4 = num_g * 32u; // half4 elements per activation row
    device const half4*  x4 = reinterpret_cast<device const half4*>(x);
    device const uint4*  w4 = W_q2 + ulong(v) * (num_g * 2u);
    device const half*   sr = scales + ulong(v) * num_g;
    for (uint mb = 0u; mb < p.M; mb += 8u) {
        const uint mc = min(8u, p.M - mb);
        float acc[8];
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < 8u; ++m) acc[m] = 0.0f;
        for (uint g = lane; g < num_g; g += 32u) {
            const uint4 r0 = w4[g * 2u + 0u];
            const uint4 r1 = w4[g * 2u + 1u];
            const float sg = float(sr[g]);
            #pragma clang loop unroll(full)
            for (uint m = 0u; m < 8u; ++m) {
                if (m < mc) {
                    device const half4* xp = x4 + (mb + m) * stride4 + g * 32u;
                    half4 h0 = half4(0.0h), h1 = half4(0.0h), sx = half4(0.0h);
                    #pragma clang loop unroll(full)
                    for (uint c = 0u; c < 4u; ++c) {
                        const uint u0 = r0[c];
                        const half4 x0 = xp[c*4+0], x1 = xp[c*4+1], x2 = xp[c*4+2], x3 = xp[c*4+3];
                        h0 = fma(half4(as_type<uchar4>((u0 >> 0) & 0x03030303u)), x0, h0);
                        h1 = fma(half4(as_type<uchar4>((u0 >> 2) & 0x03030303u)), x1, h1);
                        h0 = fma(half4(as_type<uchar4>((u0 >> 4) & 0x03030303u)), x2, h0);
                        h1 = fma(half4(as_type<uchar4>((u0 >> 6) & 0x03030303u)), x3, h1);
                        sx += (x0 + x1) + (x2 + x3);
                    }
                    #pragma clang loop unroll(full)
                    for (uint c = 0u; c < 4u; ++c) {
                        const uint u1 = r1[c];
                        const half4 x0 = xp[16+c*4+0], x1 = xp[16+c*4+1], x2 = xp[16+c*4+2], x3 = xp[16+c*4+3];
                        h0 = fma(half4(as_type<uchar4>((u1 >> 0) & 0x03030303u)), x0, h0);
                        h1 = fma(half4(as_type<uchar4>((u1 >> 2) & 0x03030303u)), x1, h1);
                        h0 = fma(half4(as_type<uchar4>((u1 >> 4) & 0x03030303u)), x2, h0);
                        h1 = fma(half4(as_type<uchar4>((u1 >> 6) & 0x03030303u)), x3, h1);
                        sx += (x0 + x1) + (x2 + x3);
                    }
                    const half4 d = (h0 + h1) - sx;
                    acc[m] += (float(d.x + d.y) + float(d.z + d.w)) * sg;
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < 8u; ++m) {
            if (m < mc) {
                const float sum = simd_sum(acc[m]);
                if (lane == 0u) logits[ulong(mb + m) * ulong(V) + v] = sum;
            }
        }
    }
}

kernel void lm_head_gemv_2bit_g128_argmax(
    device const half*  x       [[buffer(0)]],
    device const uint4* W_q2    [[buffer(1)]],
    device const half*  scales  [[buffer(2)]],
    device float*       tg_vals [[buffer(3)]],
    device uint*        tg_idxs [[buffer(4)]],
    constant uint2&     vp      [[buffer(5)]], // .x=V, .y=D
    uint                tid     [[thread_index_in_threadgroup]],
    uint                sg_id   [[simdgroup_index_in_threadgroup]],
    uint                lane    [[thread_index_in_simdgroup]],
    uint                tg_id   [[threadgroup_position_in_grid]]
) {
    const uint row_in_sg = lane >> 3;
    const uint sl        = lane & 7u;
    const uint v         = tg_id * 16u + sg_id * 4u + row_in_sg;
    const uint V         = vp.x, D = vp.y;
    float sum = -INFINITY;
    if (v < V) {
        const uint num_g = D >> 7;
        device const half4* x4 = reinterpret_cast<device const half4*>(x);
        device const uint4* w4 = W_q2 + ulong(v) * (num_g * 2u);
        device const half*  sr = scales + ulong(v) * num_g;
        float acc = 0.0f;
        for (uint g = sl; g < num_g; g += 8u) {
            const uint4 r0 = w4[g * 2u + 0u];
            const uint4 r1 = w4[g * 2u + 1u];
            device const half4* xp = x4 + g * 32u;
            half4 h0 = half4(0.0h), h1 = half4(0.0h), sx = half4(0.0h);
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 4u; ++c) {
                const uint u0 = r0[c];
                const half4 x0 = xp[c*4+0], x1 = xp[c*4+1], x2 = xp[c*4+2], x3 = xp[c*4+3];
                h0 = fma(half4(as_type<uchar4>((u0 >> 0) & 0x03030303u)), x0, h0);
                h1 = fma(half4(as_type<uchar4>((u0 >> 2) & 0x03030303u)), x1, h1);
                h0 = fma(half4(as_type<uchar4>((u0 >> 4) & 0x03030303u)), x2, h0);
                h1 = fma(half4(as_type<uchar4>((u0 >> 6) & 0x03030303u)), x3, h1);
                sx += (x0 + x1) + (x2 + x3);
            }
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 4u; ++c) {
                const uint u1 = r1[c];
                const half4 x0 = xp[16+c*4+0], x1 = xp[16+c*4+1], x2 = xp[16+c*4+2], x3 = xp[16+c*4+3];
                h0 = fma(half4(as_type<uchar4>((u1 >> 0) & 0x03030303u)), x0, h0);
                h1 = fma(half4(as_type<uchar4>((u1 >> 2) & 0x03030303u)), x1, h1);
                h0 = fma(half4(as_type<uchar4>((u1 >> 4) & 0x03030303u)), x2, h0);
                h1 = fma(half4(as_type<uchar4>((u1 >> 6) & 0x03030303u)), x3, h1);
                sx += (x0 + x1) + (x2 + x3);
            }
            const half4 d = (h0 + h1) - sx;
            acc += (float(d.x + d.y) + float(d.z + d.w)) * float(sr[g]);
        }
        acc += simd_shuffle_xor(acc, 4u);
        acc += simd_shuffle_xor(acc, 2u);
        acc += simd_shuffle_xor(acc, 1u);
        sum = acc;
    }
    threadgroup float s_v[16];
    threadgroup uint  s_i[16];
    if (sl == 0u) { s_v[sg_id * 4u + row_in_sg] = sum; s_i[sg_id * 4u + row_in_sg] = v; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = s_v[0]; uint bi = s_i[0];
        for (uint r = 1u; r < 16u; ++r) {
            if (s_v[r] > bv || (s_v[r] == bv && s_i[r] < bi)) { bv = s_v[r]; bi = s_i[r]; }
        }
        tg_vals[tg_id] = bv; tg_idxs[tg_id] = bi;
    }
}


// -----------------------------------------------------------------------------
// 22. Qwen3 / Ternary-Bonsai QK-Norm + custom inv_freq RoPE + KV append (+ GQA M=1)
// -----------------------------------------------------------------------------
kernel void qknorm_rope_kv_append_f16(
    device half*         Q        [[buffer(0)]], // [M, n_heads * D] updated in-place
    device half*         K        [[buffer(1)]], // [M, n_kv_heads * D]
    device const half*   V        [[buffer(2)]], // [M, n_kv_heads * D]
    device half*         K_cache  [[buffer(3)]], // [max_seq, n_kv_heads * D]
    device half*         V_cache  [[buffer(4)]], // [max_seq, n_kv_heads * D]
    device const half*   q_norm_w [[buffer(5)]], // [D]
    device const half*   k_norm_w [[buffer(6)]], // [D]
    device const float*  inv_freq [[buffer(7)]], // [D/2]
    constant AttnParams& p        [[buffer(8)]],
    constant float&      eps      [[buffer(9)]],
    uint2                tgid     [[threadgroup_position_in_grid]],
    uint                 tid      [[thread_index_in_threadgroup]]
) {
    const uint h = tgid.x;
    const uint m = tgid.y;
    const uint D = p.head_dim;
    const uint half_d = D >> 1;
    if (m >= p.M || h >= (p.n_heads + p.n_kv_heads) || D > 128u) return;

    const bool is_q = (h < p.n_heads);
    const uint lh   = is_q ? h : (h - p.n_heads);
    const ulong off = (ulong(m) * ulong(is_q ? p.n_heads : p.n_kv_heads) + ulong(lh)) * D;
    device half*       src = is_q ? (Q + off) : (K + off);
    device const half* nw  = is_q ? q_norm_w : k_norm_w;

    threadgroup float buf[128];
    float ss = 0.0f;
    if (tid < half_d) {
        const float v0 = float(src[tid]);
        const float v1 = float(src[tid + half_d]);
        buf[tid]          = v0;
        buf[tid + half_d] = v1;
        ss = v0 * v0 + v1 * v1;
    }
    const float tot = simd_sum(ss); // half_d <= 64 -> 2 simdgroups max
    threadgroup float sg_ss[2];
    if ((tid & 31u) == 0u && (tid >> 5) < 2u) sg_ss[tid >> 5] = tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float full_ss = sg_ss[0] + (half_d > 32u ? sg_ss[1] : 0.0f);
    const float inv_rms = rsqrt(full_ss / float(D) + eps);

    if (tid < half_d) {
        const float x0 = buf[tid] * inv_rms * float(nw[tid]);
        const float x1 = buf[tid + half_d] * inv_rms * float(nw[tid + half_d]);
        const float freq = float(p.pos_offset + m) * inv_freq[tid];
        float c, s = sincos(freq, c);
        const half r0 = half(x0 * c - x1 * s);
        const half r1 = half(x0 * s + x1 * c);
        if (is_q) {
            src[tid]          = r0;
            src[tid + half_d] = r1;
        } else if (p.pos_offset + m < p.max_seq) {
            const ulong dst_o = (ulong(p.pos_offset + m) * ulong(p.n_kv_heads) + ulong(lh)) * D;
            K_cache[dst_o + tid]          = r0;
            K_cache[dst_o + tid + half_d] = r1;
            V_cache[dst_o + tid]          = V[off + tid];
            V_cache[dst_o + tid + half_d] = V[off + tid + half_d];
        }
    }
}

kernel void fused_qknorm_rope_kv_gqa_m1(
    device const half*   QKV      [[buffer(0)]],
    device half*         K_cache  [[buffer(1)]],
    device half*         V_cache  [[buffer(2)]],
    device half*         O        [[buffer(3)]],
    device const half*   q_norm_w [[buffer(4)]],
    device const half*   k_norm_w [[buffer(5)]],
    device const float*  inv_freq [[buffer(6)]],
    constant AttnParams& p        [[buffer(7)]],
    constant float&      eps      [[buffer(8)]],
    uint                 h        [[threadgroup_position_in_grid]],
    uint                 tid      [[thread_index_in_threadgroup]],
    uint                 lane     [[thread_index_in_simdgroup]],
    uint                 sgid     [[simdgroup_index_in_threadgroup]]
) {
    if (h >= p.n_heads || p.head_dim != 128u) return;
    const uint D = 128u, half_dim = 64u;
    const uint q_dim = p.n_heads * D, kv_dim = p.n_kv_heads * D;
    const uint kv_group = p.n_heads / p.n_kv_heads;
    const uint kv_h = h / kv_group;
    const uint pos = p.pos_offset;
    const float scale_log2e = p.scale * 1.4426950408889634f; // p.scale includes mscale^2!

    threadgroup half  q_tg[128], k_cur[128], v_cur[128];
    threadgroup float sg_m[4], sg_l[4], sg_acc[4 * 128];
    threadgroup float sg_qss[2], sg_kss[2];

    float q0 = 0.0f, q1 = 0.0f, k0 = 0.0f, k1 = 0.0f;
    if (tid < half_dim) {
        device const half* qs = QKV + h * D;
        device const half* ks = QKV + q_dim + kv_h * D;
        device const half* vs = QKV + q_dim + kv_dim + kv_h * D;
        q0 = float(qs[tid]); q1 = float(qs[tid + half_dim]);
        k0 = float(ks[tid]); k1 = float(ks[tid + half_dim]);
        const half vr0 = vs[tid], vr1 = vs[tid + half_dim];
        v_cur[tid] = vr0; v_cur[tid + half_dim] = vr1;
        if ((h % kv_group) == 0u && pos < p.max_seq) {
            const ulong dst_o = (ulong(pos) * ulong(p.n_kv_heads) + ulong(kv_h)) * D;
            V_cache[dst_o + tid] = vr0; V_cache[dst_o + tid + half_dim] = vr1;
        }
        const float qss = simd_sum(q0 * q0 + q1 * q1);
        const float kss = simd_sum(k0 * k0 + k1 * k1);
        if (lane == 0u) { sg_qss[sgid] = qss; sg_kss[sgid] = kss; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < half_dim) {
        const float q_inv = rsqrt((sg_qss[0] + sg_qss[1]) / 128.0f + eps);
        const float k_inv = rsqrt((sg_kss[0] + sg_kss[1]) / 128.0f + eps);
        q0 *= q_inv * float(q_norm_w[tid]); q1 *= q_inv * float(q_norm_w[tid + half_dim]);
        k0 *= k_inv * float(k_norm_w[tid]); k1 *= k_inv * float(k_norm_w[tid + half_dim]);
        const float freq = float(pos) * inv_freq[tid];
        float c, s = sincos(freq, c);
        q_tg[tid] = half(q0 * c - q1 * s); q_tg[tid + half_dim] = half(q0 * s + q1 * c);
        const half kr0 = half(k0 * c - k1 * s), kr1 = half(k0 * s + k1 * c);
        k_cur[tid] = kr0; k_cur[tid + half_dim] = kr1;
        if ((h % kv_group) == 0u && pos < p.max_seq) {
            const ulong dst_o = (ulong(pos) * ulong(p.n_kv_heads) + ulong(kv_h)) * D;
            K_cache[dst_o + tid] = kr0; K_cache[dst_o + tid + half_dim] = kr1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float4 qr = float4(reinterpret_cast<threadgroup const half4*>(q_tg)[lane]) * scale_log2e;
    device const half* k_base = K_cache + ulong(kv_h) * D;
    device const half* v_base = V_cache + ulong(kv_h) * D;
    float4 acc = float4(0.0f); float m_i = -INFINITY; float l_i = 0.0f;
    const uint past_len = min(pos, p.max_seq);
    for (uint t = sgid; t < past_len; t += 4u) {
        device const half4* k4 = reinterpret_cast<device const half4*>(k_base + ulong(t) * kv_dim);
        device const half4* v4 = reinterpret_cast<device const half4*>(v_base + ulong(t) * kv_dim);
        const float score = simd_sum(dot(qr, float4(k4[lane])));
        const float m_new = max(m_i, score);
        const float alpha = (l_i == 0.0f) ? 0.0f : exp2(m_i - m_new);
        const float p_val = exp2(score - m_new);
        l_i = l_i * alpha + p_val; m_i = m_new; acc = acc * alpha + p_val * float4(v4[lane]);
    }
    if (sgid == 0u && pos < p.max_seq) {
        const float4 kc = float4(reinterpret_cast<threadgroup const half4*>(k_cur)[lane]);
        const float4 vc = float4(reinterpret_cast<threadgroup const half4*>(v_cur)[lane]);
        const float score = simd_sum(dot(qr, kc));
        const float m_new = max(m_i, score);
        const float alpha = (l_i == 0.0f) ? 0.0f : exp2(m_i - m_new);
        const float p_val = exp2(score - m_new);
        l_i = l_i * alpha + p_val; m_i = m_new; acc = acc * alpha + p_val * vc;
    }
    if (lane == 0u) { sg_m[sgid] = m_i; sg_l[sgid] = l_i; }
    reinterpret_cast<threadgroup float4*>(sg_acc)[sgid * 32u + lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        const float g_m = max(max(sg_m[0], sg_m[1]), max(sg_m[2], sg_m[3]));
        const float w0 = (sg_l[0] > 0.0f) ? exp2(sg_m[0] - g_m) : 0.0f;
        const float w1 = (sg_l[1] > 0.0f) ? exp2(sg_m[1] - g_m) : 0.0f;
        const float w2 = (sg_l[2] > 0.0f) ? exp2(sg_m[2] - g_m) : 0.0f;
        const float w3 = (sg_l[3] > 0.0f) ? exp2(sg_m[3] - g_m) : 0.0f;
        const float g_l = w0 * sg_l[0] + w1 * sg_l[1] + w2 * sg_l[2] + w3 * sg_l[3];
        const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
        threadgroup float4* s4 = reinterpret_cast<threadgroup float4*>(sg_acc);
        const float4 o = (w0 * s4[lane] + w1 * s4[32u + lane] + w2 * s4[64u + lane] + w3 * s4[96u + lane]) * inv_l;
        reinterpret_cast<device half4*>(O + ulong(h) * D)[lane] = half4(o);
    }
}


// -----------------------------------------------------------------------------
// 23. Stage 4 MTLIndirectCommandBuffer (ICB) GPU-state kernels
//     state_buf[0] = current/next token_id, state_buf[1] = current pos
// -----------------------------------------------------------------------------
kernel void argmax_reduce_icb_f32(
    device const float* tg_vals   [[buffer(0)]],
    device const uint*  tg_idxs   [[buffer(1)]],
    device uint*        state_buf [[buffer(2)]],
    constant uint&      count     [[buffer(3)]],
    uint                tid       [[thread_index_in_threadgroup]]
) {
    float best_v = -INFINITY;
    uint  best_i = 0xFFFFFFFFu;
    for (uint i = tid; i < count; i += 256u) {
        const float val = tg_vals[i];
        const uint  idx = tg_idxs[i];
        if (val > best_v || (val == best_v && idx < best_i)) {
            best_v = val; best_i = idx;
        }
    }
    threadgroup float sg_v[8];
    threadgroup uint  sg_i[8];
    const uint sg = tid >> 5, lane = tid & 31u;
    for (uint off = 16u; off > 0u; off >>= 1) {
        const float ov = simd_shuffle_xor(best_v, off);
        const uint  oi = simd_shuffle_xor(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0u) { sg_v[sg] = best_v; sg_i[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float fv = sg_v[0]; uint fi = sg_i[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (sg_v[s] > fv || (sg_v[s] == fv && sg_i[s] < fi)) { fv = sg_v[s]; fi = sg_i[s]; }
        }
        state_buf[0] = fi;
        state_buf[1] += 1u;
    }
}

kernel void fused_rope_kv_gqa_subln_m1_icb(
    device const half*   QKV       [[buffer(0)]],
    device half*         K_cache   [[buffer(1)]],
    device half*         V_cache   [[buffer(2)]],
    device half*         O         [[buffer(3)]],
    device const half*   w_sub     [[buffer(4)]],
    device float*        aux       [[buffer(5)]],
    constant AttnParams& p         [[buffer(6)]],
    constant float&      theta     [[buffer(7)]],
    device const uint*   state_buf [[buffer(8)]],
    uint h [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sgid [[simdgroup_index_in_threadgroup]]
) {
    if (h >= p.n_heads || p.head_dim != 128u) return;
    const uint D = 128u, half_dim = 64u, q_dim = p.n_heads * D, kv_dim = p.n_kv_heads * D;
    const uint kv_group = p.n_heads / p.n_kv_heads, kv_h = h / kv_group;
    const uint pos = state_buf[1];
    const float scale_log2e = p.scale * 1.4426950408889634f;
    threadgroup half q_tg[128], k_cur[128], v_cur[128];
    threadgroup float sg_m[4], sg_l[4], sg_acc[4 * 128];
    if (tid < half_dim) {
        const float freq = float(pos) * pow(theta, (-2.0f / 128.0f) * float(tid));
        float c, s = sincos(freq, c);
        device const half* q_src = QKV + h * D;
        const float q0 = float(q_src[tid]), q1 = float(q_src[tid + half_dim]);
        q_tg[tid] = half(q0 * c - q1 * s); q_tg[tid + half_dim] = half(q0 * s + q1 * c);
        device const half* k_src = QKV + q_dim + kv_h * D;
        const float k0 = float(k_src[tid]), k1 = float(k_src[tid + half_dim]);
        const half kr0 = half(k0 * c - k1 * s), kr1 = half(k0 * s + k1 * c);
        k_cur[tid] = kr0; k_cur[tid + half_dim] = kr1;
        device const half* v_src = QKV + q_dim + kv_dim + kv_h * D;
        const half vr0 = v_src[tid], vr1 = v_src[tid + half_dim];
        v_cur[tid] = vr0; v_cur[tid + half_dim] = vr1;
        if ((h % kv_group) == 0u && pos < p.max_seq) {
            const ulong dst_o = (ulong(pos) * ulong(p.n_kv_heads) + ulong(kv_h)) * D;
            K_cache[dst_o + tid] = kr0; K_cache[dst_o + tid + half_dim] = kr1;
            V_cache[dst_o + tid] = vr0; V_cache[dst_o + tid + half_dim] = vr1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float4 qr = float4(reinterpret_cast<threadgroup const half4*>(q_tg)[lane]) * scale_log2e;
    device const half* k_base = K_cache + ulong(kv_h) * D;
    device const half* v_base = V_cache + ulong(kv_h) * D;
    float4 acc = float4(0.0f); float m_i = -INFINITY, l_i = 0.0f;
    const uint past_len = min(pos, p.max_seq);
    for (uint t = sgid; t < past_len; t += 4u) {
        device const half4* k4 = reinterpret_cast<device const half4*>(k_base + ulong(t) * kv_dim);
        device const half4* v4 = reinterpret_cast<device const half4*>(v_base + ulong(t) * kv_dim);
        const float score = simd_sum(dot(qr, float4(k4[lane])));
        const float m_new = max(m_i, score);
        const float alpha = (l_i == 0.0f) ? 0.0f : exp2(m_i - m_new);
        const float p_val = exp2(score - m_new);
        l_i = l_i * alpha + p_val; m_i = m_new; acc = acc * alpha + p_val * float4(v4[lane]);
    }
    if (sgid == 0u && pos < p.max_seq) {
        const float4 kc = float4(reinterpret_cast<threadgroup const half4*>(k_cur)[lane]);
        const float4 vc = float4(reinterpret_cast<threadgroup const half4*>(v_cur)[lane]);
        const float score = simd_sum(dot(qr, kc));
        const float m_new = max(m_i, score);
        const float alpha = (l_i == 0.0f) ? 0.0f : exp2(m_i - m_new);
        const float p_val = exp2(score - m_new);
        l_i = l_i * alpha + p_val; m_i = m_new; acc = acc * alpha + p_val * vc;
    }
    if (lane == 0u) { sg_m[sgid] = m_i; sg_l[sgid] = l_i; }
    reinterpret_cast<threadgroup float4*>(sg_acc)[sgid * 32u + lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        const float g_m = max(max(sg_m[0], sg_m[1]), max(sg_m[2], sg_m[3]));
        const float w0 = (sg_l[0] > 0.0f) ? exp2(sg_m[0] - g_m) : 0.0f;
        const float w1 = (sg_l[1] > 0.0f) ? exp2(sg_m[1] - g_m) : 0.0f;
        const float w2 = (sg_l[2] > 0.0f) ? exp2(sg_m[2] - g_m) : 0.0f;
        const float w3 = (sg_l[3] > 0.0f) ? exp2(sg_m[3] - g_m) : 0.0f;
        const float g_l = w0 * sg_l[0] + w1 * sg_l[1] + w2 * sg_l[2] + w3 * sg_l[3];
        const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
        threadgroup float4* s4 = reinterpret_cast<threadgroup float4*>(sg_acc);
        const float4 o = (w0 * s4[lane] + w1 * s4[32u + lane] + w2 * s4[64u + lane] + w3 * s4[96u + lane]) * inv_l;
        const float ss = simd_sum(dot(o, o));
        device const half4* ws4 = reinterpret_cast<device const half4*>(w_sub + ulong(h) * D);
        const half4 owh = half4(o * float4(ws4[lane]));
        reinterpret_cast<device half4*>(O + ulong(h) * D)[lane] = owh;
        const float xs = simd_sum((float(owh.x) + float(owh.y)) + (float(owh.z) + float(owh.w)));
        if (lane == 0u) { aux[1u + h] = ss; aux[33u + h] = xs; }
    }
}


kernel void fused_rope_kv_gqa_m1_icb(
    device const half*   QKV       [[buffer(0)]],
    device half*         K_cache   [[buffer(1)]],
    device half*         V_cache   [[buffer(2)]],
    device half*         O         [[buffer(3)]],
    constant AttnParams& p         [[buffer(4)]],
    constant float&      theta     [[buffer(5)]],
    device const uint*   state_buf [[buffer(6)]],
    uint h [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sgid [[simdgroup_index_in_threadgroup]]
) {
    if (h >= p.n_heads || p.head_dim != 128u) return;
    const uint D = 128u, half_dim = 64u, q_dim = p.n_heads * D, kv_dim = p.n_kv_heads * D;
    const uint kv_group = p.n_heads / p.n_kv_heads, kv_h = h / kv_group;
    const uint pos = state_buf[1];
    const float scale_log2e = p.scale * 1.4426950408889634f;
    threadgroup half q_tg[128], k_cur[128], v_cur[128];
    threadgroup float sg_m[4], sg_l[4], sg_acc[4 * 128];
    if (tid < half_dim) {
        const float freq = float(pos) * pow(theta, (-2.0f / 128.0f) * float(tid));
        float c, s = sincos(freq, c);
        device const half* q_src = QKV + h * D;
        const float q0 = float(q_src[tid]), q1 = float(q_src[tid + half_dim]);
        q_tg[tid] = half(q0 * c - q1 * s); q_tg[tid + half_dim] = half(q0 * s + q1 * c);
        device const half* k_src = QKV + q_dim + kv_h * D;
        const float k0 = float(k_src[tid]), k1 = float(k_src[tid + half_dim]);
        const half kr0 = half(k0 * c - k1 * s), kr1 = half(k0 * s + k1 * c);
        k_cur[tid] = kr0; k_cur[tid + half_dim] = kr1;
        device const half* v_src = QKV + q_dim + kv_dim + kv_h * D;
        const half vr0 = v_src[tid], vr1 = v_src[tid + half_dim];
        v_cur[tid] = vr0; v_cur[tid + half_dim] = vr1;
        if ((h % kv_group) == 0u && pos < p.max_seq) {
            const ulong dst_o = (ulong(pos) * ulong(p.n_kv_heads) + ulong(kv_h)) * D;
            K_cache[dst_o + tid] = kr0; K_cache[dst_o + tid + half_dim] = kr1;
            V_cache[dst_o + tid] = vr0; V_cache[dst_o + tid + half_dim] = vr1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float4 qr = float4(reinterpret_cast<threadgroup const half4*>(q_tg)[lane]) * scale_log2e;
    device const half* k_base = K_cache + ulong(kv_h) * D;
    device const half* v_base = V_cache + ulong(kv_h) * D;
    float4 acc = float4(0.0f); float m_i = -INFINITY, l_i = 0.0f;
    const uint past_len = min(pos, p.max_seq);
    for (uint t = sgid; t < past_len; t += 4u) {
        device const half4* k4 = reinterpret_cast<device const half4*>(k_base + ulong(t) * kv_dim);
        device const half4* v4 = reinterpret_cast<device const half4*>(v_base + ulong(t) * kv_dim);
        const float score = simd_sum(dot(qr, float4(k4[lane])));
        const float m_new = max(m_i, score);
        const float alpha = (l_i == 0.0f) ? 0.0f : exp2(m_i - m_new);
        const float p_val = exp2(score - m_new);
        l_i = l_i * alpha + p_val; m_i = m_new; acc = acc * alpha + p_val * float4(v4[lane]);
    }
    if (sgid == 0u && pos < p.max_seq) {
        const float4 kc = float4(reinterpret_cast<threadgroup const half4*>(k_cur)[lane]);
        const float4 vc = float4(reinterpret_cast<threadgroup const half4*>(v_cur)[lane]);
        const float score = simd_sum(dot(qr, kc));
        const float m_new = max(m_i, score);
        const float alpha = (l_i == 0.0f) ? 0.0f : exp2(m_i - m_new);
        const float p_val = exp2(score - m_new);
        l_i = l_i * alpha + p_val; m_i = m_new; acc = acc * alpha + p_val * vc;
    }
    if (lane == 0u) { sg_m[sgid] = m_i; sg_l[sgid] = l_i; }
    reinterpret_cast<threadgroup float4*>(sg_acc)[sgid * 32u + lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        const float g_m = max(max(sg_m[0], sg_m[1]), max(sg_m[2], sg_m[3]));
        const float w0 = (sg_l[0] > 0.0f) ? exp2(sg_m[0] - g_m) : 0.0f;
        const float w1 = (sg_l[1] > 0.0f) ? exp2(sg_m[1] - g_m) : 0.0f;
        const float w2 = (sg_l[2] > 0.0f) ? exp2(sg_m[2] - g_m) : 0.0f;
        const float w3 = (sg_l[3] > 0.0f) ? exp2(sg_m[3] - g_m) : 0.0f;
        const float g_l = w0 * sg_l[0] + w1 * sg_l[1] + w2 * sg_l[2] + w3 * sg_l[3];
        const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
        threadgroup float4* s4 = reinterpret_cast<threadgroup float4*>(sg_acc);
        const float4 o = (w0 * s4[lane] + w1 * s4[32u + lane] + w2 * s4[64u + lane] + w3 * s4[96u + lane]) * inv_l;
        reinterpret_cast<device half4*>(O + ulong(h) * D)[lane] = half4(o);
    }
}

kernel void fused_qknorm_rope_kv_gqa_m1_icb(
    device const half*   QKV       [[buffer(0)]],
    device half*         K_cache   [[buffer(1)]],
    device half*         V_cache   [[buffer(2)]],
    device half*         O         [[buffer(3)]],
    device const half*   q_norm_w  [[buffer(4)]],
    device const half*   k_norm_w  [[buffer(5)]],
    device const float*  inv_freq  [[buffer(6)]],
    constant AttnParams& p         [[buffer(7)]],
    constant float&      eps       [[buffer(8)]],
    device const uint*   state_buf [[buffer(9)]],
    uint h [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sgid [[simdgroup_index_in_threadgroup]]
) {
    if (h >= p.n_heads || p.head_dim != 128u) return;
    const uint D = 128u, half_dim = 64u, q_dim = p.n_heads * D, kv_dim = p.n_kv_heads * D;
    const uint kv_group = p.n_heads / p.n_kv_heads, kv_h = h / kv_group;
    const uint pos = state_buf[1];
    const float scale_log2e = p.scale * 1.4426950408889634f;
    threadgroup half q_tg[128], k_cur[128], v_cur[128];
    threadgroup float sg_m[4], sg_l[4], sg_acc[4 * 128], sg_qss[2], sg_kss[2];
    float q0 = 0.0f, q1 = 0.0f, k0 = 0.0f, k1 = 0.0f;
    if (tid < half_dim) {
        device const half* qs = QKV + h * D;
        device const half* ks = QKV + q_dim + kv_h * D;
        device const half* vs = QKV + q_dim + kv_dim + kv_h * D;
        q0 = float(qs[tid]); q1 = float(qs[tid + half_dim]);
        k0 = float(ks[tid]); k1 = float(ks[tid + half_dim]);
        const half vr0 = vs[tid], vr1 = vs[tid + half_dim];
        v_cur[tid] = vr0; v_cur[tid + half_dim] = vr1;
        if ((h % kv_group) == 0u && pos < p.max_seq) {
            const ulong dst_o = (ulong(pos) * ulong(p.n_kv_heads) + ulong(kv_h)) * D;
            V_cache[dst_o + tid] = vr0; V_cache[dst_o + tid + half_dim] = vr1;
        }
        const float qss = simd_sum(q0 * q0 + q1 * q1);
        const float kss = simd_sum(k0 * k0 + k1 * k1);
        if (lane == 0u) { sg_qss[sgid] = qss; sg_kss[sgid] = kss; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < half_dim) {
        const float q_inv = rsqrt((sg_qss[0] + sg_qss[1]) / 128.0f + eps);
        const float k_inv = rsqrt((sg_kss[0] + sg_kss[1]) / 128.0f + eps);
        q0 *= q_inv * float(q_norm_w[tid]); q1 *= q_inv * float(q_norm_w[tid + half_dim]);
        k0 *= k_inv * float(k_norm_w[tid]); k1 *= k_inv * float(k_norm_w[tid + half_dim]);
        const float freq = float(pos) * inv_freq[tid];
        float c, s = sincos(freq, c);
        q_tg[tid] = half(q0 * c - q1 * s); q_tg[tid + half_dim] = half(q0 * s + q1 * c);
        const half kr0 = half(k0 * c - k1 * s), kr1 = half(k0 * s + k1 * c);
        k_cur[tid] = kr0; k_cur[tid + half_dim] = kr1;
        if ((h % kv_group) == 0u && pos < p.max_seq) {
            const ulong dst_o = (ulong(pos) * ulong(p.n_kv_heads) + ulong(kv_h)) * D;
            K_cache[dst_o + tid] = kr0; K_cache[dst_o + tid + half_dim] = kr1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float4 qr = float4(reinterpret_cast<threadgroup const half4*>(q_tg)[lane]) * scale_log2e;
    device const half* k_base = K_cache + ulong(kv_h) * D;
    device const half* v_base = V_cache + ulong(kv_h) * D;
    float4 acc = float4(0.0f); float m_i = -INFINITY, l_i = 0.0f;
    const uint past_len = min(pos, p.max_seq);
    for (uint t = sgid; t < past_len; t += 4u) {
        device const half4* k4 = reinterpret_cast<device const half4*>(k_base + ulong(t) * kv_dim);
        device const half4* v4 = reinterpret_cast<device const half4*>(v_base + ulong(t) * kv_dim);
        const float score = simd_sum(dot(qr, float4(k4[lane])));
        const float m_new = max(m_i, score);
        const float alpha = (l_i == 0.0f) ? 0.0f : exp2(m_i - m_new);
        const float p_val = exp2(score - m_new);
        l_i = l_i * alpha + p_val; m_i = m_new; acc = acc * alpha + p_val * float4(v4[lane]);
    }
    if (sgid == 0u && pos < p.max_seq) {
        const float4 kc = float4(reinterpret_cast<threadgroup const half4*>(k_cur)[lane]);
        const float4 vc = float4(reinterpret_cast<threadgroup const half4*>(v_cur)[lane]);
        const float score = simd_sum(dot(qr, kc));
        const float m_new = max(m_i, score);
        const float alpha = (l_i == 0.0f) ? 0.0f : exp2(m_i - m_new);
        const float p_val = exp2(score - m_new);
        l_i = l_i * alpha + p_val; m_i = m_new; acc = acc * alpha + p_val * vc;
    }
    if (lane == 0u) { sg_m[sgid] = m_i; sg_l[sgid] = l_i; }
    reinterpret_cast<threadgroup float4*>(sg_acc)[sgid * 32u + lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        const float g_m = max(max(sg_m[0], sg_m[1]), max(sg_m[2], sg_m[3]));
        const float w0 = (sg_l[0] > 0.0f) ? exp2(sg_m[0] - g_m) : 0.0f;
        const float w1 = (sg_l[1] > 0.0f) ? exp2(sg_m[1] - g_m) : 0.0f;
        const float w2 = (sg_l[2] > 0.0f) ? exp2(sg_m[2] - g_m) : 0.0f;
        const float w3 = (sg_l[3] > 0.0f) ? exp2(sg_m[3] - g_m) : 0.0f;
        const float g_l = w0 * sg_l[0] + w1 * sg_l[1] + w2 * sg_l[2] + w3 * sg_l[3];
        const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
        threadgroup float4* s4 = reinterpret_cast<threadgroup float4*>(sg_acc);
        const float4 o = (w0 * s4[lane] + w1 * s4[32u + lane] + w2 * s4[64u + lane] + w3 * s4[96u + lane]) * inv_l;
        reinterpret_cast<device half4*>(O + ulong(h) * D)[lane] = half4(o);
    }
}

// -----------------------------------------------------------------------------
// 24. Stage 6 g128 NOSX producers + LM head (zero extra barrier, exact g128 sums)
// -----------------------------------------------------------------------------
kernel void rmsnorm_m1_g128(
    device const half*    X       [[buffer(0)]],
    device const half*    W       [[buffer(1)]],
    device half*          Out     [[buffer(2)]],
    device float*         grp_sum [[buffer(3)]],
    constant BlockOpParams& p     [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint ln  [[thread_index_in_simdgroup]]
) {
    const uint d4 = p.D >> 2, ng = p.D >> 7;
    device const half4* x4 = reinterpret_cast<device const half4*>(X);
    device const half4* w4 = reinterpret_cast<device const half4*>(W);
    device half4*       o4 = reinterpret_cast<device half4*>(Out);
    float ss = 0.0f;
    for (uint i = tid; i < d4; i += 128u) { float4 xv = float4(x4[i]); ss += dot(xv, xv); }
    threadgroup float sr[4];
    float sv = simd_sum(ss);
    if (ln == 0u) sr[sg] = sv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) sr[0] = rsqrt(((sr[0] + sr[1]) + (sr[2] + sr[3])) / float(p.D) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float ir = sr[0];
    for (uint g = sg; g < ng; g += 4u) {
        const uint idx = g * 32u + ln;
        const half4 hr = half4(float4(x4[idx]) * ir * float4(w4[idx]));
        o4[idx] = hr;
        const float gs = simd_sum(float(hr.x + hr.y) + float(hr.z + hr.w));
        if (ln == 0u) grp_sum[g] = gs;
    }
}

kernel void fused_add_rmsnorm_m1_g128(
    device half*          Y       [[buffer(0)]],
    device const half*    R       [[buffer(1)]],
    device const half*    W       [[buffer(2)]],
    device half*          Out     [[buffer(3)]],
    device float*         grp_sum [[buffer(4)]],
    constant BlockOpParams& p     [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint ln  [[thread_index_in_simdgroup]]
) {
    const uint d4 = p.D >> 2, ng = p.D >> 7;
    device half4*       y4 = reinterpret_cast<device half4*>(Y);
    device const half4* r4 = reinterpret_cast<device const half4*>(R);
    device const half4* w4 = reinterpret_cast<device const half4*>(W);
    device half4*       o4 = reinterpret_cast<device half4*>(Out);
    float ss = 0.0f;
    for (uint i = tid; i < d4; i += 128u) {
        const float4 s = float4(y4[i]) + float4(r4[i]);
        y4[i] = half4(s); ss += dot(s, s);
    }
    threadgroup float sr[4];
    float sv = simd_sum(ss);
    if (ln == 0u) sr[sg] = sv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) sr[0] = rsqrt(((sr[0] + sr[1]) + (sr[2] + sr[3])) / float(p.D) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float ir = sr[0];
    for (uint g = sg; g < ng; g += 4u) {
        const uint idx = g * 32u + ln;
        const half4 hr = half4(float4(y4[idx]) * ir * float4(w4[idx]));
        o4[idx] = hr;
        const float gs = simd_sum(float(hr.x + hr.y) + float(hr.z + hr.w));
        if (ln == 0u) grp_sum[g] = gs;
    }
}

// 1 SIMD group per g128 group of D_ff (grid=(D_ff/128,1,1), tg=(32,1,1))
kernel void ffn_act_mul_m1_g128(
    device const half* GU      [[buffer(0)]],
    device half*       Out     [[buffer(1)]],
    device float*      grp_sum [[buffer(2)]],
    constant uint2&    p       [[buffer(3)]], // .x=D_ff, .y=act (0=SwiGLU, 1=ReLU2)
    uint g [[threadgroup_position_in_grid]], uint ln [[thread_index_in_simdgroup]]
) {
    const uint d4 = p.x >> 2, idx = g * 32u + ln;
    if (idx >= d4) return;
    const float4 gv = float4(reinterpret_cast<device const half4*>(GU)[idx]);
    const float4 uv = float4(reinterpret_cast<device const half4*>(GU + p.x)[idx]);
    float4 av;
    if (p.y == 0u) av = (gv / (1.0f + exp(-gv))) * uv;
    else { float4 r = max(gv, 0.0f); av = (r * r) * uv; }
    const half4 hr = half4(av);
    reinterpret_cast<device half4*>(Out)[idx] = hr;
    const float gs = simd_sum(float(hr.x + hr.y) + float(hr.z + hr.w));
    if (ln == 0u) grp_sum[g] = gs;
}

// SG=2, LR=8 (64T, 8 rows/TG), ONEW + NOSX -> 276 GB/s on 151k LM head!
kernel void lm_head_gemv_2bit_g128_argmax_nosx(
    device const half*  x       [[buffer(0)]],
    device const uint4* W_q2    [[buffer(1)]],
    device const half*  scales  [[buffer(2)]],
    device const float* GS      [[buffer(3)]],
    device float*       tg_vals [[buffer(4)]],
    device uint*        tg_idxs [[buffer(5)]],
    constant uint2&     vp      [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]], uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint tg_id [[threadgroup_position_in_grid]]
) {
    const uint r = lane >> 3, sl = lane & 7u, v = tg_id * 8u + sg_id * 4u + r;
    float sum = -INFINITY;
    if (v < vp.x) {
        const uint ng = vp.y >> 7;
        device const half4* x4 = reinterpret_cast<device const half4*>(x);
        device const uint4* w4 = W_q2 + ulong(v) * (ng * 2u);
        device const half*  sr = scales + ulong(v) * ng;
        float acc = 0.0f;
        for (uint g = sl; g < ng; g += 8u) {
            const uint4 r0 = w4[g * 2u], r1 = w4[g * 2u + 1u];
            device const half4* xp = x4 + g * 32u;
            half4 h = 0.0h;
            #pragma clang loop unroll(full)
            for (uint hi = 0u; hi < 2u; ++hi) {
                const uint4 rr = (hi == 0u) ? r0 : r1;
                device const half4* xh = xp + hi * 16u;
                #pragma clang loop unroll(full)
                for (uint c = 0u; c < 4u; ++c) {
                    const uint u = rr[c];
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < 4u; ++j)
                        h = fma(half4(as_type<uchar4>((u >> (j * 2u)) & 0x03030303u)), xh[c * 4u + j], h);
                }
            }
            acc += ((float(h.x + h.y) + float(h.z + h.w)) - GS[g]) * float(sr[g]);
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

kernel void fused_qknorm_rope_kv_gqa_m1_g128(
    device const half*   QKV      [[buffer(0)]],
    device half*         K_cache  [[buffer(1)]],
    device half*         V_cache  [[buffer(2)]],
    device half*         O        [[buffer(3)]],
    device const half*   q_norm_w [[buffer(4)]],
    device const half*   k_norm_w [[buffer(5)]],
    device const float*  inv_freq [[buffer(6)]],
    device float*        grp_sum  [[buffer(7)]],
    constant AttnParams& p        [[buffer(8)]],
    constant float&      eps      [[buffer(9)]],
    uint                 h        [[threadgroup_position_in_grid]],
    uint                 tid      [[thread_index_in_threadgroup]],
    uint                 lane     [[thread_index_in_simdgroup]],
    uint                 sgid     [[simdgroup_index_in_threadgroup]]
) {
    if (h >= p.n_heads || p.head_dim != 128u) return;
    const uint D = 128u, half_dim = 64u;
    const uint q_dim = p.n_heads * D, kv_dim = p.n_kv_heads * D;
    const uint kv_group = p.n_heads / p.n_kv_heads;
    const uint kv_h = h / kv_group;
    const uint pos = p.pos_offset;
    const float scale_log2e = p.scale * 1.4426950408889634f;

    threadgroup half  q_tg[128], k_cur[128], v_cur[128];
    threadgroup float sg_m[4], sg_l[4], sg_acc[4 * 128];
    threadgroup float sg_qss[2], sg_kss[2];

    float q0 = 0.0f, q1 = 0.0f, k0 = 0.0f, k1 = 0.0f;
    if (tid < half_dim) {
        device const half* qs = QKV + h * D;
        device const half* ks = QKV + q_dim + kv_h * D;
        device const half* vs = QKV + q_dim + kv_dim + kv_h * D;
        q0 = float(qs[tid]); q1 = float(qs[tid + half_dim]);
        k0 = float(ks[tid]); k1 = float(ks[tid + half_dim]);
        const half vr0 = vs[tid], vr1 = vs[tid + half_dim];
        v_cur[tid] = vr0; v_cur[tid + half_dim] = vr1;
        if ((h % kv_group) == 0u && pos < p.max_seq) {
            const ulong dst_o = (ulong(pos) * ulong(p.n_kv_heads) + ulong(kv_h)) * D;
            V_cache[dst_o + tid] = vr0; V_cache[dst_o + tid + half_dim] = vr1;
        }
        const float qss = simd_sum(q0 * q0 + q1 * q1);
        const float kss = simd_sum(k0 * k0 + k1 * k1);
        if (lane == 0u) { sg_qss[sgid] = qss; sg_kss[sgid] = kss; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < half_dim) {
        const float q_inv = rsqrt((sg_qss[0] + sg_qss[1]) / 128.0f + eps);
        const float k_inv = rsqrt((sg_kss[0] + sg_kss[1]) / 128.0f + eps);
        q0 *= q_inv * float(q_norm_w[tid]); q1 *= q_inv * float(q_norm_w[tid + half_dim]);
        k0 *= k_inv * float(k_norm_w[tid]); k1 *= k_inv * float(k_norm_w[tid + half_dim]);
        const float freq = float(pos) * inv_freq[tid];
        float c, s = sincos(freq, c);
        q_tg[tid] = half(q0 * c - q1 * s); q_tg[tid + half_dim] = half(q0 * s + q1 * c);
        const half kr0 = half(k0 * c - k1 * s), kr1 = half(k0 * s + k1 * c);
        k_cur[tid] = kr0; k_cur[tid + half_dim] = kr1;
        if ((h % kv_group) == 0u && pos < p.max_seq) {
            const ulong dst_o = (ulong(pos) * ulong(p.n_kv_heads) + ulong(kv_h)) * D;
            K_cache[dst_o + tid] = kr0; K_cache[dst_o + tid + half_dim] = kr1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float4 qr = float4(reinterpret_cast<threadgroup const half4*>(q_tg)[lane]) * scale_log2e;
    device const half* k_base = K_cache + ulong(kv_h) * D;
    device const half* v_base = V_cache + ulong(kv_h) * D;
    float4 acc = float4(0.0f); float m_i = -INFINITY; float l_i = 0.0f;
    const uint past_len = min(pos, p.max_seq);
    for (uint t = sgid; t < past_len; t += 4u) {
        device const half4* k4 = reinterpret_cast<device const half4*>(k_base + ulong(t) * kv_dim);
        device const half4* v4 = reinterpret_cast<device const half4*>(v_base + ulong(t) * kv_dim);
        const float score = simd_sum(dot(qr, float4(k4[lane])));
        const float m_new = max(m_i, score);
        const float alpha = (l_i == 0.0f) ? 0.0f : exp2(m_i - m_new);
        const float p_val = exp2(score - m_new);
        l_i = l_i * alpha + p_val; m_i = m_new; acc = acc * alpha + p_val * float4(v4[lane]);
    }
    if (sgid == 0u && pos < p.max_seq) {
        const float4 kc = float4(reinterpret_cast<threadgroup const half4*>(k_cur)[lane]);
        const float4 vc = float4(reinterpret_cast<threadgroup const half4*>(v_cur)[lane]);
        const float score = simd_sum(dot(qr, kc));
        const float m_new = max(m_i, score);
        const float alpha = (l_i == 0.0f) ? 0.0f : exp2(m_i - m_new);
        const float p_val = exp2(score - m_new);
        l_i = l_i * alpha + p_val; m_i = m_new; acc = acc * alpha + p_val * vc;
    }
    if (lane == 0u) { sg_m[sgid] = m_i; sg_l[sgid] = l_i; }
    reinterpret_cast<threadgroup float4*>(sg_acc)[sgid * 32u + lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        const float g_m = max(max(sg_m[0], sg_m[1]), max(sg_m[2], sg_m[3]));
        const float w0 = (sg_l[0] > 0.0f) ? exp2(sg_m[0] - g_m) : 0.0f;
        const float w1 = (sg_l[1] > 0.0f) ? exp2(sg_m[1] - g_m) : 0.0f;
        const float w2 = (sg_l[2] > 0.0f) ? exp2(sg_m[2] - g_m) : 0.0f;
        const float w3 = (sg_l[3] > 0.0f) ? exp2(sg_m[3] - g_m) : 0.0f;
        const float g_l = w0 * sg_l[0] + w1 * sg_l[1] + w2 * sg_l[2] + w3 * sg_l[3];
        const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
        threadgroup float4* s4 = reinterpret_cast<threadgroup float4*>(sg_acc);
        const float4 o = (w0 * s4[lane] + w1 * s4[32u + lane] + w2 * s4[64u + lane] + w3 * s4[96u + lane]) * inv_l;
        const half4 oh = half4(o);
        reinterpret_cast<device half4*>(O + ulong(h) * D)[lane] = oh;
        const float gs = simd_sum(float(oh.x + oh.y) + float(oh.z + oh.w));
        if (lane == 0u) grp_sum[h] = gs;
    }
}

// -----------------------------------------------------------------------------
// 25. Split-KV Flash-Decoding for M==1, head_dim==128 (8 splits per head)
//     stage1: grid=(n_heads, 8, 1), tg=(128, 1, 1)
//     reduce: grid=(n_heads, 1, 1), tg=(32, 1, 1)
//     part layout: [n_heads, 8, 130] FP32 (0..127 = acc, 128 = m_i, 129 = l_i)
// -----------------------------------------------------------------------------
kernel void gqa_split_kv_m1_stage1(
    device const half*   Q       [[buffer(0)]],
    device const half*   K_cache [[buffer(1)]],
    device const half*   V_cache [[buffer(2)]],
    device float*        part    [[buffer(3)]],
    constant AttnParams& p       [[buffer(4)]],
    uint2                tgid    [[threadgroup_position_in_grid]],
    uint                 lane    [[thread_index_in_simdgroup]],
    uint                 sgid    [[simdgroup_index_in_threadgroup]]
) {
    const uint h = tgid.x, split_id = tgid.y;
    if (h >= p.n_heads || p.head_dim != 128u || p.n_kv_heads == 0u) return;
    const uint seq_len = (p.max_seq > 0u) ? min(p.pos_offset + 1u, p.max_seq) : 0u;
    const uint chunk = (seq_len + 7u) >> 3;
    const uint t_start = split_id * chunk;
    const uint t_end = min(seq_len, t_start + chunk);
    device float* out_p = part + (ulong(h) * 8u + ulong(split_id)) * 130u;
    if (t_start >= t_end) {
        if (sgid == 0u && lane == 0u) { out_p[128u] = -INFINITY; out_p[129u] = 0.0f; }
        return;
    }

    const uint D = 128u, kv_dim = p.n_kv_heads * D;
    const uint kv_h = h / (p.n_heads / p.n_kv_heads);
    const float scale_log2e = p.scale * 1.4426950408889634f;
    const float4 qr = float4(reinterpret_cast<device const half4*>(Q + ulong(h) * D)[lane]) * scale_log2e;
    device const half* k_base = K_cache + ulong(kv_h) * D;
    device const half* v_base = V_cache + ulong(kv_h) * D;

    float4 acc = float4(0.0f);
    float m_i = -INFINITY, l_i = 0.0f;
    for (uint t = t_start + sgid; t < t_end; t += 4u) {
        device const half4* k4 = reinterpret_cast<device const half4*>(k_base + ulong(t) * kv_dim);
        device const half4* v4 = reinterpret_cast<device const half4*>(v_base + ulong(t) * kv_dim);
        const float score = simd_sum(dot(qr, float4(k4[lane])));
        const float m_new = max(m_i, score);
        const float alpha = (l_i == 0.0f) ? 0.0f : exp2(m_i - m_new);
        const float p_val = exp2(score - m_new);
        l_i = l_i * alpha + p_val;
        m_i = m_new;
        acc = acc * alpha + p_val * float4(v4[lane]);
    }

    threadgroup float sg_m[4], sg_l[4], sg_acc[4 * 128];
    if (lane == 0u) { sg_m[sgid] = m_i; sg_l[sgid] = l_i; }
    reinterpret_cast<threadgroup float4*>(sg_acc)[sgid * 32u + lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        const float g_m = max(max(sg_m[0], sg_m[1]), max(sg_m[2], sg_m[3]));
        const float w0 = (sg_l[0] > 0.0f) ? exp2(sg_m[0] - g_m) : 0.0f;
        const float w1 = (sg_l[1] > 0.0f) ? exp2(sg_m[1] - g_m) : 0.0f;
        const float w2 = (sg_l[2] > 0.0f) ? exp2(sg_m[2] - g_m) : 0.0f;
        const float w3 = (sg_l[3] > 0.0f) ? exp2(sg_m[3] - g_m) : 0.0f;
        const float g_l = w0 * sg_l[0] + w1 * sg_l[1] + w2 * sg_l[2] + w3 * sg_l[3];
        threadgroup float4* s4 = reinterpret_cast<threadgroup float4*>(sg_acc);
        const float4 o = w0 * s4[lane] + w1 * s4[32u + lane] + w2 * s4[64u + lane] + w3 * s4[96u + lane];
        reinterpret_cast<device float4*>(out_p)[lane] = o;
        if (lane == 0u) { out_p[128u] = g_m; out_p[129u] = g_l; }
    }
}

kernel void gqa_split_kv_m1_reduce(
    device const float* part  [[buffer(0)]],
    device half*        O     [[buffer(1)]],
    device const half*  w_sub [[buffer(2)]],
    device float*       aux   [[buffer(3)]],
    constant uint2&     pm    [[buffer(4)]], // .x = n_heads, .y = mode (0=std, 1=g128_nosx, 2=subln)
    uint                h     [[threadgroup_position_in_grid]],
    uint                lane  [[thread_index_in_simdgroup]]
) {
    if (h >= pm.x) return;
    const uint mode = pm.y;
    device const float* p_h = part + ulong(h) * (8u * 130u);

    float m[8], l[8];
    float g_m = -INFINITY;
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < 8u; ++s) {
        m[s] = p_h[s * 130u + 128u];
        l[s] = p_h[s * 130u + 129u];
        g_m = max(g_m, m[s]);
    }
    float g_l = 0.0f;
    float4 o = float4(0.0f);
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < 8u; ++s) {
        const float ws = (l[s] > 0.0f) ? exp2(m[s] - g_m) : 0.0f;
        g_l += ws * l[s];
        o += ws * reinterpret_cast<device const float4*>(p_h + s * 130u)[lane];
    }
    o *= (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    if (mode == 2u) {
        const float ss = simd_sum(dot(o, o));
        device const half4* ws4 = reinterpret_cast<device const half4*>(w_sub + ulong(h) * 128u);
        const half4 owh = half4(o * float4(ws4[lane]));
        reinterpret_cast<device half4*>(O + ulong(h) * 128u)[lane] = owh;
        const float xs = simd_sum((float(owh.x) + float(owh.y)) + (float(owh.z) + float(owh.w)));
        if (lane == 0u) { aux[1u + h] = ss; aux[33u + h] = xs; }
    } else if (mode == 1u) {
        const half4 oh = half4(o);
        reinterpret_cast<device half4*>(O + ulong(h) * 128u)[lane] = oh;
        const float gs = simd_sum((float(oh.x) + float(oh.y)) + (float(oh.z) + float(oh.w)));
        if (lane == 0u) aux[h] = gs;
    } else {
        reinterpret_cast<device half4*>(O + ulong(h) * 128u)[lane] = half4(o);
    }
}
