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

    if (D == 64u) {
        gqa_causal_attn_impl<2, true>(q_ptr, k_base, v_base, o_ptr, D, kv_dim, seq_len,
                                      scale_log2e, lane, sgid, sg_m, sg_l, sg_acc);
    } else if (D == 128u) {
        gqa_causal_attn_impl<4, true>(q_ptr, k_base, v_base, o_ptr, D, kv_dim, seq_len,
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
    device const half*        GU   [[buffer(0)]], // [M, 2 * D_ff]
    device const half*        W    [[buffer(1)]], // [D_ff] ffn_sub_norm weight
    device half*              Out  [[buffer(2)]], // [M, D_ff]
    constant FfnSubNormParams& p   [[buffer(3)]],
    uint                      tid  [[thread_index_in_threadgroup]],
    uint                      sg   [[simdgroup_index_in_threadgroup]],
    uint                      lane [[thread_index_in_simdgroup]],
    uint                      row  [[threadgroup_position_in_grid]]
) {
    if (row >= p.M) return;
    device const half* g_ptr = GU + ulong(row) * (2u * p.D_ff);
    device const half* u_ptr = g_ptr + p.D_ff;
    device half*       o_ptr = Out + ulong(row) * p.D_ff;

    // Pass 1: scale by max(|act|) in FP32? Even simpler: compute variance in double/float safely using max abs!
    float local_max = 0.0f;
    for (uint i = tid; i < p.D_ff; i += 128u) {
        const float g = float(g_ptr[i]);
        const float u = float(u_ptr[i]);
        const float a = (p.act_mode == 0u) ? (g / (1.0f + exp(-g))) : (max(g, 0.0f) * max(g, 0.0f));
        const float v = fabs(a * u);
        local_max = max(local_max, v);
    }
    threadgroup float sg_red[4];
    float m_val = simd_max(local_max);
    if (lane == 0u) sg_red[sg] = m_val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        sg_red[0] = max(max(sg_red[0], sg_red[1]), max(sg_red[2], sg_red[3]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float amax = sg_red[0];
    const float inv_amax = (amax > 0.0f) ? (1.0f / amax) : 0.0f;

    // Pass 2: sum of squares of normalized values (no FP32 overflow even at 1e20!)
    float sum_sq = 0.0f;
    for (uint i = tid; i < p.D_ff; i += 128u) {
        const float g = float(g_ptr[i]);
        const float u = float(u_ptr[i]);
        const float a = (p.act_mode == 0u) ? (g / (1.0f + exp(-g))) : (max(g, 0.0f) * max(g, 0.0f));
        const float vn = (a * u) * inv_amax;
        sum_sq += vn * vn;
    }
    float s_val = simd_sum(sum_sq);
    if (lane == 0u) sg_red[sg] = s_val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        const float mean_sq = (sg_red[0] + sg_red[1] + sg_red[2] + sg_red[3]) / float(p.D_ff);
        const float scaled_eps = p.eps * inv_amax * inv_amax;
        sg_red[0] = (amax > 0.0f) ? (inv_amax * rsqrt(mean_sq + scaled_eps)) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = sg_red[0];

    for (uint i = tid; i < p.D_ff; i += 128u) {
        const float g = float(g_ptr[i]);
        const float u = float(u_ptr[i]);
        const float a = (p.act_mode == 0u) ? (g / (1.0f + exp(-g))) : (max(g, 0.0f) * max(g, 0.0f));
        o_ptr[i] = half((a * u) * inv_rms * float(W[i]));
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

// 15. Tied Q4 (per-row signed int4 [-7..7] + half scale) LM Head GEMV: 4x less DRAM than FP16!
//     4 simdgroups / TG -> 4 vocab rows / TG, coalesced uint (8 weights) x 2*half4 dot in FP32.
kernel void lm_head_gemv_q4(
    device const half*  x      [[buffer(0)]], // [D]
    device const uchar* W_q4   [[buffer(1)]], // [V, D/2] lo nibble = even, hi nibble = odd (signed offset 8)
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

    const uint d8 = D >> 3;
    device const half4* x4 = reinterpret_cast<device const half4*>(x);
    device const uint*  w4 = reinterpret_cast<device const uint*>(W_q4 + ulong(v) * (D >> 1));

    float acc = 0.0f;
    for (uint i = lane; i < d8; i += 32u) {
        const uint p = w4[i];
        const uchar4 lo = as_type<uchar4>(p & 0x0F0F0F0Fu);
        const uchar4 hi = as_type<uchar4>((p >> 4) & 0x0F0F0F0Fu);
        const float4 w0 = float4(lo.x, hi.x, lo.y, hi.y) - 8.0f;
        const float4 w1 = float4(lo.z, hi.z, lo.w, hi.w) - 8.0f;
        acc += dot(float4(x4[i * 2u + 0u]), w0) + dot(float4(x4[i * 2u + 1u]), w1);
    }
    const float sum = simd_sum(acc) * float(scales[v]);
    if (lane == 0u) {
        logits[v] = sum;
    }
}
