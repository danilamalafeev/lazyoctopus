#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Shared dispatch parameters for all linear kernels (16-byte aligned POD)
struct LinearParams {
    uint M;
    uint N;
    uint K;
    uint N_padded;
    uint K_padded;
    uint num_k_blocks;
    uint w2bit_row_u32_stride;
    uint pad0;
};

struct BwCeilingParams {
    uint num_vec4; // Total uint4 elements (buffer_bytes / 16)
    uint pad0;
    uint pad1;
    uint pad2;
};

// -----------------------------------------------------------------------------
// 1. Streaming DRAM Read Bandwidth Ceiling (coalesced uint4, 32 KB / threadgroup)
// -----------------------------------------------------------------------------
kernel void bw_read_ceiling(
    device const uint4*      src    [[buffer(0)]],
    device uint*             sink   [[buffer(1)]],
    constant BwCeilingParams& p     [[buffer(2)]],
    uint                     tid    [[thread_index_in_threadgroup]],
    uint                     tg_id  [[threadgroup_position_in_grid]]
) {
    // Each 256-thread group reads 8 waves x 256 uint4 = 2048 uint4 = 32 KB contiguous
    const uint base = tg_id * 2048u + tid;
    uint4 acc = uint4(0u);

    if (base + 7u * 256u < p.num_vec4) {
        #pragma clang loop unroll(full)
        for (uint u = 0; u < 8; ++u) {
            acc ^= src[base + u * 256u];
        }
    } else {
        for (uint u = 0; u < 8; ++u) {
            const uint idx = base + u * 256u;
            if (idx < p.num_vec4) {
                acc ^= src[idx];
            }
        }
    }

    const uint reduced = acc.x ^ acc.y ^ acc.z ^ acc.w;
    if (reduced == 0xDEADBEEFu && tid == 0u) {
        sink[tg_id] = reduced;
    }
}

inline half4 load_x4_fast(device const half* ptr) {
    return half4(*reinterpret_cast<device const packed_half4*>(ptr));
}

// Helper: safely load 4 half activations at (X_row + k_idx) with zero-padding past K
inline half4 load_x4_safe(device const half* X_row, uint k_idx, uint K) {
    if (k_idx + 4u <= K) {
        return load_x4_fast(X_row + k_idx);
    }
    return half4(
        (k_idx + 0u < K) ? X_row[k_idx + 0u] : 0.0h,
        (k_idx + 1u < K) ? X_row[k_idx + 1u] : 0.0h,
        (k_idx + 2u < K) ? X_row[k_idx + 2u] : 0.0h,
        (k_idx + 3u < K) ? X_row[k_idx + 3u] : 0.0h
    );
}

// -----------------------------------------------------------------------------
// 2. Baseline 2-bit GEMV (uint4 coalesced loads, SWAR unpack, aligned half4 X,
//    hoisted scale, MT=1/2/4/8 specialized, software-pipelined prefetch for MT<=2)
// -----------------------------------------------------------------------------
inline void unpack_2bit_u32(uint u, thread half4& w0, thread half4& w1, thread half4& w2, thread half4& w3) {
    w0 = half4(as_type<uchar4>((u >> 0) & 0x03030303u)) - 1.0h;
    w1 = half4(as_type<uchar4>((u >> 2) & 0x03030303u)) - 1.0h;
    w2 = half4(as_type<uchar4>((u >> 4) & 0x03030303u)) - 1.0h;
    w3 = half4(as_type<uchar4>((u >> 6) & 0x03030303u)) - 1.0h;
}

template <uint MT, bool PIPE>
inline void gemv_2bit_impl(
    device const half*    X,
    device const uint*    W_row,
    device const half*    S_row,
    device half*          Y,
    constant LinearParams& p,
    uint                  row,
    uint                  sub_lane,
    uint                  m_base,
    uint                  m_count
) {
    const uint total_u32 = p.num_k_blocks * 10u;
    const uint full_u4   = min(total_u32 >> 2, p.K >> 6);
    const bool fast_k    = ((p.K & 3u) == 0u) && ((p.w2bit_row_u32_stride & 3u) == 0u);
    float acc[MT];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < MT; ++m) acc[m] = 0.0f;

    if (row < p.N) {
        if (fast_k) {
            device const uint4* Wr4 = reinterpret_cast<device const uint4*>(W_row);
            uint vi = sub_lane;
            if (vi < full_u4) {
                uint4 raw = Wr4[vi];
                for (;;) {
                    const uint  vi_n  = vi + 8u;
                    const uint4 raw_n = (PIPE && vi_n < full_u4) ? Wr4[vi_n] : uint4(0u);
                    const uint  u0    = vi * 4u;
                    const uint  blk0  = (u0 * 52429u) >> 19; // exact u0 / 10
                    const uint  k0    = vi * 64u;
                    const bool  same  = (u0 + 3u) < (blk0 + 1u) * 10u;
                    const float s0    = float(S_row[blk0]);
                    const float s1    = same ? s0 : float(S_row[blk0 + 1u]);
                    const uint  split = (blk0 + 1u) * 10u - u0;

                    float p0[MT], p1[MT];
                    #pragma clang loop unroll(full)
                    for (uint m = 0u; m < MT; ++m) { p0[m] = 0.0f; p1[m] = 0.0f; }

                    #pragma clang loop unroll(full)
                    for (uint c = 0u; c < 4u; ++c) {
                        half4 w0, w1, w2, w3;
                        unpack_2bit_u32(raw[c], w0, w1, w2, w3);
                        #pragma clang loop unroll(full)
                        for (uint m = 0u; m < MT; ++m) {
                            if (MT == 1u || MT == 2u || m < m_count) {
                                device const half4* xp = reinterpret_cast<device const half4*>(
                                    X + (m_base + m) * p.K + k0 + c * 16u
                                );
                                const float d = float(dot(w0, xp[0])) + float(dot(w1, xp[1])) +
                                                float(dot(w2, xp[2])) + float(dot(w3, xp[3]));
                                if (same || c < split) p0[m] += d;
                                else                   p1[m] += d;
                            }
                        }
                    }
                    #pragma clang loop unroll(full)
                    for (uint m = 0u; m < MT; ++m) {
                        if (MT == 1u || MT == 2u || m < m_count) {
                            acc[m] += s0 * p0[m] + (same ? 0.0f : s1 * p1[m]);
                        }
                    }
                    if (vi_n >= full_u4) break;
                    vi  = vi_n;
                    raw = PIPE ? raw_n : Wr4[vi];
                }
            }
        }
        const uint start_u = fast_k ? (full_u4 * 4u) : 0u;
        for (uint u_base = start_u; u_base < total_u32; u_base += 8u) {
            const uint u_idx = u_base + sub_lane;
            if (u_idx < total_u32 && u_idx * 16u < p.K) {
                const uint  u     = W_row[u_idx];
                const uint  blk   = (u_idx * 52429u) >> 19;
                const float scale = float(S_row[blk]);
                const uint  k0    = u_idx * 16u;
                half4 w0, w1, w2, w3;
                unpack_2bit_u32(u, w0, w1, w2, w3);
                #pragma clang loop unroll(full)
                for (uint m = 0u; m < MT; ++m) {
                    if (MT == 1u || MT == 2u || m < m_count) {
                        device const half* Xm = X + (m_base + m) * p.K;
                        const float partial =
                            float(dot(w0, load_x4_safe(Xm, k0 + 0u,  p.K))) +
                            float(dot(w1, load_x4_safe(Xm, k0 + 4u,  p.K))) +
                            float(dot(w2, load_x4_safe(Xm, k0 + 8u,  p.K))) +
                            float(dot(w3, load_x4_safe(Xm, k0 + 12u, p.K)));
                        acc[m] += scale * partial;
                    }
                }
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint m = 0u; m < MT; ++m) {
        if (MT == 1u || MT == 2u || m < m_count) {
            float v = acc[m];
            v += simd_shuffle_xor(v, 4u);
            v += simd_shuffle_xor(v, 2u);
            v += simd_shuffle_xor(v, 1u);
            if (sub_lane == 0u && row < p.N) {
                Y[(m_base + m) * p.N + row] = half(v);
            }
        }
    }
}

kernel void gemv_2bit(
    device const half*    X      [[buffer(0)]],
    device const uint*    W      [[buffer(1)]],
    device const half*    scales [[buffer(2)]],
    device half*          Y      [[buffer(3)]],
    constant LinearParams& p     [[buffer(4)]],
    uint                  sg_id  [[simdgroup_index_in_threadgroup]],
    uint                  lane   [[thread_index_in_simdgroup]],
    uint2                 tg_pos [[threadgroup_position_in_grid]]
) {
    const uint row_in_sg = lane >> 3;
    const uint sub_lane  = lane & 7u;
    const uint row       = tg_pos.x * 16u + sg_id * 4u + row_in_sg;
    const uint m_base    = tg_pos.y * 8u;
    if (m_base >= p.M) return;
    const uint m_count   = min(8u, p.M - m_base);

    device const uint* W_row = W + row * p.w2bit_row_u32_stride;
    device const half* S_row = scales + row * p.num_k_blocks;

    if (m_count == 1u) {
        gemv_2bit_impl<1u, true>(X, W_row, S_row, Y, p, row, sub_lane, m_base, 1u);
    } else if (m_count == 2u) {
        gemv_2bit_impl<2u, true>(X, W_row, S_row, Y, p, row, sub_lane, m_base, 2u);
    } else if (m_count <= 4u) {
        gemv_2bit_impl<4u, false>(X, W_row, S_row, Y, p, row, sub_lane, m_base, m_count);
    } else {
        gemv_2bit_impl<8u, false>(X, W_row, S_row, Y, p, row, sub_lane, m_base, m_count);
    }
}

// Helper: dot 20 unpacked trits (5 x half4) against activation row Xm at offset kc
inline float dot20_act(
    half4 w0, half4 w1, half4 w2, half4 w3, half4 w4,
    device const half* Xm, uint kc, uint K
) {
    if (kc + 20u <= K) {
        device const half* xp = Xm + kc;
        return float(dot(w0, load_x4_fast(xp + 0u)))  +
               float(dot(w1, load_x4_fast(xp + 4u)))  +
               float(dot(w2, load_x4_fast(xp + 8u)))  +
               float(dot(w3, load_x4_fast(xp + 12u))) +
               float(dot(w4, load_x4_fast(xp + 16u)));
    }
    if (kc < K) {
        return float(dot(w0, load_x4_safe(Xm, kc + 0u,  K))) +
               float(dot(w1, load_x4_safe(Xm, kc + 4u,  K))) +
               float(dot(w2, load_x4_safe(Xm, kc + 8u,  K))) +
               float(dot(w3, load_x4_safe(Xm, kc + 12u, K))) +
               float(dot(w4, load_x4_safe(Xm, kc + 16u, K)));
    }
    return 0.0f;
}

// Helper: unpack 4 Base-243 bytes (20 trits) once via 16-bit division-free mulshift
inline void unpack_base243_u32_mulshift(
    uint word,
    thread half4& w0, thread half4& w1, thread half4& w2, thread half4& w3, thread half4& w4
) {
    // Depth-1 parallel division by 3, 9, 27, 81 in 16-bit ushort (exact for 0..242)
    const ushort4 b  = ushort4(as_type<uchar4>(word));
    const ushort4 q0 = (b * ushort(171)) >> 9;
    const ushort4 q1 = (b * ushort(57))  >> 9;
    const ushort4 q2 = (b * ushort(19))  >> 9;
    const ushort4 q3 = (b * ushort(203)) >> 14;

    const half4 d0 = half4(short4(b  - ushort(3) * q0) - short4(1));
    const half4 d1 = half4(short4(q0 - ushort(3) * q1) - short4(1));
    const half4 d2 = half4(short4(q1 - ushort(3) * q2) - short4(1));
    const half4 d3 = half4(short4(q2 - ushort(3) * q3) - short4(1));
    const half4 d4 = half4(short4(q3)                  - short4(1));

    w0 = half4(d0.x, d1.x, d2.x, d3.x);
    w1 = half4(d4.x, d0.y, d1.y, d2.y);
    w2 = half4(d3.y, d4.y, d0.z, d1.z);
    w3 = half4(d2.z, d3.z, d4.z, d0.w);
    w4 = half4(d1.w, d2.w, d3.w, d4.w);
}

// Helper: aligned half4 dot of 20 trits (requires (K & 3u) == 0u and kc + 20u <= K)
inline float dot20_act_aligned_f(
    half4 w0, half4 w1, half4 w2, half4 w3, half4 w4,
    device const half* xp_raw
) {
    device const half4* xp = reinterpret_cast<device const half4*>(xp_raw);
    return float(dot(w0, xp[0])) + float(dot(w1, xp[1])) + float(dot(w2, xp[2])) +
           float(dot(w3, xp[3])) + float(dot(w4, xp[4]));
}

inline void unpack_base243_u32_lut(
    uint                     word,
    const threadgroup char4* w_lut_lo,
    const threadgroup char*  w_lut_hi,
    thread half4& w0, thread half4& w1, thread half4& w2, thread half4& w3, thread half4& w4
) {
    const uchar4 b   = as_type<uchar4>(word);
    const half4  lo0 = half4(w_lut_lo[b.x]); const half hi0 = half(w_lut_hi[b.x]);
    const half4  lo1 = half4(w_lut_lo[b.y]); const half hi1 = half(w_lut_hi[b.y]);
    const half4  lo2 = half4(w_lut_lo[b.z]); const half hi2 = half(w_lut_hi[b.z]);
    const half4  lo3 = half4(w_lut_lo[b.w]); const half hi3 = half(w_lut_hi[b.w]);

    w0 = lo0;
    w1 = half4(hi0, lo1.x, lo1.y, lo1.z);
    w2 = half4(lo1.w, hi1, lo2.x, lo2.y);
    w3 = half4(lo2.z, lo2.w, hi2, lo3.x);
    w4 = half4(lo3.y, lo3.z, lo3.w, hi3);
}

template <uint MT, bool USE_MUL, bool PIPE>
inline void gemv_base243_impl(
    device const half*       X,
    device const uint4*      W_row,
    device const half*       S_row,
    device half*             Y,
    const threadgroup char4* w_lut_lo,
    const threadgroup char*  w_lut_hi,
    constant LinearParams&   p,
    uint                     row,
    uint                     sub_lane,
    uint                     m_base,
    uint                     m_count
) {
    const uint total_v4 = p.num_k_blocks * 2u;
    const uint full_v4  = min(total_v4, p.K / 80u);
    const bool fast_k   = ((p.K & 3u) == 0u);
    float acc[MT];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < MT; ++m) acc[m] = 0.0f;

    if (row < p.N) {
        if (fast_k) {
            if (!PIPE) {
                for (uint vi = sub_lane; vi < full_v4; vi += 8u) {
                    const uint4 raw   = W_row[vi];
                    const float scale = float(S_row[vi >> 1]);
                    const uint  k0    = vi * 80u;
                    float partial[MT];
                    #pragma clang loop unroll(full)
                    for (uint m = 0u; m < MT; ++m) partial[m] = 0.0f;

                    #pragma clang loop unroll(full)
                    for (uint c = 0u; c < 4u; ++c) {
                        half4 w0, w1, w2, w3, w4;
                        if (USE_MUL) unpack_base243_u32_mulshift(raw[c], w0, w1, w2, w3, w4);
                        else         unpack_base243_u32_lut(raw[c], w_lut_lo, w_lut_hi, w0, w1, w2, w3, w4);
                        const uint kc = k0 + c * 20u;
                        #pragma clang loop unroll(full)
                        for (uint m = 0u; m < MT; ++m) {
                            if (MT == 1u || MT == 2u || m < m_count) {
                                partial[m] += dot20_act_aligned_f(w0, w1, w2, w3, w4, X + (m_base + m) * p.K + kc);
                            }
                        }
                    }
                    #pragma clang loop unroll(full)
                    for (uint m = 0u; m < MT; ++m) {
                        if (MT == 1u || MT == 2u || m < m_count) {
                            acc[m] += scale * partial[m];
                        }
                    }
                }
            } else {
                uint vi = sub_lane;
                if (vi < full_v4) {
                    uint4 raw   = W_row[vi];
                    float scale = float(S_row[vi >> 1]);
                    for (;;) {
                        const uint  vi_n    = vi + 8u;
                        const uint4 raw_n   = (vi_n < full_v4) ? W_row[vi_n] : uint4(0u);
                        const float scale_n = (vi_n < full_v4) ? float(S_row[vi_n >> 1]) : 0.0f;
                        const uint  k0      = vi * 80u;
                        float partial[MT];
                        #pragma clang loop unroll(full)
                        for (uint m = 0u; m < MT; ++m) partial[m] = 0.0f;

                        #pragma clang loop unroll(full)
                        for (uint c = 0u; c < 4u; ++c) {
                            half4 w0, w1, w2, w3, w4;
                            if (USE_MUL) unpack_base243_u32_mulshift(raw[c], w0, w1, w2, w3, w4);
                            else         unpack_base243_u32_lut(raw[c], w_lut_lo, w_lut_hi, w0, w1, w2, w3, w4);
                            const uint kc = k0 + c * 20u;
                            #pragma clang loop unroll(full)
                            for (uint m = 0u; m < MT; ++m) {
                                if (MT == 1u || MT == 2u || m < m_count) {
                                    partial[m] += dot20_act_aligned_f(w0, w1, w2, w3, w4, X + (m_base + m) * p.K + kc);
                                }
                            }
                        }
                        #pragma clang loop unroll(full)
                        for (uint m = 0u; m < MT; ++m) {
                            if (MT == 1u || MT == 2u || m < m_count) {
                                acc[m] += scale * partial[m];
                            }
                        }
                        if (vi_n >= full_v4) break;
                        vi = vi_n; raw = raw_n; scale = scale_n;
                    }
                }
            }
        }
        const uint start_v = fast_k ? full_v4 : 0u;
        for (uint v_base = start_v; v_base < total_v4; v_base += 8u) {
            const uint v_idx = v_base + sub_lane;
            if (v_idx < total_v4) {
                const uint4 raw   = W_row[v_idx];
                const float scale = float(S_row[v_idx >> 1]);
                const uint  k0    = v_idx * 80u;
                float partial[MT];
                #pragma clang loop unroll(full)
                for (uint m = 0u; m < MT; ++m) partial[m] = 0.0f;

                #pragma clang loop unroll(full)
                for (uint c = 0u; c < 4u; ++c) {
                    const uint kc = k0 + c * 20u;
                    if (kc >= p.K) continue;
                    half4 w0, w1, w2, w3, w4;
                    if (USE_MUL) unpack_base243_u32_mulshift(raw[c], w0, w1, w2, w3, w4);
                    else         unpack_base243_u32_lut(raw[c], w_lut_lo, w_lut_hi, w0, w1, w2, w3, w4);
                    #pragma clang loop unroll(full)
                    for (uint m = 0u; m < MT; ++m) {
                        if (MT == 1u || MT == 2u || m < m_count) {
                            partial[m] += dot20_act(w0, w1, w2, w3, w4, X + (m_base + m) * p.K, kc, p.K);
                        }
                    }
                }
                #pragma clang loop unroll(full)
                for (uint m = 0u; m < MT; ++m) {
                    if (MT == 1u || MT == 2u || m < m_count) {
                        acc[m] += scale * partial[m];
                    }
                }
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint m = 0u; m < MT; ++m) {
        if (MT == 1u || MT == 2u || m < m_count) {
            float v = acc[m];
            v += simd_shuffle_xor(v, 4u);
            v += simd_shuffle_xor(v, 2u);
            v += simd_shuffle_xor(v, 1u);
            if (sub_lane == 0u && row < p.N) {
                Y[(m_base + m) * p.N + row] = half(v);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 3. Base-243 GEMV: uint4 coalesced loads + division-free ushort4 mulshift unpack
//    (aligned half4 X, FP32 partial accum, MT=1/2/4/8 specialized, PIPE for MT==2)
// -----------------------------------------------------------------------------
kernel void gemv_base243_mulshift(
    device const half*    X      [[buffer(0)]],
    device const uint4*   W      [[buffer(1)]],
    device const half*    scales [[buffer(2)]],
    device half*          Y      [[buffer(3)]],
    constant LinearParams& p     [[buffer(4)]],
    uint                  sg_id  [[simdgroup_index_in_threadgroup]],
    uint                  lane   [[thread_index_in_simdgroup]],
    uint2                 tg_pos [[threadgroup_position_in_grid]]
) {
    const uint m_base = tg_pos.y * 8u;
    if (m_base >= p.M) return;

    const uint row_in_sg  = lane >> 3;
    const uint sub_lane   = lane & 7u;
    const uint row        = tg_pos.x * 16u + sg_id * 4u + row_in_sg;
    const uint m_count    = min(8u, p.M - m_base);
    const uint total_vec4 = p.num_k_blocks * 2u;

    device const uint4* W_row = W + row * total_vec4;
    device const half*  S_row = scales + row * p.num_k_blocks;
    threadgroup char4 dummy_lo[1];
    threadgroup char  dummy_hi[1];

    if (m_count == 1u) {
        gemv_base243_impl<1u, true, false>(X, W_row, S_row, Y, dummy_lo, dummy_hi, p, row, sub_lane, m_base, 1u);
    } else if (m_count == 2u) {
        gemv_base243_impl<2u, true, true>(X, W_row, S_row, Y, dummy_lo, dummy_hi, p, row, sub_lane, m_base, 2u);
    } else if (m_count <= 4u) {
        gemv_base243_impl<4u, true, false>(X, W_row, S_row, Y, dummy_lo, dummy_hi, p, row, sub_lane, m_base, m_count);
    } else {
        gemv_base243_impl<8u, true, false>(X, W_row, S_row, Y, dummy_lo, dummy_hi, p, row, sub_lane, m_base, m_count);
    }
}

// -----------------------------------------------------------------------------
// 4. Base-243 GEMV: uint4 loads + 243x5 threadgroup LUT + aligned half4 X
//    (FP32 partial accum, MT=1/2/4/8 specialized)
// -----------------------------------------------------------------------------
kernel void gemv_base243_lut(
    device const half*    X      [[buffer(0)]],
    device const uint4*   W      [[buffer(1)]],
    device const half*    scales [[buffer(2)]],
    device half*          Y      [[buffer(3)]],
    constant LinearParams& p     [[buffer(4)]],
    uint                  tid    [[thread_index_in_threadgroup]],
    uint                  sg_id  [[simdgroup_index_in_threadgroup]],
    uint                  lane   [[thread_index_in_simdgroup]],
    uint2                 tg_pos [[threadgroup_position_in_grid]]
) {
    const uint m_base = tg_pos.y * 8u;
    if (m_base >= p.M) return;

    threadgroup char4 w_lut_lo[256];
    threadgroup char  w_lut_hi[256];

    for (uint idx = tid; idx < 243u; idx += 128u) {
        const uint q0 = (idx * 171u) >> 9; const char t0 = char(int(idx - 3u * q0) - 1);
        const uint q1 = (q0  * 171u) >> 9; const char t1 = char(int(q0  - 3u * q1) - 1);
        const uint q2 = (q1  * 171u) >> 9; const char t2 = char(int(q1  - 3u * q2) - 1);
        const uint q3 = (q2  * 171u) >> 9; const char t3 = char(int(q2  - 3u * q3) - 1);
        const char t4 = char(int(q3) - 1);
        w_lut_lo[idx] = char4(t0, t1, t2, t3);
        w_lut_hi[idx] = t4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row_in_sg  = lane >> 3;
    const uint sub_lane   = lane & 7u;
    const uint row        = tg_pos.x * 16u + sg_id * 4u + row_in_sg;
    const uint m_count    = min(8u, p.M - m_base);
    const uint total_vec4 = p.num_k_blocks * 2u;

    device const uint4* W_row = W + row * total_vec4;
    device const half*  S_row = scales + row * p.num_k_blocks;

    if (m_count == 1u) {
        gemv_base243_impl<1u, false, false>(X, W_row, S_row, Y, w_lut_lo, w_lut_hi, p, row, sub_lane, m_base, 1u);
    } else if (m_count == 2u) {
        gemv_base243_impl<2u, false, false>(X, W_row, S_row, Y, w_lut_lo, w_lut_hi, p, row, sub_lane, m_base, 2u);
    } else if (m_count <= 4u) {
        gemv_base243_impl<4u, false, false>(X, W_row, S_row, Y, w_lut_lo, w_lut_hi, p, row, sub_lane, m_base, m_count);
    } else {
        gemv_base243_impl<8u, false, false>(X, W_row, S_row, Y, w_lut_lo, w_lut_hi, p, row, sub_lane, m_base, m_count);
    }
}

// -----------------------------------------------------------------------------
// 5. Base-243 T-MAC / Four-Russians GEMV: mirror-symmetric 122x32 activation LUT
//    (act_lut[242 - b] == -act_lut[b], act_lut[121] == 0.0h -> 7.6 KB SRAM).
//    Built cooperatively by all 128 threads, reused across 128 output rows / TG.
// -----------------------------------------------------------------------------
kernel void gemv_base243_tmac(
    device const half*    X      [[buffer(0)]],
    device const uchar*   W      [[buffer(1)]],
    device const half*    scales [[buffer(2)]],
    device half*          Y      [[buffer(3)]],
    constant LinearParams& p     [[buffer(4)]],
    uint                  tid    [[thread_index_in_threadgroup]],
    uint                  sg_id  [[simdgroup_index_in_threadgroup]],
    uint                  lane   [[thread_index_in_simdgroup]],
    uint2                 tg_pos [[threadgroup_position_in_grid]]
) {
    const uint m = tg_pos.y;
    if (m >= p.M) return;

    // Mirror-symmetric transposed [122][32] layout (~7.6 KB): lane `lane` reads column `lane`
    threadgroup half act_lut[122][32];

    device const half* Xm = X + m * p.K;
    const uint row_base = tg_pos.x * 128u + sg_id * 32u;
    const uint row_byte_stride = p.num_k_blocks * 32u;

    float acc[32];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 32u; ++r) acc[r] = 0.0f;

    const uint g    = tid & 31u; // group 0..31 within 160-trit block
    const uint part = tid >> 5;  // 0..3 across the 4 simdgroups

    for (uint blk_base = 0u; blk_base < p.num_k_blocks; blk_base += 4u) {
        const uint sub_cnt = min(4u, p.num_k_blocks - blk_base);

        // Preload 4 blocks (128 contiguous bytes = 1 full DRAM cache line) of W per row
        // and 1 scale quad per lane (row = row_base + lane, broadcast across simdgroup)
        uint  wb[32];
        half4 my_s4 = half4(0.0h);
        if (row_base < p.N) {
            if (row_base + lane < p.N) {
                if (sub_cnt == 4u) {
                    my_s4 = load_x4_fast(scales + (row_base + lane) * p.num_k_blocks + blk_base);
                } else {
                    my_s4 = load_x4_safe(scales + (row_base + lane) * p.num_k_blocks, blk_base, p.num_k_blocks);
                }
            }
            const uint off0 = blk_base * 32u + lane;
            if (sub_cnt == 4u) {
                #pragma clang loop unroll(full)
                for (uint r = 0u; r < 32u; ++r) {
                    device const uchar* wr = W + (row_base + r) * row_byte_stride + off0;
                    wb[r] = uint(wr[0]) | (uint(wr[32]) << 8) | (uint(wr[64]) << 16) | (uint(wr[96]) << 24);
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint r = 0u; r < 32u; ++r) {
                    device const uchar* wr = W + (row_base + r) * row_byte_stride + off0;
                    uint packed_b = uint(wr[0]);
                    if (sub_cnt > 1u) packed_b |= uint(wr[32]) << 8;
                    if (sub_cnt > 2u) packed_b |= uint(wr[64]) << 16;
                    wb[r] = packed_b;
                }
            }
        }

        for (uint sub = 0u; sub < sub_cnt; ++sub) {
            const uint  blk = blk_base + sub;
            const uint  k0  = blk * 160u + g * 5u;
            const float x0  = (k0 + 0u < p.K) ? float(Xm[k0 + 0u]) : 0.0f;
            const float x1  = (k0 + 1u < p.K) ? float(Xm[k0 + 1u]) : 0.0f;
            const float x2  = (k0 + 2u < p.K) ? float(Xm[k0 + 2u]) : 0.0f;
            const float x3  = (k0 + 3u < p.K) ? float(Xm[k0 + 3u]) : 0.0f;
            const float x4  = (k0 + 4u < p.K) ? float(Xm[k0 + 4u]) : 0.0f;

            const float base34 = (part == 3u) ? (-x3) : (-x4 + float(int(part) - 1) * x3);
            uint idx = part * 27u;
            #pragma clang loop unroll(full)
            for (int w2 = -1; w2 <= 1; ++w2) {
                const float s2 = base34 + float(w2) * x2;
                #pragma clang loop unroll(full)
                for (int w1 = -1; w1 <= 1; ++w1) {
                    const float s1 = s2 + float(w1) * x1;
                    act_lut[idx + 0u][g] = half(s1 - x0);
                    act_lut[idx + 1u][g] = half(s1);
                    act_lut[idx + 2u][g] = half(s1 + x0);
                    idx += 3u;
                }
            }

            const float extra_s1  = (part == 3u) ? (-x1) : (-x2 + float(int(part) - 1) * x1);
            const uint  extra_idx = 108u + part * 3u;
            act_lut[extra_idx + 0u][g] = half(extra_s1 - x0);
            act_lut[extra_idx + 1u][g] = half(extra_s1);
            act_lut[extra_idx + 2u][g] = half(extra_s1 + x0);

            if (part == 0u) act_lut[120][g] = half(-x0);
            if (part == 1u) act_lut[121][g] = 0.0h;

            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (row_base < p.N) {
                const uint  shift = sub * 8u;
                const float my_s  = float((sub == 0u) ? my_s4.x : ((sub == 1u) ? my_s4.y : ((sub == 2u) ? my_s4.z : my_s4.w)));
                #pragma clang loop unroll(full)
                for (uint r = 0u; r < 32u; ++r) {
                    const uint  b   = (wb[r] >> shift) & 0xFFu;
                    const bool  neg = (b > 121u);
                    const uint  li  = neg ? (242u - b) : b;
                    const half  lv  = act_lut[li][lane];
                    const float val = float(neg ? -lv : lv);
                    const float s   = simd_broadcast(my_s, ushort(r));
                    acc[r] += s * val;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (row_base < p.N) {
        for (uint r = 0u; r < 32u; ++r) {
            const float total = simd_sum(acc[r]);
            const uint  row   = row_base + r;
            if (lane == 0u && row < p.N) {
                Y[m * p.N + row] = half(total);
            }
        }
    }
}


// -----------------------------------------------------------------------------
// Shared Prefill GEMM Tiled Helpers (BM=64, BN=64, BK=32, 256 threads = 8 SGs)
//   Each simdgroup computes a 32x16 sub-tile (4x2 = 8 float 8x8 accumulators)
//   As[64][36] + Bs[64][36] row-major (~9.2 KB total SRAM -> high occupancy)
// -----------------------------------------------------------------------------
inline void load_x_tile_64x32(
    device const half* X,
    threadgroup half*  As, // [64][36]
    uint               m_base,
    uint               k_base,
    uint               M,
    uint               K,
    uint               tid
) {
    #pragma clang loop unroll(full)
    for (uint u = 0u; u < 2u; ++u) {
        const uint idx   = u * 256u + tid;
        const uint a_row = idx >> 3;
        const uint a_col = (idx & 7u) * 4u;
        const uint gm    = m_base + a_row;
        const uint gk    = k_base + a_col;
        half4 xv = half4(0.0h);
        if (gm < M) {
            if (gk + 4u <= K) {
                xv = load_x4_fast(X + gm * K + gk);
            } else if (gk < K) {
                xv = load_x4_safe(X + gm * K, gk, K);
            }
        }
        *reinterpret_cast<threadgroup half4*>(As + a_row * 36u + a_col) = xv;
    }
}

inline void mma_step_64x64x32_8sg(
    const threadgroup half*               As, // [64][36]
    const threadgroup half*               Bs, // [64][36] (row-major N x K)
    thread simdgroup_matrix<float, 8, 8>* acc,
    uint                                  sg_m,
    uint                                  sg_n
) {
    #pragma clang loop unroll(full)
    for (uint kk = 0u; kk < 32u; kk += 8u) {
        simdgroup_matrix<half, 8, 8> b0, b1;
        simdgroup_load(b0, Bs + (sg_n + 0u) * 36u + kk, 36u, ulong2(0), true);
        simdgroup_load(b1, Bs + (sg_n + 8u) * 36u + kk, 36u, ulong2(0), true);
        #pragma clang loop unroll(full)
        for (uint mi = 0u; mi < 4u; ++mi) {
            simdgroup_matrix<half, 8, 8> a_frag;
            simdgroup_load(a_frag, As + (sg_m + mi * 8u) * 36u + kk, 36u);
            simdgroup_multiply_accumulate(acc[mi * 2u + 0u], a_frag, b0, acc[mi * 2u + 0u]);
            simdgroup_multiply_accumulate(acc[mi * 2u + 1u], a_frag, b1, acc[mi * 2u + 1u]);
        }
    }
}

inline void store_y_tile_64x64_8sg(
    device half*                          Y,
    threadgroup float*                    my_c, // [72] (8 x 9)
    thread simdgroup_matrix<float, 8, 8>* acc,
    uint                                  m_base,
    uint                                  n_base,
    uint                                  sg_m,
    uint                                  sg_n,
    uint                                  lane,
    uint                                  M,
    uint                                  N
) {
    const uint r = lane >> 2;
    const uint c = (lane & 3u) * 2u;
    #pragma clang loop unroll(full)
    for (uint mi = 0u; mi < 4u; ++mi) {
        const uint gm = m_base + sg_m + mi * 8u + r;
        #pragma clang loop unroll(full)
        for (uint ni = 0u; ni < 2u; ++ni) {
            simdgroup_store(acc[mi * 2u + ni], my_c, 9u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (gm < M) {
                const uint gn = n_base + sg_n + ni * 8u + c;
                if (gn + 1u < N) {
                    const half h0 = half(my_c[r * 9u + c + 0u]);
                    const half h1 = half(my_c[r * 9u + c + 1u]);
                    *reinterpret_cast<device packed_half2*>(Y + gm * N + gn) = packed_half2(h0, h1);
                } else if (gn < N) {
                    Y[gm * N + gn] = half(my_c[r * 9u + c + 0u]);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// -----------------------------------------------------------------------------
// 6. Prefill 2-bit Tiled GEMM (8 SG, BM=64, BN=64, BK=32, row-major transpose B)
// -----------------------------------------------------------------------------
kernel void gemm_2bit_tiled(
    device const half*    X      [[buffer(0)]],
    device const uint*    W      [[buffer(1)]],
    device const half*    scales [[buffer(2)]],
    device half*          Y      [[buffer(3)]],
    constant LinearParams& p     [[buffer(4)]],
    uint                  tid    [[thread_index_in_threadgroup]],
    uint                  sg_id  [[simdgroup_index_in_threadgroup]],
    uint                  lane   [[thread_index_in_simdgroup]],
    uint2                 tg_pos [[threadgroup_position_in_grid]]
) {
    const uint n_base = tg_pos.x * 64u;
    const uint m_base = tg_pos.y * 64u;
    if (m_base >= p.M || n_base >= p.N_padded) return;

    threadgroup half  As[64][36];
    threadgroup half  Bs[64][36];
    threadgroup float Cs[8][72];

    const uint sg_m = (sg_id >> 2) * 32u; // 0 or 32
    const uint sg_n = (sg_id & 3u) * 16u; // 0, 16, 32, 48

    simdgroup_matrix<float, 8, 8> acc[8];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) {
        acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint num_k_tiles = p.K_padded >> 5;
    const uint nt_base     = (tg_pos.x * num_k_tiles) * 128u;
    const uint n_local     = tid >> 1;
    const uint k_half      = (tid & 1u) << 4;

    uint k_block = 0u;
    uint sub_kt  = 0u;
    half scale   = 0.0h;

    for (uint kt = 0u; kt < num_k_tiles; ++kt) {
        load_x_tile_64x32(X, &As[0][0], m_base, kt * 32u, p.M, p.K, tid);

        if (tid < 128u) {
            if (sub_kt == 0u) {
                scale = scales[k_block * p.N_padded + n_base + n_local];
            }
            const uint u = W[nt_base + kt * 128u + tid];
            #pragma clang loop unroll(full)
            for (uint g = 0u; g < 4u; ++g) {
                const half4 w = (half4(as_type<uchar4>((u >> (g * 2u)) & 0x03030303u)) - half4(1.0h)) * scale;
                *reinterpret_cast<threadgroup half4*>(&Bs[n_local][k_half + g * 4u]) = w;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_step_64x64x32_8sg(&As[0][0], &Bs[0][0], acc, sg_m, sg_n);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (++sub_kt == 5u) {
            sub_kt = 0u;
            ++k_block;
        }
    }

    store_y_tile_64x64_8sg(Y, &Cs[sg_id][0], acc, m_base, n_base, sg_m, sg_n, lane, p.M, p.N);
}

// -----------------------------------------------------------------------------
// 7. Prefill int8 Tiled GEMM (8 SG, BM=64, BN=64, BK=32, row-major transpose B)
// -----------------------------------------------------------------------------
kernel void gemm_int8_tiled(
    device const half*    X      [[buffer(0)]],
    device const int4*    W      [[buffer(1)]],
    device const half*    scales [[buffer(2)]],
    device half*          Y      [[buffer(3)]],
    constant LinearParams& p     [[buffer(4)]],
    uint                  tid    [[thread_index_in_threadgroup]],
    uint                  sg_id  [[simdgroup_index_in_threadgroup]],
    uint                  lane   [[thread_index_in_simdgroup]],
    uint2                 tg_pos [[threadgroup_position_in_grid]]
) {
    const uint n_base = tg_pos.x * 64u;
    const uint m_base = tg_pos.y * 64u;
    if (m_base >= p.M || n_base >= p.N_padded) return;

    threadgroup half  As[64][36];
    threadgroup half  Bs[64][36];
    threadgroup float Cs[8][72];

    const uint sg_m = (sg_id >> 2) * 32u;
    const uint sg_n = (sg_id & 3u) * 16u;

    simdgroup_matrix<float, 8, 8> acc[8];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) {
        acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint num_k_tiles = p.K_padded >> 5;
    const uint nt_base     = (tg_pos.x * num_k_tiles) * 128u;
    const uint n_local     = tid >> 1;
    const uint k_half      = (tid & 1u) << 4;

    uint k_block = 0u;
    uint sub_kt  = 0u;
    half scale   = 0.0h;

    for (uint kt = 0u; kt < num_k_tiles; ++kt) {
        load_x_tile_64x32(X, &As[0][0], m_base, kt * 32u, p.M, p.K, tid);

        if (tid < 128u) {
            if (sub_kt == 0u) {
                scale = scales[k_block * p.N_padded + n_base + n_local];
            }
            const int4 raw      = W[nt_base + kt * 128u + tid];
            const int  words[4] = {raw.x, raw.y, raw.z, raw.w};
            #pragma clang loop unroll(full)
            for (uint g = 0u; g < 4u; ++g) {
                const half4 w = half4(as_type<char4>(words[g])) * scale;
                *reinterpret_cast<threadgroup half4*>(&Bs[n_local][k_half + g * 4u]) = w;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_step_64x64x32_8sg(&As[0][0], &Bs[0][0], acc, sg_m, sg_n);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (++sub_kt == 5u) {
            sub_kt = 0u;
            ++k_block;
        }
    }

    store_y_tile_64x64_8sg(Y, &Cs[sg_id][0], acc, m_base, n_base, sg_m, sg_n, lane, p.M, p.N);
}

// -----------------------------------------------------------------------------
// 8. Prefill FP16 Reference Tiled GEMM (8 SG, BM=64, BN=64, BK=32)
// -----------------------------------------------------------------------------
kernel void gemm_fp16_ref(
    device const half*    X      [[buffer(0)]],
    device const half*    W      [[buffer(1)]],
    device const half*    scales [[buffer(2)]],
    device half*          Y      [[buffer(3)]],
    constant LinearParams& p     [[buffer(4)]],
    uint                  tid    [[thread_index_in_threadgroup]],
    uint                  sg_id  [[simdgroup_index_in_threadgroup]],
    uint                  lane   [[thread_index_in_simdgroup]],
    uint2                 tg_pos [[threadgroup_position_in_grid]]
) {
    (void)scales;
    const uint n_base = tg_pos.x * 64u;
    const uint m_base = tg_pos.y * 64u;
    if (m_base >= p.M || n_base >= p.N_padded) return;

    threadgroup half  As[64][36];
    threadgroup half  Bs[64][36];
    threadgroup float Cs[8][72];

    const uint sg_m = (sg_id >> 2) * 32u;
    const uint sg_n = (sg_id & 3u) * 16u;

    simdgroup_matrix<float, 8, 8> acc[8];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) {
        acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint num_k_tiles = p.K_padded >> 5;
    for (uint kt = 0u; kt < num_k_tiles; ++kt) {
        const uint k_base = kt * 32u;
        load_x_tile_64x32(X, &As[0][0], m_base, k_base, p.M, p.K, tid);

        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 2u; ++u) {
            const uint  idx = u * 256u + tid;
            const uint  b_n = idx >> 3;
            const uint  b_k = (idx & 7u) * 4u;
            const half4 wv  = load_x4_fast(W + (n_base + b_n) * p.K_padded + (k_base + b_k));
            *reinterpret_cast<threadgroup half4*>(&Bs[b_n][b_k]) = wv;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_step_64x64x32_8sg(&As[0][0], &Bs[0][0], acc, sg_m, sg_n);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    store_y_tile_64x64_8sg(Y, &Cs[sg_id][0], acc, m_base, n_base, sg_m, sg_n, lane, p.M, p.N);
}

// -----------------------------------------------------------------------------
// 9. Per-channel Base-243 1-LUT threadgroup half4 GEMV (2 KB SRAM, signed
//    {-1,0,+1}, branchless 5th trit, half4 FMA, 4 SG x 4 rows x 8 lanes = 16 rows/TG).
// -----------------------------------------------------------------------------
struct SublnParams {
    uint  n_heads;
    uint  head_dim;
    float eps;
    uint  pad;
};

template <uint MT, bool PIPE>
inline void gemv_base243_perch_impl(
    device const half*       X,
    device const uint4*      W_row,
    device const half*       scales,
    device half*             Y,
    const threadgroup half4* w_lut_lo,
    constant LinearParams&   p,
    uint                     row,
    uint                     sub_lane,
    uint                     m_base,
    uint                     m_count,
    float                    extra_scale = 1.0f
) {
    const uint total_v4 = p.num_k_blocks * 2u;
    const uint full_v4  = min(total_v4, p.K / 80u);
    const bool fast_k   = ((p.K & 3u) == 0u);
    float acc[MT];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < MT; ++m) acc[m] = 0.0f;

    if (row < p.N) {
        if (fast_k && MT == 1u) {
            uint vi = sub_lane;
            if (vi < full_v4) {
                uint4 raw = W_row[vi];
                device const half4* X4 = reinterpret_cast<device const half4*>(X + m_base * p.K);
                for (;;) {
                    const uint  vi_n  = vi + 8u;
                    const uint4 raw_n = (PIPE && vi_n < full_v4) ? W_row[vi_n] : uint4(0u);
                    device const half4* xp = X4 + vi * 20u;
                    half4 ha = half4(0.0h);
                    #pragma clang loop unroll(full)
                    for (uint c = 0u; c < 4u; ++c) {
                        const uchar4 b = as_type<uchar4>(raw[c]);
                        const half4 l0 = w_lut_lo[b.x]; const half h0 = half(int(b.x >= 162u) - int(b.x < 81u));
                        const half4 l1 = w_lut_lo[b.y]; const half h1 = half(int(b.y >= 162u) - int(b.y < 81u));
                        const half4 l2 = w_lut_lo[b.z]; const half h2 = half(int(b.z >= 162u) - int(b.z < 81u));
                        const half4 l3 = w_lut_lo[b.w]; const half h3 = half(int(b.w >= 162u) - int(b.w < 81u));
                        device const half4* x = xp + c * 5u;
                        ha = fma(l0, x[0], ha);
                        ha = fma(half4(h0, l1.x, l1.y, l1.z), x[1], ha);
                        ha = fma(half4(l1.w, h1, l2.x, l2.y), x[2], ha);
                        ha = fma(half4(l2.z, l2.w, h2, l3.x), x[3], ha);
                        ha = fma(half4(l3.y, l3.z, l3.w, h3), x[4], ha);
                    }
                    acc[0] += float(ha.x + ha.y) + float(ha.z + ha.w);
                    if (vi_n >= full_v4) break;
                    vi = vi_n;
                    raw = PIPE ? raw_n : W_row[vi];
                }
            }
        } else if (fast_k) {
            for (uint vi = sub_lane; vi < full_v4; vi += 8u) {
                const uint4 raw = W_row[vi];
                const uint  k0  = vi * 80u;
                #pragma clang loop unroll(full)
                for (uint c = 0u; c < 4u; ++c) {
                    const uchar4 b = as_type<uchar4>(raw[c]);
                    const half4 l0 = w_lut_lo[b.x]; const half h0 = half(int(b.x >= 162u) - int(b.x < 81u));
                    const half4 l1 = w_lut_lo[b.y]; const half h1 = half(int(b.y >= 162u) - int(b.y < 81u));
                    const half4 l2 = w_lut_lo[b.z]; const half h2 = half(int(b.z >= 162u) - int(b.z < 81u));
                    const half4 l3 = w_lut_lo[b.w]; const half h3 = half(int(b.w >= 162u) - int(b.w < 81u));
                    const half4 w1 = half4(h0, l1.x, l1.y, l1.z);
                    const half4 w2 = half4(l1.w, h1, l2.x, l2.y);
                    const half4 w3 = half4(l2.z, l2.w, h2, l3.x);
                    const half4 w4 = half4(l3.y, l3.z, l3.w, h3);
                    const uint kc = k0 + c * 20u;
                    #pragma clang loop unroll(full)
                    for (uint m = 0u; m < MT; ++m) {
                        if (MT == 2u || m < m_count) {
                            acc[m] += dot20_act_aligned_f(l0, w1, w2, w3, w4, X + (m_base + m) * p.K + kc);
                        }
                    }
                }
            }
        }
        const uint start_v = fast_k ? full_v4 : 0u;
        for (uint v_base = start_v; v_base < total_v4; v_base += 8u) {
            const uint v_idx = v_base + sub_lane;
            if (v_idx < total_v4) {
                const uint4 raw = W_row[v_idx];
                const uint  k0  = v_idx * 80u;
                #pragma clang loop unroll(full)
                for (uint c = 0u; c < 4u; ++c) {
                    const uint kc = k0 + c * 20u;
                    if (kc >= p.K) continue;
                    const uchar4 b = as_type<uchar4>(raw[c]);
                    const half4 l0 = w_lut_lo[b.x]; const half h0 = half(int(b.x >= 162u) - int(b.x < 81u));
                    const half4 l1 = w_lut_lo[b.y]; const half h1 = half(int(b.y >= 162u) - int(b.y < 81u));
                    const half4 l2 = w_lut_lo[b.z]; const half h2 = half(int(b.z >= 162u) - int(b.z < 81u));
                    const half4 l3 = w_lut_lo[b.w]; const half h3 = half(int(b.w >= 162u) - int(b.w < 81u));
                    const half4 w1 = half4(h0, l1.x, l1.y, l1.z);
                    const half4 w2 = half4(l1.w, h1, l2.x, l2.y);
                    const half4 w3 = half4(l2.z, l2.w, h2, l3.x);
                    const half4 w4 = half4(l3.y, l3.z, l3.w, h3);
                    #pragma clang loop unroll(full)
                    for (uint m = 0u; m < MT; ++m) {
                        if (MT == 1u || MT == 2u || m < m_count) {
                            acc[m] += dot20_act(l0, w1, w2, w3, w4, X + (m_base + m) * p.K, kc, p.K);
                        }
                    }
                }
            }
        }
    }

    const float scale = (row < p.N) ? (float(scales[row]) * extra_scale) : 0.0f;
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < MT; ++m) {
        if (MT == 1u || MT == 2u || m < m_count) {
            float v = acc[m];
            v += simd_shuffle_xor(v, 4u);
            v += simd_shuffle_xor(v, 2u);
            v += simd_shuffle_xor(v, 1u);
            if (sub_lane == 0u && row < p.N) {
                Y[(m_base + m) * p.N + row] = half(v * scale);
            }
        }
    }
}

kernel void gemv_base243_swar_perch(
    device const half*     X      [[buffer(0)]],
    device const uint4*    W      [[buffer(1)]],
    device const half*     scales [[buffer(2)]],
    device half*           Y      [[buffer(3)]],
    constant LinearParams& p      [[buffer(4)]],
    uint                   tid    [[thread_index_in_threadgroup]],
    uint                   sg_id  [[simdgroup_index_in_threadgroup]],
    uint                   lane   [[thread_index_in_simdgroup]],
    uint2                  tg_pos [[threadgroup_position_in_grid]]
) {
    threadgroup half4 w_lut_lo[256];
    for (uint idx = tid; idx < 243u; idx += 64u) {
        const uint q0 = (idx * 171u) >> 9, q1 = (q0 * 171u) >> 9, q2 = (q1 * 171u) >> 9, q3 = (q2 * 171u) >> 9;
        w_lut_lo[idx] = half4(half(int(idx - 3u * q0) - 1), half(int(q0 - 3u * q1) - 1),
                              half(int(q1  - 3u * q2) - 1), half(int(q2 - 3u * q3) - 1));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row_in_sg = lane >> 3;
    const uint sub_lane  = lane & 7u;
    const uint row       = tg_pos.x * 8u + sg_id * 4u + row_in_sg;
    const uint m_base    = tg_pos.y * 8u;
    if (m_base >= p.M) return;
    const uint m_count   = min(8u, p.M - m_base);
    device const uint4* W_row = W + row * (p.num_k_blocks * 2u);

    if (m_count == 1u)      gemv_base243_perch_impl<1u, true>(X, W_row, scales, Y, w_lut_lo, p, row, sub_lane, m_base, 1u);
    else if (m_count == 2u) gemv_base243_perch_impl<2u, false>(X, W_row, scales, Y, w_lut_lo, p, row, sub_lane, m_base, 2u);
    else if (m_count <= 4u) gemv_base243_perch_impl<4u, false>(X, W_row, scales, Y, w_lut_lo, p, row, sub_lane, m_base, m_count);
    else                    gemv_base243_perch_impl<8u, false>(X, W_row, scales, Y, w_lut_lo, p, row, sub_lane, m_base, m_count);
}

kernel void gemv_base243_swar_perch_m1_subln(
    device const half*     X      [[buffer(0)]],
    device const uint4*    W      [[buffer(1)]],
    device const half*     scales [[buffer(2)]],
    device half*           Y      [[buffer(3)]],
    device const float*    aux    [[buffer(4)]],
    constant LinearParams& p      [[buffer(5)]],
    constant SublnParams&  sp     [[buffer(6)]],
    uint                   tid    [[thread_index_in_threadgroup]],
    uint                   sg_id  [[simdgroup_index_in_threadgroup]],
    uint                   lane   [[thread_index_in_simdgroup]],
    uint                   tg_id  [[threadgroup_position_in_grid]]
) {
    threadgroup half4 w_lut_lo[256];
    for (uint idx = tid; idx < 243u; idx += 64u) {
        const uint q0 = (idx * 171u) >> 9, q1 = (q0 * 171u) >> 9, q2 = (q1 * 171u) >> 9, q3 = (q2 * 171u) >> 9;
        w_lut_lo[idx] = half4(half(int(idx - 3u * q0) - 1), half(int(q0 - 3u * q1) - 1),
                              half(int(q1  - 3u * q2) - 1), half(int(q2 - 3u * q3) - 1));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ss = 0.0f;
    for (uint h = 0u; h < sp.n_heads; ++h) ss += aux[1u + h];
    const float mean_sq = ss / float(sp.n_heads * sp.head_dim);
    const float inv_rms = (mean_sq + sp.eps > 0.0f) ? rsqrt(mean_sq + sp.eps) : 0.0f;

    const uint row_in_sg = lane >> 3;
    const uint sub_lane  = lane & 7u;
    const uint row       = tg_id * 8u + sg_id * 4u + row_in_sg;
    device const uint4* W_row = W + row * (p.num_k_blocks * 2u);
    gemv_base243_perch_impl<1u, true>(X, W_row, scales, Y, w_lut_lo, p, row, sub_lane, 0u, 1u, inv_rms);
}

// -----------------------------------------------------------------------------
// 10. Per-channel 2-bit SWAR GEMV (zero threadgroup mem, zero barriers, zero
//     block-scale lookups, software-pipelined uint4 prefetch for MT<=2).
// -----------------------------------------------------------------------------
template <uint MT, bool PIPE>
inline void gemv_2bit_perch_impl(
    device const half*     X,
    device const uint*     W_row,
    device const half*     scales,
    device half*           Y,
    constant LinearParams& p,
    uint                   row,
    uint                   sub_lane,
    uint                   m_base,
    uint                   m_count
) {
    const uint total_u32 = p.num_k_blocks * 10u;
    const uint full_u4   = min(total_u32 >> 2, p.K >> 6);
    const bool fast_k    = ((p.K & 3u) == 0u) && ((p.w2bit_row_u32_stride & 3u) == 0u);
    float acc[MT];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < MT; ++m) acc[m] = 0.0f;

    if (row < p.N) {
        if (fast_k && MT == 1u) {
            device const uint4* Wr4 = reinterpret_cast<device const uint4*>(W_row);
            for (uint vi = sub_lane; vi < full_u4; vi += 8u) {
                const uint4 raw = Wr4[vi];
                device const half4* xp = reinterpret_cast<device const half4*>(X + m_base * p.K + vi * 64u);
                half4 h0 = half4(0.0h), h1 = half4(0.0h), sx = half4(0.0h);
                #pragma clang loop unroll(full)
                for (uint c = 0u; c < 4u; ++c) {
                    const uint u = raw[c];
                    const half4 x0 = xp[c*4+0], x1 = xp[c*4+1], x2 = xp[c*4+2], x3 = xp[c*4+3];
                    h0 = fma(half4(as_type<uchar4>((u >> 0) & 0x03030303u)), x0, h0);
                    h1 = fma(half4(as_type<uchar4>((u >> 2) & 0x03030303u)), x1, h1);
                    h0 = fma(half4(as_type<uchar4>((u >> 4) & 0x03030303u)), x2, h0);
                    h1 = fma(half4(as_type<uchar4>((u >> 6) & 0x03030303u)), x3, h1);
                    sx += (x0 + x1) + (x2 + x3);
                }
                const half4 d = (h0 + h1) - sx;
                acc[0] += float(d.x + d.y) + float(d.z + d.w);
            }
        } else if (fast_k) {
            device const uint4* Wr4 = reinterpret_cast<device const uint4*>(W_row);
            uint vi = sub_lane;
            if (vi < full_u4) {
                uint4 raw = Wr4[vi];
                for (;;) {
                    const uint  vi_n  = vi + 8u;
                    const uint4 raw_n = (PIPE && vi_n < full_u4) ? Wr4[vi_n] : uint4(0u);
                    const uint  k0    = vi * 64u;
                    #pragma clang loop unroll(full)
                    for (uint c = 0u; c < 4u; ++c) {
                        half4 w0, w1, w2, w3;
                        unpack_2bit_u32(raw[c], w0, w1, w2, w3);
                        #pragma clang loop unroll(full)
                        for (uint m = 0u; m < MT; ++m) {
                            if (MT == 1u || MT == 2u || m < m_count) {
                                device const half4* xp = reinterpret_cast<device const half4*>(
                                    X + (m_base + m) * p.K + k0 + c * 16u);
                                acc[m] += float(dot(w0, xp[0])) + float(dot(w1, xp[1])) +
                                          float(dot(w2, xp[2])) + float(dot(w3, xp[3]));
                            }
                        }
                    }
                    if (vi_n >= full_u4) break;
                    vi = vi_n;
                    raw = PIPE ? raw_n : Wr4[vi];
                }
            }
        }
        const uint start_u = fast_k ? (full_u4 * 4u) : 0u;
        for (uint u_base = start_u; u_base < total_u32; u_base += 8u) {
            const uint u_idx = u_base + sub_lane;
            if (u_idx < total_u32 && u_idx * 16u < p.K) {
                const uint k0 = u_idx * 16u;
                half4 w0, w1, w2, w3;
                unpack_2bit_u32(W_row[u_idx], w0, w1, w2, w3);
                #pragma clang loop unroll(full)
                for (uint m = 0u; m < MT; ++m) {
                    if (MT == 1u || MT == 2u || m < m_count) {
                        device const half* Xm = X + (m_base + m) * p.K;
                        acc[m] += float(dot(w0, load_x4_safe(Xm, k0 + 0u,  p.K))) +
                                  float(dot(w1, load_x4_safe(Xm, k0 + 4u,  p.K))) +
                                  float(dot(w2, load_x4_safe(Xm, k0 + 8u,  p.K))) +
                                  float(dot(w3, load_x4_safe(Xm, k0 + 12u, p.K)));
                    }
                }
            }
        }
    }

    const float scale = (row < p.N) ? float(scales[row]) : 0.0f;
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < MT; ++m) {
        if (MT == 1u || MT == 2u || m < m_count) {
            float v = acc[m];
            v += simd_shuffle_xor(v, 4u);
            v += simd_shuffle_xor(v, 2u);
            v += simd_shuffle_xor(v, 1u);
            if (sub_lane == 0u && row < p.N) {
                Y[(m_base + m) * p.N + row] = half(v * scale);
            }
        }
    }
}

kernel void gemv_2bit_perch(
    device const half*     X      [[buffer(0)]],
    device const uint*     W      [[buffer(1)]],
    device const half*     scales [[buffer(2)]],
    device half*           Y      [[buffer(3)]],
    constant LinearParams& p      [[buffer(4)]],
    uint                   sg_id  [[simdgroup_index_in_threadgroup]],
    uint                   lane   [[thread_index_in_simdgroup]],
    uint2                  tg_pos [[threadgroup_position_in_grid]]
) {
    const uint row_in_sg = lane >> 3;
    const uint sub_lane  = lane & 7u;
    const uint row       = tg_pos.x * 16u + sg_id * 4u + row_in_sg;
    const uint m_base    = tg_pos.y * 8u;
    if (m_base >= p.M) return;
    const uint m_count   = min(8u, p.M - m_base);
    device const uint* W_row = W + row * p.w2bit_row_u32_stride;

    if (m_count == 1u)      gemv_2bit_perch_impl<1u, true>(X, W_row, scales, Y, p, row, sub_lane, m_base, 1u);
    else if (m_count == 2u) gemv_2bit_perch_impl<2u, true>(X, W_row, scales, Y, p, row, sub_lane, m_base, 2u);
    else if (m_count <= 4u) gemv_2bit_perch_impl<4u, false>(X, W_row, scales, Y, p, row, sub_lane, m_base, m_count);
    else                    gemv_2bit_perch_impl<8u, false>(X, W_row, scales, Y, p, row, sub_lane, m_base, m_count);
}


// -----------------------------------------------------------------------------
// 11. Stage 3 M==1 zero-sx 2-bit per-channel GEMVs (PIPE=true, 2 SGs x 4 rows x
//     8 lanes = 8 rows/TG, per-uint4 FP32 accum, scalar aux[0] / subln folding).
// -----------------------------------------------------------------------------
inline float gemv_2bit_m1_dot(
    device const half*  X,
    device const uint4* Wr4,
    uint                full_u4,
    uint                sub_lane
) {
    float acc = 0.0f;
    uint vi = sub_lane;
    if (vi < full_u4) {
        uint4 raw = Wr4[vi];
        device const half4* X4 = reinterpret_cast<device const half4*>(X);
        for (;;) {
            const uint  vi_n  = vi + 8u;
            const uint4 raw_n = (vi_n < full_u4) ? Wr4[vi_n] : uint4(0u);
            device const half4* xp = X4 + vi * 16u;
            half4 h0 = half4(0.0h), h1 = half4(0.0h);
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 4u; ++c) {
                const uint u = raw[c];
                h0 = fma(half4(as_type<uchar4>((u >> 0) & 0x03030303u)), xp[c*4+0], h0);
                h1 = fma(half4(as_type<uchar4>((u >> 2) & 0x03030303u)), xp[c*4+1], h1);
                h0 = fma(half4(as_type<uchar4>((u >> 4) & 0x03030303u)), xp[c*4+2], h0);
                h1 = fma(half4(as_type<uchar4>((u >> 6) & 0x03030303u)), xp[c*4+3], h1);
            }
            const half4 d = h0 + h1;
            acc += float(d.x + d.y) + float(d.z + d.w);
            if (vi_n >= full_u4) break;
            vi = vi_n;
            raw = raw_n;
        }
    }
    acc += simd_shuffle_xor(acc, 4u);
    acc += simd_shuffle_xor(acc, 2u);
    acc += simd_shuffle_xor(acc, 1u);
    return acc;
}

kernel void gemv_2bit_perch_m1_nosx(
    device const half*     X      [[buffer(0)]],
    device const uint4*    W      [[buffer(1)]],
    device const half*     scales [[buffer(2)]],
    device half*           Y      [[buffer(3)]],
    device const float*    aux    [[buffer(4)]],
    constant LinearParams& p      [[buffer(5)]],
    uint                   sg_id  [[simdgroup_index_in_threadgroup]],
    uint                   lane   [[thread_index_in_simdgroup]],
    uint                   tg_id  [[threadgroup_position_in_grid]]
) {
    const uint row_in_sg = lane >> 3;
    const uint sub_lane  = lane & 7u;
    const uint row       = tg_id * 8u + sg_id * 4u + row_in_sg;
    if (row >= p.N) return;
    const uint u4_stride = p.w2bit_row_u32_stride >> 2;
    const uint full_u4   = p.K >> 6;
    const float v = gemv_2bit_m1_dot(X, W + ulong(row) * u4_stride, full_u4, sub_lane);
    if (sub_lane == 0u) {
        Y[row] = half((v - aux[0]) * float(scales[row]));
    }
}

kernel void gemv_2bit_perch_m1_subln(
    device const half*     X      [[buffer(0)]],
    device const uint4*    W      [[buffer(1)]],
    device const half*     scales [[buffer(2)]],
    device half*           Y      [[buffer(3)]],
    device const float*    aux    [[buffer(4)]],
    constant LinearParams& p      [[buffer(5)]],
    constant SublnParams&  sp     [[buffer(6)]],
    uint                   sg_id  [[simdgroup_index_in_threadgroup]],
    uint                   lane   [[thread_index_in_simdgroup]],
    uint                   tg_id  [[threadgroup_position_in_grid]]
) {
    const uint row_in_sg = lane >> 3;
    const uint sub_lane  = lane & 7u;
    const uint row       = tg_id * 8u + sg_id * 4u + row_in_sg;
    if (row >= p.N) return;
    const uint u4_stride = p.w2bit_row_u32_stride >> 2;
    const uint full_u4   = p.K >> 6;
    const float v = gemv_2bit_m1_dot(X, W + ulong(row) * u4_stride, full_u4, sub_lane);
    if (sub_lane == 0u) {
        float ss = 0.0f, xs = 0.0f;
        for (uint h = 0u; h < sp.n_heads; ++h) {
            ss += aux[1u + h];
            xs += aux[33u + h];
        }
        const float mean_sq = ss / float(sp.n_heads * sp.head_dim);
        const float inv_rms = (mean_sq + sp.eps > 0.0f) ? rsqrt(mean_sq + sp.eps) : 0.0f;
        Y[row] = half((v - xs) * float(scales[row]) * inv_rms);
    }
}


// -----------------------------------------------------------------------------
// 12. Group-128 symmetric ternary 2-bit GEMV (Ternary-Bonsai / Qwen3 style).
//     SWAR uint32 order: (u >> (2*j)) & 0x03030303u maps directly to xp[c*4+j].
//     Each 128-weight group = 2 uint4 loads + 1 FP16 scale (w = q - 1).
//     4 SGs x 4 rows x 8 lanes = 16 rows/TG, PIPE=true for MT==1.
// -----------------------------------------------------------------------------
template <uint MT, bool PIPE>
inline void gemv_2bit_g128_impl(
    device const half*     X,
    device const uint4*    W_row,   // [num_g128 * 2] uint4
    device const half*     S_row,   // [num_g128] half
    device half*           Y,
    constant LinearParams& p,
    uint                   row,
    uint                   sub_lane,
    uint                   m_base,
    uint                   m_count
) {
    const uint num_g = p.K >> 7; // K / 128
    float acc[MT];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < MT; ++m) acc[m] = 0.0f;

    if (row < p.N) {
        if (MT == 1u) {
            uint g = sub_lane;
            if (g < num_g) {
                uint4 r0 = W_row[g * 2u + 0u];
                uint4 r1 = W_row[g * 2u + 1u];
                float sg = float(S_row[g]);
                device const half4* X4 = reinterpret_cast<device const half4*>(X + m_base * p.K);
                for (;;) {
                    const uint  gn  = g + 8u;
                    const uint4 r0n = (PIPE && gn < num_g) ? W_row[gn * 2u + 0u] : uint4(0u);
                    const uint4 r1n = (PIPE && gn < num_g) ? W_row[gn * 2u + 1u] : uint4(0u);
                    const float sgn = (PIPE && gn < num_g) ? float(S_row[gn]) : 0.0f;
                    device const half4* xp = X4 + g * 32u;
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
                    acc[0] += (float(d.x + d.y) + float(d.z + d.w)) * sg;
                    if (gn >= num_g) break;
                    g = gn;
                    r0 = PIPE ? r0n : W_row[g * 2u + 0u];
                    r1 = PIPE ? r1n : W_row[g * 2u + 1u];
                    sg = PIPE ? sgn : float(S_row[g]);
                }
            }
        } else {
            for (uint g = sub_lane; g < num_g; g += 8u) {
                const uint4 r0 = W_row[g * 2u + 0u];
                const uint4 r1 = W_row[g * 2u + 1u];
                const float sg = float(S_row[g]);
                half4 gsum[MT];
                #pragma clang loop unroll(full)
                for (uint m = 0u; m < MT; ++m) gsum[m] = half4(0.0h);
                #pragma clang loop unroll(full)
                for (uint half_i = 0u; half_i < 2u; ++half_i) {
                    const uint4 rr = (half_i == 0u) ? r0 : r1;
                    #pragma clang loop unroll(full)
                    for (uint c = 0u; c < 4u; ++c) {
                        half4 w0, w1, w2, w3;
                        unpack_2bit_u32(rr[c], w0, w1, w2, w3);
                        const uint k_off = g * 128u + half_i * 64u + c * 16u;
                        #pragma clang loop unroll(full)
                        for (uint m = 0u; m < MT; ++m) {
                            if (MT == 2u || m < m_count) {
                                device const half4* xp = reinterpret_cast<device const half4*>(X + (m_base + m) * p.K + k_off);
                                gsum[m] = fma(w0, xp[0], gsum[m]);
                                gsum[m] = fma(w1, xp[1], gsum[m]);
                                gsum[m] = fma(w2, xp[2], gsum[m]);
                                gsum[m] = fma(w3, xp[3], gsum[m]);
                            }
                        }
                    }
                }
                #pragma clang loop unroll(full)
                for (uint m = 0u; m < MT; ++m) {
                    if (MT == 2u || m < m_count) {
                        acc[m] += (float(gsum[m].x + gsum[m].y) + float(gsum[m].z + gsum[m].w)) * sg;
                    }
                }
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint m = 0u; m < MT; ++m) {
        if (MT == 1u || MT == 2u || m < m_count) {
            float v = acc[m];
            v += simd_shuffle_xor(v, 4u);
            v += simd_shuffle_xor(v, 2u);
            v += simd_shuffle_xor(v, 1u);
            if (sub_lane == 0u && row < p.N) Y[(m_base + m) * p.N + row] = half(v);
        }
    }
}

kernel void gemv_2bit_g128(
    device const half*     X      [[buffer(0)]],
    device const uint4*    W      [[buffer(1)]],
    device const half*     scales [[buffer(2)]],
    device half*           Y      [[buffer(3)]],
    constant LinearParams& p      [[buffer(4)]],
    uint                   sg_id  [[simdgroup_index_in_threadgroup]],
    uint                   lane   [[thread_index_in_simdgroup]],
    uint2                  tg_pos [[threadgroup_position_in_grid]]
) {
    const uint row_in_sg = lane >> 3;
    const uint sub_lane  = lane & 7u;
    const uint row       = tg_pos.x * 16u + sg_id * 4u + row_in_sg;
    const uint m_base    = tg_pos.y * 8u;
    if (m_base >= p.M) return;
    const uint m_count   = min(8u, p.M - m_base);
    const uint num_g     = p.K >> 7;
    device const uint4* W_row = W + ulong(row) * (num_g * 2u);
    device const half*  S_row = scales + ulong(row) * num_g;

    if (m_count == 1u)      gemv_2bit_g128_impl<1u, false>(X, W_row, S_row, Y, p, row, sub_lane, m_base, 1u);
    else if (m_count == 2u) gemv_2bit_g128_impl<2u, false>(X, W_row, S_row, Y, p, row, sub_lane, m_base, 2u);
    else if (m_count <= 4u) gemv_2bit_g128_impl<4u, false>(X, W_row, S_row, Y, p, row, sub_lane, m_base, m_count);
    else                    gemv_2bit_g128_impl<8u, false>(X, W_row, S_row, Y, p, row, sub_lane, m_base, m_count);
}

// -----------------------------------------------------------------------------
// Specialized compile-time-M multi-row g128 GEMV (M=2..5 verify path).
// Same arithmetic order as gemv_2bit_g128 MT branch, but unused m branches and
// per-row address multiplies are gone (hoisted row pointers, exact template MT).
// -----------------------------------------------------------------------------
template <uint MT, bool WIDE = false>
inline void gemv_2bit_g128_mt_impl(
    device const half*     X,
    device const uint4*    W_row,
    device const half*     S_row,
    device half*           Y,
    constant LinearParams& p,
    uint                   row,
    uint                   sub_lane
) {
    const uint num_g = p.K >> 7;
    float acc[MT];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < MT; ++m) acc[m] = 0.0f;
    if (row < p.N) {
        device const half* xrow[MT];
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < MT; ++m) xrow[m] = X + ulong(m) * ulong(p.K);
        for (uint g = sub_lane; g < num_g; g += (WIDE ? 8u : 4u)) {
            const uint4 r0 = W_row[g * 2u + 0u];
            const uint4 r1 = W_row[g * 2u + 1u];
            const float sg = float(S_row[g]);
            half4 gsum[MT];
            #pragma clang loop unroll(full)
            for (uint m = 0u; m < MT; ++m) gsum[m] = half4(0.0h);
            #pragma clang loop unroll(full)
            for (uint half_i = 0u; half_i < 2u; ++half_i) {
                const uint4 rr = (half_i == 0u) ? r0 : r1;
                const uint k_off = g * 128u + half_i * 64u;
                #pragma clang loop unroll(full)
                for (uint c = 0u; c < 4u; ++c) {
                    const uint u = rr[c];
                    const half4 w0 = half4(as_type<uchar4>((u >> 0) & 0x03030303u)) - 1.0h;
                    const half4 w1 = half4(as_type<uchar4>((u >> 2) & 0x03030303u)) - 1.0h;
                    const half4 w2 = half4(as_type<uchar4>((u >> 4) & 0x03030303u)) - 1.0h;
                    const half4 w3 = half4(as_type<uchar4>((u >> 6) & 0x03030303u)) - 1.0h;
                    #pragma clang loop unroll(full)
                    for (uint m = 0u; m < MT; ++m) {
                        device const half4* xp = reinterpret_cast<device const half4*>(xrow[m] + k_off + c * 16u);
                        gsum[m] = fma(w0, xp[0], gsum[m]);
                        gsum[m] = fma(w1, xp[1], gsum[m]);
                        gsum[m] = fma(w2, xp[2], gsum[m]);
                        gsum[m] = fma(w3, xp[3], gsum[m]);
                    }
                }
            }
            #pragma clang loop unroll(full)
            for (uint m = 0u; m < MT; ++m) {
                acc[m] += (float(gsum[m].x + gsum[m].y) + float(gsum[m].z + gsum[m].w)) * sg;
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < MT; ++m) {
        float v = acc[m];
        if (WIDE) {
            v += simd_shuffle_xor(v, 4u);
            v += simd_shuffle_xor(v, 2u);
            v += simd_shuffle_xor(v, 1u);
        } else {
            v += simd_shuffle_xor(v, 2u);
            v += simd_shuffle_xor(v, 1u);
        }
        if (sub_lane == 0u && row < p.N) Y[ulong(m) * ulong(p.N) + row] = half(v);
    }
}

#define DEF_G128_MT_KERNEL(NAME, MT)                                                        \
kernel void NAME(                                                                           \
    device const half*     X      [[buffer(0)]],                                            \
    device const uint4*    W      [[buffer(1)]],                                            \
    device const half*     scales [[buffer(2)]],                                            \
    device half*           Y      [[buffer(3)]],                                            \
    constant LinearParams& p      [[buffer(4)]],                                            \
    uint                   sg_id  [[simdgroup_index_in_threadgroup]],                       \
    uint                   lane   [[thread_index_in_simdgroup]],                            \
    uint                   tg_id  [[threadgroup_position_in_grid]]                          \
) {                                                                                         \
    const uint row_in_sg = lane >> 2;                                                       \
    const uint sub_lane  = lane & 3u;                                                       \
    const uint row       = tg_id * 16u + sg_id * 8u + row_in_sg;                            \
    const uint num_g     = p.K >> 7;                                                        \
    device const uint4* W_row = W + ulong(row) * (num_g * 2u);                              \
    device const half*  S_row = scales + ulong(row) * num_g;                                \
    gemv_2bit_g128_mt_impl<MT>(X, W_row, S_row, Y, p, row, sub_lane);                       \
}

DEF_G128_MT_KERNEL(gemv_2bit_g128_mt2, 2u)
DEF_G128_MT_KERNEL(gemv_2bit_g128_mt3, 3u)
DEF_G128_MT_KERNEL(gemv_2bit_g128_mt5, 5u)
#undef DEF_G128_MT_KERNEL

// Multi-row NOSX g128 GEMV: raw 2-bit (0..3) accumulation then float (sum - GS) * scale,
// matching gemv_2bit_g128_m1_nosx arithmetic per row (GS precomputed by gs_g128_f16).
template <uint MT>
inline void gemv_2bit_g128_m_nosx_impl(
    device const half*     X,
    device const uint4*    W_row,
    device const half*     S_row,
    device const float*    GS,
    device half*           Y,
    constant LinearParams& p,
    uint                   row,
    uint                   sub_lane
) {
    const uint ng = p.K >> 7;
    float acc[MT];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < MT; ++m) acc[m] = 0.0f;
    if (row < p.N) {
        device const half* xrow[MT];
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < MT; ++m) xrow[m] = X + (m * p.K);
        for (uint g = sub_lane; g < ng; g += 4u) {
            const uint4 r0 = W_row[g * 2u + 0u];
            const uint4 r1 = W_row[g * 2u + 1u];
            half4 h[MT];
            #pragma clang loop unroll(full)
            for (uint m = 0u; m < MT; ++m) h[m] = half4(0.0h);
            #pragma clang loop unroll(full)
            for (uint hi = 0u; hi < 2u; ++hi) {
                const uint4 rr = (hi == 0u) ? r0 : r1;
                const uint idx0 = g * 32u + hi * 16u;
                #pragma clang loop unroll(full)
                for (uint c = 0u; c < 4u; ++c) {
                    const uint u = rr[c];
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < 4u; ++j) {
                        const half4 wm = half4(as_type<uchar4>((u >> (j * 2u)) & 0x03030303u));
                        const uint off = (idx0 + c * 4u + j) * 4u;
                        #pragma clang loop unroll(full)
                        for (uint m = 0u; m < MT; ++m)
                            h[m] = fma(wm, *reinterpret_cast<device const half4*>(xrow[m] + off), h[m]);
                    }
                }
            }
            const float sg = float(S_row[g]);
            #pragma clang loop unroll(full)
            for (uint m = 0u; m < MT; ++m) {
                const float hs = float(h[m].x + h[m].y) + float(h[m].z + h[m].w);
                acc[m] += (hs - GS[m * ng + g]) * sg;
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < MT; ++m) {
        float v = acc[m];
        v += simd_shuffle_xor(v, 2u);
        v += simd_shuffle_xor(v, 1u);
        if (sub_lane == 0u && row < p.N) Y[m * p.N + row] = half(v);
    }
}

#define DEF_G128_M_NOSX_KERNEL(NAME, MT)                                                    \
kernel void NAME(                                                                           \
    device const half*     X      [[buffer(0)]],                                            \
    device const uint4*    W      [[buffer(1)]],                                            \
    device const half*     scales [[buffer(2)]],                                            \
    device half*           Y      [[buffer(3)]],                                            \
    device const float*    GS     [[buffer(4)]],                                            \
    constant LinearParams& p      [[buffer(5)]],                                            \
    uint                   sg_id  [[simdgroup_index_in_threadgroup]],                       \
    uint                   lane   [[thread_index_in_simdgroup]],                            \
    uint                   tg_id  [[threadgroup_position_in_grid]]                          \
) {                                                                                         \
    const uint row_in_sg = lane >> 2;                                                       \
    const uint sub_lane  = lane & 3u;                                                       \
    const uint row       = tg_id * 16u + sg_id * 8u + row_in_sg;                            \
    const uint ng        = p.K >> 7;                                                        \
    device const uint4* W_row = W + ulong(row) * (ng * 2u);                                 \
    device const half*  S_row = scales + ulong(row) * ng;                                   \
    gemv_2bit_g128_m_nosx_impl<MT>(X, W_row, S_row, GS, Y, p, row, sub_lane);               \
}

DEF_G128_M_NOSX_KERNEL(gemv_2bit_g128_m_nosx2, 2u)
DEF_G128_M_NOSX_KERNEL(gemv_2bit_g128_m_nosx3, 3u)
DEF_G128_M_NOSX_KERNEL(gemv_2bit_g128_m_nosx4, 4u)
DEF_G128_M_NOSX_KERNEL(gemv_2bit_g128_m_nosx5, 5u)
#undef DEF_G128_M_NOSX_KERNEL

// -----------------------------------------------------------------------------
// Stage 6: Zero-branch NOSX+ONEW g128 M=1 GEMV (SG=2, LR=4 -> 16 rows/TG, 64T)
// Probe winner on Bonsai-4B: 204-249 GB/s (up to 2.6x faster than b_4_8 on QKV)
// -----------------------------------------------------------------------------
kernel void gemv_2bit_g128_m1_nosx(
    device const half*     X      [[buffer(0)]],
    device const uint4*    W      [[buffer(1)]],
    device const half*     scales [[buffer(2)]],
    device half*           Y      [[buffer(3)]],
    device const float*    GS     [[buffer(4)]], // [K / 128] group sums of X
    constant LinearParams& p      [[buffer(5)]],
    uint                   sg_id  [[simdgroup_index_in_threadgroup]],
    uint                   lane   [[thread_index_in_simdgroup]],
    uint2                  tg_pos [[threadgroup_position_in_grid]]
) {
    const uint row = tg_pos.x * 16u + sg_id * 8u + (lane >> 2);
    const uint sl  = lane & 3u;
    if (row >= p.N) return;
    const uint ng = p.K >> 7;
    device const uint4* Wr = W + ulong(row) * (ng * 2u);
    device const half*  Sr = scales + ulong(row) * ng;
    device const half4* X4 = reinterpret_cast<device const half4*>(X);
    float acc = 0.0f;
    for (uint g = sl; g < ng; g += 4u) {
        const uint4 r0 = Wr[g * 2u + 0u];
        const uint4 r1 = Wr[g * 2u + 1u];
        device const half4* xp = X4 + g * 32u;
        half4 h = 0.0h;
        #pragma clang loop unroll(full)
        for (uint hi = 0u; hi < 2u; ++hi) {
            const uint4 rr = (hi == 0u) ? r0 : r1;
            device const half4* xh = xp + hi * 16u;
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 4u; ++c) {
                const uint u = rr[c];
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    h = fma(half4(as_type<uchar4>((u >> (j * 2u)) & 0x03030303u)), xh[c * 4u + j], h);
                }
            }
        }
        acc += ((float(h.x + h.y) + float(h.z + h.w)) - GS[g]) * float(Sr[g]);
    }
    acc += simd_shuffle_xor(acc, 2u);
    acc += simd_shuffle_xor(acc, 1u);
    if (sl == 0u) Y[row] = half(acc);
}
