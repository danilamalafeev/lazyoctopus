#include "ternary/packer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <random>

namespace ternary {

uint16_t float_to_fp16(float v) noexcept {
#if defined(__ARM_FP16_FORMAT_IEEE) || defined(__aarch64__)
    _Float16 h = static_cast<_Float16>(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
#else
    uint32_t f = 0;
    std::memcpy(&f, &v, sizeof(f));
    uint32_t sign = (f >> 16) & 0x8000u;
    int32_t  exp  = static_cast<int32_t>((f >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = f & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x00800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x00001000u) >> 13));
#endif
}

float fp16_to_float(uint16_t bits) noexcept {
#if defined(__ARM_FP16_FORMAT_IEEE) || defined(__aarch64__)
    _Float16 h{};
    std::memcpy(&h, &bits, sizeof(h));
    return static_cast<float>(h);
#else
    uint32_t sign = (static_cast<uint32_t>(bits & 0x8000u)) << 16;
    uint32_t exp  = (bits >> 10) & 0x1Fu;
    uint32_t mant = bits & 0x03FFu;
    uint32_t out  = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x03FFu;
            out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float res = 0.0f;
    std::memcpy(&res, &out, sizeof(res));
    return res;
#endif
}

namespace {

// Pack 16 trits in {-1, 0, +1} into SWAR uint32 so ((u >> (2*g)) & 0x03030303u) yields 4 trits in uchar4
inline uint32_t pack_16_trits_swar(const int8_t t[16]) noexcept {
    uint32_t u = 0;
    for (int g = 0; g < 4; ++g) {
        for (int c = 0; c < 4; ++c) {
            const uint32_t d = static_cast<uint32_t>(t[g * 4 + c] + 1); // {-1,0,+1} -> {0,1,2}
            u |= (d & 0x3u) << (c * 8 + g * 2);
        }
    }
    return u;
}

} // namespace

SyntheticWeights generate_synthetic_weights(
    std::size_t N,
    std::size_t K,
    uint64_t    seed,
    float       zero_prob
) {
    SyntheticWeights out;
    out.N            = N;
    out.K            = K;
    out.num_k_blocks = align_up(K, kScaleBlockSize) / kScaleBlockSize;
    out.trits.resize(N * K);
    out.scales_fp16.resize(N * out.num_k_blocks);

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);
    std::uniform_real_distribution<float> scale_dist(0.015f, 0.085f);

    const float pos_thresh = zero_prob + 0.5f * (1.0f - zero_prob);
    for (std::size_t i = 0; i < N * K; ++i) {
        const float r = uni(rng);
        if (r < zero_prob) {
            out.trits[i] = 0;
        } else if (r < pos_thresh) {
            out.trits[i] = 1;
        } else {
            out.trits[i] = -1;
        }
    }
    for (std::size_t i = 0; i < N * out.num_k_blocks; ++i) {
        out.scales_fp16[i] = float_to_fp16(scale_dist(rng));
    }
    return out;
}

std::vector<uint16_t> generate_activations_fp16(std::size_t M, std::size_t K, uint64_t seed) {
    std::vector<uint16_t> X(M * K);
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (std::size_t i = 0; i < M * K; ++i) {
        X[i] = float_to_fp16(dist(rng));
    }
    return X;
}

void cpu_reference_forward(
    const uint16_t* X_fp16,
    const int8_t*   W_trits,
    const uint16_t* scales_fp16,
    float*          Y_fp32_out,
    std::size_t     M,
    std::size_t     N,
    std::size_t     K
) {
    const std::size_t num_k_blocks = align_up(K, kScaleBlockSize) / kScaleBlockSize;
    std::vector<float> X_f32(M * K);
    for (std::size_t i = 0; i < M * K; ++i) {
        X_f32[i] = fp16_to_float(X_fp16[i]);
    }

    for (std::size_t m = 0; m < M; ++m) {
        const float* x_row = X_f32.data() + m * K;
        for (std::size_t n = 0; n < N; ++n) {
            const int8_t*   w_row = W_trits + n * K;
            const uint16_t* s_row = scales_fp16 + n * num_k_blocks;
            float total = 0.0f;
            for (std::size_t blk = 0; blk < num_k_blocks; ++blk) {
                const std::size_t k0 = blk * kScaleBlockSize;
                const std::size_t k1 = std::min(k0 + kScaleBlockSize, K);
                float blk_sum = 0.0f;
                for (std::size_t k = k0; k < k1; ++k) {
                    blk_sum += static_cast<float>(w_row[k]) * x_row[k];
                }
                total += fp16_to_float(s_row[blk]) * blk_sum;
            }
            Y_fp32_out[m * N + n] = total;
        }
    }
}

PackedWeights pack_all_layouts(
    const int8_t*   W_trits,
    const uint16_t* scales_fp16,
    std::size_t     N,
    std::size_t     K
) {
    PackedWeights p;
    p.N            = N;
    p.K            = K;
    p.N_padded     = align_up(N, kPrefillTileN);
    p.K_padded     = align_up(K, kScaleBlockSize);
    p.num_k_blocks = p.K_padded / kScaleBlockSize;

    // Scales (Decode: [N_padded, num_k_blocks], Prefill: [num_k_blocks, N_padded])
    p.scales_decode.assign(p.N_padded * p.num_k_blocks, 0);
    p.scales_prefill.assign(p.num_k_blocks * p.N_padded, 0);
    for (std::size_t n = 0; n < N; ++n) {
        for (std::size_t blk = 0; blk < p.num_k_blocks; ++blk) {
            const uint16_t s = scales_fp16[n * p.num_k_blocks + blk];
            p.scales_decode[n * p.num_k_blocks + blk]  = s;
            p.scales_prefill[blk * p.N_padded + n]     = s;
        }
    }

    // 1. Decode Base-243: [N_padded, num_k_blocks * 32]
    p.w_base243.assign(p.N_padded * p.num_k_blocks * 32, kBase243Zero);
    for (std::size_t n = 0; n < N; ++n) {
        const int8_t* w_row = W_trits + n * K;
        uint8_t*      dst   = p.w_base243.data() + n * (p.num_k_blocks * 32);
        for (std::size_t blk = 0; blk < p.num_k_blocks; ++blk) {
            for (std::size_t j = 0; j < 32; ++j) {
                const std::size_t k_base = blk * kScaleBlockSize + j * 5;
                uint32_t b = 0;
                uint32_t pow3 = 1;
                for (std::size_t c = 0; c < 5; ++c) {
                    const int8_t t = (k_base + c < K) ? w_row[k_base + c] : 0;
                    b += static_cast<uint32_t>(t + 1) * pow3;
                    pow3 *= 3;
                }
                dst[blk * 32 + j] = static_cast<uint8_t>(b);
            }
        }
    }

    // 2. Decode 2-bit SWAR: [N_padded, w_2bit_row_u32_stride] (10 uint32 per 160-trit block, aligned to 32 u32)
    p.w_2bit_row_u32_stride = align_up(p.num_k_blocks * 10, 32);
    p.w_2bit_decode.assign(p.N_padded * p.w_2bit_row_u32_stride, 0x55555555u);
    for (std::size_t n = 0; n < N; ++n) {
        const int8_t* w_row = W_trits + n * K;
        uint32_t*     dst   = p.w_2bit_decode.data() + n * p.w_2bit_row_u32_stride;
        const std::size_t total_u32 = p.num_k_blocks * 10;
        for (std::size_t u = 0; u < total_u32; ++u) {
            int8_t tmp[16];
            const std::size_t k_base = u * 16;
            for (std::size_t i = 0; i < 16; ++i) {
                tmp[i] = (k_base + i < K) ? w_row[k_base + i] : 0;
            }
            dst[u] = pack_16_trits_swar(tmp);
        }
    }

    // 3. Prefill Pre-swizzled 2-bit & int8: [N_tiles, K_tiles, 128 threads x 16 trits]
    const std::size_t num_n_tiles = p.N_padded / kPrefillTileN;
    const std::size_t num_k_tiles = p.K_padded / kPrefillTileK;
    p.w_2bit_prefill.assign(num_n_tiles * num_k_tiles * kPrefillThreads, 0x55555555u);
    p.w_int8_prefill.assign(num_n_tiles * num_k_tiles * kPrefillThreads * 16, 0);

    for (std::size_t nt = 0; nt < num_n_tiles; ++nt) {
        for (std::size_t kt = 0; kt < num_k_tiles; ++kt) {
            const std::size_t tile_idx = (nt * num_k_tiles + kt) * kPrefillThreads;
            for (std::size_t tid = 0; tid < kPrefillThreads; ++tid) {
                const std::size_t n = nt * kPrefillTileN + (tid >> 1);
                const std::size_t k_base = kt * kPrefillTileK + (tid & 1) * 16;
                int8_t tmp[16];
                for (std::size_t i = 0; i < 16; ++i) {
                    tmp[i] = (n < N && (k_base + i) < K) ? W_trits[n * K + k_base + i] : 0;
                }
                p.w_2bit_prefill[tile_idx + tid] = pack_16_trits_swar(tmp);
                std::memcpy(&p.w_int8_prefill[(tile_idx + tid) * 16], tmp, 16);
            }
        }
    }

    // 4. Metal 4 MPP row-major int4b_format ([N_padded, K_padded/2]) & int8 ([N_padded, K_padded])
    p.w_int4_mpp.assign(p.N_padded * (p.K_padded / 2), 0);
    p.w_int8_mpp.assign(p.N_padded * p.K_padded, 0);
    for (std::size_t n = 0; n < N; ++n) {
        const int8_t* w_row = W_trits + n * K;
        uint8_t*      dst4  = p.w_int4_mpp.data() + n * (p.K_padded / 2);
        int8_t*       dst8  = p.w_int8_mpp.data() + n * p.K_padded;
        for (std::size_t k = 0; k < K; ++k) {
            dst8[k] = w_row[k];
        }
        for (std::size_t k = 0; k < K; k += 2) {
            const uint8_t lo = static_cast<uint8_t>(w_row[k]) & 0xFu;
            const uint8_t hi = (k + 1 < K) ? (static_cast<uint8_t>(w_row[k + 1]) & 0xFu) : 0u;
            dst4[k / 2] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }

    return p;
}

} // namespace ternary
