#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ternary {

inline constexpr std::size_t kScaleBlockSize = 160;   // 160 trits = 32 Base-243 bytes = 5 x BK(32)
inline constexpr std::size_t kPrefillTileN   = 64;    // BN = 64 rows per threadgroup tile
inline constexpr std::size_t kPrefillTileK   = 32;    // BK = 32 cols per threadgroup tile (160 = 5 * 32)
inline constexpr std::size_t kPrefillThreads = 128;   // 4 simdgroups x 32 threads
inline constexpr uint8_t     kBase243Zero    = 121;   // (0,0,0,0,0) -> 1 + 3 + 9 + 27 + 81

// IEEE-754 binary16 <-> float32 helpers (portable host conversion)
uint16_t float_to_fp16(float v) noexcept;
float    fp16_to_float(uint16_t h) noexcept;

inline constexpr std::size_t align_up(std::size_t x, std::size_t a) noexcept {
    return ((x + a - 1) / a) * a;
}

struct SyntheticWeights {
    std::size_t           N = 0;
    std::size_t           K = 0;
    std::size_t           num_k_blocks = 0;
    std::vector<int8_t>   trits;       // [N * K] in {-1, 0, +1}
    std::vector<uint16_t> scales_fp16; // [N * num_k_blocks] IEEE fp16
};

// Deterministic RNG generator for ternary weights (P(w == 0) = zero_prob, symmetric +/-1)
SyntheticWeights generate_synthetic_weights(
    std::size_t N,
    std::size_t K,
    uint64_t    seed = 42,
    float       zero_prob = 1.0f / 3.0f
);

// Deterministic FP16 activation matrix X of shape [M, K]
std::vector<uint16_t> generate_activations_fp16(
    std::size_t M,
    std::size_t K,
    uint64_t    seed = 1337
);

// CPU FP32 reference: Y[M, N] = X[M, K] @ W[N, K]^T using exact FP16 inputs/scales accumulated in FP32
void cpu_reference_forward(
    const uint16_t* X_fp16,      // [M, K]
    const int8_t*   W_trits,     // [N, K]
    const uint16_t* scales_fp16, // [N, ceil(K/160)]
    float*          Y_fp32_out,  // [M, N]
    std::size_t     M,
    std::size_t     N,
    std::size_t     K
);

struct PackedWeights {
    std::size_t N            = 0;
    std::size_t K            = 0;
    std::size_t N_padded     = 0; // multiple of 64
    std::size_t K_padded     = 0; // multiple of 160
    std::size_t num_k_blocks = 0; // K_padded / 160

    // Layout A (Decode): row-major [N_padded, num_k_blocks * 32], 5 trits/byte Base-243
    std::vector<uint8_t>  w_base243;
    // Baseline 2-bit Decode: row-major [N_padded, row_u32_stride], SWAR 16 trits/uint32
    std::size_t           w_2bit_row_u32_stride = 0;
    std::vector<uint32_t> w_2bit_decode;
    // Scales for Decode: [N_padded, num_k_blocks] in fp16
    std::vector<uint16_t> scales_decode;

    // Layout B1 (Prefill 2-bit): pre-swizzled [N_tiles, K_tiles, 128] uint32 (16 trits/thread)
    std::vector<uint32_t> w_2bit_prefill;
    // Layout B2 (Prefill int8): pre-swizzled [N_tiles, K_tiles, 128 * 16] int8 (16 trits/thread)
    std::vector<int8_t>   w_int8_prefill;
    // Layout B3 (Metal 4 MPP int4b_format): row-major [N_padded, K_padded / 2] (~4.10 bpw with scales)
    std::vector<uint8_t>  w_int4_mpp;
    // Layout B4 (Metal 4 MPP int8): row-major [N_padded, K_padded] (~8.10 bpw with scales)
    std::vector<int8_t>   w_int8_mpp;
    // Scales for Prefill: [num_k_blocks, N_padded] contiguous along N
    std::vector<uint16_t> scales_prefill;
};

// Pack logical ternary weights [N, K] + block scales [N, ceil(K/160)] into all dual layouts
PackedWeights pack_all_layouts(
    const int8_t*   W_trits,
    const uint16_t* scales_fp16,
    std::size_t     N,
    std::size_t     K
);

} // namespace ternary
