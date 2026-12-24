// Worktree-local converter: BQ350001 (2-bit g128 SWAR) -> BQ350002 (Base-243 g128).
// CPU-only. Reads v1 .bq35 and writes v2:
//   header magic "BQ350002" (same 84-byte header), same layer flags, same dense
//   sections; each Q2 projection section becomes:
//     N(u32), K(u32), WA[N*ng*24], WB[N*ng*2], S[N*ng*2]   (ng = K/128)
//   where each g128 group is 26 bytes: 24 bytes (6 LE uint32; 20 trits/word in 5 base-243
//   bytes) + 2 bytes (trits 120..127: byte24=5 trits, byte25=3 trits); codes = trit+1.
//   Scales are copied unchanged from v1.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

struct Bq35Header {
    char     magic[8];
    uint32_t version, num_layers, hidden, inter, nh, nkv, hd;
    uint32_t nk, nv, dk, dv, conv_k, vocab, tie_emb, had_block;
    float    eps, rope_theta;
    uint32_t rotary_dim, eos_token_id;
};
static_assert(sizeof(Bq35Header) == 84, "header size");

struct Reader {
    FILE* f;
    void read(void* dst, std::size_t n) const {
        if (n == 0) return;
        if (std::fread(dst, 1, n, f) != n) throw std::runtime_error("unexpected EOF");
    }
};

struct Writer {
    FILE* f;
    void write(const void* src, std::size_t n) {
        if (n == 0) return;
        if (std::fwrite(src, 1, n, f) != n) throw std::runtime_error("write failed");
    }
};

static void copy_section(FILE* in, FILE* out, std::uint64_t nbytes) {
    std::vector<char> buf(1u << 22);
    while (nbytes > 0) {
        const std::size_t chunk = std::size_t(std::min<std::uint64_t>(nbytes, buf.size()));
        if (std::fread(buf.data(), 1, chunk, in) != chunk) throw std::runtime_error("copy EOF");
        if (std::fwrite(buf.data(), 1, chunk, out) != chunk) throw std::runtime_error("copy write");
        nbytes -= chunk;
    }
}

// Encode one g128 group of 128 codes (0..2) from 8 v1 SWAR words into 26 base243 bytes.
static inline void encode_group(const std::uint32_t* w, std::uint8_t* out26) {
    std::uint8_t c[128];
    for (int wi = 0; wi < 8; ++wi) {
        const std::uint32_t u = w[wi];
        for (int e = 0; e < 4; ++e) {
            const std::uint32_t b = (u >> (8 * e)) & 0xffu;
            for (int j = 0; j < 4; ++j) {
                const std::uint8_t code = std::uint8_t((b >> (2 * j)) & 3u);
                if (code > 2u) throw std::runtime_error("non-ternary 2-bit code 3 in v1 weights");
                c[wi * 16 + j * 4 + e] = code;
            }
        }
    }
    for (int j = 0; j < 25; ++j) {
        unsigned v = 0, p3 = 1;
        for (int i = 0; i < 5; ++i) { v += unsigned(c[j * 5 + i]) * p3; p3 *= 3u; }
        out26[j] = std::uint8_t(v);
    }
    {
        unsigned v = 0, p3 = 1;
        for (int i = 0; i < 3; ++i) { v += unsigned(c[125 + i]) * p3; p3 *= 3u; }
        out26[25] = std::uint8_t(v);
    }
}

// Convert a Q2 projection section v1 -> v2 and write it.
static void convert_q2(FILE* in, FILE* out, const char* label, bool verbose) {
    Reader r{in};
    uint32_t N = 0, K = 0;
    r.read(&N, 4); r.read(&K, 4);
    if ((K & 127u) != 0u) throw std::runtime_error("invalid K in Q2 section");
    const std::uint32_t ng = K / 128u;
    const std::size_t w1_row = std::size_t(K) / 4u;
    const std::size_t w1_bytes = std::size_t(N) * w1_row;
    const std::size_t s_bytes = std::size_t(N) * ng * 2u;
    std::vector<std::uint8_t> w1(w1_bytes), s1(s_bytes);
    r.read(w1.data(), w1_bytes);
    r.read(s1.data(), s_bytes);

    const std::size_t wa_row = std::size_t(ng) * 24u;
    const std::size_t wb_row = std::size_t(ng) * 2u;
    std::vector<std::uint8_t> wa(std::size_t(N) * wa_row), wb(std::size_t(N) * wb_row);

    unsigned nthr = std::thread::hardware_concurrency();
    if (nthr > 8u) nthr = 8u;
    if (nthr < 1u) nthr = 1u;
    if (N < 64u) nthr = 1u;
    auto worker = [&](unsigned tid) {
        for (uint32_t n = tid; n < N; n += nthr) {
            const std::uint8_t* src = w1.data() + std::size_t(n) * w1_row;
            std::uint8_t* dA = wa.data() + std::size_t(n) * wa_row;
            std::uint8_t* dB = wb.data() + std::size_t(n) * wb_row;
            for (std::uint32_t g = 0; g < ng; ++g) {
                std::uint32_t words[8];
                std::memcpy(words, src + std::size_t(g) * 32u, 32);
                std::uint8_t out26[26];
                encode_group(words, out26);
                std::memcpy(dA + std::size_t(g) * 24u, out26, 24);
                dB[g * 2u] = out26[24];
                dB[g * 2u + 1u] = out26[25];
            }
        }
    };
    if (nthr == 1u) worker(0);
    else {
        std::vector<std::thread> th;
        th.reserve(nthr);
        for (unsigned t = 0; t < nthr; ++t) th.emplace_back(worker, t);
        for (auto& t : th) t.join();
    }

    // write v2 section
    Writer wr{out};
    wr.write(&N, 4); wr.write(&K, 4);
    wr.write(wa.data(), wa.size());
    wr.write(wb.data(), wb.size());
    wr.write(s1.data(), s1.size());
    if (verbose) std::fprintf(stderr, "  %-14s N=%u K=%u ng=%u  w1=%.1fMB -> wa=%.1f wb=%.1f s=%.1f MB\n",
                              label, N, K, ng, w1_bytes / 1e6, wa.size() / 1e6, wb.size() / 1e6, s1.size() / 1e6);
}

static Bq35Header read_header(FILE* in) {
    Bq35Header h{};
    if (std::fread(&h, 1, sizeof(h), in) != sizeof(h)) throw std::runtime_error("short header");
    return h;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <v1.bq35> <v2.bq35>\n", argv[0]);
        return 1;
    }
    const char* in_path = argv[1];
    const char* out_path = argv[2];
    FILE* in = std::fopen(in_path, "rb");
    if (!in) { std::fprintf(stderr, "cannot open %s\n", in_path); return 1; }
    FILE* out = std::fopen(out_path, "wb");
    if (!out) { std::fprintf(stderr, "cannot open %s for writing\n", out_path); return 1; }
    try {
        Bq35Header h = read_header(in);
        if (std::memcmp(h.magic, "BQ350001", 8) != 0) throw std::runtime_error("input is not BQ350001");
        std::memcpy(h.magic, "BQ350002", 8);
        if (std::fwrite(&h, 1, sizeof(h), out) != sizeof(h)) throw std::runtime_error("header write");
        std::vector<uint8_t> flags(h.num_layers);
        if (std::fread(flags.data(), 1, flags.size(), in) != flags.size()) throw std::runtime_error("flags read");
        if (std::fwrite(flags.data(), 1, flags.size(), out) != flags.size()) throw std::runtime_error("flags write");

        const uint32_t D = h.hidden, Dff = h.inter;
        const uint32_t kd = h.nk * h.dk, vd = h.nv * h.dv, conv_dim = 2u * kd + vd;
        // embed Q2, emb_signs, final_norm, [lm_head Q2, lm_signs if untied]
        convert_q2(in, out, "embed", true);
        copy_section(in, out, std::uint64_t(D) * 2u);
        copy_section(in, out, std::uint64_t(D) * 2u);
        if (h.tie_emb == 0u) {
            convert_q2(in, out, "lm_head", true);
            copy_section(in, out, std::uint64_t(D) * 2u);
        } else {
            std::fprintf(stderr, "  tied lm_head -> reuse embed\n");
        }
        for (uint32_t i = 0; i < h.num_layers; ++i) {
            const bool linear = flags[i] != 0;
            copy_section(in, out, std::uint64_t(D) * 2u);   // in_norm
            copy_section(in, out, std::uint64_t(D) * 2u);   // post_norm
            if (linear) {
                copy_section(in, out, std::uint64_t(D) * 2u);                    // gdn_signs
                convert_q2(in, out, "in_qkv", false);
                convert_q2(in, out, "in_z", false);
                copy_section(in, out, std::uint64_t(h.nv) * D * 2u);             // in_a
                copy_section(in, out, std::uint64_t(h.nv) * D * 2u);             // in_b
                copy_section(in, out, std::uint64_t(conv_dim) * h.conv_k * 4u);  // conv_w
                copy_section(in, out, std::uint64_t(h.nv) * 4u);                 // A_log
                copy_section(in, out, std::uint64_t(h.nv) * 4u);                 // dt_bias
                copy_section(in, out, std::uint64_t(h.dv) * 2u);                 // gdn_norm
                copy_section(in, out, std::uint64_t(vd) * 2u);                   // out_signs
                convert_q2(in, out, "out_proj", false);
            } else {
                copy_section(in, out, std::uint64_t(D) * 2u);                    // qkv_signs
                convert_q2(in, out, "qkv_proj", false);
                copy_section(in, out, std::uint64_t(h.hd) * 2u);                 // q_norm
                copy_section(in, out, std::uint64_t(h.hd) * 2u);                 // k_norm
                copy_section(in, out, std::uint64_t(h.nh) * h.hd * 2u);          // o_signs
                convert_q2(in, out, "o_proj", false);
            }
            copy_section(in, out, std::uint64_t(D) * 2u);                        // gu_signs
            convert_q2(in, out, "gu_proj", false);
            copy_section(in, out, std::uint64_t(Dff) * 2u);                      // down_signs
            convert_q2(in, out, "down_proj", false);
            if ((i + 1) % 8 == 0 || i == 0)
                std::fprintf(stderr, "  layer %u/%u done\n", i + 1, h.num_layers);
        }
        std::fclose(in); in = nullptr;
        if (std::fclose(out) != 0) throw std::runtime_error("close failed");
        out = nullptr;
        std::fprintf(stderr, "converted %s -> %s\n", in_path, out_path);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        if (in) std::fclose(in);
        if (out) std::fclose(out);
        return 1;
    }
    return 0;
}
