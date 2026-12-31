#pragma once
// ============================================================================
// Zero-Copy Virtual KV-Cache Pool & Segment View Descriptors for AsyncReasoning
//
// Design invariants:
//   * Single shared physical KV pool [pool_cap, nkv, hd] FP16 per FullAttn layer
//     storing UNROTATED (post-k_norm, pre-RoPE) Keys and Values.
//   * Switching between Thinker, Writer, Mode-Switch, or User-Input views never
//     copies any KV bytes and performs zero per-step heap allocations.
//   * Metal attention shaders scan `VirtualKVViewDesc::segs[0..num_segs-1]` and
//     apply partial RoPE on the fly at `virtual_pos = seg.virtual_pos_offset + loc`.
// ============================================================================

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace tme {

static constexpr uint32_t kMaxVirtualKVSegments = 128u;
static constexpr uint32_t kMaxAsyncWorkers      = 2u;   // Thinker (0) + Writer (1)
static constexpr uint32_t kVirtualKVPageTokens  = 64u;
static constexpr uint32_t kInvalidPhysPos       = 0xFFFFFFFFu;

// Matches Metal struct `VirtualKVSegment` byte-for-byte (16 bytes).
struct alignas(16) VirtualKVSegment {
    uint32_t phys_start         = 0u;
    uint32_t len                = 0u;
    uint32_t virtual_pos_offset = 0u;
    uint32_t pad                = 0u;
};
static_assert(sizeof(VirtualKVSegment) == 16u, "VirtualKVSegment must be 16 bytes");

// Matches Metal struct `VirtualKVViewDesc` byte-for-byte (2064 bytes).
// Stored in a pre-allocated shared MTLBuffer (2 views = 4128 B > 4096 B setBytes cap).
struct alignas(16) VirtualKVViewDesc {
    uint32_t num_segs        = 0u;
    uint32_t total_len       = 0u;
    uint32_t query_vpos_base = 0u;
    uint32_t write_phys_base = kInvalidPhysPos;
    VirtualKVSegment segs[kMaxVirtualKVSegments]{};
};
static_assert(sizeof(VirtualKVViewDesc) == 16u + kMaxVirtualKVSegments * 16u,
              "VirtualKVViewDesc layout mismatch");

// Matches Metal struct `Q35VirtualAttnParams` byte-for-byte (48 bytes).
struct Q35VirtualAttnParams {
    uint32_t M               = 1u;
    uint32_t nh              = 0u;
    uint32_t nkv             = 0u;
    uint32_t hd              = 256u;
    uint32_t rotary_dim      = 64u;
    uint32_t pool_cap        = 0u;
    uint32_t is_multi_worker = 0u;
    uint32_t nsplits         = 32u;
    float    eps             = 1e-6f;
    float    theta           = 1e7f;
    float    scale           = 0.0625f;
    float    pad2            = 0.0f;
};
static_assert(sizeof(Q35VirtualAttnParams) == 48u, "Q35VirtualAttnParams must be 48 bytes");

struct PhysSpan {
    uint32_t phys_start = 0u;
    uint32_t len        = 0u;
    uint32_t cap        = 0u; // reserved capacity in this span (>= len)
};

// Fixed-capacity logical KV block: zero heap allocations during decode/prefill.
struct LogicalKVBlock {
    std::array<PhysSpan, kMaxVirtualKVSegments> spans{};
    uint32_t num_spans     = 0u;
    uint32_t total_len     = 0u;
    uint64_t version       = 0u; // incremented on every append/reset (tracks GDN cache validity)
    uint32_t gdn_slot      = 0u; // slot in layer conv_pool / ssm_pool
    bool     fixed_scratch = false;
    uint32_t scratch_base  = 0u;
    uint32_t scratch_cap   = 0u;

    void clear_keep_scratch() {
        total_len = 0u;
        ++version;
        if (fixed_scratch) {
            num_spans = 1u;
            spans[0] = PhysSpan{scratch_base, 0u, scratch_cap};
        } else {
            num_spans = 0u;
        }
    }

    void reset_all() {
        num_spans     = 0u;
        total_len     = 0u;
        ++version;
        fixed_scratch = false;
        scratch_base  = 0u;
        scratch_cap   = 0u;
    }
};

// Bump-paged shared physical KV pool manager.
// Guarantees 0 bytes of physical KV memory ever copied across view switches or injections.
class VirtualKVPool {
public:
    explicit VirtualKVPool(uint32_t pool_capacity = 0u,
                           uint32_t page_tokens = kVirtualKVPageTokens)
        : cap_(pool_capacity), page_tokens_(std::max<uint32_t>(1u, page_tokens)) {}

    void reset(uint32_t pool_capacity) {
        cap_             = pool_capacity;
        bump_            = 0u;
        kv_bytes_copied_ = 0u;
    }

    uint32_t capacity() const { return cap_; }
    uint32_t used_phys_tokens() const { return bump_; }
    uint64_t kv_bytes_copied() const { return kv_bytes_copied_; }

    double kv_rss_mb(uint32_t n_full_attn_layers, uint32_t nkv, uint32_t hd) const {
        // K + V FP16 buffers across all FullAttn layers for the active physical pool capacity.
        const double bytes = double(n_full_attn_layers) * 2.0 * double(cap_) *
                             double(nkv) * double(hd) * 2.0;
        return bytes / (1024.0 * 1024.0);
    }

    double active_kv_mb(uint32_t n_full_attn_layers, uint32_t nkv, uint32_t hd) const {
        const double bytes = double(n_full_attn_layers) * 2.0 * double(bump_) *
                             double(nkv) * double(hd) * 2.0;
        return bytes / (1024.0 * 1024.0);
    }

    // Reserve a reusable fixed scratch range (e.g., Mode-Switch question block).
    void init_scratch_block(LogicalKVBlock& blk, uint32_t max_tokens) {
        if (bump_ + max_tokens > cap_) {
            throw std::runtime_error("VirtualKVPool exhausted allocating scratch block");
        }
        blk.fixed_scratch = true;
        blk.scratch_base  = bump_;
        blk.scratch_cap   = max_tokens;
        blk.num_spans     = 1u;
        blk.spans[0]      = PhysSpan{bump_, 0u, max_tokens};
        blk.total_len     = 0u;
        ++blk.version;
        bump_ += max_tokens;
    }

    // Allocate a contiguous physical run of `n_tokens` for `blk` (zero copies, zero heap allocs).
    // Returns the starting physical index `write_phys_base` where the `n_tokens` K/V rows will be written.
    uint32_t alloc_for_block(LogicalKVBlock& blk, uint32_t n_tokens) {
        if (n_tokens == 0u) return kInvalidPhysPos;
        if (blk.fixed_scratch) {
            if (blk.total_len + n_tokens > blk.scratch_cap) {
                throw std::runtime_error("VirtualKVPool scratch block overflow");
            }
            const uint32_t pos = blk.scratch_base + blk.total_len;
            blk.spans[0].len += n_tokens;
            blk.total_len += n_tokens;
            ++blk.version;
            return pos;
        }
        // Fast path 1: fits inside current reserved tail page of `blk`.
        if (blk.num_spans > 0u) {
            PhysSpan& tail = blk.spans[blk.num_spans - 1u];
            if (tail.len + n_tokens <= tail.cap) {
                const uint32_t pos = tail.phys_start + tail.len;
                tail.len += n_tokens;
                blk.total_len += n_tokens;
                ++blk.version;
                return pos;
            }
            // Fast path 2: tail sits right at the bump frontier -> extend in place.
            if (tail.phys_start + tail.cap == bump_) {
                const uint32_t need = (tail.len + n_tokens) - tail.cap;
                const uint32_t grow = std::max(need, page_tokens_);
                const uint32_t actual_grow = std::min(grow, cap_ - bump_);
                if (actual_grow < need) {
                    throw std::runtime_error("VirtualKVPool exhausted extending block at frontier");
                }
                const uint32_t pos = tail.phys_start + tail.len;
                tail.cap += actual_grow;
                tail.len += n_tokens;
                bump_ += actual_grow;
                blk.total_len += n_tokens;
                ++blk.version;
                return pos;
            }
        }
        // Allocate a fresh contiguous page from the bump frontier.
        if (blk.num_spans >= kMaxVirtualKVSegments) {
            throw std::runtime_error("LogicalKVBlock exceeded kMaxVirtualKVSegments");
        }
        const uint32_t alloc_cap = std::min(std::max(n_tokens, page_tokens_), cap_ - bump_);
        if (alloc_cap < n_tokens) {
            throw std::runtime_error("VirtualKVPool exhausted (increase --max-seq)");
        }
        const uint32_t pos = bump_;
        blk.spans[blk.num_spans++] = PhysSpan{pos, n_tokens, alloc_cap};
        bump_ += alloc_cap;
        blk.total_len += n_tokens;
        ++blk.version;
        return pos;
    }

    // Zero-copy rollback of the last `n_tokens` allocated onto `blk` (e.g. rejected MTP drafts).
    // Only valid immediately after `alloc_for_block(blk, Mv)` with `n_tokens < Mv`.
    void rollback_block(LogicalKVBlock& blk, uint32_t n_tokens) {
        while (n_tokens > 0u && blk.num_spans > 0u) {
            PhysSpan& tail = blk.spans[blk.num_spans - 1u];
            const uint32_t d = std::min(n_tokens, tail.len);
            tail.len -= d;
            blk.total_len -= d;
            n_tokens -= d;
            if (tail.len == 0u && !blk.fixed_scratch) {
                if (tail.phys_start + tail.cap == bump_) bump_ -= tail.cap;
                --blk.num_spans;
            }
        }
        ++blk.version;
    }

    // Explicit physical placement helper (used by parity tests to scramble physical layout).
    void place_block_at(LogicalKVBlock& blk, uint32_t phys_start, uint32_t len) {
        if (phys_start + len > cap_) {
            throw std::runtime_error("VirtualKVPool::place_block_at out of bounds");
        }
        blk.reset_all();
        if (len > 0u) {
            blk.spans[0]  = PhysSpan{phys_start, len, len};
            blk.num_spans = 1u;
            blk.total_len = len;
        }
        bump_ = std::max(bump_, phys_start + len);
        ++blk.version;
    }

    // Build a flat VirtualKVViewDesc over an arbitrary ordered chain of blocks (zero heap allocs).
    static void build_view(VirtualKVViewDesc& out,
                           const LogicalKVBlock* const* blocks,
                           uint32_t n_blocks,
                           uint32_t query_vpos_base,
                           uint32_t write_phys_base) {
        out.num_segs        = 0u;
        out.total_len       = 0u;
        out.query_vpos_base = query_vpos_base;
        out.write_phys_base = write_phys_base;
        uint32_t vpos = 0u;
        for (uint32_t bi = 0u; bi < n_blocks; ++bi) {
            const LogicalKVBlock* blk = blocks[bi];
            if (!blk) continue;
            for (uint32_t si = 0u; si < blk->num_spans; ++si) {
                const PhysSpan& sp = blk->spans[si];
                if (sp.len == 0u) continue;
                // Coalesce adjacent physical spans when they are contiguous in both physical & virtual space.
                if (out.num_segs > 0u) {
                    VirtualKVSegment& prev = out.segs[out.num_segs - 1u];
                    if (prev.phys_start + prev.len == sp.phys_start &&
                        prev.virtual_pos_offset + prev.len == vpos) {
                        prev.len += sp.len;
                        vpos += sp.len;
                        continue;
                    }
                }
                if (out.num_segs >= kMaxVirtualKVSegments) {
                    throw std::runtime_error("VirtualKVViewDesc exceeded kMaxVirtualKVSegments");
                }
                out.segs[out.num_segs++] = VirtualKVSegment{sp.phys_start, sp.len, vpos, 0u};
                vpos += sp.len;
            }
        }
        out.total_len = vpos;
    }

private:
    uint32_t cap_             = 0u;
    uint32_t page_tokens_     = kVirtualKVPageTokens;
    uint32_t bump_            = 0u;
    uint64_t kv_bytes_copied_ = 0u;
};

} // namespace tme
