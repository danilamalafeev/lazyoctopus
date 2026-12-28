#pragma once
// ============================================================================
// W6-T2/W7-T2: Hybrid multi-slot decode scheduler (B=1 -> solo Adaptive MTP,
// B=2..8 -> batched 1-token-per-slot decode in one weight-read pass).
//
// GPU-agnostic: the host supplies prefill-chunk and decode callbacks, so the same
// state machine backs the CLI verification/benchmark harness here and Track 1's
// multi-slot `--serve --slots N` pool (replace the callbacks with SSE emission).
//
// Invariants:
//   * Every slot owns one resident slot_id in [0, resident_slots). The GDN conv/SSM
//     state slice, FullAttn KV slice, and current token/position live in that slot.
//   * active_decoding_slots == 1  -> solo path (existing Adaptive MTP if loaded, else
//                                    existing base M=1 decode); zero batched overhead.
//   * active_decoding_slots 2..8  -> one batched M=B decode step: each active slot
//                                    emits exactly one token; all rows independent.
//   * joining slots prefill in chunks (default C=512, matching the B=1 chunk policy
//     and exact parity) and interleave with decode steps so active streams are not
//     dropped; leaving/done slots release their resident slot for queued specs.
//   * MTP head state is only valid for the solo stream: the host resets/re-seeds it
//     on a 2+ -> 1 transition (exact target greedy is unaffected; drafts re-warm).
// ============================================================================
#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace tme {

struct BatchSlotSpec {
    std::vector<uint32_t> prompt;
    int max_new = 0;
    int join_after_decodes = 0;  // admit after N completed global decode steps (0 = now)
    int leave_after = 0;         // if >0: stop after emitting this many tokens
};

struct BatchSlotState {
    int logical_id = 0;
    uint32_t slot_id = 0;        // resident GDN/KV slice index
    std::vector<uint32_t> prompt;
    std::vector<uint32_t> gen;   // emitted tokens (gen.back() = last token emitted)
    uint32_t pos = 0;            // tokens already processed by the model (KV length)
    uint32_t prefill_next = 0;   // next prompt token index to prefill
    int max_new = 0;
    int join_after_decodes = 0;
    int leave_after = 0;
    bool prefilling = false;     // still in prefill chunks
    bool active = false;         // decoding (needs decode tokens)
    bool done = false;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    int decode_tokens = 0;
    uint32_t mtp_drafted = 0;   // W7-T3 batched MTP speculation stats
    uint32_t mtp_accepted = 0;
    uint32_t mtp_rounds = 0;
    bool dedicated_mtp = false;
};

enum class BatchStepKind { NONE, PREFILL, SOLO, BATCH };

struct BatchStepPlan {
    BatchStepKind kind = BatchStepKind::NONE;
    int prefill_state = -1;      // slots_ index for PREFILL
    uint32_t tok_off = 0;        // prompt token offset of this chunk
    uint32_t len = 0;            // chunk length
    uint32_t pos0 = 0;           // == tok_off
    bool is_first = false;
    bool is_last = false;
    std::vector<int> decode_states;  // slots_ indices for SOLO/BATCH
};

class HybridScheduler {
public:
    HybridScheduler(uint32_t resident_slots, uint32_t max_batch, uint32_t prefill_chunk,
                    uint32_t eos_token_id, bool interleave_prefill = true,
                    uint32_t chunk_align = 256u)
        : resident_(resident_slots), max_batch_(max_batch), chunk_(prefill_chunk),
          chunk_align_(chunk_align ? chunk_align : 256u),
          eos_(eos_token_id), interleave_(interleave_prefill) {
        slot_used_.assign(resident_, false);
    }

    void add_spec(const BatchSlotSpec& s) {
        PendingSpec p;
        static_cast<BatchSlotSpec&>(p) = s;
        p.logical_id = int(specs_.size());
        specs_.push_back(s);
        pending_.push_back(std::move(p));
    }

    // True if the prompt should be split into chunks under the B=1 chunk gate:
    // prefill_chunk > 0, C % 256 == 0, P > C and P % chunk_align == 0 (same rule as run_step).
    bool chunked_prompt(uint32_t P) const {
        return chunk_ > 0u && (chunk_ % 256u) == 0u && P > chunk_ && (P % chunk_align_) == 0u;
    }

    bool all_done() const {
        if (!pending_ready()) return false;
        for (const auto& s : slots_) if (!s.done) return false;
        return true;
    }
    bool any_active() const {
        for (const auto& s : slots_) if (s.active && !s.done) return true;
        return false;
    }
    int num_decode_steps() const { return decode_steps_; }
    size_t num_states() const { return slots_.size(); }
    const BatchSlotState& state(int i) const { return slots_[int(i)]; }
    const std::vector<BatchSlotState>& states() const { return slots_; }
    const std::vector<BatchSlotSpec>& specs() const { return specs_; }

    bool pending_ready() const {
        if (!pending_.empty()) return false;
        for (const auto& s : slots_) if (!s.done) return false;
        return true;
    }

    // Admit queued specs into free resident slots when their join condition is met.
    // If nothing else can run, force-admit the earliest pending spec to avoid deadlock.
    void pump_admissions(bool force = false) {
        for (;;) {
            int pick = -1;
            for (size_t i = 0; i < pending_.size(); ++i) {
                if (force || decode_steps_ >= pending_[i].join_after_decodes) { pick = int(i); break; }
            }
            if (pick < 0) return;
            int free_id = -1;
            for (uint32_t i = 0; i < resident_; ++i) if (!slot_used_[i]) { free_id = int(i); break; }
            if (free_id < 0) return;
            PendingSpec sp = std::move(pending_[size_t(pick)]);
            pending_.erase(pending_.begin() + pick);
            slot_used_[size_t(free_id)] = true;
            BatchSlotState st;
            st.logical_id = sp.logical_id;
            st.slot_id = uint32_t(free_id);
            st.prompt = std::move(sp.prompt);
            st.max_new = sp.max_new;
            st.join_after_decodes = sp.join_after_decodes;
            st.leave_after = sp.leave_after;
            st.prefilling = true;
            slots_.push_back(std::move(st));
        }
    }

    // Decide the next GPU step. Does not mutate slot progress (caller commits with
    // finish_prefill_chunk / finish_decode).
    BatchStepPlan next_plan() {
        pump_admissions();
        BatchStepPlan plan;

        int pf = -1;
        uint32_t pf_len = 0;
        for (size_t i = 0; i < slots_.size(); ++i) {
            const auto& s = slots_[i];
            if (s.done || !s.prefilling) continue;
            const uint32_t P = uint32_t(s.prompt.size());
            const bool ch = chunked_prompt(P);
            const uint32_t off = s.prefill_next;
            const uint32_t len = ch ? std::min<uint32_t>(chunk_, P - off) : (P - off);
            pf = int(i); pf_len = len;
            plan.tok_off = off;
            plan.pos0 = off;
            plan.is_first = (off == 0u);
            plan.is_last = (off + len >= P);
            break;
        }

        std::vector<int> dec;
        for (size_t i = 0; i < slots_.size(); ++i) {
            const auto& s = slots_[i];
            if (s.done || !s.active) continue;
            if (int(s.gen.size()) >= s.max_new) continue;
            if (int(s.gen.size()) >= s.leave_after && s.leave_after > 0) continue;
            dec.push_back(int(i));
        }

        // Deadlock guard: nothing can run but unmet join specs remain.
        if (pf < 0 && dec.empty()) {
            bool any_pending = false;
            for (const auto& sp : pending_) { (void)sp; any_pending = true; break; }
            if (any_pending) {
                pump_admissions(true);
                return next_plan();
            }
            plan.kind = BatchStepKind::NONE;
            return plan;
        }

        // Initial batch: finish all pending prefills before the first decode step so the
        // batched decode phase is clean; later (dynamic) joins alternate one chunk with
        // one decode step so active streams keep streaming.
        const bool do_prefill = (pf >= 0) &&
            (dec.empty() || !interleave_ || !last_was_prefill_ || decode_steps_ == 0);
        if (do_prefill) {
            plan.kind = BatchStepKind::PREFILL;
            plan.prefill_state = pf;
            plan.len = pf_len;
            return plan;
        }
        if (dec.size() == 1u) {
            plan.kind = BatchStepKind::SOLO;
            plan.decode_states = dec;
            return plan;
        }
        plan.kind = BatchStepKind::BATCH;
        const size_t take = std::min<size_t>(dec.size(), max_batch_);
        plan.decode_states.assign(dec.begin(), dec.begin() + long(take));
        return plan;
    }

    // Called after the host executed the prefill chunk (len tokens at tok_off/pos0).
    // On the last chunk, out_token is the greedy token produced from the last prompt
    // position (bonus token, emitted immediately like the B=1 path).
    void finish_prefill_chunk(int state_idx, uint32_t len, bool is_last, uint32_t out_token, double ms) {
        auto& s = slots_[size_t(state_idx)];
        s.prefill_ms += ms;
        s.prefill_next += len;
        s.pos = s.prefill_next;
        last_was_prefill_ = true;
        if (!is_last) return;
        s.prefilling = false;
        s.active = true;
        s.gen.push_back(out_token);
        maybe_finish(s, out_token);
    }

    // Called after the host executed one decode step for `states` (one token per slot).
    void finish_decode(const std::vector<int>& states, const std::vector<uint32_t>& tokens, double ms) {
        for (size_t k = 0; k < states.size(); ++k) {
            auto& s = slots_[size_t(states[k])];
            const uint32_t tk = tokens[k];
            s.gen.push_back(tk);
            s.pos += 1u;
            s.decode_ms += ms;
            ++s.decode_tokens;
            maybe_finish(s, tk);
        }
        ++decode_steps_;
        last_was_prefill_ = false;
    }

    // W7-T3: batched K=1 speculative step for one or more slots. Each state emits its
    // per-slot token list (1 token on draft reject, 2 on accept); pos advances by the
    // number of model-verified tokens (= emitted tokens until done). `ms` is the GPU time
    // of the whole round (verify + batched MTP catch-up/draft).
    void finish_spec_step(const std::vector<int>& states,
                          const std::vector<std::vector<uint32_t>>& toks,
                          const std::vector<uint32_t>& accepted, double ms) {
        for (size_t k = 0; k < states.size(); ++k) {
            auto& s = slots_[size_t(states[k])];
            s.decode_ms += ms;
            ++s.mtp_rounds;
            s.mtp_drafted += 1u;
            s.mtp_accepted += accepted[k];
            uint32_t adv = 0u;
            for (uint32_t tk : toks[k]) {
                if (s.done) break;
                s.gen.push_back(tk);
                ++s.decode_tokens;
                ++adv;
                maybe_finish(s, tk);
            }
            s.pos += adv;
        }
        ++decode_steps_;
        last_was_prefill_ = false;
    }

    // Solo Adaptive-MTP round: one verify pass may emit several accepted tokens at once.
    // Appends tokens in order (capped by max_new / leave_after / EOS), advances pos by
    // pos_advance (tokens consumed by the main model) and counts emitted tokens as steps.
    void finish_solo_round(int state_idx, const std::vector<uint32_t>& tokens, uint32_t pos_advance, double ms) {
        auto& s = slots_[size_t(state_idx)];
        s.decode_ms += ms;
        for (uint32_t tk : tokens) {
            if (s.done) break;
            s.gen.push_back(tk);
            ++s.decode_tokens;
            ++decode_steps_;
            maybe_finish(s, tk);
        }
        s.pos += pos_advance;
        last_was_prefill_ = false;
    }

private:
    struct PendingSpec : BatchSlotSpec {
        int logical_id = 0;
    };

    void maybe_finish(BatchSlotState& s, uint32_t last_tok) {
        const bool max_hit = int(s.gen.size()) >= s.max_new;
        const bool leave_hit = s.leave_after > 0 && int(s.gen.size()) >= s.leave_after;
        const bool eos_hit = (last_tok == eos_);
        if (max_hit || leave_hit || eos_hit) {
            s.active = false;
            s.done = true;
            if (s.slot_id < slot_used_.size()) slot_used_[s.slot_id] = false;
        }
    }

    uint32_t resident_ = 4, max_batch_ = 8, chunk_ = 512, chunk_align_ = 256, eos_ = 0;
    bool interleave_ = true;
    bool last_was_prefill_ = false;
    int decode_steps_ = 0;
    std::vector<bool> slot_used_;
    std::vector<PendingSpec> pending_;
    std::vector<BatchSlotSpec> specs_;
    std::vector<BatchSlotState> slots_;
};

} // namespace tme
