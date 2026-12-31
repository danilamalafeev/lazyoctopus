#pragma once
// ============================================================================
// Native Apple Metal AsyncReasoning Runtime (yandex-research/AsyncReasoning)
//
// Implements the exact upstream protocol (main + ar_on_gdn + ar_on_gdn_async_inputs):
//   * 6 logical blocks inside ONE zero-copy VirtualKVPool:
//       [Prompt | UserInput | Thinker | Writer | ModePrompt | ModeQuestion]
//   * 3-state machine: THINKER_ONLY -> THINKER_AND_WRITER (B=2) -> WRITER_ONLY
//   * Periodic zero-shot yes/no (or write/think) logsumexp mode-switching
//   * Live mid-thought User Input injection (0 bytes KV copied)
//   * Hybrid Qwen3.5 GDN affine composition (S_out = S_in @ A_hat + B_hat)
// ============================================================================

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <functional>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include <mach/mach.h>
#include <sys/resource.h>

#include "ternary/virtual_kv.hpp"

namespace tme {

enum class AsyncReasoningState : uint32_t {
    THINKER_ONLY       = 0u,
    THINKER_AND_WRITER = 1u,
    WRITER_ONLY        = 2u,
};

inline const char* ar_state_name(AsyncReasoningState s) {
    switch (s) {
        case AsyncReasoningState::THINKER_ONLY:       return "thinker_only";
        case AsyncReasoningState::THINKER_AND_WRITER: return "thinker_and_writer";
        case AsyncReasoningState::WRITER_ONLY:        return "writer_only";
    }
    return "unknown";
}

// Fixed GDN pool slots reserved when AsyncReasoning / VKV oracle is active.
static constexpr uint32_t kArGdnSlotZero       = 0u; // permanently zero
static constexpr uint32_t kArGdnSlotPrompt     = 1u;
static constexpr uint32_t kArGdnSlotUser       = 2u;
static constexpr uint32_t kArGdnSlotThinker    = 3u;
static constexpr uint32_t kArGdnSlotWriter     = 4u;
static constexpr uint32_t kArGdnSlotModePrompt = 5u;
static constexpr uint32_t kArGdnSlotModeQ      = 6u;
static constexpr uint32_t kArGdnSlotTmp0       = 7u;
static constexpr uint32_t kArGdnSlotTmp1       = 8u;
static constexpr uint32_t kArGdnNumSlots       = 9u;

enum ArBlockId : int {
    AR_BLK_PROMPT      = 0,
    AR_BLK_USER        = 1,
    AR_BLK_THINKER     = 2,
    AR_BLK_WRITER      = 3,
    AR_BLK_MODE_PROMPT = 4,
    AR_BLK_MODE_Q      = 5,
    AR_BLK_COUNT       = 6,
};

// Exact upstream AsyncReasoning prompting (supports Qwen3.5 hybrid `ar_on_gdn` default
// and classic Qwen3 `main` style, plus `yesno` default or Sweep-D `writethink` tokens).
struct AsyncReasoningPrompting {
    std::string input_prompt;
    std::string thinker_output_prefix;
    std::string writer_output_prefix;
    std::string thinker_starter;
    std::string writer_starter;
    std::string mode_switching_prompt;
    std::string mode_switching_question;
    std::string yes_token;
    std::string no_token;

    static AsyncReasoningPrompting make(const std::string& problem,
                                        const std::string& prompt_style = "qwen35",
                                        const std::string& switch_tokens = "yesno") {
        AsyncReasoningPrompting p;
        if (prompt_style == "classic") {
            p.input_prompt          = "<|im_start|>user\n" + problem + "\n";
            p.thinker_output_prefix = "<|im_end|>\n<|im_start|>assistant\n<think>\n";
            p.writer_output_prefix  = " ... [SYSTEM: thoughts will continue here]\n</think>\n";
            p.thinker_starter       = "\n\n";
            p.writer_starter        = "\n\n";
            p.mode_switching_prompt =
                "<|im_start|>user\n"
                "You are an AI assistant that can think and write responses concurrently, and you must decide whether or not you should pause writing and think more.\n"
                "Read the current partial thoughts and response below, then decide whether you can continue writing the response without pausing (yes/no):\n"
                " - Answer \"yes\" if your thoughts have enough information to write the next response paragraph, even if the full task is not solved yet.\n"
                " - Answer \"no\" if your thoughts aren't enough to write the next response paragraph, i.e. if your response ran out of of thoughts.\n";
            p.mode_switching_question =
                "...\n\nWait, are my current thoughts enough to write the next paragraph or formula? (yes/no): ";
            p.yes_token = "yes";
            p.no_token  = "no";
            return p;
        }
        // Default: exact Qwen3.5 `ar_on_gdn` / `ar_on_gdn_async_inputs` template.
        p.input_prompt          = "<|im_start|>user\n" + problem;
        p.thinker_output_prefix = "<|im_end|>\n<|im_start|>assistant\n<think>";
        p.writer_output_prefix  = "\n</think>";
        p.thinker_starter       = "\n";
        p.writer_starter        = "\n\n";
        if (switch_tokens == "writethink") {
            p.mode_switching_prompt =
                "<|im_start|>user\n"
                "You are an AI assistant that thinks and writes responses concurrently. "
                "Decide whether to write the next sentence or think more.\n";
            p.mode_switching_question =
                "<|im_end|>\n<|im_start|>user\n"
                "Looking at the partial thoughts and partial response above, what should "
                "you do next? Reply with a single word: write (keep writing the response) "
                "or think (pause to think more).\n"
                "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
            p.yes_token = "write";
            p.no_token  = "think";
        } else {
            p.mode_switching_prompt =
                "<|im_start|>user\n"
                "You are an AI assistant that can think and write responses concurrently, and you must decide whether or not you should pause writing and think more.\n"
                "Read your current partial thoughts and partial response below, then decide whether you can continue writing the response without pausing.\n"
                " - Answer \"yes\" if your thoughts have enough information to write the next response paragraph, even if the full task is not solved yet.\n"
                " - Answer \"no\" if your thoughts aren't enough to write the next response paragraph, i.e. if your response ran out of thoughts.\n";
            p.mode_switching_question =
                "<|im_end|>\n<|im_start|>user\n"
                "Looking at the partial thoughts and partial response above, do you already have enough information in your thoughts to continue writing the next paragraph or formula of your response without pausing to think more? Reply with a single word: yes or no.\n"
                "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
            p.yes_token = "yes";
            p.no_token  = "no";
        }
        return p;
    }
};

struct AsyncReasoningConfig {
    int         budget          = 1024;
    int         check_interval  = 20;
    float       switch_thresh   = 0.0f;
    std::string prompt_style    = "qwen35";
    std::string switch_tokens   = "yesno";
    std::string inject_target   = "input"; // "input" ([Prompt|User|Thinker|Writer]) or "thinker"
    bool        interactive     = false;
    bool        emit_events     = false;
    bool        force_exact_lin = false;
    std::vector<std::pair<int, std::string>> scheduled_injections;
};

struct AsyncReasoningTelemetry {
    double   ttfa_ms         = -1.0;
    double   ttft_thinker_ms = -1.0;
    double   total_wall_ms   = 0.0;
    double   gpu_ms          = 0.0;
    uint32_t steps           = 0u;
    uint32_t thinker_tokens  = 0u;
    uint32_t writer_tokens   = 0u;
    uint32_t mode_checks     = 0u;
    uint32_t mode_yes        = 0u;
    uint32_t mode_no         = 0u;
    uint32_t injections      = 0u;
    uint64_t kv_bytes_copied = 0u;
    double   kv_rss_mb       = 0.0;
    double   kv_overhead_mb  = 0.0;
    double   peak_rss_mb     = 0.0;
    bool     eos             = false;
};

inline double ar_peak_rss_mb() {
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        // On macOS ru_maxrss is in bytes.
        return double(ru.ru_maxrss) / (1024.0 * 1024.0);
    }
    return 0.0;
}

inline double ar_current_rss_mb() {
    mach_task_basic_info_data_t info{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                  reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
        return double(info.resident_size) / (1024.0 * 1024.0);
    }
    return ar_peak_rss_mb();
}

inline std::string ar_json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '\"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char b[8];
                    std::snprintf(b, sizeof(b), "\\u%04x", unsigned(c));
                    out += b;
                } else {
                    out.push_back(char(c));
                }
        }
    }
    return out;
}

struct QueuedInjection {
    std::string text;
    std::string target = "input"; // "input" or "thinker"
};

class LiveInjectionQueue {
public:
    void push(std::string text, std::string target = "input") {
        if (text.empty()) return;
        std::lock_guard<std::mutex> lk(mtx_);
        q_.push_back(QueuedInjection{std::move(text), std::move(target)});
    }
    std::vector<QueuedInjection> pop_all() {
        std::lock_guard<std::mutex> lk(mtx_);
        std::vector<QueuedInjection> out;
        out.reserve(q_.size());
        while (!q_.empty()) {
            out.push_back(std::move(q_.front()));
            q_.pop_front();
        }
        return out;
    }
    bool empty() const {
        std::lock_guard<std::mutex> lk(mtx_);
        return q_.empty();
    }
private:
    mutable std::mutex mtx_;
    std::deque<QueuedInjection> q_;
};

// Describes how a GDN layer constructs its initial recurrent & conv state for a single view.
struct ArGdnSinglePlan {
    uint32_t conv_in_slot  = kArGdnSlotZero;
    uint32_t s_in_slot     = kArGdnSlotZero;   // starting slot before compose_blks
    uint32_t s_out_slot    = kArGdnSlotTmp0;
    int      target_blk_id = -1;               // block whose (A_hat, B_hat) receives accum (-1 = none)
    bool     accum_affine  = false;
    bool     lazy_affine   = false;            // buffer (k,v,a,b) instead of eager gdn_aff_accum
    bool     skip_store    = false;            // skip writing dead S_out (DualB2 Writer)
    uint32_t num_compose   = 0u;
    int      compose_blks[AR_BLK_COUNT]{};     // ordered blocks whose (A_hat, B_hat) are applied to s_in
};

struct ArTokenizerOps {
    std::function<std::vector<uint32_t>(const std::string&)> encode;
    std::function<std::string(const std::vector<uint32_t>&)> decode_ids;
    std::function<void(uint32_t, std::string&)>              append_token_bytes;
    std::function<std::vector<uint32_t>()>                   find_system_tokens;
    uint32_t eos_id    = 0u;
    uint32_t im_end_id = 0u;
    uint32_t vocab_size = 0u;
};

struct ArForwardOps {
    std::function<void()>               reset_gdn_all;
    std::function<void(int)>            reset_block_affine;
    std::function<void(int, double&)>   flush_block_affine;
    std::function<double()>             kv_rss_mb_fn;
    std::function<double()>             gdn_overhead_mb_fn;
    // Run 1 view of M tokens, write K/V to view.write_phys_base..+M, return pointer to last-token logits [V].
    std::function<const float*(const uint32_t* tok_ids, uint32_t M,
                               const VirtualKVViewDesc& view,
                               const ArGdnSinglePlan& gdn_plan,
                               bool want_logits, bool force_exact_linear,
                               double& gpu_ms_out)> forward_single;
    // Fast GPU argmax with exact forbidden-token fallback (optional; falls back to forward_single).
    std::function<uint32_t(uint32_t tok_id, const VirtualKVViewDesc& view,
                           const ArGdnSinglePlan& gdn_plan,
                           const std::vector<uint32_t>& forbidden,
                           double& gpu_ms_out)> forward_single_argmax;
    // Fast subset lm_head evaluation for ModeChk yes/no tokens (optional).
    std::function<const float*(const uint32_t* tok_ids, uint32_t M,
                               const VirtualKVViewDesc& view,
                               const ArGdnSinglePlan& gdn_plan,
                               const std::vector<uint32_t>& subset_ids,
                               double& gpu_ms_out)> forward_mode_subset;
    // Run B=2 parallel Thinker (row 0) + Writer (row 1) step (1 token each).
    // Returns pair of pointers (logits_thinker [V], logits_writer [V]).
    std::function<std::pair<const float*, const float*>(
        uint32_t tok_thinker, uint32_t tok_writer,
        const VirtualKVViewDesc& view_thinker, const VirtualKVViewDesc& view_writer,
        const ArGdnSinglePlan& gdn_thinker, const ArGdnSinglePlan& gdn_writer,
        double& gpu_ms_out)> forward_dual;
    // Fast GPU B=2 argmax with exact forbidden-token fallback (optional).
    std::function<std::pair<uint32_t, uint32_t>(
        uint32_t tok_thinker, uint32_t tok_writer,
        const VirtualKVViewDesc& view_thinker, const VirtualKVViewDesc& view_writer,
        const ArGdnSinglePlan& gdn_thinker, const ArGdnSinglePlan& gdn_writer,
        const std::vector<uint32_t>& forb_t, const std::vector<uint32_t>& forb_w,
        double& gpu_ms_out)> forward_dual_argmax;
};

struct AsyncReasoningResult {
    std::string writer_text;
    std::string thinker_text;
    std::vector<uint32_t> writer_tokens;
    std::vector<uint32_t> thinker_tokens;
    AsyncReasoningTelemetry telemetry;
};

// Helper: find single-token ID for string s using tokenizer encode (returns false if len != 1).
inline bool ar_single_token_id(const ArTokenizerOps& tok, const std::string& s, uint32_t& id_out) {
    auto ids = tok.encode(s);
    if (ids.size() == 1u) { id_out = ids[0]; return true; }
    return false;
}

inline float ar_logsumexp(const float* logits, const std::vector<uint32_t>& ids) {
    if (ids.empty()) return -1e30f;
    float mx = logits[ids[0]];
    for (std::size_t i = 1; i < ids.size(); ++i) mx = std::max(mx, logits[ids[i]]);
    float s = 0.0f;
    for (uint32_t id : ids) s += std::exp(logits[id] - mx);
    return mx + std::log(std::max(s, 1e-30f));
}

inline uint32_t ar_masked_argmax(const float* logits, uint32_t V,
                                 const std::vector<uint32_t>& forbidden) {
    uint32_t best_id = 0u;
    float best_val = -1e30f;
    for (uint32_t v = 0u; v < V; ++v) {
        const float val = logits[v];
        if (val > best_val) {
            bool is_forb = false;
            for (uint32_t fid : forbidden) {
                if (v == fid) { is_forb = true; break; }
            }
            if (is_forb) continue;
            best_val = val;
            best_id  = v;
        }
    }
    return best_id;
}

class AsyncReasoningRunner {
public:
    AsyncReasoningRunner(uint32_t pool_cap,
                         const AsyncReasoningConfig& cfg,
                         const ArTokenizerOps& tok,
                         const ArForwardOps& ops)
        : pool_(pool_cap), cfg_(cfg), tok_(tok), ops_(ops) {
        init_token_sets();
    }

    AsyncReasoningResult run(const std::string& problem,
                             const std::string& model_label,
                             const std::function<void(const std::string&)>& emit_json,
                             LiveInjectionQueue* live_queue = nullptr,
                             const std::atomic<bool>* cancel = nullptr) {
        const auto t_start = std::chrono::steady_clock::now();
        auto elapsed_ms = [&]() -> double {
            return std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_start).count();
        };

        AsyncReasoningPrompting pr = AsyncReasoningPrompting::make(
            problem, cfg_.prompt_style, cfg_.switch_tokens);
        resolve_yes_no_ids(pr);

        // Reset physical KV pool and all GDN states / affines (0 B copied).
        pool_.reset(pool_.capacity());
        for (int b = 0; b < AR_BLK_COUNT; ++b) {
            blks_[b].reset_all();
            cached_pred_ver_[b] = 0ULL;
        }
        blks_[AR_BLK_PROMPT].gdn_slot      = kArGdnSlotPrompt;
        blks_[AR_BLK_USER].gdn_slot        = kArGdnSlotUser;
        blks_[AR_BLK_THINKER].gdn_slot     = kArGdnSlotThinker;
        blks_[AR_BLK_WRITER].gdn_slot      = kArGdnSlotWriter;
        blks_[AR_BLK_MODE_PROMPT].gdn_slot = kArGdnSlotModePrompt;
        blks_[AR_BLK_MODE_Q].gdn_slot      = kArGdnSlotModeQ;
        pool_.init_scratch_block(blks_[AR_BLK_MODE_Q], 256u);
        ops_.reset_gdn_all();

        AsyncReasoningResult res;
        auto& tel = res.telemetry;
        tel.kv_rss_mb      = ops_.kv_rss_mb_fn ? ops_.kv_rss_mb_fn() : 0.0;
        tel.kv_overhead_mb = ops_.gdn_overhead_mb_fn ? ops_.gdn_overhead_mb_fn() : 0.0;

        if (emit_json) {
            std::ostringstream os;
            os.setf(std::ios::fixed); os.precision(3);
            os << "{\"type\":\"init\",\"mode\":\"async_reasoning\",\"model\":\""
               << ar_json_escape(model_label) << "\",\"kv_rss_mb\":" << tel.kv_rss_mb
               << ",\"kv_overhead_mb\":" << tel.kv_overhead_mb
               << ",\"kv_bytes_copied\":0}";
            emit_json(os.str());
        }

        // Tokenize all prompt sections.
        const auto prompt_ids  = tok_.encode(pr.input_prompt);
        const auto t_pref_ids  = tok_.encode(pr.thinker_output_prefix);
        const auto w_pref_ids  = tok_.encode(pr.writer_output_prefix);
        const auto t_start_ids = tok_.encode(pr.thinker_starter);
        const auto w_start_ids = tok_.encode(pr.writer_starter);
        const auto mp_ids      = tok_.encode(pr.mode_switching_prompt);
        mode_q_ids_            = tok_.encode(pr.mode_switching_question);

        if (prompt_ids.empty() || t_pref_ids.empty() || w_pref_ids.empty() ||
            t_start_ids.empty() || w_start_ids.empty() || mp_ids.empty() || mode_q_ids_.empty()) {
            throw std::runtime_error("AsyncReasoning: empty tokenized prompt component");
        }

        // Initial 4-block prefill into single shared physical KV pool (0 B copied).
        double pf_init_ms = 0.0, ms_t_only = 0.0, ms_dual = 0.0, ms_w_only = 0.0, ms_mode = 0.0, ms_inj = 0.0;
        uint32_t cnt_t_only = 0u, cnt_dual = 0u, cnt_w_only = 0u;
        prefill_block(prompt_ids,  {AR_BLK_PROMPT}, AR_BLK_PROMPT, false, pf_init_ms);
        prefill_block(t_pref_ids,  {AR_BLK_PROMPT, AR_BLK_THINKER}, AR_BLK_THINKER, true, pf_init_ms);
        prefill_block(w_pref_ids,  {AR_BLK_PROMPT, AR_BLK_THINKER, AR_BLK_WRITER}, AR_BLK_WRITER, true, pf_init_ms);
        prefill_block(mp_ids,      {AR_BLK_MODE_PROMPT}, AR_BLK_MODE_PROMPT, false, pf_init_ms);
        tel.gpu_ms += pf_init_ms;

        res.thinker_tokens = t_pref_ids;
        res.thinker_tokens.insert(res.thinker_tokens.end(), t_start_ids.begin(), t_start_ids.end());
        const std::size_t thinker_prefix_n = res.thinker_tokens.size();

        res.writer_tokens = w_pref_ids;
        res.writer_tokens.insert(res.writer_tokens.end(), w_start_ids.begin(), w_start_ids.end());
        const std::size_t writer_prefix_n = res.writer_tokens.size();

        AsyncReasoningState state = AsyncReasoningState::THINKER_ONLY;
        std::vector<bool> sched_used(cfg_.scheduled_injections.size(), false);
        std::string thinker_utf8_pending, writer_utf8_pending;

        auto drain_complete_utf8 = [](std::string& pending) -> std::string {
            std::string out;
            std::size_t i = 0, n = pending.size();
            while (i < n) {
                const unsigned char c = static_cast<unsigned char>(pending[i]);
                std::size_t need = 0;
                if (c < 0x80u) need = 1;
                else if ((c & 0xE0u) == 0xC0u) need = 2;
                else if ((c & 0xF0u) == 0xE0u) need = 3;
                else if ((c & 0xF8u) == 0xF0u) need = 4;
                else { out += "\xEF\xBF\xBD"; ++i; continue; }
                if (i + need > n) break; // wait for next token's continuation bytes
                bool valid = true;
                for (std::size_t k = 1; k < need; ++k) {
                    if ((static_cast<unsigned char>(pending[i + k]) & 0xC0u) != 0x80u) { valid = false; break; }
                }
                if (!valid) { out += "\xEF\xBF\xBD"; ++i; continue; }
                out.append(pending, i, need);
                i += need;
            }
            pending.erase(0, i);
            return out;
        };

        auto emit_tok = [&](const char* stream, int step, uint32_t tid,
                            std::string& pending, double ms_now) {
            tok_.append_token_bytes(tid, pending);
            std::string piece = drain_complete_utf8(pending);
            if (!emit_json || piece.empty()) return;
            std::ostringstream os;
            os.setf(std::ios::fixed); os.precision(3);
            os << "{\"type\":\"token\",\"stream\":\"" << stream << "\",\"step\":" << step
               << ",\"token_id\":" << tid << ",\"text\":\"" << ar_json_escape(piece)
               << "\",\"state\":\"" << ar_state_name(state)
               << "\",\"elapsed_ms\":" << ms_now
               << ",\"ttfa_ms\":" << tel.ttfa_ms
               << ",\"kv_rss_mb\":" << tel.kv_rss_mb
               << ",\"kv_bytes_copied\":" << pool_.kv_bytes_copied() << "}";
            emit_json(os.str());
        };

        auto apply_injection = [&](int step, const std::string& raw_text, const std::string& target) {
            const std::string formatted = "\n\nADDITIONAL USER INPUT: " + raw_text + "\n\n";
            const auto ids = tok_.encode(formatted);
            if (ids.empty()) return;
            const uint32_t need = uint32_t(ids.size());
            if (pool_.used_phys_tokens() + need + 64u >= pool_.capacity()) return;
            double ims = 0.0;
            if (ops_.flush_block_affine) {
                ops_.flush_block_affine(AR_BLK_THINKER, ims);
                ops_.flush_block_affine(AR_BLK_WRITER, ims);
            }
            if (target == "thinker") {
                prefill_block(ids, {AR_BLK_PROMPT, AR_BLK_USER, AR_BLK_THINKER}, AR_BLK_THINKER, true, ims);
                res.thinker_tokens.insert(res.thinker_tokens.end(), ids.begin(), ids.end());
            } else {
                prefill_block(ids, {AR_BLK_PROMPT, AR_BLK_USER}, AR_BLK_USER, true, ims);
            }
            ms_inj += ims; tel.gpu_ms += ims;
            ++tel.injections;
            if (emit_json) {
                std::ostringstream os;
                os.setf(std::ios::fixed); os.precision(3);
                os << "{\"type\":\"user_injected\",\"step\":" << step
                   << ",\"target\":\"" << ar_json_escape(target)
                   << "\",\"text\":\"" << ar_json_escape(raw_text)
                   << "\",\"tokens\":" << ids.size()
                   << ",\"kv_bytes_copied\":" << pool_.kv_bytes_copied()
                   << ",\"elapsed_ms\":" << elapsed_ms() << "}";
                emit_json(os.str());
            }
        };

        for (int step = 0; step < cfg_.budget; ++step) {
            if (cancel && cancel->load()) break;
            if (pool_.used_phys_tokens() + 16u >= pool_.capacity()) break;

            // Scheduled CLI injections at this step.
            for (std::size_t si = 0; si < cfg_.scheduled_injections.size(); ++si) {
                if (!sched_used[si] && cfg_.scheduled_injections[si].first == step) {
                    sched_used[si] = true;
                    apply_injection(step, cfg_.scheduled_injections[si].second, cfg_.inject_target);
                }
            }
            if (live_queue && !live_queue->empty()) {
                for (const auto& inj : live_queue->pop_all())
                    apply_injection(step, inj.text, inj.target.empty() ? cfg_.inject_target : inj.target);
            }
            if (pool_.used_phys_tokens() + 16u >= pool_.capacity()) break;

            if (state == AsyncReasoningState::THINKER_ONLY) {
                const uint32_t in_tok = res.thinker_tokens.back();
                double sm = 0.0;
                const uint32_t t_next = step_single_argmax(
                    in_tok, {AR_BLK_PROMPT, AR_BLK_USER, AR_BLK_THINKER},
                    AR_BLK_THINKER, true, thinker_forbidden_, sm, true);
                ms_t_only += sm; tel.gpu_ms += sm; ++cnt_t_only;
                res.thinker_tokens.push_back(t_next);
                ++tel.thinker_tokens;
                const double ms = elapsed_ms();
                if (tel.ttft_thinker_ms < 0.0) tel.ttft_thinker_ms = ms;
                emit_tok("thinker", step, t_next, thinker_utf8_pending, ms);
            } else if (state == AsyncReasoningState::WRITER_ONLY) {
                const uint32_t in_tok = res.writer_tokens.back();
                double sm = 0.0;
                const bool w_lazy = cfg_.interactive || !cfg_.scheduled_injections.empty();
                const uint32_t w_next = step_single_argmax(
                    in_tok, {AR_BLK_PROMPT, AR_BLK_USER, AR_BLK_THINKER, AR_BLK_WRITER},
                    AR_BLK_WRITER, w_lazy, writer_forbidden_, sm, w_lazy);
                ms_w_only += sm; tel.gpu_ms += sm; ++cnt_w_only;
                res.writer_tokens.push_back(w_next);
                ++tel.writer_tokens;
                const double ms = elapsed_ms();
                if (tel.ttfa_ms < 0.0) tel.ttfa_ms = ms;
                emit_tok("writer", step, w_next, writer_utf8_pending, ms);
            } else {
                // THINKER_AND_WRITER: batched B=2 parallel decode (1 weight pass for both!).
                const uint32_t t_in = res.thinker_tokens.back();
                const uint32_t w_in = res.writer_tokens.back();
                double sm = 0.0;
                auto [t_next, w_next] = step_dual_argmax(t_in, w_in, sm);
                ms_dual += sm; tel.gpu_ms += sm; ++cnt_dual;
                res.thinker_tokens.push_back(t_next);
                res.writer_tokens.push_back(w_next);
                ++tel.thinker_tokens;
                ++tel.writer_tokens;
                const double ms = elapsed_ms();
                if (tel.ttft_thinker_ms < 0.0) tel.ttft_thinker_ms = ms;
                if (tel.ttfa_ms < 0.0) tel.ttfa_ms = ms;
                emit_tok("thinker", step, t_next, thinker_utf8_pending, ms);
                emit_tok("writer", step, w_next, writer_utf8_pending, ms);
                if (is_end_of_step(res.writer_tokens)) {
                    state = AsyncReasoningState::THINKER_ONLY;
                }
            }
            tel.steps = uint32_t(step + 1);
            if (is_eos(res.writer_tokens.back())) { tel.eos = true; break; }

            if (state != AsyncReasoningState::WRITER_ONLY && has_eot_ && res.thinker_tokens.back() == eot_id_) {
                state = AsyncReasoningState::WRITER_ONLY;
            }
            if (state != AsyncReasoningState::WRITER_ONLY &&
                ((cfg_.check_interval > 0 && ((step + 1) % cfg_.check_interval == 0)) ||
                 is_end_of_step(res.thinker_tokens))) {
                float ys = 0.0f, ns = 0.0f;
                double sm = 0.0;
                const bool cont = check_mode_switch(ys, ns, sm);
                ms_mode += sm; tel.gpu_ms += sm;
                ++tel.mode_checks;
                if (cont) ++tel.mode_yes; else ++tel.mode_no;
                state = cont ? AsyncReasoningState::THINKER_AND_WRITER : AsyncReasoningState::THINKER_ONLY;
                if (emit_json) {
                    std::ostringstream os;
                    os.setf(std::ios::fixed); os.precision(3);
                    os << "{\"type\":\"mode_switch\",\"step\":" << step
                       << ",\"continue_writing\":" << (cont ? "true" : "false")
                       << ",\"yes_score\":" << ys << ",\"no_score\":" << ns
                       << ",\"state\":\"" << ar_state_name(state)
                       << "\",\"elapsed_ms\":" << elapsed_ms() << "}";
                    emit_json(os.str());
                }
            }
        }

        tel.total_wall_ms   = elapsed_ms();
        tel.kv_bytes_copied = pool_.kv_bytes_copied();
        tel.peak_rss_mb     = ar_peak_rss_mb();
        if (std::getenv("BONSAI2_AR_PROFILE") != nullptr) {
            std::fprintf(stderr,
                "[AR_PROFILE] wall=%.1fms gpu=%.1fms host_oh=%.1fms | init_pf=%.1fms | "
                "T_only=%ux%.2fms(%.1fms) | DualB2=%ux%.2fms(%.1fms) | W_only=%ux%.2fms(%.1fms) | "
                "ModeChk=%ux%.2fms(%.1fms) | Inj=%.1fms\n",
                tel.total_wall_ms, tel.gpu_ms, tel.total_wall_ms - tel.gpu_ms, pf_init_ms,
                cnt_t_only, cnt_t_only ? ms_t_only / cnt_t_only : 0.0, ms_t_only,
                cnt_dual,   cnt_dual   ? ms_dual   / cnt_dual   : 0.0, ms_dual,
                cnt_w_only, cnt_w_only ? ms_w_only / cnt_w_only : 0.0, ms_w_only,
                tel.mode_checks, tel.mode_checks ? ms_mode / tel.mode_checks : 0.0, ms_mode, ms_inj);
        }

        std::vector<uint32_t> t_gen(res.thinker_tokens.begin() + std::min(thinker_prefix_n, res.thinker_tokens.size()),
                                    res.thinker_tokens.end());
        std::vector<uint32_t> w_gen(res.writer_tokens.begin() + std::min(writer_prefix_n, res.writer_tokens.size()),
                                    res.writer_tokens.end());
        res.thinker_text = tok_.decode_ids(t_gen);
        res.writer_text  = tok_.decode_ids(w_gen);

        const double wall_s = std::max(tel.total_wall_ms * 1e-3, 1e-6);
        const double tok_s = double(tel.thinker_tokens + tel.writer_tokens) / wall_s;
        const double w_tok_s = double(tel.writer_tokens) / wall_s;

        if (emit_json) {
            std::ostringstream os;
            os.setf(std::ios::fixed); os.precision(3);
            os << "{\"type\":\"done\",\"mode\":\"async_reasoning\",\"steps\":" << tel.steps
               << ",\"eos\":" << (tel.eos ? "true" : "false")
               << ",\"ttfa_ms\":" << tel.ttfa_ms
               << ",\"ttft_thinker_ms\":" << tel.ttft_thinker_ms
               << ",\"total_wall_ms\":" << tel.total_wall_ms
               << ",\"gpu_ms\":" << tel.gpu_ms
               << ",\"thinker_tokens\":" << tel.thinker_tokens
               << ",\"writer_tokens\":" << tel.writer_tokens
               << ",\"tok_s\":" << tok_s
               << ",\"writer_tok_s\":" << w_tok_s
               << ",\"mode_checks\":" << tel.mode_checks
               << ",\"mode_yes\":" << tel.mode_yes
               << ",\"mode_no\":" << tel.mode_no
               << ",\"injections\":" << tel.injections
               << ",\"kv_rss_mb\":" << tel.kv_rss_mb
               << ",\"kv_overhead_mb\":" << tel.kv_overhead_mb
               << ",\"peak_rss_mb\":" << tel.peak_rss_mb
               << ",\"kv_bytes_copied\":" << tel.kv_bytes_copied
               << ",\"writer_text\":\"" << ar_json_escape(res.writer_text)
               << "\",\"thinker_text\":\"" << ar_json_escape(res.thinker_text) << "\"}";
            emit_json(os.str());
        }
        return res;
    }

private:
    static uint64_t hash_versions(const LogicalKVBlock* blks, const int* chain, uint32_t count) {
        uint64_t h = 14695981039346656037ULL;
        for (uint32_t i = 0u; i < count; ++i) {
            uint64_t v = (uint64_t(uint32_t(chain[i])) << 48) ^ blks[chain[i]].version;
            h ^= v;
            h *= 1099511628211ULL;
        }
        return h;
    }

    ArGdnSinglePlan build_gdn_plan(const std::vector<int>& chain, int target, bool accum_affine) const {
        ArGdnSinglePlan plan{};
        plan.s_out_slot    = blks_[target].gdn_slot;
        plan.target_blk_id = target;
        plan.accum_affine  = accum_affine;

        // conv_in_slot: last non-empty block in chain (including target if non-empty).
        plan.conv_in_slot = kArGdnSlotZero;
        for (int i = int(chain.size()) - 1; i >= 0; --i) {
            if (blks_[chain[i]].total_len > 0u) {
                plan.conv_in_slot = blks_[chain[i]].gdn_slot;
                break;
            }
        }

        const uint32_t m = uint32_t(chain.size()) - 1u;
        if (m == 0u) {
            plan.s_in_slot = (blks_[target].total_len > 0u) ? blks_[target].gdn_slot : kArGdnSlotZero;
            return plan;
        }
        const uint64_t pred_ver = hash_versions(blks_.data(), chain.data(), m);
        if (blks_[target].total_len > 0u && cached_pred_ver_[target] == pred_ver) {
            plan.s_in_slot = blks_[target].gdn_slot; // 0-matmul fast path!
            return plan;
        }
        uint32_t start_idx = 0u;
        plan.s_in_slot = kArGdnSlotZero;
        if (blks_[chain[0]].total_len > 0u &&
            (chain[0] == AR_BLK_PROMPT || chain[0] == AR_BLK_MODE_PROMPT)) {
            plan.s_in_slot = blks_[chain[0]].gdn_slot;
            start_idx = 1u;
        }
        // Shortcut: if chain starts with [Prompt, User, Thinker, ...] and Thinker's cached state is fresh,
        // jump straight to Thinker's end state (makes Writer compose 1 matmul in THINKER_AND_WRITER!).
        if (start_idx == 1u && m >= 3u && chain[0] == AR_BLK_PROMPT &&
            chain[1] == AR_BLK_USER && chain[2] == AR_BLK_THINKER &&
            blks_[AR_BLK_THINKER].total_len > 0u) {
            const int tu[2] = {AR_BLK_PROMPT, AR_BLK_USER};
            if (cached_pred_ver_[AR_BLK_THINKER] == hash_versions(blks_.data(), tu, 2u)) {
                plan.s_in_slot = kArGdnSlotThinker;
                start_idx = 3u;
            }
        }
        // Shortcut: if chain starts with [Prompt, User, ...] and User is non-empty (always follows Prompt).
        if (start_idx == 1u && m >= 2u && chain[0] == AR_BLK_PROMPT &&
            chain[1] == AR_BLK_USER && blks_[AR_BLK_USER].total_len > 0u) {
            const int p0[1] = {AR_BLK_PROMPT};
            if (cached_pred_ver_[AR_BLK_USER] == hash_versions(blks_.data(), p0, 1u)) {
                plan.s_in_slot = kArGdnSlotUser;
                start_idx = 2u;
            }
        }
        for (uint32_t i = start_idx; i <= m; ++i) {
            if (blks_[chain[i]].total_len > 0u) {
                plan.compose_blks[plan.num_compose++] = chain[i];
            }
        }
        return plan;
    }

    const float* prefill_block(const std::vector<uint32_t>& ids,
                               const std::vector<int>& chain,
                               int target, bool accum_affine, double& gpu_ms_acc,
                               bool want_logits = false) {
        ArGdnSinglePlan gplan = build_gdn_plan(chain, target, accum_affine);
        uint32_t vpos_base = 0u;
        for (int bid : chain) vpos_base += blks_[bid].total_len;
        const uint32_t w_phys = pool_.alloc_for_block(blks_[target], uint32_t(ids.size()));

        const LogicalKVBlock* ptrs[AR_BLK_COUNT];
        for (std::size_t i = 0; i < chain.size(); ++i) ptrs[i] = &blks_[chain[i]];
        VirtualKVViewDesc view{};
        VirtualKVPool::build_view(view, ptrs, uint32_t(chain.size()), vpos_base, w_phys);

        double ms = 0.0;
        const float* lp = ops_.forward_single(ids.data(), uint32_t(ids.size()),
                                              view, gplan, want_logits, cfg_.force_exact_lin, ms);
        gpu_ms_acc += ms;
        if (chain.size() > 1u) {
            cached_pred_ver_[target] = hash_versions(blks_.data(), chain.data(), uint32_t(chain.size() - 1u));
        }
        return lp;
    }

    const float* step_single_token(uint32_t tok_id, const std::vector<int>& chain,
                                   int target, bool accum_affine, double& gpu_ms_acc) {
        std::vector<uint32_t> one{tok_id};
        return prefill_block(one, chain, target, accum_affine, gpu_ms_acc, true);
    }

    std::pair<const float*, const float*> step_dual_tokens(uint32_t tok_t, uint32_t tok_w,
                                                           double& gpu_ms_acc) {
        const std::vector<int> chain_t{AR_BLK_PROMPT, AR_BLK_USER, AR_BLK_THINKER};
        const std::vector<int> chain_w{AR_BLK_PROMPT, AR_BLK_USER, AR_BLK_THINKER, AR_BLK_WRITER};
        ArGdnSinglePlan gplan_t = build_gdn_plan(chain_t, AR_BLK_THINKER, true);
        ArGdnSinglePlan gplan_w = build_gdn_plan(chain_w, AR_BLK_WRITER, true);
        gplan_t.lazy_affine = true; gplan_w.lazy_affine = true; gplan_w.skip_store = true;
        // B1 fix: build Writer view BEFORE allocating Thinker's new token so FullAttn & GDN match [P,U,T_old,W_old,w_in].
        const uint32_t vpos_t = blks_[AR_BLK_PROMPT].total_len + blks_[AR_BLK_USER].total_len + blks_[AR_BLK_THINKER].total_len;
        const uint32_t vpos_w = vpos_t + blks_[AR_BLK_WRITER].total_len;
        const uint32_t w_phys_w = pool_.alloc_for_block(blks_[AR_BLK_WRITER], 1u);
        const LogicalKVBlock* ptrs_w[4] = {&blks_[AR_BLK_PROMPT], &blks_[AR_BLK_USER], &blks_[AR_BLK_THINKER], &blks_[AR_BLK_WRITER]};
        VirtualKVViewDesc view_t{}, view_w{};
        VirtualKVPool::build_view(view_w, ptrs_w, 4u, vpos_w, w_phys_w);
        const uint32_t w_phys_t = pool_.alloc_for_block(blks_[AR_BLK_THINKER], 1u);
        const LogicalKVBlock* ptrs_t[3] = {&blks_[AR_BLK_PROMPT], &blks_[AR_BLK_USER], &blks_[AR_BLK_THINKER]};
        VirtualKVPool::build_view(view_t, ptrs_t, 3u, vpos_t, w_phys_t);

        double ms = 0.0;
        auto out = ops_.forward_dual(tok_t, tok_w, view_t, view_w, gplan_t, gplan_w, ms);
        gpu_ms_acc += ms;
        cached_pred_ver_[AR_BLK_THINKER] = hash_versions(blks_.data(), chain_t.data(), 2u);
        cached_pred_ver_[AR_BLK_WRITER]  = 0ULL;
        return out;
    }

    uint32_t step_single_argmax(uint32_t tok_id, const std::vector<int>& chain,
                                int target, bool accum_affine,
                                const std::vector<uint32_t>& forbidden, double& gpu_ms_acc,
                                bool lazy_affine = false) {
        if (!ops_.forward_single_argmax) {
            const float* lp = step_single_token(tok_id, chain, target, accum_affine, gpu_ms_acc);
            return ar_masked_argmax(lp, tok_.vocab_size, forbidden);
        }
        ArGdnSinglePlan gplan = build_gdn_plan(chain, target, accum_affine);
        gplan.lazy_affine = accum_affine && lazy_affine;
        uint32_t vpos_base = 0u;
        for (int bid : chain) vpos_base += blks_[bid].total_len;
        const uint32_t w_phys = pool_.alloc_for_block(blks_[target], 1u);
        const LogicalKVBlock* ptrs[AR_BLK_COUNT];
        for (std::size_t i = 0; i < chain.size(); ++i) ptrs[i] = &blks_[chain[i]];
        VirtualKVViewDesc view{};
        VirtualKVPool::build_view(view, ptrs, uint32_t(chain.size()), vpos_base, w_phys);
        double ms = 0.0;
        const uint32_t tid = ops_.forward_single_argmax(tok_id, view, gplan, forbidden, ms);
        gpu_ms_acc += ms;
        if (chain.size() > 1u)
            cached_pred_ver_[target] = hash_versions(blks_.data(), chain.data(), uint32_t(chain.size() - 1u));
        return tid;
    }

    std::pair<uint32_t, uint32_t> step_dual_argmax(uint32_t tok_t, uint32_t tok_w, double& gpu_ms_acc) {
        if (!ops_.forward_dual_argmax) {
            auto [lt, lw] = step_dual_tokens(tok_t, tok_w, gpu_ms_acc);
            return {ar_masked_argmax(lt, tok_.vocab_size, thinker_forbidden_),
                    ar_masked_argmax(lw, tok_.vocab_size, writer_forbidden_)};
        }
        const std::vector<int> chain_t{AR_BLK_PROMPT, AR_BLK_USER, AR_BLK_THINKER};
        const std::vector<int> chain_w{AR_BLK_PROMPT, AR_BLK_USER, AR_BLK_THINKER, AR_BLK_WRITER};
        ArGdnSinglePlan gplan_t = build_gdn_plan(chain_t, AR_BLK_THINKER, true);
        ArGdnSinglePlan gplan_w = build_gdn_plan(chain_w, AR_BLK_WRITER, true);
        gplan_t.lazy_affine = true; gplan_w.lazy_affine = true; gplan_w.skip_store = true;
        // B1 fix: build Writer view BEFORE allocating Thinker's new token so FullAttn & GDN match [P,U,T_old,W_old,w_in].
        const uint32_t vpos_t = blks_[AR_BLK_PROMPT].total_len + blks_[AR_BLK_USER].total_len + blks_[AR_BLK_THINKER].total_len;
        const uint32_t vpos_w = vpos_t + blks_[AR_BLK_WRITER].total_len;
        const uint32_t w_phys_w = pool_.alloc_for_block(blks_[AR_BLK_WRITER], 1u);
        const LogicalKVBlock* ptrs_w[4] = {&blks_[AR_BLK_PROMPT], &blks_[AR_BLK_USER], &blks_[AR_BLK_THINKER], &blks_[AR_BLK_WRITER]};
        VirtualKVViewDesc view_t{}, view_w{};
        VirtualKVPool::build_view(view_w, ptrs_w, 4u, vpos_w, w_phys_w);
        const uint32_t w_phys_t = pool_.alloc_for_block(blks_[AR_BLK_THINKER], 1u);
        const LogicalKVBlock* ptrs_t[3] = {&blks_[AR_BLK_PROMPT], &blks_[AR_BLK_USER], &blks_[AR_BLK_THINKER]};
        VirtualKVPool::build_view(view_t, ptrs_t, 3u, vpos_t, w_phys_t);
        double ms = 0.0;
        auto out = ops_.forward_dual_argmax(tok_t, tok_w, view_t, view_w, gplan_t, gplan_w,
                                            thinker_forbidden_, writer_forbidden_, ms);
        gpu_ms_acc += ms;
        cached_pred_ver_[AR_BLK_THINKER] = hash_versions(blks_.data(), chain_t.data(), 2u);
        cached_pred_ver_[AR_BLK_WRITER]  = 0ULL;
        return out;
    }

    bool check_mode_switch(float& yes_score_out, float& no_score_out, double& gpu_ms_acc) {
        blks_[AR_BLK_MODE_Q].clear_keep_scratch();
        cached_pred_ver_[AR_BLK_MODE_Q] = 0ULL;
        const std::vector<int> chain{AR_BLK_MODE_PROMPT, AR_BLK_USER, AR_BLK_THINKER, AR_BLK_WRITER, AR_BLK_MODE_Q};
        if (ops_.forward_mode_subset && !mode_sub_ids_.empty()) {
            // Note: forward_mode_subset fuses any pending T/W affine flushes into ModeChk's single CB.
            ArGdnSinglePlan gplan = build_gdn_plan(chain, AR_BLK_MODE_Q, false);
            uint32_t vpos_base = 0u;
            for (int bid : chain) vpos_base += blks_[bid].total_len;
            const uint32_t w_phys = pool_.alloc_for_block(blks_[AR_BLK_MODE_Q], uint32_t(mode_q_ids_.size()));
            const LogicalKVBlock* ptrs[AR_BLK_COUNT];
            for (std::size_t i = 0; i < chain.size(); ++i) ptrs[i] = &blks_[chain[i]];
            VirtualKVViewDesc view{};
            VirtualKVPool::build_view(view, ptrs, uint32_t(chain.size()), vpos_base, w_phys);
            double ms = 0.0;
            const float* sub_lp = ops_.forward_mode_subset(
                mode_q_ids_.data(), uint32_t(mode_q_ids_.size()), view, gplan, mode_sub_ids_, ms);
            gpu_ms_acc += ms;
            yes_score_out = ar_logsumexp(sub_lp, yes_sub_idx_);
            no_score_out  = ar_logsumexp(sub_lp, no_sub_idx_);
            return (yes_score_out > no_score_out + cfg_.switch_thresh);
        }
        if (ops_.flush_block_affine) {
            ops_.flush_block_affine(AR_BLK_THINKER, gpu_ms_acc);
            ops_.flush_block_affine(AR_BLK_WRITER, gpu_ms_acc);
        }
        const float* lp = prefill_block(mode_q_ids_, chain, AR_BLK_MODE_Q, false, gpu_ms_acc, true);
        yes_score_out = ar_logsumexp(lp, yes_ids_);
        no_score_out  = ar_logsumexp(lp, no_ids_);
        return (yes_score_out > no_score_out + cfg_.switch_thresh);
    }

    bool is_end_of_step(const std::vector<uint32_t>& seq) const {
        if (seq.size() < 2u) return false;
        eos_scratch_.clear();
        tok_.append_token_bytes(seq[seq.size() - 2u], eos_scratch_);
        tok_.append_token_bytes(seq[seq.size() - 1u], eos_scratch_);
        return eos_scratch_.size() >= 2u &&
               eos_scratch_[eos_scratch_.size() - 2u] == '\n' &&
               eos_scratch_[eos_scratch_.size() - 1u] == '\n';
    }

    bool is_eos(uint32_t tid) const {
        return tid == tok_.eos_id || (tok_.im_end_id != 0u && tid == tok_.im_end_id);
    }

    void init_token_sets() {
        auto add_unique = [](std::vector<uint32_t>& v, uint32_t id) {
            if (std::find(v.begin(), v.end(), id) == v.end()) v.push_back(id);
        };
        uint32_t id = 0u;
        has_eot_ = ar_single_token_id(tok_, "</think>", eot_id_);
        const std::vector<uint32_t> sys = tok_.find_system_tokens ? tok_.find_system_tokens() : std::vector<uint32_t>{};
        for (const char* s : {"</think>", "<|im_start|>", "<|endoftext|>"}) {
            if (ar_single_token_id(tok_, s, id)) add_unique(writer_forbidden_, id);
        }
        for (const char* s : {"<|im_start|>", "<|im_end|>", "<|endoftext|>"}) {
            if (ar_single_token_id(tok_, s, id)) add_unique(thinker_forbidden_, id);
        }
        for (uint32_t sid : sys) {
            add_unique(writer_forbidden_, sid);
            add_unique(thinker_forbidden_, sid);
        }
    }

    void resolve_yes_no_ids(const AsyncReasoningPrompting& pr) {
        yes_ids_.clear(); no_ids_.clear();
        auto cap = [](std::string s) {
            if (!s.empty() && s[0] >= 'a' && s[0] <= 'z') s[0] = char(s[0] - 'a' + 'A');
            return s;
        };
        auto add_variants = [&](const std::string& base, std::vector<uint32_t>& dst) {
            const std::string vars[4] = {base, " " + base, cap(base), " " + cap(base)};
            for (const auto& s : vars) {
                uint32_t id = 0u;
                if (ar_single_token_id(tok_, s, id) &&
                    std::find(dst.begin(), dst.end(), id) == dst.end()) {
                    dst.push_back(id);
                }
            }
        };
        add_variants(pr.yes_token, yes_ids_);
        add_variants(pr.no_token,  no_ids_);
        if (yes_ids_.empty() || no_ids_.empty()) {
            throw std::runtime_error("AsyncReasoning: failed to resolve single-token yes/no ids");
        }
        mode_sub_ids_.clear(); yes_sub_idx_.clear(); no_sub_idx_.clear();
        auto add_sub = [&](uint32_t id) -> uint32_t {
            for (uint32_t i = 0u; i < uint32_t(mode_sub_ids_.size()); ++i)
                if (mode_sub_ids_[i] == id) return i;
            mode_sub_ids_.push_back(id);
            return uint32_t(mode_sub_ids_.size() - 1u);
        };
        for (uint32_t id : yes_ids_) yes_sub_idx_.push_back(add_sub(id));
        for (uint32_t id : no_ids_)  no_sub_idx_.push_back(add_sub(id));
    }

    VirtualKVPool pool_;
    AsyncReasoningConfig cfg_;
    ArTokenizerOps tok_;
    ArForwardOps ops_;
    std::array<LogicalKVBlock, AR_BLK_COUNT> blks_{};
    std::array<uint64_t, AR_BLK_COUNT> cached_pred_ver_{};
    std::vector<uint32_t> thinker_forbidden_, writer_forbidden_;
    std::vector<uint32_t> yes_ids_, no_ids_, mode_q_ids_;
    std::vector<uint32_t> mode_sub_ids_, yes_sub_idx_, no_sub_idx_;
    mutable std::string eos_scratch_;
    uint32_t eot_id_ = 0u;
    bool has_eot_ = false;
};

} // namespace tme
