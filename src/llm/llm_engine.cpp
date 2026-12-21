#include "llm/llm_engine.hpp"
#include "llm/agent_safety.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <vector>

#include "core/log.hpp"

#ifdef QSOL_HAS_LLAMA
#include <llama.h>
#endif

namespace qsol {

namespace {
std::string detect_compiled_backend() {
#if defined(QSOL_BACKEND_METAL)
    return "metal";
#elif defined(QSOL_BACKEND_VULKAN)
    return "vulkan";
#elif defined(QSOL_BACKEND_ROCM)
    return "rocm";
#elif defined(QSOL_BACKEND_CUDA)
    return "cuda";
#else
    return "cpu";
#endif
}
} // namespace

LlmEngine::~LlmEngine() {
    unload();
}

bool LlmEngine::is_loaded() const {
    std::lock_guard<std::mutex> lk(mu_);
    return model_ != nullptr && ctx_ != nullptr;
}

bool LlmEngine::load(const LlmConfig& cfg, std::string* err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    cfg_ = cfg;
    if (!cfg.enabled) {
        active_backend_ = "disabled";
        return true;
    }

#ifndef QSOL_HAS_LLAMA
    if (err_out) *err_out = "Built without llama.cpp support (QSOL_ENABLE_LLM=OFF)";
    return false;
#else
    if (cfg.model_path.empty()) {
        if (err_out) *err_out = "llm.model path is empty";
        return false;
    }

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    active_backend_ = (cfg.backend == "auto") ? detect_compiled_backend() : cfg.backend;

    if (active_backend_ == "cpu") {
        mparams.n_gpu_layers = 0;
    } else if (cfg.hip_cpu_layer0_fallback && active_backend_ == "rocm") {
        // Emergency mitigation for ROCm HIP edge cases: keep initial layer off GPU (41/42 on GPU).
        mparams.n_gpu_layers = 41;
        log::warn("llm", "ROCm hip_cpu_layer0_fallback enabled (n_gpu_layers=41)");
    } else {
        mparams.n_gpu_layers = 99;
    }

    model_ = llama_model_load_from_file(cfg.model_path.c_str(), mparams);
    if (!model_) {
        if (err_out) *err_out = "Failed loading GGUF model: " + cfg.model_path;
        return false;
    }
    vocab_ = llama_model_get_vocab(model_);

    llama_context_params cparams = llama_context_default_params();
    // Default 16384 fits Gemma-4-E4B 65-tool prompts (~8.5K tokens) + multi-turn history + 1K+ outputs.
    cparams.n_ctx = cfg.max_window_tokens > 0 ? cfg.max_window_tokens : 16384;
    cparams.n_batch = 512;
    cparams.n_seq_max = 1; // Single explicit sequence — no shared llama-server slot reuse.

    ctx_ = llama_init_from_model(model_, cparams);
    if (!ctx_) {
        llama_model_free(model_);
        model_ = nullptr;
        vocab_ = nullptr;
        if (err_out) *err_out = "llama_init_from_model failed";
        return false;
    }

    if (cfg.persist_delta_state && !cfg.state_path.empty()) {
        std::ifstream test(cfg.state_path, std::ios::binary);
        if (test.good()) {
            test.close();
            size_t n_tokens = 0;
            if (llama_state_seq_load_file(ctx_, cfg.state_path.c_str(), 0, nullptr, 0, &n_tokens) > 0) {
                log::info("llm", "Restored LLM KV state from " + cfg.state_path);
            }
        }
    }

    log::info("llm", "Loaded LLM model=" + cfg.model_path +
                     " backend=" + active_backend_ +
                     " n_ctx=" + std::to_string(cparams.n_ctx));
    return true;
#endif
}

void LlmEngine::unload() {
    std::lock_guard<std::mutex> lk(mu_);
#ifdef QSOL_HAS_LLAMA
    if (ctx_) {
        if (cfg_.persist_delta_state && !cfg_.state_path.empty()) {
            llama_state_seq_save_file(ctx_, cfg_.state_path.c_str(), 0, nullptr, 0);
        }
        llama_free(ctx_);
        ctx_ = nullptr;
    }
    if (model_) {
        llama_model_free(model_);
        model_ = nullptr;
    }
    vocab_ = nullptr;
#endif
}

std::vector<int32_t> LlmEngine::tokenize(const std::string& text, bool add_special) const {
#ifndef QSOL_HAS_LLAMA
    (void)text; (void)add_special;
    return {};
#else
    if (!vocab_ || text.empty()) return {};
    int32_t n = -llama_tokenize(vocab_, text.c_str(), static_cast<int32_t>(text.size()),
                                nullptr, 0, add_special, true);
    if (n <= 0) return {};
    std::vector<int32_t> toks(static_cast<size_t>(n));
    int32_t got = llama_tokenize(vocab_, text.c_str(), static_cast<int32_t>(text.size()),
                                 toks.data(), n, add_special, true);
    if (got < 0) return {};
    toks.resize(static_cast<size_t>(got));
    return toks;
#endif
}

bool LlmEngine::ingest_verified_event(const VerifiedEvent& ev, std::string* err_out) {
    // HARD CONSENSUS GATE: reject before acquiring llama context or tokenizing.
    // Prevents spam/unverified packets from decaying Gated DeltaNet recurrent state.
    if (!ev.verified_consensus) {
        rejected_unverified_++;
        if (err_out) *err_out = "rejected unverified event before LLM forward pass";
        return false;
    }

    std::lock_guard<std::mutex> lk(mu_);
#ifndef QSOL_HAS_LLAMA
    ingested_verified_++;
    (void)err_out;
    return true;
#else
    if (!ctx_ || !vocab_) {
        if (err_out) *err_out = "LLM context not loaded";
        return false;
    }
    std::string line = "[slot=" + std::to_string(ev.slot) + " kind=" + ev.kind + "] " +
                       agent::strip_untrusted_control_tokens(ev.summary_json) + "\n";
    auto toks = tokenize(line, false);
    if (toks.empty()) {
        ingested_verified_++;
        return true;
    }
    constexpr size_t kMaxChunk = 512;
    if (toks.size() > kMaxChunk) toks.resize(kMaxChunk);

    llama_memory_t mem = llama_get_memory(ctx_);
    llama_pos pos_max = llama_memory_seq_pos_max(mem, 0);
    llama_pos needed = static_cast<llama_pos>(toks.size()) + 16;
    if (pos_max >= 0 && pos_max + needed >= static_cast<llama_pos>(cfg_.max_window_tokens)) {
        // Keep streaming continuously without hitting n_ctx=4096 KV exhaustion.
        if (llama_memory_can_shift(mem)) {
            llama_pos drop = static_cast<llama_pos>(cfg_.max_window_tokens / 2);
            if (llama_memory_seq_rm(mem, 0, 0, drop)) {
                llama_memory_seq_add(mem, 0, drop, -1, -drop);
            } else {
                llama_memory_clear(mem, true);
            }
        } else {
            // Hybrid Gated DeltaNet + Attention: clear window cleanly when full.
            llama_memory_clear(mem, true);
        }
    }

    llama_batch batch = llama_batch_get_one(toks.data(), static_cast<int32_t>(toks.size()));
    if (llama_decode(ctx_, batch) != 0) {
        if (err_out) *err_out = "llama_decode failed during event ingestion";
        return false;
    }
    ingested_verified_++;
    return true;
#endif
}

LlmResult LlmEngine::generate_internal(
    const std::string& prompt,
    const std::string& gbnf_grammar,
    uint32_t max_tokens,
    bool isolate_sequence
) {
    struct WaiterGuard {
        std::atomic<uint32_t>& c;
        explicit WaiterGuard(std::atomic<uint32_t>& ref) : c(ref) { c.fetch_add(1); }
        ~WaiterGuard() { c.fetch_sub(1); }
    } wg{query_waiters_};
    std::lock_guard<std::mutex> lk(mu_);
#ifndef QSOL_HAS_LLAMA
    (void)prompt; (void)gbnf_grammar; (void)max_tokens; (void)isolate_sequence;
    return {false, {}, 0, "Built without llama.cpp support"};
#else
    if (!ctx_ || !vocab_) {
        return {false, {}, 0, "LLM not loaded"};
    }

    // Snapshot rolling DeltaNet state if this is a one-shot query so unrelated requests
    // cannot bleed recurrent state into each other (#29092 guard).
    std::vector<uint8_t> saved;
    if (isolate_sequence) {
        size_t sz = llama_state_seq_get_size(ctx_, 0);
        if (sz > 0) {
            saved.resize(sz);
            size_t got = llama_state_seq_get_data(ctx_, saved.data(), saved.size(), 0);
            saved.resize(got);
        }
        llama_memory_clear(llama_get_memory(ctx_), true);
    }

    auto toks = tokenize(prompt, true);
    if (toks.empty()) {
        if (isolate_sequence && !saved.empty()) {
            llama_state_seq_set_data(ctx_, saved.data(), saved.size(), 0);
        }
        return {false, {}, 0, "empty prompt tokens"};
    }

    const uint32_t n_ctx = cfg_.max_window_tokens > 0 ? cfg_.max_window_tokens : 16384;
    if (toks.size() + 16 >= n_ctx) {
        if (isolate_sequence && !saved.empty()) {
            llama_state_seq_set_data(ctx_, saved.data(), saved.size(), 0);
        }
        return {false, {}, 0, "prompt exceeds n_ctx"};
    }
    // Chunk prefill to stay within cparams.n_batch (512) for 8.5K+ Gemma-4 tool-schema prompts.
    constexpr size_t kPrefillChunk = 512;
    for (size_t off = 0; off < toks.size(); off += kPrefillChunk) {
        size_t chunk_len = std::min(kPrefillChunk, toks.size() - off);
        llama_batch batch = llama_batch_get_one(toks.data() + off, static_cast<int32_t>(chunk_len));
        if (llama_decode(ctx_, batch) != 0) {
            if (isolate_sequence && !saved.empty()) {
                llama_state_seq_set_data(ctx_, saved.data(), saved.size(), 0);
            }
            return {false, {}, 0, "prefill llama_decode failed"};
        }
    }

    llama_sampler* smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (!gbnf_grammar.empty()) {
        llama_sampler_chain_add(smpl, llama_sampler_init_grammar(vocab_, gbnf_grammar.c_str(), "root"));
    }
    llama_sampler_chain_add(smpl, llama_sampler_init_greedy());

    std::string out_text;
    uint32_t generated = 0;
    for (uint32_t i = 0; i < max_tokens; ++i) {
        llama_token tok = llama_sampler_sample(smpl, ctx_, -1);
        if (llama_vocab_is_eog(vocab_, tok)) break;
        char piece[256];
        int plen = llama_token_to_piece(vocab_, tok, piece, sizeof(piece), 0, true);
        if (plen > 0) out_text.append(piece, static_cast<size_t>(plen));
        ++generated;
        // Gemma-4 native tool calls end with token <|tool_response> (USER_DEFINED, not EOG in GGUF).
        static constexpr std::string_view kToolRespStop = "<|tool_response>";
        if (out_text.size() >= kToolRespStop.size() &&
            out_text.compare(out_text.size() - kToolRespStop.size(), kToolRespStop.size(), kToolRespStop) == 0) {
            break;
        }
        llama_batch next = llama_batch_get_one(&tok, 1);
        if (llama_decode(ctx_, next) != 0) break;
    }
    llama_sampler_free(smpl);

    if (isolate_sequence) {
        llama_memory_clear(llama_get_memory(ctx_), true);
        if (!saved.empty()) {
            llama_state_seq_set_data(ctx_, saved.data(), saved.size(), 0);
        }
    }
    return {true, std::move(out_text), generated, {}};
#endif
}

LlmResult LlmEngine::complete(const std::string& prompt, uint32_t max_tokens) {
    return generate_internal(prompt, "", max_tokens, true);
}

LlmResult LlmEngine::extract_structured(const std::string& prompt,
                                        const std::string& gbnf_grammar,
                                        uint32_t max_tokens) {
    return generate_internal(prompt, gbnf_grammar, max_tokens, true);
}

std::vector<uint8_t> LlmEngine::snapshot_state() const {
    std::lock_guard<std::mutex> lk(mu_);
#ifndef QSOL_HAS_LLAMA
    return {};
#else
    if (!ctx_) return {};
    size_t sz = llama_state_seq_get_size(ctx_, 0);
    if (sz == 0) return {};
    std::vector<uint8_t> buf(sz);
    size_t got = llama_state_seq_get_data(ctx_, buf.data(), buf.size(), 0);
    buf.resize(got);
    return buf;
#endif
}

bool LlmEngine::restore_state(const std::vector<uint8_t>& state) {
    std::lock_guard<std::mutex> lk(mu_);
#ifndef QSOL_HAS_LLAMA
    (void)state;
    return false;
#else
    if (!ctx_ || state.empty()) return false;
    return llama_state_seq_set_data(ctx_, state.data(), state.size(), 0) > 0;
#endif
}

bool LlmEngine::save_state_to_disk() const {
    std::lock_guard<std::mutex> lk(mu_);
#ifndef QSOL_HAS_LLAMA
    return false;
#else
    if (!ctx_ || cfg_.state_path.empty()) return false;
    return llama_state_seq_save_file(ctx_, cfg_.state_path.c_str(), 0, nullptr, 0) > 0;
#endif
}

bool LlmEngine::load_state_from_disk() {
    std::lock_guard<std::mutex> lk(mu_);
#ifndef QSOL_HAS_LLAMA
    return false;
#else
    if (!ctx_ || cfg_.state_path.empty()) return false;
    size_t n_tokens = 0;
    return llama_state_seq_load_file(ctx_, cfg_.state_path.c_str(), 0, nullptr, 0, &n_tokens) > 0;
#endif
}

} // namespace qsol
