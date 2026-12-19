#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#include "qsol/types.hpp"

struct llama_model;
struct llama_context;
struct llama_vocab;

namespace qsol {

struct LlmConfig {
    bool enabled = false;
    std::string backend = "auto"; // "auto" | "metal" | "vulkan" | "rocm" | "cuda" | "cpu"
    bool hip_cpu_layer0_fallback = false;
    std::string model_path;
    uint32_t max_window_tokens = 4096; // bounds 6 full-attention layers
    bool persist_delta_state = true;
    std::string state_path = "./qsol-data/deltanet.state";
};

struct LlmResult {
    bool ok = false;
    std::string text;
    uint32_t tokens_generated = 0;
    std::string error;
};

// Native llama.cpp engine wrapping Qwen3.5-0.8B (18 Gated DeltaNet + 6 Gated Attention).
// - Hard verification gate: refuses any event with verified_consensus == false so spam
//   never decays the Gated DeltaNet recurrent state or burns GPU cycles.
// - Explicit C++ sequence/state ownership (never relies on llama-server slot reuse,
//   mitigating ROCm/HIP gfx1151 issue #29092).
class LlmEngine {
public:
    LlmEngine() = default;
    ~LlmEngine();

    LlmEngine(const LlmEngine&) = delete;
    LlmEngine& operator=(const LlmEngine&) = delete;

    bool load(const LlmConfig& cfg, std::string* err_out = nullptr);
    void unload();
    bool is_loaded() const;
    bool has_waiting_query() const { return query_waiters_.load() > 0; }
    std::string backend_name() const { return active_backend_; }

    // Hard consensus gate: rejects unverified events BEFORE tokenization or forward pass.
    // Returns true if accepted into recurrent stream state.
    bool ingest_verified_event(const VerifiedEvent& ev, std::string* err_out = nullptr);

    // Free-form completion with isolated request context cleanup (prevents state bleed).
    LlmResult complete(const std::string& prompt, uint32_t max_tokens = 256);

    // Grammar-constrained (GBNF) extraction returning guaranteed schema-valid output.
    LlmResult extract_structured(const std::string& prompt,
                                 const std::string& gbnf_grammar,
                                 uint32_t max_tokens = 256);

    // Snapshot/restore the 18-layer Gated DeltaNet recurrent state (+ context) bytes.
    std::vector<uint8_t> snapshot_state() const;
    bool restore_state(const std::vector<uint8_t>& state);
    bool save_state_to_disk() const;
    bool load_state_from_disk();

    uint64_t rejected_unverified_count() const { return rejected_unverified_; }
    uint64_t ingested_verified_count() const { return ingested_verified_; }

private:
    LlmResult generate_internal(const std::string& prompt,
                                const std::string& gbnf_grammar,
                                uint32_t max_tokens,
                                bool isolate_sequence);
    std::vector<int32_t> tokenize(const std::string& text, bool add_special) const;

    LlmConfig cfg_;
    std::string active_backend_ = "disabled";
    llama_model* model_ = nullptr;
    llama_context* ctx_ = nullptr;
    const llama_vocab* vocab_ = nullptr;
    mutable std::mutex mu_;
    std::atomic<uint32_t> query_waiters_{0};
    uint64_t rejected_unverified_ = 0;
    uint64_t ingested_verified_ = 0;
};

} // namespace qsol
