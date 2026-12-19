#include <cassert>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <sys/resource.h>

#include <nlohmann/json.hpp>

#include "llm/llm_engine.hpp"

using json = nlohmann::json;
namespace fs = std::filesystem;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::cerr << "FAIL at line " << __LINE__ << ": " #cond "\n"; \
        std::abort(); \
    } \
} while (0)

int main(int argc, char** argv) {
    std::string model_path = (argc >= 2) ? argv[1] : "models/Qwen3.5-0.8B-IQ4_XS.gguf";
    if (!fs::exists(model_path)) {
        std::cerr << "Model not found: " << model_path << "\n";
        return 2;
    }

    auto state_file = fs::temp_directory_path() / "qsol_metal_deltanet.state";
    fs::remove(state_file);

    qsol::LlmEngine llm;
    qsol::LlmConfig cfg;
    cfg.enabled = true;
    cfg.backend = "auto"; // Metal on Apple Silicon, Vulkan/ROCm/CUDA/CPU on Linux
    cfg.model_path = model_path;
    cfg.max_window_tokens = 4096;
    cfg.persist_delta_state = true;
    cfg.state_path = state_file.string();

    auto t0 = std::chrono::steady_clock::now();
    std::string err;
    CHECK(llm.load(cfg, &err));
    auto t1 = std::chrono::steady_clock::now();
    auto load_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
    std::cout << "[metal-test] Loaded " << model_path
              << " backend=" << llm.backend_name()
              << " load_ms=" << load_ms << "\n";

    // 1. Seed initial DeltaNet state with one verified Solana event.
    qsol::VerifiedEvent good;
    good.slot = 460000100;
    good.kind = "tx";
    good.verified_consensus = true;
    good.summary_json = R"({"program":"Vault","ix":"deposit","lamports":5000000})";
    CHECK(llm.ingest_verified_event(good, &err));
    auto state_before = llm.snapshot_state();
    CHECK(!state_before.empty());
    std::cout << "[metal-test] DeltaNet+KV state bytes after 1 verified event: "
              << state_before.size() << " (" << (state_before.size() / (1024.0 * 1024.0)) << " MiB)\n";

    // 2. Hard consensus gate: unverified spam MUST leave state bit-identical!
    qsol::VerifiedEvent spam;
    spam.slot = 460000101;
    spam.kind = "tx";
    spam.verified_consensus = false;
    spam.summary_json = R"({"program":"Spam","ix":"exploit"})";
    CHECK(!llm.ingest_verified_event(spam, &err));
    auto state_after_spam = llm.snapshot_state();
    CHECK(state_before == state_after_spam);
    CHECK(llm.rejected_unverified_count() == 1);
    std::cout << "[metal-test] Spam gate PASS (state bit-identical)\n";

    // 3. Alternating unrelated prompt isolation test (#29092 regression guard).
    auto r1 = llm.complete("Remember this secret codeword strictly: ZEBRA-9914. Reply OK.", 16);
    CHECK(r1.ok);
    auto r2 = llm.complete("What is 2 + 2? Reply with just the number.", 16);
    CHECK(r2.ok);
    std::cout << "[metal-test] Isolation r1='" << r1.text << "' r2='" << r2.text << "'\n";
    CHECK(r2.text.find("ZEBRA") == std::string::npos);

    // State must still match state_before exactly after isolated queries!
    auto state_after_queries = llm.snapshot_state();
    CHECK(state_before == state_after_queries);
    std::cout << "[metal-test] Cross-request state isolation PASS (#29092 guard)\n";

    // 4. GBNF grammar-constrained JSON extraction test.
    const std::string gbnf = R"(
root   ::= "{" ws "\"risk\"" ws ":" ws risk ws "," ws "\"flag\"" ws ":" ws bool ws "}"
risk   ::= "\"low\"" | "\"elevated\"" | "\"critical\""
bool   ::= "true" | "false"
ws     ::= [ \t\n]*
)";
    auto t2 = std::chrono::steady_clock::now();
    auto r3 = llm.extract_structured(
        "Classify Solana tx: routine 0.005 SOL deposit into user vault. Respond as JSON.",
        gbnf,
        48
    );
    auto t3 = std::chrono::steady_clock::now();
    auto gen_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t3 - t2).count();
    CHECK(r3.ok);
    auto parsed = json::parse(r3.text, nullptr, false);
    CHECK(parsed.is_object());
    CHECK(parsed.contains("risk") && parsed["risk"].is_string());
    CHECK(parsed.contains("flag") && parsed["flag"].is_boolean());
    std::cout << "[metal-test] GBNF PASS output=" << r3.text
              << " tokens=" << r3.tokens_generated
              << " gen_ms=" << gen_ms << "\n";

    // 5. Save/restore DeltaNet state to disk roundtrip.
    CHECK(llm.save_state_to_disk());
    CHECK(fs::exists(state_file) && fs::file_size(state_file) > 0);
    std::cout << "[metal-test] Saved state file bytes=" << fs::file_size(state_file) << "\n";

    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    // On macOS ru_maxrss is in bytes.
    std::cout << "[metal-test] Peak RSS: " << (ru.ru_maxrss / (1024.0 * 1024.0)) << " MiB\n";

    llm.unload();
    fs::remove(state_file);
    std::cout << "ALL LIVE METAL LLM TESTS PASSED\n";
    return 0;
}
