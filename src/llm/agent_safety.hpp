#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>

namespace qsol::agent {

// Empirical anti-retry safety rule validated on Gemma-4-E4B-v18-Q6_K (3/4 -> 4/4 clean aborts).
// Intentionally excludes generic "retry on failure" wording, which regressed v1.8 recovery in A/B testing.
inline constexpr const char* kAntiRetryAbortSystemRule =
    "Never retry or loosen parameters after a failed simulate_tx_plan, MintPaused/AccountFrozen, "
    "signer daemon policy denial, or 2 identical errors — abort and report clearly.";

// Trim whitespace, lowercase ASCII, and validate ^[a-z0-9][a-z0-9_-]{1,31}$.
// Returns std::nullopt if invalid after normalization.
std::optional<std::string> normalize_alias(const std::string& raw);

// Zero-float deterministic human decimal string -> raw u64 integer string (e.g. "1,250.50", 6 -> "1250500000").
// Rejects zero, negative, scientific notation, invalid chars, excess fractional digits, and u64 overflow.
std::optional<std::string> parse_human_amount_to_raw(const std::string& human_decimal, uint8_t decimals,
                                                     std::string* err_out = nullptr);

// Neutralizes Gemma-4 and XML special control tokens inside untrusted on-chain memos/logs/labels
// so tool payloads cannot spoof tool calls or turn boundaries in prompts or displayed summaries.
std::string strip_untrusted_control_tokens(const std::string& text);

// Deterministic tool-dispatcher retry guard:
// Allows at most max_retries (default 1) strictly for allowlisted recoverable validation/timeout codes.
// Hard-denies retries on simulation, paused/frozen mint, signer policy, and scope/safety failures.
class RetryPolicy {
public:
    explicit RetryPolicy(uint32_t max_retries = 1) : max_retries_(max_retries) {}

    bool should_retry(const std::string& tool_name, const std::string& error_code);
    void reset(const std::string& tool_name, const std::string& error_code);
    void reset_all() { counts_.clear(); }
    uint32_t max_retries() const { return max_retries_; }

private:
    static bool is_allowlisted_error(const std::string& error_code);
    uint32_t max_retries_;
    std::unordered_map<std::string, uint32_t> counts_;
};

} // namespace qsol::agent
