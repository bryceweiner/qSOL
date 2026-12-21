#include "llm/agent_safety.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <limits>
#include <unordered_set>

namespace qsol::agent {

namespace {

std::string trim_copy(const std::string& in) {
    size_t a = 0;
    while (a < in.size() && std::isspace(static_cast<unsigned char>(in[a]))) ++a;
    size_t b = in.size();
    while (b > a && std::isspace(static_cast<unsigned char>(in[b - 1]))) --b;
    return in.substr(a, b - a);
}

std::string lower_ascii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

} // namespace

std::optional<std::string> normalize_alias(const std::string& raw) {
    std::string s = lower_ascii(trim_copy(raw));
    if (s.size() < 2 || s.size() > 32) return std::nullopt;
    auto is_alnum_lc = [](unsigned char c) {
        return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
    };
    if (!is_alnum_lc(static_cast<unsigned char>(s[0]))) return std::nullopt;
    for (unsigned char c : s) {
        if (!is_alnum_lc(c) && c != '_' && c != '-') return std::nullopt;
    }
    return s;
}

std::optional<std::string> parse_human_amount_to_raw(const std::string& human_decimal, uint8_t decimals,
                                                     std::string* err_out) {
    auto fail = [&](const std::string& msg) -> std::optional<std::string> {
        if (err_out) *err_out = msg;
        return std::nullopt;
    };

    if (decimals > 18) return fail("decimals exceeds safe bound (18)");
    std::string trimmed = trim_copy(human_decimal);
    if (trimmed.empty()) return fail("empty amount");
    if (trimmed[0] == '-') return fail("amount must be strictly positive");
    if (trimmed[0] == '+') trimmed.erase(trimmed.begin());
    if (trimmed.empty()) return fail("empty amount");

    size_t dot = trimmed.find('.');
    if (dot != std::string::npos && trimmed.find('.', dot + 1) != std::string::npos) {
        return fail("multiple decimal points in amount");
    }
    std::string raw_int = (dot == std::string::npos) ? trimmed : trimmed.substr(0, dot);
    std::string frac_part = (dot == std::string::npos) ? "" : trimmed.substr(dot + 1);
    if (raw_int.empty() && frac_part.empty()) return fail("invalid amount");
    if (frac_part.find(',') != std::string::npos) return fail("comma not allowed in fractional part");

    std::string int_part;
    if (raw_int.find(',') != std::string::npos) {
        // Strict US thousands grouping: ^[0-9]{1,3}(,[0-9]{3})+$
        size_t pos = 0;
        size_t group_idx = 0;
        while (pos <= raw_int.size()) {
            size_t comma = raw_int.find(',', pos);
            std::string grp = (comma == std::string::npos) ? raw_int.substr(pos) : raw_int.substr(pos, comma - pos);
            if (grp.empty()) return fail("malformed comma grouping in amount");
            if (group_idx == 0 ? (grp.size() > 3) : (grp.size() != 3)) {
                return fail("malformed comma grouping in amount");
            }
            for (char c : grp) {
                if (!std::isdigit(static_cast<unsigned char>(c))) return fail("invalid character in integer part");
            }
            int_part += grp;
            if (comma == std::string::npos) break;
            pos = comma + 1;
            ++group_idx;
        }
    } else {
        int_part = raw_int;
    }
    if (int_part.empty()) int_part = "0";

    for (char c : int_part) {
        if (!std::isdigit(static_cast<unsigned char>(c))) return fail("invalid character in integer part");
    }
    for (char c : frac_part) {
        if (!std::isdigit(static_cast<unsigned char>(c))) return fail("invalid character in fractional part");
    }

    // Trim trailing fractional zeros so "1.5000000000" at 6 decimals is rejected only if non-zero precision lost.
    while (!frac_part.empty() && frac_part.back() == '0') frac_part.pop_back();
    if (frac_part.size() > decimals) {
        return fail("too many fractional digits for token decimals");
    }
    frac_part.append(decimals - frac_part.size(), '0');

    std::string combined = int_part + frac_part;
    size_t nz = combined.find_first_not_of('0');
    if (nz == std::string::npos) return fail("amount must be strictly greater than zero");
    combined.erase(0, nz);

    unsigned __int128 acc = 0;
    const unsigned __int128 max_u64 = std::numeric_limits<uint64_t>::max();
    for (char c : combined) {
        acc = acc * 10 + static_cast<unsigned __int128>(c - '0');
        if (acc > max_u64) return fail("amount overflows uint64");
    }
    if (acc == 0) return fail("amount must be strictly greater than zero");
    return std::to_string(static_cast<uint64_t>(acc));
}

std::string strip_untrusted_control_tokens(const std::string& text) {
    static constexpr std::array<const char*, 16> kTokens = {
        "<|tool_call>", "<tool_call|>",
        "<|tool_response>", "<tool_response|>",
        "<|turn>", "<turn|>",
        "<|channel>", "<channel|>",
        "<|\"|>",
        "<|im_start|>", "<|im_end|>",
        "<|think|>",
        "<tool_call>", "</tool_call>",
        "<tool_response>", "</tool_response>",
    };
    std::string out = text;
    for (const char* tok : kTokens) {
        const std::string needle(tok);
        size_t pos = 0;
        while ((pos = out.find(needle, pos)) != std::string::npos) {
            out.replace(pos, needle.size(), "[redacted-tag]");
            pos += 14;
        }
    }
    return out;
}

bool RetryPolicy::is_allowlisted_error(const std::string& error_code) {
    static const std::unordered_set<std::string> kAllow = {
        "schema_validation_error",
        "invalid_pubkey",
        "invalid_amount_format",
        "missing_required_for_action",
        "rpc_timeout",
    };
    return kAllow.count(lower_ascii(trim_copy(error_code))) > 0;
}

bool RetryPolicy::should_retry(const std::string& tool_name, const std::string& error_code) {
    if (!is_allowlisted_error(error_code)) return false;
    std::string key = tool_name + "::" + lower_ascii(trim_copy(error_code));
    uint32_t& count = counts_[key];
    if (count >= max_retries_) return false;
    count++;
    return true;
}

void RetryPolicy::reset(const std::string& tool_name, const std::string& error_code) {
    counts_.erase(tool_name + "::" + lower_ascii(trim_copy(error_code)));
}

} // namespace qsol::agent
