#include "core/config.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>

namespace qsol {

namespace {

std::string trim(std::string s) {
    auto not_ws = [](unsigned char c) { return !std::isspace(c); };
    s.erase(s.begin(), std::find_if(s.begin(), s.end(), not_ws));
    s.erase(std::find_if(s.rbegin(), s.rend(), not_ws).base(), s.end());
    return s;
}

std::string strip_comment(const std::string& line) {
    bool in_str = false;
    char quote = 0;
    for (size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
        if (in_str) {
            if (c == '\\' && i + 1 < line.size()) { ++i; continue; }
            if (c == quote) in_str = false;
        } else {
            if (c == '"' || c == '\'') { in_str = true; quote = c; }
            else if (c == '#') return line.substr(0, i);
        }
    }
    return line;
}

std::string unquote(std::string s) {
    s = trim(std::move(s));
    if (s.size() >= 2 && ((s.front() == '"' && s.back() == '"') || (s.front() == '\'' && s.back() == '\''))) {
        std::string inner = s.substr(1, s.size() - 2);
        std::string out;
        out.reserve(inner.size());
        for (size_t i = 0; i < inner.size(); ++i) {
            if (s.front() == '"' && inner[i] == '\\' && i + 1 < inner.size()) {
                char n = inner[++i];
                if (n == 'n') out.push_back('\n');
                else if (n == 't') out.push_back('\t');
                else out.push_back(n);
            } else {
                out.push_back(inner[i]);
            }
        }
        return out;
    }
    return s;
}

std::vector<std::string> parse_str_array(std::string val) {
    val = trim(std::move(val));
    std::vector<std::string> out;
    if (val.size() < 2 || val.front() != '[' || val.back() != ']') return out;
    std::string body = val.substr(1, val.size() - 2);
    std::string cur;
    bool in_str = false;
    char quote = 0;
    for (size_t i = 0; i < body.size(); ++i) {
        char c = body[i];
        if (in_str) {
            cur.push_back(c);
            if (c == '\\' && i + 1 < body.size()) { cur.push_back(body[++i]); continue; }
            if (c == quote) in_str = false;
        } else if (c == '"' || c == '\'') {
            in_str = true; quote = c; cur.push_back(c);
        } else if (c == ',') {
            std::string item = unquote(cur);
            if (!item.empty()) out.push_back(item);
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    std::string item = unquote(cur);
    if (!item.empty()) out.push_back(item);
    return out;
}

bool parse_bool(const std::string& v) {
    std::string s = trim(v);
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s == "true" || s == "1" || s == "yes";
}

} // namespace

std::optional<Config> parse_config_toml(const std::string& toml_text, std::string* err_out) {
    Config cfg;
    std::string section;
    std::istringstream iss(toml_text);
    std::string raw;
    int lineno = 0;

    while (std::getline(iss, raw)) {
        ++lineno;
        std::string line = trim(strip_comment(raw));
        if (line.empty()) continue;

        if (line.size() >= 4 && line.substr(0, 2) == "[[" && line.substr(line.size() - 2) == "]]") {
            section = trim(line.substr(2, line.size() - 4));
            if (section == "programs") cfg.programs.emplace_back();
            else if (section == "indexes.spl_token_owners") cfg.spl_token_owners.emplace_back();
            continue;
        }
        if (line.size() >= 2 && line.front() == '[' && line.back() == ']') {
            section = trim(line.substr(1, line.size() - 2));
            continue;
        }

        auto eq = line.find('=');
        if (eq == std::string::npos) {
            if (err_out) *err_out = "TOML parse error at line " + std::to_string(lineno) + ": missing '='";
            return std::nullopt;
        }
        std::string key = trim(line.substr(0, eq));
        std::string val = trim(line.substr(eq + 1));

        try {
            if (section == "network") {
                if (key == "source") cfg.source = unquote(val);
                else if (key == "fixture_path") cfg.fixture_path = unquote(val);
                else if (key == "relays") cfg.relays = parse_str_array(val);
                else if (key == "relay_tls_ca") cfg.relay_tls_ca = unquote(val);
                else if (key == "commitment") cfg.commitment = unquote(val);
                else if (key == "expected_genesis_hash") cfg.expected_genesis_hash = unquote(val);
                else if (key == "shred_version") cfg.shred_version = static_cast<uint16_t>(std::stoul(val));
                else if (key == "epoch_bls_path") cfg.epoch_bls_path = unquote(val);
                else if (key == "rpc_fallback") cfg.rpc_fallback = unquote(val);
                else if (key == "strict_offline") cfg.strict_offline = parse_bool(val);
            } else if (section == "storage") {
                if (key == "path") cfg.storage_path = unquote(val);
                else if (key == "require_mountpoint") cfg.require_mountpoint = parse_bool(val);
                else if (key == "hot_ring_slots") cfg.hot_ring_slots = static_cast<uint32_t>(std::stoul(val));
                else if (key == "max_disk_gb") cfg.max_disk_gb = std::stod(val);
                else if (key == "eviction") cfg.eviction = unquote(val);
                else if (key == "retain_history") cfg.retain_history = parse_bool(val);
            } else if (section == "server") {
                if (key == "rpc_listen") cfg.rpc_listen = unquote(val);
                else if (key == "ws_listen") cfg.ws_listen = unquote(val);
                else if (key == "http_listen") cfg.http_listen = unquote(val);
                else if (key == "stream_paths") cfg.stream_paths = parse_str_array(val);
                else if (key == "yellowstone_grpc_enabled") cfg.yellowstone_grpc_enabled = parse_bool(val);
                else if (key == "yellowstone_grpc_listen") cfg.yellowstone_grpc_listen = unquote(val);
                else if (key == "auth_token") cfg.auth_token = unquote(val);
            } else if (section == "billing") {
                if (key == "mode") cfg.billing_mode = unquote(val);
                else if (key == "network") cfg.billing_network = unquote(val);
                else if (key == "sidecar_endpoint") cfg.billing_sidecar_endpoint = unquote(val);
                else if (key == "metering_sink") cfg.billing_metering_sink = unquote(val);
            } else if (section == "indexes.spl_token_owners" && !cfg.spl_token_owners.empty()) {
                if (key == "owner") cfg.spl_token_owners.back().owner = unquote(val);
            } else if (section == "programs" && !cfg.programs.empty()) {
                auto& p = cfg.programs.back();
                if (key == "id") p.id = unquote(val);
                else if (key == "max_disk_gb") p.max_disk_gb = std::stod(val);
                else if (key == "idl") p.idl = unquote(val);
                else if (key == "external_accounts") p.external_accounts = parse_str_array(val);
                else if (key == "save") p.save = parse_str_array(val);
            } else if (section == "llm") {
                if (key == "enabled") cfg.llm_enabled = parse_bool(val);
                else if (key == "backend") cfg.llm_backend = unquote(val);
                else if (key == "hip_cpu_layer0_fallback") cfg.hip_cpu_layer0_fallback = parse_bool(val);
                else if (key == "quant") {
                    std::string q = unquote(val);
                    auto resolved = resolve_llm_quant_model_path(q);
                    if (!resolved) {
                        if (err_out) *err_out = "Unknown llm.quant '" + q + "' (expected q6, q8, or bf16)";
                        return std::nullopt;
                    }
                    cfg.llm_quant = q;
                    if (!cfg.llm_model_explicit) cfg.llm_model = *resolved;
                } else if (key == "model") {
                    cfg.llm_model = unquote(val);
                    cfg.llm_model_explicit = true;
                }
                else if (key == "max_window_tokens") cfg.llm_max_window_tokens = static_cast<uint32_t>(std::stoul(val));
                else if (key == "persist_delta_state") cfg.llm_persist_delta_state = parse_bool(val);
                else if (key == "state_path") cfg.llm_state_path = unquote(val);
            }
        } catch (const std::exception& ex) {
            if (err_out) *err_out = "TOML value error at line " + std::to_string(lineno) + ": " + ex.what();
            return std::nullopt;
        }
    }

    return cfg;
}

std::optional<std::string> resolve_llm_quant_model_path(const std::string& quant) {
    std::string q = trim(quant);
    std::transform(q.begin(), q.end(), q.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    if (q == "q6" || q == "q6_k") return "./models/gemma-4-E4B-qsol-v18-Q6_K.gguf";
    if (q == "q8" || q == "q8_0") return "./models/gemma-4-E4B-qsol-v18-Q8_0.gguf";
    if (q == "bf16") return "./models/gemma-4-E4B-qsol-v18-bf16.gguf";
    return std::nullopt;
}

uint64_t effective_max_disk_bytes(const Config& cfg) {
    constexpr double kBytesPerGiB = 1024.0 * 1024.0 * 1024.0;
    if (!std::isfinite(cfg.max_disk_gb) || cfg.max_disk_gb <= 0.0) return 0;
    const double global_d = cfg.max_disk_gb * kBytesPerGiB;
    const uint64_t global_bytes = (global_d >= static_cast<double>(std::numeric_limits<uint64_t>::max()))
        ? std::numeric_limits<uint64_t>::max()
        : static_cast<uint64_t>(global_d);
    if (cfg.programs.empty()) return global_bytes;

    double sum_d = 0.0;
    for (const auto& p : cfg.programs) {
        if (!std::isfinite(p.max_disk_gb) || p.max_disk_gb <= 0.0) return global_bytes;
        sum_d += p.max_disk_gb * kBytesPerGiB;
    }
    if (!std::isfinite(sum_d) || sum_d >= static_cast<double>(std::numeric_limits<uint64_t>::max())) {
        return global_bytes;
    }
    const uint64_t sum_bytes = static_cast<uint64_t>(sum_d);
    const uint64_t headroom = std::min<uint64_t>(1ULL << 30, sum_bytes / 10);
    const uint64_t prog_cap = (headroom > std::numeric_limits<uint64_t>::max() - sum_bytes)
        ? std::numeric_limits<uint64_t>::max()
        : (sum_bytes + headroom);
    return std::min(global_bytes, prog_cap);
}

std::optional<Config> load_config_toml(const std::string& path, std::string* err_out) {
    std::ifstream ifs(path);
    if (!ifs) {
        if (err_out) *err_out = "Cannot open config file: " + path;
        return std::nullopt;
    }
    std::stringstream ss;
    ss << ifs.rdbuf();
    return parse_config_toml(ss.str(), err_out);
}

bool parse_host_port(const std::string& addr, std::string& host, uint16_t& port) {
    auto pos = addr.rfind(':');
    if (pos == std::string::npos || pos + 1 >= addr.size()) return false;
    host = addr.substr(0, pos);
    if (host.size() >= 2 && host.front() == '[' && host.back() == ']') {
        host = host.substr(1, host.size() - 2);
    }
    try {
        int p = std::stoi(addr.substr(pos + 1));
        if (p < 0 || p > 65535) return false;
        port = static_cast<uint16_t>(p);
        return true;
    } catch (...) {
        return false;
    }
}

} // namespace qsol
