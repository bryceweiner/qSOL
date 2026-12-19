#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace qsol {

struct ProgramConfig {
    std::string id;
    double max_disk_gb = 15.0;
    std::string idl;
    std::vector<std::string> external_accounts;
    std::vector<std::string> save = {"accounts", "transactions", "decoded_instructions", "logs", "certs"};
};

struct SplTokenOwnerIndex {
    std::string owner;
};

struct Config {
    // [network]
    std::string source = "fixture"; // "fixture" | "relay" | "direct-turbine"
    std::string fixture_path = "./fixtures/mainnet_sample.json";
    std::vector<std::string> relays = {"tls://127.0.0.1:9443"};
    std::string relay_tls_ca;
    std::string commitment = "alpenglow-finalized";
    std::string expected_genesis_hash = "5eykt4UsFv8P8NJdTREpY1vzqKqZKvdpKuc147dw2N9d";
    uint16_t shred_version = 50093;
    std::string epoch_bls_path;
    std::string rpc_fallback;
    bool strict_offline = false;

    // [storage]
    std::string storage_path = "./qsol-data";
    bool require_mountpoint = false;
    uint32_t hot_ring_slots = 4096;
    double max_disk_gb = 20.0;
    std::string eviction = "oldest-slot";

    // [server]
    std::string rpc_listen = "127.0.0.1:18899";
    std::string ws_listen = "127.0.0.1:18900";
    std::string http_listen = "127.0.0.1:18090";
    std::vector<std::string> stream_paths = {"/stream", "/x402/stream"};
    bool yellowstone_grpc_enabled = false;
    std::string yellowstone_grpc_listen = "127.0.0.1:10000";
    std::string auth_token;

    // [billing] (Phase 6 seam — disabled today)
    std::string billing_mode = "none";
    std::string billing_network;
    std::string billing_sidecar_endpoint;
    std::string billing_metering_sink;

    // [[indexes.spl_token_owners]]
    std::vector<SplTokenOwnerIndex> spl_token_owners;

    // [[programs]]
    std::vector<ProgramConfig> programs;

    // [llm]
    bool llm_enabled = false;
    std::string llm_backend = "auto";
    bool hip_cpu_layer0_fallback = false;
    std::string llm_model = "./models/Qwen3.5-0.8B-IQ4_XS.gguf";
    uint32_t llm_max_window_tokens = 4096;
    bool llm_persist_delta_state = true;
    std::string llm_state_path = "./qsol-data/deltanet.state";
};

std::optional<Config> load_config_toml(const std::string& path, std::string* err_out = nullptr);
std::optional<Config> parse_config_toml(const std::string& toml_text, std::string* err_out = nullptr);
bool parse_host_port(const std::string& addr, std::string& host, uint16_t& port);

} // namespace qsol
