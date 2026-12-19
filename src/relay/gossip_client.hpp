#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "qsol/types.hpp"

namespace qsol {

struct GossipPeerInfo {
    Pubkey pubkey{};
    std::string gossip_ip;
    uint16_t gossip_port = 0;
    std::string repair_ip;
    uint16_t repair_port = 0;
    std::string tvu_ip;
    uint16_t tvu_port = 0;
    uint16_t shred_version = 0;
    uint64_t wallclock = 0;
};

struct GossipStats {
    uint64_t packets_rx = 0;
    uint64_t pings_rx = 0;
    uint64_t pongs_tx = 0;
    uint64_t pulls_tx = 0;
    uint64_t pull_responses_rx = 0;
    uint64_t peers_discovered = 0;
};

using GossipPeerCallback = std::function<void(const GossipPeerInfo&)>;

// Lightweight standalone Agave 4.5.1 CRDS gossip leaf client (zero RocksDB, zero RPC needed).
// Speaks Protocol::{PullRequest, PullResponse, PushMessage, PingMessage, PongMessage}
// and CrdsData::ContactInfo v2 (wincode/bincode wire format) to advertise a TVU Turbine
// leaf socket and discover live serveRepair/TVU peers directly from mainnet entrypoints.
class GossipClient {
public:
    struct Options {
        std::string bind_ip = "0.0.0.0";
        uint16_t gossip_port = 8101;
        uint16_t tvu_port = 8100;
        std::string advertise_ip; // Optional public IP; defaults to 0.0.0.0 / LAN if unset
        uint16_t shred_version = 50093;
        std::vector<std::string> entrypoints; // e.g. "entrypoint.mainnet-beta.solana.com:8001"
    };

    explicit GossipClient(Options opts);
    ~GossipClient();

    GossipClient(const GossipClient&) = delete;
    GossipClient& operator=(const GossipClient&) = delete;

    bool start(GossipPeerCallback on_peer, std::string* err_out = nullptr);
    void stop();
    GossipStats stats() const;
    std::vector<GossipPeerInfo> peers() const;

private:
    bool init_identity_key(std::string* err_out);
    bool sign_ed25519(const uint8_t* msg, size_t len, Signature64& sig_out) const;
    std::vector<uint8_t> build_contact_info_value() const;
    std::vector<uint8_t> build_pull_request() const;
    void recv_loop();
    void pull_loop();
    void handle_ping(const uint8_t* data, size_t len, const std::string& ip, uint16_t port);
    void parse_crds_batch(const uint8_t* data, size_t len, size_t offset);
    static bool skip_or_parse_crds_data(const uint8_t* data, size_t len, size_t& pos,
                                        uint16_t expected_shred_ver,
                                        GossipPeerInfo* out_peer, bool* got_peer);

    Options opts_;
    int sock_fd_ = -1;
    std::atomic<bool> running_{false};
    std::thread recv_thread_;
    std::thread pull_thread_;
    GossipPeerCallback on_peer_;
    void* identity_pkey_ = nullptr; // EVP_PKEY*
    Pubkey my_pubkey_{};
    uint64_t outset_ms_ = 0;

    mutable std::mutex mu_;
    std::unordered_map<std::string, GossipPeerInfo> peers_;
    GossipStats stats_;
};

} // namespace qsol
