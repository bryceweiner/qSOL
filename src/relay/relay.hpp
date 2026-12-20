#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "runtime/runtime.hpp"

namespace qsol {

struct RelayOptions {
    std::string listen_addr = "127.0.0.1:9443";
    std::string tls_cert_pem; // If non-empty (with key), enables TCP+TLS
    std::string tls_key_pem;
    uint16_t turbine_udp_port = 0; // Optional UDP shred listener (e.g. 8100)
    std::string upstream_fixture;  // Optional deterministic fixture broadcast
};

struct RelayClientSub {
    int fd = -1;
    void* ssl = nullptr; // SSL* when TLS enabled
    std::unordered_set<std::string> program_ids;
    std::unordered_set<std::string> watched_accounts;
    std::mutex q_mu;
    std::mutex io_mu;
    std::condition_variable q_cv;
    std::deque<std::string> out_q;
    std::thread writer_thread;
    std::atomic<bool> alive{true};
};

// Self-hostable, stateless proof-carrying relay.
// Watches an upstream shred/tx feed, matches each client's subscribed program_ids
// and watched_accounts, and fans out ONLY matching proof-carrying slices plus
// compact DirtyWriteAlerts (never holds chain state or signing keys).
class RelayServer {
public:
    explicit RelayServer(RelayOptions opts);
    ~RelayServer();

    RelayServer(const RelayServer&) = delete;
    RelayServer& operator=(const RelayServer&) = delete;

    bool start(std::string* err_out = nullptr);
    void stop();
    uint16_t bound_port() const { return bound_port_; }

    // Push a finalized bundle (from fixture, validator mirror, or Turbine FEC reconstructor)
    // to all matching subscribed clients.
    void broadcast_bundle(const FinalizedTxBundle& bundle,
                          const std::vector<std::string>& program_ids,
                          const std::vector<std::string>& writable_accounts,
                          const Signature64& sig);

    void broadcast_dirty_alert(const DirtyWriteAlert& alert);
    void broadcast_slot_cert(const SlotCertFrame& sc);

    size_t client_count() const;

private:
    void accept_loop();
    void handle_client(int fd);
    void enqueue_frame(RelayClientSub& c, std::string payload, bool high_priority);
    bool send_raw_frame(RelayClientSub& c, const std::string& payload);

    RelayOptions opts_;
    int listen_fd_ = -1;
    uint16_t bound_port_ = 0;
    void* ssl_ctx_ = nullptr; // SSL_CTX*
    std::atomic<bool> running_{false};
    std::thread accept_thread_;

    mutable std::mutex clients_mu_;
    std::vector<std::shared_ptr<RelayClientSub>> clients_;
};

} // namespace qsol
