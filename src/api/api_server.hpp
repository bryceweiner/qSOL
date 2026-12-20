#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "qsol/billing_hook.hpp"
#include "runtime/runtime.hpp"
#include "store/store.hpp"

namespace qsol {

class LlmEngine;

struct ApiServerConfig {
    std::string rpc_listen = "127.0.0.1:18899";   // Typical production: 127.0.0.1:8899
    std::string ws_listen = "127.0.0.1:18900";    // Typical production: 127.0.0.1:8900
    std::string http_listen = "127.0.0.1:18090";  // HTTP / AI / SSE stream server
    std::vector<std::string> stream_paths = {"/stream", "/x402/stream"};
    std::string auth_token;
    std::string rpc_fallback;
    bool strict_offline = false;
    std::unordered_set<std::string> indexed_spl_token_owners;
    std::unordered_set<std::string> watched_programs;
};

struct WsConn {
    int fd = -1;
    std::mutex write_mu;
    std::atomic<bool> alive{true};
    std::atomic<int64_t> last_rx_ms{0};
};

struct WsSubscription {
    uint64_t id = 0;
    std::string kind; // "slotSubscribe" | "accountSubscribe" | "programSubscribe" | "logsSubscribe" | "signatureSubscribe"
    std::string filter_key;
    std::shared_ptr<WsConn> conn;
    std::atomic<bool> alive{true};
};

// Lightweight POSIX HTTP/1.1 + RFC 6455 WebSocket serving layer implementing:
// - Drop-in Solana JSON-RPC (:8899 / shadow :18899), incl. getTokenAccountsByOwner
// - Drop-in Solana PubSub WSS (:8900 / shadow :18900)
// - HTTP AI/Stream (:18090): /health, /status, /stream, /x402/stream, /v1/extract, /v1/chat/completions
// - Zero-overhead AccessGate (x402 v2 ready) + MeteringSink hooks on every request
class ApiServer {
public:
    ApiServer(ApiServerConfig cfg, Store& store, Runtime& runtime);
    ~ApiServer();

    ApiServer(const ApiServer&) = delete;
    ApiServer& operator=(const ApiServer&) = delete;

    void set_access_gate(std::shared_ptr<AccessGate> gate) { gate_ = std::move(gate); }
    void set_metering_sink(std::shared_ptr<MeteringSink> sink) { meter_ = std::move(sink); }
    void set_llm_engine(LlmEngine* llm) { llm_ = llm; }

    bool start(std::string* err_out = nullptr);
    void stop();

    uint16_t rpc_port() const { return rpc_port_; }
    uint16_t ws_port() const { return ws_port_; }
    uint16_t http_port() const { return http_port_; }

    // Direct dispatch helper (also used by unit tests without sockets).
    std::string handle_rpc_json(const std::string& body,
                                const std::vector<std::pair<std::string, std::string>>& headers,
                                const std::string& remote_addr,
                                int& http_status_out,
                                std::vector<std::pair<std::string, std::string>>& resp_headers_out);

    // Push verified events & live account deltas to matching PubSub WSS subscribers.
    void on_verified_event(const VerifiedEvent& ev);
    void on_account_update(const AccountRecord& acct);

    // Record upstream/verified recent blockhash with its exact lastValidBlockHeight.
    void record_blockhash(const std::string& blockhash, uint64_t last_valid_block_height, uint64_t slot);
    bool is_recent_blockhash(const std::string& blockhash, uint64_t current_block_height = 0) const;
    // Record upstream confirmed tip so getHealth / /health fail closed when lagging behind tip.
    void record_upstream_tip(uint64_t slot, uint64_t block_height);

    struct HealthStatus {
        bool healthy = true;
        bool severely_behind = false;
        uint64_t local_slot = 0;
        uint64_t upstream_slot = 0;
        uint64_t slots_behind = 0;
        int64_t sync_age_ms = -1;
        std::string reason;
    };
    HealthStatus check_health(uint64_t cur_slot) const;

private:
    int open_listener(const std::string& addr, uint16_t& out_port, std::string* err_out);
    void accept_loop(int listen_fd, int mode); // mode: 0=rpc, 1=ws, 2=http
    void handle_http_conn(int fd, int mode);
    void handle_ws_conn(int fd);
    void ws_ping_loop();
    bool send_ws_frame(WsConn& conn, uint8_t opcode, const std::string& payload);
    bool send_ws_text(WsSubscription& sub, const std::string& text);
    void prune_dead_ws_locked();
    std::string dispatch_rpc_single(const std::string& req_json, const std::string& subject_id,
                                    uint64_t& slot_span_out, std::string& prov_out,
                                    int* http_status_out = nullptr);
    std::string proxy_rpc_fallback(const std::string& req_json, std::string* err_out);
    bool is_locally_replayed(const AccountRecord& acct) const;
    void reconcile_rpc_account(const Pubkey& pk, const std::string& val_json, uint64_t slot, bool has_data_slice);
    std::optional<uint8_t> get_mint_decimals(const Pubkey& mint);
    void record_meter(const std::string& subject, const std::string& proto,
                      const std::string& endpoint, uint64_t bytes_out,
                      uint64_t slot_span, uint64_t llm_tokens, const std::string& prov);

    ApiServerConfig cfg_;
    Store& store_;
    Runtime& runtime_;
    LlmEngine* llm_ = nullptr;
    std::shared_ptr<AccessGate> gate_;
    std::shared_ptr<MeteringSink> meter_;

    int rpc_fd_ = -1;
    int ws_fd_ = -1;
    int http_fd_ = -1;
    uint16_t rpc_port_ = 0;
    uint16_t ws_port_ = 0;
    uint16_t http_port_ = 0;

    std::atomic<bool> running_{false};
    std::thread rpc_thread_;
    std::thread ws_thread_;
    std::thread http_thread_;
    std::thread ws_ping_thread_;

    std::atomic<uint64_t> next_sub_id_{1};
    std::atomic<uint64_t> last_notified_slot_{0};
    mutable std::mutex ws_mu_;
    std::vector<std::shared_ptr<WsConn>> ws_conns_;
    std::vector<std::shared_ptr<WsSubscription>> ws_subs_;
    std::mutex worker_mu_;
    std::condition_variable worker_cv_;
    size_t active_workers_ = 0;
    std::unordered_set<int> active_http_fds_;

    mutable std::mutex bh_mu_;
    std::string latest_bh_;
    uint64_t latest_bh_last_valid_ = 0;
    uint64_t latest_bh_slot_ = 0;
    std::deque<std::string> recent_bh_order_;
    std::unordered_map<std::string, uint64_t> recent_bh_expiry_;
    uint64_t upstream_slot_ = 0;
    uint64_t upstream_bh_ = 0;
    int64_t upstream_sync_ms_ = 0;
    std::atomic<uint64_t> last_seen_local_slot_{0};
    std::atomic<int64_t> last_local_advance_ms_{0};
};

} // namespace qsol
