#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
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
};

struct WsSubscription {
    uint64_t id = 0;
    std::string kind; // "slotSubscribe" | "accountSubscribe" | "programSubscribe" | "logsSubscribe" | "signatureSubscribe"
    std::string filter_key;
    int fd = -1;
    std::mutex write_mu;
    bool alive = true;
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

private:
    int open_listener(const std::string& addr, uint16_t& out_port, std::string* err_out);
    void accept_loop(int listen_fd, int mode); // mode: 0=rpc, 1=ws, 2=http
    void handle_http_conn(int fd, int mode);
    void handle_ws_conn(int fd);
    bool send_ws_text(WsSubscription& sub, const std::string& text);
    std::string dispatch_rpc_single(const std::string& req_json, const std::string& subject_id,
                                    uint64_t& slot_span_out, std::string& prov_out);
    std::string proxy_rpc_fallback(const std::string& req_json, std::string* err_out);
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

    std::atomic<uint64_t> next_sub_id_{1};
    mutable std::mutex ws_mu_;
    std::vector<std::shared_ptr<WsSubscription>> ws_subs_;
};

} // namespace qsol
