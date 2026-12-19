#pragma once

#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace qsol {

// CAIP-2 Solana network identifiers for future x402 v2 billing (Phase 6).
inline constexpr const char* kCaip2SolanaMainnet = "solana:5eykt4UsFv8P8NJdTREpY1vzqKqZKvdp";
inline constexpr const char* kCaip2SolanaDevnet  = "solana:EtWTRABZaYq6iMfeYKouRu166VU2xqa1";

// Standard x402 v2 HTTP header names (Base64-encoded JSON payloads).
inline constexpr const char* kHeaderPaymentRequired  = "PAYMENT-REQUIRED";
inline constexpr const char* kHeaderPaymentSignature = "PAYMENT-SIGNATURE";
inline constexpr const char* kHeaderPaymentResponse  = "PAYMENT-RESPONSE";

struct AccessRequest {
    std::string protocol;   // "jsonrpc" | "ws" | "http" | "sse" | "grpc"
    std::string endpoint;   // e.g. "getAccountInfo", "/stream", "/v1/extract"
    std::string remote_addr;
    std::vector<std::pair<std::string, std::string>> headers; // lower-case header names
};

struct AccessDecision {
    bool allowed = true;
    int http_status = 200; // 402 when challenged by Phase 6 x402 v2 gate
    std::string subject_id = "local";
    std::string rate_tier = "unlimited";
    std::vector<std::pair<std::string, std::string>> challenge_headers;
    std::string challenge_body;
};

struct MeteringEvent {
    int64_t timestamp_ms = 0;
    std::string subject_id;
    std::string protocol;
    std::string endpoint;
    uint64_t bytes_out = 0;
    uint64_t slot_span = 0;
    uint64_t llm_tokens = 0;
    std::string source_provenance; // "locally-replayed", "rpc-fallback", etc.
};

// Phase 6 seam: implemented as NoopAccessGate today (zero latency, zero signing keys).
// A future external qsol-billing sidecar plugs in here to enforce x402 v2 challenges
// whose revenue feeds an isolated Pump.fun buyback-and-burn treasury service.
class AccessGate {
public:
    virtual ~AccessGate() = default;
    virtual AccessDecision authorize(const AccessRequest& req) = 0;
};

class NoopAccessGate final : public AccessGate {
public:
    AccessDecision authorize(const AccessRequest& /*req*/) override {
        return AccessDecision{};
    }
};

// Phase 6 seam: non-blocking usage telemetry emitter (no-op by default).
class MeteringSink {
public:
    virtual ~MeteringSink() = default;
    virtual void record(const MeteringEvent& ev) = 0;
};

class NoopMeteringSink final : public MeteringSink {
public:
    void record(const MeteringEvent& /*ev*/) override {}
};

// Bounded in-memory sink used in unit tests and local observability (`/status`).
class RingMeteringSink final : public MeteringSink {
public:
    explicit RingMeteringSink(size_t capacity = 1024) : capacity_(capacity) {}

    void record(const MeteringEvent& ev) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (events_.size() >= capacity_) {
            events_.pop_front();
        }
        events_.push_back(ev);
        total_events_++;
        total_bytes_out_ += ev.bytes_out;
        total_llm_tokens_ += ev.llm_tokens;
    }

    size_t size() const {
        std::lock_guard<std::mutex> lk(mu_);
        return events_.size();
    }

    uint64_t total_events() const {
        std::lock_guard<std::mutex> lk(mu_);
        return total_events_;
    }

    uint64_t total_bytes_out() const {
        std::lock_guard<std::mutex> lk(mu_);
        return total_bytes_out_;
    }

    uint64_t total_llm_tokens() const {
        std::lock_guard<std::mutex> lk(mu_);
        return total_llm_tokens_;
    }

    std::vector<MeteringEvent> snapshot() const {
        std::lock_guard<std::mutex> lk(mu_);
        return {events_.begin(), events_.end()};
    }

private:
    size_t capacity_;
    mutable std::mutex mu_;
    std::deque<MeteringEvent> events_;
    uint64_t total_events_ = 0;
    uint64_t total_bytes_out_ = 0;
    uint64_t total_llm_tokens_ = 0;
};

} // namespace qsol
