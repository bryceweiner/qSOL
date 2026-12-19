#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "runtime/runtime.hpp"

namespace qsol {

using TxBundleHandler = std::function<void(const FinalizedTxBundle&)>;
using DirtyAlertHandler = std::function<void(const DirtyWriteAlert&)>;
using SlotCertHandler = std::function<void(const SlotCertFrame&)>;

// Abstract upstream feed so qsol supports fixture replay, self-hosted qsol-relay,
// and future direct-Turbine ingest through the exact same verifier pipeline.
class ShredSource {
public:
    virtual ~ShredSource() = default;
    void set_slot_cert_handler(SlotCertHandler fn) { on_slot_cert_ = std::move(fn); }
    virtual bool run(TxBundleHandler on_tx, DirtyAlertHandler on_dirty, std::string* err_out = nullptr) = 0;
    virtual void stop() = 0;

protected:
    SlotCertHandler on_slot_cert_;
};

// Deterministic JSON fixture replay source (used in CI, local dev, and golden tests).
class FixtureSource final : public ShredSource {
public:
    explicit FixtureSource(std::string path) : path_(std::move(path)) {}
    bool run(TxBundleHandler on_tx, DirtyAlertHandler on_dirty, std::string* err_out = nullptr) override;
    void stop() override { stopping_.store(true); }

private:
    std::string path_;
    std::atomic<bool> stopping_{false};
};

// Self-hosted qsol-relay client (TCP or TCP+TLS, length-prefixed JSON proof frames).
class RelayClientSource final : public ShredSource {
public:
    struct Options {
        std::string url; // "tcp://host:port" or "tls://host:port"
        std::string tls_ca_pem;
        std::vector<std::string> program_ids;
        std::vector<std::string> watched_accounts;
        uint64_t from_slot = 0;
        bool auto_reconnect = false;
    };

    explicit RelayClientSource(Options opts) : opts_(std::move(opts)) {}
    bool run(TxBundleHandler on_tx, DirtyAlertHandler on_dirty, std::string* err_out = nullptr) override;
    void stop() override { stopping_.store(true); }

private:
    Options opts_;
    std::atomic<bool> stopping_{false};
};

// Wire frame helpers shared between qsol-relay and RelayClientSource.
std::string serialize_tx_bundle_frame(const FinalizedTxBundle& b);
std::optional<FinalizedTxBundle> deserialize_tx_bundle_frame(const std::string& json_line);
std::string serialize_dirty_alert_frame(const DirtyWriteAlert& a);
std::optional<DirtyWriteAlert> deserialize_dirty_alert_frame(const std::string& json_line);
std::string serialize_slot_cert_frame(const SlotCertFrame& sc);
std::optional<SlotCertFrame> deserialize_slot_cert_frame(const std::string& json_line);

} // namespace qsol
