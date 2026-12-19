#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "qsol/types.hpp"

namespace qsol {

struct TurbineIngestStats {
    uint64_t udp_packets_rx = 0;
    uint64_t shreds_parsed = 0;
    uint64_t shreds_rejected = 0;
    uint64_t fec_sets_recovered = 0;
    uint64_t blocks_decoded = 0;
    uint64_t txs_extracted = 0;
    uint64_t footers_decoded = 0;
    uint64_t repair_requests_sent = 0;
    uint64_t repair_pings_rx = 0;
    uint64_t repair_pongs_tx = 0;
    uint64_t repair_shreds_rx = 0;
    uint64_t max_slot_seen = 0;
};

struct DecodedBlockSlice {
    uint64_t slot = 0;
    uint16_t shred_version = 50093;
    bool has_footer = false;
    std::string footer_json;
    std::string last_blockhash;
    std::optional<BlockFinalizationCert> block_cert;
    std::vector<std::vector<uint8_t>> raw_txs;
    std::optional<ShredProofSlice> proof_slice;
};

using DecodedBlockCallback = std::function<void(const DecodedBlockSlice&)>;
using LeaderLookupFn = std::function<std::optional<Pubkey>(uint64_t slot)>;
using PingVerifiedCallback = std::function<void(const Pubkey& peer_pk, const std::string& ip, uint16_t port)>;

// Live UDP shred listener + Agave 4.5.1 signed Repair client (Ping/Pong authenticated) +
// FEC-set assembler + out-of-order BlockComponent reassembler + proof-slice builder.
class TurbineIngest {
public:
    struct Options {
        std::string bind_ip = "0.0.0.0";
        uint16_t udp_port = 8100;
        uint64_t epoch = 0;
        uint16_t shred_version = 50093;
        size_t max_buffered_fec_sets = 1024;
    };

    explicit TurbineIngest(Options opts);
    ~TurbineIngest();

    TurbineIngest(const TurbineIngest&) = delete;
    TurbineIngest& operator=(const TurbineIngest&) = delete;

    void set_leader_lookup(LeaderLookupFn fn) { leader_lookup_ = std::move(fn); }
    void set_ping_verified_callback(PingVerifiedCallback fn) { on_ping_verified_ = std::move(fn); }
    void set_epoch(uint64_t epoch) { opts_.epoch = epoch; }
    Pubkey identity_pubkey() const { return my_pubkey_; }

    bool start(DecodedBlockCallback on_block, std::string* err_out = nullptr);
    void stop();
    uint16_t bound_port() const { return bound_port_; }

    // Inject a single raw UDP shred packet (also used by deterministic loopback tests).
    bool process_raw_shred(const uint8_t* data, size_t len);

    // Agave 4.5.1 signed RepairProtocol requests (auto-handles RepairResponse::Ping -> Pong!).
    bool send_repair_window_index(const std::string& peer_ip, uint16_t peer_port,
                                  const Pubkey& recipient_pk, uint64_t slot, uint32_t shred_index);
    bool send_repair_highest_window_index(const std::string& peer_ip, uint16_t peer_port,
                                          const Pubkey& recipient_pk, uint64_t slot, uint32_t shred_index);
    bool send_repair_orphan(const std::string& peer_ip, uint16_t peer_port,
                            const Pubkey& recipient_pk, uint64_t slot);

    // Returns missing data shred indices in [0..highest_seen] for `slot` (up to `max_count`).
    std::vector<uint32_t> missing_data_indices(uint64_t slot, size_t max_count = 32) const;
    uint32_t highest_data_index_seen(uint64_t slot) const;
    uint64_t max_slot_seen() const;
    bool slot_has_last_shred(uint64_t slot) const;

    TurbineIngestStats stats() const;

private:
    struct FecBucket {
        uint64_t slot = 0;
        uint32_t fec_set_index = 0;
        uint16_t num_data = 0;
        uint16_t num_coding = 0;
        bool is_last_in_slot = false;
        std::unordered_map<uint32_t, std::vector<uint8_t>> data_shreds;
        std::unordered_map<uint32_t, std::vector<uint8_t>> coding_shreds;
        std::optional<ShredProofSlice> sample_proof;
    };

    struct DataPiece {
        std::vector<uint8_t> body;
        bool data_complete = false;
        bool last_in_slot = false;
        std::optional<ShredProofSlice> proof;
    };

    struct SlotAssembly {
        std::map<uint32_t, DataPiece> pieces;
        std::set<uint32_t> seen_indices;
        std::set<uint32_t> boundaries_done;
        uint32_t highest_idx = 0;
        bool has_highest = false;
        bool has_last_in_slot = false;
        uint32_t last_shred_idx = 0;
    };

    bool init_identity_key(std::string* err_out);
    bool sign_ed25519(const uint8_t* msg, size_t len, Signature64& sig_out) const;
    bool send_signed_repair(uint32_t tag, const std::string& peer_ip, uint16_t peer_port,
                            const Pubkey& recipient_pk, uint64_t slot,
                            std::optional<uint64_t> shred_index);
    bool handle_repair_ping(const uint8_t* data, size_t len, const std::string& src_ip, uint16_t src_port);
    void try_flush_slot_runs(uint64_t slot, uint32_t trigger_idx, std::vector<DecodedBlockSlice>& out);
    void prune_old_slots(uint64_t latest_slot);

    void recv_loop();
    void maybe_recover_fec_set(const std::string& key, FecBucket& bucket);
    static std::optional<BlockFinalizationCert> parse_cert_from_footer_json(
        uint64_t epoch, uint16_t shred_version, const std::string& footer_json);

    Options opts_;
    int sock_fd_ = -1;
    uint16_t bound_port_ = 0;
    std::atomic<bool> running_{false};
    std::atomic<uint32_t> next_nonce_{1};
    std::thread recv_thread_;
    DecodedBlockCallback on_block_;
    LeaderLookupFn leader_lookup_;
    PingVerifiedCallback on_ping_verified_;

    void* identity_pkey_ = nullptr; // EVP_PKEY* (Ed25519)
    Pubkey my_pubkey_{};

    mutable std::mutex mu_;
    std::unordered_map<std::string, FecBucket> buckets_;
    std::map<uint64_t, SlotAssembly> slot_assemblies_;
    TurbineIngestStats stats_;
};

} // namespace qsol
