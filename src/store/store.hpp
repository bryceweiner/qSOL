#pragma once

#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "qsol/types.hpp"

struct sqlite3;

namespace qsol {

struct TxRecord {
    Signature64 signature{};
    uint64_t slot = 0;
    std::vector<Pubkey> program_ids;
    std::vector<Pubkey> account_keys;
    bool succeeded = false;
    uint64_t fee_lamports = 0;
    uint64_t compute_units = 0;
    std::string error_json = "null";
    std::string logs_json = "[]";
    std::vector<uint8_t> raw_tx;
    std::string decoded_ix_json = "[]";
};

struct StoredDirtyEntry {
    Pubkey pubkey{};
    uint64_t dirty_slot = 0;
    Signature64 dirty_sig{};
};

struct StoreStats {
    uint64_t disk_bytes_total = 0;
    uint64_t max_disk_bytes = 0;
    uint64_t live_accounts = 0;
    uint64_t tx_count = 0;
    uint64_t history_rows = 0;
    uint64_t slot_events = 0;
    uint64_t pruned_rows_total = 0;
    uint64_t dirty_count = 0;
    uint64_t latest_slot = 0;
    uint64_t block_height = 0;
    std::string latest_blockhash;
};

struct StoreConfig {
    std::string path = "./qsol-data";
    bool require_mountpoint = false;
    uint64_t max_disk_bytes = 20ULL * 1024ULL * 1024ULL * 1024ULL;
    size_t hot_ring_slots = 4096;
};

// Check that `path` (or its nearest existing ancestor) is on a different filesystem device than `/`.
// Prevents silently filling root `/` when a dedicated data volume is unmounted.
bool check_dedicated_mountpoint(const std::string& path, std::string* err_out = nullptr);

// SQLite WAL-backed per-program store with hard max_disk_bytes pruning (incremental_vacuum),
// spl-token-owner secondary index, provenance tags, dirty-write tracking, and a hot RAM
// from_slot replay ring (4,096 slots by default).
class Store {
public:
    Store() = default;
    ~Store();

    Store(const Store&) = delete;
    Store& operator=(const Store&) = delete;

    bool open(const StoreConfig& cfg, std::string* err_out = nullptr);
    void close();
    bool is_open() const { return db_ != nullptr; }

    // Live account state (pinned — never evicted by max_disk_bytes).
    // Upserting lamports == 0 tombstones/removes the account from accounts_live.
    bool upsert_account(const AccountRecord& acct, bool record_history = true);
    bool delete_account(const Pubkey& pubkey);
    size_t delete_stale_token_accounts(
        const Pubkey& owner,
        const Pubkey& program_id,
        const std::vector<Pubkey>& keep_pubkeys
    );
    size_t delete_stale_token_accounts_by_mint(
        const Pubkey& owner,
        const Pubkey& mint,
        const std::vector<Pubkey>& keep_pubkeys
    );
    std::optional<AccountRecord> get_account(const Pubkey& pubkey) const;
    std::vector<AccountRecord> get_accounts(const std::vector<Pubkey>& pubkeys) const;
    std::vector<AccountRecord> get_program_accounts(const Pubkey& program_id, size_t limit = 10000) const;
    std::vector<AccountRecord> get_token_accounts_by_owner(
        const Pubkey& owner,
        const std::optional<Pubkey>& mint = std::nullopt,
        const std::optional<Pubkey>& program_id = std::nullopt
    ) const;

    // Transactions & extended metadata (evictable oldest-slot-first).
    bool put_transaction(const TxRecord& tx);
    std::optional<TxRecord> get_transaction(const Signature64& sig) const;
    std::vector<TxRecord> get_signatures_for_address(const Pubkey& addr, size_t limit = 100) const;

    // Consensus certificates (evictable oldest-slot-first).
    bool put_cert(const BlockFinalizationCert& cert, const std::vector<uint8_t>& raw_cert);

    // Verified slot event stream (RAM hot ring + optional SQLite spill for from_slot replay).
    bool append_event(const VerifiedEvent& ev, bool persist_to_db = true);
    std::vector<VerifiedEvent> events_from_slot(uint64_t from_slot, size_t limit = 1000) const;

    // Dirty-write tracking queue.
    bool mark_dirty(const Pubkey& pubkey, uint64_t slot, const Signature64& sig);
    bool clear_dirty(const Pubkey& pubkey);
    bool is_dirty(const Pubkey& pubkey) const;
    std::vector<StoredDirtyEntry> list_dirty(size_t limit = 500) const;

    // Metadata (latest_slot, latest_blockhash, block_height, epoch BLS cache JSON).
    bool set_meta(const std::string& key, const std::string& value);
    std::optional<std::string> get_meta(const std::string& key) const;

    // Enforce hard max_disk_bytes ceiling (oldest-slot-first deletion + WAL truncate + incremental_vacuum).
    // Returns number of pruned rows.
    uint64_t enforce_disk_budget();

    uint64_t current_disk_bytes() const;
    // O(1) cached accessors (zero full-table COUNT(*) scans after open()).
    uint64_t latest_slot() const;
    uint64_t block_height() const;
    uint64_t tx_count() const;
    uint64_t max_disk_bytes() const { return cfg_.max_disk_bytes; }
    std::string latest_blockhash() const;
    StoreStats stats() const;

    // Extract SPL Token / Token-2022 owner (bytes 32..64 when len >= 165 and known token program).
    static std::optional<Pubkey> extract_spl_token_owner(const Pubkey& owner_program, const std::vector<uint8_t>& data);

    // Known Solana Token Program IDs (initialized in .cpp).
    static Pubkey spl_token_program_id();
    static Pubkey spl_token_2022_program_id();

private:
    bool init_schema(std::string* err_out);
    bool exec_sql(const char* sql, std::string* err_out = nullptr) const;
    void load_cached_counters_locked();
    uint64_t prune_oldest_batch(uint64_t batch_size);

    StoreConfig cfg_;
    std::string db_path_;
    sqlite3* db_ = nullptr;
    mutable std::mutex mu_;

    std::deque<VerifiedEvent> hot_ring_;
    uint64_t pruned_rows_total_ = 0;

    // Exact cached row counts & hot meta fields (maintained under mu_).
    uint64_t live_accounts_ = 0;
    uint64_t tx_count_ = 0;
    uint64_t history_rows_ = 0;
    uint64_t slot_events_ = 0;
    uint64_t dirty_count_ = 0;
    uint64_t latest_slot_ = 0;
    uint64_t block_height_ = 0;
    std::string latest_blockhash_;
};

} // namespace qsol
