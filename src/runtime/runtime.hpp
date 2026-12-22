#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "consensus/consensus.hpp"
#include "qsol/types.hpp"
#include "store/store.hpp"

struct QsolSvmHandle;

namespace qsol {

struct FinalizedTxBundle {
    uint64_t slot = 0;
    int64_t unix_timestamp = 0;
    uint64_t epoch = 0;
    Hash32 block_id{};
    std::vector<uint8_t> raw_tx;
    // Optional shred proof slice & block cert for full verification gate.
    std::optional<ShredProofSlice> shred_proof;
    std::optional<BlockFinalizationCert> block_cert;
};

struct ProgramSavePolicy {
    bool accounts = true;
    bool account_history = true;
    bool transactions = true;
    bool decoded_instructions = true;
    bool logs = true;
    bool certs = true;
    bool events = true;
};

ProgramSavePolicy parse_program_save_policy(const std::vector<std::string>& save);

struct RuntimeConfig {
    bool strict_offline = false;
    bool require_consensus_proofs = true;
    bool retain_history = true;
    std::vector<Pubkey> watched_programs;
    std::vector<Pubkey> external_accounts;
    std::vector<Pubkey> indexed_spl_token_owners;
    std::unordered_map<std::string, std::string> program_idls; // program_id_b58 -> idl_json
    std::unordered_map<std::string, ProgramSavePolicy> program_save_policies; // program_id_b58 -> policy
};

struct RuntimeMetrics {
    uint64_t txs_seen = 0;
    uint64_t txs_rejected_consensus = 0;
    uint64_t txs_matched_program = 0;
    uint64_t txs_replayed_local = 0;
    uint64_t txs_dirty_skipped_offline = 0;
    uint64_t dirty_write_hits = 0;
    uint64_t rpc_refresh_batches = 0;
    uint64_t rpc_accounts_refreshed = 0;
    uint64_t slot_gaps_detected = 0;
};

struct SlotCertFrame {
    uint64_t slot = 0;
    uint64_t epoch = 0;
    Hash32 block_id{};
    std::string last_blockhash; // Optional real PoH blockhash from EntryBatch
    BlockFinalizationCert cert;
    std::optional<ShredProofSlice> shred_proof;
};

// Injectable callback for batched external-account refresh (`getMultipleAccounts`).
// Returns fetched accounts (missing accounts simply omitted from result).
using RpcRefreshFn = std::function<std::vector<AccountRecord>(const std::vector<Pubkey>& pubkeys)>;
using EpochBlsRefreshFn = std::function<bool(uint64_t target_epoch)>;
using VerifiedEventCallback = std::function<void(const VerifiedEvent& ev)>;
using AccountUpdateCallback = std::function<void(const AccountRecord& acct)>;

class Runtime {
public:
    Runtime(Store& store, consensus::EpochBlsRegistry& bls_registry, RuntimeConfig cfg);
    ~Runtime();

    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;

    bool init(std::string* err_out = nullptr);

    void set_rpc_refresh_fn(RpcRefreshFn fn) { rpc_refresh_fn_ = std::move(fn); }
    void set_epoch_bls_refresh_fn(EpochBlsRefreshFn fn) { epoch_bls_refresh_fn_ = std::move(fn); }
    void add_event_callback(VerifiedEventCallback cb);
    void add_account_callback(AccountUpdateCallback cb);

    // Core ingress pipeline: consensus gate -> write-lock dirty detection ->
    // optional batched refresh -> local Agave 4.5.x SVM replay -> store + fanout.
    // Unverified packets are dropped immediately before touching store or LLM callbacks.
    bool ingest_transaction(const FinalizedTxBundle& bundle, std::string* reason_out = nullptr);

    // Verify and commit a finalized slot cert even when zero txs match watched programs.
    bool ingest_slot_cert(const SlotCertFrame& frame, std::string* reason_out = nullptr);

    // Ingest an external DirtyWriteAlert directly from qsol-relay (e.g., for an unrelated
    // tx that the relay filtered out after detecting a write-lock hit on our watched account).
    void handle_dirty_alert(const DirtyWriteAlert& alert);

    // Refresh all currently dirty accounts via RpcRefreshFn (unless --strict-offline).
    // Returns number of accounts refreshed.
    size_t flush_dirty_refreshes();

    RuntimeMetrics metrics() const;
    const consensus::SlotGapDetector& gap_detector() const { return gap_detector_; }
    QsolSvmHandle* svm_handle() const { return svm_; }

private:
    bool verify_bundle(const FinalizedTxBundle& bundle, std::string* reason_out);
    bool is_watched_pubkey(const Pubkey& pk) const;
    bool is_watched_program(const Pubkey& pk) const;
    ProgramSavePolicy save_policy_for(const Pubkey& pid) const;
    void emit_event(const VerifiedEvent& ev, bool persist_to_db = true);
    void maybe_enforce_disk_budget();

    Store& store_;
    consensus::EpochBlsRegistry& bls_registry_;
    RuntimeConfig cfg_;
    QsolSvmHandle* svm_ = nullptr;
    consensus::SlotGapDetector gap_detector_;
    std::optional<Hash20> last_fec_root_;
    std::optional<uint64_t> last_verified_slot_;
    std::atomic<uint64_t> ingest_ops_since_budget_check_{0};
    std::atomic<int64_t> last_disk_check_ms_{0};

    RpcRefreshFn rpc_refresh_fn_;
    EpochBlsRefreshFn epoch_bls_refresh_fn_;
    mutable std::mutex mu_;
    std::vector<VerifiedEventCallback> callbacks_;
    std::vector<AccountUpdateCallback> account_callbacks_;
    RuntimeMetrics metrics_;
    std::unordered_set<std::string> watched_programs_set_;
    std::unordered_set<std::string> watched_external_set_;
    std::unordered_set<std::string> watched_owners_set_;
};

} // namespace qsol
