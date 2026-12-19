#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace qsol {

using Pubkey = std::array<uint8_t, 32>;
using Hash32 = std::array<uint8_t, 32>;
using Hash20 = std::array<uint8_t, 20>;
using Signature64 = std::array<uint8_t, 64>;
using BlsPubkeyG1 = std::array<uint8_t, 48>;
using BlsSigG2 = std::array<uint8_t, 96>;

enum class Provenance : uint8_t {
    LocallyReplayed = 0,
    RpcSeeded = 1,
    ExternalRefreshed = 2,
    DirtySkipped = 3,
};

inline const char* provenance_to_string(Provenance p) {
    switch (p) {
        case Provenance::LocallyReplayed:   return "locally-replayed";
        case Provenance::RpcSeeded:         return "rpc-seeded";
        case Provenance::ExternalRefreshed: return "external-refreshed";
        case Provenance::DirtySkipped:      return "dirty-skipped";
    }
    return "unknown";
}

inline std::optional<Provenance> provenance_from_string(const std::string& s) {
    if (s == "locally-replayed")   return Provenance::LocallyReplayed;
    if (s == "rpc-seeded")         return Provenance::RpcSeeded;
    if (s == "external-refreshed") return Provenance::ExternalRefreshed;
    if (s == "dirty-skipped")      return Provenance::DirtySkipped;
    return std::nullopt;
}

struct AccountRecord {
    Pubkey pubkey{};
    Pubkey owner{};
    uint64_t lamports = 0;
    bool executable = false;
    uint64_t rent_epoch = 0;
    uint64_t slot = 0;
    Provenance provenance = Provenance::LocallyReplayed;
    std::vector<uint8_t> data;
    std::optional<Pubkey> token_owner; // populated for SPL Token / Token-2022 accounts
};

struct BlockFinalizationCert {
    uint64_t slot = 0;
    Hash32 block_id{};
    uint64_t epoch = 0;
    uint16_t shred_version = 50093;
    BlsSigG2 final_sig{};
    std::vector<uint8_t> final_bitmap; // bit i = validator i participated
    bool has_notar = false;
    BlsSigG2 notar_sig{};
    std::vector<uint8_t> notar_bitmap;
    bool fast_path = false; // >= 80% stake (1-round Notar) vs >= 60% Final + >= 60% Notar (2-round)
};

struct MerkleProofNode {
    Hash20 hash{};
};

struct ShredProofSlice {
    uint64_t slot = 0;
    uint32_t fec_set_index = 0;
    uint32_t shred_index = 0;
    uint32_t num_leaves = 64; // standard 32 data + 32 coding
    std::vector<uint8_t> payload; // canonical leaf payload (header+data without proof/sig)
    std::vector<MerkleProofNode> merkle_branch; // 20-byte truncated SHA-256 nodes
    Hash20 expected_root{};
    bool has_prev_root = false;
    Hash20 prev_fec_root{}; // SIMD-0340 chained FEC root
    Pubkey leader_pubkey{};
    Signature64 leader_signature{}; // Ed25519 signature over 20B Merkle root
};

struct ParsedTxSummary {
    uint8_t version = 0; // 0xFF = legacy, 0 = v0, 1 = v1 (SIMD-0385)
    Signature64 signature{};
    uint64_t compute_unit_limit = 0;
    uint64_t priority_fee_lamports = 0;
    bool has_config_mask = false;
    uint32_t config_mask = 0;
    std::vector<Pubkey> writable_accounts;
    std::vector<Pubkey> readonly_accounts;
    std::vector<Pubkey> program_ids;
    std::vector<Pubkey> unresolved_alt_tables;
    std::vector<uint8_t> raw_tx;
    std::string decoded_instructions_json;
};

struct ReplayOutcome {
    uint64_t slot = 0;
    Signature64 signature{};
    bool succeeded = false;
    std::string error_json; // "null" on success
    uint64_t fee_lamports = 0;
    uint64_t compute_units_consumed = 0;
    std::vector<std::string> logs;
    std::vector<AccountRecord> modified_accounts;
};

struct DirtyWriteAlert {
    uint64_t slot = 0;
    Signature64 signature{};
    std::vector<Pubkey> dirty_pubkeys;
};

// Strictly verified packet bundle that is allowed to enter qsol-store & qsol-llm.
// Unverified packets are dropped before constructing this type.
struct VerifiedEvent {
    uint64_t slot = 0;
    Hash32 block_id{};
    Pubkey program_id{};
    Signature64 signature{};
    std::string kind; // "tx" | "account_delta" | "dirty_alert"
    std::string summary_json;
    bool verified_consensus = true;
};

} // namespace qsol
