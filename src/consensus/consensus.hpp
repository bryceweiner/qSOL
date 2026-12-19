#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "qsol/types.hpp"

namespace qsol::consensus {

struct ValidatorBlsEntry {
    Pubkey node_pubkey{};
    BlsPubkeyG1 bls_pubkey{}; // 48-byte compressed G1 pubkey
    uint64_t stake = 0;
};

struct VerifyResult {
    bool ok = false;
    std::string reason;
};

// Domain separation prefixes matching Solana Merkle shreds (anza-xyz/agave).
inline constexpr const char kMerkleLeafPrefix[] = "\x00SOLANA_MERKLE_SHREDS_LEAF";
inline constexpr size_t kMerkleLeafPrefixLen = 26;
inline constexpr const char kMerkleNodePrefix[] = "\x01SOLANA_MERKLE_SHREDS_NODE";
inline constexpr size_t kMerkleNodePrefixLen = 26;

// Configurable DST; verified against solana-bls-signatures when crate source is pulled.
inline constexpr const char kDefaultBlsDst[] = "BLS_SIG_BLS12381G2_XMD:SHA-256_SSWU_RO_POP_";

// SHA-256 helpers via OpenSSL EVP (uses ARMv8 Crypto / x86 SHA-NI automatically).
Hash32 sha256(const uint8_t* data, size_t len);
Hash32 merkle_leaf_hash32(const uint8_t* leaf_data, size_t leaf_len);
Hash32 merkle_node_hash32(const Hash20& left, const Hash20& right);
Hash20 merkle_leaf_hash(const uint8_t* leaf_data, size_t leaf_len);
Hash20 merkle_node_hash(const Hash20& left, const Hash20& right);

// Compute full 32-byte Merkle root (signed by slot leader Ed25519 key in Agave 4.5.1).
std::optional<Hash32> compute_merkle_root32(
    const uint8_t* leaf_data,
    size_t leaf_len,
    uint32_t leaf_index,
    uint32_t num_leaves,
    const std::vector<MerkleProofNode>& branch
);

// Verify Ed25519 signature (leader signature over shred Merkle root).
bool verify_ed25519(const Pubkey& pubkey, const uint8_t* msg, size_t msg_len, const Signature64& sig);

// Compute and verify 20-byte truncated SHA-256 Merkle proof for a shred leaf.
VerifyResult verify_merkle_proof(
    const uint8_t* leaf_data,
    size_t leaf_len,
    uint32_t leaf_index,
    uint32_t num_leaves,
    const std::vector<MerkleProofNode>& branch,
    const Hash20& expected_root
);

// Verify full shred slice: Merkle proof -> expected_root + Ed25519 leader signature
// + optional chained FEC root continuity (SIMD-0340).
VerifyResult verify_shred_slice(
    const ShredProofSlice& slice,
    const std::optional<Hash20>& prev_known_root = std::nullopt
);

// Exact Alpenglow VotePayloadToSign wire encoding (agave-votor-messages 4.5.1):
//   Notar    (tag=1): [1] || slot(le64) || block_id(32B) || shred_version(le16)
//   Finalize (tag=2): [2] || slot(le64) || shred_version(le16)
std::vector<uint8_t> build_final_vote_message(uint64_t slot, uint16_t shred_version = 50093);
std::vector<uint8_t> build_notar_vote_message(uint64_t slot, const Hash32& block_id, uint16_t shred_version = 50093);

// BLS12-381 signing helper (used in deterministic tests & fixtures).
std::optional<BlsSigG2> bls_sign_g2(const std::array<uint8_t, 32>& secret_ikm,
                                    const uint8_t* msg,
                                    size_t msg_len,
                                    const char* dst = kDefaultBlsDst);
std::optional<BlsPubkeyG1> bls_sk_to_pk_g1(const std::array<uint8_t, 32>& secret_ikm);
std::optional<BlsSigG2> bls_aggregate_g2(const std::vector<BlsSigG2>& sigs);

// Epoch validator BLS pubkey table + stake threshold verifier.
class EpochBlsRegistry {
public:
    void set_epoch(uint64_t epoch, std::vector<ValidatorBlsEntry> validators);
    bool load_from_json(const std::string& json_text, std::string* err_out = nullptr);
    bool load_from_vat_rank_map_json(const std::string& rpc_json, std::string* err_out = nullptr);
    bool load_from_file(const std::string& path, std::string* err_out = nullptr);
    bool save_to_file(const std::string& path, std::string* err_out = nullptr) const;
    uint64_t epoch() const { return epoch_; }
    uint64_t total_stake() const { return total_stake_; }
    size_t validator_count() const { return validators_.size(); }

    VerifyResult verify_finalization_cert(
        const BlockFinalizationCert& cert,
        const char* dst = kDefaultBlsDst
    ) const;

private:
    VerifyResult verify_aggregate(
        const std::vector<uint8_t>& bitmap,
        const BlsSigG2& agg_sig,
        const std::vector<uint8_t>& msg,
        uint64_t min_stake_numerator,
        uint64_t min_stake_denominator,
        const char* dst,
        const char* label
    ) const;

    uint64_t epoch_ = 0;
    uint64_t total_stake_ = 0;
    std::vector<ValidatorBlsEntry> validators_;
};

// Tracks finalized sequential slots so relay censorship/drops surface immediately.
class SlotGapDetector {
public:
    // Returns list of missing slots in (last_slot_, slot) if a gap occurred.
    std::vector<uint64_t> observe(uint64_t slot);
    std::optional<uint64_t> last_slot() const { return last_slot_; }
    uint64_t total_gaps() const { return total_gaps_; }

private:
    std::optional<uint64_t> last_slot_;
    uint64_t total_gaps_ = 0;
};

} // namespace qsol::consensus
