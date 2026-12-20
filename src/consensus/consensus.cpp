#include "consensus/consensus.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_set>

#include <blst.h>
#include <nlohmann/json.hpp>
#include <openssl/evp.h>

#include "core/encoding.hpp"

namespace qsol::consensus {

namespace {

bool bitmap_bit(const std::vector<uint8_t>& bm, size_t idx) {
    size_t byte_i = idx / 8;
    if (byte_i >= bm.size()) return false;
    return (bm[byte_i] & (1u << (idx % 8))) != 0;
}

bool derive_blst_sk(const std::array<uint8_t, 32>& ikm, blst_scalar& sk) {
    blst_keygen(&sk, ikm.data(), ikm.size(), nullptr, 0);
    return true;
}

} // namespace

Hash32 sha256(const uint8_t* data, size_t len) {
    Hash32 out{};
    unsigned int out_len = 0;
    EVP_MD_CTX* ctx = EVP_MD_CTX_new();
    if (!ctx) return out;
    EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr);
    if (len > 0) EVP_DigestUpdate(ctx, data, len);
    EVP_DigestFinal_ex(ctx, out.data(), &out_len);
    EVP_MD_CTX_free(ctx);
    return out;
}

Hash32 merkle_leaf_hash32(const uint8_t* leaf_data, size_t leaf_len) {
    Hash32 full{};
    unsigned int out_len = 0;
    EVP_MD_CTX* ctx = EVP_MD_CTX_new();
    if (ctx) {
        EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr);
        EVP_DigestUpdate(ctx, kMerkleLeafPrefix, kMerkleLeafPrefixLen);
        if (leaf_len > 0) EVP_DigestUpdate(ctx, leaf_data, leaf_len);
        EVP_DigestFinal_ex(ctx, full.data(), &out_len);
        EVP_MD_CTX_free(ctx);
    }
    return full;
}

Hash32 merkle_node_hash32(const Hash20& left, const Hash20& right) {
    Hash32 full{};
    unsigned int out_len = 0;
    EVP_MD_CTX* ctx = EVP_MD_CTX_new();
    if (ctx) {
        EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr);
        EVP_DigestUpdate(ctx, kMerkleNodePrefix, kMerkleNodePrefixLen);
        EVP_DigestUpdate(ctx, left.data(), left.size());
        EVP_DigestUpdate(ctx, right.data(), right.size());
        EVP_DigestFinal_ex(ctx, full.data(), &out_len);
        EVP_MD_CTX_free(ctx);
    }
    return full;
}

Hash20 merkle_leaf_hash(const uint8_t* leaf_data, size_t leaf_len) {
    Hash32 full = merkle_leaf_hash32(leaf_data, leaf_len);
    Hash20 out{};
    std::memcpy(out.data(), full.data(), 20);
    return out;
}

Hash20 merkle_node_hash(const Hash20& left, const Hash20& right) {
    Hash32 full = merkle_node_hash32(left, right);
    Hash20 out{};
    std::memcpy(out.data(), full.data(), 20);
    return out;
}

std::optional<Hash32> compute_merkle_root32(
    const uint8_t* leaf_data,
    size_t leaf_len,
    uint32_t leaf_index,
    uint32_t num_leaves,
    const std::vector<MerkleProofNode>& branch
) {
    if (num_leaves == 0 || leaf_index >= num_leaves) return std::nullopt;
    Hash32 full = merkle_leaf_hash32(leaf_data, leaf_len);
    uint32_t idx = leaf_index;
    uint32_t level_size = num_leaves;
    size_t depth = 0;

    while (level_size > 1) {
        if (depth >= branch.size()) return std::nullopt;
        Hash20 cur20{};
        std::memcpy(cur20.data(), full.data(), 20);
        const Hash20& sibling = branch[depth].hash;
        full = ((idx & 1u) == 0)
            ? merkle_node_hash32(cur20, sibling)
            : merkle_node_hash32(sibling, cur20);
        idx >>= 1u;
        level_size = (level_size + 1u) / 2u;
        ++depth;
    }
    if (depth != branch.size()) return std::nullopt;
    return full;
}

bool verify_ed25519(const Pubkey& pubkey, const uint8_t* msg, size_t msg_len, const Signature64& sig) {
    EVP_PKEY* pkey = EVP_PKEY_new_raw_public_key(EVP_PKEY_ED25519, nullptr, pubkey.data(), pubkey.size());
    if (!pkey) return false;
    EVP_MD_CTX* ctx = EVP_MD_CTX_new();
    bool ok = false;
    if (ctx && EVP_DigestVerifyInit(ctx, nullptr, nullptr, nullptr, pkey) == 1) {
        ok = EVP_DigestVerify(ctx, sig.data(), sig.size(), msg, msg_len) == 1;
    }
    EVP_MD_CTX_free(ctx);
    EVP_PKEY_free(pkey);
    return ok;
}

VerifyResult verify_merkle_proof(
    const uint8_t* leaf_data,
    size_t leaf_len,
    uint32_t leaf_index,
    uint32_t num_leaves,
    const std::vector<MerkleProofNode>& branch,
    const Hash20& expected_root
) {
    if (num_leaves == 0 || leaf_index >= num_leaves) {
        return {false, "leaf_index out of range"};
    }
    Hash20 cur = merkle_leaf_hash(leaf_data, leaf_len);
    uint32_t idx = leaf_index;
    uint32_t level_size = num_leaves;
    size_t depth = 0;

    while (level_size > 1) {
        if (depth >= branch.size()) {
            return {false, "merkle branch truncated"};
        }
        const Hash20& sibling = branch[depth].hash;
        if ((idx & 1u) == 0) {
            cur = merkle_node_hash(cur, sibling);
        } else {
            cur = merkle_node_hash(sibling, cur);
        }
        idx >>= 1u;
        level_size = (level_size + 1u) / 2u;
        ++depth;
    }

    if (depth != branch.size()) {
        return {false, "merkle branch has unexpected trailing nodes"};
    }
    if (cur != expected_root) {
        return {false, "merkle root mismatch"};
    }
    return {true, {}};
}

VerifyResult verify_shred_slice(
    const ShredProofSlice& slice,
    const std::optional<Hash20>& prev_known_root
) {
    if (prev_known_root.has_value()) {
        if (!slice.has_prev_root || slice.prev_fec_root != *prev_known_root) {
            return {false, "chained FEC prev_root mismatch (SIMD-0340)"};
        }
    }
    auto root32 = compute_merkle_root32(
        slice.payload.data(),
        slice.payload.size(),
        slice.shred_index,
        slice.num_leaves,
        slice.merkle_branch
    );
    if (!root32.has_value()) {
        return {false, "invalid merkle proof structure"};
    }
    if (std::memcmp(root32->data(), slice.expected_root.data(), 20) != 0) {
        return {false, "merkle root mismatch"};
    }

    // In Agave 4.5.1 (ledger/src/shred/merkle_tree.rs), the slot leader signs the
    // FULL 32-byte Merkle root Hash (intermediate nodes are truncated to 20B).
    if (!verify_ed25519(slice.leader_pubkey, root32->data(),
                        root32->size(), slice.leader_signature)) {
        return {false, "invalid leader Ed25519 signature over shred Merkle root"};
    }
    return {true, {}};
}

namespace {
void append_le64(std::vector<uint8_t>& out, uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
}
void append_le16(std::vector<uint8_t>& out, uint16_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}
} // namespace

// Exact agave-votor-messages 4.5.1 VotePayloadToSign::Finalize (tag = 2).
std::vector<uint8_t> build_final_vote_message(uint64_t slot, uint16_t shred_version) {
    std::vector<uint8_t> msg;
    msg.reserve(11);
    msg.push_back(2u);
    append_le64(msg, slot);
    append_le16(msg, shred_version);
    return msg;
}

// Exact agave-votor-messages 4.5.1 VotePayloadToSign::Notar (tag = 1).
std::vector<uint8_t> build_notar_vote_message(uint64_t slot, const Hash32& block_id, uint16_t shred_version) {
    std::vector<uint8_t> msg;
    msg.reserve(43);
    msg.push_back(1u);
    append_le64(msg, slot);
    msg.insert(msg.end(), block_id.begin(), block_id.end());
    append_le16(msg, shred_version);
    return msg;
}

std::optional<BlsPubkeyG1> bls_sk_to_pk_g1(const std::array<uint8_t, 32>& secret_ikm) {
    blst_scalar sk{};
    derive_blst_sk(secret_ikm, sk);
    blst_p1 pk{};
    blst_sk_to_pk_in_g1(&pk, &sk);
    BlsPubkeyG1 out{};
    blst_p1_compress(out.data(), &pk);
    return out;
}

std::optional<BlsSigG2> bls_sign_g2(const std::array<uint8_t, 32>& secret_ikm,
                                    const uint8_t* msg,
                                    size_t msg_len,
                                    const char* dst) {
    blst_scalar sk{};
    derive_blst_sk(secret_ikm, sk);
    blst_p2 hash_pt{};
    blst_hash_to_g2(&hash_pt, msg, msg_len,
                    reinterpret_cast<const byte*>(dst), std::strlen(dst),
                    nullptr, 0);
    blst_p2 sig{};
    blst_sign_pk_in_g1(&sig, &hash_pt, &sk);
    BlsSigG2 out{};
    blst_p2_compress(out.data(), &sig);
    return out;
}

std::optional<BlsSigG2> bls_aggregate_g2(const std::vector<BlsSigG2>& sigs) {
    if (sigs.empty()) return std::nullopt;
    blst_p2 acc{};
    bool first = true;
    for (const auto& s : sigs) {
        blst_p2_affine aff{};
        if (blst_p2_uncompress(&aff, s.data()) != BLST_SUCCESS) return std::nullopt;
        if (!blst_p2_affine_in_g2(&aff)) return std::nullopt;
        if (first) {
            blst_p2_from_affine(&acc, &aff);
            first = false;
        } else {
            blst_p2_add_or_double_affine(&acc, &acc, &aff);
        }
    }
    BlsSigG2 out{};
    blst_p2_compress(out.data(), &acc);
    return out;
}

void EpochBlsRegistry::set_epoch(uint64_t epoch, std::vector<ValidatorBlsEntry> validators) {
    epoch_ = epoch;
    validators_ = std::move(validators);
    unsigned __int128 sum = 0;
    for (const auto& v : validators_) {
        sum += v.stake;
    }
    total_stake_ = (sum > UINT64_MAX) ? UINT64_MAX : static_cast<uint64_t>(sum);
}

VerifyResult EpochBlsRegistry::verify_aggregate(
    const std::vector<uint8_t>& bitmap,
    const BlsSigG2& agg_sig,
    const std::vector<uint8_t>& msg,
    uint64_t min_stake_numerator,
    uint64_t min_stake_denominator,
    const char* dst,
    const char* label
) const {
    if (validators_.empty() || total_stake_ == 0) {
        return {false, std::string(label) + ": empty validator BLS registry"};
    }
    if (bitmap.empty()) {
        return {false, std::string(label) + ": empty bitmap"};
    }
    // solana-signer-store Base2 strips trailing zero bytes when highest signer rank < N-1;
    // bitmap_bit() treats bytes past bitmap.size() as 0. Reject oversized bitmaps only.
    if (bitmap.size() > (validators_.size() + 7) / 8 + 3) {
        return {false, std::string(label) + ": bitmap exceeds validator set size"};
    }

    blst_p1 agg_pk{};
    bool has_pk = false;
    unsigned __int128 stake_sum = 0;

    for (size_t i = 0; i < validators_.size(); ++i) {
        if (!bitmap_bit(bitmap, i)) continue;
        blst_p1_affine pk_aff{};
        if (blst_p1_uncompress(&pk_aff, validators_[i].bls_pubkey.data()) != BLST_SUCCESS) {
            return {false, std::string(label) + ": invalid validator G1 pubkey"};
        }
        if (!blst_p1_affine_in_g1(&pk_aff) || blst_p1_affine_is_inf(&pk_aff)) {
            return {false, std::string(label) + ": validator pubkey invalid or identity"};
        }
        if (!has_pk) {
            blst_p1_from_affine(&agg_pk, &pk_aff);
            has_pk = true;
        } else {
            blst_p1_add_or_double_affine(&agg_pk, &agg_pk, &pk_aff);
        }
        stake_sum += validators_[i].stake;
    }

    if (!has_pk) {
        return {false, std::string(label) + ": zero participating validators"};
    }
    // Check stake_sum * denom >= total_stake * num without overflow using __uint128_t.
    unsigned __int128 lhs = stake_sum * min_stake_denominator;
    unsigned __int128 rhs = static_cast<unsigned __int128>(total_stake_) * min_stake_numerator;
    if (lhs < rhs) {
        return {false, std::string(label) + ": insufficient stake weight"};
    }

    blst_p1_affine agg_pk_aff{};
    blst_p1_to_affine(&agg_pk_aff, &agg_pk);
    if (blst_p1_affine_is_inf(&agg_pk_aff)) {
        return {false, std::string(label) + ": aggregated validator pubkey is identity"};
    }

    blst_p2_affine sig_aff{};
    if (blst_p2_uncompress(&sig_aff, agg_sig.data()) != BLST_SUCCESS) {
        return {false, std::string(label) + ": invalid compressed G2 signature"};
    }
    if (!blst_p2_affine_in_g2(&sig_aff)) {
        return {false, std::string(label) + ": signature not in G2 subgroup"};
    }

    BLST_ERROR err = blst_core_verify_pk_in_g1(
        &agg_pk_aff,
        &sig_aff,
        1, // hash_or_encode = hash_to_curve
        msg.data(),
        msg.size(),
        reinterpret_cast<const byte*>(dst),
        std::strlen(dst),
        nullptr,
        0
    );
    if (err != BLST_SUCCESS) {
        return {false, std::string(label) + ": BLS12-381 aggregate signature verification failed"};
    }
    return {true, {}};
}

bool EpochBlsRegistry::load_from_json(const std::string& json_text, std::string* err_out) {
    auto doc = nlohmann::json::parse(json_text, nullptr, false);
    if (!doc.is_object() || !doc.contains("validators") || !doc["validators"].is_array()) {
        if (err_out) *err_out = "epoch BLS JSON must contain {epoch, validators:[{bls_pubkey_hex, stake, node_pubkey?}]}";
        return false;
    }
    uint64_t epoch = doc.value("epoch", 0ULL);
    std::vector<ValidatorBlsEntry> entries;
    std::unordered_set<std::string> seen_pks;
    unsigned __int128 stake_acc = 0;
    for (const auto& item : doc["validators"]) {
        if (!item.is_object()) {
            if (err_out) *err_out = "validator entry must be an object";
            return false;
        }
        std::string pk_hex = item.value("bls_pubkey_hex", "");
        auto pk_bytes = enc::from_hex(pk_hex);
        if (!pk_bytes || pk_bytes->size() != 48) {
            if (err_out) *err_out = "invalid 48-byte bls_pubkey_hex entry";
            return false;
        }
        blst_p1_affine pk_aff{};
        if (blst_p1_uncompress(&pk_aff, pk_bytes->data()) != BLST_SUCCESS ||
            !blst_p1_affine_in_g1(&pk_aff) || blst_p1_affine_is_inf(&pk_aff)) {
            if (err_out) *err_out = "validator bls_pubkey_hex is not a valid non-identity G1 point";
            return false;
        }
        if (!seen_pks.insert(enc::to_hex(pk_bytes->data(), 48)).second) {
            if (err_out) *err_out = "duplicate validator BLS pubkey in registry";
            return false;
        }
        ValidatorBlsEntry e;
        std::memcpy(e.bls_pubkey.data(), pk_bytes->data(), 48);
        e.stake = item.value("stake", 0ULL);
        stake_acc += e.stake;
        if (stake_acc > UINT64_MAX) {
            if (err_out) *err_out = "total validator stake overflows uint64";
            return false;
        }
        if (item.contains("node_pubkey") && item["node_pubkey"].is_string()) {
            if (auto np = enc::b58_to_pubkey(item["node_pubkey"].get<std::string>())) e.node_pubkey = *np;
        }
        entries.push_back(e);
    }
    set_epoch(epoch, std::move(entries));
    return true;
}

bool EpochBlsRegistry::load_from_vat_rank_map_json(const std::string& rpc_json, std::string* err_out) {
    auto doc = nlohmann::json::parse(rpc_json, nullptr, false);
    if (!doc.is_object()) {
        if (err_out) *err_out = "invalid JSON for getVatActiveSetRankMap";
        return false;
    }
    const nlohmann::json* val = &doc;
    if (doc.contains("result") && doc["result"].is_object()) {
        val = &doc["result"];
        if (val->contains("value") && (*val)["value"].is_object()) {
            val = &(*val)["value"];
        }
    }
    if (!val->contains("validators") || !(*val)["validators"].is_array()) {
        if (err_out) *err_out = "getVatActiveSetRankMap response missing validators array";
        return false;
    }
    struct RankedEntry {
        uint64_t rank = 0;
        ValidatorBlsEntry entry;
    };
    std::vector<RankedEntry> ranked;
    std::unordered_set<uint64_t> seen_ranks;
    std::unordered_set<std::string> seen_pks;
    unsigned __int128 stake_acc = 0;
    ranked.reserve((*val)["validators"].size());
    for (const auto& item : (*val)["validators"]) {
        if (!item.is_object()) continue;
        std::string b58_pk = item.value("blsPubkeyCompressed", "");
        auto pk_bytes = enc::from_base58(b58_pk);
        if (!pk_bytes || pk_bytes->size() != 48) {
            if (err_out) *err_out = "invalid 48-byte base58 blsPubkeyCompressed entry";
            return false;
        }
        blst_p1_affine pk_aff{};
        if (blst_p1_uncompress(&pk_aff, pk_bytes->data()) != BLST_SUCCESS ||
            !blst_p1_affine_in_g1(&pk_aff) || blst_p1_affine_is_inf(&pk_aff)) {
            if (err_out) *err_out = "validator blsPubkeyCompressed is not a valid non-identity G1 point";
            return false;
        }
        if (!seen_pks.insert(enc::to_hex(pk_bytes->data(), 48)).second) {
            if (err_out) *err_out = "duplicate validator blsPubkeyCompressed in rank map";
            return false;
        }
        RankedEntry re;
        re.rank = item.value("rank", static_cast<uint64_t>(ranked.size()));
        if (!seen_ranks.insert(re.rank).second) {
            if (err_out) *err_out = "duplicate validator rank in rank map";
            return false;
        }
        std::memcpy(re.entry.bls_pubkey.data(), pk_bytes->data(), 48);
        re.entry.stake = item.value("stake", 0ULL);
        stake_acc += re.entry.stake;
        if (stake_acc > UINT64_MAX) {
            if (err_out) *err_out = "total validator stake overflows uint64";
            return false;
        }
        if (item.contains("nodePubkey") && item["nodePubkey"].is_string()) {
            if (auto np = enc::b58_to_pubkey(item["nodePubkey"].get<std::string>())) {
                re.entry.node_pubkey = *np;
            }
        }
        ranked.push_back(std::move(re));
    }
    if (ranked.empty()) {
        if (err_out) *err_out = "getVatActiveSetRankMap returned zero validators";
        return false;
    }
    std::sort(ranked.begin(), ranked.end(),
              [](const RankedEntry& a, const RankedEntry& b) { return a.rank < b.rank; });
    std::vector<ValidatorBlsEntry> entries;
    entries.reserve(ranked.size());
    for (auto& re : ranked) entries.push_back(std::move(re.entry));
    uint64_t epoch = val->value("epoch", 0ULL);
    set_epoch(epoch, std::move(entries));
    return true;
}

bool EpochBlsRegistry::load_from_file(const std::string& path, std::string* err_out) {
    std::ifstream ifs(path);
    if (!ifs) {
        if (err_out) *err_out = "Cannot open epoch BLS registry file: " + path;
        return false;
    }
    std::stringstream ss;
    ss << ifs.rdbuf();
    return load_from_json(ss.str(), err_out);
}

bool EpochBlsRegistry::save_to_file(const std::string& path, std::string* err_out) const {
    nlohmann::json vals = nlohmann::json::array();
    for (const auto& v : validators_) {
        vals.push_back({
            {"bls_pubkey_hex", enc::to_hex(v.bls_pubkey.data(), v.bls_pubkey.size())},
            {"stake", v.stake},
            {"node_pubkey", enc::pubkey_to_b58(v.node_pubkey)},
        });
    }
    nlohmann::json doc = {
        {"epoch", epoch_},
        {"total_stake", total_stake_},
        {"validators", std::move(vals)},
    };
    std::ofstream ofs(path, std::ios::trunc);
    if (!ofs) {
        if (err_out) *err_out = "Cannot write epoch BLS registry file: " + path;
        return false;
    }
    ofs << doc.dump();
    return ofs.good();
}

VerifyResult EpochBlsRegistry::verify_finalization_cert(
    const BlockFinalizationCert& cert,
    const char* dst
) const {
    if (cert.epoch != epoch_) {
        return {false, "certificate epoch mismatch"};
    }
    auto notar_msg = build_notar_vote_message(cert.slot, cert.block_id, cert.shred_version);
    if (cert.fast_path) {
        // 1-round Alpenglow fast path: >= 80% stake signing VotePayloadToSign::Notar (tag=1).
        return verify_aggregate(cert.final_bitmap, cert.final_sig, notar_msg, 80, 100, dst, "fast-final");
    }
    // 2-round Alpenglow path: >= 60% Finalize (tag=2) AND >= 60% Notar (tag=1).
    if (!cert.has_notar) {
        return {false, "2-round certificate missing notarization aggregate"};
    }
    auto final_msg = build_final_vote_message(cert.slot, cert.shred_version);
    auto fr = verify_aggregate(cert.final_bitmap, cert.final_sig, final_msg, 60, 100, dst, "final");
    if (!fr.ok) return fr;
    return verify_aggregate(cert.notar_bitmap, cert.notar_sig, notar_msg, 60, 100, dst, "notar");
}

std::vector<uint64_t> SlotGapDetector::observe(uint64_t slot) {
    std::vector<uint64_t> missing;
    if (!last_slot_.has_value()) {
        last_slot_ = slot;
        return missing;
    }
    if (slot <= *last_slot_) {
        return missing;
    }
    uint64_t gap = slot - *last_slot_ - 1;
    static constexpr uint64_t kMaxReturnedGapEntries = 1024;
    uint64_t emit = std::min<uint64_t>(gap, kMaxReturnedGapEntries);
    missing.reserve(static_cast<size_t>(emit));
    for (uint64_t i = 0; i < emit; ++i) {
        missing.push_back(*last_slot_ + 1 + i);
    }
    total_gaps_ += gap;
    last_slot_ = slot;
    return missing;
}

} // namespace qsol::consensus
