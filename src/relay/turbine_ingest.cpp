#include "relay/turbine_ingest.hpp"

#include <arpa/inet.h>
#include <chrono>
#include <cstring>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <nlohmann/json.hpp>
#include <openssl/evp.h>

#include "consensus/consensus.hpp"
#include "core/encoding.hpp"
#include "core/log.hpp"
#include "qsol/qsol_svm.h"

namespace qsol {

using json = nlohmann::json;

namespace {

constexpr size_t kRepairPingLen = 4 + 32 + 32 + 64; // 132B
constexpr const char kPingPongPrefix[] = "SOLANA_PING_PONG";
constexpr size_t kPingPongPrefixLen = 16;

// Agave 4.5.1 Merkle shred payload sizes (data=1203, code=1228; repair appends 4B nonce).
constexpr size_t kMerkleDataLen = 1203;
constexpr size_t kMerkleCodeLen = 1228;
constexpr size_t kRepairNonceLen = 4;

template <size_t N>
std::optional<std::array<uint8_t, N>> hex_to_arr(const std::string& hex) {
    auto v = enc::from_hex(hex);
    if (!v || v->size() != N) return std::nullopt;
    std::array<uint8_t, N> out{};
    std::memcpy(out.data(), v->data(), N);
    return out;
}

Hash20 compute_root_from_branch(const std::vector<uint8_t>& leaf,
                                uint32_t leaf_idx,
                                const std::vector<MerkleProofNode>& branch) {
    Hash20 cur = consensus::merkle_leaf_hash(leaf.data(), leaf.size());
    uint32_t idx = leaf_idx;
    for (const auto& node : branch) {
        cur = ((idx & 1u) == 0)
            ? consensus::merkle_node_hash(cur, node.hash)
            : consensus::merkle_node_hash(node.hash, cur);
        idx >>= 1u;
    }
    return cur;
}

uint64_t now_ms_epoch() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count());
}

void write_le32(uint8_t* p, uint32_t v) { std::memcpy(p, &v, 4); }
void write_le64(uint8_t* p, uint64_t v) { std::memcpy(p, &v, 8); }
uint32_t read_le32(const uint8_t* p) { uint32_t v = 0; std::memcpy(&v, p, 4); return v; }

} // namespace

TurbineIngest::TurbineIngest(Options opts) : opts_(std::move(opts)) {}

TurbineIngest::~TurbineIngest() {
    stop();
    if (identity_pkey_) {
        EVP_PKEY_free(static_cast<EVP_PKEY*>(identity_pkey_));
        identity_pkey_ = nullptr;
    }
}

bool TurbineIngest::init_identity_key(std::string* err_out) {
    if (identity_pkey_) return true;
    EVP_PKEY_CTX* kctx = EVP_PKEY_CTX_new_id(EVP_PKEY_ED25519, nullptr);
    if (!kctx) {
        if (err_out) *err_out = "EVP_PKEY_CTX_new_id(ED25519) failed";
        return false;
    }
    EVP_PKEY* pkey = nullptr;
    bool ok = (EVP_PKEY_keygen_init(kctx) == 1 && EVP_PKEY_keygen(kctx, &pkey) == 1);
    EVP_PKEY_CTX_free(kctx);
    if (!ok || !pkey) {
        if (err_out) *err_out = "Ed25519 keygen failed";
        return false;
    }
    size_t pk_len = 32;
    if (EVP_PKEY_get_raw_public_key(pkey, my_pubkey_.data(), &pk_len) != 1 || pk_len != 32) {
        EVP_PKEY_free(pkey);
        if (err_out) *err_out = "EVP_PKEY_get_raw_public_key failed";
        return false;
    }
    identity_pkey_ = pkey;
    return true;
}

bool TurbineIngest::sign_ed25519(const uint8_t* msg, size_t len, Signature64& sig_out) const {
    if (!identity_pkey_) return false;
    EVP_MD_CTX* ctx = EVP_MD_CTX_new();
    if (!ctx) return false;
    size_t sig_len = 64;
    bool ok = (EVP_DigestSignInit(ctx, nullptr, nullptr, nullptr,
                                  static_cast<EVP_PKEY*>(identity_pkey_)) == 1 &&
               EVP_DigestSign(ctx, sig_out.data(), &sig_len, msg, len) == 1 &&
               sig_len == 64);
    EVP_MD_CTX_free(ctx);
    return ok;
}

bool TurbineIngest::start(DecodedBlockCallback on_block, std::string* err_out) {
    if (running_.load()) return true;
    if (!init_identity_key(err_out)) return false;
    on_block_ = std::move(on_block);

    sock_fd_ = ::socket(AF_INET, SOCK_DGRAM, 0);
    if (sock_fd_ < 0) {
        if (err_out) *err_out = "UDP socket() failed";
        return false;
    }
    int opt = 1;
    setsockopt(sock_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    int rcvbuf = 32 * 1024 * 1024;
    setsockopt(sock_fd_, SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof(rcvbuf));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(opts_.udp_port);
    if (opts_.bind_ip.empty() || opts_.bind_ip == "0.0.0.0") {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else if (inet_pton(AF_INET, opts_.bind_ip.c_str(), &addr.sin_addr) != 1) {
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
    }

    if (::bind(sock_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(sock_fd_);
        sock_fd_ = -1;
        if (err_out) *err_out = "UDP bind() failed on port " + std::to_string(opts_.udp_port);
        return false;
    }

    socklen_t alen = sizeof(addr);
    if (::getsockname(sock_fd_, reinterpret_cast<sockaddr*>(&addr), &alen) == 0) {
        bound_port_ = ntohs(addr.sin_port);
    }

    running_.store(true);
    recv_thread_ = std::thread(&TurbineIngest::recv_loop, this);
    log::info("turbine-ingest", "Listening UDP shreds on " + opts_.bind_ip + ":" +
              std::to_string(bound_port_) + " id=" + enc::pubkey_to_b58(my_pubkey_));
    return true;
}

void TurbineIngest::stop() {
    if (!running_.exchange(false)) return;
    if (sock_fd_ >= 0) {
        ::shutdown(sock_fd_, SHUT_RDWR);
        ::close(sock_fd_);
        sock_fd_ = -1;
    }
    if (recv_thread_.joinable()) recv_thread_.join();
}

bool TurbineIngest::handle_repair_ping(const uint8_t* data, size_t len,
                                       const std::string& src_ip, uint16_t src_port) {
    if (len != kRepairPingLen || read_le32(data) != 0) return false;
    Pubkey peer_pk{};
    std::memcpy(peer_pk.data(), data + 4, 32);
    const uint8_t* token = data + 36;
    Signature64 peer_sig{};
    std::memcpy(peer_sig.data(), data + 68, 64);

    if (!consensus::verify_ed25519(peer_pk, token, 32, peer_sig)) {
        return true; // Consume invalid ping without replying.
    }

    {
        std::lock_guard<std::mutex> lk(mu_);
        stats_.repair_pings_rx++;
    }

    uint8_t preimage[kPingPongPrefixLen + 32];
    std::memcpy(preimage, kPingPongPrefix, kPingPongPrefixLen);
    std::memcpy(preimage + kPingPongPrefixLen, token, 32);
    Hash32 digest = consensus::sha256(preimage, sizeof(preimage));

    Signature64 my_sig{};
    if (!sign_ed25519(digest.data(), digest.size(), my_sig)) return true;

    // RepairProtocol::Pong = tag(7u32 LE) || from(32B) || hash(32B) || signature(64B)
    uint8_t pong[kRepairPingLen];
    write_le32(pong, 7u);
    std::memcpy(pong + 4, my_pubkey_.data(), 32);
    std::memcpy(pong + 36, digest.data(), 32);
    std::memcpy(pong + 68, my_sig.data(), 64);

    sockaddr_in dst{};
    dst.sin_family = AF_INET;
    dst.sin_port = htons(src_port);
    if (inet_pton(AF_INET, src_ip.c_str(), &dst.sin_addr) == 1) {
        ssize_t sent = ::sendto(sock_fd_, pong, sizeof(pong), 0,
                                reinterpret_cast<sockaddr*>(&dst), sizeof(dst));
        if (sent == static_cast<ssize_t>(sizeof(pong))) {
            std::lock_guard<std::mutex> lk(mu_);
            stats_.repair_pongs_tx++;
        }
    }
    if (on_ping_verified_) {
        on_ping_verified_(peer_pk, src_ip, src_port);
    }
    return true;
}

void TurbineIngest::recv_loop() {
    uint8_t buf[2048];
    auto handle_pkt = [&](size_t ulen, const sockaddr_in& src) {
        if (ulen == kRepairPingLen && read_le32(buf) == 0) {
            char ipbuf[INET_ADDRSTRLEN]{};
            inet_ntop(AF_INET, &src.sin_addr, ipbuf, sizeof(ipbuf));
            handle_repair_ping(buf, ulen, ipbuf, ntohs(src.sin_port));
            return;
        }
        // Repair responses append a 4-byte LE nonce to raw 1203B data / 1228B code shreds.
        if (ulen == kMerkleDataLen + kRepairNonceLen || ulen == kMerkleCodeLen + kRepairNonceLen) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stats_.repair_shreds_rx++;
            }
            ulen -= kRepairNonceLen;
        }
        process_raw_shred(buf, ulen);
    };

    while (running_.load()) {
        sockaddr_in src{};
        socklen_t slen = sizeof(src);
        // Block for first packet, then batch-drain up to 256 queued datagrams without syscall sleep.
        ssize_t n = ::recvfrom(sock_fd_, buf, sizeof(buf), 0,
                               reinterpret_cast<sockaddr*>(&src), &slen);
        if (n <= 0) {
            if (!running_.load()) break;
            continue;
        }
        handle_pkt(static_cast<size_t>(n), src);
        for (int i = 0; i < 256 && running_.load(); ++i) {
            slen = sizeof(src);
            n = ::recvfrom(sock_fd_, buf, sizeof(buf), MSG_DONTWAIT,
                           reinterpret_cast<sockaddr*>(&src), &slen);
            if (n <= 0) break;
            handle_pkt(static_cast<size_t>(n), src);
        }
    }
}

bool TurbineIngest::send_signed_repair(uint32_t tag, const std::string& peer_ip, uint16_t peer_port,
                                       const Pubkey& recipient_pk, uint64_t slot,
                                       std::optional<uint64_t> shred_index) {
    if (sock_fd_ < 0 || !identity_pkey_) return false;
    sockaddr_in dst{};
    dst.sin_family = AF_INET;
    dst.sin_port = htons(peer_port);
    if (inet_pton(AF_INET, peer_ip.c_str(), &dst.sin_addr) != 1) return false;

    uint64_t ts = now_ms_epoch();
    uint32_t nonce = next_nonce_.fetch_add(1);

    // Wire format (Agave 4.5.1 wincode/bincode):
    //   [tag:u32][sig:64][sender:32][recipient:32][ts:u64][nonce:u32][slot:u64][shred_index?:u64]
    // Signature covers bytes[0..4] || bytes[68..end].
    uint8_t pkt[160]{};
    size_t pkt_len = shred_index.has_value() ? 160 : 152;
    write_le32(pkt + 0, tag);
    std::memcpy(pkt + 68, my_pubkey_.data(), 32);
    std::memcpy(pkt + 100, recipient_pk.data(), 32);
    write_le64(pkt + 132, ts);
    write_le32(pkt + 140, nonce);
    write_le64(pkt + 144, slot);
    if (shred_index.has_value()) write_le64(pkt + 152, *shred_index);

    uint8_t signed_buf[96];
    std::memcpy(signed_buf, pkt, 4);
    std::memcpy(signed_buf + 4, pkt + 68, pkt_len - 68);
    Signature64 sig{};
    if (!sign_ed25519(signed_buf, 4 + (pkt_len - 68), sig)) return false;
    std::memcpy(pkt + 4, sig.data(), 64);

    ssize_t sent = ::sendto(sock_fd_, pkt, pkt_len, 0,
                            reinterpret_cast<sockaddr*>(&dst), sizeof(dst));
    if (sent == static_cast<ssize_t>(pkt_len)) {
        std::lock_guard<std::mutex> lk(mu_);
        stats_.repair_requests_sent++;
        return true;
    }
    return false;
}

bool TurbineIngest::send_repair_window_index(const std::string& peer_ip, uint16_t peer_port,
                                             const Pubkey& recipient_pk, uint64_t slot,
                                             uint32_t shred_index) {
    return send_signed_repair(8u, peer_ip, peer_port, recipient_pk, slot,
                              static_cast<uint64_t>(shred_index));
}

bool TurbineIngest::send_repair_highest_window_index(const std::string& peer_ip, uint16_t peer_port,
                                                     const Pubkey& recipient_pk, uint64_t slot,
                                                     uint32_t shred_index) {
    return send_signed_repair(9u, peer_ip, peer_port, recipient_pk, slot,
                              static_cast<uint64_t>(shred_index));
}

bool TurbineIngest::send_repair_orphan(const std::string& peer_ip, uint16_t peer_port,
                                       const Pubkey& recipient_pk, uint64_t slot) {
    return send_signed_repair(10u, peer_ip, peer_port, recipient_pk, slot, std::nullopt);
}

std::optional<BlockFinalizationCert> TurbineIngest::parse_cert_from_footer_json(
    uint64_t epoch, uint16_t shred_version, const std::string& footer_json
) {
    auto f = json::parse(footer_json, nullptr, false);
    if (!f.is_object() || !f.contains("block_final_cert") || !f["block_final_cert"].is_object()) {
        return std::nullopt;
    }
    const auto& c = f["block_final_cert"];
    BlockFinalizationCert cert;
    cert.slot = c.value("slot", 0ULL);
    cert.epoch = epoch;
    cert.shred_version = shred_version;
    if (auto bid = hex_to_arr<32>(c.value("block_id_hex", ""))) cert.block_id = *bid;
    if (auto fsig = hex_to_arr<96>(c.value("final_sig_hex", ""))) cert.final_sig = *fsig;
    if (auto fbm = enc::from_hex(c.value("final_bitmap_hex", ""))) cert.final_bitmap = std::move(*fbm);

    if (c.contains("notar_aggregate") && c["notar_aggregate"].is_object()) {
        const auto& n = c["notar_aggregate"];
        cert.has_notar = true;
        cert.fast_path = false;
        if (auto nsig = hex_to_arr<96>(n.value("sig_hex", ""))) cert.notar_sig = *nsig;
        if (auto nbm = enc::from_hex(n.value("bitmap_hex", ""))) cert.notar_bitmap = std::move(*nbm);
    } else {
        cert.has_notar = false;
        cert.fast_path = true;
    }
    return cert;
}

void TurbineIngest::try_flush_slot_runs(uint64_t slot, uint32_t trigger_idx,
                                        std::vector<DecodedBlockSlice>& out) {
    auto sit = slot_assemblies_.find(slot);
    if (sit == slot_assemblies_.end()) return;
    auto& sa = sit->second;

    auto pit = sa.pieces.find(trigger_idx);
    if (pit == sa.pieces.end()) return;

    // Walk backward to the start of the contiguous component run containing trigger_idx.
    uint32_t lo = trigger_idx;
    while (lo > 0) {
        if (sa.boundaries_done.count(lo - 1) > 0) break;
        if (sa.pieces.count(lo - 1) == 0) return; // Hole before trigger_idx.
        --lo;
    }
    // Walk forward until data_complete or last_in_slot.
    uint32_t hi = trigger_idx;
    while (true) {
        auto it = sa.pieces.find(hi);
        if (it == sa.pieces.end()) return; // Hole after trigger_idx.
        if (it->second.data_complete || it->second.last_in_slot) break;
        ++hi;
    }

    std::vector<uint8_t> combined;
    std::optional<ShredProofSlice> proof;
    for (uint32_t i = lo; i <= hi; ++i) {
        const auto& piece = sa.pieces[i];
        combined.insert(combined.end(), piece.body.begin(), piece.body.end());
        if (!proof && piece.proof) proof = piece.proof;
    }

    if (combined.empty()) {
        sa.boundaries_done.insert(hi);
        for (uint32_t i = lo; i <= hi; ++i) sa.pieces.erase(i);
        return;
    }

    char* cerr = nullptr;
    char* comp_c = qsol_decode_block_component_json(combined.data(), combined.size(), &cerr);
    if (comp_c) {
        auto cj = json::parse(comp_c, nullptr, false);
        qsol_svm_free_str(comp_c);
        qsol_svm_free_str(cerr);
        if (cj.is_object()) {
            DecodedBlockSlice slice;
            slice.slot = slot;
            slice.shred_version = opts_.shred_version;
            slice.proof_slice = proof;
            std::string ckind = cj.value("kind", "");
            if (ckind == "entry_batch") {
                slice.last_blockhash = cj.value("last_hash", "");
                if (cj.contains("raw_txs_b64") && cj["raw_txs_b64"].is_array()) {
                    for (const auto& t : cj["raw_txs_b64"]) {
                        if (t.is_string()) {
                            if (auto raw_tx = enc::from_base64(t.get<std::string>())) {
                                slice.raw_txs.push_back(std::move(*raw_tx));
                                stats_.txs_extracted++;
                            }
                        }
                    }
                }
            } else if (ckind == "block_footer_v1") {
                slice.has_footer = true;
                slice.footer_json = cj.dump();
                slice.block_cert = parse_cert_from_footer_json(opts_.epoch, opts_.shred_version, slice.footer_json);
                stats_.footers_decoded++;
            }
            stats_.blocks_decoded++;
            out.push_back(std::move(slice));
        }
        // Mark run boundary completed and free piece payloads.
        sa.boundaries_done.insert(hi);
        for (uint32_t i = lo; i <= hi; ++i) sa.pieces.erase(i);
    } else {
        static std::atomic<uint32_t> s_decode_warns{0};
        if (s_decode_warns.fetch_add(1) < 8 && !combined.empty()) {
            log::warn("turbine-ingest", "block_component decode failed slot=" + std::to_string(slot) +
                      " run=[" + std::to_string(lo) + ".." + std::to_string(hi) + "] bytes=" +
                      std::to_string(combined.size()) + " err=" + (cerr ? cerr : "unknown"));
        }
        qsol_svm_free_str(cerr);
        // Mark boundary done so malformed/partial empty padding doesn't stall forever.
        sa.boundaries_done.insert(hi);
        for (uint32_t i = lo; i <= hi; ++i) sa.pieces.erase(i);
    }
}

void TurbineIngest::prune_old_slots(uint64_t latest_slot) {
    while (slot_assemblies_.size() > 64) {
        if (slot_assemblies_.begin()->first + 64 < latest_slot) {
            slot_assemblies_.erase(slot_assemblies_.begin());
        } else {
            break;
        }
    }
}

bool TurbineIngest::process_raw_shred(const uint8_t* data, size_t len) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stats_.udp_packets_rx++;
    }
    char* err = nullptr;
    char* parsed_c = qsol_shred_parse_json(data, len, &err);
    if (!parsed_c) {
        qsol_svm_free_str(err);
        std::lock_guard<std::mutex> lk(mu_);
        stats_.shreds_rejected++;
        return false;
    }
    std::string parsed_str(parsed_c);
    qsol_svm_free_str(parsed_c);
    qsol_svm_free_str(err);

    auto j = json::parse(parsed_str, nullptr, false);
    if (!j.is_object()) return false;

    uint64_t slot = j.value("slot", 0ULL);
    uint32_t fec = j.value("fec_set_index", 0U);
    uint32_t idx = j.value("index", 0U);
    std::string kind = j.value("kind", "");
    std::string key = std::to_string(slot) + ":" + std::to_string(fec);

    std::vector<DecodedBlockSlice> ready;
    {
        std::lock_guard<std::mutex> lk(mu_);
        stats_.shreds_parsed++;
        if (slot > stats_.max_slot_seen) stats_.max_slot_seen = slot;

        if (buckets_.size() >= opts_.max_buffered_fec_sets && buckets_.count(key) == 0) {
            buckets_.erase(buckets_.begin());
        }
        auto& b = buckets_[key];
        b.slot = slot;
        b.fec_set_index = fec;
        b.num_data = j.value("num_data_shreds", static_cast<uint16_t>(32));
        b.num_coding = j.value("num_coding_shreds", static_cast<uint16_t>(32));

        auto raw_shard = enc::from_base64(j.value("erasure_shard_b64", ""));
        if (!raw_shard) return false;

        if (kind == "data") {
            ShredProofSlice sp;
            sp.slot = slot;
            sp.fec_set_index = fec;
            sp.shred_index = (idx >= fec) ? (idx - fec) : idx;
            sp.num_leaves = b.num_data + b.num_coding;
            if (auto leaf = enc::from_base64(j.value("merkle_leaf_b64", ""))) {
                sp.payload = std::move(*leaf);
            }
            if (j.contains("merkle_proof_hex") && j["merkle_proof_hex"].is_array()) {
                for (const auto& item : j["merkle_proof_hex"]) {
                    if (!item.is_string()) continue;
                    if (auto h = hex_to_arr<20>(item.get<std::string>())) {
                        sp.merkle_branch.push_back({*h});
                    }
                }
            }
            if (auto ch = hex_to_arr<32>(j.value("chained_merkle_root_hex", ""))) {
                std::memcpy(sp.prev_fec_root.data(), ch->data(), 20);
                sp.has_prev_root = true;
            }
            if (auto sig = hex_to_arr<64>(j.value("signature_hex", ""))) {
                sp.leader_signature = *sig;
            }
            if (leader_lookup_) {
                if (auto lpk = leader_lookup_(slot)) sp.leader_pubkey = *lpk;
            }
            if (!sp.payload.empty() && !sp.merkle_branch.empty()) {
                sp.expected_root = compute_root_from_branch(sp.payload, sp.shred_index, sp.merkle_branch);
            }
            if (!b.sample_proof.has_value()) b.sample_proof = sp;

            b.data_shreds[idx] = std::move(*raw_shard);
            bool data_complete = j.value("data_complete", false);
            bool last_in_slot = j.value("last_in_slot", false);
            if (last_in_slot) b.is_last_in_slot = true;

            auto& sa = slot_assemblies_[slot];
            if (!sa.has_highest || idx > sa.highest_idx) {
                sa.highest_idx = idx;
                sa.has_highest = true;
            }
            if (last_in_slot) {
                sa.has_last_in_slot = true;
                sa.last_shred_idx = idx;
            }
            if (sa.seen_indices.insert(idx).second) {
                if (auto body = enc::from_base64(j.value("body_b64", ""))) {
                    DataPiece piece;
                    piece.body = std::move(*body);
                    piece.data_complete = data_complete;
                    piece.last_in_slot = last_in_slot;
                    piece.proof = std::move(sp);
                    sa.pieces[idx] = std::move(piece);
                    try_flush_slot_runs(slot, idx, ready);
                }
            }
            prune_old_slots(stats_.max_slot_seen);
        } else if (kind == "code") {
            uint32_t pos = j.value("position", 0U);
            b.coding_shreds[pos] = std::move(*raw_shard);
        }

        maybe_recover_fec_set(key, b);
    }

    if (on_block_) {
        for (const auto& s : ready) on_block_(s);
    }
    return true;
}

void TurbineIngest::maybe_recover_fec_set(const std::string& /*key*/, FecBucket& b) {
    if (b.num_data == 0 || b.num_coding == 0) return;
    if (b.data_shreds.size() >= b.num_data) return;
    if (b.data_shreds.size() + b.coding_shreds.size() < b.num_data) return;

    json shards = json::array();
    for (uint32_t i = 0; i < b.num_data; ++i) {
        auto it = b.data_shreds.find(b.fec_set_index + i);
        if (it != b.data_shreds.end()) shards.push_back(enc::to_base64(it->second.data(), it->second.size()));
        else shards.push_back(nullptr);
    }
    for (uint32_t i = 0; i < b.num_coding; ++i) {
        auto it = b.coding_shreds.find(i);
        if (it != b.coding_shreds.end()) shards.push_back(enc::to_base64(it->second.data(), it->second.size()));
        else shards.push_back(nullptr);
    }
    std::string req = json{{"num_data", b.num_data}, {"num_coding", b.num_coding}, {"shards_b64", shards}}.dump();
    char* err = nullptr;
    char* rec_c = qsol_fec_recover_json(req.c_str(), &err);
    if (rec_c) {
        auto rj = json::parse(rec_c, nullptr, false);
        qsol_svm_free_str(rec_c);
        qsol_svm_free_str(err);
        if (rj.is_object() && rj.contains("data_shards_b64") && rj["data_shards_b64"].is_array()) {
            for (size_t i = 0; i < rj["data_shards_b64"].size(); ++i) {
                uint32_t sidx = b.fec_set_index + static_cast<uint32_t>(i);
                if (b.data_shreds.count(sidx) == 0 && rj["data_shards_b64"][i].is_string()) {
                    if (auto bytes = enc::from_base64(rj["data_shards_b64"][i].get<std::string>())) {
                        b.data_shreds[sidx] = std::move(*bytes);
                    }
                }
            }
            stats_.fec_sets_recovered++;
        }
    } else {
        qsol_svm_free_str(err);
    }
}

std::vector<uint32_t> TurbineIngest::missing_data_indices(uint64_t slot, size_t max_count) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<uint32_t> out;
    auto it = slot_assemblies_.find(slot);
    if (it == slot_assemblies_.end() || !it->second.has_highest) return out;
    const auto& sa = it->second;
    uint32_t limit = sa.has_last_in_slot ? sa.last_shred_idx : sa.highest_idx;
    for (uint32_t i = 0; i <= limit && out.size() < max_count; ++i) {
        if (sa.seen_indices.count(i) == 0) out.push_back(i);
    }
    return out;
}

uint32_t TurbineIngest::highest_data_index_seen(uint64_t slot) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = slot_assemblies_.find(slot);
    if (it == slot_assemblies_.end() || !it->second.has_highest) return 0;
    return it->second.highest_idx;
}

uint64_t TurbineIngest::max_slot_seen() const {
    std::lock_guard<std::mutex> lk(mu_);
    return stats_.max_slot_seen;
}

bool TurbineIngest::slot_has_last_shred(uint64_t slot) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = slot_assemblies_.find(slot);
    return it != slot_assemblies_.end() && it->second.has_last_in_slot;
}

TurbineIngestStats TurbineIngest::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    return stats_;
}

} // namespace qsol
