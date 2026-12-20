#include "relay/gossip_client.hpp"

#include <arpa/inet.h>
#include <chrono>
#include <cstring>
#include <netdb.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <openssl/evp.h>

#include "consensus/consensus.hpp"
#include "core/config.hpp"
#include "core/encoding.hpp"
#include "core/log.hpp"

namespace qsol {

namespace {

constexpr const char kPingPongPrefix[] = "SOLANA_PING_PONG";
constexpr size_t kPingPongPrefixLen = 16;

constexpr uint8_t kSocketTagGossip = 0;
constexpr uint8_t kSocketTagServeRepair = 4;
constexpr uint8_t kSocketTagTvu = 10;

uint64_t now_ms_sys() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count());
}

void put_u16_le(std::vector<uint8_t>& v, uint16_t x) {
    v.push_back(static_cast<uint8_t>(x & 0xFFu));
    v.push_back(static_cast<uint8_t>((x >> 8) & 0xFFu));
}
void put_u32_le(std::vector<uint8_t>& v, uint32_t x) {
    for (int i = 0; i < 4; ++i) v.push_back(static_cast<uint8_t>((x >> (8 * i)) & 0xFFu));
}
void put_u64_le(std::vector<uint8_t>& v, uint64_t x) {
    for (int i = 0; i < 8; ++i) v.push_back(static_cast<uint8_t>((x >> (8 * i)) & 0xFFu));
}
void put_leb128(std::vector<uint8_t>& v, uint64_t x) {
    do {
        uint8_t b = static_cast<uint8_t>(x & 0x7Fu);
        x >>= 7;
        if (x != 0) b |= 0x80u;
        v.push_back(b);
    } while (x != 0);
}
void put_short_u16(std::vector<uint8_t>& v, uint16_t x) {
    put_leb128(v, x);
}

bool get_u16_le(const uint8_t* d, size_t n, size_t& pos, uint16_t& out) {
    if (pos + 2 > n) return false;
    std::memcpy(&out, d + pos, 2);
    pos += 2;
    return true;
}
bool get_u32_le(const uint8_t* d, size_t n, size_t& pos, uint32_t& out) {
    if (pos + 4 > n) return false;
    std::memcpy(&out, d + pos, 4);
    pos += 4;
    return true;
}
bool get_u64_le(const uint8_t* d, size_t n, size_t& pos, uint64_t& out) {
    if (pos + 8 > n) return false;
    std::memcpy(&out, d + pos, 8);
    pos += 8;
    return true;
}
bool get_leb128(const uint8_t* d, size_t n, size_t& pos, uint64_t& out) {
    out = 0;
    unsigned shift = 0;
    for (int i = 0; i < 10; ++i) {
        if (pos >= n) return false;
        uint8_t b = d[pos++];
        if (shift >= 64) return false;
        out |= static_cast<uint64_t>(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0) return true;
        shift += 7;
    }
    return false;
}

bool resolve_ipv4(const std::string& host, uint16_t port, sockaddr_in& out) {
    std::memset(&out, 0, sizeof(out));
    out.sin_family = AF_INET;
    out.sin_port = htons(port);
    if (inet_pton(AF_INET, host.c_str(), &out.sin_addr) == 1) return true;
    struct addrinfo hints{};
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_DGRAM;
    struct addrinfo* res = nullptr;
    if (getaddrinfo(host.c_str(), nullptr, &hints, &res) != 0 || !res) return false;
    out.sin_addr = reinterpret_cast<sockaddr_in*>(res->ai_addr)->sin_addr;
    freeaddrinfo(res);
    return true;
}

} // namespace

GossipClient::GossipClient(Options opts) : opts_(std::move(opts)) {
    outset_ms_ = now_ms_sys() * 1000ULL;
}

GossipClient::~GossipClient() {
    stop();
    if (identity_pkey_) {
        EVP_PKEY_free(static_cast<EVP_PKEY*>(identity_pkey_));
        identity_pkey_ = nullptr;
    }
}

bool GossipClient::init_identity_key(std::string* err_out) {
    if (identity_pkey_) return true;
    EVP_PKEY_CTX* kctx = EVP_PKEY_CTX_new_id(EVP_PKEY_ED25519, nullptr);
    if (!kctx) { if (err_out) *err_out = "ED25519 ctx failed"; return false; }
    EVP_PKEY* pkey = nullptr;
    bool ok = (EVP_PKEY_keygen_init(kctx) == 1 && EVP_PKEY_keygen(kctx, &pkey) == 1);
    EVP_PKEY_CTX_free(kctx);
    if (!ok || !pkey) { if (err_out) *err_out = "ED25519 keygen failed"; return false; }
    size_t len = 32;
    if (EVP_PKEY_get_raw_public_key(pkey, my_pubkey_.data(), &len) != 1 || len != 32) {
        EVP_PKEY_free(pkey);
        return false;
    }
    identity_pkey_ = pkey;
    return true;
}

bool GossipClient::sign_ed25519(const uint8_t* msg, size_t len, Signature64& sig_out) const {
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

std::vector<uint8_t> GossipClient::build_contact_info_value() const {
    // CrdsData::ContactInfo (tag = 11u32 LE) matching agave/v4.5.1/gossip/src/contact_info.rs.
    std::vector<uint8_t> data;
    put_u32_le(data, 11u);
    data.insert(data.end(), my_pubkey_.begin(), my_pubkey_.end());
    put_leb128(data, now_ms_sys()); // wallclock
    put_u64_le(data, outset_ms_);
    put_u16_le(data, opts_.shred_version);

    // solana_version::v4::SerializedVersion (4.5.1 stable, client=Agave=3)
    put_leb128(data, 4);          // major
    put_leb128(data, 5);          // packed_minor (stable tag=0 << 14 | 5)
    put_leb128(data, 1);          // patch
    put_u32_le(data, 0);          // commit
    put_u32_le(data, 1114245175); // feature_set (Agave 4.5.1)
    put_leb128(data, 3);          // client (Agave)

    // addrs: Vec<IpAddr, ShortU16>
    in_addr ip4{};
    if (opts_.advertise_ip.empty() || inet_pton(AF_INET, opts_.advertise_ip.c_str(), &ip4) != 1) {
        inet_pton(AF_INET, "0.0.0.0", &ip4);
    }
    put_short_u16(data, 1);
    put_u32_le(data, 0); // IpAddr::V4
    const auto* ipb = reinterpret_cast<const uint8_t*>(&ip4.s_addr);
    data.insert(data.end(), ipb, ipb + 4);

    // sockets sorted ascending by port with relative offset encoding.
    struct SE { uint8_t key; uint16_t port; };
    std::vector<SE> ses;
    if (opts_.tvu_port > 0) ses.push_back({kSocketTagTvu, opts_.tvu_port});
    if (opts_.gossip_port > 0) ses.push_back({kSocketTagGossip, opts_.gossip_port});
    if (opts_.tvu_port > 0 && opts_.gossip_port > 0 && ses[0].port > ses[1].port) {
        std::swap(ses[0], ses[1]);
    }
    put_short_u16(data, static_cast<uint16_t>(ses.size()));
    uint16_t prev = 0;
    for (const auto& se : ses) {
        data.push_back(se.key);
        data.push_back(0); // addr index 0
        put_leb128(data, static_cast<uint16_t>(se.port - prev));
        prev = se.port;
    }
    put_short_u16(data, 0); // extensions empty

    Signature64 sig{};
    sign_ed25519(data.data(), data.size(), sig);

    std::vector<uint8_t> val;
    val.reserve(64 + data.size());
    val.insert(val.end(), sig.begin(), sig.end());
    val.insert(val.end(), data.begin(), data.end());
    return val;
}

std::vector<uint8_t> GossipClient::build_pull_request() const {
    // Protocol::PullRequest (tag = 0u32 LE) + CrdsFilter (mask_bits=8 satisfies
    // MIN_PULL_REQUEST_MASK_BITS sanitize floor) + CrdsValue(ContactInfo).
    static std::atomic<uint64_t> s_round{0};
    uint64_t prefix = s_round.fetch_add(1) & 0xFFULL;
    constexpr uint32_t kMaskBits = 8u;
    uint64_t mask = (~0ULL >> kMaskBits) | (prefix << (64u - kMaskBits));

    std::vector<uint8_t> pkt;
    put_u32_le(pkt, 0u);
    // Bloom<Hash>: keys Vec<u64> (1 seed key), bv::BitVec<u64> ([has_bits=1][len_words][words][bit_len]), num_bits_set=0.
    put_u64_le(pkt, 1);
    put_u64_le(pkt, now_ms_sys());
    pkt.push_back(1);
    put_u64_le(pkt, 16); // 16 x u64 words = 1024 bits
    for (int i = 0; i < 16; ++i) put_u64_le(pkt, 0ULL);
    put_u64_le(pkt, 1024);
    put_u64_le(pkt, 0);
    // CrdsFilter: mask (u64 LE), mask_bits (u32 LE)
    put_u64_le(pkt, mask);
    put_u32_le(pkt, kMaskBits);

    auto cv = build_contact_info_value();
    pkt.insert(pkt.end(), cv.begin(), cv.end());
    return pkt;
}

void GossipClient::handle_ping(const uint8_t* data, size_t len, const std::string& ip, uint16_t port) {
    // Protocol::PingMessage (tag = 4u32 LE) || from(32) || token(32) || sig(64) = 132B.
    if (len != 132) return;
    Pubkey peer_pk{};
    std::memcpy(peer_pk.data(), data + 4, 32);
    const uint8_t* token = data + 36;
    Signature64 peer_sig{};
    std::memcpy(peer_sig.data(), data + 68, 64);
    if (!consensus::verify_ed25519(peer_pk, token, 32, peer_sig)) return;

    {
        std::lock_guard<std::mutex> lk(mu_);
        stats_.pings_rx++;
    }

    uint8_t pre[kPingPongPrefixLen + 32];
    std::memcpy(pre, kPingPongPrefix, kPingPongPrefixLen);
    std::memcpy(pre + kPingPongPrefixLen, token, 32);
    Hash32 digest = consensus::sha256(pre, sizeof(pre));

    Signature64 my_sig{};
    if (!sign_ed25519(digest.data(), digest.size(), my_sig)) return;

    std::vector<uint8_t> pong;
    pong.reserve(132);
    put_u32_le(pong, 5u); // Protocol::PongMessage
    pong.insert(pong.end(), my_pubkey_.begin(), my_pubkey_.end());
    pong.insert(pong.end(), digest.begin(), digest.end());
    pong.insert(pong.end(), my_sig.begin(), my_sig.end());

    sockaddr_in dst{};
    if (resolve_ipv4(ip, port, dst)) {
        if (::sendto(sock_fd_, pong.data(), pong.size(), 0,
                     reinterpret_cast<sockaddr*>(&dst), sizeof(dst)) == 132) {
            std::lock_guard<std::mutex> lk(mu_);
            stats_.pongs_tx++;
        }
    }
}

bool GossipClient::skip_or_parse_crds_data(const uint8_t* d, size_t n, size_t& pos,
                                           uint16_t expected_shred_ver,
                                           GossipPeerInfo* out_peer, bool* got_peer) {
    *got_peer = false;
    uint32_t tag = 0;
    if (!get_u32_le(d, n, pos, tag)) return false;
    if (tag != 11u) {
        // Non-ContactInfo CRDS variant inside packet: bail safely without failing socket loop.
        return false;
    }
    if (pos + 32 > n) return false;
    GossipPeerInfo info;
    std::memcpy(info.pubkey.data(), d + pos, 32);
    pos += 32;
    uint64_t wallclock = 0, outset = 0;
    uint16_t shred_ver = 0;
    if (!get_leb128(d, n, pos, wallclock)) return false;
    if (!get_u64_le(d, n, pos, outset)) return false;
    if (!get_u16_le(d, n, pos, shred_ver)) return false;
    info.wallclock = wallclock;
    info.shred_version = shred_ver;
    // Skip SerializedVersion: 3x leb128 + 2x u32 + 1x leb128.
    uint64_t tmp = 0;
    uint32_t t32 = 0;
    if (!get_leb128(d, n, pos, tmp) || !get_leb128(d, n, pos, tmp) ||
        !get_leb128(d, n, pos, tmp) || !get_u32_le(d, n, pos, t32) ||
        !get_u32_le(d, n, pos, t32) || !get_leb128(d, n, pos, tmp)) {
        return false;
    }
    uint64_t n_addrs = 0;
    if (!get_leb128(d, n, pos, n_addrs) || n_addrs > 16) return false;
    std::vector<std::string> addrs;
    addrs.reserve(static_cast<size_t>(n_addrs));
    for (uint64_t i = 0; i < n_addrs; ++i) {
        uint32_t iptag = 0;
        if (!get_u32_le(d, n, pos, iptag)) return false;
        if (iptag == 0) {
            if (pos + 4 > n) return false;
            char ipbuf[INET_ADDRSTRLEN]{};
            inet_ntop(AF_INET, d + pos, ipbuf, sizeof(ipbuf));
            addrs.emplace_back(ipbuf);
            pos += 4;
        } else if (iptag == 1) {
            if (pos + 16 > n) return false;
            addrs.emplace_back("");
            pos += 16;
        } else {
            return false;
        }
    }
    uint64_t n_socks = 0;
    if (!get_leb128(d, n, pos, n_socks) || n_socks > 32) return false;
    uint16_t cur_port = 0;
    for (uint64_t i = 0; i < n_socks; ++i) {
        if (pos + 2 > n) return false;
        uint8_t key = d[pos++];
        uint8_t idx = d[pos++];
        uint64_t off = 0;
        if (!get_leb128(d, n, pos, off)) return false;
        cur_port = static_cast<uint16_t>(cur_port + off);
        if (idx >= addrs.size() || addrs[idx].empty()) continue;
        if (key == kSocketTagGossip) { info.gossip_ip = addrs[idx]; info.gossip_port = cur_port; }
        else if (key == kSocketTagServeRepair) { info.repair_ip = addrs[idx]; info.repair_port = cur_port; }
        else if (key == kSocketTagTvu) { info.tvu_ip = addrs[idx]; info.tvu_port = cur_port; }
    }
    uint64_t n_ext = 0;
    if (!get_leb128(d, n, pos, n_ext) || n_ext > 16) return false;
    for (uint64_t i = 0; i < n_ext; ++i) {
        if (pos >= n) return false;
        pos++; // type
        uint64_t elen = 0;
        if (!get_leb128(d, n, pos, elen) || pos + elen > n) return false;
        pos += static_cast<size_t>(elen);
    }
    if (expected_shred_ver == 0 || info.shred_version == expected_shred_ver) {
        *out_peer = std::move(info);
        *got_peer = true;
    }
    return true;
}

void GossipClient::parse_crds_batch(const uint8_t* data, size_t len, size_t offset) {
    size_t pos = offset;
    uint64_t count = 0;
    if (!get_u64_le(data, len, pos, count) || count > 64) return;
    for (uint64_t i = 0; i < count; ++i) {
        if (pos + 64 > len) break;
        pos += 64; // signature
        GossipPeerInfo info;
        bool got = false;
        if (!skip_or_parse_crds_data(data, len, pos, opts_.shred_version, &info, &got)) break;
        if (got && (!info.repair_ip.empty() || !info.gossip_ip.empty())) {
            std::string key = enc::pubkey_to_b58(info.pubkey);
            bool is_new = false;
            {
                std::lock_guard<std::mutex> lk(mu_);
                is_new = (peers_.count(key) == 0);
                if (is_new && peers_.size() >= 16384) {
                    peers_.erase(peers_.begin());
                }
                peers_[key] = info;
                stats_.peers_discovered = peers_.size();
            }
            if (is_new && on_peer_) on_peer_(info);
        }
    }
}

bool GossipClient::start(GossipPeerCallback on_peer, std::string* err_out) {
    if (running_.load()) return true;
    if (opts_.entrypoints.empty()) return true;
    if (!init_identity_key(err_out)) return false;
    on_peer_ = std::move(on_peer);

    sock_fd_ = ::socket(AF_INET, SOCK_DGRAM, 0);
    if (sock_fd_ < 0) { if (err_out) *err_out = "gossip UDP socket failed"; return false; }
    int opt = 1;
    setsockopt(sock_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    int rcv = 4 * 1024 * 1024;
    setsockopt(sock_fd_, SOL_SOCKET, SO_RCVBUF, &rcv, sizeof(rcv));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(opts_.gossip_port);
    addr.sin_addr.s_addr = INADDR_ANY;
    if (::bind(sock_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(sock_fd_);
        sock_fd_ = -1;
        if (err_out) *err_out = "gossip UDP bind failed on port " + std::to_string(opts_.gossip_port);
        return false;
    }

    running_.store(true);
    recv_thread_ = std::thread(&GossipClient::recv_loop, this);
    pull_thread_ = std::thread(&GossipClient::pull_loop, this);
    log::info("gossip", "Started standalone CRDS gossip leaf on :" + std::to_string(opts_.gossip_port) +
              " tvu=" + std::to_string(opts_.tvu_port) +
              " entrypoints=" + std::to_string(opts_.entrypoints.size()));
    return true;
}

void GossipClient::stop() {
    if (!running_.exchange(false)) return;
    if (sock_fd_ >= 0) {
        ::shutdown(sock_fd_, SHUT_RDWR);
        ::close(sock_fd_);
        sock_fd_ = -1;
    }
    if (recv_thread_.joinable()) recv_thread_.join();
    if (pull_thread_.joinable()) pull_thread_.join();
}

void GossipClient::recv_loop() {
    uint8_t buf[2048];
    while (running_.load()) {
        sockaddr_in src{};
        socklen_t slen = sizeof(src);
        ssize_t n = ::recvfrom(sock_fd_, buf, sizeof(buf), 0,
                               reinterpret_cast<sockaddr*>(&src), &slen);
        if (n <= 4) {
            if (!running_.load()) break;
            continue;
        }
        size_t ulen = static_cast<size_t>(n);
        uint32_t tag = 0;
        std::memcpy(&tag, buf, 4);
        {
            std::lock_guard<std::mutex> lk(mu_);
            stats_.packets_rx++;
        }
        if (tag == 4u) {
            char ipbuf[INET_ADDRSTRLEN]{};
            inet_ntop(AF_INET, &src.sin_addr, ipbuf, sizeof(ipbuf));
            handle_ping(buf, ulen, ipbuf, ntohs(src.sin_port));
        } else if (tag == 1u || tag == 2u) {
            if (tag == 1u) {
                std::lock_guard<std::mutex> lk(mu_);
                stats_.pull_responses_rx++;
            }
            // PullResponse / PushMessage: [tag:u32][from:32][Vec<CrdsValue>]
            if (ulen > 44) parse_crds_batch(buf, ulen, 36);
        }
    }
}

void GossipClient::pull_loop() {
    size_t rr = 0;
    while (running_.load()) {
        auto pkt = build_pull_request();
        for (const auto& ep : opts_.entrypoints) {
            std::string host;
            uint16_t port = 8001;
            if (!parse_host_port(ep, host, port)) continue;
            sockaddr_in dst{};
            if (resolve_ipv4(host, port, dst)) {
                if (::sendto(sock_fd_, pkt.data(), pkt.size(), 0,
                             reinterpret_cast<sockaddr*>(&dst), sizeof(dst)) > 0) {
                    std::lock_guard<std::mutex> lk(mu_);
                    stats_.pulls_tx++;
                }
            }
        }
        // Also pull from 2 discovered gossip peers per cycle.
        std::vector<GossipPeerInfo> snap = peers();
        for (size_t k = 0; k < 2 && !snap.empty(); ++k) {
            const auto& p = snap[(rr++) % snap.size()];
            if (p.gossip_ip.empty() || p.gossip_port == 0) continue;
            sockaddr_in dst{};
            if (resolve_ipv4(p.gossip_ip, p.gossip_port, dst)) {
                ::sendto(sock_fd_, pkt.data(), pkt.size(), 0,
                         reinterpret_cast<sockaddr*>(&dst), sizeof(dst));
            }
        }
        for (int i = 0; i < 50 && running_.load(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }
}

GossipStats GossipClient::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    return stats_;
}

std::vector<GossipPeerInfo> GossipClient::peers() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<GossipPeerInfo> out;
    out.reserve(peers_.size());
    for (const auto& [_, p] : peers_) out.push_back(p);
    return out;
}

} // namespace qsol
