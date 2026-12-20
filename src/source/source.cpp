#include "source/source.hpp"

#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <fstream>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sstream>
#include <sys/socket.h>
#include <sys/time.h>
#include <thread>
#include <unistd.h>

#include <nlohmann/json.hpp>
#include <openssl/ssl.h>
#include <openssl/x509v3.h>

#include "core/encoding.hpp"
#include "core/log.hpp"

namespace qsol {

using json = nlohmann::json;

namespace {

bool write_all_fd(int fd, const void* buf, size_t len) {
    const auto* p = static_cast<const uint8_t*>(buf);
    int flags = 0;
#ifdef MSG_NOSIGNAL
    flags |= MSG_NOSIGNAL;
#endif
    while (len > 0) {
        ssize_t n = ::send(fd, p, len, flags);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        p += n;
        len -= static_cast<size_t>(n);
    }
    return true;
}

bool read_all_fd(int fd, void* buf, size_t len) {
    auto* p = static_cast<uint8_t*>(buf);
    while (len > 0) {
        ssize_t n = ::recv(fd, p, len, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        p += n;
        len -= static_cast<size_t>(n);
    }
    return true;
}

bool is_ip_literal(const std::string& host) {
    in_addr v4{};
    in6_addr v6{};
    return inet_pton(AF_INET, host.c_str(), &v4) == 1 ||
           inet_pton(AF_INET6, host.c_str(), &v6) == 1;
}

bool write_frame(int fd, SSL* ssl, const std::string& payload) {
    uint32_t net_len = htonl(static_cast<uint32_t>(payload.size()));
    if (ssl) {
        if (SSL_write(ssl, &net_len, 4) != 4) return false;
        size_t off = 0;
        while (off < payload.size()) {
            int n = SSL_write(ssl, payload.data() + off, static_cast<int>(payload.size() - off));
            if (n <= 0) return false;
            off += static_cast<size_t>(n);
        }
        return true;
    }
    return write_all_fd(fd, &net_len, 4) && write_all_fd(fd, payload.data(), payload.size());
}

bool read_frame(int fd, SSL* ssl, std::string& out) {
    uint32_t net_len = 0;
    if (ssl) {
        int got = 0;
        auto* lp = reinterpret_cast<uint8_t*>(&net_len);
        while (got < 4) {
            int n = SSL_read(ssl, lp + got, 4 - got);
            if (n <= 0) return false;
            got += n;
        }
    } else {
        if (!read_all_fd(fd, &net_len, 4)) return false;
    }
    uint32_t len = ntohl(net_len);
    if (len > 16U * 1024U * 1024U) return false;
    out.resize(len);
    if (ssl) {
        size_t off = 0;
        while (off < len) {
            int n = SSL_read(ssl, out.data() + off, static_cast<int>(len - off));
            if (n <= 0) return false;
            off += static_cast<size_t>(n);
        }
        return true;
    }
    return read_all_fd(fd, out.data(), len);
}

bool parse_url(const std::string& url, bool& use_tls, std::string& host, uint16_t& port) {
    std::string rest = url;
    if (rest.rfind("tls://", 0) == 0) {
        use_tls = true;
        rest = rest.substr(6);
    } else if (rest.rfind("tcp://", 0) == 0) {
        use_tls = false;
        rest = rest.substr(6);
    } else {
        use_tls = true;
    }
    auto pos = rest.rfind(':');
    if (pos == std::string::npos) return false;
    host = rest.substr(0, pos);
    if (host.size() >= 2 && host.front() == '[' && host.back() == ']') {
        host = host.substr(1, host.size() - 2);
    }
    if (host.empty()) return false;
    try {
        int p = std::stoi(rest.substr(pos + 1));
        if (p <= 0 || p > 65535) return false;
        port = static_cast<uint16_t>(p);
    } catch (...) {
        return false;
    }
    return true;
}

template <size_t N>
std::optional<std::array<uint8_t, N>> hex_fixed(const json& obj, const char* key) {
    if (!obj.contains(key) || !obj[key].is_string()) return std::nullopt;
    auto v = enc::from_hex(obj[key].get<std::string>());
    if (!v || v->size() != N) return std::nullopt;
    std::array<uint8_t, N> out{};
    std::memcpy(out.data(), v->data(), N);
    return out;
}

} // namespace

std::string serialize_tx_bundle_frame(const FinalizedTxBundle& b) {
    json j;
    j["type"] = "tx_slice";
    j["slot"] = b.slot;
    j["unix_timestamp"] = b.unix_timestamp;
    j["epoch"] = b.epoch;
    j["block_id_hex"] = enc::to_hex(b.block_id.data(), 32);
    j["raw_tx_b64"] = enc::to_base64(b.raw_tx.data(), b.raw_tx.size());
    if (b.shred_proof) {
        const auto& sp = *b.shred_proof;
        json br = json::array();
        for (const auto& n : sp.merkle_branch) br.push_back(enc::to_hex(n.hash.data(), 20));
        j["shred_proof"] = {
            {"slot", sp.slot},
            {"fec_set_index", sp.fec_set_index},
            {"shred_index", sp.shred_index},
            {"num_leaves", sp.num_leaves},
            {"payload_b64", enc::to_base64(sp.payload.data(), sp.payload.size())},
            {"merkle_branch_hex", br},
            {"expected_root_hex", enc::to_hex(sp.expected_root.data(), 20)},
            {"has_prev_root", sp.has_prev_root},
            {"prev_fec_root_hex", enc::to_hex(sp.prev_fec_root.data(), 20)},
            {"leader_pubkey_hex", enc::to_hex(sp.leader_pubkey.data(), 32)},
            {"leader_signature_hex", enc::to_hex(sp.leader_signature.data(), 64)},
        };
    }
    if (b.block_cert) {
        const auto& c = *b.block_cert;
        j["block_cert"] = {
            {"slot", c.slot},
            {"block_id_hex", enc::to_hex(c.block_id.data(), 32)},
            {"epoch", c.epoch},
            {"shred_version", c.shred_version},
            {"final_sig_hex", enc::to_hex(c.final_sig.data(), 96)},
            {"final_bitmap_hex", enc::to_hex(c.final_bitmap.data(), c.final_bitmap.size())},
            {"has_notar", c.has_notar},
            {"notar_sig_hex", enc::to_hex(c.notar_sig.data(), 96)},
            {"notar_bitmap_hex", enc::to_hex(c.notar_bitmap.data(), c.notar_bitmap.size())},
            {"fast_path", c.fast_path},
        };
    }
    return j.dump();
}

std::optional<FinalizedTxBundle> deserialize_tx_bundle_frame(const std::string& json_line) {
    auto j = json::parse(json_line, nullptr, false);
    if (!j.is_object()) return std::nullopt;
    FinalizedTxBundle b;
    b.slot = j.value("slot", 0ULL);
    b.unix_timestamp = j.value("unix_timestamp", 0LL);
    b.epoch = j.value("epoch", 0ULL);
    if (auto bid = hex_fixed<32>(j, "block_id_hex")) b.block_id = *bid;
    if (auto raw = enc::from_base64(j.value("raw_tx_b64", ""))) b.raw_tx = std::move(*raw);

    if (j.contains("shred_proof") && j["shred_proof"].is_object()) {
        const auto& s = j["shred_proof"];
        ShredProofSlice sp;
        sp.slot = s.value("slot", 0ULL);
        sp.fec_set_index = s.value("fec_set_index", 0U);
        sp.shred_index = s.value("shred_index", 0U);
        sp.num_leaves = s.value("num_leaves", 64U);
        if (auto p = enc::from_base64(s.value("payload_b64", ""))) sp.payload = std::move(*p);
        if (s.contains("merkle_branch_hex") && s["merkle_branch_hex"].is_array()) {
            for (const auto& item : s["merkle_branch_hex"]) {
                if (!item.is_string()) continue;
                auto hv = enc::from_hex(item.get<std::string>());
                if (hv && hv->size() == 20) {
                    MerkleProofNode node;
                    std::memcpy(node.hash.data(), hv->data(), 20);
                    sp.merkle_branch.push_back(node);
                }
            }
        }
        if (auto r = hex_fixed<20>(s, "expected_root_hex")) sp.expected_root = *r;
        sp.has_prev_root = s.value("has_prev_root", false);
        if (auto pr = hex_fixed<20>(s, "prev_fec_root_hex")) sp.prev_fec_root = *pr;
        if (auto lp = hex_fixed<32>(s, "leader_pubkey_hex")) sp.leader_pubkey = *lp;
        if (auto ls = hex_fixed<64>(s, "leader_signature_hex")) sp.leader_signature = *ls;
        b.shred_proof = std::move(sp);
    }

    if (j.contains("block_cert") && j["block_cert"].is_object()) {
        const auto& c = j["block_cert"];
        BlockFinalizationCert cert;
        cert.slot = c.value("slot", 0ULL);
        if (auto bid = hex_fixed<32>(c, "block_id_hex")) cert.block_id = *bid;
        cert.epoch = c.value("epoch", 0ULL);
        cert.shred_version = c.value("shred_version", static_cast<uint16_t>(50093));
        if (auto fs = hex_fixed<96>(c, "final_sig_hex")) cert.final_sig = *fs;
        if (auto fb = enc::from_hex(c.value("final_bitmap_hex", ""))) cert.final_bitmap = std::move(*fb);
        cert.has_notar = c.value("has_notar", false);
        if (auto ns = hex_fixed<96>(c, "notar_sig_hex")) cert.notar_sig = *ns;
        if (auto nb = enc::from_hex(c.value("notar_bitmap_hex", ""))) cert.notar_bitmap = std::move(*nb);
        cert.fast_path = c.value("fast_path", false);
        b.block_cert = std::move(cert);
    }
    return b;
}

std::string serialize_dirty_alert_frame(const DirtyWriteAlert& a) {
    json pks = json::array();
    for (const auto& pk : a.dirty_pubkeys) pks.push_back(enc::pubkey_to_b58(pk));
    return json{
        {"type", "dirty_alert"},
        {"slot", a.slot},
        {"signature", enc::sig_to_b58(a.signature)},
        {"dirty_pubkeys", pks},
    }.dump();
}

std::optional<DirtyWriteAlert> deserialize_dirty_alert_frame(const std::string& json_line) {
    auto j = json::parse(json_line, nullptr, false);
    if (!j.is_object() || j.value("type", "") != "dirty_alert") return std::nullopt;
    DirtyWriteAlert a;
    a.slot = j.value("slot", 0ULL);
    if (auto s = enc::b58_to_sig(j.value("signature", ""))) a.signature = *s;
    if (j.contains("dirty_pubkeys") && j["dirty_pubkeys"].is_array()) {
        for (const auto& item : j["dirty_pubkeys"]) {
            if (item.is_string()) {
                if (auto pk = enc::b58_to_pubkey(item.get<std::string>())) a.dirty_pubkeys.push_back(*pk);
            }
        }
    }
    return a;
}

std::string serialize_slot_cert_frame(const SlotCertFrame& sc) {
    json j = {
        {"type", "slot_cert"},
        {"slot", sc.slot},
        {"epoch", sc.epoch},
        {"block_id_hex", enc::to_hex(sc.block_id.data(), 32)},
        {"last_blockhash", sc.last_blockhash},
        {"cert", {
            {"slot", sc.cert.slot},
            {"block_id_hex", enc::to_hex(sc.cert.block_id.data(), 32)},
            {"epoch", sc.cert.epoch},
            {"shred_version", sc.cert.shred_version},
            {"final_sig_hex", enc::to_hex(sc.cert.final_sig.data(), 96)},
            {"final_bitmap_hex", enc::to_hex(sc.cert.final_bitmap.data(), sc.cert.final_bitmap.size())},
            {"has_notar", sc.cert.has_notar},
            {"notar_sig_hex", enc::to_hex(sc.cert.notar_sig.data(), 96)},
            {"notar_bitmap_hex", enc::to_hex(sc.cert.notar_bitmap.data(), sc.cert.notar_bitmap.size())},
            {"fast_path", sc.cert.fast_path},
        }},
    };
    return j.dump();
}

std::optional<SlotCertFrame> deserialize_slot_cert_frame(const std::string& json_line) {
    auto j = json::parse(json_line, nullptr, false);
    if (!j.is_object() || j.value("type", "") != "slot_cert" || !j.contains("cert") || !j["cert"].is_object()) {
        return std::nullopt;
    }
    SlotCertFrame sc;
    sc.slot = j.value("slot", 0ULL);
    sc.epoch = j.value("epoch", 0ULL);
    sc.last_blockhash = j.value("last_blockhash", "");
    if (auto bid = hex_fixed<32>(j, "block_id_hex")) sc.block_id = *bid;
    const auto& c = j["cert"];
    sc.cert.slot = c.value("slot", sc.slot);
    if (auto bid = hex_fixed<32>(c, "block_id_hex")) sc.cert.block_id = *bid;
    sc.cert.epoch = c.value("epoch", sc.epoch);
    sc.cert.shred_version = c.value("shred_version", static_cast<uint16_t>(50093));
    if (auto fs = hex_fixed<96>(c, "final_sig_hex")) sc.cert.final_sig = *fs;
    if (auto fb = enc::from_hex(c.value("final_bitmap_hex", ""))) sc.cert.final_bitmap = std::move(*fb);
    sc.cert.has_notar = c.value("has_notar", false);
    if (auto ns = hex_fixed<96>(c, "notar_sig_hex")) sc.cert.notar_sig = *ns;
    if (auto nb = enc::from_hex(c.value("notar_bitmap_hex", ""))) sc.cert.notar_bitmap = std::move(*nb);
    sc.cert.fast_path = c.value("fast_path", false);
    return sc;
}

bool FixtureSource::run(TxBundleHandler on_tx, DirtyAlertHandler on_dirty, std::string* err_out) {
    std::ifstream ifs(path_);
    if (!ifs) {
        if (err_out) *err_out = "Cannot open fixture file: " + path_;
        return false;
    }
    std::stringstream ss;
    ss << ifs.rdbuf();
    auto doc = json::parse(ss.str(), nullptr, false);
    if (!doc.is_array()) {
        if (err_out) *err_out = "Fixture must be a JSON array of frame objects";
        return false;
    }
    for (const auto& item : doc) {
        if (stopping_.load()) break;
        std::string line = item.dump();
        std::string type = item.value("type", "tx_slice");
        if (type == "dirty_alert") {
            if (auto a = deserialize_dirty_alert_frame(line)) on_dirty(*a);
        } else {
            if (auto b = deserialize_tx_bundle_frame(line)) on_tx(*b);
        }
    }
    return true;
}

bool RelayClientSource::run(TxBundleHandler on_tx, DirtyAlertHandler on_dirty, std::string* err_out) {
    bool use_tls = true;
    std::string host;
    uint16_t port = 0;
    if (!parse_url(opts_.url, use_tls, host, port)) {
        if (err_out) *err_out = "Invalid relay URL: " + opts_.url;
        return false;
    }

    do {
        struct addrinfo hints{};
        hints.ai_family = AF_UNSPEC;
        hints.ai_socktype = SOCK_STREAM;
        struct addrinfo* res = nullptr;
        std::string port_str = std::to_string(port);
        if (getaddrinfo(host.c_str(), port_str.c_str(), &hints, &res) != 0) {
            if (err_out) *err_out = "DNS lookup failed for relay host: " + host;
            if (!opts_.auto_reconnect || stopping_.load()) return false;
            std::this_thread::sleep_for(std::chrono::seconds(2));
            continue;
        }

        int fd = -1;
        for (auto* p = res; p; p = p->ai_next) {
            fd = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
            if (fd < 0) continue;
            int one = 1;
            setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
            setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
            setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
            timeval tv{};
            tv.tv_sec = 30;
            setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
            setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
            if (::connect(fd, p->ai_addr, p->ai_addrlen) == 0) break;
            ::close(fd);
            fd = -1;
        }
        freeaddrinfo(res);
        if (fd < 0) {
            if (err_out) *err_out = "Failed to connect to relay: " + opts_.url;
            if (!opts_.auto_reconnect || stopping_.load()) return false;
            std::this_thread::sleep_for(std::chrono::seconds(2));
            continue;
        }

        SSL_CTX* ssl_ctx = nullptr;
        SSL* ssl = nullptr;
        if (use_tls) {
            ssl_ctx = SSL_CTX_new(TLS_client_method());
            if (!ssl_ctx) {
                ::close(fd);
                if (err_out) *err_out = "SSL_CTX_new failed";
                return false;
            }
            if (!opts_.tls_ca_pem.empty()) {
                if (SSL_CTX_load_verify_locations(ssl_ctx, opts_.tls_ca_pem.c_str(), nullptr) != 1) {
                    SSL_CTX_free(ssl_ctx);
                    ::close(fd);
                    if (err_out) *err_out = "Failed loading relay TLS CA PEM";
                    return false;
                }
            } else if (SSL_CTX_set_default_verify_paths(ssl_ctx) != 1) {
                SSL_CTX_free(ssl_ctx);
                ::close(fd);
                if (err_out) *err_out = "SSL_CTX_set_default_verify_paths failed";
                return false;
            }
            // Always verify relay certificate chain AND hostname/IP identity.
            SSL_CTX_set_verify(ssl_ctx, SSL_VERIFY_PEER, nullptr);
            SSL_CTX_set_min_proto_version(ssl_ctx, TLS1_2_VERSION);
            ssl = SSL_new(ssl_ctx);
            SSL_set_fd(ssl, fd);
            if (!is_ip_literal(host)) {
                SSL_set_tlsext_host_name(ssl, host.c_str());
                X509_VERIFY_PARAM* param = SSL_get0_param(ssl);
                if (!param || X509_VERIFY_PARAM_set1_host(param, host.c_str(), host.size()) != 1) {
                    SSL_free(ssl);
                    SSL_CTX_free(ssl_ctx);
                    ::close(fd);
                    if (err_out) *err_out = "TLS hostname verification setup failed";
                    return false;
                }
            } else {
                X509_VERIFY_PARAM* param = SSL_get0_param(ssl);
                if (!param || X509_VERIFY_PARAM_set1_ip_asc(param, host.c_str()) != 1) {
                    SSL_free(ssl);
                    SSL_CTX_free(ssl_ctx);
                    ::close(fd);
                    if (err_out) *err_out = "TLS IP verification setup failed";
                    return false;
                }
            }
            if (SSL_connect(ssl) != 1 || SSL_get_verify_result(ssl) != X509_V_OK) {
                SSL_free(ssl);
                SSL_CTX_free(ssl_ctx);
                ::close(fd);
                if (err_out) *err_out = "TLS handshake or certificate verification failed with relay";
                if (!opts_.auto_reconnect || stopping_.load()) return false;
                std::this_thread::sleep_for(std::chrono::seconds(2));
                continue;
            }
        }

        // Send stateless subscription frame.
        json sub = {
            {"type", "subscribe"},
            {"program_ids", opts_.program_ids},
            {"watched_accounts", opts_.watched_accounts},
            {"from_slot", opts_.from_slot},
        };
        if (!write_frame(fd, ssl, sub.dump())) {
            if (ssl) { SSL_shutdown(ssl); SSL_free(ssl); SSL_CTX_free(ssl_ctx); }
            ::close(fd);
            if (err_out) *err_out = "Failed sending subscribe frame to relay";
            if (!opts_.auto_reconnect || stopping_.load()) return false;
            std::this_thread::sleep_for(std::chrono::seconds(2));
            continue;
        }

        log::info("relay-client", "Connected and subscribed to " + opts_.url);

        std::string frame;
        while (!stopping_.load() && read_frame(fd, ssl, frame)) {
            auto j = json::parse(frame, nullptr, false);
            if (!j.is_object()) continue;
            std::string type = j.value("type", "");
            if (type == "dirty_alert") {
                if (auto a = deserialize_dirty_alert_frame(frame)) on_dirty(*a);
            } else if (type == "slot_cert") {
                if (on_slot_cert_) {
                    if (auto sc = deserialize_slot_cert_frame(frame)) on_slot_cert_(*sc);
                }
            } else if (type == "tx_slice") {
                if (auto b = deserialize_tx_bundle_frame(frame)) on_tx(*b);
            }
        }

        if (ssl) { SSL_shutdown(ssl); SSL_free(ssl); SSL_CTX_free(ssl_ctx); }
        ::close(fd);
        if (opts_.auto_reconnect && !stopping_.load()) {
            log::warn("relay-client", "Disconnected from relay; reconnecting in 2s...");
            std::this_thread::sleep_for(std::chrono::seconds(2));
        }
    } while (opts_.auto_reconnect && !stopping_.load());
    return true;
}

} // namespace qsol
