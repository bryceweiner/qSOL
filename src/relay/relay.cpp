#include "relay/relay.hpp"

#include <arpa/inet.h>
#include <cerrno>
#include <cstring>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <nlohmann/json.hpp>
#include <openssl/ssl.h>

#include "core/config.hpp"
#include "core/encoding.hpp"
#include "core/log.hpp"
#include "source/source.hpp"

namespace qsol {

using json = nlohmann::json;

namespace {

bool send_all(int fd, const void* buf, size_t len) {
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

bool recv_all(int fd, void* buf, size_t len) {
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

bool read_relay_frame(int fd, SSL* ssl, std::string& out) {
    uint32_t net_len = 0;
    if (ssl) {
        int got = 0;
        auto* lp = reinterpret_cast<uint8_t*>(&net_len);
        while (got < 4) {
            int n = SSL_read(ssl, lp + got, 4 - got);
            if (n <= 0) return false;
            got += n;
        }
    } else if (!recv_all(fd, &net_len, 4)) {
        return false;
    }
    uint32_t len = ntohl(net_len);
    if (len > 4U * 1024U * 1024U) return false;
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
    return recv_all(fd, out.data(), len);
}

} // namespace

RelayServer::RelayServer(RelayOptions opts) : opts_(std::move(opts)) {}

RelayServer::~RelayServer() {
    stop();
}

bool RelayServer::start(std::string* err_out) {
    if (running_.load()) return true;

    std::string host;
    uint16_t port = 0;
    if (!parse_host_port(opts_.listen_addr, host, port)) {
        if (err_out) *err_out = "Invalid relay listen address: " + opts_.listen_addr;
        return false;
    }

    if (!opts_.tls_cert_pem.empty() && !opts_.tls_key_pem.empty()) {
        auto* ctx = SSL_CTX_new(TLS_server_method());
        if (!ctx) {
            if (err_out) *err_out = "SSL_CTX_new failed";
            return false;
        }
        if (SSL_CTX_use_certificate_file(ctx, opts_.tls_cert_pem.c_str(), SSL_FILETYPE_PEM) <= 0 ||
            SSL_CTX_use_PrivateKey_file(ctx, opts_.tls_key_pem.c_str(), SSL_FILETYPE_PEM) <= 0) {
            SSL_CTX_free(ctx);
            if (err_out) *err_out = "Failed loading TLS cert/key PEM for qsol-relay";
            return false;
        }
        ssl_ctx_ = ctx;
    }

    listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) {
        if (err_out) *err_out = "socket() failed for qsol-relay";
        return false;
    }
    int opt = 1;
    setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (host == "0.0.0.0" || host.empty()) addr.sin_addr.s_addr = INADDR_ANY;
    else if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);

    if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
        ::listen(listen_fd_, 64) != 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
        if (err_out) *err_out = "bind/listen failed for qsol-relay on " + opts_.listen_addr;
        return false;
    }

    socklen_t alen = sizeof(addr);
    if (::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&addr), &alen) == 0) {
        bound_port_ = ntohs(addr.sin_port);
    }

    running_.store(true);
    accept_thread_ = std::thread(&RelayServer::accept_loop, this);
    log::info("qsol-relay", std::string("Listening on ") + opts_.listen_addr +
              (ssl_ctx_ ? " (TLS)" : " (plain TCP)") + " bound_port=" + std::to_string(bound_port_));
    return true;
}

void RelayServer::stop() {
    if (!running_.exchange(false)) return;
    if (listen_fd_ >= 0) {
        ::shutdown(listen_fd_, SHUT_RDWR);
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    if (accept_thread_.joinable()) accept_thread_.join();
    {
        std::lock_guard<std::mutex> lk(clients_mu_);
        for (auto& c : clients_) {
            c->alive.store(false);
            c->q_cv.notify_all();
            {
                std::lock_guard<std::mutex> iolk(c->io_mu);
                if (c->fd >= 0) ::shutdown(c->fd, SHUT_RDWR);
            }
            if (c->writer_thread.joinable()) c->writer_thread.join();
            std::lock_guard<std::mutex> iolk(c->io_mu);
            if (c->ssl) {
                auto* s = static_cast<SSL*>(c->ssl);
                SSL_shutdown(s);
                SSL_free(s);
                c->ssl = nullptr;
            }
            if (c->fd >= 0) {
                ::close(c->fd);
                c->fd = -1;
            }
        }
        clients_.clear();
    }
    if (ssl_ctx_) {
        SSL_CTX_free(static_cast<SSL_CTX*>(ssl_ctx_));
        ssl_ctx_ = nullptr;
    }
}

void RelayServer::accept_loop() {
    static constexpr size_t kMaxClients = 64;
    while (running_.load()) {
        sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        int fd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&cli), &clen);
        if (fd < 0) {
            if (!running_.load()) break;
            continue;
        }
        if (client_count() >= kMaxClients) {
            ::close(fd);
            continue;
        }
        std::thread(&RelayServer::handle_client, this, fd).detach();
    }
}

void RelayServer::handle_client(int fd) {
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    timeval tv{};
    tv.tv_sec = 10;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    SSL* ssl = nullptr;
    if (ssl_ctx_) {
        ssl = SSL_new(static_cast<SSL_CTX*>(ssl_ctx_));
        SSL_set_fd(ssl, fd);
        if (SSL_accept(ssl) != 1) {
            SSL_free(ssl);
            ::close(fd);
            return;
        }
    }

    std::string sub_line;
    if (!read_relay_frame(fd, ssl, sub_line)) {
        if (ssl) SSL_free(ssl);
        ::close(fd);
        return;
    }
    auto j = json::parse(sub_line, nullptr, false);
    if (!j.is_object() || j.value("type", "") != "subscribe") {
        if (ssl) SSL_free(ssl);
        ::close(fd);
        return;
    }

    auto sub = std::make_shared<RelayClientSub>();
    sub->fd = fd;
    sub->ssl = ssl;
    if (j.contains("program_ids") && j["program_ids"].is_array()) {
        for (const auto& item : j["program_ids"]) {
            if (item.is_string()) sub->program_ids.insert(item.get<std::string>());
        }
    }
    if (j.contains("watched_accounts") && j["watched_accounts"].is_array()) {
        for (const auto& item : j["watched_accounts"]) {
            if (item.is_string()) sub->watched_accounts.insert(item.get<std::string>());
        }
    }

    sub->writer_thread = std::thread([this, sub]() {
        while (sub->alive.load()) {
            std::string payload;
            {
                std::unique_lock<std::mutex> lk(sub->q_mu);
                sub->q_cv.wait(lk, [&]() { return !sub->alive.load() || !sub->out_q.empty(); });
                if (!sub->alive.load()) break;
                payload = std::move(sub->out_q.front());
                sub->out_q.pop_front();
            }
            if (!send_raw_frame(*sub, payload)) break;
        }
    });

    {
        std::lock_guard<std::mutex> lk(clients_mu_);
        clients_.push_back(sub);
    }
    log::info("qsol-relay", "Client subscribed (" + std::to_string(sub->program_ids.size()) +
              " program(s), " + std::to_string(sub->watched_accounts.size()) + " watched acct(s))");
}

void RelayServer::enqueue_frame(RelayClientSub& c, std::string payload, bool high_priority) {
    if (!c.alive.load()) return;
    {
        std::lock_guard<std::mutex> lk(c.q_mu);
        constexpr size_t kMaxClientQueue = 4096;
        constexpr size_t kMaxHighPrioQueue = kMaxClientQueue + 1024;
        if (high_priority) {
            if (c.out_q.size() >= kMaxHighPrioQueue) {
                c.out_q.pop_back();
            }
            c.out_q.push_front(std::move(payload));
        } else {
            // Never let a slow TCP client block TurbineIngest::recv_loop() or blow RAM.
            if (c.out_q.size() >= kMaxClientQueue) {
                c.out_q.pop_front();
            }
            c.out_q.push_back(std::move(payload));
        }
    }
    c.q_cv.notify_one();
}

bool RelayServer::send_raw_frame(RelayClientSub& c, const std::string& payload) {
    std::lock_guard<std::mutex> iolk(c.io_mu);
    if (!c.alive.load() || c.fd < 0) return false;
    uint32_t net_len = htonl(static_cast<uint32_t>(payload.size()));
    bool ok = false;
    if (c.ssl) {
        auto* s = static_cast<SSL*>(c.ssl);
        ok = (SSL_write(s, &net_len, 4) == 4);
        if (ok) {
            size_t off = 0;
            while (off < payload.size()) {
                int n = SSL_write(s, payload.data() + off, static_cast<int>(payload.size() - off));
                if (n <= 0) { ok = false; break; }
                off += static_cast<size_t>(n);
            }
        }
    } else {
        ok = send_all(c.fd, &net_len, 4) && send_all(c.fd, payload.data(), payload.size());
    }
    if (!ok) {
        c.alive.store(false);
        c.q_cv.notify_all();
        if (c.fd >= 0) {
            ::shutdown(c.fd, SHUT_RDWR);
            ::close(c.fd);
            c.fd = -1;
        }
    }
    return ok;
}

void RelayServer::broadcast_bundle(
    const FinalizedTxBundle& bundle,
    const std::vector<std::string>& program_ids,
    const std::vector<std::string>& writable_accounts,
    const Signature64& sig
) {
    std::string tx_frame;
    std::vector<std::shared_ptr<RelayClientSub>> snap;
    {
        std::lock_guard<std::mutex> lk(clients_mu_);
        snap = clients_;
    }

    for (auto& c : snap) {
        if (!c->alive.load()) continue;
        bool match_prog = c->program_ids.empty();
        if (!match_prog) {
            for (const auto& pid : program_ids) {
                if (c->program_ids.count(pid) > 0) { match_prog = true; break; }
            }
        }
        if (match_prog) {
            if (tx_frame.empty()) tx_frame = serialize_tx_bundle_frame(bundle);
            enqueue_frame(*c, tx_frame, false);
            continue;
        }
        // Unrelated tx — send compact DirtyWriteAlert ONLY if it writes a watched account.
        DirtyWriteAlert alert;
        alert.slot = bundle.slot;
        alert.signature = sig;
        for (const auto& w : writable_accounts) {
            if (c->watched_accounts.count(w) > 0) {
                if (auto pk = enc::b58_to_pubkey(w)) alert.dirty_pubkeys.push_back(*pk);
            }
        }
        if (!alert.dirty_pubkeys.empty()) {
            enqueue_frame(*c, serialize_dirty_alert_frame(alert), false);
        }
    }
}

void RelayServer::broadcast_dirty_alert(const DirtyWriteAlert& alert) {
    std::string frame = serialize_dirty_alert_frame(alert);
    std::vector<std::shared_ptr<RelayClientSub>> snap;
    {
        std::lock_guard<std::mutex> lk(clients_mu_);
        snap = clients_;
    }
    for (auto& c : snap) {
        if (c->alive.load()) enqueue_frame(*c, frame, false);
    }
}

void RelayServer::broadcast_slot_cert(const SlotCertFrame& sc) {
    std::string frame = serialize_slot_cert_frame(sc);
    std::vector<std::shared_ptr<RelayClientSub>> snap;
    {
        std::lock_guard<std::mutex> lk(clients_mu_);
        snap = clients_;
    }
    for (auto& c : snap) {
        if (c->alive.load()) enqueue_frame(*c, frame, true);
    }
}

size_t RelayServer::client_count() const {
    std::lock_guard<std::mutex> lk(clients_mu_);
    size_t n = 0;
    for (const auto& c : clients_) if (c->alive.load()) ++n;
    return n;
}

} // namespace qsol
