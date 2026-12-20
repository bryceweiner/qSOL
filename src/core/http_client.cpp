#include "core/http_client.hpp"

#include <arpa/inet.h>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <deque>
#include <mutex>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sstream>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#include <unordered_map>

#include <openssl/ssl.h>
#include <openssl/x509v3.h>

namespace qsol::http {

namespace {

std::string to_lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

int64_t steady_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

void configure_socket(int fd, int timeout_sec) {
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    timeval tv{};
    tv.tv_sec = timeout_sec;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

bool send_all(int fd, SSL* ssl, const char* data, size_t len) {
    size_t off = 0;
    int flags = 0;
#ifdef MSG_NOSIGNAL
    flags |= MSG_NOSIGNAL;
#endif
    while (off < len) {
        ssize_t n = ssl ? SSL_write(ssl, data + off, static_cast<int>(len - off))
                        : ::send(fd, data + off, len - off, flags);
        if (n < 0 && !ssl && errno == EINTR) continue;
        if (n <= 0) return false;
        off += static_cast<size_t>(n);
    }
    return true;
}

bool is_ip_literal(const std::string& host) {
    in_addr v4{};
    in6_addr v6{};
    return inet_pton(AF_INET, host.c_str(), &v4) == 1 ||
           inet_pton(AF_INET6, host.c_str(), &v6) == 1;
}

bool parse_url(const std::string& url_in, bool& use_tls, std::string& host, uint16_t& port, std::string& path) {
    std::string url = url_in;
    use_tls = false;
    if (url.rfind("https://", 0) == 0) {
        use_tls = true;
        url = url.substr(8);
    } else if (url.rfind("http://", 0) == 0) {
        url = url.substr(7);
    } else {
        return false;
    }
    auto slash = url.find('/');
    std::string hostport = (slash == std::string::npos) ? url : url.substr(0, slash);
    path = (slash == std::string::npos) ? "/" : url.substr(slash);
    if (hostport.empty()) return false;

    if (hostport.front() == '[') {
        auto close = hostport.find(']');
        if (close == std::string::npos) return false;
        host = hostport.substr(1, close - 1);
        try {
            port = (close + 1 < hostport.size() && hostport[close + 1] == ':')
                ? static_cast<uint16_t>(std::stoi(hostport.substr(close + 2)))
                : (use_tls ? 443 : 80);
        } catch (...) {
            return false;
        }
    } else {
        auto colon = hostport.rfind(':');
        if (colon != std::string::npos) {
            host = hostport.substr(0, colon);
            try {
                int p = std::stoi(hostport.substr(colon + 1));
                if (p <= 0 || p > 65535) return false;
                port = static_cast<uint16_t>(p);
            } catch (...) {
                return false;
            }
        } else {
            host = hostport;
            port = use_tls ? 443 : 80;
        }
    }
    return true;
}

struct PooledConn {
    int fd = -1;
    SSL_CTX* ctx = nullptr;
    SSL* ssl = nullptr;
    int64_t last_used_ms = 0;

    void close_now() {
        if (ssl) {
            SSL_shutdown(ssl);
            SSL_free(ssl);
            ssl = nullptr;
        }
        if (ctx) {
            SSL_CTX_free(ctx);
            ctx = nullptr;
        }
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
    }
};

class ConnPool {
public:
    PooledConn acquire(const std::string& key) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = pools_.find(key);
        if (it == pools_.end()) return {};
        int64_t now = steady_ms();
        while (!it->second.empty()) {
            PooledConn c = it->second.front();
            it->second.pop_front();
            if (now - c.last_used_ms <= kIdleTtlMs && c.fd >= 0) {
                return c;
            }
            c.close_now();
        }
        return {};
    }

    void release(const std::string& key, PooledConn c) {
        if (c.fd < 0) return;
        c.last_used_ms = steady_ms();
        std::lock_guard<std::mutex> lk(mu_);
        auto& q = pools_[key];
        while (q.size() >= kMaxIdlePerHost) {
            PooledConn old = q.front();
            q.pop_front();
            old.close_now();
        }
        q.push_back(c);
    }

private:
    static constexpr size_t kMaxIdlePerHost = 8;
    static constexpr int64_t kIdleTtlMs = 25000;
    std::mutex mu_;
    std::unordered_map<std::string, std::deque<PooledConn>> pools_;
};

ConnPool& pool() {
    static ConnPool p;
    return p;
}

bool open_conn(bool use_tls, const std::string& host, uint16_t port, int timeout_sec,
               PooledConn& out, std::string& err_out) {
    struct addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    struct addrinfo* addrs = nullptr;
    if (getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hints, &addrs) != 0) {
        err_out = "DNS resolution failed for " + host;
        return false;
    }

    int fd = -1;
    for (auto* p = addrs; p; p = p->ai_next) {
        fd = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
        if (fd < 0) continue;
        configure_socket(fd, timeout_sec);
        if (::connect(fd, p->ai_addr, p->ai_addrlen) == 0) break;
        ::close(fd);
        fd = -1;
    }
    freeaddrinfo(addrs);
    if (fd < 0) {
        err_out = "connect failed to " + host + ":" + std::to_string(port);
        return false;
    }

    SSL_CTX* ctx = nullptr;
    SSL* ssl = nullptr;
    if (use_tls) {
        ctx = SSL_CTX_new(TLS_client_method());
        if (!ctx) {
            ::close(fd);
            err_out = "SSL_CTX_new failed";
            return false;
        }
        if (SSL_CTX_set_default_verify_paths(ctx) != 1) {
            SSL_CTX_free(ctx);
            ::close(fd);
            err_out = "SSL_CTX_set_default_verify_paths failed";
            return false;
        }
        // Always enforce TLS certificate chain & hostname/IP verification.
        SSL_CTX_set_verify(ctx, SSL_VERIFY_PEER, nullptr);
        SSL_CTX_set_min_proto_version(ctx, TLS1_2_VERSION);

        ssl = SSL_new(ctx);
        if (!ssl) {
            SSL_CTX_free(ctx);
            ::close(fd);
            err_out = "SSL_new failed";
            return false;
        }
        SSL_set_fd(ssl, fd);
        if (!is_ip_literal(host)) {
            SSL_set_tlsext_host_name(ssl, host.c_str());
            X509_VERIFY_PARAM* param = SSL_get0_param(ssl);
            if (!param || X509_VERIFY_PARAM_set1_host(param, host.c_str(), host.size()) != 1) {
                SSL_free(ssl);
                SSL_CTX_free(ctx);
                ::close(fd);
                err_out = "TLS hostname verification setup failed";
                return false;
            }
        } else {
            X509_VERIFY_PARAM* param = SSL_get0_param(ssl);
            if (!param || X509_VERIFY_PARAM_set1_ip_asc(param, host.c_str()) != 1) {
                SSL_free(ssl);
                SSL_CTX_free(ctx);
                ::close(fd);
                err_out = "TLS IP verification setup failed";
                return false;
            }
        }

        if (SSL_connect(ssl) != 1 || SSL_get_verify_result(ssl) != X509_V_OK) {
            SSL_free(ssl);
            SSL_CTX_free(ctx);
            ::close(fd);
            err_out = "TLS handshake or certificate verification failed with " + host;
            return false;
        }
    }

    out.fd = fd;
    out.ctx = ctx;
    out.ssl = ssl;
    out.last_used_ms = steady_ms();
    return true;
}

bool do_http_post_on_conn(PooledConn& conn, const std::string& host, uint16_t port, bool use_tls,
                          const std::string& path, const std::string& json_body, int timeout_sec,
                          HttpResponse& res, bool& reusable_out) {
    reusable_out = false;
    configure_socket(conn.fd, timeout_sec);

    std::string host_hdr = host;
    if ((use_tls && port != 443) || (!use_tls && port != 80)) {
        host_hdr += ":" + std::to_string(port);
    }

    std::ostringstream req;
    req << "POST " << path << " HTTP/1.1\r\n"
        << "Host: " << host_hdr << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Accept: application/json\r\n"
        << "Content-Length: " << json_body.size() << "\r\n"
        << "Connection: keep-alive\r\n\r\n"
        << json_body;
    std::string req_str = req.str();
    if (!send_all(conn.fd, conn.ssl, req_str.data(), req_str.size())) {
        res.error = "send failed";
        return false;
    }

    std::string raw;
    char buf[8192];
    size_t header_end = std::string::npos;
    size_t content_length = 0;
    bool has_content_length = false;
    bool is_chunked = false;
    bool server_close = false;
    std::string http_ver;
    while (raw.size() < 32U * 1024U * 1024U) {
        ssize_t n = conn.ssl ? SSL_read(conn.ssl, buf, sizeof(buf)) : ::recv(conn.fd, buf, sizeof(buf), 0);
        if (n < 0 && !conn.ssl && errno == EINTR) continue;
        if (n <= 0) break;
        raw.append(buf, static_cast<size_t>(n));
        if (header_end == std::string::npos) {
            header_end = raw.find("\r\n\r\n");
            if (header_end != std::string::npos) {
                std::istringstream hs(raw.substr(0, header_end));
                std::string sl;
                if (std::getline(hs, sl)) {
                    std::istringstream sls(sl);
                    sls >> http_ver >> res.status;
                }
                std::string hl;
                while (std::getline(hs, hl)) {
                    if (!hl.empty() && hl.back() == '\r') hl.pop_back();
                    std::string low = to_lower(hl);
                    if (low.find("transfer-encoding:") == 0 && low.find("chunked") != std::string::npos) {
                        is_chunked = true;
                    } else if (low.find("content-length:") == 0) {
                        try {
                            content_length = static_cast<size_t>(std::stoull(hl.substr(15)));
                            has_content_length = true;
                        } catch (...) {
                            res.error = "invalid Content-Length header";
                            return false;
                        }
                    } else if (low.find("connection:") == 0 && low.find("close") != std::string::npos) {
                        server_close = true;
                    }
                }
            }
        }
        if (header_end != std::string::npos) {
            size_t body_have = raw.size() - (header_end + 4);
            if (has_content_length && !is_chunked && body_have >= content_length) break;
            if (is_chunked && (raw.find("\r\n0\r\n\r\n", header_end + 4) != std::string::npos ||
                               raw.rfind("0\r\n\r\n", header_end + 4) == header_end + 4)) {
                break;
            }
        }
    }

    if (header_end == std::string::npos) {
        res.error = "malformed or truncated HTTP response";
        return false;
    }

    std::string raw_body = raw.substr(header_end + 4);
    if (is_chunked) {
        if (!decode_chunked_body(raw_body, res.body)) {
            res.error = "invalid chunked response encoding";
            return false;
        }
        reusable_out = !server_close && (http_ver == "HTTP/1.1");
    } else if (has_content_length) {
        if (raw_body.size() < content_length) {
            res.error = "truncated HTTP response body";
            return false;
        }
        if (raw_body.size() > content_length) raw_body.resize(content_length);
        res.body = std::move(raw_body);
        reusable_out = !server_close && (http_ver == "HTTP/1.1");
    } else {
        res.body = std::move(raw_body);
        reusable_out = false;
    }

    res.ok = (res.status >= 200 && res.status < 300);
    return true;
}

} // namespace

bool decode_chunked_body(const std::string& raw, std::string& out) {
    out.clear();
    size_t pos = 0;
    while (pos < raw.size()) {
        auto line_end = raw.find("\r\n", pos);
        if (line_end == std::string::npos) return false;
        std::string size_str = raw.substr(pos, line_end - pos);
        auto semi = size_str.find(';');
        if (semi != std::string::npos) size_str = size_str.substr(0, semi);
        if (size_str.empty()) return false;
        size_t chunk_len = 0;
        try {
            size_t idx = 0;
            chunk_len = std::stoull(size_str, &idx, 16);
            while (idx < size_str.size() && (size_str[idx] == ' ' || size_str[idx] == '\t')) ++idx;
            if (idx != size_str.size()) return false;
        } catch (...) {
            return false;
        }
        pos = line_end + 2;
        if (chunk_len == 0) return true;
        if (chunk_len > 32U * 1024U * 1024U || pos + chunk_len > raw.size()) return false;
        out.append(raw, pos, chunk_len);
        pos += chunk_len;
        if (pos + 2 > raw.size() || raw[pos] != '\r' || raw[pos + 1] != '\n') return false;
        pos += 2;
    }
    return false;
}

HttpResponse post_json(const std::string& url, const std::string& json_body, int timeout_sec) {
    HttpResponse res;
    bool use_tls = false;
    std::string host, path;
    uint16_t port = 0;
    if (!parse_url(url, use_tls, host, port, path)) {
        res.error = "invalid URL: " + url;
        return res;
    }

    const std::string pool_key = (use_tls ? "https://" : "http://") + host + ":" + std::to_string(port);

    // Attempt once on a pooled keep-alive connection if available, retrying cleanly on a fresh socket if stale.
    for (int attempt = 0; attempt < 2; ++attempt) {
        bool from_pool = false;
        PooledConn conn;
        if (attempt == 0) {
            conn = pool().acquire(pool_key);
            from_pool = (conn.fd >= 0);
        }
        if (conn.fd < 0) {
            if (!open_conn(use_tls, host, port, timeout_sec, conn, res.error)) {
                return res;
            }
        }

        HttpResponse cur;
        bool reusable = false;
        bool completed = do_http_post_on_conn(conn, host, port, use_tls, path, json_body, timeout_sec, cur, reusable);
        if (completed) {
            if (reusable) pool().release(pool_key, conn);
            else conn.close_now();
            return cur;
        }
        conn.close_now();
        res = std::move(cur);
        if (!from_pool) return res;
    }
    return res;
}

} // namespace qsol::http
