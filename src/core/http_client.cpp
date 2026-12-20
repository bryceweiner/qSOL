#include "core/http_client.hpp"

#include <arpa/inet.h>
#include <cctype>
#include <cerrno>
#include <cstring>
#include <netdb.h>
#include <sstream>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <openssl/ssl.h>

namespace qsol::http {

namespace {

std::string to_lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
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
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        off += static_cast<size_t>(n);
    }
    return true;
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
                port = static_cast<uint16_t>(std::stoi(hostport.substr(colon + 1)));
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
        size_t chunk_len = 0;
        try {
            chunk_len = std::stoull(size_str, nullptr, 16);
        } catch (...) {
            return false;
        }
        pos = line_end + 2;
        if (chunk_len == 0) return true;
        if (pos + chunk_len > raw.size()) return false;
        out.append(raw, pos, chunk_len);
        pos += chunk_len;
        if (pos + 2 <= raw.size() && raw[pos] == '\r' && raw[pos + 1] == '\n') {
            pos += 2;
        }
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

    struct addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    struct addrinfo* addrs = nullptr;
    if (getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hints, &addrs) != 0) {
        res.error = "DNS resolution failed for " + host;
        return res;
    }

    int fd = -1;
    for (auto* p = addrs; p; p = p->ai_next) {
        fd = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
        if (fd < 0) continue;
        timeval tv{};
        tv.tv_sec = timeout_sec;
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#ifdef SO_NOSIGPIPE
        int nosig = 1;
        setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &nosig, sizeof(nosig));
#endif
        if (::connect(fd, p->ai_addr, p->ai_addrlen) == 0) break;
        ::close(fd);
        fd = -1;
    }
    freeaddrinfo(addrs);
    if (fd < 0) {
        res.error = "connect failed to " + host + ":" + std::to_string(port);
        return res;
    }

    SSL_CTX* ctx = nullptr;
    SSL* ssl = nullptr;
    if (use_tls) {
        ctx = SSL_CTX_new(TLS_client_method());
        if (!ctx) { ::close(fd); res.error = "SSL_CTX_new failed"; return res; }
        SSL_CTX_set_default_verify_paths(ctx);
        ssl = SSL_new(ctx);
        SSL_set_fd(ssl, fd);
        SSL_set_tlsext_host_name(ssl, host.c_str());
        if (SSL_connect(ssl) != 1) {
            SSL_free(ssl);
            SSL_CTX_free(ctx);
            ::close(fd);
            res.error = "TLS handshake failed with " + host;
            return res;
        }
    }

    std::ostringstream req;
    req << "POST " << path << " HTTP/1.1\r\n"
        << "Host: " << host << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Accept: application/json\r\n"
        << "Content-Length: " << json_body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << json_body;
    std::string req_str = req.str();
    if (!send_all(fd, ssl, req_str.data(), req_str.size())) {
        if (ssl) { SSL_shutdown(ssl); SSL_free(ssl); SSL_CTX_free(ctx); }
        ::close(fd);
        res.error = "send failed";
        return res;
    }

    std::string raw;
    char buf[8192];
    size_t header_end = std::string::npos;
    size_t content_length = 0;
    bool has_content_length = false;
    bool is_chunked = false;
    while (raw.size() < 32U * 1024U * 1024U) {
        ssize_t n = ssl ? SSL_read(ssl, buf, sizeof(buf)) : ::recv(fd, buf, sizeof(buf), 0);
        if (n < 0 && !ssl && errno == EINTR) continue;
        if (n <= 0) break;
        raw.append(buf, static_cast<size_t>(n));
        if (header_end == std::string::npos) {
            header_end = raw.find("\r\n\r\n");
            if (header_end != std::string::npos) {
                std::istringstream hs(raw.substr(0, header_end));
                std::string hl;
                while (std::getline(hs, hl)) {
                    std::string low = to_lower(hl);
                    if (low.find("transfer-encoding:") == 0 && low.find("chunked") != std::string::npos) {
                        is_chunked = true;
                    } else if (low.find("content-length:") == 0) {
                        try {
                            content_length = static_cast<size_t>(std::stoull(hl.substr(15)));
                            has_content_length = true;
                        } catch (...) {}
                    }
                }
            }
        }
        if (header_end != std::string::npos) {
            size_t body_have = raw.size() - (header_end + 4);
            if (has_content_length && !is_chunked && body_have >= content_length) break;
            if (is_chunked && raw.find("\r\n0\r\n\r\n", header_end + 4) != std::string::npos) break;
        }
    }
    if (ssl) { SSL_shutdown(ssl); SSL_free(ssl); SSL_CTX_free(ctx); }
    ::close(fd);

    auto sep = raw.find("\r\n\r\n");
    if (sep == std::string::npos) {
        res.error = "malformed HTTP response";
        return res;
    }

    std::string head = raw.substr(0, sep);
    std::string raw_body = raw.substr(sep + 4);
    std::istringstream hss(head);
    std::string status_line;
    if (std::getline(hss, status_line)) {
        std::istringstream sl(status_line);
        std::string ver;
        sl >> ver >> res.status;
    }

    bool chunked = false;
    std::string line;
    while (std::getline(hss, line)) {
        std::string low = to_lower(line);
        if (low.find("transfer-encoding:") == 0 && low.find("chunked") != std::string::npos) {
            chunked = true;
        }
    }

    if (chunked) {
        if (!decode_chunked_body(raw_body, res.body)) {
            res.error = "invalid chunked response encoding";
            return res;
        }
    } else {
        res.body = std::move(raw_body);
    }
    res.ok = (res.status >= 200 && res.status < 300);
    return res;
}

} // namespace qsol::http
