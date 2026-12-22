#include "api/api_server.hpp"
#include "llm/agent_safety.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sstream>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <nlohmann/json.hpp>
#include <openssl/crypto.h>
#include <openssl/sha.h>
#include <openssl/ssl.h>

#include "core/config.hpp"
#include "core/encoding.hpp"
#include "core/http_client.hpp"
#include "core/log.hpp"
#include "llm/llm_engine.hpp"
#include "qsol/qsol_svm.h"

namespace qsol {

using json = nlohmann::json;

namespace {

int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

std::string to_lower(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

void set_tcp_socket_opts(int fd, int rcv_timeout_sec, int snd_timeout_sec) {
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));
#ifdef TCP_KEEPIDLE
    int idle = 30;
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &idle, sizeof(idle));
#elif defined(TCP_KEEPALIVE)
    int idle = 30;
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPALIVE, &idle, sizeof(idle));
#endif
#ifdef TCP_KEEPINTVL
    int intvl = 10;
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &intvl, sizeof(intvl));
#endif
#ifdef TCP_KEEPCNT
    int cnt = 3;
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &cnt, sizeof(cnt));
#endif
#ifdef SO_NOSIGPIPE
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    if (rcv_timeout_sec > 0) {
        timeval tv{};
        tv.tv_sec = rcv_timeout_sec;
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    }
    if (snd_timeout_sec > 0) {
        timeval tv{};
        tv.tv_sec = snd_timeout_sec;
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    }
}

bool send_all(int fd, const void* data, size_t len) {
    const auto* p = static_cast<const uint8_t*>(data);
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

std::string http_status_text(int code) {
    switch (code) {
        case 101: return "Switching Protocols";
        case 200: return "OK";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 402: return "Payment Required";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 429: return "Too Many Requests";
        case 500: return "Internal Server Error";
        case 502: return "Bad Gateway";
        case 503: return "Service Unavailable";
        case 504: return "Gateway Timeout";
        default:  return "OK";
    }
}

bool write_http_response(int fd, int status, const std::string& content_type,
                         const std::string& body,
                         const std::vector<std::pair<std::string, std::string>>& extra_headers = {},
                         bool keep_alive = false) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << http_status_text(status) << "\r\n";
    oss << "Content-Type: " << content_type << "\r\n";
    oss << "Content-Length: " << body.size() << "\r\n";
    if (keep_alive) {
        oss << "Connection: keep-alive\r\n";
        oss << "Keep-Alive: timeout=60, max=500\r\n";
    } else {
        oss << "Connection: close\r\n";
    }
    for (const auto& [k, v] : extra_headers) {
        oss << k << ": " << v << "\r\n";
    }
    oss << "\r\n";
    std::string head = oss.str();
    if (!send_all(fd, head.data(), head.size())) return false;
    if (!body.empty() && !send_all(fd, body.data(), body.size())) return false;
    return true;
}

struct ParsedHttpRequest {
    std::string method;
    std::string path;
    std::string query;
    std::string http_version;
    bool keep_alive = false;
    std::vector<std::pair<std::string, std::string>> headers; // lowercase names
    std::string body;
};

std::optional<std::string> find_header(
    const std::vector<std::pair<std::string, std::string>>& headers,
    const std::string& key_lower
) {
    for (const auto& [k, v] : headers) {
        if (k == key_lower) return v;
    }
    return std::nullopt;
}

bool read_http_request(int fd, ParsedHttpRequest& req) {
    req = ParsedHttpRequest{};
    std::string buf;
    buf.reserve(4096);
    char tmp[4096];
    size_t header_end = std::string::npos;

    while (header_end == std::string::npos && buf.size() < 65536) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        buf.append(tmp, static_cast<size_t>(n));
        header_end = buf.find("\r\n\r\n");
    }
    if (header_end == std::string::npos) return false;

    std::istringstream hss(buf.substr(0, header_end));
    std::string request_line;
    if (!std::getline(hss, request_line)) return false;
    if (!request_line.empty() && request_line.back() == '\r') request_line.pop_back();
    std::istringstream rl(request_line);
    std::string target;
    rl >> req.method >> target >> req.http_version;
    if (req.method.empty() || target.empty()) return false;
    auto qpos = target.find('?');
    if (qpos != std::string::npos) {
        req.path = target.substr(0, qpos);
        req.query = target.substr(qpos + 1);
    } else {
        req.path = target;
    }

    size_t content_length = 0;
    bool chunked = false;
    std::string conn_hdr;
    std::string hline;
    while (std::getline(hss, hline)) {
        if (!hline.empty() && hline.back() == '\r') hline.pop_back();
        auto colon = hline.find(':');
        if (colon == std::string::npos) continue;
        std::string k = to_lower(hline.substr(0, colon));
        std::string v = hline.substr(colon + 1);
        while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.erase(v.begin());
        if (k == "content-length") {
            try {
                content_length = static_cast<size_t>(std::stoull(v));
            } catch (...) {
                return false;
            }
            if (content_length > 8U * 1024U * 1024U) return false;
        } else if (k == "transfer-encoding" && to_lower(v).find("chunked") != std::string::npos) {
            chunked = true;
        } else if (k == "connection") {
            conn_hdr = to_lower(v);
        }
        req.headers.emplace_back(std::move(k), std::move(v));
    }
    req.keep_alive = (req.http_version == "HTTP/1.1" && conn_hdr.find("close") == std::string::npos) ||
                     (conn_hdr.find("keep-alive") != std::string::npos);

    std::string raw_body = buf.substr(header_end + 4);
    if (chunked) {
        while (raw_body.find("\r\n0\r\n\r\n") == std::string::npos &&
               raw_body.rfind("0\r\n\r\n", 0) != 0 &&
               raw_body.size() < 8U * 1024U * 1024U) {
            ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) break;
            raw_body.append(tmp, static_cast<size_t>(n));
        }
        if (!http::decode_chunked_body(raw_body, req.body)) return false;
    } else {
        while (raw_body.size() < content_length && raw_body.size() < 8U * 1024U * 1024U) {
            ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return false;
            raw_body.append(tmp, static_cast<size_t>(n));
        }
        if (raw_body.size() > content_length) raw_body.resize(content_length);
        req.body = std::move(raw_body);
    }
    return true;
}

std::string ws_accept_key(const std::string& client_key) {
    static constexpr const char* kGuid = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
    std::string combined = client_key + kGuid;
    uint8_t digest[SHA_DIGEST_LENGTH];
    SHA1(reinterpret_cast<const unsigned char*>(combined.data()), combined.size(), digest);
    return enc::to_base64(digest, SHA_DIGEST_LENGTH);
}

bool send_ws_frame_raw(int fd, uint8_t opcode, const std::string& payload) {
    std::vector<uint8_t> frame;
    frame.push_back(static_cast<uint8_t>(0x80u | opcode));
    size_t len = payload.size();
    if (len < 126) {
        frame.push_back(static_cast<uint8_t>(len));
    } else if (len <= 0xFFFF) {
        frame.push_back(126);
        frame.push_back(static_cast<uint8_t>((len >> 8) & 0xFF));
        frame.push_back(static_cast<uint8_t>(len & 0xFF));
    } else {
        frame.push_back(127);
        for (int i = 7; i >= 0; --i) {
            frame.push_back(static_cast<uint8_t>((len >> (i * 8)) & 0xFF));
        }
    }
    frame.insert(frame.end(), payload.begin(), payload.end());
    return send_all(fd, frame.data(), frame.size());
}

bool recv_exact(int fd, void* dst, size_t len) {
    auto* p = static_cast<uint8_t*>(dst);
    while (len > 0) {
        ssize_t n = ::recv(fd, p, len, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        p += n;
        len -= static_cast<size_t>(n);
    }
    return true;
}

struct WsFrame {
    bool fin = true;
    uint8_t opcode = 0;
    std::string payload;
};

bool recv_ws_frame(int fd, WsFrame& frame) {
    uint8_t hdr[2];
    if (!recv_exact(fd, hdr, 2)) return false;
    frame.fin = (hdr[0] & 0x80u) != 0;
    frame.opcode = hdr[0] & 0x0Fu;
    bool masked = (hdr[1] & 0x80u) != 0;
    uint64_t len = hdr[1] & 0x7Fu;
    if (len == 126) {
        uint8_t ext[2];
        if (!recv_exact(fd, ext, 2)) return false;
        len = (static_cast<uint64_t>(ext[0]) << 8) | ext[1];
    } else if (len == 127) {
        uint8_t ext[8];
        if (!recv_exact(fd, ext, 8)) return false;
        len = 0;
        for (int i = 0; i < 8; ++i) len = (len << 8) | ext[i];
    }
    if (len > 2U * 1024U * 1024U) return false;
    uint8_t mask[4] = {};
    if (masked && !recv_exact(fd, mask, 4)) return false;
    frame.payload.resize(static_cast<size_t>(len));
    if (len > 0 && !recv_exact(fd, frame.payload.data(), static_cast<size_t>(len))) return false;
    if (masked) {
        for (size_t i = 0; i < frame.payload.size(); ++i) {
            frame.payload[i] ^= static_cast<char>(mask[i % 4]);
        }
    }
    return true;
}

json format_account_value(const AccountRecord& r, const std::string& encoding = "base64",
                          std::optional<uint8_t> mint_decimals = std::nullopt) {
    json data_field;
    if (encoding == "jsonParsed" && r.data.size() >= 165 &&
        (r.owner == Store::spl_token_program_id() || r.owner == Store::spl_token_2022_program_id())) {
        Pubkey mint{}, owner{};
        std::memcpy(mint.data(), r.data.data(), 32);
        std::memcpy(owner.data(), r.data.data() + 32, 32);
        uint64_t amount = 0;
        std::memcpy(&amount, r.data.data() + 64, 8);
        uint8_t state = r.data[108];
        bool is_native = (r.data[109] == 1);
        json token_amount = {{"amount", std::to_string(amount)}};
        if (mint_decimals.has_value()) {
            uint8_t dec = *mint_decimals;
            double scale = std::pow(10.0, static_cast<double>(dec));
            double ui = static_cast<double>(amount) / scale;
            std::string ui_str;
            if (dec == 0) {
                ui_str = std::to_string(amount);
            } else {
                uint64_t div = 1;
                for (uint8_t i = 0; i < dec && i < 18; ++i) div *= 10ULL;
                uint64_t whole = amount / div;
                uint64_t frac = amount % div;
                std::ostringstream oss;
                oss << whole << '.' << std::setw(dec) << std::setfill('0') << frac;
                ui_str = oss.str();
                while (ui_str.size() > 1 && ui_str.back() == '0') ui_str.pop_back();
                if (!ui_str.empty() && ui_str.back() == '.') ui_str.pop_back();
            }
            token_amount["decimals"] = dec;
            token_amount["uiAmount"] = ui;
            token_amount["uiAmountString"] = ui_str;
        }
        data_field = {
            {"program", r.owner == Store::spl_token_2022_program_id() ? "spl-token-2022" : "spl-token"},
            {"space", r.data.size()},
            {"parsed", {
                {"type", "account"},
                {"info", {
                    {"mint", enc::pubkey_to_b58(mint)},
                    {"owner", enc::pubkey_to_b58(owner)},
                    {"isNative", is_native},
                    {"state", state == 1 ? "initialized" : (state == 2 ? "frozen" : "uninitialized")},
                    {"tokenAmount", std::move(token_amount)},
                }},
            }},
        };
    } else {
        data_field = json::array({enc::to_base64(r.data.data(), r.data.size()), "base64"});
    }
    return json{
        {"lamports", r.lamports},
        {"owner", enc::pubkey_to_b58(r.owner)},
        {"executable", r.executable},
        {"rentEpoch", r.rent_epoch},
        {"space", r.data.size()},
        {"data", std::move(data_field)},
        {"qsolProvenance", provenance_to_string(r.provenance)},
    };
}

std::string extract_encoding(const json& params, size_t cfg_idx) {
    if (params.size() > cfg_idx && params[cfg_idx].is_object()) {
        return params[cfg_idx].value("encoding", "base64");
    }
    return "base64";
}

uint64_t parse_query_u64(const std::string& query, const std::string& key, uint64_t def = 0) {
    std::string needle = key + "=";
    auto pos = query.find(needle);
    if (pos == std::string::npos) return def;
    size_t start = pos + needle.size();
    size_t end = query.find('&', start);
    try {
        return std::stoull(query.substr(start, end == std::string::npos ? std::string::npos : end - start));
    } catch (...) {
        return def;
    }
}

} // namespace

ApiServer::ApiServer(ApiServerConfig cfg, Store& store, Runtime& runtime)
    : cfg_(std::move(cfg)), store_(store), runtime_(runtime),
      gate_(std::make_shared<NoopAccessGate>()),
      meter_(std::make_shared<NoopMeteringSink>()) {}

ApiServer::~ApiServer() {
    stop();
}

int ApiServer::open_listener(const std::string& addr_str, uint16_t& out_port, std::string* err_out) {
    std::string host;
    uint16_t port = 0;
    if (!parse_host_port(addr_str, host, port)) {
        if (err_out) *err_out = "Invalid listen address: " + addr_str;
        return -1;
    }
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        if (err_out) *err_out = "socket() failed";
        return -1;
    }
    int opt = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (host == "0.0.0.0" || host.empty()) addr.sin_addr.s_addr = INADDR_ANY;
    else if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);

    if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
        ::listen(fd, 128) != 0) {
        ::close(fd);
        if (err_out) *err_out = "bind/listen failed on " + addr_str;
        return -1;
    }
    socklen_t alen = sizeof(addr);
    if (::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &alen) == 0) {
        out_port = ntohs(addr.sin_port);
    }
    return fd;
}

bool ApiServer::start(std::string* err_out) {
    if (running_.load()) return true;
    rpc_fd_ = open_listener(cfg_.rpc_listen, rpc_port_, err_out);
    if (rpc_fd_ < 0) return false;
    ws_fd_ = open_listener(cfg_.ws_listen, ws_port_, err_out);
    if (ws_fd_ < 0) { ::close(rpc_fd_); rpc_fd_ = -1; return false; }
    http_fd_ = open_listener(cfg_.http_listen, http_port_, err_out);
    if (http_fd_ < 0) { ::close(rpc_fd_); ::close(ws_fd_); rpc_fd_ = ws_fd_ = -1; return false; }

    running_.store(true);
    rpc_thread_ = std::thread(&ApiServer::accept_loop, this, rpc_fd_, 0);
    ws_thread_ = std::thread(&ApiServer::accept_loop, this, ws_fd_, 1);
    http_thread_ = std::thread(&ApiServer::accept_loop, this, http_fd_, 2);
    ws_ping_thread_ = std::thread(&ApiServer::ws_ping_loop, this);

    log::info("api", "JSON-RPC :" + std::to_string(rpc_port_) +
                     " | WSS :" + std::to_string(ws_port_) +
                     " | HTTP/AI/Stream :" + std::to_string(http_port_));
    return true;
}

void ApiServer::stop() {
    if (!running_.exchange(false)) return;
    for (int* pfd : {&rpc_fd_, &ws_fd_, &http_fd_}) {
        if (*pfd >= 0) {
            ::shutdown(*pfd, SHUT_RDWR);
            ::close(*pfd);
            *pfd = -1;
        }
    }
    if (rpc_thread_.joinable()) rpc_thread_.join();
    if (ws_thread_.joinable()) ws_thread_.join();
    if (http_thread_.joinable()) http_thread_.join();
    if (ws_ping_thread_.joinable()) ws_ping_thread_.join();
    {
        std::lock_guard<std::mutex> lk(ws_mu_);
        for (auto& c : ws_conns_) {
            c->alive.store(false);
            std::lock_guard<std::mutex> wlk(c->write_mu);
            if (c->fd >= 0) { ::shutdown(c->fd, SHUT_RDWR); }
        }
        for (auto& s : ws_subs_) {
            s->alive.store(false);
            s->conn.reset();
        }
        ws_subs_.clear();
        ws_conns_.clear();
    }
    {
        std::lock_guard<std::mutex> wlk(worker_mu_);
        for (int fd : active_http_fds_) {
            ::shutdown(fd, SHUT_RDWR);
        }
    }
    {
        std::unique_lock<std::mutex> wlk(worker_mu_);
        worker_cv_.wait(wlk, [&]() { return active_workers_ == 0; });
    }
}

void ApiServer::accept_loop(int listen_fd, int mode) {
    static constexpr size_t kMaxActiveWorkers = 128;
    while (running_.load()) {
        sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        int fd = ::accept(listen_fd, reinterpret_cast<sockaddr*>(&cli), &clen);
        if (fd < 0) {
            if (!running_.load()) break;
            continue;
        }
        {
            std::lock_guard<std::mutex> wlk(worker_mu_);
            if (active_workers_ >= kMaxActiveWorkers || !running_.load()) {
                if (mode != 1) {
                    const std::string busy = R"({"jsonrpc":"2.0","error":{"code":-32005,"message":"Server busy"},"id":null})";
                    write_http_response(fd, 503, "application/json", busy, {}, false);
                }
                ::close(fd);
                continue;
            }
            active_workers_++;
            if (mode != 1) active_http_fds_.insert(fd);
        }
        std::thread([this, fd, mode]() {
            if (mode == 1) handle_ws_conn(fd);
            else handle_http_conn(fd, mode);
            std::lock_guard<std::mutex> wlk(worker_mu_);
            active_http_fds_.erase(fd);
            if (active_workers_ > 0) active_workers_--;
            worker_cv_.notify_all();
        }).detach();
    }
}

void ApiServer::record_meter(const std::string& subject, const std::string& proto,
                             const std::string& endpoint, uint64_t bytes_out,
                             uint64_t slot_span, uint64_t llm_tokens, const std::string& prov) {
    if (!meter_) return;
    meter_->record(MeteringEvent{now_ms(), subject, proto, endpoint, bytes_out, slot_span, llm_tokens, prov});
}

void ApiServer::record_blockhash(const std::string& blockhash, uint64_t last_valid_block_height, uint64_t slot) {
    if (blockhash.empty()) return;
    std::lock_guard<std::mutex> lk(bh_mu_);
    latest_bh_ = blockhash;
    if (last_valid_block_height > 0) latest_bh_last_valid_ = last_valid_block_height;
    if (slot > 0) latest_bh_slot_ = slot;
    auto it = recent_bh_expiry_.find(blockhash);
    if (it == recent_bh_expiry_.end()) {
        recent_bh_expiry_[blockhash] = last_valid_block_height;
        recent_bh_order_.push_back(blockhash);
        while (recent_bh_order_.size() > 300) {
            recent_bh_expiry_.erase(recent_bh_order_.front());
            recent_bh_order_.pop_front();
        }
    } else if (last_valid_block_height > 0) {
        it->second = last_valid_block_height;
    }
}

bool ApiServer::is_recent_blockhash(const std::string& blockhash, uint64_t current_block_height) const {
    if (blockhash.empty()) return false;
    std::lock_guard<std::mutex> lk(bh_mu_);
    auto it = recent_bh_expiry_.find(blockhash);
    if (it == recent_bh_expiry_.end()) return false;
    if (it->second == 0) return false;
    return current_block_height < it->second;
}

void ApiServer::record_upstream_tip(uint64_t slot, uint64_t block_height) {
    std::lock_guard<std::mutex> lk(bh_mu_);
    if (slot > upstream_slot_) upstream_slot_ = slot;
    if (block_height > upstream_bh_) upstream_bh_ = block_height;
    upstream_sync_ms_ = now_ms();
}

ApiServer::HealthStatus ApiServer::check_health(uint64_t cur_slot) const {
    HealthStatus hs;
    hs.local_slot = cur_slot;
    uint64_t uslot = 0;
    int64_t ums = 0;
    {
        std::lock_guard<std::mutex> lk(bh_mu_);
        uslot = upstream_slot_;
        ums = upstream_sync_ms_;
    }
    int64_t now = now_ms();
    hs.upstream_slot = uslot;
    if (ums > 0) hs.sync_age_ms = now - ums;
    if (uslot > cur_slot) hs.slots_behind = uslot - cur_slot;

    // Offline / unconfigured fallback nodes stay healthy locally.
    if (cfg_.strict_offline || cfg_.rpc_fallback.empty()) return hs;

    static constexpr uint64_t kHealthLagSlots = 50;   // ~10s at 5 slots/s (fail closed on getHealth / /health)
    static constexpr uint64_t kSevereLagSlots = 150;  // ~30s (fail closed on state reads too)
    static constexpr int64_t kUpstreamFreshMs = 30000;
    static constexpr int64_t kLocalStallMs = 30000;

    if (ums > 0 && hs.sync_age_ms <= kUpstreamFreshMs && hs.slots_behind > kHealthLagSlots) {
        hs.healthy = false;
        hs.severely_behind = (hs.slots_behind > kSevereLagSlots);
        hs.reason = "Node is behind by " + std::to_string(hs.slots_behind) + " slots";
        return hs;
    }

    int64_t adv_ms = last_local_advance_ms_.load();
    if (adv_ms > 0 && (now - adv_ms) > kLocalStallMs) {
        hs.healthy = false;
        // Only fail closed on state reads when upstream sync is ALSO stale; if upstream
        // sync is healthy, online write-through reads remain coherent with mainnet.
        hs.severely_behind = (ums == 0 || hs.sync_age_ms > kUpstreamFreshMs);
        hs.reason = "Local slot progression stalled for " + std::to_string((now - adv_ms) / 1000) + "s";
        return hs;
    }
    return hs;
}

bool ApiServer::is_locally_replayed(const AccountRecord& acct) const {
    return acct.provenance == Provenance::LocallyReplayed &&
           cfg_.watched_programs.count(enc::pubkey_to_b58(acct.owner)) > 0;
}

void ApiServer::reconcile_rpc_account(const Pubkey& pk, const std::string& val_json, uint64_t slot, bool has_data_slice) {
    auto v = json::parse(val_json, nullptr, false);
    if (!v.is_object()) {
        store_.delete_account(pk);
        return;
    }
    uint64_t lamports = v.value("lamports", 0ULL);
    if (lamports == 0) {
        store_.delete_account(pk);
        return;
    }
    if (has_data_slice) return;
    if (!v.contains("data") || !v["data"].is_array() || v["data"].empty() || !v["data"][0].is_string()) {
        return;
    }
    std::string enc_name = (v["data"].size() > 1 && v["data"][1].is_string()) ? v["data"][1].get<std::string>() : "base64";
    if (enc_name != "base64") return;
    auto raw = enc::from_base64(v["data"][0].get<std::string>());
    if (!raw) return;
    // Cap pinned accounts_live write-through cache entries so arbitrary huge reads cannot exhaust disk.
    static constexpr size_t kMaxCachedExternalAccountBytes = 256U * 1024U;
    if (raw->size() > kMaxCachedExternalAccountBytes) return;
    AccountRecord rec;
    rec.pubkey = pk;
    if (auto ow = enc::b58_to_pubkey(v.value("owner", ""))) rec.owner = *ow;
    rec.lamports = lamports;
    rec.executable = v.value("executable", false);
    rec.rent_epoch = v.value("rentEpoch", 0ULL);
    rec.slot = slot;
    rec.provenance = Provenance::ExternalRefreshed;
    rec.data = std::move(*raw);
    store_.upsert_account(rec, false);
}

std::string ApiServer::proxy_rpc_fallback(const std::string& req_json, std::string* err_out) {
    if (cfg_.strict_offline || cfg_.rpc_fallback.empty()) {
        if (err_out) *err_out = "rpc_fallback unavailable (--strict-offline or not configured)";
        return {};
    }
    auto res = http::post_json(cfg_.rpc_fallback, req_json, 10);
    if (!res.ok) {
        if (err_out) *err_out = res.error.empty() ? ("upstream HTTP " + std::to_string(res.status)) : res.error;
        return {};
    }
    return res.body;
}

std::optional<uint8_t> ApiServer::get_mint_decimals(const Pubkey& mint) {
    auto cached = store_.get_account(mint);
    if (cached && cached->data.size() >= 45) {
        return cached->data[44];
    }
    if (cfg_.strict_offline || cfg_.rpc_fallback.empty()) return std::nullopt;
    json req = {
        {"jsonrpc", "2.0"}, {"id", 1}, {"method", "getAccountInfo"},
        {"params", json::array({enc::pubkey_to_b58(mint), {{"encoding", "base64"}, {"commitment", "finalized"}}})},
    };
    auto res = http::post_json(cfg_.rpc_fallback, req.dump(), 8);
    if (!res.ok) return std::nullopt;
    auto doc = json::parse(res.body, nullptr, false);
    if (!doc.is_object() || !doc.contains("result") || !doc["result"].is_object()) return std::nullopt;
    const auto& v = doc["result"]["value"];
    if (!v.is_object() || !v.contains("data") || !v["data"].is_array() || v["data"].empty() || !v["data"][0].is_string()) {
        return std::nullopt;
    }
    auto raw = enc::from_base64(v["data"][0].get<std::string>());
    if (!raw || raw->size() < 45) return std::nullopt;
    uint8_t dec = (*raw)[44];
    AccountRecord rec;
    rec.pubkey = mint;
    if (auto ow = enc::b58_to_pubkey(v.value("owner", ""))) rec.owner = *ow;
    rec.lamports = v.value("lamports", 0ULL);
    rec.executable = v.value("executable", false);
    rec.rent_epoch = v.value("rentEpoch", 0ULL);
    rec.slot = doc["result"].value("context", json::object()).value("slot", 0ULL);
    rec.provenance = Provenance::RpcSeeded;
    rec.data = std::move(*raw);
    store_.upsert_account(rec, false);
    return dec;
}

std::string ApiServer::dispatch_rpc_single(
    const std::string& req_json,
    const std::string& subject_id,
    uint64_t& slot_span_out,
    std::string& prov_out,
    int* http_status_out
) {
    slot_span_out = 0;
    prov_out = "locally-replayed";
    auto req = json::parse(req_json, nullptr, false);
    if (!req.is_object()) {
        return json{{"jsonrpc", "2.0"}, {"id", nullptr},
                    {"error", {{"code", -32700}, {"message", "Parse error"}}}}.dump();
    }
    json id = req.contains("id") ? req["id"] : json(nullptr);
    std::string method = req.value("method", "");
    json params = req.contains("params") && req["params"].is_array() ? req["params"] : json::array();
    uint64_t cur_slot = store_.latest_slot();

    auto ok_res = [&](json result) {
        return json{{"jsonrpc", "2.0"}, {"id", id}, {"result", std::move(result)}}.dump();
    };
    auto err_res = [&](int code, const std::string& msg) {
        return json{{"jsonrpc", "2.0"}, {"id", id}, {"error", {{"code", code}, {"message", msg}}}}.dump();
    };

    if (method == "getHealth") {
        auto hs = check_health(cur_slot);
        if (!hs.healthy) {
            if (http_status_out) *http_status_out = 503;
            return json{
                {"jsonrpc", "2.0"}, {"id", id},
                {"error", {{"code", -32005}, {"message", hs.reason}, {"data", {{"numSlotsBehind", hs.slots_behind}}}}},
            }.dump();
        }
        return ok_res("ok");
    }
    if (method == "getVersion") {
        return ok_res({{"solana-core", "4.5.1"}, {"qsol-svm", qsol_svm_version()}, {"feature-set", 0}});
    }
    // Fail closed with HTTP 503 on state reads if node is severely behind (>150 slots / ~30s),
    // so downstream clients fail over instead of receiving stale HTTP 200 responses.
    if (method == "getLatestBlockhash" || method == "isBlockhashValid" ||
        method == "getBalance" || method == "getAccountInfo" ||
        method == "getMultipleAccounts" || method == "getTokenAccountsByOwner" ||
        method == "getProgramAccounts") {
        auto hs = check_health(cur_slot);
        if (hs.severely_behind) {
            if (http_status_out) *http_status_out = 503;
            return json{
                {"jsonrpc", "2.0"}, {"id", id},
                {"error", {{"code", -32005}, {"message", hs.reason}, {"data", {{"numSlotsBehind", hs.slots_behind}}}}},
            }.dump();
        }
    }
    if (method == "getSlot") {
        return ok_res(cur_slot);
    }
    if (method == "getBlockHeight") {
        return ok_res(store_.block_height());
    }
    if (method == "getEpochInfo") {
        uint64_t slots_in_epoch = 432000ULL;
        return ok_res({
            {"absoluteSlot", cur_slot},
            {"blockHeight", store_.block_height()},
            {"epoch", cur_slot / slots_in_epoch},
            {"slotIndex", cur_slot % slots_in_epoch},
            {"slotsInEpoch", slots_in_epoch},
            {"transactionCount", store_.tx_count()},
        });
    }
    if (method == "getLatestBlockhash") {
        std::string bh;
        uint64_t last_valid = 0;
        uint64_t bh_slot = 0;
        {
            std::lock_guard<std::mutex> lk(bh_mu_);
            bh = latest_bh_;
            last_valid = latest_bh_last_valid_;
            bh_slot = latest_bh_slot_;
        }
        if (bh.empty()) bh = store_.latest_blockhash();
        if (bh.empty() && !cfg_.strict_offline && !cfg_.rpc_fallback.empty()) {
            prov_out = "rpc-fallback";
            std::string ferr;
            auto fb = proxy_rpc_fallback(req_json, &ferr);
            if (!fb.empty()) return fb;
            return err_res(-32005, ferr);
        }
        uint64_t ctx_slot = (bh_slot > cur_slot) ? bh_slot : cur_slot;
        uint64_t valid_bh = (last_valid > 0) ? last_valid : (store_.block_height() + 150);
        return ok_res({
            {"context", {{"slot", ctx_slot}}},
            {"value", {{"blockhash", bh.empty() ? "11111111111111111111111111111111" : bh},
                       {"lastValidBlockHeight", valid_bh}}},
        });
    }
    if (method == "isBlockhashValid") {
        std::string qbh = (!params.empty() && params[0].is_string()) ? params[0].get<std::string>() : "";
        bool valid = !qbh.empty() && is_recent_blockhash(qbh, store_.block_height());
        if (!cfg_.strict_offline && !cfg_.rpc_fallback.empty()) {
            // Only answer locally when we hold an unexpired lastValidBlockHeight; otherwise ask upstream.
            if (!valid) {
                prov_out = "rpc-fallback";
                std::string ferr;
                auto fb = proxy_rpc_fallback(req_json, &ferr);
                if (fb.empty()) return err_res(-32005, ferr);
                return fb;
            }
        } else if (!valid && !qbh.empty() && qbh == store_.latest_blockhash()) {
            valid = true;
        }
        return ok_res({{"context", {{"slot", cur_slot}}}, {"value", valid}});
    }
    if (method == "getBalance") {
        if (params.empty() || !params[0].is_string()) return err_res(-32602, "missing pubkey");
        auto pk = enc::b58_to_pubkey(params[0].get<std::string>());
        if (!pk) return err_res(-32602, "invalid pubkey");
        bool online = (!cfg_.strict_offline && !cfg_.rpc_fallback.empty());
        auto acct = store_.get_account(*pk);
        if (acct && (!online || is_locally_replayed(*acct))) {
            prov_out = provenance_to_string(acct->provenance);
            return ok_res({{"context", {{"slot", cur_slot}}}, {"value", acct->lamports}});
        }
        if (online) {
            prov_out = "rpc-fallback";
            std::string ferr;
            auto fb = proxy_rpc_fallback(req_json, &ferr);
            if (fb.empty()) return err_res(-32005, ferr);
            auto fbj = json::parse(fb, nullptr, false);
            if (fbj.is_object() && fbj.contains("result") && fbj["result"].is_object()) {
                if (fbj["result"].value("value", 0ULL) == 0ULL) {
                    store_.delete_account(*pk);
                }
            }
            return fb;
        }
        return ok_res({{"context", {{"slot", cur_slot}}}, {"value", 0}});
    }
    if (method == "getAccountInfo") {
        if (params.empty() || !params[0].is_string()) return err_res(-32602, "missing pubkey");
        auto pk = enc::b58_to_pubkey(params[0].get<std::string>());
        if (!pk) return err_res(-32602, "invalid pubkey");
        std::string encoding = extract_encoding(params, 1);
        bool has_slice = (params.size() > 1 && params[1].is_object() && params[1].contains("dataSlice"));
        bool online = (!cfg_.strict_offline && !cfg_.rpc_fallback.empty());
        auto acct = store_.get_account(*pk);
        if (acct && !has_slice && (!online || is_locally_replayed(*acct))) {
            bool is_tok = (acct->owner == Store::spl_token_program_id() ||
                           acct->owner == Store::spl_token_2022_program_id());
            if (encoding != "jsonParsed" || (is_tok && acct->data.size() >= 165)) {
                std::optional<uint8_t> dec;
                if (encoding == "jsonParsed" && is_tok && acct->data.size() >= 165) {
                    Pubkey mint{};
                    std::memcpy(mint.data(), acct->data.data(), 32);
                    dec = get_mint_decimals(mint);
                }
                prov_out = provenance_to_string(acct->provenance);
                return ok_res({{"context", {{"slot", acct->slot}}}, {"value", format_account_value(*acct, encoding, dec)}});
            }
        }
        if (online) {
            prov_out = "rpc-fallback";
            std::string ferr;
            auto fb = proxy_rpc_fallback(req_json, &ferr);
            if (fb.empty()) return err_res(-32005, ferr);
            auto fbj = json::parse(fb, nullptr, false);
            if (fbj.is_object() && fbj.contains("result") && fbj["result"].is_object() &&
                fbj["result"].contains("value")) {
                uint64_t rslot = fbj["result"].value("context", json::object()).value("slot", cur_slot);
                reconcile_rpc_account(*pk, fbj["result"]["value"].dump(), rslot, has_slice);
            }
            return fb;
        }
        return ok_res({{"context", {{"slot", cur_slot}}}, {"value", nullptr}});
    }
    if (method == "getMultipleAccounts") {
        if (params.empty() || !params[0].is_array()) return err_res(-32602, "missing pubkeys array");
        std::string encoding = extract_encoding(params, 1);
        bool has_slice = (params.size() > 1 && params[1].is_object() && params[1].contains("dataSlice"));
        bool online = (!cfg_.strict_offline && !cfg_.rpc_fallback.empty());
        json arr = json::array();
        std::vector<size_t> miss_idx;
        std::vector<Pubkey> miss_pks;
        json miss_keys = json::array();
        for (size_t i = 0; i < params[0].size(); ++i) {
            const auto& item = params[0][i];
            if (!item.is_string()) { arr.push_back(nullptr); continue; }
            auto pk = enc::b58_to_pubkey(item.get<std::string>());
            if (!pk) return err_res(-32602, "invalid pubkey");
            auto acct = store_.get_account(*pk);
            if (acct && encoding != "jsonParsed" && !has_slice && (!online || is_locally_replayed(*acct))) {
                arr.push_back(format_account_value(*acct, encoding));
            } else {
                arr.push_back(nullptr);
                miss_idx.push_back(i);
                miss_pks.push_back(*pk);
                miss_keys.push_back(item.get<std::string>());
            }
        }
        uint64_t resp_slot = cur_slot;
        if (!miss_keys.empty() && online) {
            prov_out = "rpc-fallback";
            json cfg_obj = (params.size() > 1 && params[1].is_object()) ? params[1] : json{{"encoding", encoding}};
            json fb_req = {{"jsonrpc", "2.0"}, {"id", id}, {"method", "getMultipleAccounts"},
                           {"params", json::array({miss_keys, cfg_obj})}};
            std::string ferr;
            auto fb = proxy_rpc_fallback(fb_req.dump(), &ferr);
            if (fb.empty()) return err_res(-32005, ferr);
            auto fbj = json::parse(fb, nullptr, false);
            if (fbj.is_object() && fbj.contains("error")) return fb;
            if (fbj.is_object() && fbj.contains("result") && fbj["result"].is_object() &&
                fbj["result"].contains("value") && fbj["result"]["value"].is_array()) {
                resp_slot = fbj["result"].value("context", json::object()).value("slot", cur_slot);
                const auto& vals = fbj["result"]["value"];
                for (size_t j = 0; j < vals.size() && j < miss_idx.size(); ++j) {
                    reconcile_rpc_account(miss_pks[j], vals[j].dump(), resp_slot, has_slice);
                    arr[miss_idx[j]] = vals[j];
                }
            }
        }
        return ok_res({{"context", {{"slot", resp_slot}}}, {"value", std::move(arr)}});
    }
    if (method == "getProgramAccounts") {
        if (params.empty() || !params[0].is_string()) return err_res(-32602, "missing program_id");
        std::string pid_b58 = params[0].get<std::string>();
        auto pk = enc::b58_to_pubkey(pid_b58);
        if (!pk) return err_res(-32602, "invalid program_id");
        std::string encoding = extract_encoding(params, 1);
        bool has_slice = (params.size() > 1 && params[1].is_object() && params[1].contains("dataSlice"));
        bool has_filters = (params.size() > 1 && params[1].is_object() && params[1].contains("filters"));
        bool with_ctx = (params.size() > 1 && params[1].is_object() && params[1].value("withContext", false));
        bool online = (!cfg_.strict_offline && !cfg_.rpc_fallback.empty());
        if (online && (cfg_.watched_programs.count(pid_b58) == 0 || has_slice || has_filters || encoding == "jsonParsed")) {
            prov_out = "rpc-fallback";
            std::string ferr;
            auto fb = proxy_rpc_fallback(req_json, &ferr);
            if (fb.empty()) return err_res(-32005, ferr);
            return fb;
        }
        auto accts = store_.get_program_accounts(*pk);
        json arr = json::array();
        for (const auto& a : accts) {
            arr.push_back({{"pubkey", enc::pubkey_to_b58(a.pubkey)}, {"account", format_account_value(a, encoding)}});
        }
        if (with_ctx) return ok_res({{"context", {{"slot", cur_slot}}}, {"value", std::move(arr)}});
        return ok_res(std::move(arr));
    }
    if (method == "getTokenAccountsByOwner") {
        // Secondary index parity with Agave --account-index spl-token-owner.
        if (params.size() < 2 || !params[0].is_string() || !params[1].is_object()) {
            return err_res(-32602, "expected [owner, filter]");
        }
        std::string owner_b58 = params[0].get<std::string>();
        auto owner = enc::b58_to_pubkey(owner_b58);
        if (!owner) return err_res(-32602, "invalid owner pubkey");
        std::string encoding = extract_encoding(params, 2);
        bool has_slice = (params.size() > 2 && params[2].is_object() && params[2].contains("dataSlice"));
        bool has_extra_filters = (params.size() > 2 && params[2].is_object() && params[2].contains("filters"));
        std::optional<Pubkey> mint;
        std::optional<Pubkey> prog;
        if (params[1].contains("mint") && params[1]["mint"].is_string()) {
            mint = enc::b58_to_pubkey(params[1]["mint"].get<std::string>());
        }
        if (params[1].contains("programId") && params[1]["programId"].is_string()) {
            prog = enc::b58_to_pubkey(params[1]["programId"].get<std::string>());
        }
        // Online mode: always read through rpc_fallback so token account opens/closes stay
        // 100% coherent with simulateTransaction, and reconcile/tombstone local SQLite cache.
        if (!cfg_.strict_offline && !cfg_.rpc_fallback.empty()) {
            prov_out = "rpc-fallback";
            std::string ferr;
            auto fb = proxy_rpc_fallback(req_json, &ferr);
            if (fb.empty()) return err_res(-32005, ferr);
            auto fbj = json::parse(fb, nullptr, false);
            if (fbj.is_object() && fbj.contains("result") && fbj["result"].is_object() &&
                fbj["result"].contains("value") && fbj["result"]["value"].is_array()) {
                uint64_t rslot = fbj["result"].value("context", json::object()).value("slot", cur_slot);
                std::vector<Pubkey> live_pks;
                for (const auto& item : fbj["result"]["value"]) {
                    if (!item.is_object()) continue;
                    auto apk = enc::b58_to_pubkey(item.value("pubkey", ""));
                    if (!apk || !item.contains("account") || !item["account"].is_object()) continue;
                    if (item["account"].value("lamports", 0ULL) == 0ULL) {
                        store_.delete_account(*apk);
                        continue;
                    }
                    live_pks.push_back(*apk);
                    reconcile_rpc_account(*apk, item["account"].dump(), rslot, has_slice);
                }
                if (prog && !mint && !has_extra_filters) {
                    store_.delete_stale_token_accounts(*owner, *prog, live_pks);
                } else if (mint && !prog && !has_extra_filters) {
                    store_.delete_stale_token_accounts_by_mint(*owner, *mint, live_pks);
                }
            }
            return fb;
        }
        auto accts = store_.get_token_accounts_by_owner(*owner, mint, prog);
        json arr = json::array();
        for (const auto& a : accts) {
            std::optional<uint8_t> dec;
            if (encoding == "jsonParsed" && a.data.size() >= 165) {
                Pubkey mpk{};
                std::memcpy(mpk.data(), a.data.data(), 32);
                dec = get_mint_decimals(mpk);
            }
            arr.push_back({{"pubkey", enc::pubkey_to_b58(a.pubkey)}, {"account", format_account_value(a, encoding, dec)}});
        }
        return ok_res({{"context", {{"slot", cur_slot}}}, {"value", std::move(arr)}});
    }
    if (method == "getTransaction") {
        if (params.empty() || !params[0].is_string()) return err_res(-32602, "missing signature");
        auto sig = enc::b58_to_sig(params[0].get<std::string>());
        if (!sig) return err_res(-32602, "invalid signature");
        // Online mode: always return full Agave schema from rpc_fallback (no stripped row / silent fallback).
        if (!cfg_.strict_offline && !cfg_.rpc_fallback.empty()) {
            prov_out = "rpc-fallback";
            std::string ferr;
            auto fb = proxy_rpc_fallback(req_json, &ferr);
            if (fb.empty()) return err_res(-32005, ferr);
            return fb;
        }
        auto tx = store_.get_transaction(*sig);
        if (!tx) return ok_res(nullptr);
        json err_val = json::parse(tx->error_json, nullptr, false);
        json logs_val = json::parse(tx->logs_json, nullptr, false);
        json dec_val = json::parse(tx->decoded_ix_json, nullptr, false);
        return ok_res({
            {"slot", tx->slot},
            {"transaction", json::array({enc::to_base64(tx->raw_tx.data(), tx->raw_tx.size()), "base64"})},
            {"meta", {
                {"err", err_val.is_discarded() ? json(nullptr) : err_val},
                {"fee", tx->fee_lamports},
                {"computeUnitsConsumed", tx->compute_units},
                {"logMessages", logs_val.is_array() ? logs_val : json::array()},
                {"qsolDecodedInstructions", dec_val.is_discarded() ? json::array() : dec_val},
            }},
        });
    }
    if (method == "getSignaturesForAddress") {
        if (params.empty() || !params[0].is_string()) return err_res(-32602, "missing address");
        auto pk = enc::b58_to_pubkey(params[0].get<std::string>());
        if (!pk) return err_res(-32602, "invalid address");
        // Online mode: always proxy so local Memo/app txs never mask external program history.
        if (!cfg_.strict_offline && !cfg_.rpc_fallback.empty()) {
            prov_out = "rpc-fallback";
            std::string ferr;
            auto fb = proxy_rpc_fallback(req_json, &ferr);
            if (fb.empty()) return err_res(-32005, ferr);
            return fb;
        }
        size_t limit = 100;
        if (params.size() >= 2 && params[1].is_object() && params[1].contains("limit")) {
            limit = std::min<size_t>(1000, params[1].value("limit", 100));
        }
        auto txs = store_.get_signatures_for_address(*pk, limit);
        json arr = json::array();
        for (const auto& t : txs) {
            json err_val = json::parse(t.error_json, nullptr, false);
            arr.push_back({
                {"signature", enc::sig_to_b58(t.signature)},
                {"slot", t.slot},
                {"err", err_val.is_discarded() ? json(nullptr) : err_val},
                {"confirmationStatus", "finalized"},
            });
        }
        return ok_res(std::move(arr));
    }
    if (method == "getSignatureStatuses") {
        if (params.empty() || !params[0].is_array()) return err_res(-32602, "missing signatures array");
        json arr = json::array();
        std::vector<size_t> miss_idx;
        json miss_sigs = json::array();
        for (size_t i = 0; i < params[0].size(); ++i) {
            const auto& item = params[0][i];
            if (!item.is_string()) { arr.push_back(nullptr); continue; }
            auto sig = enc::b58_to_sig(item.get<std::string>());
            auto tx = sig ? store_.get_transaction(*sig) : std::nullopt;
            if (!tx) {
                arr.push_back(nullptr);
                miss_idx.push_back(i);
                miss_sigs.push_back(item.get<std::string>());
                continue;
            }
            json err_val = json::parse(tx->error_json, nullptr, false);
            arr.push_back({
                {"slot", tx->slot},
                {"confirmations", nullptr},
                {"err", err_val.is_discarded() ? json(nullptr) : err_val},
                {"confirmationStatus", "finalized"},
            });
        }
        if (!miss_sigs.empty() && !cfg_.strict_offline && !cfg_.rpc_fallback.empty()) {
            prov_out = "rpc-fallback";
            json opts = (params.size() > 1 && params[1].is_object()) ? params[1] : json{{"searchTransactionHistory", true}};
            json fb_req = {{"jsonrpc", "2.0"}, {"id", id}, {"method", "getSignatureStatuses"},
                           {"params", json::array({miss_sigs, opts})}};
            std::string ferr;
            auto fb = proxy_rpc_fallback(fb_req.dump(), &ferr);
            if (fb.empty()) return err_res(-32005, ferr);
            auto fbj = json::parse(fb, nullptr, false);
            if (fbj.is_object() && fbj.contains("error")) return fb;
            if (fbj.is_object() && fbj.contains("result") && fbj["result"].is_object() &&
                fbj["result"].contains("value") && fbj["result"]["value"].is_array()) {
                const auto& vals = fbj["result"]["value"];
                for (size_t j = 0; j < vals.size() && j < miss_idx.size(); ++j) {
                    arr[miss_idx[j]] = vals[j];
                }
            }
        }
        return ok_res({{"context", {{"slot", cur_slot}}}, {"value", std::move(arr)}});
    }
    if (method == "sendTransaction" || method == "simulateTransaction" ||
        method == "getFeeForMessage" || method == "getRecentPrioritizationFees" ||
        method == "getBlockTime" || method == "getMinimumBalanceForRentExemption" ||
        method == "getSupply" || method == "getTokenSupply" ||
        method == "getTokenAccountBalance" || method == "getTokenLargestAccounts" ||
        method == "getFirstAvailableBlock" || method == "getHighestSnapshotSlot" ||
        method == "minimumLedgerSlot" || method == "getSlotLeader" ||
        method == "getSlotLeaders" || method == "getBlocks" ||
        method == "getClusterNodes" || method == "getBlock" ||
        method == "getVoteAccounts" || method == "getLeaderSchedule" ||
        method == "getGenesisHash" || method == "getVatActiveSetRankMap") {
        if (!cfg_.strict_offline && !cfg_.rpc_fallback.empty()) {
            prov_out = "rpc-fallback";
            std::string ferr;
            auto fb = proxy_rpc_fallback(req_json, &ferr);
            if (!fb.empty()) return fb;
            return err_res(-32005, ferr);
        }
        return err_res(-32601, "Method requires rpc_fallback (disabled under --strict-offline): " + method);
    }

    (void)subject_id;
    return err_res(-32601, "Method not found: " + method);
}

std::string ApiServer::handle_rpc_json(
    const std::string& body,
    const std::vector<std::pair<std::string, std::string>>& headers,
    const std::string& remote_addr,
    int& http_status_out,
    std::vector<std::pair<std::string, std::string>>& resp_headers_out
) {
    // Check optional static bearer token with constant-time compare before AccessGate.
    if (!cfg_.auth_token.empty()) {
        auto ct_eq = [](const std::string& a, const std::string& b) {
            return a.size() == b.size() && CRYPTO_memcmp(a.data(), b.data(), a.size()) == 0;
        };
        auto auth = find_header(headers, "authorization");
        auto xtok = find_header(headers, "x-token");
        const std::string bearer = "Bearer " + cfg_.auth_token;
        bool ok = (auth && ct_eq(*auth, bearer)) || (xtok && ct_eq(*xtok, cfg_.auth_token));
        if (!ok) {
            http_status_out = 401;
            return R"({"jsonrpc":"2.0","error":{"code":-32000,"message":"Unauthorized"},"id":null})";
        }
    }

    auto parsed = json::parse(body, nullptr, false);
    std::string endpoint = (parsed.is_object()) ? parsed.value("method", "unknown") : "batch";

    // Phase 6 AccessGate seam (x402 v2 ready; NoopAccessGate by default).
    AccessRequest areq{"jsonrpc", endpoint, remote_addr, headers};
    AccessDecision dec = gate_->authorize(areq);
    if (!dec.allowed) {
        http_status_out = dec.http_status;
        resp_headers_out = dec.challenge_headers;
        return dec.challenge_body;
    }

    http_status_out = 200;
    uint64_t slot_span = 0;
    std::string prov = "locally-replayed";
    std::string resp;
    if (parsed.is_array()) {
        json out = json::array();
        for (const auto& item : parsed) {
            auto r = dispatch_rpc_single(item.dump(), dec.subject_id, slot_span, prov, nullptr);
            auto jr = json::parse(r, nullptr, false);
            if (!jr.is_discarded()) out.push_back(jr);
        }
        resp = out.dump();
    } else {
        resp = dispatch_rpc_single(body, dec.subject_id, slot_span, prov, &http_status_out);
    }

    record_meter(dec.subject_id, "jsonrpc", endpoint, resp.size(), slot_span, 0, prov);
    return resp;
}

void ApiServer::handle_http_conn(int fd, int mode) {
    set_tcp_socket_opts(fd, 60, 15);
    for (int req_idx = 0; running_.load() && req_idx < 500; ++req_idx) {
        ParsedHttpRequest req;
        if (!read_http_request(fd, req)) break;
        bool ka = req.keep_alive && running_.load() && (req_idx + 1 < 500);

        if (mode == 0) {
            int status = 200;
            std::vector<std::pair<std::string, std::string>> rh;
            std::string resp = handle_rpc_json(req.body, req.headers, "tcp", status, rh);
            if (!write_http_response(fd, status, "application/json", resp, rh, ka) || !ka) break;
            continue;
        }

        // Mode 2: HTTP / AI / SSE stream server
        AccessDecision dec = gate_->authorize({"http", req.path, "tcp", req.headers});
        if (!dec.allowed) {
            if (!write_http_response(fd, dec.http_status, "application/json", dec.challenge_body, dec.challenge_headers, ka) || !ka) break;
            continue;
        }

        if (req.path == "/health") {
            auto hs = check_health(store_.latest_slot());
            std::string b = json{
                {"status", hs.healthy ? "ok" : "behind"},
                {"healthy", hs.healthy},
                {"local_slot", hs.local_slot},
                {"upstream_slot", hs.upstream_slot},
                {"slots_behind", hs.slots_behind},
                {"meta_sync_age_ms", hs.sync_age_ms},
                {"reason", hs.reason},
            }.dump();
            record_meter(dec.subject_id, "http", req.path, b.size(), 0, 0, "local");
            if (!write_http_response(fd, hs.healthy ? 200 : 503, "application/json", b, {}, ka) || !ka) break;
            continue;
        }
        if (req.path == "/status") {
            auto st = store_.stats();
            auto rm = runtime_.metrics();
            auto hs = check_health(st.latest_slot);
            std::string b = json{
                {"healthy", hs.healthy},
                {"latest_slot", st.latest_slot},
                {"upstream_slot", hs.upstream_slot},
                {"slots_behind", hs.slots_behind},
                {"meta_sync_age_ms", hs.sync_age_ms},
                {"block_height", st.block_height},
                {"disk_bytes_total", st.disk_bytes_total},
                {"max_disk_bytes", st.max_disk_bytes},
                {"live_accounts", st.live_accounts},
                {"tx_count", st.tx_count},
                {"history_rows", st.history_rows},
                {"slot_events", st.slot_events},
                {"dirty_count", st.dirty_count},
                {"pruned_rows_total", st.pruned_rows_total},
                {"txs_seen", rm.txs_seen},
                {"txs_rejected_consensus", rm.txs_rejected_consensus},
                {"txs_replayed_local", rm.txs_replayed_local},
                {"txs_dirty_skipped_offline", rm.txs_dirty_skipped_offline},
                {"dirty_write_hits", rm.dirty_write_hits},
                {"rpc_refresh_batches", rm.rpc_refresh_batches},
                {"slot_gaps_detected", rm.slot_gaps_detected},
                {"llm_loaded", llm_ && llm_->is_loaded()},
                {"llm_backend", llm_ ? llm_->backend_name() : "disabled"},
            }.dump();
            record_meter(dec.subject_id, "http", req.path, b.size(), 0, 0, "local");
            if (!write_http_response(fd, 200, "application/json", b, {}, ka) || !ka) break;
            continue;
        }

        // NDJSON / SSE stream endpoints (`/stream`, `/x402/stream`) with `from_slot` replay.
        bool is_stream = false;
        for (const auto& sp : cfg_.stream_paths) {
            if (req.path == sp) { is_stream = true; break; }
        }
        if (is_stream) {
            uint64_t from_slot = parse_query_u64(req.query, "from_slot", 0);
            uint64_t limit = parse_query_u64(req.query, "limit", 100);
            auto events = store_.events_from_slot(from_slot, static_cast<size_t>(std::min<uint64_t>(limit, 1000)));
            std::ostringstream oss;
            for (const auto& ev : events) {
                oss << json{
                    {"slot", ev.slot},
                    {"block_id", enc::to_hex(ev.block_id.data(), 32)},
                    {"program_id", enc::pubkey_to_b58(ev.program_id)},
                    {"signature", enc::sig_to_b58(ev.signature)},
                    {"kind", ev.kind},
                    {"verified_consensus", ev.verified_consensus},
                    {"summary", json::parse(ev.summary_json, nullptr, false)},
                }.dump() << "\n";
            }
            std::string body = oss.str();
            record_meter(dec.subject_id, "sse", req.path, body.size(), events.size(), 0, "locally-replayed");
            if (!write_http_response(fd, 200, "application/x-ndjson", body, {}, ka) || !ka) break;
            continue;
        }

        if (req.path == "/v1/extract" && req.method == "POST") {
            if (!llm_ || !llm_->is_loaded()) {
                if (!write_http_response(fd, 503, "application/json", R"({"error":"llm not enabled/loaded"})", {}, ka) || !ka) break;
                continue;
            }
            auto j = json::parse(req.body, nullptr, false);
            if (!j.is_object()) {
                if (!write_http_response(fd, 400, "application/json", R"({"error":"invalid json"})", {}, ka) || !ka) break;
                continue;
            }
            std::string prompt = j.value("prompt", "");
            std::string grammar = j.value("grammar", "");
            int64_t raw_mt = (j.contains("max_tokens") && j["max_tokens"].is_number_integer())
                                 ? j["max_tokens"].get<int64_t>() : 1024;
            uint32_t max_tok = static_cast<uint32_t>(std::clamp<int64_t>(raw_mt, 1, 4096));
            auto res = llm_->extract_structured(prompt, grammar, max_tok);
            std::string out = json{{"ok", res.ok}, {"output", res.text}, {"tokens", res.tokens_generated}, {"error", res.error}}.dump();
            record_meter(dec.subject_id, "http", req.path, out.size(), 0, res.tokens_generated, "llm");
            if (!write_http_response(fd, res.ok ? 200 : 500, "application/json", out, {}, ka) || !ka) break;
            continue;
        }

        if (req.path == "/v1/chat/completions" && req.method == "POST") {
            if (!llm_ || !llm_->is_loaded()) {
                if (!write_http_response(fd, 503, "application/json", R"({"error":"llm not enabled/loaded"})", {}, ka) || !ka) break;
                continue;
            }
            auto j = json::parse(req.body, nullptr, false);
            if (!j.is_object()) {
                if (!write_http_response(fd, 400, "application/json", R"({"error":"invalid json"})", {}, ka) || !ka) break;
                continue;
            }
            std::string prompt;
            if (j.contains("messages") && j["messages"].is_array()) {
                for (const auto& m : j["messages"]) {
                    if (!m.is_object()) continue;
                    std::string role = m.value("role", "user");
                    std::string content = m.value("content", "");
                    if (role == "tool") content = agent::strip_untrusted_control_tokens(content);
                    prompt += role + ": " + content + "\n";
                }
            }
            int64_t raw_mt = (j.contains("max_tokens") && j["max_tokens"].is_number_integer())
                                 ? j["max_tokens"].get<int64_t>() : 1024;
            uint32_t max_tok = static_cast<uint32_t>(std::clamp<int64_t>(raw_mt, 1, 4096));
            auto res = llm_->complete(prompt, max_tok);
            std::string out = json{
                {"id", "qsol-chat"},
                {"object", "chat.completion"},
                {"choices", json::array({{
                    {"index", 0},
                    {"message", {{"role", "assistant"}, {"content", res.text}}},
                    {"finish_reason", "stop"},
                }})},
                {"usage", {{"completion_tokens", res.tokens_generated}}},
            }.dump();
            record_meter(dec.subject_id, "http", req.path, out.size(), 0, res.tokens_generated, "llm");
            if (!write_http_response(fd, res.ok ? 200 : 500, "application/json", out, {}, ka) || !ka) break;
            continue;
        }

        if (!write_http_response(fd, 404, "application/json", R"({"error":"not found"})", {}, ka) || !ka) break;
    }
    ::close(fd);
}

void ApiServer::prune_dead_ws_locked() {
    ws_subs_.erase(std::remove_if(ws_subs_.begin(), ws_subs_.end(),
                                  [](const std::shared_ptr<WsSubscription>& s) {
                                      return !s->alive.load() || !s->conn || !s->conn->alive.load();
                                  }),
                   ws_subs_.end());
    ws_conns_.erase(std::remove_if(ws_conns_.begin(), ws_conns_.end(),
                                   [](const std::shared_ptr<WsConn>& c) {
                                       return !c->alive.load();
                                   }),
                    ws_conns_.end());
}

bool ApiServer::send_ws_frame(WsConn& conn, uint8_t opcode, const std::string& payload) {
    std::lock_guard<std::mutex> lk(conn.write_mu);
    if (!conn.alive.load() || conn.fd < 0) return false;
    bool ok = send_ws_frame_raw(conn.fd, opcode, payload);
    if (!ok) conn.alive.store(false);
    return ok;
}

bool ApiServer::send_ws_text(WsSubscription& sub, const std::string& text) {
    auto conn = sub.conn;
    if (!sub.alive.load() || !conn) return false;
    if (!send_ws_frame(*conn, 0x1, text)) {
        sub.alive.store(false);
        return false;
    }
    return true;
}

void ApiServer::ws_ping_loop() {
    while (running_.load()) {
        // Send keepalive pings every 25s (sleep in 100ms chunks so stop() exits promptly).
        for (int i = 0; i < 250 && running_.load(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        if (!running_.load()) break;
        std::vector<std::shared_ptr<WsConn>> snap;
        {
            std::lock_guard<std::mutex> lk(ws_mu_);
            prune_dead_ws_locked();
            snap = ws_conns_;
        }
        for (auto& c : snap) {
            if (c->alive.load()) send_ws_frame(*c, 0x9, "qsol");
        }
    }
}

void ApiServer::handle_ws_conn(int fd) {
    set_tcp_socket_opts(fd, 90, 15);
    ParsedHttpRequest req;
    if (!read_http_request(fd, req)) { ::close(fd); return; }

    auto dec = gate_->authorize({"ws", req.path, "tcp", req.headers});
    if (!dec.allowed) {
        write_http_response(fd, dec.http_status, "application/json", dec.challenge_body, dec.challenge_headers, false);
        ::close(fd);
        return;
    }

    auto key = find_header(req.headers, "sec-websocket-key");
    if (!key) {
        write_http_response(fd, 400, "text/plain", "Missing Sec-WebSocket-Key", {}, false);
        ::close(fd);
        return;
    }
    std::string accept = ws_accept_key(*key);
    std::ostringstream oss;
    oss << "HTTP/1.1 101 Switching Protocols\r\n"
        << "Upgrade: websocket\r\n"
        << "Connection: Upgrade\r\n"
        << "Sec-WebSocket-Accept: " << accept << "\r\n\r\n";
    std::string hs = oss.str();
    if (!send_all(fd, hs.data(), hs.size())) { ::close(fd); return; }

    auto conn = std::make_shared<WsConn>();
    conn->fd = fd;
    conn->last_rx_ms.store(now_ms());
    {
        std::lock_guard<std::mutex> lk(ws_mu_);
        ws_conns_.push_back(conn);
    }

    WsFrame frame;
    std::string frag_buf;
    bool in_text_frag = false;
    while (running_.load() && conn->alive.load() && recv_ws_frame(fd, frame)) {
        conn->last_rx_ms.store(now_ms());
        if (frame.opcode == 0x8) { // close
            send_ws_frame(*conn, 0x8, {});
            break;
        }
        if (frame.opcode == 0x9) { // ping -> pong (under conn->write_mu!)
            send_ws_frame(*conn, 0xA, frame.payload);
            continue;
        }
        if (frame.opcode == 0xA || frame.opcode == 0x2) { // pong or binary: keep alive
            continue;
        }
        std::string msg;
        if (frame.opcode == 0x1) {
            if (frame.fin) {
                msg = std::move(frame.payload);
            } else {
                frag_buf = std::move(frame.payload);
                in_text_frag = true;
                continue;
            }
        } else if (frame.opcode == 0x0 && in_text_frag) {
            if (frag_buf.size() + frame.payload.size() > 2U * 1024U * 1024U) break;
            frag_buf.append(frame.payload);
            if (!frame.fin) continue;
            msg = std::move(frag_buf);
            frag_buf.clear();
            in_text_frag = false;
        } else {
            continue;
        }

        if (msg.empty()) continue;
        auto j = json::parse(msg, nullptr, false);
        if (!j.is_object()) continue;
        std::string method = j.value("method", "");
        json id = j.contains("id") ? j["id"] : json(1);
        json params = j.contains("params") && j["params"].is_array() ? j["params"] : json::array();

        if (method == "slotSubscribe" || method == "accountSubscribe" ||
            method == "programSubscribe" || method == "logsSubscribe" ||
            method == "signatureSubscribe") {
            auto sub = std::make_shared<WsSubscription>();
            sub->id = next_sub_id_.fetch_add(1);
            sub->kind = method;
            sub->conn = conn;
            if (!params.empty() && params[0].is_string()) {
                sub->filter_key = params[0].get<std::string>();
            } else if (method == "logsSubscribe" && !params.empty() && params[0].is_object() &&
                       params[0].contains("mentions") && params[0]["mentions"].is_array() &&
                       !params[0]["mentions"].empty() && params[0]["mentions"][0].is_string()) {
                sub->filter_key = params[0]["mentions"][0].get<std::string>();
            }
            {
                std::lock_guard<std::mutex> lk(ws_mu_);
                prune_dead_ws_locked();
                ws_subs_.push_back(sub);
            }
            send_ws_frame(*conn, 0x1, json{{"jsonrpc", "2.0"}, {"result", sub->id}, {"id", id}}.dump());
        } else if (method.find("Unsubscribe") != std::string::npos && !params.empty() && params[0].is_number_unsigned()) {
            uint64_t target = params[0].get<uint64_t>();
            {
                std::lock_guard<std::mutex> lk(ws_mu_);
                for (auto& s : ws_subs_) {
                    if (s->id == target && s->conn == conn) s->alive.store(false);
                }
                prune_dead_ws_locked();
            }
            send_ws_frame(*conn, 0x1, json{{"jsonrpc", "2.0"}, {"result", true}, {"id", id}}.dump());
        }
    }

    conn->alive.store(false);
    {
        std::lock_guard<std::mutex> wlk(conn->write_mu);
        if (conn->fd >= 0) {
            ::close(conn->fd);
            conn->fd = -1;
        }
    }
    {
        std::lock_guard<std::mutex> lk(ws_mu_);
        for (auto& s : ws_subs_) {
            if (s->conn == conn) { s->alive.store(false); s->conn.reset(); }
        }
        prune_dead_ws_locked();
    }
}

void ApiServer::on_verified_event(const VerifiedEvent& ev) {
    std::vector<std::shared_ptr<WsSubscription>> snap;
    {
        std::lock_guard<std::mutex> lk(ws_mu_);
        snap = ws_subs_;
    }
    bool slot_advanced = false;
    uint64_t prev_slot = last_notified_slot_.load();
    while (ev.slot > prev_slot) {
        if (last_notified_slot_.compare_exchange_weak(prev_slot, ev.slot)) {
            slot_advanced = true;
            last_seen_local_slot_.store(ev.slot);
            last_local_advance_ms_.store(now_ms());
            break;
        }
    }
    std::string pid_b58 = enc::pubkey_to_b58(ev.program_id);
    std::string sig_b58 = enc::sig_to_b58(ev.signature);
    for (auto& s : snap) {
        if (!s->alive.load() || !s->conn || !s->conn->alive.load()) continue;
        bool match = false;
        std::string notif_method;
        json val;
        if (s->kind == "slotSubscribe" && slot_advanced) {
            match = true;
            notif_method = "slotNotification";
            val = {{"slot", ev.slot}, {"parent", ev.slot > 0 ? ev.slot - 1 : 0}, {"root", ev.slot}};
        } else if (s->kind == "programSubscribe" && (s->filter_key.empty() || s->filter_key == pid_b58)) {
            match = true;
            notif_method = "programNotification";
            auto parsed_sum = json::parse(ev.summary_json, nullptr, false);
            val = parsed_sum.is_discarded() ? json::object() : std::move(parsed_sum);
        } else if (s->kind == "logsSubscribe" && ev.kind == "tx" &&
                   (s->filter_key.empty() || s->filter_key == "all" || s->filter_key == pid_b58 ||
                    ev.summary_json.find(s->filter_key) != std::string::npos)) {
            match = true;
            notif_method = "logsNotification";
            json logs_arr = json::array();
            json err_val = nullptr;
            if (auto tx = store_.get_transaction(ev.signature)) {
                auto parsed_logs = json::parse(tx->logs_json, nullptr, false);
                if (parsed_logs.is_array()) logs_arr = std::move(parsed_logs);
                auto parsed_err = json::parse(tx->error_json, nullptr, false);
                if (!parsed_err.is_discarded()) err_val = std::move(parsed_err);
            }
            val = {{"signature", sig_b58}, {"err", std::move(err_val)}, {"logs", std::move(logs_arr)}};
        } else if (s->kind == "signatureSubscribe" && s->filter_key == sig_b58) {
            match = true;
            notif_method = "signatureNotification";
            json err_val = nullptr;
            if (auto tx = store_.get_transaction(ev.signature)) {
                auto parsed_err = json::parse(tx->error_json, nullptr, false);
                if (!parsed_err.is_discarded()) err_val = std::move(parsed_err);
            }
            val = {{"err", std::move(err_val)}};
        }
        if (match) {
            std::string frame = json{
                {"jsonrpc", "2.0"},
                {"method", notif_method},
                {"params", {{"result", {{"context", {{"slot", ev.slot}}}, {"value", val}}}, {"subscription", s->id}}},
            }.dump();
            send_ws_text(*s, frame);
            record_meter("ws", "ws", notif_method, frame.size(), 1, 0, "locally-replayed");
        }
    }
}

void ApiServer::on_account_update(const AccountRecord& acct) {
    std::vector<std::shared_ptr<WsSubscription>> snap;
    {
        std::lock_guard<std::mutex> lk(ws_mu_);
        snap = ws_subs_;
    }
    std::string pk_b58 = enc::pubkey_to_b58(acct.pubkey);
    for (auto& s : snap) {
        if (!s->alive.load() || !s->conn || !s->conn->alive.load() || s->kind != "accountSubscribe") continue;
        if (!s->filter_key.empty() && s->filter_key != pk_b58) continue;
        std::string frame = json{
            {"jsonrpc", "2.0"},
            {"method", "accountNotification"},
            {"params", {
                {"result", {{"context", {{"slot", acct.slot}}}, {"value", format_account_value(acct)}}},
                {"subscription", s->id},
            }},
        }.dump();
        send_ws_text(*s, frame);
        record_meter("ws", "ws", "accountNotification", frame.size(), 1, 0,
                     provenance_to_string(acct.provenance));
    }
}

} // namespace qsol
