#include "api/api_server.hpp"

#include <arpa/inet.h>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <netdb.h>
#include <netinet/in.h>
#include <sstream>
#include <sys/socket.h>
#include <unistd.h>

#include <nlohmann/json.hpp>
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

bool send_all(int fd, const void* data, size_t len) {
    const auto* p = static_cast<const uint8_t*>(data);
    while (len > 0) {
        ssize_t n = ::send(fd, p, len, 0);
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
        case 503: return "Service Unavailable";
        default:  return "OK";
    }
}

void write_http_response(int fd, int status, const std::string& content_type,
                         const std::string& body,
                         const std::vector<std::pair<std::string, std::string>>& extra_headers = {}) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << http_status_text(status) << "\r\n";
    oss << "Content-Type: " << content_type << "\r\n";
    oss << "Content-Length: " << body.size() << "\r\n";
    oss << "Connection: close\r\n";
    for (const auto& [k, v] : extra_headers) {
        oss << k << ": " << v << "\r\n";
    }
    oss << "\r\n";
    std::string head = oss.str();
    send_all(fd, head.data(), head.size());
    if (!body.empty()) send_all(fd, body.data(), body.size());
}

struct ParsedHttpRequest {
    std::string method;
    std::string path;
    std::string query;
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
    std::string buf;
    buf.reserve(4096);
    char tmp[2048];
    size_t header_end = std::string::npos;

    while (header_end == std::string::npos && buf.size() < 65536) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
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
    rl >> req.method >> target;
    auto qpos = target.find('?');
    if (qpos != std::string::npos) {
        req.path = target.substr(0, qpos);
        req.query = target.substr(qpos + 1);
    } else {
        req.path = target;
    }

    size_t content_length = 0;
    std::string hline;
    while (std::getline(hss, hline)) {
        if (!hline.empty() && hline.back() == '\r') hline.pop_back();
        auto colon = hline.find(':');
        if (colon == std::string::npos) continue;
        std::string k = to_lower(hline.substr(0, colon));
        std::string v = hline.substr(colon + 1);
        while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.erase(v.begin());
        if (k == "content-length") {
            content_length = static_cast<size_t>(std::stoul(v));
        }
        req.headers.emplace_back(std::move(k), std::move(v));
    }

    req.body = buf.substr(header_end + 4);
    while (req.body.size() < content_length && req.body.size() < 8U * 1024U * 1024U) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) break;
        req.body.append(tmp, static_cast<size_t>(n));
    }
    if (req.body.size() > content_length) req.body.resize(content_length);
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

bool recv_ws_text_frame(int fd, std::string& out) {
    uint8_t hdr[2];
    if (::recv(fd, hdr, 2, MSG_WAITALL) != 2) return false;
    uint8_t opcode = hdr[0] & 0x0Fu;
    if (opcode == 0x8) return false; // close
    bool masked = (hdr[1] & 0x80u) != 0;
    uint64_t len = hdr[1] & 0x7Fu;
    if (len == 126) {
        uint8_t ext[2];
        if (::recv(fd, ext, 2, MSG_WAITALL) != 2) return false;
        len = (static_cast<uint64_t>(ext[0]) << 8) | ext[1];
    } else if (len == 127) {
        uint8_t ext[8];
        if (::recv(fd, ext, 8, MSG_WAITALL) != 8) return false;
        len = 0;
        for (int i = 0; i < 8; ++i) len = (len << 8) | ext[i];
    }
    if (len > 2U * 1024U * 1024U) return false;
    uint8_t mask[4] = {};
    if (masked && ::recv(fd, mask, 4, MSG_WAITALL) != 4) return false;
    out.resize(static_cast<size_t>(len));
    if (len > 0 && ::recv(fd, out.data(), static_cast<size_t>(len), MSG_WAITALL) != static_cast<ssize_t>(len)) {
        return false;
    }
    if (masked) {
        for (size_t i = 0; i < out.size(); ++i) out[i] ^= static_cast<char>(mask[i % 4]);
    }
    if (opcode == 0x9) { // ping -> pong
        send_ws_frame_raw(fd, 0xA, out);
        out.clear();
        return true;
    }
    return opcode == 0x1;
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
    std::lock_guard<std::mutex> lk(ws_mu_);
    for (auto& s : ws_subs_) {
        s->alive = false;
        if (s->fd >= 0) { ::shutdown(s->fd, SHUT_RDWR); ::close(s->fd); s->fd = -1; }
    }
    ws_subs_.clear();
}

void ApiServer::accept_loop(int listen_fd, int mode) {
    while (running_.load()) {
        sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        int fd = ::accept(listen_fd, reinterpret_cast<sockaddr*>(&cli), &clen);
        if (fd < 0) {
            if (!running_.load()) break;
            continue;
        }
        if (mode == 1) {
            std::thread(&ApiServer::handle_ws_conn, this, fd).detach();
        } else {
            std::thread(&ApiServer::handle_http_conn, this, fd, mode).detach();
        }
    }
}

void ApiServer::record_meter(const std::string& subject, const std::string& proto,
                             const std::string& endpoint, uint64_t bytes_out,
                             uint64_t slot_span, uint64_t llm_tokens, const std::string& prov) {
    if (!meter_) return;
    meter_->record(MeteringEvent{now_ms(), subject, proto, endpoint, bytes_out, slot_span, llm_tokens, prov});
}

std::string ApiServer::proxy_rpc_fallback(const std::string& req_json, std::string* err_out) {
    if (cfg_.strict_offline || cfg_.rpc_fallback.empty()) {
        if (err_out) *err_out = "rpc_fallback unavailable (--strict-offline or not configured)";
        return {};
    }
    auto res = http::post_json(cfg_.rpc_fallback, req_json, 10);
    if (!res.ok) {
        if (err_out) *err_out = res.error.empty() ? ("HTTP " + std::to_string(res.status)) : res.error;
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
    std::string& prov_out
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
    auto st = store_.stats();
    uint64_t cur_slot = st.latest_slot;

    auto ok_res = [&](json result) {
        return json{{"jsonrpc", "2.0"}, {"id", id}, {"result", std::move(result)}}.dump();
    };
    auto err_res = [&](int code, const std::string& msg) {
        return json{{"jsonrpc", "2.0"}, {"id", id}, {"error", {{"code", code}, {"message", msg}}}}.dump();
    };

    if (method == "getHealth") {
        return ok_res("ok");
    }
    if (method == "getVersion") {
        return ok_res({{"solana-core", "4.5.1"}, {"qsol-svm", qsol_svm_version()}, {"feature-set", 0}});
    }
    if (method == "getSlot") {
        return ok_res(cur_slot);
    }
    if (method == "getBlockHeight") {
        return ok_res(st.block_height);
    }
    if (method == "getEpochInfo") {
        uint64_t slots_in_epoch = 432000ULL;
        return ok_res({
            {"absoluteSlot", cur_slot},
            {"blockHeight", st.block_height},
            {"epoch", cur_slot / slots_in_epoch},
            {"slotIndex", cur_slot % slots_in_epoch},
            {"slotsInEpoch", slots_in_epoch},
            {"transactionCount", st.tx_count},
        });
    }
    if (method == "getLatestBlockhash") {
        if (st.latest_blockhash.empty() && !cfg_.strict_offline && !cfg_.rpc_fallback.empty()) {
            prov_out = "rpc-fallback";
            auto fb = proxy_rpc_fallback(req_json, nullptr);
            if (!fb.empty()) return fb;
        }
        return ok_res({
            {"context", {{"slot", cur_slot}}},
            {"value", {{"blockhash", st.latest_blockhash.empty() ? "11111111111111111111111111111111" : st.latest_blockhash},
                       {"lastValidBlockHeight", st.block_height + 150}}},
        });
    }
    if (method == "isBlockhashValid") {
        bool valid = !params.empty() && params[0].is_string() &&
                     params[0].get<std::string>() == st.latest_blockhash;
        return ok_res({{"context", {{"slot", cur_slot}}}, {"value", valid}});
    }
    if (method == "getBalance") {
        if (params.empty() || !params[0].is_string()) return err_res(-32602, "missing pubkey");
        auto pk = enc::b58_to_pubkey(params[0].get<std::string>());
        if (!pk) return err_res(-32602, "invalid pubkey");
        auto acct = store_.get_account(*pk);
        if (acct) {
            prov_out = provenance_to_string(acct->provenance);
            return ok_res({{"context", {{"slot", cur_slot}}}, {"value", acct->lamports}});
        }
        if (!cfg_.strict_offline && !cfg_.rpc_fallback.empty()) {
            prov_out = "rpc-fallback";
            auto fb = proxy_rpc_fallback(req_json, nullptr);
            if (!fb.empty()) return fb;
        }
        return ok_res({{"context", {{"slot", cur_slot}}}, {"value", 0}});
    }
    if (method == "getAccountInfo") {
        if (params.empty() || !params[0].is_string()) return err_res(-32602, "missing pubkey");
        auto pk = enc::b58_to_pubkey(params[0].get<std::string>());
        if (!pk) return err_res(-32602, "invalid pubkey");
        std::string encoding = extract_encoding(params, 1);
        auto acct = store_.get_account(*pk);
        if (acct) {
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
        if (!cfg_.strict_offline && !cfg_.rpc_fallback.empty()) {
            prov_out = "rpc-fallback";
            auto fb = proxy_rpc_fallback(req_json, nullptr);
            if (!fb.empty()) return fb;
        }
        return ok_res({{"context", {{"slot", cur_slot}}}, {"value", nullptr}});
    }
    if (method == "getMultipleAccounts") {
        if (params.empty() || !params[0].is_array()) return err_res(-32602, "missing pubkeys array");
        std::string encoding = extract_encoding(params, 1);
        json arr = json::array();
        std::vector<size_t> miss_idx;
        json miss_keys = json::array();
        for (size_t i = 0; i < params[0].size(); ++i) {
            const auto& item = params[0][i];
            if (!item.is_string()) { arr.push_back(nullptr); continue; }
            auto pk = enc::b58_to_pubkey(item.get<std::string>());
            if (!pk) return err_res(-32602, "invalid pubkey");
            auto acct = store_.get_account(*pk);
            if (acct && encoding != "jsonParsed") {
                arr.push_back(format_account_value(*acct, encoding));
            } else {
                arr.push_back(nullptr);
                miss_idx.push_back(i);
                miss_keys.push_back(item.get<std::string>());
            }
        }
        if (!miss_keys.empty() && !cfg_.strict_offline && !cfg_.rpc_fallback.empty()) {
            prov_out = "rpc-fallback";
            json cfg_obj = (params.size() > 1 && params[1].is_object()) ? params[1] : json{{"encoding", encoding}};
            json fb_req = {{"jsonrpc", "2.0"}, {"id", id}, {"method", "getMultipleAccounts"},
                           {"params", json::array({miss_keys, cfg_obj})}};
            auto fb = proxy_rpc_fallback(fb_req.dump(), nullptr);
            auto fbj = json::parse(fb, nullptr, false);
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
    if (method == "getProgramAccounts") {
        if (params.empty() || !params[0].is_string()) return err_res(-32602, "missing program_id");
        auto pk = enc::b58_to_pubkey(params[0].get<std::string>());
        if (!pk) return err_res(-32602, "invalid program_id");
        std::string encoding = extract_encoding(params, 1);
        bool with_ctx = (params.size() > 1 && params[1].is_object() && params[1].value("withContext", false));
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
        // Proxy un-indexed wallets cleanly so existing apps never see missing accounts.
        if (!cfg_.indexed_spl_token_owners.empty() &&
            cfg_.indexed_spl_token_owners.count(owner_b58) == 0 &&
            !cfg_.strict_offline && !cfg_.rpc_fallback.empty()) {
            prov_out = "rpc-fallback";
            auto fb = proxy_rpc_fallback(req_json, nullptr);
            if (!fb.empty()) return fb;
        }
        std::string encoding = extract_encoding(params, 2);
        std::optional<Pubkey> mint;
        std::optional<Pubkey> prog;
        if (params[1].contains("mint") && params[1]["mint"].is_string()) {
            mint = enc::b58_to_pubkey(params[1]["mint"].get<std::string>());
        }
        if (params[1].contains("programId") && params[1]["programId"].is_string()) {
            prog = enc::b58_to_pubkey(params[1]["programId"].get<std::string>());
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
        std::string encoding = extract_encoding(params, 1);
        auto tx = (encoding == "base64") ? store_.get_transaction(*sig) : std::nullopt;
        if (!tx) {
            if (!cfg_.strict_offline && !cfg_.rpc_fallback.empty()) {
                prov_out = "rpc-fallback";
                auto fb = proxy_rpc_fallback(req_json, nullptr);
                if (!fb.empty()) return fb;
            }
            if (encoding != "base64") tx = store_.get_transaction(*sig);
            if (!tx) return ok_res(nullptr);
        }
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
        size_t limit = 100;
        if (params.size() >= 2 && params[1].is_object() && params[1].contains("limit")) {
            limit = std::min<size_t>(1000, params[1].value("limit", 100));
        }
        auto txs = store_.get_signatures_for_address(*pk, limit);
        if (txs.empty() && !cfg_.strict_offline && !cfg_.rpc_fallback.empty()) {
            prov_out = "rpc-fallback";
            auto fb = proxy_rpc_fallback(req_json, nullptr);
            if (!fb.empty()) return fb;
        }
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
            auto fb = proxy_rpc_fallback(fb_req.dump(), nullptr);
            auto fbj = json::parse(fb, nullptr, false);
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
        method == "getSupply" || method == "getFirstAvailableBlock" ||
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
    // Check optional static bearer token before AccessGate when configured.
    if (!cfg_.auth_token.empty()) {
        auto auth = find_header(headers, "authorization");
        auto xtok = find_header(headers, "x-token");
        bool ok = (auth && *auth == "Bearer " + cfg_.auth_token) || (xtok && *xtok == cfg_.auth_token);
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
            auto r = dispatch_rpc_single(item.dump(), dec.subject_id, slot_span, prov);
            auto jr = json::parse(r, nullptr, false);
            if (!jr.is_discarded()) out.push_back(jr);
        }
        resp = out.dump();
    } else {
        resp = dispatch_rpc_single(body, dec.subject_id, slot_span, prov);
    }

    record_meter(dec.subject_id, "jsonrpc", endpoint, resp.size(), slot_span, 0, prov);
    return resp;
}

void ApiServer::handle_http_conn(int fd, int mode) {
    ParsedHttpRequest req;
    if (!read_http_request(fd, req)) {
        ::close(fd);
        return;
    }

    if (mode == 0) {
        int status = 200;
        std::vector<std::pair<std::string, std::string>> rh;
        std::string resp = handle_rpc_json(req.body, req.headers, "tcp", status, rh);
        write_http_response(fd, status, "application/json", resp, rh);
        ::close(fd);
        return;
    }

    // Mode 2: HTTP / AI / SSE stream server
    AccessDecision dec = gate_->authorize({"http", req.path, "tcp", req.headers});
    if (!dec.allowed) {
        write_http_response(fd, dec.http_status, "application/json", dec.challenge_body, dec.challenge_headers);
        ::close(fd);
        return;
    }

    if (req.path == "/health") {
        std::string b = R"({"status":"ok"})";
        write_http_response(fd, 200, "application/json", b);
        record_meter(dec.subject_id, "http", req.path, b.size(), 0, 0, "local");
        ::close(fd);
        return;
    }
    if (req.path == "/status") {
        auto st = store_.stats();
        auto rm = runtime_.metrics();
        std::string b = json{
            {"latest_slot", st.latest_slot},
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
        write_http_response(fd, 200, "application/json", b);
        record_meter(dec.subject_id, "http", req.path, b.size(), 0, 0, "local");
        ::close(fd);
        return;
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
        write_http_response(fd, 200, "application/x-ndjson", body);
        record_meter(dec.subject_id, "sse", req.path, body.size(), events.size(), 0, "locally-replayed");
        ::close(fd);
        return;
    }

    if (req.path == "/v1/extract" && req.method == "POST") {
        if (!llm_ || !llm_->is_loaded()) {
            write_http_response(fd, 503, "application/json", R"({"error":"llm not enabled/loaded"})");
            ::close(fd);
            return;
        }
        auto j = json::parse(req.body, nullptr, false);
        std::string prompt = j.value("prompt", "");
        std::string grammar = j.value("grammar", "");
        auto res = llm_->extract_structured(prompt, grammar, 256);
        std::string out = json{{"ok", res.ok}, {"output", res.text}, {"tokens", res.tokens_generated}, {"error", res.error}}.dump();
        write_http_response(fd, res.ok ? 200 : 500, "application/json", out);
        record_meter(dec.subject_id, "http", req.path, out.size(), 0, res.tokens_generated, "llm");
        ::close(fd);
        return;
    }

    if (req.path == "/v1/chat/completions" && req.method == "POST") {
        if (!llm_ || !llm_->is_loaded()) {
            write_http_response(fd, 503, "application/json", R"({"error":"llm not enabled/loaded"})");
            ::close(fd);
            return;
        }
        auto j = json::parse(req.body, nullptr, false);
        std::string prompt;
        if (j.contains("messages") && j["messages"].is_array()) {
            for (const auto& m : j["messages"]) {
                prompt += m.value("role", "user") + ": " + m.value("content", "") + "\n";
            }
        }
        auto res = llm_->complete(prompt, j.value("max_tokens", 256));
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
        write_http_response(fd, res.ok ? 200 : 500, "application/json", out);
        record_meter(dec.subject_id, "http", req.path, out.size(), 0, res.tokens_generated, "llm");
        ::close(fd);
        return;
    }

    write_http_response(fd, 404, "application/json", R"({"error":"not found"})");
    ::close(fd);
}

bool ApiServer::send_ws_text(WsSubscription& sub, const std::string& text) {
    std::lock_guard<std::mutex> lk(sub.write_mu);
    if (!sub.alive || sub.fd < 0) return false;
    bool ok = send_ws_frame_raw(sub.fd, 0x1, text);
    if (!ok) sub.alive = false;
    return ok;
}

void ApiServer::handle_ws_conn(int fd) {
    ParsedHttpRequest req;
    if (!read_http_request(fd, req)) { ::close(fd); return; }

    auto dec = gate_->authorize({"ws", req.path, "tcp", req.headers});
    if (!dec.allowed) {
        write_http_response(fd, dec.http_status, "application/json", dec.challenge_body, dec.challenge_headers);
        ::close(fd);
        return;
    }

    auto key = find_header(req.headers, "sec-websocket-key");
    if (!key) {
        write_http_response(fd, 400, "text/plain", "Missing Sec-WebSocket-Key");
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

    std::string msg;
    while (running_.load() && recv_ws_text_frame(fd, msg)) {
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
            sub->fd = fd;
            if (!params.empty() && params[0].is_string()) {
                sub->filter_key = params[0].get<std::string>();
            } else if (method == "logsSubscribe" && !params.empty() && params[0].is_object() &&
                       params[0].contains("mentions") && params[0]["mentions"].is_array() &&
                       !params[0]["mentions"].empty() && params[0]["mentions"][0].is_string()) {
                sub->filter_key = params[0]["mentions"][0].get<std::string>();
            }
            {
                std::lock_guard<std::mutex> lk(ws_mu_);
                ws_subs_.push_back(sub);
            }
            send_ws_frame_raw(fd, 0x1, json{{"jsonrpc", "2.0"}, {"result", sub->id}, {"id", id}}.dump());
        } else if (method.find("Unsubscribe") != std::string::npos && !params.empty() && params[0].is_number_unsigned()) {
            uint64_t target = params[0].get<uint64_t>();
            std::lock_guard<std::mutex> lk(ws_mu_);
            for (auto& s : ws_subs_) {
                if (s->id == target && s->fd == fd) s->alive = false;
            }
            send_ws_frame_raw(fd, 0x1, json{{"jsonrpc", "2.0"}, {"result", true}, {"id", id}}.dump());
        }
    }

    {
        std::lock_guard<std::mutex> lk(ws_mu_);
        for (auto& s : ws_subs_) {
            if (s->fd == fd) { s->alive = false; s->fd = -1; }
        }
    }
    ::close(fd);
}

void ApiServer::on_verified_event(const VerifiedEvent& ev) {
    std::vector<std::shared_ptr<WsSubscription>> snap;
    {
        std::lock_guard<std::mutex> lk(ws_mu_);
        snap = ws_subs_;
    }
    std::string pid_b58 = enc::pubkey_to_b58(ev.program_id);
    std::string sig_b58 = enc::sig_to_b58(ev.signature);
    for (auto& s : snap) {
        if (!s->alive) continue;
        bool match = false;
        std::string notif_method;
        json val;
        if (s->kind == "slotSubscribe") {
            match = true;
            notif_method = "slotNotification";
            val = {{"slot", ev.slot}, {"parent", ev.slot > 0 ? ev.slot - 1 : 0}, {"root", ev.slot}};
        } else if (s->kind == "programSubscribe" && (s->filter_key.empty() || s->filter_key == pid_b58)) {
            match = true;
            notif_method = "programNotification";
            val = json::parse(ev.summary_json, nullptr, false);
        } else if (s->kind == "logsSubscribe" && ev.kind == "tx" &&
                   (s->filter_key.empty() || s->filter_key == "all" || s->filter_key == pid_b58 ||
                    ev.summary_json.find(s->filter_key) != std::string::npos)) {
            match = true;
            notif_method = "logsNotification";
            json logs_arr = json::array();
            if (auto tx = store_.get_transaction(ev.signature)) {
                auto parsed_logs = json::parse(tx->logs_json, nullptr, false);
                if (parsed_logs.is_array()) logs_arr = std::move(parsed_logs);
            }
            val = {{"signature", sig_b58}, {"err", nullptr}, {"logs", std::move(logs_arr)}};
        } else if (s->kind == "signatureSubscribe" && s->filter_key == sig_b58) {
            match = true;
            notif_method = "signatureNotification";
            val = {{"err", nullptr}};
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
        if (!s->alive || s->kind != "accountSubscribe") continue;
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
