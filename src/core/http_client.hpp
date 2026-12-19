#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace qsol::http {

struct HttpResponse {
    bool ok = false;
    int status = 0;
    std::string body;
    std::string error;
};

// Minimal POSIX + OpenSSL HTTP/HTTPS POST client handling both Content-Length
// and Transfer-Encoding: chunked responses (used by RPC fallback, dirty-account
// getMultipleAccounts refresh, relay RPC bootstrap, and qsol-diff).
HttpResponse post_json(const std::string& url,
                       const std::string& json_body,
                       int timeout_sec = 10);

// Decode an HTTP/1.1 Transfer-Encoding: chunked body (exposed for unit tests).
bool decode_chunked_body(const std::string& raw, std::string& out);

} // namespace qsol::http
