#include "core/encoding.hpp"

#include <algorithm>
#include <array>
#include <cstring>

namespace qsol::enc {

namespace {

constexpr const char kHex[] = "0123456789abcdef";
constexpr const char kB64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
constexpr const char kB58[] = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";

int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

std::array<int8_t, 256> make_b64_map() {
    std::array<int8_t, 256> m{};
    m.fill(-1);
    for (int i = 0; i < 64; ++i) m[static_cast<uint8_t>(kB64[i])] = static_cast<int8_t>(i);
    return m;
}

std::array<int8_t, 256> make_b58_map() {
    std::array<int8_t, 256> m{};
    m.fill(-1);
    for (int i = 0; i < 58; ++i) m[static_cast<uint8_t>(kB58[i])] = static_cast<int8_t>(i);
    return m;
}

} // namespace

std::string to_hex(const uint8_t* data, size_t len) {
    std::string out;
    out.resize(len * 2);
    for (size_t i = 0; i < len; ++i) {
        out[i * 2] = kHex[(data[i] >> 4) & 0xF];
        out[i * 2 + 1] = kHex[data[i] & 0xF];
    }
    return out;
}

std::optional<std::vector<uint8_t>> from_hex(std::string_view hex) {
    if (hex.size() >= 2 && hex[0] == '0' && (hex[1] == 'x' || hex[1] == 'X')) {
        hex.remove_prefix(2);
    }
    if (hex.size() % 2 != 0) return std::nullopt;
    std::vector<uint8_t> out(hex.size() / 2);
    for (size_t i = 0; i < out.size(); ++i) {
        int hi = hex_val(hex[i * 2]);
        int lo = hex_val(hex[i * 2 + 1]);
        if (hi < 0 || lo < 0) return std::nullopt;
        out[i] = static_cast<uint8_t>((hi << 4) | lo);
    }
    return out;
}

std::string to_base64(const uint8_t* data, size_t len) {
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    for (size_t i = 0; i < len; i += 3) {
        uint32_t v = static_cast<uint32_t>(data[i]) << 16;
        if (i + 1 < len) v |= static_cast<uint32_t>(data[i + 1]) << 8;
        if (i + 2 < len) v |= static_cast<uint32_t>(data[i + 2]);
        out.push_back(kB64[(v >> 18) & 0x3F]);
        out.push_back(kB64[(v >> 12) & 0x3F]);
        out.push_back((i + 1 < len) ? kB64[(v >> 6) & 0x3F] : '=');
        out.push_back((i + 2 < len) ? kB64[v & 0x3F] : '=');
    }
    return out;
}

std::optional<std::vector<uint8_t>> from_base64(std::string_view b64) {
    static const auto map = make_b64_map();
    std::vector<uint8_t> out;
    out.reserve((b64.size() / 4) * 3);
    uint32_t buf = 0;
    int bits = 0;
    int pad = 0;
    size_t non_ws = 0;
    for (char ch : b64) {
        if (ch == ' ' || ch == '\r' || ch == '\n' || ch == '\t') continue;
        ++non_ws;
        if (ch == '=') {
            ++pad;
            if (pad > 2) return std::nullopt;
            continue;
        }
        if (pad > 0) return std::nullopt; // Reject non-padding chars after '='.
        int8_t v = map[static_cast<uint8_t>(ch)];
        if (v < 0) return std::nullopt;
        buf = (buf << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<uint8_t>((buf >> bits) & 0xFF));
        }
    }
    if (non_ws % 4 == 1) return std::nullopt;
    if (pad > 0 && non_ws % 4 != 0) return std::nullopt;
    return out;
}

std::string to_base58(const uint8_t* data, size_t len) {
    size_t zeros = 0;
    while (zeros < len && data[zeros] == 0) ++zeros;
    std::vector<uint8_t> b58(((len - zeros) * 138) / 100 + 1, 0);
    size_t length = 0;
    for (size_t i = zeros; i < len; ++i) {
        int carry = data[i];
        size_t j = 0;
        for (auto it = b58.rbegin(); (carry != 0 || j < length) && it != b58.rend(); ++it, ++j) {
            carry += 256 * (*it);
            *it = static_cast<uint8_t>(carry % 58);
            carry /= 58;
        }
        length = j;
    }
    auto it = b58.begin() + (b58.size() - length);
    while (it != b58.end() && *it == 0) ++it;
    std::string out;
    out.reserve(zeros + static_cast<size_t>(b58.end() - it));
    out.assign(zeros, '1');
    for (; it != b58.end(); ++it) out.push_back(kB58[*it]);
    return out;
}

std::optional<std::vector<uint8_t>> from_base58(std::string_view b58) {
    static const auto map = make_b58_map();
    size_t i = 0;
    while (i < b58.size() && (b58[i] == ' ' || b58[i] == '\t')) ++i;
    size_t zeros = 0;
    while (i < b58.size() && b58[i] == '1') { ++zeros; ++i; }
    std::vector<uint8_t> b256(((b58.size() - i) * 733) / 1000 + 1, 0);
    size_t length = 0;
    for (; i < b58.size(); ++i) {
        if (b58[i] == ' ' || b58[i] == '\t') {
            for (size_t k = i; k < b58.size(); ++k) {
                if (b58[k] != ' ' && b58[k] != '\t' && b58[k] != '\r' && b58[k] != '\n') {
                    return std::nullopt; // Reject trailing garbage after whitespace.
                }
            }
            break;
        }
        int carry = map[static_cast<uint8_t>(b58[i])];
        if (carry < 0) return std::nullopt;
        size_t j = 0;
        for (auto it = b256.rbegin(); (carry != 0 || j < length) && it != b256.rend(); ++it, ++j) {
            carry += 58 * (*it);
            *it = static_cast<uint8_t>(carry % 256);
            carry /= 256;
        }
        length = j;
    }
    auto it = b256.begin() + (b256.size() - length);
    while (it != b256.end() && *it == 0) ++it;
    std::vector<uint8_t> out(zeros, 0);
    out.insert(out.end(), it, b256.end());
    return out;
}

std::string pubkey_to_b58(const Pubkey& pk) {
    return to_base58(pk.data(), pk.size());
}

std::optional<Pubkey> b58_to_pubkey(std::string_view b58) {
    auto v = from_base58(b58);
    if (!v || v->size() != 32) return std::nullopt;
    Pubkey pk{};
    std::memcpy(pk.data(), v->data(), 32);
    return pk;
}

std::string sig_to_b58(const Signature64& sig) {
    return to_base58(sig.data(), sig.size());
}

std::optional<Signature64> b58_to_sig(std::string_view b58) {
    auto v = from_base58(b58);
    if (!v || v->size() != 64) return std::nullopt;
    Signature64 sig{};
    std::memcpy(sig.data(), v->data(), 64);
    return sig;
}

} // namespace qsol::enc
