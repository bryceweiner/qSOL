#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "qsol/types.hpp"

namespace qsol::enc {

std::string to_hex(const uint8_t* data, size_t len);
std::optional<std::vector<uint8_t>> from_hex(std::string_view hex);

std::string to_base64(const uint8_t* data, size_t len);
std::optional<std::vector<uint8_t>> from_base64(std::string_view b64);

std::string to_base58(const uint8_t* data, size_t len);
std::optional<std::vector<uint8_t>> from_base58(std::string_view b58);

std::string pubkey_to_b58(const Pubkey& pk);
std::optional<Pubkey> b58_to_pubkey(std::string_view b58);

std::string sig_to_b58(const Signature64& sig);
std::optional<Signature64> b58_to_sig(std::string_view b58);

} // namespace qsol::enc
