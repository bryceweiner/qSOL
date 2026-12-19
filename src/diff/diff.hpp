#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace qsol {

struct DiffReport {
    uint64_t slot_ref = 0;
    uint64_t slot_qsol = 0;
    int64_t slot_delta = 0;
    size_t accounts_checked = 0;
    size_t accounts_mismatched = 0;
    std::vector<std::string> mismatches;
    bool parity_ok() const { return accounts_mismatched == 0; }
};

// Live shadow comparator contrasting a reference Solana RPC vs. a qsol node
// before cutting over client endpoints.
DiffReport compare_rpc_endpoints(
    const std::string& ref_rpc_url,
    const std::string& qsol_rpc_url,
    const std::vector<std::string>& accounts_to_check,
    const std::vector<std::string>& spl_token_owners_to_check
);

} // namespace qsol
