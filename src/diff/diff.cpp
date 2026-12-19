#include "diff/diff.hpp"

#include <map>
#include <nlohmann/json.hpp>

#include "core/http_client.hpp"

namespace qsol {

using json = nlohmann::json;

namespace {
json rpc_call(const std::string& url, const std::string& method, const json& params) {
    auto res = http::post_json(
        url,
        json{{"jsonrpc", "2.0"}, {"id", 1}, {"method", method}, {"params", params}}.dump(),
        10
    );
    if (!res.ok) return json();
    auto j = json::parse(res.body, nullptr, false);
    return j.is_object() && j.contains("result") ? j["result"] : json();
}

void compare_token_program(
    const std::string& ref_rpc_url,
    const std::string& qsol_rpc_url,
    const std::string& owner,
    const std::string& program_id,
    const char* label,
    DiffReport& rep
) {
    rep.accounts_checked++;
    auto filter = json{{"programId", program_id}};
    auto rr = rpc_call(ref_rpc_url, "getTokenAccountsByOwner", json::array({owner, filter, {{"encoding", "base64"}}}));
    auto rq = rpc_call(qsol_rpc_url, "getTokenAccountsByOwner", json::array({owner, filter, {{"encoding", "base64"}}}));
    auto to_map = [](const json& resp) {
        std::map<std::string, json> m;
        if (resp.is_object() && resp.contains("value") && resp["value"].is_array()) {
            for (const auto& item : resp["value"]) {
                if (item.is_object() && item.contains("pubkey") && item.contains("account")) {
                    m[item["pubkey"].get<std::string>()] = item["account"];
                }
            }
        }
        return m;
    };
    auto mr = to_map(rr);
    auto mq = to_map(rq);
    if (mr.size() != mq.size()) {
        rep.accounts_mismatched++;
        rep.mismatches.push_back(std::string(label) + " count mismatch for " + owner +
                                 ": ref=" + std::to_string(mr.size()) + " qsol=" + std::to_string(mq.size()));
        return;
    }
    for (const auto& [pk, vr] : mr) {
        auto it = mq.find(pk);
        if (it == mq.end()) {
            rep.accounts_mismatched++;
            rep.mismatches.push_back(std::string(label) + " missing pubkey " + pk);
            continue;
        }
        const auto& vq = it->second;
        if (vr.value("lamports", 0ULL) != vq.value("lamports", 0ULL) ||
            vr.value("owner", "") != vq.value("owner", "") ||
            vr.value("data", json::array()) != vq.value("data", json::array())) {
            rep.accounts_mismatched++;
            rep.mismatches.push_back(std::string(label) + " data mismatch for " + pk);
        }
    }
}
} // namespace

DiffReport compare_rpc_endpoints(
    const std::string& ref_rpc_url,
    const std::string& qsol_rpc_url,
    const std::vector<std::string>& accounts_to_check,
    const std::vector<std::string>& spl_token_owners_to_check
) {
    DiffReport rep;
    auto sr = rpc_call(ref_rpc_url, "getSlot", json::array());
    auto sq = rpc_call(qsol_rpc_url, "getSlot", json::array());
    if (sr.is_number_unsigned()) rep.slot_ref = sr.get<uint64_t>();
    if (sq.is_number_unsigned()) rep.slot_qsol = sq.get<uint64_t>();
    rep.slot_delta = static_cast<int64_t>(rep.slot_qsol) - static_cast<int64_t>(rep.slot_ref);

    for (const auto& pk : accounts_to_check) {
        rep.accounts_checked++;
        auto ar = rpc_call(ref_rpc_url, "getAccountInfo", json::array({pk, {{"encoding", "base64"}}}));
        auto aq = rpc_call(qsol_rpc_url, "getAccountInfo", json::array({pk, {{"encoding", "base64"}}}));
        auto vr = ar.is_object() && ar.contains("value") ? ar["value"] : json();
        auto vq = aq.is_object() && aq.contains("value") ? aq["value"] : json();
        if (vr.is_null() && vq.is_null()) continue;
        if (vr.is_null() != vq.is_null() ||
            vr.value("lamports", 0ULL) != vq.value("lamports", 0ULL) ||
            vr.value("owner", "") != vq.value("owner", "") ||
            vr.value("data", json::array()) != vq.value("data", json::array())) {
            rep.accounts_mismatched++;
            rep.mismatches.push_back("account mismatch: " + pk);
        }
    }

    for (const auto& owner : spl_token_owners_to_check) {
        compare_token_program(ref_rpc_url, qsol_rpc_url, owner,
                              "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA", "spl-token", rep);
        compare_token_program(ref_rpc_url, qsol_rpc_url, owner,
                              "TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb", "spl-token-2022", rep);
    }

    return rep;
}

} // namespace qsol
