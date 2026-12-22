#include <atomic>
#include <condition_variable>
#include <csignal>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "api/api_server.hpp"
#include "consensus/consensus.hpp"
#include "core/config.hpp"
#include "core/encoding.hpp"
#include "core/http_client.hpp"
#include "core/log.hpp"
#include "diff/diff.hpp"
#include "llm/llm_engine.hpp"
#include "qsol/qsol_svm.h"
#include "runtime/runtime.hpp"
#include "source/source.hpp"
#include "store/store.hpp"

namespace {
std::atomic<bool> g_stop{false};
void handle_sig(int) { g_stop.store(true); }

void print_usage() {
    std::cout <<
        "Usage: qsol <command> [options]\n"
        "Commands:\n"
        "  init [--out qsol.toml]                 Write default qsol.toml\n"
        "  run  [--config qsol.toml] [--llm-quant q6|q8|bf16] [--llm-model <path>] [--strict-offline] [--retain-history|--no-retain-history] [--once]\n"
        "  status [--config qsol.toml]            Show local store disk/slot stats\n"
        "  diff --ref <url> --qsol <url> [--account <pk>] [--owner <pk>]\n"
        "  version                                Print linked Agave/SVM & LLM info\n";
}

std::string read_file_all(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) return {};
    std::stringstream ss;
    ss << ifs.rdbuf();
    return ss.str();
}

bool refresh_epoch_bls_from_rpc(const std::string& rpc_url,
                                const std::string& storage_path,
                                qsol::consensus::EpochBlsRegistry& bls,
                                std::string* err_out = nullptr) {
    using json = nlohmann::json;
    auto ep = qsol::http::post_json(
        rpc_url, R"({"jsonrpc":"2.0","id":1,"method":"getSlot","params":[{"commitment":"finalized"}]})", 10);
    if (!ep.ok) {
        if (err_out) *err_out = "getSlot failed: " + ep.error;
        return false;
    }
    auto ej = json::parse(ep.body, nullptr, false);
    if (!ej.is_object() || !ej.contains("result") || !ej["result"].is_number_unsigned()) {
        if (err_out) *err_out = "getSlot returned invalid slot";
        return false;
    }
    uint64_t slot = ej["result"].get<uint64_t>();
    json req = {
        {"jsonrpc", "2.0"},
        {"id", 2},
        {"method", "getVatActiveSetRankMap"},
        {"params", json::array({slot})},
    };
    auto res = qsol::http::post_json(rpc_url, req.dump(), 15);
    if (!res.ok) {
        if (err_out) *err_out = "getVatActiveSetRankMap failed: " + res.error;
        return false;
    }
    if (!bls.load_from_vat_rank_map_json(res.body, err_out)) return false;
    std::string cache_path = (std::filesystem::path(storage_path) / "epoch_bls_active.json").string();
    std::string serr;
    if (!bls.save_to_file(cache_path, &serr)) {
        qsol::log::warn("main", "Could not cache epoch BLS registry: " + serr);
    }
    qsol::log::info("main", "Synced epoch " + std::to_string(bls.epoch()) +
                    " BLS rank map from RPC (" + std::to_string(bls.validator_count()) +
                    " validators, total_stake=" + std::to_string(bls.total_stake()) + ")");
    return true;
}

void seed_accounts_from_rpc(const std::string& rpc_url,
                            const qsol::Config& cfg,
                            qsol::Store& store) {
    using json = nlohmann::json;
    // 1. Seed block_height & latest_blockhash & initial slot only if store is behind.
    auto ei = qsol::http::post_json(
        rpc_url, R"({"jsonrpc":"2.0","id":1,"method":"getEpochInfo","params":[{"commitment":"finalized"}]})", 10);
    if (ei.ok) {
        auto ej = json::parse(ei.body, nullptr, false);
        if (ej.is_object() && ej.contains("result") && ej["result"].is_object()) {
            uint64_t slot = ej["result"].value("absoluteSlot", 0ULL);
            uint64_t bh = ej["result"].value("blockHeight", 0ULL);
            auto st = store.stats();
            if (slot > st.latest_slot) store.set_meta("latest_slot", std::to_string(slot));
            if (bh > st.block_height) store.set_meta("block_height", std::to_string(bh));
        }
    }
    auto lbh = qsol::http::post_json(
        rpc_url, R"({"jsonrpc":"2.0","id":2,"method":"getLatestBlockhash","params":[{"commitment":"finalized"}]})", 10);
    if (lbh.ok) {
        auto bj = json::parse(lbh.body, nullptr, false);
        if (bj.is_object() && bj.contains("result") && bj["result"].is_object() &&
            bj["result"].contains("value") && bj["result"]["value"].is_object()) {
            std::string h = bj["result"]["value"].value("blockhash", "");
            if (!h.empty()) store.set_meta("latest_blockhash", h);
        }
    }

    auto upsert_from_rpc_val = [&](const qsol::Pubkey& pk, const json& v, uint64_t slot) {
        if (!v.is_object()) return false;
        qsol::AccountRecord r;
        r.pubkey = pk;
        if (auto ow = qsol::enc::b58_to_pubkey(v.value("owner", ""))) r.owner = *ow;
        r.lamports = v.value("lamports", 0ULL);
        r.executable = v.value("executable", false);
        r.rent_epoch = v.value("rentEpoch", 0ULL);
        r.slot = slot;
        r.provenance = qsol::Provenance::RpcSeeded;
        if (v.contains("data") && v["data"].is_array() && !v["data"].empty() && v["data"][0].is_string()) {
            if (auto d = qsol::enc::from_base64(v["data"][0].get<std::string>())) r.data = std::move(*d);
        }
        return store.upsert_account(r, false);
    };

    // 2. Seed all configured [[indexes.spl_token_owners]] (owner SOL acct + SPL Token + Token-2022).
    size_t seeded = 0;
    const char* token_progs[2] = {
        "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA",
        "TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb",
    };
    for (const auto& own : cfg.spl_token_owners) {
        auto owner_pk = qsol::enc::b58_to_pubkey(own.owner);
        if (!owner_pk) continue;
        json ai_req = {
            {"jsonrpc", "2.0"}, {"id", 3}, {"method", "getAccountInfo"},
            {"params", json::array({own.owner, {{"encoding", "base64"}, {"commitment", "finalized"}}})},
        };
        auto ai = qsol::http::post_json(rpc_url, ai_req.dump(), 10);
        if (ai.ok) {
            auto aj = json::parse(ai.body, nullptr, false);
            if (aj.is_object() && aj.contains("result") && aj["result"].is_object()) {
                uint64_t slot = aj["result"].value("context", json::object()).value("slot", 0ULL);
                if (!aj["result"]["value"].is_object()) {
                    store.delete_account(*owner_pk);
                } else if (upsert_from_rpc_val(*owner_pk, aj["result"]["value"], slot)) {
                    seeded++;
                }
            }
        }
        for (const char* tprog : token_progs) {
            json ta_req = {
                {"jsonrpc", "2.0"}, {"id", 4}, {"method", "getTokenAccountsByOwner"},
                {"params", json::array({own.owner, {{"programId", tprog}}, {{"encoding", "base64"}, {"commitment", "finalized"}}})},
            };
            auto ta = qsol::http::post_json(rpc_url, ta_req.dump(), 15);
            if (!ta.ok) continue;
            auto tj = json::parse(ta.body, nullptr, false);
            if (!tj.is_object() || !tj.contains("result") || !tj["result"].is_object()) continue;
            uint64_t slot = tj["result"].value("context", json::object()).value("slot", 0ULL);
            const auto& vals = tj["result"]["value"];
            if (!vals.is_array()) continue;
            std::vector<qsol::Pubkey> live_pks;
            for (const auto& item : vals) {
                if (!item.is_object()) continue;
                auto apk = qsol::enc::b58_to_pubkey(item.value("pubkey", ""));
                if (apk && item["account"].is_object() && item["account"].value("lamports", 0ULL) > 0ULL &&
                    upsert_from_rpc_val(*apk, item["account"], slot)) {
                    live_pks.push_back(*apk);
                    seeded++;
                    // Seed mint account (decimals at byte 44) so jsonParsed uiAmount works locally.
                    if (item["account"].is_object() && item["account"].contains("data") &&
                        item["account"]["data"].is_array() && !item["account"]["data"].empty() &&
                        item["account"]["data"][0].is_string()) {
                        auto tdata = qsol::enc::from_base64(item["account"]["data"][0].get<std::string>());
                        if (tdata && tdata->size() >= 64) {
                            qsol::Pubkey mpk{};
                            std::memcpy(mpk.data(), tdata->data(), 32);
                            if (!store.get_account(mpk)) {
                                json mreq = {
                                    {"jsonrpc", "2.0"}, {"id", 6}, {"method", "getAccountInfo"},
                                    {"params", json::array({qsol::enc::pubkey_to_b58(mpk),
                                                            {{"encoding", "base64"}, {"commitment", "finalized"}}})},
                                };
                                auto mr = qsol::http::post_json(rpc_url, mreq.dump(), 8);
                                if (mr.ok) {
                                    auto mj = json::parse(mr.body, nullptr, false);
                                    if (mj.is_object() && mj.contains("result") && mj["result"].is_object()) {
                                        uint64_t mslot = mj["result"].value("context", json::object()).value("slot", 0ULL);
                                        if (upsert_from_rpc_val(mpk, mj["result"]["value"], mslot)) seeded++;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (auto tprog_pk = qsol::enc::b58_to_pubkey(tprog)) {
                size_t pruned = store.delete_stale_token_accounts(*owner_pk, *tprog_pk, live_pks);
                if (pruned > 0) {
                    qsol::log::info("main", "Pruned " + std::to_string(pruned) +
                                    " closed token account(s) for " + own.owner);
                }
            }
        }
    }

    // 3. Seed configured external_accounts in batches of 100.
    std::vector<std::string> ext_keys;
    for (const auto& p : cfg.programs) {
        for (const auto& ea : p.external_accounts) ext_keys.push_back(ea);
    }
    for (size_t off = 0; off < ext_keys.size(); off += 100) {
        json batch = json::array();
        for (size_t i = off; i < ext_keys.size() && i < off + 100; ++i) batch.push_back(ext_keys[i]);
        json req = {
            {"jsonrpc", "2.0"}, {"id", 5}, {"method", "getMultipleAccounts"},
            {"params", json::array({batch, {{"encoding", "base64"}, {"commitment", "finalized"}}})},
        };
        auto res = qsol::http::post_json(rpc_url, req.dump(), 15);
        if (!res.ok) continue;
        auto doc = json::parse(res.body, nullptr, false);
        if (!doc.is_object() || !doc.contains("result") || !doc["result"].is_object()) continue;
        uint64_t slot = doc["result"].value("context", json::object()).value("slot", 0ULL);
        const auto& vals = doc["result"]["value"];
        if (!vals.is_array()) continue;
        for (size_t i = 0; i < vals.size() && off + i < ext_keys.size(); ++i) {
            if (auto apk = qsol::enc::b58_to_pubkey(ext_keys[off + i])) {
                if (!vals[i].is_object()) {
                    store.delete_account(*apk);
                } else if (upsert_from_rpc_val(*apk, vals[i], slot)) {
                    seeded++;
                }
            }
        }
    }
    qsol::log::info("main", "Cold-start seeded " + std::to_string(seeded) + " accounts from RPC");
}

} // namespace

int main(int argc, char** argv) {
    std::signal(SIGINT, handle_sig);
    std::signal(SIGTERM, handle_sig);
    std::signal(SIGPIPE, SIG_IGN);

    std::string cmd = (argc >= 2) ? argv[1] : "version";
    std::string config_path = "qsol.toml";
    bool strict_offline_flag = false;
    std::optional<bool> retain_history_cli;
    bool run_once = false;
    std::string ref_url = "http://127.0.0.1:8899";
    std::string qsol_url = "http://127.0.0.1:18899";
    std::vector<std::string> diff_accounts;
    std::vector<std::string> diff_owners;
    std::string init_out = "qsol.toml";
    std::string llm_quant_cli;
    std::string llm_model_cli;

    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--config" && i + 1 < argc) config_path = argv[++i];
        else if (arg == "--llm-quant") {
            if (i + 1 >= argc) { std::cerr << "--llm-quant requires a value (q6, q8, or bf16)\n"; return 1; }
            llm_quant_cli = argv[++i];
        } else if (arg == "--llm-model") {
            if (i + 1 >= argc) { std::cerr << "--llm-model requires a file path\n"; return 1; }
            llm_model_cli = argv[++i];
        } else if (arg == "--strict-offline") strict_offline_flag = true;
        else if (arg == "--retain-history") retain_history_cli = true;
        else if (arg == "--no-retain-history") retain_history_cli = false;
        else if (arg == "--once") run_once = true;
        else if (arg == "--out" && i + 1 < argc) init_out = argv[++i];
        else if (arg == "--ref" && i + 1 < argc) ref_url = argv[++i];
        else if (arg == "--qsol" && i + 1 < argc) qsol_url = argv[++i];
        else if (arg == "--account" && i + 1 < argc) diff_accounts.push_back(argv[++i]);
        else if (arg == "--owner" && i + 1 < argc) diff_owners.push_back(argv[++i]);
        else if (arg == "-h" || arg == "--help") { print_usage(); return 0; }
    }

    if (cmd == "version") {
        std::cout << "qsol 0.2.0 | svm=" << qsol_svm_version()
                  << " | default_llm=gemma-4-E4B-qsol-v18-Q6_K.gguf (quants: q6, q8, bf16)\n";
        return 0;
    }

    if (cmd == "init") {
        std::string tpl = read_file_all("qsol.toml.example");
        if (tpl.empty()) {
            std::cerr << "qsol.toml.example not found in current directory\n";
            return 1;
        }
        std::ofstream ofs(init_out);
        if (!ofs) {
            std::cerr << "Cannot write " << init_out << "\n";
            return 1;
        }
        ofs << tpl;
        std::cout << "Wrote " << init_out << "\n";
        return 0;
    }

    if (cmd == "diff") {
        auto rep = qsol::compare_rpc_endpoints(ref_url, qsol_url, diff_accounts, diff_owners);
        std::cout << "slot_ref=" << rep.slot_ref
                  << " slot_qsol=" << rep.slot_qsol
                  << " slot_delta=" << rep.slot_delta
                  << " checked=" << rep.accounts_checked
                  << " mismatched=" << rep.accounts_mismatched << "\n";
        for (const auto& m : rep.mismatches) std::cout << "  MISMATCH: " << m << "\n";
        return rep.parity_ok() ? 0 : 2;
    }

    std::string err;
    auto cfg_opt = qsol::load_config_toml(config_path, &err);
    if (!cfg_opt) {
        std::cerr << "Config error: " << err << "\n";
        return 1;
    }
    auto cfg = *cfg_opt;
    if (strict_offline_flag) cfg.strict_offline = true;
    if (retain_history_cli.has_value()) cfg.retain_history = *retain_history_cli;
    if (!llm_quant_cli.empty()) {
        auto resolved = qsol::resolve_llm_quant_model_path(llm_quant_cli);
        if (!resolved) {
            std::cerr << "Invalid --llm-quant '" << llm_quant_cli
                      << "' (expected q6, q8, or bf16)\n";
            return 1;
        }
        cfg.llm_quant = llm_quant_cli;
        cfg.llm_model = *resolved;
        cfg.llm_model_explicit = false;
    }
    if (!llm_model_cli.empty()) {
        cfg.llm_model = llm_model_cli;
        cfg.llm_model_explicit = true;
    }

    qsol::Store store;
    qsol::StoreConfig scfg;
    scfg.path = cfg.storage_path;
    scfg.require_mountpoint = cfg.require_mountpoint;
    scfg.hot_ring_slots = cfg.hot_ring_slots;
    scfg.max_disk_bytes = qsol::effective_max_disk_bytes(cfg);
    if (!store.open(scfg, &err)) {
        std::cerr << "Store error: " << err << "\n";
        return 1;
    }

    if (cmd == "status") {
        auto st = store.stats();
        std::cout << "latest_slot=" << st.latest_slot
                  << " disk_bytes=" << st.disk_bytes_total
                  << " max_disk_bytes=" << st.max_disk_bytes
                  << " live_accounts=" << st.live_accounts
                  << " tx_count=" << st.tx_count
                  << " history_rows=" << st.history_rows
                  << " dirty_count=" << st.dirty_count
                  << " pruned_rows=" << st.pruned_rows_total << "\n";
        return 0;
    }

    if (cmd != "run") {
        print_usage();
        return 1;
    }

    qsol::consensus::EpochBlsRegistry bls;
    std::string cached_bls = (std::filesystem::path(cfg.storage_path) / "epoch_bls_active.json").string();
    if (!cfg.epoch_bls_path.empty()) {
        if (!bls.load_from_file(cfg.epoch_bls_path, &err)) {
            std::cerr << "Epoch BLS load error: " << err << "\n";
            return 1;
        }
        qsol::log::info("main", "Loaded epoch " + std::to_string(bls.epoch()) +
                                " BLS registry (" + std::to_string(bls.validator_count()) + " validators)");
    } else if (!cfg.strict_offline && !cfg.rpc_fallback.empty()) {
        if (!refresh_epoch_bls_from_rpc(cfg.rpc_fallback, cfg.storage_path, bls, &err)) {
            qsol::log::warn("main", "Live BLS sync failed (" + err + "); checking disk cache");
            if (bls.load_from_file(cached_bls, &err)) {
                qsol::log::info("main", "Loaded cached epoch " + std::to_string(bls.epoch()) +
                                " BLS registry (" + std::to_string(bls.validator_count()) + " validators)");
            }
        }
    } else if (bls.load_from_file(cached_bls, &err)) {
        qsol::log::info("main", "Loaded cached epoch " + std::to_string(bls.epoch()) +
                        " BLS registry (" + std::to_string(bls.validator_count()) + " validators)");
    }

    if (!cfg.strict_offline && !cfg.rpc_fallback.empty() && !run_once) {
        seed_accounts_from_rpc(cfg.rpc_fallback, cfg, store);
    }

    qsol::RuntimeConfig rcfg;
    rcfg.strict_offline = cfg.strict_offline;
    rcfg.retain_history = cfg.retain_history;
    rcfg.require_consensus_proofs = (cfg.source != "fixture-noproof");
    qsol::log::info("main", std::string("History retention: ") +
                            (cfg.retain_history ? "enabled (subject to per-program save=[])"
                                                : "disabled (live accounts + RAM hot ring only)"));
    for (const auto& p : cfg.programs) {
        if (auto pk = qsol::enc::b58_to_pubkey(p.id)) rcfg.watched_programs.push_back(*pk);
        rcfg.program_save_policies[p.id] = qsol::parse_program_save_policy(p.save);
        if (!p.idl.empty()) {
            auto idl_txt = read_file_all(p.idl);
            if (!idl_txt.empty()) rcfg.program_idls[p.id] = std::move(idl_txt);
        }
        for (const auto& ea : p.external_accounts) {
            if (auto pk = qsol::enc::b58_to_pubkey(ea)) rcfg.external_accounts.push_back(*pk);
        }
    }
    for (const auto& own : cfg.spl_token_owners) {
        if (auto pk = qsol::enc::b58_to_pubkey(own.owner)) rcfg.indexed_spl_token_owners.push_back(*pk);
    }

    qsol::Runtime runtime(store, bls, std::move(rcfg));
    if (!runtime.init(&err)) {
        std::cerr << "Runtime init error: " << err << "\n";
        return 1;
    }

    // Wire batched getMultipleAccounts refresh for dirty external accounts & lazy v0 ALTs.
    if (!cfg.strict_offline && !cfg.rpc_fallback.empty()) {
        const std::string fb_url = cfg.rpc_fallback;
        const std::string store_dir = cfg.storage_path;
        runtime.set_epoch_bls_refresh_fn([fb_url, store_dir, &bls](uint64_t) {
            std::string rerr;
            bool ok = refresh_epoch_bls_from_rpc(fb_url, store_dir, bls, &rerr);
            if (!ok) qsol::log::warn("bls", "Epoch BLS refresh failed: " + rerr);
            return ok;
        });
        runtime.set_rpc_refresh_fn([fb_url](const std::vector<qsol::Pubkey>& pks) {
            using json = nlohmann::json;
            std::vector<qsol::AccountRecord> out;
            json keys = json::array();
            for (const auto& pk : pks) keys.push_back(qsol::enc::pubkey_to_b58(pk));
            json req = {
                {"jsonrpc", "2.0"},
                {"id", 1},
                {"method", "getMultipleAccounts"},
                {"params", json::array({keys, {{"encoding", "base64"}}})},
            };
            auto res = qsol::http::post_json(fb_url, req.dump(), 10);
            if (!res.ok) return out;
            auto doc = json::parse(res.body, nullptr, false);
            if (!doc.is_object() || !doc.contains("result") || !doc["result"].is_object()) return out;
            uint64_t slot = doc["result"].value("context", json::object()).value("slot", 0ULL);
            const auto& vals = doc["result"]["value"];
            if (!vals.is_array()) return out;
            for (size_t i = 0; i < vals.size() && i < pks.size(); ++i) {
                if (!vals[i].is_object() || vals[i].value("lamports", 0ULL) == 0ULL) {
                    qsol::AccountRecord tomb;
                    tomb.pubkey = pks[i];
                    tomb.lamports = 0;
                    tomb.slot = slot;
                    out.push_back(std::move(tomb));
                    continue;
                }
                qsol::AccountRecord r;
                r.pubkey = pks[i];
                if (auto ow = qsol::enc::b58_to_pubkey(vals[i].value("owner", ""))) r.owner = *ow;
                r.lamports = vals[i].value("lamports", 0ULL);
                r.executable = vals[i].value("executable", false);
                r.rent_epoch = vals[i].value("rentEpoch", 0ULL);
                r.slot = slot;
                if (vals[i].contains("data") && vals[i]["data"].is_array() && !vals[i]["data"].empty() &&
                    vals[i]["data"][0].is_string()) {
                    if (auto d = qsol::enc::from_base64(vals[i]["data"][0].get<std::string>())) {
                        r.data = std::move(*d);
                    }
                }
                out.push_back(std::move(r));
            }
            return out;
        });
    }

    qsol::LlmEngine llm;
    std::mutex llm_q_mu;
    std::condition_variable llm_q_cv;
    std::deque<qsol::VerifiedEvent> llm_q;
    std::atomic<bool> llm_worker_stop{false};
    std::thread llm_worker;

    if (cfg.llm_enabled) {
        qsol::LlmConfig lcfg;
        lcfg.enabled = true;
        lcfg.backend = cfg.llm_backend;
        lcfg.hip_cpu_layer0_fallback = cfg.hip_cpu_layer0_fallback;
        lcfg.model_path = cfg.llm_model;
        lcfg.max_window_tokens = cfg.llm_max_window_tokens;
        lcfg.persist_delta_state = cfg.llm_persist_delta_state;
        lcfg.state_path = cfg.llm_state_path;
        if (!llm.load(lcfg, &err)) {
            qsol::log::warn("main", "LLM load failed (continuing without LLM): " + err);
        } else {
            // Drain verified events asynchronously so LLM token latency never slows
            // consensus verification, Agave SVM replay, or JSON-RPC/WSS serving.
            llm_worker = std::thread([&]() {
                while (true) {
                    qsol::VerifiedEvent ev;
                    {
                        std::unique_lock<std::mutex> lk(llm_q_mu);
                        llm_q_cv.wait(lk, [&]() { return llm_worker_stop.load() || !llm_q.empty(); });
                        if (llm_worker_stop.load() && llm_q.empty()) break;
                        ev = std::move(llm_q.front());
                        llm_q.pop_front();
                    }
                    while (llm.has_waiting_query() && !llm_worker_stop.load()) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(10));
                    }
                    std::string lerr;
                    if (!llm.ingest_verified_event(ev, &lerr)) {
                        qsol::log::warn("llm", lerr);
                    }
                    // Yield briefly so interactive /v1/extract and HTTP queries stay responsive.
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
            });
            runtime.add_event_callback([&](const qsol::VerifiedEvent& ev) {
                std::lock_guard<std::mutex> lk(llm_q_mu);
                if (llm_q.size() >= 64) llm_q.pop_front();
                llm_q.push_back(ev);
                llm_q_cv.notify_one();
            });
        }
    }

    qsol::ApiServerConfig acfg;
    acfg.rpc_listen = cfg.rpc_listen;
    acfg.ws_listen = cfg.ws_listen;
    acfg.http_listen = cfg.http_listen;
    acfg.stream_paths = cfg.stream_paths;
    acfg.auth_token = cfg.auth_token;
    acfg.rpc_fallback = cfg.rpc_fallback;
    acfg.strict_offline = cfg.strict_offline;
    for (const auto& own : cfg.spl_token_owners) {
        if (!own.owner.empty()) acfg.indexed_spl_token_owners.insert(own.owner);
    }
    for (const auto& p : cfg.programs) {
        if (!p.id.empty()) acfg.watched_programs.insert(p.id);
    }

    qsol::ApiServer api(acfg, store, runtime);
    api.set_llm_engine(llm.is_loaded() ? &llm : nullptr);
    runtime.add_event_callback([&api](const qsol::VerifiedEvent& ev) { api.on_verified_event(ev); });
    runtime.add_account_callback([&api](const qsol::AccountRecord& acct) { api.on_account_update(acct); });

    if (!run_once && !api.start(&err)) {
        std::cerr << "API server error: " << err << "\n";
        return 1;
    }

    std::unique_ptr<qsol::ShredSource> src;
    if (cfg.source == "relay") {
        qsol::RelayClientSource::Options ropts;
        ropts.url = cfg.relays.empty() ? "tls://127.0.0.1:9443" : cfg.relays.front();
        ropts.tls_ca_pem = cfg.relay_tls_ca;
        ropts.auto_reconnect = !run_once;
        for (const auto& p : cfg.programs) ropts.program_ids.push_back(p.id);
        for (const auto& p : cfg.programs) {
            for (const auto& ea : p.external_accounts) ropts.watched_accounts.push_back(ea);
        }
        for (const auto& own : cfg.spl_token_owners) {
            if (!own.owner.empty()) ropts.watched_accounts.push_back(own.owner);
        }
        src = std::make_unique<qsol::RelayClientSource>(std::move(ropts));
    } else {
        src = std::make_unique<qsol::FixtureSource>(cfg.fixture_path);
    }

    src->set_slot_cert_handler([&runtime](const qsol::SlotCertFrame& sc) {
        std::string r;
        if (!runtime.ingest_slot_cert(sc, &r)) {
            qsol::log::warn("slot-cert", "Rejected slot " + std::to_string(sc.slot) + ": " + r);
        }
    });

    std::thread src_thread([&]() {
        std::string serr;
        src->run(
            [&runtime](const qsol::FinalizedTxBundle& b) {
                std::string r;
                if (!runtime.ingest_transaction(b, &r)) {
                    qsol::log::warn("ingest", r);
                }
            },
            [&runtime](const qsol::DirtyWriteAlert& a) {
                runtime.handle_dirty_alert(a);
            },
            &serr
        );
        if (!serr.empty()) qsol::log::warn("source", serr);
        if (run_once) g_stop.store(true);
    });

    // Tight 2s batched blockHeight + latestBlockhash sync (exact lastValidBlockHeight + recent ring).
    std::atomic<bool> meta_sync_stop{false};
    std::thread meta_sync_thread;
    if (!run_once && !cfg.strict_offline && !cfg.rpc_fallback.empty()) {
        const std::string fb_url = cfg.rpc_fallback;
        meta_sync_thread = std::thread([fb_url, &store, &api, &meta_sync_stop]() {
            using json = nlohmann::json;
            static constexpr const char* kBatchReq =
                R"([{"jsonrpc":"2.0","id":1,"method":"getEpochInfo","params":[{"commitment":"confirmed"}]},)"
                R"({"jsonrpc":"2.0","id":2,"method":"getLatestBlockhash","params":[{"commitment":"confirmed"}]}])";
            bool first_tick = true;
            int sleep_ticks = 20; // 20 * 100ms = 2s normal cadence
            while (!meta_sync_stop.load()) {
                if (!first_tick) {
                    for (int i = 0; i < sleep_ticks && !meta_sync_stop.load(); ++i) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(100));
                    }
                }
                first_tick = false;
                if (meta_sync_stop.load()) break;

                auto res = qsol::http::post_json(fb_url, kBatchReq, 5);
                if (!res.ok) {
                    // Back off gently on 429 or transient upstream errors.
                    sleep_ticks = (res.status == 429) ? 60 : 30;
                    continue;
                }
                auto arr = json::parse(res.body, nullptr, false);
                if (!arr.is_array()) {
                    sleep_ticks = 30;
                    continue;
                }
                bool saw_ok = false;
                for (const auto& item : arr) {
                    if (!item.is_object() || !item.contains("result") || !item["result"].is_object()) continue;
                    int rid = item.value("id", 0);
                    const auto& r = item["result"];
                    if (rid == 1) {
                        uint64_t abs_slot = r.value("absoluteSlot", 0ULL);
                        uint64_t bh = r.value("blockHeight", 0ULL);
                        uint64_t cur_bh = store.block_height();
                        if (bh > 0 && bh != cur_bh) store.set_meta("block_height", std::to_string(bh));
                        api.record_upstream_tip(abs_slot, bh);
                        saw_ok = true;
                    } else if (rid == 2) {
                        uint64_t ctx_slot = r.value("context", json::object()).value("slot", 0ULL);
                        if (r.contains("value") && r["value"].is_object()) {
                            std::string h = r["value"].value("blockhash", "");
                            uint64_t last_valid = r["value"].value("lastValidBlockHeight", 0ULL);
                            if (!h.empty()) {
                                store.set_meta("latest_blockhash", h);
                                api.record_blockhash(h, last_valid, ctx_slot);
                                saw_ok = true;
                            }
                        }
                    }
                }
                sleep_ticks = saw_ok ? 20 : 30;
            }
        });
    }

    while (!g_stop.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    meta_sync_stop.store(true);
    if (meta_sync_thread.joinable()) meta_sync_thread.join();
    src->stop();
    if (src_thread.joinable()) src_thread.join();
    llm_worker_stop.store(true);
    llm_q_cv.notify_all();
    if (llm_worker.joinable()) llm_worker.join();
    api.stop();
    llm.unload();
    store.close();
    return 0;
}
