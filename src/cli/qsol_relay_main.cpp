#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>

#include "consensus/consensus.hpp"
#include "core/config.hpp"
#include "core/encoding.hpp"
#include "core/http_client.hpp"
#include "core/log.hpp"
#include "qsol/qsol_svm.h"
#include "relay/gossip_client.hpp"
#include "relay/relay.hpp"
#include "relay/turbine_ingest.hpp"

using json = nlohmann::json;
namespace fs = std::filesystem;

namespace {
std::atomic<bool> g_stop{false};
void handle_sig(int) { g_stop.store(true); }

struct PendingSlotTx {
    qsol::FinalizedTxBundle bundle;
    std::vector<std::string> program_ids;
    std::vector<std::string> writable_accounts;
    qsol::Signature64 sig{};
};

struct RepairPeer {
    qsol::Pubkey pubkey{};
    std::string ip;
    uint16_t port = 0;
    uint64_t stake = 0;
    bool ping_verified = false;
};

void extract_tx_routing(const std::vector<uint8_t>& raw_tx,
                        std::vector<std::string>& program_ids,
                        std::vector<std::string>& writable_accounts,
                        qsol::Signature64& sig_out) {
    char* err = nullptr;
    char* parsed_c = qsol_svm_parse_tx_json(raw_tx.data(), raw_tx.size(), nullptr, nullptr, &err);
    if (!parsed_c) {
        qsol_svm_free_str(err);
        return;
    }
    auto pj = json::parse(parsed_c, nullptr, false);
    qsol_svm_free_str(parsed_c);
    qsol_svm_free_str(err);
    if (!pj.is_object()) return;

    if (pj.contains("signature") && pj["signature"].is_string()) {
        if (auto s = qsol::enc::b58_to_sig(pj["signature"].get<std::string>())) sig_out = *s;
    }
    if (pj.contains("program_ids") && pj["program_ids"].is_array()) {
        for (const auto& p : pj["program_ids"]) {
            if (p.is_string()) program_ids.push_back(p.get<std::string>());
        }
    }
    if (pj.contains("writable_accounts") && pj["writable_accounts"].is_array()) {
        for (const auto& w : pj["writable_accounts"]) {
            if (w.is_string()) writable_accounts.push_back(w.get<std::string>());
        }
    }
}

void save_peers_cache(const std::string& path, const std::vector<RepairPeer>& peers) {
    if (path.empty()) return;
    std::error_code ec;
    fs::create_directories(fs::path(path).parent_path(), ec);
    json arr = json::array();
    for (const auto& p : peers) {
        arr.push_back({
            {"pubkey", qsol::enc::pubkey_to_b58(p.pubkey)},
            {"ip", p.ip},
            {"port", p.port},
            {"stake", p.stake},
        });
    }
    std::ofstream ofs(path, std::ios::trunc);
    if (ofs) ofs << arr.dump();
}

std::vector<RepairPeer> load_peers_cache(const std::string& path) {
    std::vector<RepairPeer> out;
    if (path.empty()) return out;
    std::ifstream ifs(path);
    if (!ifs) return out;
    std::stringstream ss;
    ss << ifs.rdbuf();
    auto arr = json::parse(ss.str(), nullptr, false);
    if (!arr.is_array()) return out;
    for (const auto& item : arr) {
        auto pk = qsol::enc::b58_to_pubkey(item.value("pubkey", ""));
        if (!pk) continue;
        RepairPeer p;
        p.pubkey = *pk;
        p.ip = item.value("ip", "");
        p.port = item.value("port", static_cast<uint16_t>(0));
        p.stake = item.value("stake", 0ULL);
        if (!p.ip.empty() && p.port > 0) out.push_back(std::move(p));
    }
    return out;
}

bool bootstrap_cluster(const std::string& rpc_url,
                       uint16_t shred_version,
                       std::unordered_map<uint64_t, qsol::Pubkey>& slot_leaders,
                       std::vector<RepairPeer>& peers_out,
                       uint64_t& epoch_out,
                       uint64_t& tip_slot_out,
                       bool fetch_schedule) {
    auto ep = qsol::http::post_json(
        rpc_url,
        R"({"jsonrpc":"2.0","id":1,"method":"getEpochInfo","params":[{"commitment":"confirmed"}]})",
        10
    );
    if (!ep.ok) return false;
    uint64_t abs_slot = 0;
    uint64_t prev_epoch = epoch_out;
    auto ej = json::parse(ep.body, nullptr, false);
    if (ej.is_object() && ej.contains("result") && ej["result"].is_object()) {
        epoch_out = ej["result"].value("epoch", 0ULL);
        abs_slot = ej["result"].value("absoluteSlot", 0ULL);
        if (abs_slot > tip_slot_out) tip_slot_out = abs_slot;
    }

    if ((fetch_schedule || epoch_out != prev_epoch || slot_leaders.empty()) && abs_slot > 0) {
        uint64_t epoch_start = abs_slot - (abs_slot % 432000ULL);
        auto ls = qsol::http::post_json(
            rpc_url, R"({"jsonrpc":"2.0","id":2,"method":"getLeaderSchedule"})", 15);
        if (ls.ok) {
            auto lj = json::parse(ls.body, nullptr, false);
            if (lj.is_object() && lj.contains("result") && lj["result"].is_object()) {
                std::unordered_map<uint64_t, qsol::Pubkey> next_leaders;
                next_leaders.reserve(432000);
                for (auto it = lj["result"].begin(); it != lj["result"].end(); ++it) {
                    auto pk = qsol::enc::b58_to_pubkey(it.key());
                    if (!pk || !it.value().is_array()) continue;
                    for (const auto& rel : it.value()) {
                        if (rel.is_number_unsigned()) {
                            next_leaders[epoch_start + rel.get<uint64_t>()] = *pk;
                        }
                    }
                }
                if (!next_leaders.empty()) {
                    slot_leaders = std::move(next_leaders);
                    qsol::log::info("qsol-relay", "Bootstrapped " + std::to_string(slot_leaders.size()) +
                                    " leader schedule entries for epoch " + std::to_string(epoch_out));
                }
            }
        }
    }

    // Build stake map from getVoteAccounts to rank serveRepair peers by stake.
    std::unordered_map<std::string, uint64_t> stake_by_node;
    auto va = qsol::http::post_json(
        rpc_url, R"({"jsonrpc":"2.0","id":3,"method":"getVoteAccounts","params":[{"commitment":"finalized"}]})", 15);
    if (va.ok) {
        auto vj = json::parse(va.body, nullptr, false);
        if (vj.is_object() && vj.contains("result") && vj["result"].is_object() &&
            vj["result"].contains("current") && vj["result"]["current"].is_array()) {
            for (const auto& v : vj["result"]["current"]) {
                if (v.is_object()) {
                    stake_by_node[v.value("nodePubkey", "")] += v.value("activatedStake", 0ULL);
                }
            }
        }
    }

    auto cn = qsol::http::post_json(
        rpc_url, R"({"jsonrpc":"2.0","id":4,"method":"getClusterNodes"})", 15);
    if (cn.ok) {
        auto cj = json::parse(cn.body, nullptr, false);
        if (cj.is_object() && cj.contains("result") && cj["result"].is_array()) {
            std::vector<RepairPeer> candidates;
            for (const auto& n : cj["result"]) {
                if (!n.is_object()) continue;
                if (n.value("shredVersion", 0) != shred_version) continue;
                if (!n.contains("serveRepair") || !n["serveRepair"].is_string()) continue;
                std::string sr = n["serveRepair"].get<std::string>();
                std::string ip;
                uint16_t port = 0;
                if (!qsol::parse_host_port(sr, ip, port) || port == 0) continue;
                std::string pk_b58 = n.value("pubkey", "");
                auto pk = qsol::enc::b58_to_pubkey(pk_b58);
                if (!pk) continue;
                RepairPeer rp;
                rp.pubkey = *pk;
                rp.ip = std::move(ip);
                rp.port = port;
                auto sit = stake_by_node.find(pk_b58);
                rp.stake = (sit != stake_by_node.end()) ? sit->second : 0ULL;
                candidates.push_back(std::move(rp));
            }
            std::sort(candidates.begin(), candidates.end(),
                      [](const RepairPeer& a, const RepairPeer& b) { return a.stake > b.stake; });
            if (candidates.size() > 32) candidates.resize(32);
            if (!candidates.empty()) {
                peers_out = std::move(candidates);
                qsol::log::info("qsol-relay", "Loaded " + std::to_string(peers_out.size()) +
                                " serveRepair peers (shredVersion=" + std::to_string(shred_version) + ")");
            }
        }
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    std::signal(SIGINT, handle_sig);
    std::signal(SIGTERM, handle_sig);

    qsol::RelayOptions opts;
    std::string rpc_bootstrap;
    std::string state_dir;
    std::string repair_peer_arg;
    std::vector<std::string> entrypoints;
    uint16_t gossip_port = 0;
    std::string advertise_ip;
    uint16_t shred_version = 50093;
    bool wait_for_cert = true;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--listen" && i + 1 < argc) opts.listen_addr = argv[++i];
        else if (a == "--tls-cert" && i + 1 < argc) opts.tls_cert_pem = argv[++i];
        else if (a == "--tls-key" && i + 1 < argc) opts.tls_key_pem = argv[++i];
        else if (a == "--turbine-udp-port" && i + 1 < argc) opts.turbine_udp_port = static_cast<uint16_t>(std::stoi(argv[++i]));
        else if (a == "--gossip-port" && i + 1 < argc) gossip_port = static_cast<uint16_t>(std::stoi(argv[++i]));
        else if (a == "--entrypoint" && i + 1 < argc) entrypoints.emplace_back(argv[++i]);
        else if (a == "--advertise-ip" && i + 1 < argc) advertise_ip = argv[++i];
        else if (a == "--rpc-bootstrap" && i + 1 < argc) rpc_bootstrap = argv[++i];
        else if (a == "--state-dir" && i + 1 < argc) state_dir = argv[++i];
        else if (a == "--repair-peer" && i + 1 < argc) repair_peer_arg = argv[++i];
        else if (a == "--shred-version" && i + 1 < argc) shred_version = static_cast<uint16_t>(std::stoi(argv[++i]));
        else if (a == "--no-wait-cert") wait_for_cert = false;
        else if (a == "--help" || a == "-h") {
            std::cout <<
                "Usage: qsol-relay [options]\n"
                "  --listen 127.0.0.1:9443\n"
                "  --tls-cert cert.pem --tls-key key.pem\n"
                "  --turbine-udp-port 8100\n"
                "  --gossip-port 8101 --entrypoint entrypoint.mainnet-beta.solana.com:8001\n"
                "  --advertise-ip <public_ip>\n"
                "  --rpc-bootstrap https://api.mainnet-beta.solana.com\n"
                "  --state-dir /var/lib/qsol/relay\n"
                "  --repair-peer <ip:port:pubkey_b58>\n"
                "  --shred-version 50093\n"
                "  --no-wait-cert\n";
            return 0;
        }
    }

    std::string peers_cache_path = state_dir.empty() ? "" : (fs::path(state_dir) / "repair_peers.json").string();

    std::mutex state_mu;
    std::unordered_map<uint64_t, qsol::Pubkey> leader_schedule;
    std::vector<RepairPeer> peers = load_peers_cache(peers_cache_path);
    uint64_t current_epoch = 0;
    std::atomic<uint64_t> tip_slot{0};

    if (!repair_peer_arg.empty()) {
        // Accept ip:port:pubkey_b58
        auto c1 = repair_peer_arg.find(':');
        auto c2 = repair_peer_arg.find(':', c1 == std::string::npos ? 0 : c1 + 1);
        if (c1 != std::string::npos && c2 != std::string::npos) {
            RepairPeer p;
            p.ip = repair_peer_arg.substr(0, c1);
            p.port = static_cast<uint16_t>(std::stoi(repair_peer_arg.substr(c1 + 1, c2 - c1 - 1)));
            if (auto pk = qsol::enc::b58_to_pubkey(repair_peer_arg.substr(c2 + 1))) {
                p.pubkey = *pk;
                peers.insert(peers.begin(), std::move(p));
            }
        }
    }

    if (!rpc_bootstrap.empty()) {
        uint64_t t = 0;
        if (bootstrap_cluster(rpc_bootstrap, shred_version, leader_schedule, peers, current_epoch, t, true)) {
            tip_slot.store(t);
            save_peers_cache(peers_cache_path, peers);
        }
    }

    qsol::RelayServer relay(opts);
    std::string err;
    if (!relay.start(&err)) {
        std::cerr << "qsol-relay failed: " << err << "\n";
        return 1;
    }

    std::mutex pending_mu;
    std::map<uint64_t, std::vector<PendingSlotTx>> pending_by_slot;
    std::map<uint64_t, qsol::BlockFinalizationCert> cert_by_slot;
    std::map<uint64_t, std::string> last_hash_by_slot;
    std::atomic<uint64_t> certs_broadcast{0};

    std::unique_ptr<qsol::TurbineIngest> ingest;
    std::unique_ptr<qsol::GossipClient> gossip;
    std::thread repair_thread;

    if (!entrypoints.empty() && gossip_port > 0) {
        qsol::GossipClient::Options gopts;
        gopts.gossip_port = gossip_port;
        gopts.tvu_port = opts.turbine_udp_port;
        gopts.advertise_ip = advertise_ip;
        gopts.shred_version = shred_version;
        gopts.entrypoints = entrypoints;
        gossip = std::make_unique<qsol::GossipClient>(std::move(gopts));
        std::string gerr;
        if (!gossip->start([&](const qsol::GossipPeerInfo& gp) {
            if (gp.repair_ip.empty() || gp.repair_port == 0) return;
            std::lock_guard<std::mutex> lk(state_mu);
            if (peers.size() >= 64) return;
            for (const auto& existing : peers) {
                if (existing.pubkey == gp.pubkey) return;
            }
            RepairPeer rp;
            rp.pubkey = gp.pubkey;
            rp.ip = gp.repair_ip;
            rp.port = gp.repair_port;
            peers.push_back(std::move(rp));
        }, &gerr)) {
            qsol::log::warn("qsol-relay", "Gossip start failed (continuing with repair peers): " + gerr);
            gossip.reset();
        }
    }

    if (opts.turbine_udp_port > 0) {
        qsol::TurbineIngest::Options topts;
        topts.udp_port = opts.turbine_udp_port;
        topts.epoch = current_epoch;
        topts.shred_version = shred_version;
        ingest = std::make_unique<qsol::TurbineIngest>(topts);

        ingest->set_leader_lookup([&](uint64_t slot) -> std::optional<qsol::Pubkey> {
            std::lock_guard<std::mutex> lk(state_mu);
            auto it = leader_schedule.find(slot);
            if (it == leader_schedule.end()) return std::nullopt;
            return it->second;
        });

        ingest->set_ping_verified_callback([&](const qsol::Pubkey& peer_pk, const std::string&, uint16_t) {
            std::lock_guard<std::mutex> lk(state_mu);
            for (auto& p : peers) {
                if (p.pubkey == peer_pk) {
                    p.ping_verified = true;
                    break;
                }
            }
        });

        if (!ingest->start([&](const qsol::DecodedBlockSlice& slice) {
            uint64_t cur_tip = tip_slot.load();
            if (slice.slot > cur_tip) tip_slot.store(slice.slot);

            std::lock_guard<std::mutex> lk(pending_mu);
            if (!slice.last_blockhash.empty()) {
                last_hash_by_slot[slice.slot] = slice.last_blockhash;
                while (last_hash_by_slot.size() > 64) last_hash_by_slot.erase(last_hash_by_slot.begin());
            }

            if (slice.has_footer && slice.block_cert.has_value()) {
                const auto& cert = *slice.block_cert;
                cert_by_slot[cert.slot] = cert;
                while (cert_by_slot.size() > 64) cert_by_slot.erase(cert_by_slot.begin());

                // Broadcast verified slot cert frame even if zero txs match client program filters.
                qsol::SlotCertFrame sc;
                sc.slot = cert.slot;
                sc.epoch = cert.epoch;
                sc.block_id = cert.block_id;
                auto hit = last_hash_by_slot.find(cert.slot);
                if (hit != last_hash_by_slot.end()) sc.last_blockhash = hit->second;
                sc.cert = cert;
                sc.shred_proof = slice.proof_slice;
                relay.broadcast_slot_cert(sc);
                certs_broadcast.fetch_add(1);

                // Flush buffered txs waiting for cert.slot's BLS cert.
                auto pit = pending_by_slot.find(cert.slot);
                if (pit != pending_by_slot.end()) {
                    for (auto& pt : pit->second) {
                        pt.bundle.block_id = cert.block_id;
                        pt.bundle.block_cert = cert;
                        relay.broadcast_bundle(pt.bundle, pt.program_ids, pt.writable_accounts, pt.sig);
                    }
                    pending_by_slot.erase(pit);
                }
                return;
            }

            auto cit = cert_by_slot.find(slice.slot);
            for (const auto& raw_tx : slice.raw_txs) {
                PendingSlotTx pt;
                pt.bundle.slot = slice.slot;
                pt.bundle.epoch = current_epoch;
                pt.bundle.raw_tx = raw_tx;
                pt.bundle.shred_proof = slice.proof_slice;
                extract_tx_routing(raw_tx, pt.program_ids, pt.writable_accounts, pt.sig);

                if (cit != cert_by_slot.end()) {
                    pt.bundle.block_id = cit->second.block_id;
                    pt.bundle.block_cert = cit->second;
                    relay.broadcast_bundle(pt.bundle, pt.program_ids, pt.writable_accounts, pt.sig);
                } else if (!wait_for_cert) {
                    relay.broadcast_bundle(pt.bundle, pt.program_ids, pt.writable_accounts, pt.sig);
                } else {
                    pending_by_slot[slice.slot].push_back(std::move(pt));
                    while (pending_by_slot.size() > 64) {
                        pending_by_slot.erase(pending_by_slot.begin());
                    }
                }
            }
        }, &err)) {
            std::cerr << "turbine-ingest failed: " << err << "\n";
            return 1;
        }

        // Active signed Repair follower thread (works cleanly through home NAT!).
        // Dedupes per-(slot, shred_idx) with a 200ms cooldown so we never flood duplicates
        // and finish full slots rapidly right at chain tip.
        repair_thread = std::thread([&]() {
            size_t rr = 0;
            auto last_refresh = std::chrono::steady_clock::now();
            auto last_log = std::chrono::steady_clock::now();
            std::unordered_map<uint64_t, uint64_t> last_req_ms; // key = (slot<<20)|idx -> ms
            uint64_t last_prune_ms = 0;

            auto now_ms = []() -> uint64_t {
                return static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now().time_since_epoch()).count());
            };
            auto can_request = [&](uint64_t slot, uint32_t idx, uint64_t tms, uint64_t cooldown_ms) {
                uint64_t k = (slot << 20) | (idx & 0xFFFFFu);
                auto it = last_req_ms.find(k);
                if (it != last_req_ms.end() && tms - it->second < cooldown_ms) return false;
                last_req_ms[k] = tms;
                return true;
            };

            while (!g_stop.load()) {
                auto now = std::chrono::steady_clock::now();
                uint64_t tms = now_ms();
                if (tms - last_prune_ms > 5000) {
                    last_prune_ms = tms;
                    if (last_req_ms.size() > 16384) last_req_ms.clear();
                }

                // Periodically refresh leader schedule / peers / tip sanity if RPC bootstrap exists.
                if (!rpc_bootstrap.empty() &&
                    std::chrono::duration_cast<std::chrono::seconds>(now - last_refresh).count() >= 30) {
                    last_refresh = now;
                    std::vector<RepairPeer> next_peers;
                    uint64_t next_epoch = current_epoch;
                    uint64_t rpc_tip = 0;
                    bool need_sched = false;
                    {
                        std::lock_guard<std::mutex> lk(state_mu);
                        need_sched = leader_schedule.empty();
                    }
                    std::unordered_map<uint64_t, qsol::Pubkey> fetched_leaders;
                    if (bootstrap_cluster(rpc_bootstrap, shred_version, fetched_leaders, next_peers,
                                          next_epoch, rpc_tip, need_sched)) {
                        std::lock_guard<std::mutex> lk(state_mu);
                        if (!fetched_leaders.empty()) leader_schedule = std::move(fetched_leaders);
                        if (!next_peers.empty()) {
                            // Preserve ping_verified flags across refreshes.
                            std::unordered_map<std::string, bool> verified_map;
                            for (const auto& p : peers) {
                                if (p.ping_verified) verified_map[qsol::enc::pubkey_to_b58(p.pubkey)] = true;
                            }
                            for (auto& np : next_peers) {
                                if (verified_map.count(qsol::enc::pubkey_to_b58(np.pubkey))) {
                                    np.ping_verified = true;
                                }
                            }
                            peers = std::move(next_peers);
                            save_peers_cache(peers_cache_path, peers);
                        }
                        if (next_epoch != current_epoch) {
                            current_epoch = next_epoch;
                            ingest->set_epoch(current_epoch);
                        }
                    // When RPC tip is ahead by >8 slots, jump straight to live tip.
                    uint64_t cur = tip_slot.load();
                    if (rpc_tip > cur + 8) tip_slot.store(rpc_tip);
                    }
                }

                std::vector<RepairPeer> snap;
                {
                    std::lock_guard<std::mutex> lk(state_mu);
                    snap = peers;
                }
                uint64_t cur_tip = std::max(tip_slot.load(), ingest->max_slot_seen());
                if (cur_tip > tip_slot.load()) tip_slot.store(cur_tip);

                if (!snap.empty() && cur_tip > 0) {
                    // Prefer ping-verified peers for data requests, rotate all peers for discovery.
                    std::vector<size_t> verified_idx;
                    for (size_t i = 0; i < snap.size(); ++i) {
                        if (snap[i].ping_verified) verified_idx.push_back(i);
                    }
                    auto pick_peer = [&](bool prefer_verified) -> const RepairPeer& {
                        if (prefer_verified && !verified_idx.empty()) {
                            return snap[verified_idx[(rr++) % verified_idx.size()]];
                        }
                        return snap[(rr++) % snap.size()];
                    };

                    // Chase live chain tip FIRST — leap across 4-slot / 8-slot offline leader skips!
                    static uint64_t s_last_tip_val = 0;
                    static uint64_t s_last_tip_ms = 0;
                    if (cur_tip > s_last_tip_val) {
                        s_last_tip_val = cur_tip;
                        s_last_tip_ms = tms;
                    }
                    uint64_t stale_ms = (s_last_tip_ms > 0) ? (tms - s_last_tip_ms) : 0;
                    size_t reqs = 0;
                    static constexpr uint64_t kFastOffsets[] = {0, 1, 2, 3, 4, 5, 8, 12};
                    for (uint64_t off : kFastOffsets) {
                        uint64_t s = cur_tip + off;
                        if (!can_request(s, 0xFFFFEu, tms, 90)) continue;
                        const auto& p = pick_peer(verified_idx.size() >= 3);
                        ingest->send_repair_highest_window_index(p.ip, p.port, p.pubkey, s, 0);
                        reqs++;
                    }
                    // If tip hasn't advanced in >700ms, fan out further across peers to leap big skip ranges.
                    if (stale_ms > 700) {
                        for (uint64_t off : {16ULL, 20ULL, 24ULL, 32ULL}) {
                            uint64_t s = cur_tip + off;
                            if (!can_request(s, 0xFFFFEu, tms, 150)) continue;
                            const auto& p = pick_peer(true);
                            ingest->send_repair_highest_window_index(p.ip, p.port, p.pubkey, s, 0);
                            reqs++;
                        }
                    }
                    // Prime unverified peers so Ping->Pong completes quickly.
                    if (verified_idx.size() < std::min<size_t>(20, snap.size())) {
                        for (size_t i = 0; i < snap.size() && i < 8; ++i) {
                            const auto& p = snap[(rr++) % snap.size()];
                            if (!p.ping_verified) {
                                ingest->send_repair_highest_window_index(p.ip, p.port, p.pubkey, cur_tip, 0);
                                reqs++;
                            }
                        }
                    }
                    // Priority 1: complete active tip & tip+1 slots first (minimize slot_delta).
                    for (uint64_t s = cur_tip; s <= cur_tip + 1 && reqs < 256; ++s) {
                        if (ingest->slot_has_last_shred(s) && ingest->missing_data_indices(s, 1).empty()) continue;
                        auto missing = ingest->missing_data_indices(s, 512);
                        for (uint32_t m_idx : missing) {
                            if (reqs >= 256) break;
                            if (!can_request(s, m_idx, tms, 220)) continue;
                            const auto& p = pick_peer(true);
                            ingest->send_repair_window_index(p.ip, p.port, p.pubkey, s, m_idx);
                            reqs++;
                        }
                    }
                    // Priority 2: backfill immediately preceding slots so BlockFooterV1 & watched txs complete.
                    uint64_t start_s = (cur_tip > 6) ? (cur_tip - 6) : 0;
                    for (uint64_t s = cur_tip; s > start_s && reqs < 400; --s) {
                        uint64_t bs = s - 1;
                        if (ingest->slot_has_last_shred(bs) && ingest->missing_data_indices(bs, 1).empty()) continue;
                        auto missing = ingest->missing_data_indices(bs, 512);
                        for (uint32_t m_idx : missing) {
                            if (reqs >= 400) break;
                            if (!can_request(bs, m_idx, tms, 220)) continue;
                            const auto& p = pick_peer(true);
                            ingest->send_repair_window_index(p.ip, p.port, p.pubkey, bs, m_idx);
                            reqs++;
                        }
                    }
                }

                if (std::chrono::duration_cast<std::chrono::seconds>(now - last_log).count() >= 5) {
                    last_log = now;
                    auto st = ingest->stats();
                    std::string gs_str;
                    if (gossip) {
                        auto gs = gossip->stats();
                        gs_str = " gossip_peers=" + std::to_string(gs.peers_discovered) +
                                 " g_pongs=" + std::to_string(gs.pongs_tx) +
                                 " g_resp=" + std::to_string(gs.pull_responses_rx);
                    }
                    qsol::log::info("qsol-relay",
                        "tip=" + std::to_string(tip_slot.load()) +
                        " pings=" + std::to_string(st.repair_pings_rx) +
                        " pongs=" + std::to_string(st.repair_pongs_tx) +
                        " repair_rx=" + std::to_string(st.repair_shreds_rx) +
                        " parsed=" + std::to_string(st.shreds_parsed) +
                        " blocks=" + std::to_string(st.blocks_decoded) +
                        " footers=" + std::to_string(st.footers_decoded) +
                        " txs=" + std::to_string(st.txs_extracted) +
                        " certs_tx=" + std::to_string(certs_broadcast.load()) + gs_str);
                }

                std::this_thread::sleep_for(std::chrono::milliseconds(15));
            }
        });
    }

    while (!g_stop.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
    if (repair_thread.joinable()) repair_thread.join();
    if (gossip) gossip->stop();
    if (ingest) ingest->stop();
    relay.stop();
    return 0;
}
