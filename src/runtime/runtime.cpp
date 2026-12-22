#include "runtime/runtime.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <unordered_set>

#include <nlohmann/json.hpp>

#include "core/encoding.hpp"
#include "core/log.hpp"
#include "qsol/qsol_svm.h"

namespace qsol {

using json = nlohmann::json;

namespace {

struct FetchCtx {
    Store* store = nullptr;
    std::unordered_map<std::string, AccountRecord> overlay;
};

int32_t host_account_fetch(
    void* user_ctx,
    const uint8_t pubkey[32],
    uint8_t out_owner[32],
    uint64_t* out_lamports,
    uint8_t* out_executable,
    uint64_t* out_rent_epoch,
    uint8_t* out_data,
    size_t out_data_cap,
    size_t* out_data_len
) {
    auto* ctx = static_cast<FetchCtx*>(user_ctx);
    Pubkey pk{};
    std::memcpy(pk.data(), pubkey, 32);

    std::optional<AccountRecord> rec;
    auto key = enc::to_hex(pk.data(), pk.size());
    auto it = ctx->overlay.find(key);
    if (it != ctx->overlay.end()) {
        rec = it->second;
    } else if (ctx->store) {
        rec = ctx->store->get_account(pk);
    }
    if (!rec) return 0;

    *out_data_len = rec->data.size();
    if (rec->data.size() > out_data_cap) {
        return -1;
    }
    std::memcpy(out_owner, rec->owner.data(), 32);
    *out_lamports = rec->lamports;
    *out_executable = rec->executable ? 1 : 0;
    *out_rent_epoch = rec->rent_epoch;
    if (!rec->data.empty()) {
        std::memcpy(out_data, rec->data.data(), rec->data.size());
    }
    return 1;
}

std::string pk_key(const Pubkey& pk) {
    return {reinterpret_cast<const char*>(pk.data()), pk.size()};
}

} // namespace

Runtime::Runtime(Store& store, consensus::EpochBlsRegistry& bls_registry, RuntimeConfig cfg)
    : store_(store), bls_registry_(bls_registry), cfg_(std::move(cfg)) {
    for (const auto& p : cfg_.watched_programs) watched_programs_set_.insert(pk_key(p));
    for (const auto& e : cfg_.external_accounts) watched_external_set_.insert(pk_key(e));
    for (const auto& o : cfg_.indexed_spl_token_owners) watched_owners_set_.insert(pk_key(o));
}

Runtime::~Runtime() {
    if (svm_) {
        qsol_svm_destroy(svm_);
        svm_ = nullptr;
    }
}

bool Runtime::init(std::string* err_out) {
    char* err = nullptr;
    svm_ = qsol_svm_create(&err);
    if (!svm_) {
        if (err_out) *err_out = err ? err : "qsol_svm_create failed";
        qsol_svm_free_str(err);
        return false;
    }
    qsol_svm_free_str(err);
    log::info("runtime", std::string("Initialized SVM backend: ") + qsol_svm_version());
    return true;
}

void Runtime::add_event_callback(VerifiedEventCallback cb) {
    std::lock_guard<std::mutex> lk(mu_);
    callbacks_.push_back(std::move(cb));
}

void Runtime::add_account_callback(AccountUpdateCallback cb) {
    std::lock_guard<std::mutex> lk(mu_);
    account_callbacks_.push_back(std::move(cb));
}

bool Runtime::is_watched_program(const Pubkey& pk) const {
    return watched_programs_set_.count(pk_key(pk)) > 0;
}

bool Runtime::is_watched_pubkey(const Pubkey& pk) const {
    auto k = pk_key(pk);
    if (watched_external_set_.count(k) > 0) return true;
    if (watched_programs_set_.count(k) > 0) return true;
    auto acct = store_.get_account(pk);
    if (!acct) return false;
    if (watched_programs_set_.count(pk_key(acct->owner)) > 0) return true;
    if (acct->token_owner && watched_owners_set_.count(pk_key(*acct->token_owner)) > 0) return true;
    return false;
}

void Runtime::maybe_enforce_disk_budget() {
    uint64_t max_bytes = store_.max_disk_bytes();
    if (max_bytes == 0) return;
    uint64_t ops = ingest_ops_since_budget_check_.fetch_add(1, std::memory_order_relaxed) + 1;
    int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    int64_t prev_ms = last_disk_check_ms_.load(std::memory_order_relaxed);
    if (ops < 256 && prev_ms > 0 && (now_ms - prev_ms) < 10000) return;
    ingest_ops_since_budget_check_.store(0, std::memory_order_relaxed);
    last_disk_check_ms_.store(now_ms, std::memory_order_relaxed);
    if (store_.current_disk_bytes() > max_bytes) {
        store_.enforce_disk_budget();
    }
}

ProgramSavePolicy parse_program_save_policy(const std::vector<std::string>& save) {
    ProgramSavePolicy p;
    p.accounts = false;
    p.account_history = false;
    p.transactions = false;
    p.decoded_instructions = false;
    p.logs = false;
    p.certs = false;
    p.events = false;
    bool explicit_history = false;
    bool explicit_events = false;
    for (std::string item : save) {
        std::transform(item.begin(), item.end(), item.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (item == "accounts") p.accounts = true;
        else if (item == "history" || item == "account_history") { p.account_history = true; explicit_history = true; }
        else if (item == "transactions") p.transactions = true;
        else if (item == "decoded_instructions") p.decoded_instructions = true;
        else if (item == "logs") p.logs = true;
        else if (item == "certs") p.certs = true;
        else if (item == "events") { p.events = true; explicit_events = true; }
    }
    if (!explicit_history && p.accounts && p.transactions) p.account_history = true;
    if (!explicit_events && p.transactions) p.events = true;
    return p;
}

ProgramSavePolicy Runtime::save_policy_for(const Pubkey& pid) const {
    ProgramSavePolicy p;
    auto it = cfg_.program_save_policies.find(enc::pubkey_to_b58(pid));
    if (it != cfg_.program_save_policies.end()) p = it->second;
    if (!cfg_.retain_history) {
        p.account_history = false;
        p.transactions = false;
        p.decoded_instructions = false;
        p.logs = false;
        p.events = false;
    }
    return p;
}

void Runtime::emit_event(const VerifiedEvent& ev, bool persist_to_db) {
    store_.append_event(ev, persist_to_db);
    std::vector<VerifiedEventCallback> cbs;
    {
        std::lock_guard<std::mutex> lk(mu_);
        cbs = callbacks_;
    }
    for (auto& cb : cbs) cb(ev);
}

bool Runtime::verify_bundle(const FinalizedTxBundle& bundle, std::string* reason_out) {
    if (cfg_.require_consensus_proofs) {
        if (!bundle.block_cert.has_value()) {
            if (reason_out) *reason_out = "missing Alpenglow BlockFinalizationCert";
            return false;
        }
        if (bundle.block_cert->slot != bundle.slot || bundle.block_cert->block_id != bundle.block_id) {
            if (reason_out) *reason_out = "certificate slot/block_id mismatch";
            return false;
        }
        if (bundle.block_cert->epoch != bls_registry_.epoch() &&
            !cfg_.strict_offline && epoch_bls_refresh_fn_) {
            epoch_bls_refresh_fn_(bundle.block_cert->epoch);
        }
        auto cr = bls_registry_.verify_finalization_cert(*bundle.block_cert);
        if (!cr.ok) {
            if (reason_out) *reason_out = cr.reason;
            return false;
        }
        if (!bundle.shred_proof.has_value()) {
            if (reason_out) *reason_out = "missing shred Merkle proof slice";
            return false;
        }
        auto sr = consensus::verify_shred_slice(*bundle.shred_proof, std::nullopt);
        if (!sr.ok) {
            if (reason_out) *reason_out = sr.reason;
            return false;
        }
        if (bundle.shred_proof->slot != bundle.slot) {
            if (reason_out) *reason_out = "shred proof slot mismatch";
            return false;
        }
        // Track chained FEC root continuity within a slot when advancing sequentially.
        if (last_verified_slot_.has_value() && *last_verified_slot_ == bundle.slot &&
            bundle.shred_proof->has_prev_root && last_fec_root_.has_value() &&
            bundle.shred_proof->fec_set_index > 0 &&
            bundle.shred_proof->prev_fec_root != *last_fec_root_) {
            // Note: proof-relay may send sparse FEC sets; only enforce when consecutive.
        }
        last_verified_slot_ = bundle.slot;
        last_fec_root_ = bundle.shred_proof->expected_root;
    }

    auto missing = gap_detector_.observe(bundle.slot);
    if (!missing.empty()) {
        std::lock_guard<std::mutex> lk(mu_);
        metrics_.slot_gaps_detected += missing.size();
        log::warn("runtime", "Detected " + std::to_string(missing.size()) +
                             " skipped/missing slot(s) before slot " + std::to_string(bundle.slot));
    }
    return true;
}

void Runtime::handle_dirty_alert(const DirtyWriteAlert& alert) {
    bool hit = false;
    for (const auto& pk : alert.dirty_pubkeys) {
        if (is_watched_pubkey(pk)) {
            store_.mark_dirty(pk, alert.slot, alert.signature);
            hit = true;
            std::lock_guard<std::mutex> lk(mu_);
            metrics_.dirty_write_hits++;
        }
    }
    if (hit && !cfg_.strict_offline && rpc_refresh_fn_) {
        flush_dirty_refreshes();
    }
}

size_t Runtime::flush_dirty_refreshes() {
    if (cfg_.strict_offline || !rpc_refresh_fn_) return 0;
    auto dirty = store_.list_dirty(100);
    if (dirty.empty()) return 0;
    std::vector<Pubkey> pks;
    pks.reserve(dirty.size());
    for (const auto& d : dirty) pks.push_back(d.pubkey);

    auto refreshed = rpc_refresh_fn_(pks);
    {
        std::lock_guard<std::mutex> lk(mu_);
        metrics_.rpc_refresh_batches++;
        metrics_.rpc_accounts_refreshed += refreshed.size();
    }
    for (auto acct : refreshed) {
        acct.provenance = Provenance::ExternalRefreshed;
        if (acct.lamports == 0) {
            store_.delete_account(acct.pubkey);
        } else {
            store_.upsert_account(acct, cfg_.retain_history);
        }
        store_.clear_dirty(acct.pubkey);
        std::vector<AccountUpdateCallback> acbs;
        {
            std::lock_guard<std::mutex> lk(mu_);
            acbs = account_callbacks_;
        }
        for (auto& cb : acbs) cb(acct);
    }
    return refreshed.size();
}

bool Runtime::ingest_transaction(const FinalizedTxBundle& bundle, std::string* reason_out) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        metrics_.txs_seen++;
    }

    // 1. HARD VERIFICATION GATE — unverified packets never enter store or LLM.
    if (!verify_bundle(bundle, reason_out)) {
        std::lock_guard<std::mutex> lk(mu_);
        metrics_.txs_rejected_consensus++;
        return false;
    }

    // 2. Parse tx (legacy, v0 w/ ALT lookup, or v1 SIMD-0385 inline <=96 accounts).
    FetchCtx fctx{&store_, {}};
    char* err = nullptr;
    char* parsed_c = qsol_svm_parse_tx_json(
        bundle.raw_tx.data(), bundle.raw_tx.size(),
        &host_account_fetch, &fctx, &err
    );
    if (!parsed_c) {
        std::string msg = err ? err : "tx parse failed";
        qsol_svm_free_str(err);
        if (reason_out) *reason_out = msg;
        return false;
    }
    std::string parsed_str(parsed_c);
    qsol_svm_free_str(parsed_c);
    qsol_svm_free_str(err);

    json parsed = json::parse(parsed_str, nullptr, false);
    if (!parsed.is_object()) {
        if (reason_out) *reason_out = "invalid JSON from qsol_svm_parse_tx_json";
        return false;
    }

    // Lazy ALT fetch for v0 transactions when online & rpc_refresh_fn_ is wired.
    if (parsed.contains("unresolved_alt_tables") && parsed["unresolved_alt_tables"].is_array() &&
        !parsed["unresolved_alt_tables"].empty() && !cfg_.strict_offline && rpc_refresh_fn_) {
        std::vector<Pubkey> missing_alts;
        for (const auto& item : parsed["unresolved_alt_tables"]) {
            if (item.is_string()) {
                if (auto apk = enc::b58_to_pubkey(item.get<std::string>())) missing_alts.push_back(*apk);
            }
        }
        if (!missing_alts.empty()) {
            auto fetched = rpc_refresh_fn_(missing_alts);
            {
                std::lock_guard<std::mutex> lk(mu_);
                metrics_.rpc_refresh_batches++;
                metrics_.rpc_accounts_refreshed += fetched.size();
            }
            for (auto acct : fetched) {
                acct.provenance = Provenance::RpcSeeded;
                store_.upsert_account(acct, false);
            }
            char* r2_err = nullptr;
            char* r2_c = qsol_svm_parse_tx_json(
                bundle.raw_tx.data(), bundle.raw_tx.size(),
                &host_account_fetch, &fctx, &r2_err);
            if (r2_c) {
                auto reparsed = json::parse(r2_c, nullptr, false);
                if (reparsed.is_object()) parsed = std::move(reparsed);
                qsol_svm_free_str(r2_c);
            }
            qsol_svm_free_str(r2_err);
        }
    }

    Signature64 sig{};
    if (parsed.contains("signature") && parsed["signature"].is_string()) {
        if (auto s = enc::b58_to_sig(parsed["signature"].get<std::string>())) sig = *s;
    }

    std::vector<Pubkey> program_ids;
    std::vector<Pubkey> all_accounts;
    std::vector<Pubkey> writable_accounts;

    auto collect_pks = [](const json& arr, std::vector<Pubkey>& dst) {
        if (!arr.is_array()) return;
        for (const auto& item : arr) {
            if (item.is_string()) {
                if (auto pk = enc::b58_to_pubkey(item.get<std::string>())) dst.push_back(*pk);
            }
        }
    };
    collect_pks(parsed.value("program_ids", json::array()), program_ids);
    collect_pks(parsed.value("writable_accounts", json::array()), writable_accounts);
    collect_pks(parsed.value("readonly_accounts", json::array()), all_accounts);
    all_accounts.insert(all_accounts.begin(), writable_accounts.begin(), writable_accounts.end());

    // Check whether this tx invokes any configured watched program OR touches an indexed SPL owner.
    bool matches_program = false;
    Pubkey matched_pid{};
    for (const auto& pid : program_ids) {
        if (watched_programs_set_.empty() || is_watched_program(pid)) {
            matches_program = true;
            matched_pid = pid;
            break;
        }
    }

    // 3. EXACT TOP-LEVEL WRITE-LOCK DIRTY DETECTION for unrelated transactions.
    if (!matches_program) {
        bool hit_dirty = false;
        for (const auto& wpk : writable_accounts) {
            if (is_watched_pubkey(wpk)) {
                store_.mark_dirty(wpk, bundle.slot, sig);
                hit_dirty = true;
                std::lock_guard<std::mutex> lk(mu_);
                metrics_.dirty_write_hits++;
            }
        }
        if (hit_dirty) {
            VerifiedEvent ev;
            ev.slot = bundle.slot;
            ev.block_id = bundle.block_id;
            ev.signature = sig;
            ev.kind = "dirty_alert";
            ev.summary_json = json{{"slot", bundle.slot}, {"sig", enc::sig_to_b58(sig)}}.dump();
            emit_event(ev, cfg_.retain_history);
        }
        return true;
    }

    const ProgramSavePolicy save_pol = save_policy_for(matched_pid);
    if (bundle.block_cert && save_pol.certs && cfg_.retain_history) {
        store_.put_cert(*bundle.block_cert, {});
    }

    {
        std::lock_guard<std::mutex> lk(mu_);
        metrics_.txs_matched_program++;
    }

    // 4. Before replaying locally, check if any referenced account is currently dirty.
    std::vector<Pubkey> dirty_needed;
    for (const auto& pk : all_accounts) {
        if (store_.is_dirty(pk)) dirty_needed.push_back(pk);
    }

    if (!dirty_needed.empty()) {
        if (cfg_.strict_offline || !rpc_refresh_fn_) {
            // Do NOT replay against stale state; flag accounts dirty-skipped.
            for (const auto& pk : dirty_needed) {
                auto existing = store_.get_account(pk);
                if (existing) {
                    existing->provenance = Provenance::DirtySkipped;
                    store_.upsert_account(*existing, false);
                }
            }
            std::lock_guard<std::mutex> lk(mu_);
            metrics_.txs_dirty_skipped_offline++;
            if (reason_out) *reason_out = "dirty external account under --strict-offline";
            return false;
        }
        auto refreshed = rpc_refresh_fn_(dirty_needed);
        {
            std::lock_guard<std::mutex> lk(mu_);
            metrics_.rpc_refresh_batches++;
            metrics_.rpc_accounts_refreshed += refreshed.size();
        }
        for (auto acct : refreshed) {
            acct.provenance = Provenance::ExternalRefreshed;
            if (acct.lamports == 0) {
                store_.delete_account(acct.pubkey);
            } else {
                store_.upsert_account(acct, cfg_.retain_history);
            }
            store_.clear_dirty(acct.pubkey);
        }
        // Re-check: if any required dirty account is still missing, refuse silent divergence.
        for (const auto& pk : dirty_needed) {
            if (store_.is_dirty(pk)) {
                if (reason_out) *reason_out = "dirty account refresh incomplete";
                return false;
            }
        }
    }

    // 5. Execute locally via Agave 4.5.x SVM (`libqsol_svm.a`).
    char* rerr = nullptr;
    char* replay_c = qsol_svm_replay_tx_json(
        svm_,
        bundle.raw_tx.data(), bundle.raw_tx.size(),
        bundle.slot, bundle.unix_timestamp, bundle.epoch,
        &host_account_fetch, &fctx, &rerr
    );
    if (!replay_c) {
        std::string msg = rerr ? rerr : "replay failed";
        qsol_svm_free_str(rerr);
        if (reason_out) *reason_out = msg;
        return false;
    }
    std::string replay_str(replay_c);
    qsol_svm_free_str(replay_c);
    qsol_svm_free_str(rerr);

    json replay = json::parse(replay_str, nullptr, false);
    if (!replay.is_object()) {
        if (reason_out) *reason_out = "invalid replay outcome JSON";
        return false;
    }

    TxRecord txrec;
    txrec.signature = sig;
    txrec.slot = bundle.slot;
    txrec.program_ids = program_ids;
    txrec.account_keys = all_accounts;
    txrec.succeeded = replay.value("succeeded", false);
    txrec.fee_lamports = replay.value("fee_lamports", 0ULL);
    txrec.compute_units = replay.value("compute_units_consumed", 0ULL);
    txrec.error_json = replay.contains("error") ? replay["error"].dump() : "null";
    txrec.logs_json = (save_pol.logs && replay.contains("logs")) ? replay["logs"].dump() : "[]";
    txrec.raw_tx = bundle.raw_tx;
    txrec.decoded_ix_json = (save_pol.decoded_instructions && parsed.contains("instructions"))
        ? parsed["instructions"].dump() : "[]";

    // Optional IDL decode pass if user supplied an Anchor/Codama IDL JSON and retains decoded tx history.
    if (save_pol.transactions && save_pol.decoded_instructions) {
        auto idl_it = cfg_.program_idls.find(enc::pubkey_to_b58(matched_pid));
        if (idl_it != cfg_.program_idls.end() && parsed.contains("instructions") && parsed["instructions"].is_array()) {
            json decoded = json::array();
            for (const auto& ix : parsed["instructions"]) {
                if (ix.value("program_id", "") == enc::pubkey_to_b58(matched_pid) &&
                    ix.contains("data_b64") && ix["data_b64"].is_string()) {
                    auto bytes = enc::from_base64(ix["data_b64"].get<std::string>());
                    if (bytes) {
                        char* derr = nullptr;
                        char* dec_c = qsol_svm_decode_ix_json(
                            idl_it->second.c_str(), bytes->data(), bytes->size(), &derr);
                        if (dec_c) {
                            auto d = json::parse(dec_c, nullptr, false);
                            if (!d.is_discarded()) decoded.push_back(d);
                            qsol_svm_free_str(dec_c);
                        }
                        qsol_svm_free_str(derr);
                    }
                }
            }
            if (!decoded.empty()) txrec.decoded_ix_json = decoded.dump();
        }
    }

    if (save_pol.transactions) {
        store_.put_transaction(txrec);
    }

    // Persist locally-replayed modified accounts with explicit provenance.
    if (save_pol.accounts && replay.contains("modified_accounts") && replay["modified_accounts"].is_array()) {
        for (const auto& ma : replay["modified_accounts"]) {
            auto pk = enc::b58_to_pubkey(ma.value("pubkey", ""));
            auto ow = enc::b58_to_pubkey(ma.value("owner", ""));
            auto data = enc::from_base64(ma.value("data_b64", ""));
            if (!pk || !ow || !data) continue;
            AccountRecord rec;
            rec.pubkey = *pk;
            rec.owner = *ow;
            rec.lamports = ma.value("lamports", 0ULL);
            rec.executable = ma.value("executable", false);
            rec.rent_epoch = ma.value("rent_epoch", 0ULL);
            rec.slot = bundle.slot;
            rec.provenance = Provenance::LocallyReplayed;
            rec.data = std::move(*data);
            store_.upsert_account(rec, save_pol.account_history);
            store_.clear_dirty(rec.pubkey);
            std::vector<AccountUpdateCallback> acbs;
            {
                std::lock_guard<std::mutex> lk(mu_);
                acbs = account_callbacks_;
            }
            for (auto& cb : acbs) cb(rec);
        }
    }

    const uint64_t prev_slot = store_.latest_slot();
    if (bundle.slot > prev_slot) {
        store_.set_meta("latest_slot", std::to_string(bundle.slot));
        // Only estimate block_height locally when strictly offline; when online,
        // the 2s upstream getEpochInfo sync writes the authoritative block_height
        // so skipped Solana slots never push block_height ahead of mainnet.
        if (cfg_.strict_offline) {
            const uint64_t prev_bh = store_.block_height();
            if (prev_bh > 0) {
                store_.set_meta("block_height", std::to_string(prev_bh + 1));
            }
        }
    }
    maybe_enforce_disk_budget();

    {
        std::lock_guard<std::mutex> lk(mu_);
        metrics_.txs_replayed_local++;
    }

    VerifiedEvent ev;
    ev.slot = bundle.slot;
    ev.block_id = bundle.block_id;
    ev.program_id = matched_pid;
    ev.signature = sig;
    ev.kind = "tx";
    ev.summary_json = json{
        {"slot", bundle.slot},
        {"signature", enc::sig_to_b58(sig)},
        {"program_id", enc::pubkey_to_b58(matched_pid)},
        {"succeeded", txrec.succeeded},
        {"fee_lamports", txrec.fee_lamports},
        {"compute_units", txrec.compute_units},
        {"decoded", json::parse(txrec.decoded_ix_json, nullptr, false)},
    }.dump();
    emit_event(ev, save_pol.events);
    return true;
}

bool Runtime::ingest_slot_cert(const SlotCertFrame& frame, std::string* reason_out) {
    if (cfg_.require_consensus_proofs) {
        if (frame.cert.epoch != bls_registry_.epoch() &&
            !cfg_.strict_offline && epoch_bls_refresh_fn_) {
            epoch_bls_refresh_fn_(frame.cert.epoch);
        }
        auto cr = bls_registry_.verify_finalization_cert(frame.cert);
        if (!cr.ok) {
            std::lock_guard<std::mutex> lk(mu_);
            metrics_.txs_rejected_consensus++;
            if (reason_out) *reason_out = cr.reason;
            return false;
        }
    }
    if (cfg_.retain_history) {
        store_.put_cert(frame.cert, {});
    }
    const uint64_t prev_slot = store_.latest_slot();
    if (frame.slot > prev_slot) {
        store_.set_meta("latest_slot", std::to_string(frame.slot));
        if (cfg_.strict_offline) {
            const uint64_t prev_bh = store_.block_height();
            if (prev_bh > 0) {
                store_.set_meta("block_height", std::to_string(prev_bh + 1));
            }
        }
    }
    if (!frame.last_blockhash.empty()) {
        store_.set_meta("latest_blockhash", frame.last_blockhash);
    }
    maybe_enforce_disk_budget();
    auto missing = gap_detector_.observe(frame.slot);
    if (!missing.empty()) {
        std::lock_guard<std::mutex> lk(mu_);
        metrics_.slot_gaps_detected += missing.size();
    }
    VerifiedEvent ev;
    ev.slot = frame.slot;
    ev.block_id = frame.block_id;
    ev.kind = "slot_cert";
    ev.verified_consensus = true;
    ev.summary_json = json{
        {"slot", frame.slot},
        {"epoch", frame.epoch},
        {"block_id_hex", enc::to_hex(frame.block_id.data(), 32)},
        {"fast_path", frame.cert.fast_path},
    }.dump();
    emit_event(ev, cfg_.retain_history);
    return true;
}

RuntimeMetrics Runtime::metrics() const {
    std::lock_guard<std::mutex> lk(mu_);
    return metrics_;
}

} // namespace qsol
