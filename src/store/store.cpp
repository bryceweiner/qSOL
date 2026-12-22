#include "store/store.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <sys/stat.h>

#include <nlohmann/json.hpp>
#include <sqlite3.h>

#include "core/encoding.hpp"

namespace qsol {

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

constexpr const char* kSplTokenProgram     = "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA";
constexpr const char* kSplToken2022Program = "TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb";

Pubkey decode_fixed_pk(const char* b58) {
    auto p = enc::b58_to_pubkey(b58);
    return p ? *p : Pubkey{};
}

std::vector<uint8_t> read_blob(sqlite3_stmt* stmt, int col) {
    const void* ptr = sqlite3_column_blob(stmt, col);
    int len = sqlite3_column_bytes(stmt, col);
    if (!ptr || len <= 0) return {};
    const auto* u = static_cast<const uint8_t*>(ptr);
    return {u, u + len};
}

Pubkey read_pubkey(sqlite3_stmt* stmt, int col) {
    Pubkey pk{};
    const void* ptr = sqlite3_column_blob(stmt, col);
    int len = sqlite3_column_bytes(stmt, col);
    if (ptr && len == 32) std::memcpy(pk.data(), ptr, 32);
    return pk;
}

Signature64 read_sig(sqlite3_stmt* stmt, int col) {
    Signature64 sig{};
    const void* ptr = sqlite3_column_blob(stmt, col);
    int len = sqlite3_column_bytes(stmt, col);
    if (ptr && len == 64) std::memcpy(sig.data(), ptr, 64);
    return sig;
}

Hash32 read_hash32(sqlite3_stmt* stmt, int col) {
    Hash32 h{};
    const void* ptr = sqlite3_column_blob(stmt, col);
    int len = sqlite3_column_bytes(stmt, col);
    if (ptr && len == 32) std::memcpy(h.data(), ptr, 32);
    return h;
}

uint64_t safe_file_size(const std::string& path) {
    std::error_code ec;
    auto sz = fs::file_size(path, ec);
    return ec ? 0 : static_cast<uint64_t>(sz);
}

std::string col_text(sqlite3_stmt* stmt, int col) {
    const unsigned char* p = sqlite3_column_text(stmt, col);
    int len = sqlite3_column_bytes(stmt, col);
    if (!p || len <= 0) return {};
    return {reinterpret_cast<const char*>(p), static_cast<size_t>(len)};
}

uint64_t parse_u64_meta(const std::string& s) {
    if (s.empty() || s[0] == '-' || s[0] == '+') return 0;
    try {
        size_t pos = 0;
        unsigned long long v = std::stoull(s, &pos);
        return (pos == s.size()) ? static_cast<uint64_t>(v) : 0;
    } catch (...) {
        return 0;
    }
}

void sat_sub(uint64_t& counter, uint64_t delta) {
    counter = (delta >= counter) ? 0 : (counter - delta);
}

bool row_exists_blob(sqlite3* db, const char* sql, const void* data, int len) {
    sqlite3_stmt* stmt = nullptr;
    if (sqlite3_prepare_v2(db, sql, -1, &stmt, nullptr) != SQLITE_OK) return false;
    sqlite3_bind_blob(stmt, 1, data, len, SQLITE_TRANSIENT);
    bool exists = (sqlite3_step(stmt) == SQLITE_ROW);
    sqlite3_finalize(stmt);
    return exists;
}

bool row_exists_slot_pk(sqlite3* db, uint64_t slot, const Pubkey& pk) {
    sqlite3_stmt* stmt = nullptr;
    const char* sql = "SELECT 1 FROM account_history WHERE slot=?1 AND pubkey=?2 LIMIT 1;";
    if (sqlite3_prepare_v2(db, sql, -1, &stmt, nullptr) != SQLITE_OK) return false;
    sqlite3_bind_int64(stmt, 1, static_cast<sqlite3_int64>(slot));
    sqlite3_bind_blob(stmt, 2, pk.data(), 32, SQLITE_TRANSIENT);
    bool exists = (sqlite3_step(stmt) == SQLITE_ROW);
    sqlite3_finalize(stmt);
    return exists;
}

struct ScopedTxn {
    sqlite3* db = nullptr;
    bool active = false;
    explicit ScopedTxn(sqlite3* d) : db(d) {
        if (db && sqlite3_exec(db, "BEGIN IMMEDIATE;", nullptr, nullptr, nullptr) == SQLITE_OK) {
            active = true;
        }
    }
    bool commit() {
        if (!active) return false;
        active = false;
        return sqlite3_exec(db, "COMMIT;", nullptr, nullptr, nullptr) == SQLITE_OK;
    }
    ~ScopedTxn() {
        if (active && db) {
            sqlite3_exec(db, "ROLLBACK;", nullptr, nullptr, nullptr);
        }
    }
};

} // namespace

Pubkey Store::spl_token_program_id() {
    static const Pubkey pk = decode_fixed_pk(kSplTokenProgram);
    return pk;
}

Pubkey Store::spl_token_2022_program_id() {
    static const Pubkey pk = decode_fixed_pk(kSplToken2022Program);
    return pk;
}

std::optional<Pubkey> Store::extract_spl_token_owner(
    const Pubkey& owner_program,
    const std::vector<uint8_t>& data
) {
    if (data.size() < 165) return std::nullopt;
    if (owner_program != spl_token_program_id() && owner_program != spl_token_2022_program_id()) {
        return std::nullopt;
    }
    Pubkey token_owner{};
    std::memcpy(token_owner.data(), data.data() + 32, 32);
    return token_owner;
}

bool check_dedicated_mountpoint(const std::string& path, std::string* err_out) {
    std::error_code ec;
    fs::path p = fs::absolute(fs::path(path), ec);
    if (ec) {
        if (err_out) *err_out = "Invalid storage path: " + path;
        return false;
    }
    while (!p.empty() && !fs::exists(p, ec)) {
        auto parent = p.parent_path();
        if (parent == p) break;
        p = parent;
    }
    struct stat st_root{}, st_target{};
    if (::stat("/", &st_root) != 0) {
        if (err_out) *err_out = "stat('/') failed";
        return false;
    }
    if (::stat(p.c_str(), &st_target) != 0) {
        if (err_out) *err_out = "stat('" + p.string() + "') failed";
        return false;
    }
    if (st_target.st_dev == st_root.st_dev) {
        if (err_out) {
            *err_out = "require_mountpoint=true: '" + path +
                       "' is on the root filesystem (mount external NVMe before starting qsol)";
        }
        return false;
    }
    return true;
}

Store::~Store() {
    close();
}

bool Store::open(const StoreConfig& cfg, std::string* err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    if (db_) return true;

    if (cfg.require_mountpoint && !check_dedicated_mountpoint(cfg.path, err_out)) {
        return false;
    }

    std::error_code ec;
    fs::create_directories(cfg.path, ec);
    if (ec) {
        if (err_out) *err_out = "Failed to create storage directory '" + cfg.path + "': " + ec.message();
        return false;
    }

    cfg_ = cfg;
    db_path_ = (fs::path(cfg.path) / "qsol.sqlite").string();
    if (sqlite3_open_v2(db_path_.c_str(), &db_,
                        SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX,
                        nullptr) != SQLITE_OK) {
        if (err_out) *err_out = db_ ? sqlite3_errmsg(db_) : "sqlite3_open_v2 failed";
        if (db_) { sqlite3_close(db_); db_ = nullptr; }
        return false;
    }

    sqlite3_busy_timeout(db_, 5000);
    if (!init_schema(err_out)) {
        sqlite3_close(db_);
        db_ = nullptr;
        return false;
    }
    load_cached_counters_locked();
    return true;
}

void Store::close() {
    std::lock_guard<std::mutex> lk(mu_);
    if (db_) {
        sqlite3_close(db_);
        db_ = nullptr;
    }
    hot_ring_.clear();
    pruned_rows_total_ = 0;
    live_accounts_ = 0;
    tx_count_ = 0;
    history_rows_ = 0;
    slot_events_ = 0;
    dirty_count_ = 0;
    latest_slot_ = 0;
    block_height_ = 0;
    latest_blockhash_.clear();
}

void Store::load_cached_counters_locked() {
    if (!db_) return;
    auto count_q = [&](const char* sql) -> uint64_t {
        sqlite3_stmt* stmt = nullptr;
        uint64_t v = 0;
        if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) == SQLITE_OK) {
            if (sqlite3_step(stmt) == SQLITE_ROW) v = static_cast<uint64_t>(sqlite3_column_int64(stmt, 0));
            sqlite3_finalize(stmt);
        }
        return v;
    };
    live_accounts_ = count_q("SELECT COUNT(*) FROM accounts_live;");
    tx_count_ = count_q("SELECT COUNT(*) FROM transactions;");
    history_rows_ = count_q("SELECT COUNT(*) FROM account_history;");
    slot_events_ = count_q("SELECT COUNT(*) FROM slot_events;");
    dirty_count_ = count_q("SELECT COUNT(*) FROM dirty_accounts;");

    auto get_m = [&](const char* k) -> std::string {
        sqlite3_stmt* stmt = nullptr;
        std::string v;
        if (sqlite3_prepare_v2(db_, "SELECT value FROM meta WHERE key=?1;", -1, &stmt, nullptr) == SQLITE_OK) {
            sqlite3_bind_text(stmt, 1, k, -1, SQLITE_STATIC);
            if (sqlite3_step(stmt) == SQLITE_ROW) v = col_text(stmt, 0);
            sqlite3_finalize(stmt);
        }
        return v;
    };
    latest_slot_ = parse_u64_meta(get_m("latest_slot"));
    block_height_ = parse_u64_meta(get_m("block_height"));
    latest_blockhash_ = get_m("latest_blockhash");
}

bool Store::exec_sql(const char* sql, std::string* err_out) const {
    char* emsg = nullptr;
    int rc = sqlite3_exec(db_, sql, nullptr, nullptr, &emsg);
    if (rc != SQLITE_OK) {
        if (err_out && emsg) *err_out = emsg;
        sqlite3_free(emsg);
        return false;
    }
    return true;
}

bool Store::init_schema(std::string* err_out) {
    // auto_vacuum=INCREMENTAL must be set before creating tables so pruning returns pages to OS.
    const char* pragmas =
        "PRAGMA auto_vacuum = INCREMENTAL;"
        "PRAGMA page_size = 4096;"
        "PRAGMA journal_mode = WAL;"
        "PRAGMA synchronous = NORMAL;"
        "PRAGMA journal_size_limit = 16777216;"
        "PRAGMA temp_store = MEMORY;"
        "PRAGMA foreign_keys = ON;";
    if (!exec_sql(pragmas, err_out)) return false;

    const char* schema = R"SQL(
CREATE TABLE IF NOT EXISTS accounts_live (
    pubkey      BLOB PRIMARY KEY NOT NULL,
    owner       BLOB NOT NULL,
    lamports    INTEGER NOT NULL,
    executable  INTEGER NOT NULL,
    rent_epoch  INTEGER NOT NULL,
    slot        INTEGER NOT NULL,
    provenance  INTEGER NOT NULL,
    token_owner BLOB,
    data        BLOB NOT NULL,
    byte_size   INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_accounts_owner ON accounts_live(owner);
CREATE INDEX IF NOT EXISTS idx_accounts_token_owner ON accounts_live(token_owner) WHERE token_owner IS NOT NULL;

CREATE TABLE IF NOT EXISTS account_history (
    slot        INTEGER NOT NULL,
    pubkey      BLOB NOT NULL,
    owner       BLOB NOT NULL,
    lamports    INTEGER NOT NULL,
    provenance  INTEGER NOT NULL,
    data        BLOB NOT NULL,
    byte_size   INTEGER NOT NULL,
    PRIMARY KEY (slot, pubkey)
);
CREATE INDEX IF NOT EXISTS idx_hist_slot ON account_history(slot);

CREATE TABLE IF NOT EXISTS transactions (
    signature       BLOB PRIMARY KEY NOT NULL,
    slot            INTEGER NOT NULL,
    program_ids     TEXT NOT NULL,
    succeeded       INTEGER NOT NULL,
    fee_lamports    INTEGER NOT NULL,
    compute_units   INTEGER NOT NULL,
    error_json      TEXT NOT NULL,
    logs_json       TEXT NOT NULL,
    raw_tx          BLOB NOT NULL,
    decoded_ix_json TEXT NOT NULL,
    byte_size       INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_tx_slot ON transactions(slot);

CREATE TABLE IF NOT EXISTS tx_accounts (
    account   BLOB NOT NULL,
    slot      INTEGER NOT NULL,
    signature BLOB NOT NULL,
    PRIMARY KEY (account, slot, signature)
);
CREATE INDEX IF NOT EXISTS idx_tx_accounts_slot ON tx_accounts(slot);

CREATE TABLE IF NOT EXISTS slot_events (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    slot         INTEGER NOT NULL,
    block_id     BLOB NOT NULL,
    program_id   BLOB NOT NULL,
    signature    BLOB NOT NULL,
    kind         TEXT NOT NULL,
    summary_json TEXT NOT NULL,
    byte_size    INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_slot ON slot_events(slot);

CREATE TABLE IF NOT EXISTS certs (
    slot      INTEGER PRIMARY KEY NOT NULL,
    block_id  BLOB NOT NULL,
    epoch     INTEGER NOT NULL,
    fast_path INTEGER NOT NULL,
    raw_cert  BLOB NOT NULL,
    byte_size INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS dirty_accounts (
    pubkey     BLOB PRIMARY KEY NOT NULL,
    dirty_slot INTEGER NOT NULL,
    dirty_sig  BLOB NOT NULL
);

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY NOT NULL,
    value TEXT NOT NULL
);
)SQL";
    return exec_sql(schema, err_out);
}

bool Store::upsert_account(const AccountRecord& acct, bool record_history) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!db_) return false;

    uint64_t byte_size = 32 + 32 + 32 + acct.data.size() + 64;

    if (acct.lamports == 0) {
        sqlite3_stmt* dstmt = nullptr;
        if (sqlite3_prepare_v2(db_, "DELETE FROM accounts_live WHERE pubkey=?1;", -1, &dstmt, nullptr) != SQLITE_OK) {
            return false;
        }
        sqlite3_bind_blob(dstmt, 1, acct.pubkey.data(), 32, SQLITE_TRANSIENT);
        bool ok = (sqlite3_step(dstmt) == SQLITE_DONE);
        if (ok) {
            int ch = sqlite3_changes(db_);
            if (ch > 0) sat_sub(live_accounts_, static_cast<uint64_t>(ch));
        }
        sqlite3_finalize(dstmt);

        if (ok && record_history) {
            bool hexists = row_exists_slot_pk(db_, acct.slot, acct.pubkey);
            sqlite3_stmt* hstmt = nullptr;
            const char* hsql =
                "INSERT OR REPLACE INTO account_history(slot, pubkey, owner, lamports, provenance, data, byte_size) "
                "VALUES(?1,?2,?3,0,?4,?5,?6);";
            if (sqlite3_prepare_v2(db_, hsql, -1, &hstmt, nullptr) == SQLITE_OK) {
                sqlite3_bind_int64(hstmt, 1, static_cast<sqlite3_int64>(acct.slot));
                sqlite3_bind_blob(hstmt, 2, acct.pubkey.data(), 32, SQLITE_TRANSIENT);
                sqlite3_bind_blob(hstmt, 3, acct.owner.data(), 32, SQLITE_TRANSIENT);
                sqlite3_bind_int(hstmt, 4, static_cast<int>(acct.provenance));
                sqlite3_bind_blob(hstmt, 5, "", 0, SQLITE_TRANSIENT);
                sqlite3_bind_int64(hstmt, 6, static_cast<sqlite3_int64>(byte_size));
                if (sqlite3_step(hstmt) == SQLITE_DONE && !hexists) history_rows_++;
                sqlite3_finalize(hstmt);
            }
        }
        return ok;
    }

    auto token_owner = acct.token_owner.has_value()
        ? acct.token_owner
        : extract_spl_token_owner(acct.owner, acct.data);

    bool existed = row_exists_blob(db_, "SELECT 1 FROM accounts_live WHERE pubkey=?1 LIMIT 1;", acct.pubkey.data(), 32);

    sqlite3_stmt* stmt = nullptr;
    const char* sql =
        "INSERT INTO accounts_live(pubkey, owner, lamports, executable, rent_epoch, slot, provenance, token_owner, data, byte_size) "
        "VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10) "
        "ON CONFLICT(pubkey) DO UPDATE SET "
        "owner=excluded.owner, lamports=excluded.lamports, executable=excluded.executable, "
        "rent_epoch=excluded.rent_epoch, slot=excluded.slot, provenance=excluded.provenance, "
        "token_owner=excluded.token_owner, data=excluded.data, byte_size=excluded.byte_size;";
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) return false;

    sqlite3_bind_blob(stmt, 1, acct.pubkey.data(), 32, SQLITE_TRANSIENT);
    sqlite3_bind_blob(stmt, 2, acct.owner.data(), 32, SQLITE_TRANSIENT);
    sqlite3_bind_int64(stmt, 3, static_cast<sqlite3_int64>(acct.lamports));
    sqlite3_bind_int(stmt, 4, acct.executable ? 1 : 0);
    sqlite3_bind_int64(stmt, 5, static_cast<sqlite3_int64>(acct.rent_epoch));
    sqlite3_bind_int64(stmt, 6, static_cast<sqlite3_int64>(acct.slot));
    sqlite3_bind_int(stmt, 7, static_cast<int>(acct.provenance));
    if (token_owner) sqlite3_bind_blob(stmt, 8, token_owner->data(), 32, SQLITE_TRANSIENT);
    else sqlite3_bind_null(stmt, 8);
    sqlite3_bind_blob(stmt, 9, acct.data.empty() ? "" : reinterpret_cast<const char*>(acct.data.data()),
                      static_cast<int>(acct.data.size()), SQLITE_TRANSIENT);
    sqlite3_bind_int64(stmt, 10, static_cast<sqlite3_int64>(byte_size));

    bool ok = (sqlite3_step(stmt) == SQLITE_DONE);
    sqlite3_finalize(stmt);
    if (ok && !existed) live_accounts_++;

    if (ok && record_history) {
        bool hexists = row_exists_slot_pk(db_, acct.slot, acct.pubkey);
        sqlite3_stmt* hstmt = nullptr;
        const char* hsql =
            "INSERT OR REPLACE INTO account_history(slot, pubkey, owner, lamports, provenance, data, byte_size) "
            "VALUES(?1,?2,?3,?4,?5,?6,?7);";
        if (sqlite3_prepare_v2(db_, hsql, -1, &hstmt, nullptr) == SQLITE_OK) {
            sqlite3_bind_int64(hstmt, 1, static_cast<sqlite3_int64>(acct.slot));
            sqlite3_bind_blob(hstmt, 2, acct.pubkey.data(), 32, SQLITE_TRANSIENT);
            sqlite3_bind_blob(hstmt, 3, acct.owner.data(), 32, SQLITE_TRANSIENT);
            sqlite3_bind_int64(hstmt, 4, static_cast<sqlite3_int64>(acct.lamports));
            sqlite3_bind_int(hstmt, 5, static_cast<int>(acct.provenance));
            sqlite3_bind_blob(hstmt, 6, acct.data.empty() ? "" : reinterpret_cast<const char*>(acct.data.data()),
                              static_cast<int>(acct.data.size()), SQLITE_TRANSIENT);
            sqlite3_bind_int64(hstmt, 7, static_cast<sqlite3_int64>(byte_size));
            if (sqlite3_step(hstmt) == SQLITE_DONE && !hexists) history_rows_++;
            sqlite3_finalize(hstmt);
        }
    }
    return ok;
}

bool Store::delete_account(const Pubkey& pubkey) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!db_) return false;
    sqlite3_stmt* stmt = nullptr;
    if (sqlite3_prepare_v2(db_, "DELETE FROM accounts_live WHERE pubkey=?1;", -1, &stmt, nullptr) != SQLITE_OK) {
        return false;
    }
    sqlite3_bind_blob(stmt, 1, pubkey.data(), 32, SQLITE_TRANSIENT);
    bool ok = (sqlite3_step(stmt) == SQLITE_DONE);
    if (ok) {
        int ch = sqlite3_changes(db_);
        if (ch > 0) sat_sub(live_accounts_, static_cast<uint64_t>(ch));
    }
    sqlite3_finalize(stmt);

    sqlite3_stmt* dstmt = nullptr;
    if (sqlite3_prepare_v2(db_, "DELETE FROM dirty_accounts WHERE pubkey=?1;", -1, &dstmt, nullptr) == SQLITE_OK) {
        sqlite3_bind_blob(dstmt, 1, pubkey.data(), 32, SQLITE_TRANSIENT);
        if (sqlite3_step(dstmt) == SQLITE_DONE) {
            int ch = sqlite3_changes(db_);
            if (ch > 0) sat_sub(dirty_count_, static_cast<uint64_t>(ch));
        }
        sqlite3_finalize(dstmt);
    }
    return ok;
}

size_t Store::delete_stale_token_accounts(
    const Pubkey& owner,
    const Pubkey& program_id,
    const std::vector<Pubkey>& keep_pubkeys
) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!db_) return 0;
    std::vector<Pubkey> existing;
    sqlite3_stmt* stmt = nullptr;
    const char* sql =
        "SELECT pubkey FROM accounts_live WHERE token_owner=?1 AND owner=?2;";
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) return 0;
    sqlite3_bind_blob(stmt, 1, owner.data(), 32, SQLITE_TRANSIENT);
    sqlite3_bind_blob(stmt, 2, program_id.data(), 32, SQLITE_TRANSIENT);
    while (sqlite3_step(stmt) == SQLITE_ROW) {
        existing.push_back(read_pubkey(stmt, 0));
    }
    sqlite3_finalize(stmt);

    size_t deleted = 0;
    ScopedTxn txn(db_);
    for (const auto& pk : existing) {
        bool keep = false;
        for (const auto& k : keep_pubkeys) {
            if (k == pk) { keep = true; break; }
        }
        if (keep) continue;
        sqlite3_stmt* del = nullptr;
        if (sqlite3_prepare_v2(db_, "DELETE FROM accounts_live WHERE pubkey=?1;", -1, &del, nullptr) == SQLITE_OK) {
            sqlite3_bind_blob(del, 1, pk.data(), 32, SQLITE_TRANSIENT);
            if (sqlite3_step(del) == SQLITE_DONE) {
                int ch = sqlite3_changes(db_);
                if (ch > 0) {
                    sat_sub(live_accounts_, static_cast<uint64_t>(ch));
                    deleted += static_cast<size_t>(ch);
                }
            }
            sqlite3_finalize(del);
        }
        sqlite3_stmt* dd = nullptr;
        if (sqlite3_prepare_v2(db_, "DELETE FROM dirty_accounts WHERE pubkey=?1;", -1, &dd, nullptr) == SQLITE_OK) {
            sqlite3_bind_blob(dd, 1, pk.data(), 32, SQLITE_TRANSIENT);
            if (sqlite3_step(dd) == SQLITE_DONE) {
                int ch = sqlite3_changes(db_);
                if (ch > 0) sat_sub(dirty_count_, static_cast<uint64_t>(ch));
            }
            sqlite3_finalize(dd);
        }
    }
    txn.commit();
    return deleted;
}

size_t Store::delete_stale_token_accounts_by_mint(
    const Pubkey& owner,
    const Pubkey& mint,
    const std::vector<Pubkey>& keep_pubkeys
) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!db_) return 0;
    std::vector<Pubkey> existing;
    sqlite3_stmt* stmt = nullptr;
    const char* sql =
        "SELECT pubkey, data FROM accounts_live WHERE token_owner=?1;";
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) return 0;
    sqlite3_bind_blob(stmt, 1, owner.data(), 32, SQLITE_TRANSIENT);
    while (sqlite3_step(stmt) == SQLITE_ROW) {
        auto data = read_blob(stmt, 1);
        if (data.size() >= 32 && std::memcmp(data.data(), mint.data(), 32) == 0) {
            existing.push_back(read_pubkey(stmt, 0));
        }
    }
    sqlite3_finalize(stmt);

    size_t deleted = 0;
    ScopedTxn txn(db_);
    for (const auto& pk : existing) {
        bool keep = false;
        for (const auto& k : keep_pubkeys) {
            if (k == pk) { keep = true; break; }
        }
        if (keep) continue;
        sqlite3_stmt* del = nullptr;
        if (sqlite3_prepare_v2(db_, "DELETE FROM accounts_live WHERE pubkey=?1;", -1, &del, nullptr) == SQLITE_OK) {
            sqlite3_bind_blob(del, 1, pk.data(), 32, SQLITE_TRANSIENT);
            if (sqlite3_step(del) == SQLITE_DONE) {
                int ch = sqlite3_changes(db_);
                if (ch > 0) {
                    sat_sub(live_accounts_, static_cast<uint64_t>(ch));
                    deleted += static_cast<size_t>(ch);
                }
            }
            sqlite3_finalize(del);
        }
        sqlite3_stmt* dd = nullptr;
        if (sqlite3_prepare_v2(db_, "DELETE FROM dirty_accounts WHERE pubkey=?1;", -1, &dd, nullptr) == SQLITE_OK) {
            sqlite3_bind_blob(dd, 1, pk.data(), 32, SQLITE_TRANSIENT);
            if (sqlite3_step(dd) == SQLITE_DONE) {
                int ch = sqlite3_changes(db_);
                if (ch > 0) sat_sub(dirty_count_, static_cast<uint64_t>(ch));
            }
            sqlite3_finalize(dd);
        }
    }
    txn.commit();
    return deleted;
}

std::optional<AccountRecord> Store::get_account(const Pubkey& pubkey) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!db_) return std::nullopt;
    sqlite3_stmt* stmt = nullptr;
    const char* sql =
        "SELECT pubkey, owner, lamports, executable, rent_epoch, slot, provenance, token_owner, data "
        "FROM accounts_live WHERE pubkey=?1 AND lamports > 0;";
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) return std::nullopt;
    sqlite3_bind_blob(stmt, 1, pubkey.data(), 32, SQLITE_TRANSIENT);
    std::optional<AccountRecord> out;
    if (sqlite3_step(stmt) == SQLITE_ROW) {
        AccountRecord r;
        r.pubkey = read_pubkey(stmt, 0);
        r.owner = read_pubkey(stmt, 1);
        r.lamports = static_cast<uint64_t>(sqlite3_column_int64(stmt, 2));
        r.executable = sqlite3_column_int(stmt, 3) != 0;
        r.rent_epoch = static_cast<uint64_t>(sqlite3_column_int64(stmt, 4));
        r.slot = static_cast<uint64_t>(sqlite3_column_int64(stmt, 5));
        r.provenance = static_cast<Provenance>(sqlite3_column_int(stmt, 6));
        if (sqlite3_column_type(stmt, 7) != SQLITE_NULL) r.token_owner = read_pubkey(stmt, 7);
        r.data = read_blob(stmt, 8);
        out = std::move(r);
    }
    sqlite3_finalize(stmt);
    return out;
}

std::vector<AccountRecord> Store::get_accounts(const std::vector<Pubkey>& pubkeys) const {
    std::vector<AccountRecord> out;
    out.reserve(pubkeys.size());
    for (const auto& pk : pubkeys) {
        auto r = get_account(pk);
        if (r) out.push_back(std::move(*r));
    }
    return out;
}

std::vector<AccountRecord> Store::get_program_accounts(const Pubkey& program_id, size_t limit) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<AccountRecord> out;
    if (!db_) return out;
    sqlite3_stmt* stmt = nullptr;
    const char* sql =
        "SELECT pubkey, owner, lamports, executable, rent_epoch, slot, provenance, token_owner, data "
        "FROM accounts_live WHERE owner=?1 AND lamports > 0 LIMIT ?2;";
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) return out;
    sqlite3_bind_blob(stmt, 1, program_id.data(), 32, SQLITE_TRANSIENT);
    sqlite3_bind_int64(stmt, 2, static_cast<sqlite3_int64>(limit));
    while (sqlite3_step(stmt) == SQLITE_ROW) {
        AccountRecord r;
        r.pubkey = read_pubkey(stmt, 0);
        r.owner = read_pubkey(stmt, 1);
        r.lamports = static_cast<uint64_t>(sqlite3_column_int64(stmt, 2));
        r.executable = sqlite3_column_int(stmt, 3) != 0;
        r.rent_epoch = static_cast<uint64_t>(sqlite3_column_int64(stmt, 4));
        r.slot = static_cast<uint64_t>(sqlite3_column_int64(stmt, 5));
        r.provenance = static_cast<Provenance>(sqlite3_column_int(stmt, 6));
        if (sqlite3_column_type(stmt, 7) != SQLITE_NULL) r.token_owner = read_pubkey(stmt, 7);
        r.data = read_blob(stmt, 8);
        out.push_back(std::move(r));
    }
    sqlite3_finalize(stmt);
    return out;
}

std::vector<AccountRecord> Store::get_token_accounts_by_owner(
    const Pubkey& owner,
    const std::optional<Pubkey>& mint,
    const std::optional<Pubkey>& program_id
) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<AccountRecord> out;
    if (!db_) return out;
    sqlite3_stmt* stmt = nullptr;
    const char* sql =
        "SELECT pubkey, owner, lamports, executable, rent_epoch, slot, provenance, token_owner, data "
        "FROM accounts_live WHERE token_owner=?1 AND lamports > 0;";
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) return out;
    sqlite3_bind_blob(stmt, 1, owner.data(), 32, SQLITE_TRANSIENT);
    while (sqlite3_step(stmt) == SQLITE_ROW) {
        AccountRecord r;
        r.pubkey = read_pubkey(stmt, 0);
        r.owner = read_pubkey(stmt, 1);
        r.lamports = static_cast<uint64_t>(sqlite3_column_int64(stmt, 2));
        r.executable = sqlite3_column_int(stmt, 3) != 0;
        r.rent_epoch = static_cast<uint64_t>(sqlite3_column_int64(stmt, 4));
        r.slot = static_cast<uint64_t>(sqlite3_column_int64(stmt, 5));
        r.provenance = static_cast<Provenance>(sqlite3_column_int(stmt, 6));
        if (sqlite3_column_type(stmt, 7) != SQLITE_NULL) r.token_owner = read_pubkey(stmt, 7);
        r.data = read_blob(stmt, 8);
        if (program_id && r.owner != *program_id) continue;
        if (mint) {
            if (r.data.size() < 32) continue;
            if (std::memcmp(r.data.data(), mint->data(), 32) != 0) continue;
        }
        out.push_back(std::move(r));
    }
    sqlite3_finalize(stmt);
    return out;
}

bool Store::put_transaction(const TxRecord& tx) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!db_) return false;

    json pids = json::array();
    for (const auto& p : tx.program_ids) pids.push_back(enc::pubkey_to_b58(p));
    std::string pids_str = pids.dump();

    uint64_t byte_size = 64 + pids_str.size() + tx.error_json.size() + tx.logs_json.size() +
                         tx.raw_tx.size() + tx.decoded_ix_json.size() + 64;

    ScopedTxn txn(db_);
    bool existed = row_exists_blob(db_, "SELECT 1 FROM transactions WHERE signature=?1 LIMIT 1;", tx.signature.data(), 64);

    sqlite3_stmt* stmt = nullptr;
    const char* sql =
        "INSERT OR REPLACE INTO transactions("
        "signature, slot, program_ids, succeeded, fee_lamports, compute_units, "
        "error_json, logs_json, raw_tx, decoded_ix_json, byte_size) "
        "VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11);";
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) return false;
    sqlite3_bind_blob(stmt, 1, tx.signature.data(), 64, SQLITE_TRANSIENT);
    sqlite3_bind_int64(stmt, 2, static_cast<sqlite3_int64>(tx.slot));
    sqlite3_bind_text(stmt, 3, pids_str.c_str(), static_cast<int>(pids_str.size()), SQLITE_TRANSIENT);
    sqlite3_bind_int(stmt, 4, tx.succeeded ? 1 : 0);
    sqlite3_bind_int64(stmt, 5, static_cast<sqlite3_int64>(tx.fee_lamports));
    sqlite3_bind_int64(stmt, 6, static_cast<sqlite3_int64>(tx.compute_units));
    sqlite3_bind_text(stmt, 7, tx.error_json.c_str(), static_cast<int>(tx.error_json.size()), SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 8, tx.logs_json.c_str(), static_cast<int>(tx.logs_json.size()), SQLITE_TRANSIENT);
    sqlite3_bind_blob(stmt, 9, tx.raw_tx.empty() ? "" : reinterpret_cast<const char*>(tx.raw_tx.data()),
                      static_cast<int>(tx.raw_tx.size()), SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 10, tx.decoded_ix_json.c_str(), static_cast<int>(tx.decoded_ix_json.size()), SQLITE_TRANSIENT);
    sqlite3_bind_int64(stmt, 11, static_cast<sqlite3_int64>(byte_size));
    bool ok = (sqlite3_step(stmt) == SQLITE_DONE);
    sqlite3_finalize(stmt);

    if (ok && !tx.account_keys.empty()) {
        sqlite3_stmt* istmt = nullptr;
        const char* isql = "INSERT OR IGNORE INTO tx_accounts(account, slot, signature) VALUES(?1,?2,?3);";
        if (sqlite3_prepare_v2(db_, isql, -1, &istmt, nullptr) == SQLITE_OK) {
            for (const auto& ak : tx.account_keys) {
                sqlite3_reset(istmt);
                sqlite3_bind_blob(istmt, 1, ak.data(), 32, SQLITE_TRANSIENT);
                sqlite3_bind_int64(istmt, 2, static_cast<sqlite3_int64>(tx.slot));
                sqlite3_bind_blob(istmt, 3, tx.signature.data(), 64, SQLITE_TRANSIENT);
                sqlite3_step(istmt);
            }
            sqlite3_finalize(istmt);
        }
    }
    if (ok) {
        if (txn.active && !txn.commit()) return false;
        if (!existed) tx_count_++;
    }
    return ok;
}

std::optional<TxRecord> Store::get_transaction(const Signature64& sig) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!db_) return std::nullopt;
    sqlite3_stmt* stmt = nullptr;
    const char* sql =
        "SELECT signature, slot, program_ids, succeeded, fee_lamports, compute_units, "
        "error_json, logs_json, raw_tx, decoded_ix_json "
        "FROM transactions WHERE signature=?1;";
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) return std::nullopt;
    sqlite3_bind_blob(stmt, 1, sig.data(), 64, SQLITE_TRANSIENT);
    std::optional<TxRecord> out;
    if (sqlite3_step(stmt) == SQLITE_ROW) {
        TxRecord tx;
        tx.signature = read_sig(stmt, 0);
        tx.slot = static_cast<uint64_t>(sqlite3_column_int64(stmt, 1));
        auto pids = json::parse(col_text(stmt, 2), nullptr, false);
        if (pids.is_array()) {
            for (const auto& item : pids) {
                if (item.is_string()) {
                    auto pk = enc::b58_to_pubkey(item.get<std::string>());
                    if (pk) tx.program_ids.push_back(*pk);
                }
            }
        }
        tx.succeeded = sqlite3_column_int(stmt, 3) != 0;
        tx.fee_lamports = static_cast<uint64_t>(sqlite3_column_int64(stmt, 4));
        tx.compute_units = static_cast<uint64_t>(sqlite3_column_int64(stmt, 5));
        tx.error_json = col_text(stmt, 6);
        tx.logs_json = col_text(stmt, 7);
        tx.raw_tx = read_blob(stmt, 8);
        tx.decoded_ix_json = col_text(stmt, 9);
        out = std::move(tx);
    }
    sqlite3_finalize(stmt);
    return out;
}

std::vector<TxRecord> Store::get_signatures_for_address(const Pubkey& addr, size_t limit) const {
    std::vector<Signature64> sigs;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!db_) return {};
        sqlite3_stmt* stmt = nullptr;
        const char* sql =
            "SELECT signature FROM tx_accounts WHERE account=?1 ORDER BY slot DESC LIMIT ?2;";
        if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) return {};
        sqlite3_bind_blob(stmt, 1, addr.data(), 32, SQLITE_TRANSIENT);
        sqlite3_bind_int64(stmt, 2, static_cast<sqlite3_int64>(limit));
        while (sqlite3_step(stmt) == SQLITE_ROW) {
            sigs.push_back(read_sig(stmt, 0));
        }
        sqlite3_finalize(stmt);
    }
    std::vector<TxRecord> out;
    out.reserve(sigs.size());
    for (const auto& s : sigs) {
        auto tx = get_transaction(s);
        if (tx) out.push_back(std::move(*tx));
    }
    return out;
}

bool Store::put_cert(const BlockFinalizationCert& cert, const std::vector<uint8_t>& raw_cert) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!db_) return false;
    uint64_t byte_size = 32 + raw_cert.size() + 32;
    sqlite3_stmt* stmt = nullptr;
    const char* sql =
        "INSERT OR REPLACE INTO certs(slot, block_id, epoch, fast_path, raw_cert, byte_size) "
        "VALUES(?1,?2,?3,?4,?5,?6);";
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) return false;
    sqlite3_bind_int64(stmt, 1, static_cast<sqlite3_int64>(cert.slot));
    sqlite3_bind_blob(stmt, 2, cert.block_id.data(), 32, SQLITE_TRANSIENT);
    sqlite3_bind_int64(stmt, 3, static_cast<sqlite3_int64>(cert.epoch));
    sqlite3_bind_int(stmt, 4, cert.fast_path ? 1 : 0);
    sqlite3_bind_blob(stmt, 5, raw_cert.empty() ? "" : reinterpret_cast<const char*>(raw_cert.data()),
                      static_cast<int>(raw_cert.size()), SQLITE_TRANSIENT);
    sqlite3_bind_int64(stmt, 6, static_cast<sqlite3_int64>(byte_size));
    bool ok = (sqlite3_step(stmt) == SQLITE_DONE);
    sqlite3_finalize(stmt);
    return ok;
}

bool Store::append_event(const VerifiedEvent& ev, bool persist_to_db) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!db_) return false;
    hot_ring_.push_back(ev);
    while (hot_ring_.size() > cfg_.hot_ring_slots) {
        hot_ring_.pop_front();
    }
    if (!persist_to_db) return true;
    uint64_t byte_size = 32 + 32 + 64 + ev.kind.size() + ev.summary_json.size() + 32;
    sqlite3_stmt* stmt = nullptr;
    const char* sql =
        "INSERT INTO slot_events(slot, block_id, program_id, signature, kind, summary_json, byte_size) "
        "VALUES(?1,?2,?3,?4,?5,?6,?7);";
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) return false;
    sqlite3_bind_int64(stmt, 1, static_cast<sqlite3_int64>(ev.slot));
    sqlite3_bind_blob(stmt, 2, ev.block_id.data(), 32, SQLITE_TRANSIENT);
    sqlite3_bind_blob(stmt, 3, ev.program_id.data(), 32, SQLITE_TRANSIENT);
    sqlite3_bind_blob(stmt, 4, ev.signature.data(), 64, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 5, ev.kind.c_str(), static_cast<int>(ev.kind.size()), SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 6, ev.summary_json.c_str(), static_cast<int>(ev.summary_json.size()), SQLITE_TRANSIENT);
    sqlite3_bind_int64(stmt, 7, static_cast<sqlite3_int64>(byte_size));
    bool ok = (sqlite3_step(stmt) == SQLITE_DONE);
    sqlite3_finalize(stmt);
    if (ok) slot_events_++;
    return ok;
}

std::vector<VerifiedEvent> Store::events_from_slot(uint64_t from_slot, size_t limit) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<VerifiedEvent> out;
    if (!hot_ring_.empty() && hot_ring_.front().slot <= from_slot) {
        for (const auto& ev : hot_ring_) {
            if (ev.slot >= from_slot) {
                out.push_back(ev);
                if (out.size() >= limit) break;
            }
        }
        return out;
    }
    if (!db_) return out;
    sqlite3_stmt* stmt = nullptr;
    const char* sql =
        "SELECT slot, block_id, program_id, signature, kind, summary_json "
        "FROM slot_events WHERE slot >= ?1 ORDER BY id ASC LIMIT ?2;";
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) return out;
    sqlite3_bind_int64(stmt, 1, static_cast<sqlite3_int64>(from_slot));
    sqlite3_bind_int64(stmt, 2, static_cast<sqlite3_int64>(limit));
    while (sqlite3_step(stmt) == SQLITE_ROW) {
        VerifiedEvent ev;
        ev.slot = static_cast<uint64_t>(sqlite3_column_int64(stmt, 0));
        ev.block_id = read_hash32(stmt, 1);
        ev.program_id = read_pubkey(stmt, 2);
        ev.signature = read_sig(stmt, 3);
        ev.kind = col_text(stmt, 4);
        ev.summary_json = col_text(stmt, 5);
        ev.verified_consensus = true;
        out.push_back(std::move(ev));
    }
    sqlite3_finalize(stmt);
    return out;
}

bool Store::mark_dirty(const Pubkey& pubkey, uint64_t slot, const Signature64& sig) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!db_) return false;
    bool existed = row_exists_blob(db_, "SELECT 1 FROM dirty_accounts WHERE pubkey=?1 LIMIT 1;", pubkey.data(), 32);
    sqlite3_stmt* stmt = nullptr;
    const char* sql =
        "INSERT INTO dirty_accounts(pubkey, dirty_slot, dirty_sig) VALUES(?1,?2,?3) "
        "ON CONFLICT(pubkey) DO UPDATE SET dirty_slot=MAX(dirty_slot, excluded.dirty_slot), dirty_sig=excluded.dirty_sig;";
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) return false;
    sqlite3_bind_blob(stmt, 1, pubkey.data(), 32, SQLITE_TRANSIENT);
    sqlite3_bind_int64(stmt, 2, static_cast<sqlite3_int64>(slot));
    sqlite3_bind_blob(stmt, 3, sig.data(), 64, SQLITE_TRANSIENT);
    bool ok = (sqlite3_step(stmt) == SQLITE_DONE);
    sqlite3_finalize(stmt);
    if (ok && !existed) dirty_count_++;
    return ok;
}

bool Store::clear_dirty(const Pubkey& pubkey) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!db_) return false;
    sqlite3_stmt* stmt = nullptr;
    if (sqlite3_prepare_v2(db_, "DELETE FROM dirty_accounts WHERE pubkey=?1;", -1, &stmt, nullptr) != SQLITE_OK) return false;
    sqlite3_bind_blob(stmt, 1, pubkey.data(), 32, SQLITE_TRANSIENT);
    bool ok = (sqlite3_step(stmt) == SQLITE_DONE);
    if (ok) {
        int ch = sqlite3_changes(db_);
        if (ch > 0) sat_sub(dirty_count_, static_cast<uint64_t>(ch));
    }
    sqlite3_finalize(stmt);
    return ok;
}

bool Store::is_dirty(const Pubkey& pubkey) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!db_) return false;
    sqlite3_stmt* stmt = nullptr;
    if (sqlite3_prepare_v2(db_, "SELECT 1 FROM dirty_accounts WHERE pubkey=?1 LIMIT 1;", -1, &stmt, nullptr) != SQLITE_OK) return false;
    sqlite3_bind_blob(stmt, 1, pubkey.data(), 32, SQLITE_TRANSIENT);
    bool dirty = (sqlite3_step(stmt) == SQLITE_ROW);
    sqlite3_finalize(stmt);
    return dirty;
}

std::vector<StoredDirtyEntry> Store::list_dirty(size_t limit) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<StoredDirtyEntry> out;
    if (!db_) return out;
    sqlite3_stmt* stmt = nullptr;
    if (sqlite3_prepare_v2(db_, "SELECT pubkey, dirty_slot, dirty_sig FROM dirty_accounts ORDER BY dirty_slot ASC LIMIT ?1;", -1, &stmt, nullptr) != SQLITE_OK) return out;
    sqlite3_bind_int64(stmt, 1, static_cast<sqlite3_int64>(limit));
    while (sqlite3_step(stmt) == SQLITE_ROW) {
        StoredDirtyEntry e;
        e.pubkey = read_pubkey(stmt, 0);
        e.dirty_slot = static_cast<uint64_t>(sqlite3_column_int64(stmt, 1));
        e.dirty_sig = read_sig(stmt, 2);
        out.push_back(e);
    }
    sqlite3_finalize(stmt);
    return out;
}

bool Store::set_meta(const std::string& key, const std::string& value) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!db_) return false;
    sqlite3_stmt* stmt = nullptr;
    if (sqlite3_prepare_v2(db_, "INSERT INTO meta(key, value) VALUES(?1,?2) ON CONFLICT(key) DO UPDATE SET value=excluded.value;", -1, &stmt, nullptr) != SQLITE_OK) return false;
    sqlite3_bind_text(stmt, 1, key.c_str(), static_cast<int>(key.size()), SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 2, value.c_str(), static_cast<int>(value.size()), SQLITE_TRANSIENT);
    bool ok = (sqlite3_step(stmt) == SQLITE_DONE);
    sqlite3_finalize(stmt);
    if (ok) {
        if (key == "latest_slot") latest_slot_ = parse_u64_meta(value);
        else if (key == "block_height") block_height_ = parse_u64_meta(value);
        else if (key == "latest_blockhash") latest_blockhash_ = value;
    }
    return ok;
}

std::optional<std::string> Store::get_meta(const std::string& key) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!db_) return std::nullopt;
    sqlite3_stmt* stmt = nullptr;
    if (sqlite3_prepare_v2(db_, "SELECT value FROM meta WHERE key=?1;", -1, &stmt, nullptr) != SQLITE_OK) return std::nullopt;
    sqlite3_bind_text(stmt, 1, key.c_str(), static_cast<int>(key.size()), SQLITE_TRANSIENT);
    std::optional<std::string> out;
    if (sqlite3_step(stmt) == SQLITE_ROW) out = col_text(stmt, 0);
    sqlite3_finalize(stmt);
    return out;
}

uint64_t Store::current_disk_bytes() const {
    if (db_path_.empty()) return 0;
    return safe_file_size(db_path_) + safe_file_size(db_path_ + "-wal") + safe_file_size(db_path_ + "-shm");
}

uint64_t Store::prune_oldest_batch(uint64_t batch_size) {
    uint64_t total = 0;
    ScopedTxn txn(db_);
    auto del = [&](const char* sql, uint64_t* counter) {
        sqlite3_stmt* stmt = nullptr;
        if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) == SQLITE_OK) {
            sqlite3_bind_int64(stmt, 1, static_cast<sqlite3_int64>(batch_size));
            if (sqlite3_step(stmt) == SQLITE_DONE) {
                int ch = sqlite3_changes(db_);
                if (ch > 0) {
                    uint64_t u = static_cast<uint64_t>(ch);
                    total += u;
                    if (counter) sat_sub(*counter, u);
                }
            }
            sqlite3_finalize(stmt);
        }
    };
    if (history_rows_ > 0) {
        del("DELETE FROM account_history WHERE rowid IN (SELECT rowid FROM account_history ORDER BY slot ASC LIMIT ?1);", &history_rows_);
    }
    if (slot_events_ > 0) {
        del("DELETE FROM slot_events WHERE id IN (SELECT id FROM slot_events ORDER BY slot ASC, id ASC LIMIT ?1);", &slot_events_);
    }
    del("DELETE FROM tx_accounts WHERE rowid IN (SELECT rowid FROM tx_accounts ORDER BY slot ASC LIMIT ?1);", nullptr);
    if (tx_count_ > 0) {
        del("DELETE FROM transactions WHERE rowid IN (SELECT rowid FROM transactions ORDER BY slot ASC LIMIT ?1);", &tx_count_);
    }
    // Keep at least the newest cert so latest finalized epoch reference stays pinned.
    del("DELETE FROM certs WHERE slot IN (SELECT slot FROM certs ORDER BY slot ASC LIMIT ?1) "
        "AND slot < (SELECT COALESCE(MAX(slot), 0) FROM certs);", nullptr);
    txn.commit();
    return total;
}

uint64_t Store::enforce_disk_budget() {
    std::lock_guard<std::mutex> lk(mu_);
    if (!db_ || cfg_.max_disk_bytes == 0) return 0;
    if (current_disk_bytes() <= cfg_.max_disk_bytes) return 0;

    uint64_t pruned = 0;
    // First checkpoint WAL once so file size reflects real DB pages (not transient WAL growth).
    sqlite3_wal_checkpoint_v2(db_, nullptr, SQLITE_CHECKPOINT_TRUNCATE, nullptr, nullptr);

    // Up to 8 rounds x 4 batched deletes (1024 rows/batch), vacuuming & checkpointing once per round.
    for (int round = 0; round < 8 && current_disk_bytes() > cfg_.max_disk_bytes; ++round) {
        uint64_t round_pruned = 0;
        for (int b = 0; b < 4; ++b) {
            uint64_t n = prune_oldest_batch(1024);
            if (n == 0) break;
            round_pruned += n;
        }
        pruned += round_pruned;
        if (round_pruned == 0) {
            // Even if no more rows can be deleted, try reclaiming any remaining freelist pages.
            exec_sql("PRAGMA incremental_vacuum(8192);");
            sqlite3_wal_checkpoint_v2(db_, nullptr, SQLITE_CHECKPOINT_TRUNCATE, nullptr, nullptr);
            break;
        }
        exec_sql("PRAGMA incremental_vacuum(8192);");
        sqlite3_wal_checkpoint_v2(db_, nullptr, SQLITE_CHECKPOINT_TRUNCATE, nullptr, nullptr);
    }
    pruned_rows_total_ += pruned;
    return pruned;
}

uint64_t Store::latest_slot() const {
    std::lock_guard<std::mutex> lk(mu_);
    return latest_slot_;
}

uint64_t Store::block_height() const {
    std::lock_guard<std::mutex> lk(mu_);
    return block_height_;
}

uint64_t Store::tx_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return tx_count_;
}

std::string Store::latest_blockhash() const {
    std::lock_guard<std::mutex> lk(mu_);
    return latest_blockhash_;
}

StoreStats Store::stats() const {
    StoreStats s;
    std::lock_guard<std::mutex> lk(mu_);
    s.disk_bytes_total = current_disk_bytes();
    s.max_disk_bytes = cfg_.max_disk_bytes;
    s.pruned_rows_total = pruned_rows_total_;
    s.live_accounts = live_accounts_;
    s.tx_count = tx_count_;
    s.history_rows = history_rows_;
    s.slot_events = slot_events_;
    s.dirty_count = dirty_count_;
    s.latest_slot = latest_slot_;
    s.block_height = block_height_;
    s.latest_blockhash = latest_blockhash_;
    return s;
}

} // namespace qsol
