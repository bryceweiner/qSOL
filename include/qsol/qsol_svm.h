#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Narrow C ABI exported by crates/qsol-svm (libqsol_svm.a).
// Generated JSON payloads are allocated by Rust and MUST be released via qsol_svm_free_str.

typedef struct QsolSvmHandle QsolSvmHandle;

typedef struct QsolBytes {
    const uint8_t* ptr;
    size_t len;
} QsolBytes;

// Account representation passed across the C ABI (matches Solana account layout).
typedef struct QsolAccountView {
    uint8_t pubkey[32];
    uint8_t owner[32];
    uint64_t lamports;
    uint8_t executable;
    uint64_t rent_epoch;
    const uint8_t* data;
    size_t data_len;
} QsolAccountView;

// Host callback used for v0 ALT lookups and SVM pre-state reads during replay.
// Returns 1 if account was found and copied into out_buf (setting *out_owner, *out_lamports,
// *out_exec, *out_rent_epoch, *out_data_len), 0 if missing, or -1 if out_buf is too small.
typedef int32_t (*QsolAccountFetchFn)(
    void* user_ctx,
    const uint8_t pubkey[32],
    uint8_t out_owner[32],
    uint64_t* out_lamports,
    uint8_t* out_executable,
    uint64_t* out_rent_epoch,
    uint8_t* out_data,
    size_t out_data_cap,
    size_t* out_data_len
);

// Initialize a reusable SVM context. Returns NULL on error (details in err_out if non-NULL).
QsolSvmHandle* qsol_svm_create(char** err_out);

void qsol_svm_destroy(QsolSvmHandle* handle);

// Returns linked Agave / Solana SVM crate version string (static, do not free).
const char* qsol_svm_version(void);

// Parse a serialized Solana VersionedTransaction (legacy, v0 with ALT callback, or v1 SIMD-0385).
// Returns JSON summary on success, NULL on error (details in err_out).
// Free returned string with qsol_svm_free_str.
char* qsol_svm_parse_tx_json(
    const uint8_t* tx_bytes,
    size_t tx_len,
    QsolAccountFetchFn alt_fetch_fn,
    void* alt_user_ctx,
    char** err_out
);

// Extract ONLY top-level writable account pubkeys (32 * count bytes) for fast dirty-write detection.
// Returns number of writable pubkeys written (>= 0), or -1 on error (err_out).
// If need_alt is non-NULL, sets *need_alt = 1 when a v0 tx references unresolved ALTs.
int32_t qsol_svm_extract_write_locks(
    const uint8_t* tx_bytes,
    size_t tx_len,
    QsolAccountFetchFn alt_fetch_fn,
    void* alt_user_ctx,
    uint8_t* out_pubkeys,
    size_t out_pubkeys_cap,
    uint8_t* need_alt_out,
    char** err_out
);

// Decode instruction data against an Anchor/Codama JSON IDL string.
// Returns typed JSON string, or NULL on error. Free with qsol_svm_free_str.
char* qsol_svm_decode_ix_json(
    const char* idl_json,
    const uint8_t* ix_data,
    size_t ix_len,
    char** err_out
);

// Replay a single finalized transaction against host-supplied pre-state accounts
// using Agave's solana-svm sBPF v3 processor. Returns JSON ReplayOutcome with
// logs, error/success, fee, compute_units, and base64-encoded modified accounts.
char* qsol_svm_replay_tx_json(
    QsolSvmHandle* handle,
    const uint8_t* tx_bytes,
    size_t tx_len,
    uint64_t slot,
    int64_t unix_timestamp,
    uint64_t epoch,
    QsolAccountFetchFn fetch_fn,
    void* user_ctx,
    char** err_out
);

// Free any string returned by qsol_svm_* functions (safe on NULL).
void qsol_svm_free_str(char* s);

// Parse a raw Agave 4.5.1 Merkle data/code shred (0x66/0x76/0x96/0xb6) into JSON.
char* qsol_shred_parse_json(
    const uint8_t* shred_bytes,
    size_t shred_len,
    char** err_out
);

// Recover missing data shards via reed-solomon-erasure GF(2^8).
// Input JSON: {"num_data":32,"num_coding":32,"shards_b64":["...",null,...]}
char* qsol_fec_recover_json(
    const char* req_json,
    char** err_out
);

// Decode an assembled Alpenglow BlockComponent (EntryBatch or BlockFooterV1/BlockHeaderV1).
char* qsol_decode_block_component_json(
    const uint8_t* bytes,
    size_t len,
    char** err_out
);

#ifdef __cplusplus
}
#endif
