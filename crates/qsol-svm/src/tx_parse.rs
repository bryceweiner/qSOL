//! Legacy, v0 (ALT-resolved), and v1 (SIMD-0385, inline <=96 accts, ConfigMask) tx parser.

use std::ffi::c_void;

use base64::Engine as _;
use serde::Serialize;
use solana_address_lookup_table_interface::state::AddressLookupTable;
use solana_message::{VersionedMessage, v0::LoadedAddresses};
use solana_pubkey::Pubkey;
use solana_transaction::versioned::VersionedTransaction;

use crate::QsolAccountFetchFn;

pub(crate) fn fetch_account_via_cb(
    fetch_fn: QsolAccountFetchFn,
    user_ctx: *mut c_void,
    pubkey: &Pubkey,
) -> Option<(Pubkey, u64, bool, u64, Vec<u8>)> {
    let cb = fetch_fn?;
    let mut owner = [0u8; 32];
    let mut lamports = 0u64;
    let mut executable = 0u8;
    let mut rent_epoch = 0u64;
    let mut needed = 0usize;
    let mut buf = vec![0u8; 4096];

    loop {
        let rc = cb(
            user_ctx,
            pubkey.as_ref().as_ptr(),
            owner.as_mut_ptr(),
            &mut lamports,
            &mut executable,
            &mut rent_epoch,
            buf.as_mut_ptr(),
            buf.len(),
            &mut needed,
        );
        if rc == 1 {
            buf.truncate(needed);
            return Some((
                Pubkey::new_from_array(owner),
                lamports,
                executable != 0,
                rent_epoch,
                buf,
            ));
        } else if rc == -1 && needed > buf.len() && needed <= 16 * 1024 * 1024 {
            buf.resize(needed, 0);
        } else {
            return None;
        }
    }
}

pub(crate) fn deserialize_versioned_tx(bytes: &[u8]) -> Result<VersionedTransaction, String> {
    // Prefer wincode (canonical Agave 4.5 wire format) and fall back to bincode 1.x for legacy fixtures.
    if let Ok(tx) = wincode::deserialize::<VersionedTransaction>(bytes) {
        return Ok(tx);
    }
    bincode::deserialize::<VersionedTransaction>(bytes)
        .map_err(|e| format!("failed to deserialize VersionedTransaction: {e}"))
}

pub(crate) fn resolve_alt_addresses(
    msg: &VersionedMessage,
    alt_fetch_fn: QsolAccountFetchFn,
    alt_user_ctx: *mut c_void,
) -> (LoadedAddresses, Vec<Pubkey>) {
    let mut loaded = LoadedAddresses::default();
    let mut unresolved = Vec::new();
    let Some(lookups) = msg.address_table_lookups() else {
        // Legacy and v1 (SIMD-0385) have NO ALTs — all keys are inline.
        return (loaded, unresolved);
    };
    for lookup in lookups {
        let Some((_, _, _, _, data)) =
            fetch_account_via_cb(alt_fetch_fn, alt_user_ctx, &lookup.account_key)
        else {
            unresolved.push(lookup.account_key);
            continue;
        };
        let Ok(alt) = AddressLookupTable::deserialize(&data) else {
            unresolved.push(lookup.account_key);
            continue;
        };
        for &idx in &lookup.writable_indexes {
            if let Some(addr) = alt.addresses.get(idx as usize) {
                loaded.writable.push(*addr);
            } else {
                unresolved.push(lookup.account_key);
            }
        }
        for &idx in &lookup.readonly_indexes {
            if let Some(addr) = alt.addresses.get(idx as usize) {
                loaded.readonly.push(*addr);
            } else {
                unresolved.push(lookup.account_key);
            }
        }
    }
    (loaded, unresolved)
}

#[derive(Serialize)]
struct InstructionJson {
    program_id: String,
    accounts: Vec<String>,
    data_b64: String,
}

#[derive(Serialize)]
struct ParsedTxJson {
    version: u8,
    signature: String,
    has_config_mask: bool,
    config_mask: u32,
    writable_accounts: Vec<String>,
    readonly_accounts: Vec<String>,
    program_ids: Vec<String>,
    unresolved_alt_tables: Vec<String>,
    instructions: Vec<InstructionJson>,
}

fn split_static_keys(msg: &VersionedMessage) -> (Vec<Pubkey>, Vec<Pubkey>) {
    let hdr = msg.header();
    let static_keys = msg.static_account_keys();
    let num_sig = hdr.num_required_signatures as usize;
    let num_ro_sig = hdr.num_readonly_signed_accounts as usize;
    let num_ro_unsigned = hdr.num_readonly_unsigned_accounts as usize;
    let total = static_keys.len();

    let writable_sig_end = num_sig.saturating_sub(num_ro_sig).min(total);
    let unsigned_start = num_sig.min(total);
    let writable_unsigned_end = total.saturating_sub(num_ro_unsigned).max(unsigned_start);

    let mut writable = Vec::new();
    let mut readonly = Vec::new();

    for (i, k) in static_keys.iter().enumerate() {
        if i < writable_sig_end || (i >= unsigned_start && i < writable_unsigned_end) {
            writable.push(*k);
        } else {
            readonly.push(*k);
        }
    }
    (writable, readonly)
}

pub fn extract_write_locks(
    bytes: &[u8],
    alt_fetch_fn: QsolAccountFetchFn,
    alt_user_ctx: *mut c_void,
) -> Result<(Vec<[u8; 32]>, bool), String> {
    let tx = deserialize_versioned_tx(bytes)?;
    let (mut writable, _) = split_static_keys(&tx.message);
    let (loaded, unresolved) = resolve_alt_addresses(&tx.message, alt_fetch_fn, alt_user_ctx);
    writable.extend(loaded.writable);
    let raw = writable.into_iter().map(|pk| pk.to_bytes()).collect();
    Ok((raw, !unresolved.is_empty()))
}

pub fn parse_tx_json(
    bytes: &[u8],
    alt_fetch_fn: QsolAccountFetchFn,
    alt_user_ctx: *mut c_void,
) -> Result<String, String> {
    let tx = deserialize_versioned_tx(bytes)?;
    let (version, has_config_mask, config_mask) = match &tx.message {
        VersionedMessage::Legacy(_) => (0xFFu8, false, 0u32),
        VersionedMessage::V0(_) => (0u8, false, 0u32),
        VersionedMessage::V1(m) => (
            1u8,
            true,
            solana_message::v1::TransactionConfigMask::from(&m.config).0,
        ),
    };

    let sig = tx
        .signatures
        .first()
        .map(|s| s.to_string())
        .unwrap_or_default();

    let (mut writable, mut readonly) = split_static_keys(&tx.message);
    let (loaded, unresolved) = resolve_alt_addresses(&tx.message, alt_fetch_fn, alt_user_ctx);

    // Full ordered account key list matching Solana runtime indexing:
    // static keys -> ALT writable -> ALT readonly
    let mut full_keys: Vec<Pubkey> = tx.message.static_account_keys().to_vec();
    full_keys.extend(loaded.writable.iter().copied());
    full_keys.extend(loaded.readonly.iter().copied());

    writable.extend(loaded.writable);
    readonly.extend(loaded.readonly);

    let mut program_ids: Vec<String> = Vec::new();
    let mut instructions: Vec<InstructionJson> = Vec::new();
    let b64 = base64::engine::general_purpose::STANDARD;

    for ix in tx.message.instructions() {
        let pid = full_keys
            .get(ix.program_id_index as usize)
            .map(|p| p.to_string())
            .unwrap_or_else(|| format!("unresolved:{}", ix.program_id_index));
        if !program_ids.contains(&pid) {
            program_ids.push(pid.clone());
        }
        let accts = ix
            .accounts
            .iter()
            .map(|idx| {
                full_keys
                    .get(*idx as usize)
                    .map(|p| p.to_string())
                    .unwrap_or_else(|| format!("unresolved:{idx}"))
            })
            .collect();
        instructions.push(InstructionJson {
            program_id: pid,
            accounts: accts,
            data_b64: b64.encode(&ix.data),
        });
    }

    let out = ParsedTxJson {
        version,
        signature: sig,
        has_config_mask,
        config_mask,
        writable_accounts: writable.into_iter().map(|p| p.to_string()).collect(),
        readonly_accounts: readonly.into_iter().map(|p| p.to_string()).collect(),
        program_ids,
        unresolved_alt_tables: unresolved.into_iter().map(|p| p.to_string()).collect(),
        instructions,
    };

    serde_json::to_string(&out).map_err(|e| format!("json serialize error: {e}"))
}
