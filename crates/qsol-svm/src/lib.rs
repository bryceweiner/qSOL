//! qsol-svm: Narrow C ABI staticlib wrapping Agave 4.5.1 crates.

mod idl;
mod replay;
mod shred_decode;
mod tx_parse;

use std::ffi::{c_char, c_void, CStr, CString};
use std::ptr;
use std::slice;

use replay::QsolSvmContext;

/// Host callback matching include/qsol/qsol_svm.h.
pub type QsolAccountFetchFn = Option<
    extern "C" fn(
        user_ctx: *mut c_void,
        pubkey: *const u8,
        out_owner: *mut u8,
        out_lamports: *mut u64,
        out_executable: *mut u8,
        out_rent_epoch: *mut u64,
        out_data: *mut u8,
        out_data_cap: usize,
        out_data_len: *mut usize,
    ) -> i32,
>;

pub struct QsolSvmHandle {
    ctx: QsolSvmContext,
}

#[no_mangle]
pub extern "C" fn qsol_svm_version() -> *const c_char {
    c"agave-4.5.1/qsol-svm-0.1.0".as_ptr()
}

#[no_mangle]
pub extern "C" fn qsol_svm_free_str(s: *mut c_char) {
    if !s.is_null() {
        unsafe { drop(CString::from_raw(s)); }
    }
}

pub(crate) fn write_err(err_out: *mut *mut c_char, msg: &str) {
    if !err_out.is_null() {
        let safe = CString::new(msg.replace('\0', " "))
            .unwrap_or_else(|_| CString::new("error").unwrap());
        unsafe { *err_out = safe.into_raw(); }
    }
}

pub(crate) fn into_c_str(s: String) -> *mut c_char {
    CString::new(s.replace('\0', " "))
        .map(|c| c.into_raw())
        .unwrap_or(ptr::null_mut())
}

#[no_mangle]
pub extern "C" fn qsol_svm_create(err_out: *mut *mut c_char) -> *mut QsolSvmHandle {
    match std::panic::catch_unwind(QsolSvmContext::new) {
        Ok(ctx) => Box::into_raw(Box::new(QsolSvmHandle { ctx })),
        Err(_) => {
            write_err(err_out, "panic initializing QsolSvmContext");
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn qsol_svm_destroy(handle: *mut QsolSvmHandle) {
    if !handle.is_null() {
        unsafe { drop(Box::from_raw(handle)); }
    }
}

#[no_mangle]
pub extern "C" fn qsol_svm_parse_tx_json(
    tx_bytes: *const u8,
    tx_len: usize,
    alt_fetch_fn: QsolAccountFetchFn,
    alt_user_ctx: *mut c_void,
    err_out: *mut *mut c_char,
) -> *mut c_char {
    if tx_bytes.is_null() && tx_len > 0 {
        write_err(err_out, "null tx_bytes");
        return ptr::null_mut();
    }
    let bytes = if tx_len == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(tx_bytes, tx_len) }
    };
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        tx_parse::parse_tx_json(bytes, alt_fetch_fn, alt_user_ctx)
    }));
    match res {
        Ok(Ok(j)) => into_c_str(j),
        Ok(Err(e)) => {
            write_err(err_out, &e);
            ptr::null_mut()
        }
        Err(_) => {
            write_err(err_out, "panic in qsol_svm_parse_tx_json");
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn qsol_svm_extract_write_locks(
    tx_bytes: *const u8,
    tx_len: usize,
    alt_fetch_fn: QsolAccountFetchFn,
    alt_user_ctx: *mut c_void,
    out_pubkeys: *mut u8,
    out_pubkeys_cap: usize,
    need_alt_out: *mut u8,
    err_out: *mut *mut c_char,
) -> i32 {
    if tx_bytes.is_null() && tx_len > 0 {
        write_err(err_out, "null tx_bytes");
        return -1;
    }
    let bytes = if tx_len == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(tx_bytes, tx_len) }
    };
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        tx_parse::extract_write_locks(bytes, alt_fetch_fn, alt_user_ctx)
    }));
    match res {
        Ok(Ok((locks, need_alt))) => {
            if !need_alt_out.is_null() {
                unsafe { *need_alt_out = if need_alt { 1 } else { 0 }; }
            }
            if !out_pubkeys.is_null() {
                let to_copy = locks.len().min(out_pubkeys_cap);
                for (i, pk) in locks.iter().take(to_copy).enumerate() {
                    unsafe {
                        ptr::copy_nonoverlapping(pk.as_ptr(), out_pubkeys.add(i * 32), 32);
                    }
                }
            }
            locks.len() as i32
        }
        Ok(Err(e)) => {
            write_err(err_out, &e);
            -1
        }
        Err(_) => {
            write_err(err_out, "panic in qsol_svm_extract_write_locks");
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn qsol_svm_decode_ix_json(
    idl_json: *const c_char,
    ix_data: *const u8,
    ix_len: usize,
    err_out: *mut *mut c_char,
) -> *mut c_char {
    if idl_json.is_null() {
        write_err(err_out, "null idl_json");
        return ptr::null_mut();
    }
    let idl_str = match unsafe { CStr::from_ptr(idl_json) }.to_str() {
        Ok(s) => s,
        Err(e) => {
            write_err(err_out, &format!("invalid utf8 idl: {e}"));
            return ptr::null_mut();
        }
    };
    let data = if ix_bytes_empty(ix_data, ix_len) {
        &[]
    } else {
        unsafe { slice::from_raw_parts(ix_data, ix_len) }
    };
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        idl::decode_ix_json(idl_str, data)
    }));
    match res {
        Ok(Ok(j)) => into_c_str(j),
        Ok(Err(e)) => {
            write_err(err_out, &e);
            ptr::null_mut()
        }
        Err(_) => {
            write_err(err_out, "panic in qsol_svm_decode_ix_json");
            ptr::null_mut()
        }
    }
}

fn ix_bytes_empty(ptr: *const u8, len: usize) -> bool {
    ptr.is_null() || len == 0
}

#[no_mangle]
pub extern "C" fn qsol_svm_replay_tx_json(
    handle: *mut QsolSvmHandle,
    tx_bytes: *const u8,
    tx_len: usize,
    slot: u64,
    unix_timestamp: i64,
    epoch: u64,
    fetch_fn: QsolAccountFetchFn,
    user_ctx: *mut c_void,
    err_out: *mut *mut c_char,
) -> *mut c_char {
    if handle.is_null() {
        write_err(err_out, "null QsolSvmHandle");
        return ptr::null_mut();
    }
    if tx_bytes.is_null() && tx_len > 0 {
        write_err(err_out, "null tx_bytes");
        return ptr::null_mut();
    }
    let bytes = if tx_len == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(tx_bytes, tx_len) }
    };
    let h = unsafe { &mut *handle };
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        h.ctx.replay_tx_json(bytes, slot, unix_timestamp, epoch, fetch_fn, user_ctx)
    }));
    match res {
        Ok(Ok(j)) => into_c_str(j),
        Ok(Err(e)) => {
            write_err(err_out, &e);
            ptr::null_mut()
        }
        Err(_) => {
            write_err(err_out, "panic in qsol_svm_replay_tx_json");
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn qsol_shred_parse_json(
    shred_bytes: *const u8,
    shred_len: usize,
    err_out: *mut *mut c_char,
) -> *mut c_char {
    if shred_bytes.is_null() || shred_len == 0 {
        write_err(err_out, "empty shred");
        return ptr::null_mut();
    }
    let bytes = unsafe { slice::from_raw_parts(shred_bytes, shred_len) };
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        shred_decode::parse_shred_json(bytes)
    }));
    match res {
        Ok(Ok(j)) => into_c_str(j),
        Ok(Err(e)) => {
            write_err(err_out, &e);
            ptr::null_mut()
        }
        Err(_) => {
            write_err(err_out, "panic in qsol_shred_parse_json");
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn qsol_fec_recover_json(
    req_json: *const c_char,
    err_out: *mut *mut c_char,
) -> *mut c_char {
    if req_json.is_null() {
        write_err(err_out, "null req_json");
        return ptr::null_mut();
    }
    let req_str = match unsafe { CStr::from_ptr(req_json) }.to_str() {
        Ok(s) => s,
        Err(e) => {
            write_err(err_out, &format!("invalid utf8 fec req: {e}"));
            return ptr::null_mut();
        }
    };
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        shred_decode::fec_recover_json(req_str)
    }));
    match res {
        Ok(Ok(j)) => into_c_str(j),
        Ok(Err(e)) => {
            write_err(err_out, &e);
            ptr::null_mut()
        }
        Err(_) => {
            write_err(err_out, "panic in qsol_fec_recover_json");
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn qsol_decode_block_component_json(
    bytes: *const u8,
    len: usize,
    err_out: *mut *mut c_char,
) -> *mut c_char {
    if bytes.is_null() || len == 0 {
        write_err(err_out, "empty block component");
        return ptr::null_mut();
    }
    let slice = unsafe { slice::from_raw_parts(bytes, len) };
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        shred_decode::decode_block_component_json(slice)
    }));
    match res {
        Ok(Ok(j)) => into_c_str(j),
        Ok(Err(e)) => {
            write_err(err_out, &e);
            ptr::null_mut()
        }
        Err(_) => {
            write_err(err_out, "panic in qsol_decode_block_component_json");
            ptr::null_mut()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use solana_hash::Hash;
    use solana_instruction::Instruction;
    use solana_keypair::Keypair;
    use solana_message::{Message, VersionedMessage, v0, v1};
    use solana_pubkey::Pubkey;
    use solana_signer::Signer;
    use solana_system_interface::instruction as system_ix;
    use solana_transaction::versioned::VersionedTransaction;
    use std::collections::HashMap;

    extern "C" fn map_fetch(
        user_ctx: *mut c_void,
        pubkey: *const u8,
        out_owner: *mut u8,
        out_lamports: *mut u64,
        out_executable: *mut u8,
        out_rent_epoch: *mut u64,
        out_data: *mut u8,
        out_data_cap: usize,
        out_data_len: *mut usize,
    ) -> i32 {
        let map = unsafe { &*(user_ctx as *const HashMap<Pubkey, (Pubkey, u64, bool, u64, Vec<u8>)>) };
        let mut pk_bytes = [0u8; 32];
        unsafe { ptr::copy_nonoverlapping(pubkey, pk_bytes.as_mut_ptr(), 32); }
        let pk = Pubkey::new_from_array(pk_bytes);
        let Some((owner, lamports, exec, re, data)) = map.get(&pk) else {
            return 0;
        };
        unsafe { *out_data_len = data.len(); }
        if data.len() > out_data_cap { return -1; }
        unsafe {
            ptr::copy_nonoverlapping(owner.as_ref().as_ptr(), out_owner, 32);
            *out_lamports = *lamports;
            *out_executable = if *exec { 1 } else { 0 };
            *out_rent_epoch = *re;
            if !data.is_empty() {
                ptr::copy_nonoverlapping(data.as_ptr(), out_data, data.len());
            }
        }
        1
    }

    #[test]
    fn parses_legacy_v0_and_v1_txs_and_replays_transfer() {
        let payer = Keypair::new();
        let recipient = Pubkey::new_unique();
        let ix = system_ix::transfer(&payer.pubkey(), &recipient, 1_000_000);
        let bh = Hash::new_unique();

        // 1. Legacy tx parse + replay via Agave 4.5.1 solana-svm
        let legacy_msg = Message::new_with_blockhash(&[ix.clone()], Some(&payer.pubkey()), &bh);
        let legacy_tx = VersionedTransaction::try_new(VersionedMessage::Legacy(legacy_msg), &[&payer]).unwrap();
        let raw_legacy = wincode::serialize(&legacy_tx).unwrap();

        let parsed_legacy: serde_json::Value = serde_json::from_str(
            &tx_parse::parse_tx_json(&raw_legacy, None, ptr::null_mut()).unwrap()
        ).unwrap();
        assert_eq!(parsed_legacy["version"], 255);
        assert!(parsed_legacy["writable_accounts"].as_array().unwrap().len() >= 2);

        let mut accts: HashMap<Pubkey, (Pubkey, u64, bool, u64, Vec<u8>)> = HashMap::new();
        accts.insert(payer.pubkey(), (solana_system_program::id(), 10_000_000, false, 0, vec![]));
        accts.insert(recipient, (solana_system_program::id(), 0, false, 0, vec![]));

        let mut ctx = QsolSvmContext::new();
        let replay_str = ctx.replay_tx_json(
            &raw_legacy,
            100,
            1_766_000_000,
            1070,
            Some(map_fetch),
            (&mut accts as *mut HashMap<_, _>).cast(),
        ).unwrap();
        let replay: serde_json::Value = serde_json::from_str(&replay_str).unwrap();
        assert_eq!(replay["succeeded"], true, "replay failed: {replay_str}");
        let mods = replay["modified_accounts"].as_array().unwrap();
        let rec_after = mods.iter().find(|m| m["pubkey"] == recipient.to_string()).unwrap();
        assert_eq!(rec_after["lamports"], 1_000_000);

        // 2. v0 message parse
        let v0_msg = v0::Message::try_compile(&payer.pubkey(), &[ix], &[], bh).unwrap();
        let v0_tx = VersionedTransaction::try_new(VersionedMessage::V0(v0_msg), &[&payer]).unwrap();
        let raw_v0 = wincode::serialize(&v0_tx).unwrap();
        let parsed_v0: serde_json::Value = serde_json::from_str(
            &tx_parse::parse_tx_json(&raw_v0, None, ptr::null_mut()).unwrap()
        ).unwrap();
        assert_eq!(parsed_v0["version"], 0);

        // 3. v1 message (SIMD-0385 — no ALTs, ConfigMask)
        let v1_msg = v1::Message::try_compile_with_config(
            &payer.pubkey(),
            &[Instruction::new_with_bytes(solana_system_program::id(), &[], vec![])],
            bh,
            v1::TransactionConfig {
                priority_fee: Some(1_000),
                compute_unit_limit: Some(200_000),
                loaded_accounts_data_size_limit: None,
                heap_size: None,
            },
        ).unwrap();
        let v1_tx = VersionedTransaction::try_new(VersionedMessage::V1(v1_msg), &[&payer]).unwrap();
        let raw_v1 = wincode::serialize(&v1_tx).unwrap();
        let parsed_v1: serde_json::Value = serde_json::from_str(
            &tx_parse::parse_tx_json(&raw_v1, None, ptr::null_mut()).unwrap()
        ).unwrap();
        assert_eq!(parsed_v1["version"], 1);
        assert_eq!(parsed_v1["has_config_mask"], true);
        assert!(parsed_v1["config_mask"].as_u64().unwrap() > 0);

        // 4. Failed tx (below rent-exempt minimum) must only emit rollback_accounts (fee payer only).
        let fail_recipient = Pubkey::new_unique();
        let fail_ix = system_ix::transfer(&payer.pubkey(), &fail_recipient, 500_000);
        let fail_msg = Message::new_with_blockhash(&[fail_ix], Some(&payer.pubkey()), &bh);
        let fail_tx = VersionedTransaction::try_new(VersionedMessage::Legacy(fail_msg), &[&payer]).unwrap();
        let raw_fail = wincode::serialize(&fail_tx).unwrap();
        accts.insert(fail_recipient, (solana_system_program::id(), 0, false, 0, vec![]));
        let fail_str = ctx.replay_tx_json(
            &raw_fail,
            101,
            1_766_000_001,
            1070,
            Some(map_fetch),
            (&mut accts as *mut HashMap<_, _>).cast(),
        ).unwrap();
        let fail_out: serde_json::Value = serde_json::from_str(&fail_str).unwrap();
        assert_eq!(fail_out["succeeded"], false);
        assert_eq!(fail_out["fee_lamports"], 5000);
        let fmods = fail_out["modified_accounts"].as_array().unwrap();
        assert_eq!(fail_out["modified_accounts"].as_array().unwrap().len(), 1);
        assert_eq!(fmods[0]["pubkey"], payer.pubkey().to_string());
        assert_eq!(fmods[0]["lamports"], 9_995_000);
    }

    #[test]
    fn resolves_v0_alt_lookup_via_host_callback() {
        use solana_address_lookup_table_interface::state::{
            AddressLookupTable, LookupTableMeta,
        };
        use solana_message::AddressLookupTableAccount;
        use std::borrow::Cow;

        let payer = Keypair::new();
        let target = Pubkey::new_unique();
        let alt_key = Pubkey::new_unique();
        let bh = Hash::new_unique();

        let alt = AddressLookupTable {
            meta: LookupTableMeta::default(),
            addresses: Cow::Borrowed(std::slice::from_ref(&target)),
        };
        let alt_bytes = alt.serialize_for_tests().unwrap();

        let ix = system_ix::transfer(&payer.pubkey(), &target, 1_000_000);
        let alt_account = AddressLookupTableAccount {
            key: alt_key,
            addresses: vec![target],
        };
        let v0_msg = v0::Message::try_compile(&payer.pubkey(), &[ix], &[alt_account], bh).unwrap();
        let v0_tx = VersionedTransaction::try_new(VersionedMessage::V0(v0_msg), &[&payer]).unwrap();
        let raw_v0 = wincode::serialize(&v0_tx).unwrap();

        // Without ALT callback, write-lock extractor must signal need_alt == true.
        let (_, need_alt) = tx_parse::extract_write_locks(&raw_v0, None, ptr::null_mut()).unwrap();
        assert!(need_alt);

        // With ALT callback, target is resolved as a writable account.
        let mut accts: HashMap<Pubkey, (Pubkey, u64, bool, u64, Vec<u8>)> = HashMap::new();
        accts.insert(
            alt_key,
            (
                solana_address_lookup_table_interface::program::id(),
                1_000_000,
                false,
                0,
                alt_bytes,
            ),
        );
        let (locks, need_alt2) = tx_parse::extract_write_locks(
            &raw_v0,
            Some(map_fetch),
            (&mut accts as *mut HashMap<_, _>).cast(),
        )
        .unwrap();
        assert!(!need_alt2);
        assert!(locks.contains(&target.to_bytes()));
    }
}
