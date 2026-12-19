//! App-scoped sBPF v3 transaction replay using Agave 4.5.1 solana-svm.

use std::cmp::Ordering;
use std::collections::HashSet;
use std::ffi::c_void;
use std::sync::{Arc, RwLock};

use base64::Engine as _;
use serde::Serialize;
use solana_account::{
    Account, AccountSharedData, ReadableAccount, state_traits::StateMutWincode as _,
};
use solana_clock::Clock;
use solana_epoch_schedule::EpochSchedule;
use solana_fee_structure::FeeStructure;
use solana_message::AddressLoader;
use solana_message::v0::LoadedAddresses;
use solana_program_runtime::execution_budget::SVMTransactionExecutionBudget;
use solana_program_runtime::loaded_programs::{
    BlockRelation, ForkGraph, ProgramRuntimeEnvironment, ProgramRuntimeEnvironments,
};
use solana_program_runtime::program_cache_entry::ProgramCacheEntry;
use solana_program_runtime::solana_sbpf::program::{
    BuiltinFunctionDefinition, BuiltinProgram, SBPFVersion,
};
use solana_program_runtime::solana_sbpf::vm::Config as VmConfig;
use solana_pubkey::Pubkey;
use solana_rent::Rent;
use solana_sbpf::ebpf;
use solana_sdk_ids::{bpf_loader, bpf_loader_deprecated, bpf_loader_upgradeable, compute_budget};
use solana_svm::account_loader::CheckedTransactionDetails;
use solana_svm::transaction_processing_result::ProcessedTransaction;
use solana_svm::transaction_processor::{
    ExecutionRecordingConfig, TransactionBatchProcessor, TransactionProcessingConfig,
    TransactionProcessingEnvironment,
};
use solana_svm_callback::{
    AccountLoadCallback, InvokeContextCallback, TransactionProcessingCallback,
};
use solana_svm_feature_set::SVMFeatureSet;
use solana_syscalls::{
    SyscallAbort, SyscallGetClockSysvar, SyscallGetEpochScheduleSysvar, SyscallGetRentSysvar,
    SyscallGetSysvar, SyscallInvokeSignedRust, SyscallLog, SyscallMemcmp, SyscallMemcpy,
    SyscallMemmove, SyscallMemset, SyscallPanic, SyscallSetReturnData,
};
use solana_sysvar_id::SysvarId;
use solana_transaction::sanitized::{MessageHash, SanitizedTransaction};
use solana_transaction::TransactionError;
use solana_transaction_error::AddressLoaderError;

use crate::tx_parse::{deserialize_versioned_tx, fetch_account_via_cb, resolve_alt_addresses};
use crate::QsolAccountFetchFn;

pub struct QsolForkGraph;

impl ForkGraph for QsolForkGraph {
    fn relationship(&self, a: u64, b: u64) -> BlockRelation {
        match a.cmp(&b) {
            Ordering::Less => BlockRelation::Ancestor,
            Ordering::Equal => BlockRelation::Equal,
            Ordering::Greater => BlockRelation::Descendant,
        }
    }
}

struct HostCallback {
    fetch_fn: QsolAccountFetchFn,
    user_ctx: *mut c_void,
    slot: u64,
    unix_timestamp: i64,
    epoch: u64,
}

impl InvokeContextCallback for HostCallback {}

impl AccountLoadCallback for HostCallback {
    fn get_account_shared_data(&self, pubkey: &Pubkey) -> Option<AccountSharedData> {
        if let Some((owner, lamports, executable, rent_epoch, data)) =
            fetch_account_via_cb(self.fetch_fn, self.user_ctx, pubkey)
        {
            return Some(AccountSharedData::from(Account {
                lamports,
                data,
                owner,
                executable,
                rent_epoch,
            }));
        }
        // Provide deterministic built-in accounts and sysvars when absent from host store.
        if *pubkey == solana_system_program::id()
            || *pubkey == bpf_loader_upgradeable::id()
            || *pubkey == bpf_loader::id()
            || *pubkey == bpf_loader_deprecated::id()
            || *pubkey == compute_budget::id()
        {
            return Some(AccountSharedData::from(Account {
                lamports: 1,
                data: b"builtin".to_vec(),
                owner: solana_sdk_ids::native_loader::id(),
                executable: true,
                rent_epoch: 0,
            }));
        }
        if *pubkey == Clock::id() {
            let clock = Clock {
                slot: self.slot,
                epoch_start_timestamp: self.unix_timestamp.saturating_sub(10),
                epoch: self.epoch,
                leader_schedule_epoch: self.epoch,
                unix_timestamp: self.unix_timestamp,
            };
            return AccountSharedData::new_data(1, &clock, &solana_sdk_ids::sysvar::id()).ok();
        }
        if *pubkey == Rent::id() {
            return AccountSharedData::new_data(1, &Rent::default(), &solana_sdk_ids::sysvar::id()).ok();
        }
        if *pubkey == EpochSchedule::id() {
            return AccountSharedData::new_data(
                1,
                &EpochSchedule::without_warmup(),
                &solana_sdk_ids::sysvar::id(),
            )
            .ok();
        }
        None
    }
}

impl TransactionProcessingCallback for HostCallback {}

#[derive(Clone)]
struct CallbackAddressLoader {
    fetch_fn: QsolAccountFetchFn,
    user_ctx: *mut c_void,
}

impl AddressLoader for CallbackAddressLoader {
    fn load_addresses(
        self,
        lookups: &[solana_message::v0::MessageAddressTableLookup],
    ) -> Result<LoadedAddresses, AddressLoaderError> {
        use solana_address_lookup_table_interface::state::AddressLookupTable;
        let mut loaded = LoadedAddresses::default();
        for lookup in lookups {
            let (_, _, _, _, data) =
                fetch_account_via_cb(self.fetch_fn, self.user_ctx, &lookup.account_key)
                    .ok_or(AddressLoaderError::LookupTableAccountNotFound)?;
            let alt = AddressLookupTable::deserialize(&data)
                .map_err(|_| AddressLoaderError::InvalidAccountData)?;
            for &idx in &lookup.writable_indexes {
                loaded.writable.push(
                    *alt.addresses
                        .get(idx as usize)
                        .ok_or(AddressLoaderError::InvalidLookupIndex)?,
                );
            }
            for &idx in &lookup.readonly_indexes {
                loaded.readonly.push(
                    *alt.addresses
                        .get(idx as usize)
                        .ok_or(AddressLoaderError::InvalidLookupIndex)?,
                );
            }
        }
        Ok(loaded)
    }
}

fn create_sbpf_loader() -> ProgramRuntimeEnvironment {
    let budget = SVMTransactionExecutionBudget::default();
    let vm_config = VmConfig {
        max_call_depth: budget.max_call_depth,
        stack_frame_size: budget.stack_frame_size,
        enable_stack_frame_gaps: true,
        instruction_meter_checkpoint_distance: 10000,
        enable_symbol_and_section_labels: false,
        reject_broken_elfs: true,
        noop_instruction_rate: 256,
        sanitize_user_provided_values: true,
        enabled_sbpf_versions: SBPFVersion::V0..=SBPFVersion::V3,
        optimize_rodata: false,
        aligned_memory_mapping: false,
        aligned_region_size: ebpf::MM_REGION_SIZE as usize,
        reject_unregistered_static_syscalls: false,
    };
    let mut loader = BuiltinProgram::new_loader(vm_config);
    let _ = SyscallAbort::register(&mut loader, "abort");
    let _ = SyscallLog::register(&mut loader, "sol_log_");
    let _ = SyscallMemcpy::register(&mut loader, "sol_memcpy_");
    let _ = SyscallMemset::register(&mut loader, "sol_memset_");
    let _ = SyscallMemcmp::register(&mut loader, "sol_memcmp_");
    let _ = SyscallMemmove::register(&mut loader, "sol_memmove_");
    let _ = SyscallInvokeSignedRust::register(&mut loader, "sol_invoke_signed_rust");
    let _ = SyscallSetReturnData::register(&mut loader, "sol_set_return_data");
    let _ = SyscallGetClockSysvar::register(&mut loader, "sol_get_clock_sysvar");
    let _ = SyscallGetRentSysvar::register(&mut loader, "sol_get_rent_sysvar");
    let _ = SyscallGetEpochScheduleSysvar::register(&mut loader, "sol_get_epoch_schedule_sysvar");
    let _ = SyscallPanic::register(&mut loader, "sol_panic_");
    let _ = SyscallGetSysvar::register(&mut loader, "sol_get_sysvar");
    ProgramRuntimeEnvironment::from(loader)
}

#[derive(Serialize)]
struct ModifiedAccountJson {
    pubkey: String,
    owner: String,
    lamports: u64,
    executable: bool,
    rent_epoch: u64,
    data_b64: String,
}

#[derive(Serialize)]
struct ReplayOutcomeJson {
    slot: u64,
    succeeded: bool,
    error: serde_json::Value,
    fee_lamports: u64,
    compute_units_consumed: u64,
    logs: Vec<String>,
    modified_accounts: Vec<ModifiedAccountJson>,
}

pub struct QsolSvmContext {
    _fork_graph: Arc<RwLock<QsolForkGraph>>,
    base_processor: TransactionBatchProcessor<QsolForkGraph>,
    runtime_env: ProgramRuntimeEnvironment,
}

impl QsolSvmContext {
    pub fn new() -> Self {
        let fork_graph = Arc::new(RwLock::new(QsolForkGraph));
        let runtime_env = create_sbpf_loader();
        let processor = TransactionBatchProcessor::new(
            1,
            0,
            Arc::downgrade(&fork_graph),
            Some(runtime_env.clone()),
        );
        processor.add_builtin(
            solana_system_program::id(),
            ProgramCacheEntry::new_builtin(
                solana_system_program::system_processor::Entrypoint::register,
            ),
        );
        processor.add_builtin(
            bpf_loader_upgradeable::id(),
            ProgramCacheEntry::new_builtin(solana_bpf_loader_program::Entrypoint::register),
        );
        processor.add_builtin(
            bpf_loader::id(),
            ProgramCacheEntry::new_builtin(solana_bpf_loader_program::Entrypoint::register),
        );
        processor.add_builtin(
            bpf_loader_deprecated::id(),
            ProgramCacheEntry::new_builtin(solana_bpf_loader_program::Entrypoint::register),
        );
        processor.add_builtin(
            compute_budget::id(),
            ProgramCacheEntry::new_builtin(solana_compute_budget_program::Entrypoint::register),
        );
        Self {
            _fork_graph: fork_graph,
            base_processor: processor,
            runtime_env,
        }
    }

    pub fn replay_tx_json(
        &mut self,
        tx_bytes: &[u8],
        slot: u64,
        unix_timestamp: i64,
        epoch: u64,
        fetch_fn: QsolAccountFetchFn,
        user_ctx: *mut c_void,
    ) -> Result<String, String> {
        let vtx = deserialize_versioned_tx(tx_bytes)?;
        let (_loaded, unresolved) = resolve_alt_addresses(&vtx.message, fetch_fn, user_ctx);
        if !unresolved.is_empty() {
            return Err("missing ALT account(s) required for replay".into());
        }

        let loader = CallbackAddressLoader { fetch_fn, user_ctx };
        let sanitized = SanitizedTransaction::try_create(
            vtx,
            MessageHash::Compute,
            Some(false),
            loader,
            &HashSet::new(),
        )
        .map_err(|e| format!("sanitize tx failed: {e}"))?;

        let processor = TransactionBatchProcessor::new_from(&self.base_processor, slot, epoch);
        let cb = HostCallback {
            fetch_fn,
            user_ctx,
            slot,
            unix_timestamp,
            epoch,
        };
        let fee_per_sig = FeeStructure::default().lamports_per_signature;
        let lamports_per_sig = sanitized.signatures().len() as u64 * fee_per_sig;

        let limits = solana_program_runtime::execution_budget::SVMTransactionExecutionAndFeeBudgetLimits {
            budget: SVMTransactionExecutionBudget::default(),
            loaded_accounts_data_size_limit: 64 * 1024 * 1024,
            fee_details: solana_fee_structure::FeeDetails::new(lamports_per_sig, 0),
        };
        let check_results = vec![Ok(CheckedTransactionDetails::new(None, limits))];
        let env = TransactionProcessingEnvironment {
            blockhash: *sanitized.message().recent_blockhash(),
            blockhash_lamports_per_signature: fee_per_sig,
            alpenglow_migration_succeeded: true,
            epoch_total_stake: 0,
            feature_set: SVMFeatureSet::all_enabled(),
            program_runtime_environments: ProgramRuntimeEnvironments::new(
                self.runtime_env.clone(),
                self.runtime_env.clone(),
            ),
            rent: Rent::default(),
        };
        let config = TransactionProcessingConfig {
            account_overrides: None,
            log_messages_bytes_limit: Some(10_000),
            limit_to_load_programs: false,
            recording_config: ExecutionRecordingConfig {
                enable_cpi_recording: true,
                enable_log_recording: true,
                enable_return_data_recording: true,
                enable_transaction_balance_recording: false,
            },
            drop_on_failure: false,
            all_or_nothing: false,
            strict_nonce_size_check: false,
            drop_noop_transactions: false,
            drop_bail_out_transactions: false,
        };

        let output = processor.load_and_execute_sanitized_transactions(
            &cb,
            &[sanitized],
            check_results,
            &env,
            &config,
        );

        let b64 = base64::engine::general_purpose::STANDARD;
        let result = output
            .processing_results
            .into_iter()
            .next()
            .ok_or_else(|| "empty SVM processing result".to_string())?;

        let outcome = match result {
            Ok(ProcessedTransaction::Executed(exec)) => {
                let succeeded = exec.was_successful();
                let err_val = match &exec.execution_details.status {
                    Ok(()) => serde_json::Value::Null,
                    Err(e) => serde_json::json!(e.to_string()),
                };
                let logs = exec.execution_details.log_messages.unwrap_or_default();
                let cus = exec.execution_details.executed_units;
                let mut modified = Vec::new();
                if succeeded {
                    for (i, (pk, acct)) in exec.loaded_transaction.accounts.iter().enumerate() {
                        let touched = exec
                            .loaded_transaction
                            .touched_flags
                            .get(i)
                            .copied()
                            .unwrap_or(true);
                        if !touched {
                            continue;
                        }
                        modified.push(ModifiedAccountJson {
                            pubkey: pk.to_string(),
                            owner: acct.owner().to_string(),
                            lamports: acct.lamports(),
                            executable: acct.executable(),
                            rent_epoch: acct.rent_epoch(),
                            data_b64: b64.encode(acct.data()),
                        });
                    }
                } else {
                    // Solana rolls back non-fee/non-nonce state on failed execution.
                    for (pk, acct) in exec.loaded_transaction.rollback_accounts.iter() {
                        modified.push(ModifiedAccountJson {
                            pubkey: pk.to_string(),
                            owner: acct.owner().to_string(),
                            lamports: acct.lamports(),
                            executable: acct.executable(),
                            rent_epoch: acct.rent_epoch(),
                            data_b64: b64.encode(acct.data()),
                        });
                    }
                }
                ReplayOutcomeJson {
                    slot,
                    succeeded,
                    error: err_val,
                    fee_lamports: exec.loaded_transaction.fee_details.total_fee(),
                    compute_units_consumed: cus,
                    logs,
                    modified_accounts: modified,
                }
            }
            Ok(ProcessedTransaction::FeesOnly(fo)) => ReplayOutcomeJson {
                slot,
                succeeded: false,
                error: serde_json::json!(fo.load_error.to_string()),
                fee_lamports: fo.fee_details.total_fee(),
                compute_units_consumed: 0,
                logs: vec![],
                modified_accounts: vec![],
            },
            Ok(ProcessedTransaction::NoOp(_)) => ReplayOutcomeJson {
                slot,
                succeeded: false,
                error: serde_json::json!("NoOp"),
                fee_lamports: lamports_per_sig,
                compute_units_consumed: 0,
                logs: vec![],
                modified_accounts: vec![],
            },
            Err(e @ TransactionError::AccountNotFound) => ReplayOutcomeJson {
                slot,
                succeeded: false,
                error: serde_json::json!(e.to_string()),
                fee_lamports: 0,
                compute_units_consumed: 0,
                logs: vec![],
                modified_accounts: vec![],
            },
            Err(e) => ReplayOutcomeJson {
                slot,
                succeeded: false,
                error: serde_json::json!(e.to_string()),
                fee_lamports: 0,
                compute_units_consumed: 0,
                logs: vec![],
                modified_accounts: vec![],
            },
        };

        serde_json::to_string(&outcome).map_err(|e| format!("replay json error: {e}"))
    }
}
