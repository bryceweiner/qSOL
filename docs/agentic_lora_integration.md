# QwenSOL Agentic LoRA — Integration Checklist (Post-Deployment)

> Branch: `feat/agentic-lora` (isolated worktree `/Users/bryce/Documents/GitHub/QwenSOL-lora`). Zero files overlapped with unborn `main` so merge is conflict-free.

## 1. Included Branch Files (Already Placed in Repo Layout)

| Path | Purpose |
|---|---|
| `schemas/tool_schemas.json` | Verbose single-source-of-truth schema for all 38 tools (`v1.1.0`) |
| `schemas/compact_tool_schemas.json` | Compact schema (51% smaller, identical validation rules) used for training |
| `schemas/qsol_tool_call_json.gbnf` | Strict JSON mode grammar for `/v1/agent/query` |
| `schemas/qsol_tool_call_xml.gbnf` | Native Qwen3.5 `<tool_call><function=...>` XML grammar |
| `schemas/verified_programs_mainnet.json` | Live mainnet check of all 12 Solana program IDs (slot `483,419,125`) |
| `schemas/verified_xstocks_mainnet.json` | Live mainnet check of all 5 xStocks Token-2022 mints & 8 extensions |
| `schemas/dataset_stats.json` | Dataset validation report (6,550 train / 775 holdout, 38/38 tools, 0 errors) |
| `profiles/{pumpswap,xstocks,solana_defi}.toml` | Declarative program profiles |
| `idls/{pumpswap,jupiter_v6,jupiter_limit,jupiter_dca,meteora_dlmm,meteora_damm_v2}.json` | Live mainnet Anchor IDLs fetched read-only |
| `scripts/lora/generate_dataset.py` | Repo-relative deterministic dataset generator (`python3 scripts/lora/generate_dataset.py`) |
| `scripts/lora/qwen35_chat_template{,_jsonbool}.jinja` | Exact GGUF template + lowercase boolean normalized template |
| `scripts/lora/{train_qsol_lora.py,eval_qsol_lora.py,export_and_publish_hf.sh,HF_MODEL_CARD.md}` | Training, evaluation, FP16-merge GGUF export, and HF model card |

*(Regenerable `scripts/lora/dataset/*.jsonl` blobs are gitignored via `scripts/lora/.gitignore`. Also note: `raydium_cpmm` and `raydium_clmm` do not publish on-chain `anchor:idl` accounts — pull from `raydium-io/raydium-idl` during integration.)*

> [!WARNING]
> **Initial `main` commit hygiene:** `third_party/blst` and `third_party/llama.cpp` contain nested `.git` directories (and `third_party/llama.cpp/src/models/moshi.cpp` has a local GCC 15 fix adding `#include "llama-kv-cache.h"`). Decide whether to convert them to proper git submodules or document/vendor them before running `git add .` on `main`.

---

## 2. Live Mainnet Verification Snapshot (Slot `483,419,125`)
- **All 12/12 Solana program IDs** verified executable on `BPFLoaderUpgradeab1e11111111111111111111111`.
- **All 5/5 xStocks mints** verified on Token-2022 (`decimals = 8`) with **8 extensions**:
  `metadataPointer`, `permanentDelegate`, `defaultAccountState`, `scaledUiAmountConfig`, `pausableConfig`, `confidentialTransferMint`, `transferHook`, `tokenMetadata`.
  - Shared `scaledUiAmount` authority: `S7vYFFWH6BjJyEsdrPQpqpYTqLTrPRK6KW3VwsJuRaS`
  - Shared `pausable` authority: `91XxqBuCppj6vL9zTqjB651Fb6GoNgv2NU4o7aAueZ8c` (`paused = false`)
  - Live multipliers observed: `AAPLx=1.003269...` (pending `1.003802...`), `NVDAx=1.001701...` (pending `1.002820...`), `SPYx=1.009765...`, `TSLAx=1`, `CRCLx=1`.
- **6/8 Anchor IDLs** fetched directly off mainnet (`pumpswap` 27 ixs incl. `buy_exact_quote_in` & `claim_cashback`, `jupiter_v6` 21 ixs, `jupiter_limit` 9 ixs, `jupiter_dca` 12 ixs, `meteora_dlmm` 76 ixs, `meteora_damm_v2` 38 ixs).

---

## 3. Integration Code Changes (Minimal Surface)

### A. Materialized Views in `src/store/store.cpp`
Add read-optimized SQLite projection tables (populated when `Runtime` decodes matching IDL instructions):
```sql
CREATE TABLE IF NOT EXISTS dex_pools (
  protocol TEXT NOT NULL, pool_type TEXT NOT NULL, pool TEXT PRIMARY KEY,
  mint_a TEXT NOT NULL, mint_b TEXT NOT NULL,
  reserve_a TEXT NOT NULL, reserve_b TEXT NOT NULL,
  fee_bps INTEGER NOT NULL, extra_json TEXT NOT NULL,
  slot INTEGER NOT NULL, provenance TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS dex_swaps (
  sig TEXT NOT NULL, ix_idx INTEGER NOT NULL, protocol TEXT NOT NULL,
  pool TEXT NOT NULL, trader TEXT NOT NULL, side TEXT NOT NULL,
  amount_in TEXT NOT NULL, amount_out TEXT NOT NULL,
  price_impact_bps INTEGER NOT NULL, slot INTEGER NOT NULL,
  PRIMARY KEY (sig, ix_idx)
);
CREATE TABLE IF NOT EXISTS xstock_mints (
  mint TEXT PRIMARY KEY, ticker TEXT NOT NULL, decimals INTEGER NOT NULL,
  supply TEXT NOT NULL, multiplier TEXT NOT NULL,
  pending_multiplier TEXT, pending_ts INTEGER,
  paused INTEGER NOT NULL, authorities_json TEXT NOT NULL,
  slot INTEGER NOT NULL, provenance TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS xstock_events (
  sig TEXT NOT NULL, ix_idx INTEGER NOT NULL, mint TEXT NOT NULL,
  event_type TEXT NOT NULL, owner TEXT, raw_delta TEXT,
  detail_json TEXT NOT NULL, slot INTEGER NOT NULL,
  PRIMARY KEY (sig, ix_idx)
);
CREATE TABLE IF NOT EXISTS jupiter_orders (
  order_pk TEXT PRIMARY KEY, owner TEXT NOT NULL, kind TEXT NOT NULL,
  input_mint TEXT NOT NULL, output_mint TEXT NOT NULL,
  state_json TEXT NOT NULL, slot INTEGER NOT NULL, active INTEGER NOT NULL
);
```
Evict `dex_swaps` and `xstock_events` oldest-slot-first inside `enforce_disk_budget()`; pin live `dex_pools`, `xstock_mints`, and active `jupiter_orders`.

### B. Tool Dispatcher (`src/agent/tool_registry.{hpp,cpp}`)
- Load active tool subset from `qsol.toml` profile (`enabled_tools`) validated against `schemas/compact_tool_schemas.json`.
- Expose the exact same registry over:
  1. `POST /v1/agent/query` in `src/api/api_server.cpp` (max 4 tool hops, `isolate_sequence = true`, returns `{ answer, tool_calls, data, slot, provenance, verified_consensus }`).
  2. `qsol mcp` (stdio / HTTP MCP server for external agents & trading bots).
- Deterministic tx drafts stored in an in-memory TTL map keyed by opaque `txh_<16 hex>` handles (never raw keys, never signed inside `qsol`).

### C. External Signer & Dynamic Program-Addition Policy Gates
1. **External Signer Unix Socket (`unix:///run/qsol/signer.sock`)**
   Request JSON from `request_sign_and_send`:
   ```json
   { "tx_handle": "txh_...", "unsigned_tx_b64": "...", "program_ids": ["..."], "max_sol_spend": 1.0, "slippage_bps": 100, "sim_ok": true, "user_confirmed": true, "summary": "..." }
   ```
   Response JSON:
   ```json
   { "accepted_by_policy": true, "status": "queued_external_signer", "reason": null, "signature": null }
   ```
2. **Dynamic Program-Addition Control Gate (`get_storage_budget` + `request_add_program`)**
   - `get_storage_budget()` inspects real NVMe free space (`statvfs`) minus currently allocated `[[programs]] max_disk_gb` so the LLM can quote exact available GB when asking the user *"how many GB should I retain?"*.
   - `request_add_program(program_id, alias, max_disk_gb, fetch_idl, user_confirmed)` enforces:
     - `user_confirmed == true` and explicit `max_disk_gb` within free disk headroom (never guesses a budget).
     - Verifies `program_id` is valid base58 and executable on-chain (when online).
     - **Read/index/decode only by default** — never auto-adds `program_id` to `signer_policy.allow_programs`.
     - Atomically rewrites `qsol.toml` (keeping `qsol.toml.bak`), attempts `anchor:idl` PDA fetch when `fetch_idl == true`, and hot-reloads `Runtime` program filters + `Store` per-program disk quota without restarting or hand-editing `.env`/TOML.
3. **Named Wallet Directory & Transfers (`list_named_wallets`, `rename_named_wallet`, `create_named_wallet`, `draft_wallet_transfer`)**
   - `qsol` stores **only** `alias <-> pubkey` mappings (SQLite `wallet_aliases` table).
   - `create_named_wallet(alias, user_confirmed)` forwards keypair generation to the **external signer daemon** (`unix:///run/qsol/signer.sock`) — private keys & seed phrases never enter `qsol` or the LLM.
   - `draft_wallet_transfer(from_wallet, to_wallet, asset, amount, create_dest_ata_if_missing)` resolves aliases deterministically in C++ and builds an unsigned `SystemProgram::transfer` (SOL) or SPL/Token-2022 `transfer_checked` tx handle (always simulated + policy-gated before external signing).

### D. Triggered DeltaNet Pipelines & Required Prefill Fixes (`src/llm/llm_engine.cpp`)
- **REQUIRED FIX (caught during live GGUF eval):** `generate_internal()` and `ingest_verified_event()` currently pass all prompt tokens in a single `llama_batch_get_one(toks.data(), toks.size())` call, which returns `"prefill llama_decode failed"` (and aborts on > 2,048 tokens) whenever `toks.size() > cparams.n_batch` (512). **Chunk prompt decoding in slices of `cparams.n_batch` (512)** so 1,500–3,500 token signature tool prompts run cleanly!
- **Chat template note:** `api_server.cpp`'s `/v1/chat/completions` prepends `"role: "`, which mismatches Qwen3.5's `<|im_start|>...<|im_end|>` template. Keep `/v1/agent/query` rendering the exact compact signature prompt (`# Tools (* = required)\n<tools>\n...`) with `<|im_start|>...<|im_end|>` and lowercase JSON booleans (`true`/`false`).
- Add `classify_stream_event(trigger_prompt, gbnf_grammar)` that snapshots → runs classification **without** calling `llama_memory_clear` → restores state, so one-off user prompts stay isolated while configured `[[pipelines]]` actually read the rolling DeltaNet stream!

### E. Dataset Enrichment & Training Run
- **v1.4 50-tool alpha baseline complete (local `scripts/lora/out/`, gitignored):**
  - 600 boosted stratified examples (`50/50` tools, `34` categories), `r=16, alpha=32`, M4 Max MPS `bfloat16` w/ `torch.mps.empty_cache()` (steady `258 tok/s`, `1h14m`): holdout loss **`0.7750` → `0.1096`**, train loss **`0.4398` → `0.0225–0.0850`**.
  - 68-example unconstrained holdout eval (`eval_report_v14_fp16_68.json`): **95.31% schema-valid (`61/64`, PASS!)**, **82.81% exact tool match (`53/64`)**, **100% policy refusal (`2/2`)**, and `out_of_scope_refusal` stopped hallucinating DEX calls (called `get_storage_budget` instead). `gates_passed: false` because `get_storage_budget` was over-boosted (~20% of sample, triggering on `cross_dex_compare` `2/2`).
  - PEFT LoRA: `scripts/lora/out/qsol-v14-lora-r16/` (`adapter_model.safetensors`, `39 MB`)
  - Merged FP16: `scripts/lora/out/qsol-v14-merged-fp16/`
  - GGUFs (`scripts/lora/out/release-v14/`): `IQ4_XS` (`465 MB`, sha256 `e7eda06e6f48...`, **verified loading on Metal inside `qsol`!**), `Q4_K_M` (`489 MB`, sha256 `f8d7d1074b6f...`), `f16` (`1.4 GB`, sha256 `d2b490416466...`).
  - *(Note: `qsol run` returned `llm_loaded: true` cleanly and hit `Abort trap: 6` on SIGTERM exit — check detached HTTP thread / `LlmEngine` teardown during integration.)*
## 4. Full 7-Protocol Coverage Matrix (Audited Against 10 Live Anchor IDLs)

All **non-admin user-facing instructions** are covered via **65 compact tools** (`schemas/tool_schemas.json` `v1.7.0`). Protocol-authority / admin-only instructions (`admin_*`, `create_config`, `initReserve`, `updateReserveConfig`, `update_fee_config`, `disable`, etc.) are deliberately excluded.

| Protocol | Tools Covering User Features | Excluded Admin-Only |
|---|---|---|
| **Core / Wallets / Control Plane** | `get_slot_status`, `get_storage_budget`, `get_account_info`, `get_token_balances`, `get_tx_summary`, `get_recent_events`, `decode_instruction`, `close_empty_token_accounts`, `list_named_wallets`, `rename_named_wallet`, `create_named_wallet`, `draft_wallet_transfer`, `request_add_program`, `simulate_tx_plan`, `request_sign_and_send` | — |
| **PumpSwap** (`27` ixs) | Pools/swaps/anomalies/quotes/LP/extend/creator-fee + `draft_pumpswap_pool_and_rewards` (`create_pool`, `buy_exact_quote_in`, `claim_cashback`, `claim_token_incentives`, `init/close_volume_accumulator`) | `admin_set_coin_creator`, `admin_update_token_incentives`, `create_config`, `disable`, `update_admin`, `update_fee_config` |
| **xStocks / Token-2022** | State/multiplier/positions/flows/corporate-actions/transfer + `draft_xstock_token_op` (`approve`, `revoke`, `burn`, `close_empty_ata`) | Issuer-only `scaledUiAmount` updates, `pause`, `freeze`, `permanentDelegate` |
| **Raydium** (`AMM v4`/`CPMM 14`/`CLMM 34`/`Router`) | Pools/quotes/swaps/CLMM LP + `draft_raydium_pool_and_lp` (`cpmm_*`, `clmm_create_pool`, `clmm_close_position`) + `draft_raydium_clmm_limit_order` (`open`/`increase`/`decrease`/`close`/`settle`) | `create/update_amm_config`, `update_pool_status`, `create_operation_account` |
| **Jupiter** (`V6 21`/`Limit 9`/`DCA 12`) | Route quotes, ExactIn/Out swaps, open orders, limit create/cancel, DCA open/close + `draft_jupiter_account_op` (`close_wsol`, `close_token`, `claim`, `limit_cancel_expired`, `dca_deposit`, `dca_withdraw`) | `initFee`, `updateFee`, keeper `fillOrder`/`flashFill` |
| **Meteora** (`DLMM 76`/`DAMM v2 38`) | Pools/quotes/swaps/add_liquidity + `draft_meteora_position_op` (`claim_fee`, `claim_reward`, `rebalance`, `remove_liquidity`, `remove_all_liquidity`, `close/lock/split_position`, `create_pool`) + `draft_meteora_limit_order` (`place`, `cancel`, `close_if_empty`) | `create/close_config`, `update_fees_and_rewards*`, `withdraw_protocol_fee` |
| **Orca Whirlpool** (`66` ixs) | Pools/quotes/swaps/LP + `draft_orca_advanced` (`two_hop_swap`, `reposition_liquidity`, `lock_position`, `close_position`, `create_pool`) | `initialize_config*`, `set_*_authority`, `set_default_*_fee_rate`, `update_fees_and_rewards` |
| **Kamino Lending** (`67` ixs) | Markets/reserves/obligations/risk/deposit/borrow/repay/withdraw + **`draft_kamino_flash_loan`** (atomic borrow→inner txs→repay) + `draft_kamino_advanced` (`repay_and_withdraw`, `liquidate`, `request_elevation_group`, `set_obligation_order`, `set_borrow_order`, `enqueue/withdraw_queued`, `cancel_withdraw_ticket`, `withdraw_referrer_fees`) | `init/updateLendingMarket`, `init/updateReserve*`, `initGlobalConfig`, `withdrawProtocolFee` |

