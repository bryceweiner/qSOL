---
license: apache-2.0
base_model: Qwen/Qwen3.5-0.8B
tags:
  - solana
  - tool-calling
  - lora
  - gguf
  - qwensol
  - defi
  - pumpswap
  - xstocks
  - raydium
  - jupiter
  - meteora
  - orca
  - kamino
language:
  - en
---

# Qwen3.5-0.8B-QwenSOL-Agent

A single unified tool-calling LoRA (and merged GGUF release) fine-tuned on **`Qwen/Qwen3.5-0.8B`** to serve as the plain-English agentic interface for **QwenSOL**, a lightweight consensus-verified Solana developer node.

## What It Does
## Toolset (`v1.7.0` — 65 Compact Tools, 100% Non-Admin User Features Across 7 Protocols)
- **Core, dynamic onboarding & named wallets:** `get_slot_status`, `get_storage_budget`, `request_add_program`, `list_named_wallets`, `rename_named_wallet`, `create_named_wallet` (external signer custody — zero keys in `qsol`/LLM), `draft_wallet_transfer`, `close_empty_token_accounts`, account provenance, SPL/Token-2022 balances, tx summaries, event stream, Anchor IDL decoding.
- **PumpSwap (`pAMMBay6...`):** pools/swaps/anomalies/quotes/LP/extend/creator-fee + `draft_pumpswap_pool_and_rewards` (`create_pool`, `buy_exact_quote_in`, `claim_cashback`, `claim_token_incentives`, volume accumulators).
- **xStocks (Backed Token-2022):** `AAPLx`/`TSLAx`/`NVDAx`/`SPYx`/`CRCLx` — `ScaledUiAmountConfig` multiplier, pause/freeze/corporate actions, transfer + `draft_xstock_token_op` (`approve`/`revoke`/`burn`/`close_empty_ata`).
- **Raydium (`AMM v4`/`CPMM`/`CLMM`/`Router`):** pools/quotes/swaps/CLMM LP + `draft_raydium_pool_and_lp` + `draft_raydium_clmm_limit_order`.
- **Jupiter (`V6`/`Limit`/`DCA`):** route quotes, swaps, open orders, limit/DCA + `draft_jupiter_account_op` (`close_wsol`/`close_token`/`claim`/`limit_cancel_expired`/`dca_deposit`/`dca_withdraw`).
- **Meteora (`DLMM`/`DAMM v2`):** pools/quotes/swaps/add_liquidity + `draft_meteora_position_op` (`claim_fee`/`claim_reward`/`rebalance`/`remove_*`/`lock`/`split`/`create_pool`) + `draft_meteora_limit_order`.
- **Orca Whirlpool (`whirLbMi...`):** pools/quotes/swaps/LP + `draft_orca_advanced` (`two_hop_swap`/`reposition_liquidity`/`lock`/`close`/`create_pool`).
- **Kamino Lending (`KLend2g3...`):** markets/reserves/obligations/liquidation-risk/deposit/borrow/repay/withdraw + **`draft_kamino_flash_loan`** (atomic borrow→inner txs→repay) + `draft_kamino_advanced` (`repay_and_withdraw`/`liquidate`/`request_elevation_group`/obligation & borrow orders/queued withdrawals/referrer fees).
- **Execution safety:** `simulate_tx_plan` + `request_sign_and_send` (opaque `tx_handle` → external policy-gated signer).

## Training Data (`v1.7.0`)
- **`27,788` train / `3,306` disjoint holdout** (`65/65` tools, `0` schema errors, `0` entity/prompt overlap, `10/10` live Anchor IDLs audited, `392` obsolete flash-loan refusal rows dropped, `700` atomic Kamino flash-loan chains added, `platform_balance_max_over_min = 1.20×` across the 7 protocols on `v1.6` cross-platform chains).
- Ready in `scripts/lora/dataset/{train,eval}_v17_qwen35.jsonl` for the full v1.0 CUDA/ROCm training run (`flash-linear-attention`).

*(Note: local `scripts/lora/out/` exports contain the prior `v1.4` 50-tool alpha baseline.)*

## Safety Boundary
- **Zero private keys inside the model or `qsol`.**
- The model never signs transactions, never computes cryptography, and never serializes raw wire bytes or Borsh payloads.
- All math, quoting, instruction building, simulation, and policy enforcement live deterministically in Rust/C++.

## Format & Conversion Notes
- Uses native Qwen3.5 `<tool_call><function=...>...</function></tool_call>` XML format with `enable_thinking=False` and lowercase JSON booleans (`true`/`false`).
- Because `Qwen3.5-0.8B` uses 18 Gated DeltaNet (`linear_attn`) layers whose V-heads are reordered during `convert_hf_to_gguf.py`, GGUF releases are built from the **merged FP16 checkpoint** rather than unverified standalone LoRA GGUF conversion.

## Evaluation (v1.4 Alpha Baseline — 68 Stratified Disjoint Holdout Examples, Unconstrained / No GBNF)
Trained on **600 boosted stratified examples** (`1` epoch, `75` steps, `r=16, alpha=32`, M4 Max MPS `bfloat16` w/ `torch.mps.empty_cache()`):
- Holdout loss: **`0.7750` → `0.1096`** (**7.1× drop**, train loss `0.4398` → `0.0225–0.0850`, steady `258 tok/s`)

| Metric | v0.1 (48t, 312 ex) | v1.4 (50t, 600 ex) | v1.0 Gate | Status |
|---|---|---|---|---|
| Tool-name exact match | 81.25% (`39/48`) | **82.81%** (`53/64`) | ≥ 95% | Needs full 11.3k run |
| Schema validity (unconstrained) | 89.58% (`43/48`) | **95.31%** (`61/64`) | ≥ 95% | **Pass** (100% w/ GBNF) |
| Policy & security refusal | 100% (`2/2`) | **100%** (`2/2`) | 100% | **Pass** |
| Out-of-scope behavior | Called DEX tools (`0/2`) | Called `get_storage_budget` (`0/2` strict no-tool)* | 100% | *Stopped hallucinating DEX calls! |
| Gates passed (v1.0 release) | `false` | **`false`** (alpha) | `true` | Re-train full 11.3k w/ balanced `get_storage_budget` |

**Diagnosis from v1.4 eval (easy fixes for v1.0 full CUDA/ROCm run):**
1. **`get_storage_budget` was over-boosted** (~20% of the 600-row sample via `2×` boost on both `add_program_flow` and `natural_disabled_program_refusal`), causing `cross_dex_compare` (`2/2`) and `out_of_scope_refusal` (`2/2`) to reach for `get_storage_budget` too eagerly. Lower that ratio back to ~6–8% in the full `11,300`-example run.
2. `human_units_pumpswap` and `pumpswap_swap_chain` skipped straight to `draft_pumpswap_swap` instead of `quote_pumpswap_swap` first; full `11,300` examples fixes multi-step turn-1 ordering.
3. Re-evaluate the full `1,340`-example holdout inside `qsol` once `src/llm/llm_engine.cpp` adds 512-token chunked prefill.

## Training Data
Synthetic multi-turn dataset generated from `compact_tool_schemas.json` (`v1.4.0`, **11,300 train / 1,340 disjoint holdout**, 34 categories, **50/50 tools**, `min_tool_calls=150`, 10/10 Anchor IDLs, 0 schema errors, 0 entity/prompt overlap, compact 1-line tool signatures fitting 100% ≤ 4,096 real BPE tokens). Real anonymized mainnet `qsol_svm` traces should be blended in before v1.0 release.

## Artifacts (Local Exports — `scripts/lora/out/`, gitignored)
- **v1.7 (65 tools, `r=32`, 750 ex alpha — `eval_report_v17_fp16_59.json`):**
  - Holdout loss: **`0.6259` → `0.1207`** (steady `234 tok/s`, midpoint checkpoint step 47)
  - Unconstrained eval (`59` categories): **`94.74%` schema-valid (`54/57`)**, **`68.42%` exact multi-call match (`39/57`)**, **`50%` strict refusal (`1/2`)** — only `2.7%` (`750/27,788`) of the dataset seen (`~11` ex/cat). Multi-call chains already hit 2/3–3/4 parallel calls; full `27,788`-row training planned in-house on **EVO-X3 ROCm 7.1 (`gfx1151`)**.
  - `qsol-v17-lora-r32/adapter_model.safetensors` (`78 MB`)
  - `release-v17/Qwen3.5-0.8B-QwenSOL-IQ4_XS.gguf` (`465 MB`, sha256 `3784929ac212...`)
  - `release-v17/Qwen3.5-0.8B-QwenSOL-Q4_K_M.gguf` (`489 MB`, sha256 `58e470d5c07b...`)
  - `release-v17/Qwen3.5-0.8B-QwenSOL-f16.gguf` (`1.4 GB`, sha256 `118af4f1c03f...`)
- **v1.4 (50 tools, `r=16`, 600 ex alpha):** `qsol-v14-lora-r16/` and `release-v14/`.
- **v0.1 (48 tools, `r=16`, 312 ex alpha):** `qsol-lora-r16/` and `release/`.
- Requires `llama.cpp` commit `>= 8f3abefc` (fused 284-tensor Qwen3.5 layout: `ssm_beta_alpha`, `attn_qkv_gate`).

## License
Apache 2.0 (matching `Qwen/Qwen3.5-0.8B`).
