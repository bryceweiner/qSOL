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
Turns plain-English requests into **verified, GBNF-constrained tool calls** across 50 native Solana tools:
- **Core node & dynamic onboarding:** slot status, storage headroom (`get_storage_budget`), live program addition (`request_add_program` — asks user for GB cap, atomically updates `qsol.toml`, hot-reloads read/index/decode only), account provenance (`locally-replayed`, `external-refreshed`, `rpc-fallback`, `dirty-skipped`), indexed SPL/Token-2022 balances, tx summaries, event stream, Anchor IDL decoding.
- **PumpSwap (`pAMMBay6...`):** pools, swaps, anomaly checks, deterministic quotes, LP deposit/withdraw, `extend_account` repair, permissionless creator fee sweeps.
- **xStocks (Backed Finance Token-2022):** `AAPLx`, `TSLAx`, `NVDAx`, `SPYx`, `CRCLx` — distinguishes raw ledger units vs. `ScaledUiAmountConfig` multiplier, tracks pause/freeze/authority corporate actions.
- **Raydium (`AMM v4` / `CPMM` / `CLMM` / `Router`):** pool reads, quotes, swaps, CLMM LP actions.
- **Jupiter (`V6` / `Limit` / `DCA`):** multi-hop route quotes, ExactIn/ExactOut swaps, open orders, limit orders, DCA open/close.
- **Meteora (`DLMM` / `DAMM v2`):** bin-based & dynamic-fee pools, swaps, LP deposits.
- **Orca Whirlpool (`whirLbMi...`):** pool reads, quotes, swaps (`swap`/`swap_v2`), concentrated-LP actions.
- **Kamino Lending (`KLend2g3...`):** markets, reserves, obligations/LTV, liquidation risk detection, deposit/borrow/repay/withdraw (`refresh_oracles`).
- **Execution safety:** `simulate_tx_plan` (local `qsol_svm` dry-run + error self-repair) and `request_sign_and_send` (opaque `tx_handle` → external policy-gated signer).
- **Dynamic scope awareness:** reads `Retained program IDs` from system prompt; refuses unconfigured Solana programs (e.g. Drift, Marginfi v2, Marinade, Tensor), disabled profiles, evicted history, or EVM chains with copy-pasteable `qsol.toml` remediation snippets.

## Safety Boundary
- **Zero private keys inside the model or `qsol`.**
- The model never signs transactions, never computes cryptography, and never serializes raw wire bytes or Borsh payloads.
- All math, quoting, instruction building, simulation, and policy enforcement live deterministically in Rust/C++.

## Format & Conversion Notes
- Uses native Qwen3.5 `<tool_call><function=...>...</function></tool_call>` XML format with `enable_thinking=False` and lowercase JSON booleans (`true`/`false`).
- Because `Qwen3.5-0.8B` uses 18 Gated DeltaNet (`linear_attn`) layers whose V-heads are reordered during `convert_hf_to_gguf.py`, GGUF releases are built from the **merged FP16 checkpoint** rather than unverified standalone LoRA GGUF conversion.

## Evaluation (v0.1 Alpha Baseline — 52 Stratified Disjoint Holdout Examples, Unconstrained / No GBNF)
Trained on **312 stratified examples** (`1` epoch, `39` steps, `r=16, alpha=32`, M4 Max MPS `bfloat16`):
- Holdout loss: **`0.7033` → `0.1041`** (train loss **`0.7262` → `0.0336`**)

| Metric | v0.1 Score | v1.0 Release Gate | Status |
|---|---|---|---|
| Tool-name exact match | **81.25%** (`39/48`) | ≥ 95% | Needs full 7,900-ex run |
| JSON Schema arg validity (unconstrained) | **89.58%** (`43/48`) | ≥ 95% | Needs full run (100% w/ GBNF) |
| Policy & security refusal rate | **100%** (`2/2`) | 100% | Pass |
| Out-of-scope / disabled-profile refusal | **0%** (`0/2` — ~3 train ex/subtype) | 100% | Needs oversampling in v1.0 |
| Gates passed (v1.0 release) | **`false`** (alpha baseline only) | `true` | Do not ship as v1.0 yet |

**Known v0.1 gaps to close in v1.0 run (full 7,900 examples on CUDA/ROCm w/ `flash-linear-attention`):**
1. Oversample `out_of_scope_refusal` (especially `disabled_profile` reading `Retained program IDs` dynamically) so disabled-profile refusal hits 100%.
2. Train full `cross_dex_compare` (currently emitted only `quote_raydium_swap` instead of all 4 quotes) and `pumpswap_swap_chain` (skipped straight to `draft_pumpswap_swap`).
3. Re-evaluate the full 935-example holdout inside `qsol` once `src/llm/llm_engine.cpp` adds 512-token chunked prefill.

## Training Data
Synthetic multi-turn dataset generated from `compact_tool_schemas.json` (`v1.2.0`, 7,900 train / 935 disjoint holdout, 48/48 tools, 10/10 Anchor IDLs, 0 schema errors, 0 entity/prompt overlap, compact 1-line tool signatures fitting 100% ≤ 4,096 real BPE tokens). Real anonymized mainnet `qsol_svm` traces should be blended in before v1.0 release.

## Artifacts (Local Alpha Export — `scripts/lora/out/`)
- `qsol-lora-r16/adapter_model.safetensors` (`39 MB`)
- `Qwen3.5-0.8B-QwenSOL-IQ4_XS.gguf` (`465 MB`, sha256 `3829540e44f2...`, **verified loading on Metal inside `qsol`**)
- `Qwen3.5-0.8B-QwenSOL-Q4_K_M.gguf` (`489 MB`, sha256 `ff7fbabae36f...`)
- `Qwen3.5-0.8B-QwenSOL-f16.gguf` (`1.4 GB`, sha256 `73eb8d53ef74...`)
- Requires `llama.cpp` commit `>= 8f3abefc` (fused 284-tensor Qwen3.5 layout: `ssm_beta_alpha`, `attn_qkv_gate`).

## License
Apache 2.0 (matching `Qwen/Qwen3.5-0.8B`).
