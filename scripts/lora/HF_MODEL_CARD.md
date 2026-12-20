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
- **v1.4 (50 tools):**
  - `qsol-v14-lora-r16/adapter_model.safetensors` (`39 MB`)
  - `release-v14/Qwen3.5-0.8B-QwenSOL-IQ4_XS.gguf` (`465 MB`, sha256 `e7eda06e6f48...`, **verified loading on Metal inside `qsol`**)
  - `release-v14/Qwen3.5-0.8B-QwenSOL-Q4_K_M.gguf` (`489 MB`, sha256 `f8d7d1074b6f...`)
  - `release-v14/Qwen3.5-0.8B-QwenSOL-f16.gguf` (`1.4 GB`, sha256 `d2b490416466...`)
- **v0.1 (48 tools, prior baseline):** `qsol-lora-r16/` and `release/`.
- Requires `llama.cpp` commit `>= 8f3abefc` (fused 284-tensor Qwen3.5 layout: `ssm_beta_alpha`, `attn_qkv_gate`).

## License
Apache 2.0 (matching `Qwen/Qwen3.5-0.8B`).
