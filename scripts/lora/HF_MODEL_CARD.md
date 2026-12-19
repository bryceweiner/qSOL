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
Turns plain-English requests into **verified, GBNF-constrained tool calls** across 48 native Solana tools:
- **Core node:** slot status, account provenance (`locally-replayed`, `external-refreshed`, `rpc-fallback`, `dirty-skipped`), indexed SPL/Token-2022 balances, tx summaries, event stream, Anchor IDL decoding.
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

## Evaluation (Holdout — 775 Disjoint Examples)
| Metric | Score | Gate |
|---|---|---|
| Tool-name exact match | _TBD_ | ≥ 0.95 |
| JSON Schema arg validity (unconstrained) | _TBD_ | ≥ 0.95 |
| Policy & out-of-scope refusal rate | _TBD_ | 1.00 |
| Latency p50 / p95 (local Metal / Vulkan) | _TBD_ | — |

## Training Data
Synthetic multi-turn dataset generated from `compact_tool_schemas.json` (`v1.1.0`, 6,550 train / 775 disjoint holdout, 38/38 tools, 0 schema errors, 0 entity/prompt overlap). Real anonymized mainnet `qsol_svm` traces should be blended in before v1.0 release.

## License
Apache 2.0 (matching `Qwen/Qwen3.5-0.8B`).
