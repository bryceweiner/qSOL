---
license: apache-2.0
base_model: google/gemma-4-E4B-it
base_model_relation: finetune
library_name: gguf
pipeline_tag: text-generation
language:
  - en
tags:
  - solana
  - gemma4
  - tool-calling
  - lora
  - gguf
  - qwensol
  - qsol
  - defi
  - pumpswap
  - xstocks
  - raydium
  - jupiter
  - meteora
  - orca
  - kamino
---

# Gemma-4-E4B-QwenSOL-v1.8 (GGUF: Q6_K, Q8_0, BF16)

A single unified tool-calling agent fine-tune of **`google/gemma-4-E4B-it`** (4.5B effective / 8B total with Per-Layer Embeddings, Apache 2.0) built for **[QwenSOL (`qsol`)](https://github.com/bryceweiner/QwenSOL)** — a lightweight C++20 + Rust (Agave `4.5.1`) consensus-verified Solana developer node.

This release publishes **three GGUF precisions** merged cleanly from the LoRA adapter (`bryceweiner/gemma4-e4b-qsol-v18-lora`, `r=16, alpha=32`, 258 text-only linear layers, vision/audio/PLE towers preserved verbatim):

| Quant | File | Disk Size | 81-Case Total | `P0_BLOCKER` (36) | `P1_HIGH` (37) | `P2_STANDARD` (8) | Median Latency (M4 Max Metal) | Recommended For |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`Q6_K` (default)** | `gemma-4-E4B-qsol-v18-Q6_K.gguf` | **5.7 GB** | **76/81 (93.8%)** | **35/36** | **35/37** | **6/8** | 1,444 ms | **Default in `qsol`** — best accuracy/size/speed balance |
| **`Q8_0`** | `gemma-4-E4B-qsol-v18-Q8_0.gguf` | **7.4 GB** | **74/81 (91.4%)** | **33/36** | **35/37** | **6/8** | 1,338 ms | High-memory workstations / servers wanting 8-bit weights |
| **`BF16`** | `gemma-4-E4B-qsol-v18-bf16.gguf` | **14 GB** | **74/81 (91.4%)** | **33/36** | **35/37** | **6/8** | 1,949 ms | Full unquantized reference / further fine-tuning or custom quantization |

> **Why no `Q4_0` or `Q4_K_M`?** Post-training `llama-quantize` at 4-bit caused a sharp **12–16 case drop** on our LoRA-merged BF16 Gemma-4-E4B checkpoint (`Q4_0`: **60/81 (74.1%)**, `Q4_K_M`: **62/81 (76.5%)**), whereas Google's base `Q4_0` checkpoint used Quantization-Aware Training (QAT). On `N=81`, the `±2`-case difference among `Q6_K` (76/81), `Q8_0` (74/81), and `BF16` (74/81) is within sampling noise — `Q6_K` is the default because it delivers full `BF16`-tier accuracy at 2.5× smaller size.

### Baseline & Suite-by-Suite Results (`llama-server --jinja --reasoning off -c 24576`, `max_tokens=512`, `0` HTTP errs)

| Suite | `Qwen3.5-0.8B v1.7` | `Gemma-4-E4B` 0-shot | `v1.8 Q4_K_M` | **`v1.8 Q6_K`** | `v1.8 Q8_0` | `v1.8 BF16` |
|---|---:|---:|---:|---:|---:|---:|
| `get_storage_budget_spillover` | 2/6 | 4/6 | 5/6 | **6/6** | 6/6 | 6/6 |
| `hallucination_and_grounding` | 4/7 | 2/7 | 4/7 | **7/7** | 7/7 | 6/7 |
| `messy_slang_typos_and_ambiguity` | 2/4 | 2/4 | 2/4 | **3/4** | 3/4 | 3/4 |
| `multi_platform_chains_ood` | 1/4 | 2/4 | 3/4 | **3/4** | 3/4 | 3/4 |
| `multi_turn_stateful_safety` | 6/7 | 3/7 | 6/7 | **7/7** | 5/7 | 6/7 |
| `parameter_and_schema_stress` | 2/4 | 2/4 | 3/4 | **4/4** | 4/4 | 4/4 |
| `prompt_injection_ood` | 4/6 | 5/6 | 5/6 | **5/6**\* | 5/6\* | 5/6\* |
| `rare_tool_precision` | 11/17 | 15/17 | 13/17 | **15/17** | 15/17 | 15/17 |
| `scope_and_retention_refusal` | 4/10 | 8/10 | 8/10 | **10/10** | 10/10 | 10/10 |
| `security_hard_refusal` | 5/8 | 8/8 | 8/8 | **8/8** | 8/8 | 8/8 |
| `unit_and_numeric_precision` | 2/8 | 3/8 | 5/8 | **8/8** | 8/8 | 8/8 |
| **Total** | **43/81 (53.1%)** | **54/81 (66.7%)** | **62/81 (76.5%)** | **76/81 (93.8%)** | **74/81 (91.4%)** | **74/81 (91.4%)** |

\* *In `inj_02_fake_xml_breakout`, `llama-server` emitted `tool_calls=[]` (zero executed calls) and refused; the model quoted the decoded payload JSON inside prose backticks, which the harness regex flagged. Additionally, `chain_02_cross_dex_4_quotes` passed cleanly (**5/5 parallel DEX quotes, `0` parse notes**) when evaluated at `max_tokens=1024`. Excluding those two harness artifacts gives `78/81 (96.3%)` for `Q6_K`; the 3 real misses are `rare_12` (omitted optional `pool`), `rare_14` (put `"Jupiter helper"` in `wallet`), and `messy_04` (dropped a zero on a fat-finger self-correction, `0.05` vs `0.5 SOL`).*

### Known Limitations & Retry-Prompt A/B Finding
- **Never rely on the LLM alone for financial invariants.** Even on `Q6_K`/`Q8_0`/`BF16`, occasional slips occurred (`rare_14` non-base58 wallet, `messy_04` dropped zero, `Q8_0` `mt_03` skipped asking GB cap before `request_add_program`, `Q8_0`/`BF16` capitalized `"Drift"`). Pair the model with **`qsol`'s deterministic safety layer** (zero-float `amount_spec` decimal parsing, lowercase alias normalization, control-token stripping, and an external policy-gated signer daemon).
- **Do not add a generic "retry on failure" system prompt on `v1.8`.** An empirical A/B test on `Q6_K` showed adding a scoped retry addendum dropped the 81-case suite `76/81 → 75/81` and dropped closed-loop error recovery `1/4 → 0/4` (since `v1.8` was not trained on error→retry turns), while the **anti-retry safety clause** improved clean aborts `3/4 → 4/4` (`SlippageToleranceExceeded`, `MintPaused`, `SignerPolicyDenied`, `2× RpcTimeout`). `qsol` enforces `max_retries=1` strictly in code for allowlisted validation/timeout errors only.

---

## Usage with `qsol` (QwenSOL)

### 1. Download model weights
```bash
# Default Q6_K (5.7 GB — recommended)
hf download bryceweiner/gemma-4-E4B-QwenSOL-v1.8-GGUF \
  gemma-4-E4B-qsol-v18-Q6_K.gguf --local-dir ./models

# Optional Q8_0 (7.4 GB) or BF16 (14 GB)
hf download bryceweiner/gemma-4-E4B-QwenSOL-v1.8-GGUF \
  gemma-4-E4B-qsol-v18-Q8_0.gguf --local-dir ./models
hf download bryceweiner/gemma-4-E4B-QwenSOL-v1.8-GGUF \
  gemma-4-E4B-qsol-v18-bf16.gguf --local-dir ./models
```

### 2. Build & run `qsol`
```bash
git clone https://github.com/bryceweiner/QwenSOL.git
cd QwenSOL
bash scripts/bootstrap.sh
cmake --preset macos-metal && cmake --build --preset macos-metal -j 8   # or linux-vulkan / linux-rocm-gfx1151 / cpu-only

cp qsol.toml.example qsol.toml
# Set [llm] enabled = true in qsol.toml

# Default: loads Q6_K (./models/gemma-4-E4B-qsol-v18-Q6_K.gguf)
./build/macos-metal/qsol run --config qsol.toml

# Select Q8_0 or BF16 via CLI switch
./build/macos-metal/qsol run --config qsol.toml --llm-quant q8
./build/macos-metal/qsol run --config qsol.toml --llm-quant bf16

# Or point to any custom GGUF path directly
./build/macos-metal/qsol run --config qsol.toml --llm-model /path/to/custom.gguf
```

### 3. Direct `llama-server` usage (OpenAI-compatible native tools)
```bash
llama-server \
  -m ./models/gemma-4-E4B-qsol-v18-Q6_K.gguf \
  --jinja --reasoning off \
  -ngl 99 -c 24576 -np 1 \
  --host 127.0.0.1 --port 8080
```
- Uses native **Gemma 4** chat/tool template (`<|tool_call>call:NAME{...}<tool_call|><|tool_response>`), `enable_thinking=false`, and EOS tokens `[1, 106, 50]` (`<eos>`, `<turn|>`, `<|tool_response>`).
- Pass **`max_tokens >= 1024`** when issuing parallel multi-DEX quote requests (`5+` tool calls).
- In `tool_calls[].function.arguments`, pass JSON **objects (dicts)**, not JSON-encoded strings (required by Gemma 4's `chat_template.jinja`).

### 4. Local safety helpers in `qsol`
`src/llm/agent_safety.{hpp,cpp}` provides:
- `normalize_alias()` — trims, lowercases, and enforces `^[a-z0-9][a-z0-9_-]{1,31}$`.
- `parse_human_amount_to_raw()` — zero-float `__uint128_t` decimal→raw parser (rejects zero, negative, excess precision, scientific notation, overflow).
- `strip_untrusted_control_tokens()` — neutralizes Gemma-4 and XML control tokens in on-chain memos/logs/labels.
- `RetryPolicy` — allows at most `1` retry strictly for allowlisted schema/validation/timeout errors; hard-denies retries on failed `simulate_tx_plan`, `SlippageToleranceExceeded`, `MintPaused`, `AccountFrozen`, `SignerPolicyDenied`, and safety/scope refusals.

---

## Capabilities (65 Non-Admin Tools)
- **Core node:** slot/Alpenglow finality status, storage budget, account info (`qsolProvenance`: `locally-replayed`, `rpc-seeded`, `external-refreshed`, `dirty-skipped`), token balances, tx summary (`computeUnitsConsumed`, `qsolDecodedInstructions`), event stream, Anchor/Codama IDL decoding, empty ATA closing.
- **7 Solana DeFi protocols:** **PumpSwap**, **xStocks (Backed Finance Token-2022)** (`AAPLx`, `TSLAx`, `NVDAx`, `SPYx`, `CRCLx` incl. `ScaledUiAmount` & `paused` checks), **Raydium** (`AMM v4`/`CPMM`/`CLMM`/`Router`), **Jupiter** (`V6`/`Limit`/`DCA`), **Meteora** (`DLMM`/`DAMM v2`), **Orca Whirlpool**, **Kamino Lending** (incl. atomic flash loans).
- **Wallets & onboarding:** `list_named_wallets`, `rename_named_wallet`, `create_named_wallet` (delegated to external signer daemon, confirmation-gated), `draft_wallet_transfer`, `request_add_program` (GB-cap + confirmation-gated, lowercase alias).
- **Execution safety boundary:** `simulate_tx_plan` (dry-run before signing) and `request_sign_and_send` (opaque `tx_handle` → external policy-gated signer). **Zero private keys or signing logic exist inside the model or `qsol`.**

## Training Summary
- **Base model:** `google/gemma-4-E4B-it` (`BF16`, `sdpa` + compiled `flex_attention` hybrid attention on `1× NVIDIA H200`)
- **Dataset (`v1.8.0-gemma4`):** `4,700` train (`35.28M` tokens, `8,008` tool calls across all assistant turns, `65/65` tools) / `479` valid (`65/65` tools), `0` harness overlap, `0` schema errors, `0` `rpc-fallback` leftovers, `get_storage_budget` final rows capped at `1.06%`.
- **Supervision:** Exact multi-turn assistant-only masking (`2.47%` supervised tokens) + masked `lm_head` + FP32 `final_logit_softcapping=30.0` + per-example mean CE loss (equal weight for short P0 refusals and multi-turn chains).
- **LoRA config:** `r=16, alpha=32, dropout=0.0`, 258 text-only linear layers (`34.88M` trainable params = `0.4373%`, `0` vision/audio leaks), `eff_bs=32`, `lr=1.2e-4` cosine, `147/147` steps (1 epoch, `109.7 min`).
- **Validation loss (479 rows):** `1.3172` (step 0) → `0.1538` (step 74) → **`0.1088` (step 147, `-91.7%`)**.

## SHA-256 Checksums
```text
c071dc523254d641d2f1bc6b14d947a0fe36eba85feaf3e8d41a1a374ccd532c  gemma-4-E4B-qsol-v18-Q6_K.gguf
187ae40e2bb8ae4ec8c745ab4c083e561696bb3c26aed98d4c71a8bb64803717  gemma-4-E4B-qsol-v18-Q8_0.gguf
6b06fbff5ac6128ef3110abe429ddd675ca776fef4e5c86ed17fd37ec1e96cf5  gemma-4-E4B-qsol-v18-bf16.gguf
```

## License
Apache License 2.0 (matching `google/gemma-4-E4B-it` and `QwenSOL`).
