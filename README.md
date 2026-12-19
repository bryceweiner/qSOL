# QwenSOL

A lightweight **C++20 + Rust (Agave `4.5.1`)** Solana developer node with an embedded **`Qwen3.5-0.8B`** (`llama.cpp`, Gated DeltaNet) engine and a self-hostable stateless proof-carrying relay (**`qsol-relay`**).

QwenSOL keeps only the programs, PDAs, and `spl-token-owner` accounts you configure, bounded by a hard `max_disk_gb` cap in SQLite WAL, while verifying consensus proofs before state hits disk or the LLM.

## Highlights

- **Tiny footprint:** Runs comfortably around ~540–650 MiB RAM for `qsol` (including `Qwen3.5-0.8B-IQ4_XS` loaded on GPU) plus ~240–260 MiB for `qsol-relay`, instead of hundreds of GB for a full validator.
- **Hard consensus gate:** Unverified or malformed packets are dropped before storage or tokenization.
- **App-scoped local replay (`crates/qsol-svm`):** Narrow C ABI wrapping exact **Agave `4.5.1`** crates — legacy, `v0` (ALT-resolved), and `v1` (`SIMD-0385`), `sBPF v0..v3` execution, top-level write-lock extraction, and Anchor/Codama IDL decoding (no RocksDB).
- **Standalone CRDS gossip + Turbine relay (`qsol-relay`):** Built-in Agave `4.5.1` CRDS gossip leaf client, `serveRepair` peer recovery, UDP shred batch-drain (`32 MiB` `SO_RCVBUF`), and bounded async per-client TCP/TLS queues prioritizing `slot_cert` frames.
- **Embedded `Qwen3.5-0.8B` (`qsol-llm`):** Native `llama.cpp` across **Metal** (macOS), **Vulkan** (Linux AMD/Intel/NVIDIA), optional **ROCm/HIP (`gfx1151`)**, best-effort **CUDA**, and **CPU**, with grammar-constrained JSON extraction (`/v1/extract`) and explicit Gated DeltaNet sequence snapshot/restore to prevent cross-request bleed.
- **Drop-in RPC & PubSub:** Solana JSON-RPC (`:8899`), WebSocket PubSub (`:8900`), and HTTP/AI/NDJSON stream API (`:18090`), plus `qsol diff` for live parity comparison against a reference RPC.

## Architecture

| Component | Path | Responsibility |
|---|---|---|
| `qsol-svm` | `crates/qsol-svm` | Staticlib (`libqsol_svm.a`) wrapping Agave `4.5.1` (`solana-svm`, `solana-transaction 6.0`, `solana-message 6.0`, `solana-bls-signatures 4.1`, `agave-votor-messages 4.5.1`, `agave-shred-wire-format 4.5.1`, `reed-solomon-erasure 6.0.0`, `solana-entry 4.5.1`). |
| `qsol-consensus` | `src/consensus` | `blst` BLS12-381 `BlockFinalizationCert` verification (80% 1-round / 60%+60% 2-round, `Base2` bitmap with trailing-zero trimming), domain-separated Merkle shred proofs (`32B` leader-signed root, `20B` truncated internal nodes), Ed25519 leader checks, `SlotGapDetector`. |
| `qsol-store` | `src/store` | SQLite WAL (`auto_vacuum = INCREMENTAL`) with hard `max_disk_gb` eviction (oldest-slot-first + `incremental_vacuum`), `spl-token-owner` secondary index, provenance tags, 4,096-slot in-RAM hot ring, and `require_mountpoint` guard. |
| `qsol-runtime` | `src/runtime` | Consensus gate, exact Sealevel top-level write-lock dirty detection, immediate batched `getMultipleAccounts` refresh on dirty external accounts, and `--strict-offline` mode. |
| `qsol-relay` | `src/relay`, `src/cli/qsol_relay_main.cpp` | Stateless proof-carrying relay (TCP / TCP+TLS), standalone CRDS gossip leaf client (`CrdsFilter`, `ContactInfo` v2), `serveRepair` ping/pong + deduped repair loop, and `DirtyWriteAlert` fan-out. |
| `qsol-api` | `src/api` | Solana JSON-RPC (incl. batch arrays, `jsonParsed` SPL/Token-2022 mint decimals, mixed cache hit+miss merging), WebSocket PubSub, HTTP/AI/SSE streams, and zero-overhead `AccessGate` / `MeteringSink` seams (zero signing keys in `qsol`). |
| `qsol-llm` | `src/llm` | `llama.cpp` runtime for `Qwen3.5-0.8B` (18 Gated DeltaNet + 6 Gated Attention layers), rolling KV eviction, async ingestion worker with query priority, and GBNF structured output. |
| `qsol-diff` | `src/diff` | Side-by-side RPC parity checker (`qsol diff --ref ... --qsol ...`). |

## Prerequisites

- C++20 compiler (Clang 16+ or GCC 13+), CMake 3.24+, Ninja
- Rust toolchain `1.99.1` (pinned via `rust-toolchain.toml`)
- OpenSSL and SQLite3 development headers
- Optional: `Qwen3.5-0.8B-IQ4_XS.gguf` placed under `./models/` (or configured path in `qsol.toml`) to enable `qsol-llm` and the live LLM test

## Quickstart

1. **Fetch pinned dependencies (`blst`, `llama.cpp`) and apply local patches:**

   ```bash
   bash scripts/bootstrap.sh
   ```

2. **Build and run tests:**

   ```bash
   # macOS Apple Silicon (Metal)
   cmake --preset macos-metal && cmake --build --preset macos-metal -j 8
   ctest --preset macos-metal --output-on-failure

   # Linux (Vulkan)
   cmake --preset linux-vulkan && cmake --build --preset linux-vulkan -j "$(nproc)"
   ctest --preset linux-vulkan --output-on-failure

   # Linux (ROCm/HIP gfx1151, requires /opt/rocm)
   cmake --preset linux-rocm-gfx1151 && cmake --build --preset linux-rocm-gfx1151 -j "$(nproc)"

   # Best-effort CUDA / Portable CPU
   cmake --preset linux-cuda
   cmake --preset cpu-only && cmake --build --preset cpu-only -j "$(nproc)"
   ctest --preset cpu-only --output-on-failure

   # Rust SVM & shred tests
   cargo test --manifest-path crates/qsol-svm/Cargo.toml
   ```

3. **Configure and run:**

   ```bash
   cp qsol.toml.example qsol.toml
   # Edit watched [[programs]], optional [[indexes.spl_token_owners]], rpc_fallback, and [llm]
   ./build/linux-vulkan/qsol-relay \
     --listen 127.0.0.1:9443 \
     --turbine-udp-port 8100 \
     --gossip-port 8101 \
     --entrypoint entrypoint.mainnet-beta.solana.com:8001 \
     --rpc-bootstrap https://api.mainnet-beta.solana.com \
     --state-dir ./qsol-data/relay \
     --shred-version 50093

   ./build/linux-vulkan/qsol run --config qsol.toml
   ```

4. **Check live RPC parity against a reference endpoint:**

   ```bash
   qsol diff \
     --ref https://api.mainnet-beta.solana.com \
     --qsol http://127.0.0.1:8899 \
     --account <PUBKEY> \
     --owner <SPL_OWNER_PUBKEY>
   ```

## Linux systemd Deployment

```bash
bash scripts/install-linux.sh --preset linux-vulkan --data-dir /var/lib/qsol
sudo nano /etc/qsol/qsol.toml
sudo systemctl enable --now qsol-relay.service qsol.service
```

Both `deploy/qsol.service` and `deploy/qsol-relay.service` run as an unprivileged `qsol` user (`ProtectSystem=strict`, `NoNewPrivileges=true`), wait for `network-online.target` and the configured data mountpoint (`RequiresMountsFor=`), and order `qsol.service` after `qsol-relay.service`.

## Configuration Notes

- **Dedicated data volumes:** Set `require_mountpoint = true` under `[storage]` when storing SQLite WAL data on an external or secondary disk so `qsol` refuses to fill `/` if the volume is unmounted.
- **SQLite WAL:** Do not place `storage.path` on `vfat` / `exFAT`; use `ext4`, `xfs`, `btrfs`, or APFS.
- **Billing extension point:** `[billing]` reserves zero-overhead `AccessGate` / `MeteringSink` interfaces for external metering or `x402` sidecars. Today `mode = "none"` is the only active mode, and `qsol` holds zero signing keys.
- **ROCm/HIP:** When running the `linux-rocm-gfx1151` preset, set `ROCBLAS_USE_HIPBLASLT=1` (already configured in `deploy/qsol.service`).

## Observed Measurements

- **macOS Apple Silicon (`macos-metal`, `Qwen3.5-0.8B-IQ4_XS.gguf`, 470 MiB):**
  - Model load: `465 ms` warm (`6,065 ms` cold shader compile)
  - DeltaNet + KV snapshot: `19.69 MiB` — bit-identical across rejected unverified inputs and isolated queries
  - GBNF structured JSON (`/v1/extract`): `13` tokens in `294 ms`
  - Peak RSS: `829.95 MiB` warm (`848.8 MiB` cold)
- **Linux AMD Radeon RADV (`linux-vulkan`, live mainnet soak):**
  - Steady-state memory: `~541 MiB` (`qsol`) + `~253 MiB` (`qsol-relay`)
  - Live lag vs `api.mainnet-beta.solana.com`: `-1` to `-6` slots (`0` block-height drift after ~1 hour soak)
  - Replay / consensus: `44,553 / 44,553` local replays, `0` consensus rejections, `0` UDP drops on `:8100`/`:8101`

## Security

See [SECURITY.md](SECURITY.md) for vulnerability reporting and hardening notes.

## Contributing & License

Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).

Licensed under the [Apache License 2.0](LICENSE). Third-party notices are listed in [NOTICE](NOTICE).
