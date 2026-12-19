# Contributing to QwenSOL

Thanks for contributing to QwenSOL!

## Local Development Setup

1. Install prerequisites:
   - C++20 compiler (Clang 16+ or GCC 13+), CMake 3.24+, Ninja
   - Rust toolchain pinned in `rust-toolchain.toml` (`1.99.1`)
   - OpenSSL and SQLite3 development libraries
2. Fetch pinned third-party dependencies (`blst`, `llama.cpp`) and apply local patches:
   ```bash
   bash scripts/bootstrap.sh
   ```
3. Build and run tests:
   ```bash
   # Choose one preset: macos-metal | linux-vulkan | linux-rocm-gfx1151 | linux-cuda | cpu-only
   cmake --preset cpu-only && cmake --build --preset cpu-only -j
   ctest --preset cpu-only --output-on-failure
   cargo test --manifest-path crates/qsol-svm/Cargo.toml
   ```

## Pull Request Guidelines

- Keep changes focused and minimal; match the surrounding C++20 and Rust conventions.
- Run both `ctest` and `cargo test` before opening a PR (and `bash -n scripts/*.sh` if editing shell scripts).
- Add or update tests in `tests/qsol_tests.cpp` or `crates/qsol-svm` for behavioral changes.
- Never commit secrets, private keys, local configs (`qsol.toml`), runtime databases, or `.gguf` weights.
- Consensus changes must preserve strict verification before disk writes or LLM ingestion.

## Licensing

By submitting a pull request, you agree that your contributions will be licensed under the [Apache License 2.0](LICENSE).
