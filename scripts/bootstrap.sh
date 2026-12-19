#!/usr/bin/env bash
set -euo pipefail

# Fetches pinned third-party C/C++ dependencies for QwenSOL and applies local patches.
# Keeps third_party/blst and third_party/llama.cpp out of git tracking so worktrees stay clean.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
THIRD_PARTY="${ROOT_DIR}/third_party"
PATCH_FILE="${THIRD_PARTY}/patches/llama-cpp-moshi-kv-cache.patch"

BLST_URL="https://github.com/supranational/blst.git"
BLST_SHA="f470aede9ae833d20d7e32ef65290b1c6baa42e8"

LLAMA_URL="https://github.com/ggml-org/llama.cpp.git"
LLAMA_SHA="8f3abefc738d5bd2a69160ec861281716094ece5"

fetch_pinned() {
  local dest="$1"
  local url="$2"
  local sha="$3"
  local name="$4"

  if [[ -d "${dest}/.git" ]]; then
    local cur
    cur="$(git -C "${dest}" rev-parse HEAD 2>/dev/null || true)"
    if [[ "${cur}" == "${sha}" ]]; then
      echo "[ok] ${name} already at pinned commit ${sha}"
      return 0
    fi
    echo "[warn] ${name} is at ${cur:-unknown}, expected ${sha}. Remove ${dest} to re-fetch cleanly." >&2
    return 1
  fi

  if [[ -e "${dest}" ]]; then
    echo "[error] ${dest} exists and is not a git checkout." >&2
    return 1
  fi

  echo "[fetch] ${name} (${sha})..."
  mkdir -p "${dest}"
  git -C "${dest}" init -q
  git -C "${dest}" remote add origin "${url}"
  if ! git -C "${dest}" fetch --depth 1 origin "${sha}" 2>/dev/null; then
    echo "[fetch] Shallow commit fetch unsupported; falling back to full fetch..."
    git -C "${dest}" fetch origin
  fi
  git -C "${dest}" checkout -q --detach "${sha}"
  echo "[ok] ${name} checked out at ${sha}"
}

mkdir -p "${THIRD_PARTY}"

fetch_pinned "${THIRD_PARTY}/blst" "${BLST_URL}" "${BLST_SHA}" "blst"
fetch_pinned "${THIRD_PARTY}/llama.cpp" "${LLAMA_URL}" "${LLAMA_SHA}" "llama.cpp"

if [[ -f "${PATCH_FILE}" ]]; then
  if git -C "${THIRD_PARTY}/llama.cpp" apply --reverse --check "${PATCH_FILE}" >/dev/null 2>&1; then
    echo "[ok] llama.cpp patch already applied: $(basename "${PATCH_FILE}")"
  else
    git -C "${THIRD_PARTY}/llama.cpp" apply "${PATCH_FILE}"
    echo "[ok] Applied patch: $(basename "${PATCH_FILE}")"
  fi
fi

echo "Bootstrap complete. Next:"
echo "  macOS (Metal):   cmake --preset macos-metal && cmake --build --preset macos-metal -j"
echo "  Linux (Vulkan):  cmake --preset linux-vulkan && cmake --build --preset linux-vulkan -j"
echo "  Linux (CPU):     cmake --preset cpu-only && cmake --build --preset cpu-only -j"
