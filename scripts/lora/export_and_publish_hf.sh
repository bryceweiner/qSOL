#!/usr/bin/env bash
set -euo pipefail
# Convert merged Qwen3.5-0.8B QwenSOL FP16 checkpoint to GGUF (F16 + Q4_K_M + IQ4_XS),
# emit SHA-256 manifest, and print HuggingFace upload commands (does NOT auto-upload).
#
# USAGE:
#   bash export_and_publish_hf.sh \
#     --merged ./out/qsol-merged-fp16 \
#     --adapter ./out/qsol-lora-r16 \
#     --llama-cpp /Users/bryce/Documents/GitHub/QwenSOL/third_party/llama.cpp \
#     --quantize-bin /Users/bryce/Documents/GitHub/QwenSOL/build/macos-metal/bin/llama-quantize \
#     --out ./out/release \
#     --hf-repo <your-org>/Qwen3.5-0.8B-QwenSOL-Agent

MERGED=""
ADAPTER=""
LLAMA_CPP=""
QUANT_BIN=""
OUT_DIR="./out/release"
HF_REPO=""
PYTHON_BIN="${PYTHON_BIN:-python3}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --merged) MERGED="$2"; shift 2 ;;
    --adapter) ADAPTER="$2"; shift 2 ;;
    --llama-cpp) LLAMA_CPP="$2"; shift 2 ;;
    --quantize-bin) QUANT_BIN="$2"; shift 2 ;;
    --out) OUT_DIR="$2"; shift 2 ;;
    --hf-repo) HF_REPO="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "${MERGED}" || -z "${LLAMA_CPP}" ]]; then
  echo "ERROR: --merged and --llama-cpp are required" >&2
  exit 2
fi

mkdir -p "${OUT_DIR}"
F16="${OUT_DIR}/Qwen3.5-0.8B-QwenSOL-f16.gguf"
Q4="${OUT_DIR}/Qwen3.5-0.8B-QwenSOL-Q4_K_M.gguf"
IQ4="${OUT_DIR}/Qwen3.5-0.8B-QwenSOL-IQ4_XS.gguf"

echo "Converting merged FP16 checkpoint to GGUF (handles Qwen3.5 V-head reorder cleanly)..."
"${PYTHON_BIN}" "${LLAMA_CPP}/convert_hf_to_gguf.py" "${MERGED}" --outfile "${F16}" --outtype f16

if [[ -n "${QUANT_BIN}" && -x "${QUANT_BIN}" ]]; then
  "${QUANT_BIN}" "${F16}" "${Q4}" Q4_K_M
  "${QUANT_BIN}" "${F16}" "${IQ4}" IQ4_XS
else
  echo "WARN: --quantize-bin not executable; skipped Q4_K_M/IQ4_XS quantization."
fi

shasum -a 256 "${OUT_DIR}"/*.gguf > "${OUT_DIR}/SHA256SUMS.txt"
cat "${OUT_DIR}/SHA256SUMS.txt"

echo ""
echo "Ready to publish manually to HuggingFace:"
if [[ -n "${HF_REPO}" ]]; then
  echo "  # 1) Upload merged GGUFs + model card:"
  echo "  huggingface-cli upload ${HF_REPO}-GGUF ${OUT_DIR} . --repo-type model"
  if [[ -n "${ADAPTER}" ]]; then
    echo "  # 2) Upload standard PEFT LoRA adapter:"
    echo "  huggingface-cli upload ${HF_REPO}-LoRA ${ADAPTER} . --repo-type model"
  fi
fi
