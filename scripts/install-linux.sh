#!/usr/bin/env bash
set -euo pipefail

# Generic Linux systemd installer for QwenSOL (qsol + qsol-relay).
#
# USAGE (run from repository root on Linux):
#   bash scripts/install-linux.sh [--preset linux-vulkan|linux-rocm-gfx1151|linux-cuda|cpu-only]
#                                 [--prefix /opt/qsol] [--data-dir /var/lib/qsol]

PRESET="linux-vulkan"
PREFIX="/opt/qsol"
DATA_DIR="/var/lib/qsol"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --preset)
      PRESET="$2"
      shift 2
      ;;
    --prefix)
      PREFIX="$2"
      shift 2
      ;;
    --data-dir)
      DATA_DIR="$2"
      shift 2
      ;;
    -h|--help)
      sed -n '3,8p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

case "${PRESET}" in
  linux-vulkan)
    if command -v vulkaninfo >/dev/null 2>&1; then
      if ! vulkaninfo --summary 2>/dev/null | grep -qiE "amd|radeon|radv|nvidia|intel|arc|anv"; then
        echo "WARN: No hardware Vulkan ICD visible to current user (saw llvmpipe or none)."
        echo "      Ensure GPU drivers are installed and the qsol user is in render,video."
      fi
    else
      echo "WARN: vulkaninfo not found; skipping GPU visibility check."
    fi
    ;;
  linux-rocm-gfx1151)
    if [[ ! -d /opt/rocm ]]; then
      echo "ERROR: /opt/rocm not found; install ROCm or pass --preset linux-vulkan." >&2
      exit 1
    fi
    export ROCBLAS_USE_HIPBLASLT=1
    ;;
  linux-cuda|cpu-only)
    ;;
  *)
    echo "Unsupported preset: ${PRESET}" >&2
    exit 1
    ;;
esac

echo "Building preset=${PRESET}..."
cmake --preset "${PRESET}"
cmake --build --preset "${PRESET}" -j "$(nproc)"
ctest --preset "${PRESET}" --output-on-failure

echo "Installing binaries to ${PREFIX}/bin..."
sudo mkdir -p "${PREFIX}/bin" /etc/qsol
sudo install -m 0755 "build/${PRESET}/qsol" "${PREFIX}/bin/qsol"
sudo install -m 0755 "build/${PRESET}/qsol-relay" "${PREFIX}/bin/qsol-relay"

if ! id qsol >/dev/null 2>&1; then
  sudo useradd --system --no-create-home --shell /usr/sbin/nologin qsol
  sudo usermod -aG render,video qsol || true
fi

sudo mkdir -p "${DATA_DIR}/data" "${DATA_DIR}/relay" "${DATA_DIR}/models"
sudo chown -R qsol:qsol "${DATA_DIR}"

if [[ ! -f /etc/qsol/qsol.toml ]]; then
  sudo install -m 0644 qsol.toml.example /etc/qsol/qsol.toml
  echo "Wrote /etc/qsol/qsol.toml — edit storage.path, watched programs, and llm settings before starting."
fi

TMP_QSOL="$(mktemp)"
TMP_RELAY="$(mktemp)"
trap 'rm -f "${TMP_QSOL}" "${TMP_RELAY}"' EXIT

sed -e "s|/opt/qsol|${PREFIX}|g" -e "s|/var/lib/qsol|${DATA_DIR}|g" deploy/qsol.service > "${TMP_QSOL}"
sed -e "s|/opt/qsol|${PREFIX}|g" -e "s|/var/lib/qsol|${DATA_DIR}|g" deploy/qsol-relay.service > "${TMP_RELAY}"

sudo install -m 0644 "${TMP_QSOL}" /etc/systemd/system/qsol.service
sudo install -m 0644 "${TMP_RELAY}" /etc/systemd/system/qsol-relay.service
sudo systemctl daemon-reload

echo "Installed. Start services with:"
echo "  sudo systemctl enable --now qsol-relay.service qsol.service"
echo "Verify health:"
echo "  curl -sf http://127.0.0.1:8899 -H 'Content-Type: application/json' -d '{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"getHealth\"}'"
