#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

GPUS="${1:-0,1}"

bash "${SCRIPT_DIR}/run_jdft2d_dielectric_ref5.sh" "${GPUS}"
bash "${SCRIPT_DIR}/run_phonons_source_ref5.sh" "${GPUS}" densegnn_phonons_source_ref5
bash "${SCRIPT_DIR}/run_remaining3_5folds_depth5.sh" "${GPUS}"
