#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
PYTHON_BIN="${PYTHON:-python3}"

GPUS="${1:-0,1}"
TAG_ROOT="${2:-densegnn_runmatbench_eps1e7_hard_20260424_231325}"
IFS=',' read -r -a GPU_ARR <<< "${GPUS}"
MAX_PARALLEL="${#GPU_ARR[@]}"

OUT_ROOT="runs/densegnn_refpaper_torch/${TAG_ROOT}"
mkdir -p "${OUT_ROOT}/logs" "${OUT_ROOT}/preds"

echo "Prewarming graph and site-feature caches for jdft2d,dielectric..."
"${PYTHON_BIN}" - <<'PY'
from densegnn_torch.data.matbench import load_raw_list
from densegnn_torch.prepare import compute_site_features
from densegnn_torch.preprocessing.densegnn_knn12 import build_densegnn_knn12_cache
from densegnn_torch.preprocessing.site_features import build as build_densegnn_site_features

for task in ("jdft2d", "dielectric"):
    raw_list = load_raw_list(task)
    build_densegnn_knn12_cache(task)
    compute_site_features(raw_list, task)
    build_densegnn_site_features(task, kind="agni24")
PY

run_fold() {
  local task="$1"
  local fold="$2"
  local slot="$3"
  local gpu="${GPU_ARR[$((slot % MAX_PARALLEL))]}"
  local tag="${task}_f${fold}_${TAG_ROOT}"
  [[ -f "${OUT_ROOT}/preds/${tag}.npz" ]] && return 0
  CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON_BIN}" -u -m densegnn_torch.train \
    --gpu 0 \
    --task "${task}" \
    --fold "${fold}" \
    --arch densegnn_asu \
    --node_dim 128 \
    --depth 5 \
    --batch_size 64 \
    --max_epochs_override 300 \
    --lr 0.001 \
    --scheduler exp_decay \
    --adam_eps 1e-7 \
    --no_time_limit \
    --strict_matbench \
    --strict_refit_only \
    --strict_refit_strategy reference \
    --tag "${tag}" \
    --save_preds "${OUT_ROOT}/preds/${tag}.npz" \
    --densegnn_knn12 \
    --densegnn_site_kind agni24 \
    --densegnn_raw_site_feat \
    --densegnn_atom_props mass,radius,en,ie,ox,mp,density \
    --asu_graph_pool max \
    --asu_readout source \
    2>&1 | tee "${OUT_ROOT}/logs/${tag}.log"
}

active=0
slot=0
for task in jdft2d dielectric; do
  for fold in 0 1 2 3 4; do
    run_fold "${task}" "${fold}" "${slot}" &
    active=$((active + 1))
    slot=$((slot + 1))
    if [[ "${active}" -ge "${MAX_PARALLEL}" ]]; then
      wait -n || exit $?
      active=$((active - 1))
    fi
  done
done
wait

"${PYTHON_BIN}" - <<PY
import glob, os, re
root = "${OUT_ROOT}"
refs = {"jdft2d": 32.5425, "dielectric": 0.2837}
for task, ref in refs.items():
    vals = []
    for path in sorted(glob.glob(os.path.join(root, "logs", f"{task}_f*.log"))):
        text = open(path, errors="ignore").read()
        m = re.findall(r"test_mae:\\s*([0-9.]+)", text)
        if m:
            vals.append(float(m[-1]))
            print(os.path.basename(path), m[-1])
    mean = sum(vals) / len(vals) if vals else None
    print(task, "mean", f"{mean:.6f}" if mean is not None else "NA")
    print(task, "ref", ref)
    print(task, "delta_vs_ref", f"{mean - ref:+.6f}" if mean is not None else "NA")
PY
