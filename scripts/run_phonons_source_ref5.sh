#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
PYTHON_BIN="${PYTHON:-python3}"

GPUS="${1:-0,1}"
TAG_ROOT="${2:-densegnn_phonons_source_ref5}"
IFS=',' read -r -a GPU_ARR <<< "${GPUS}"
MAX_PARALLEL="${#GPU_ARR[@]}"

OUT_ROOT="runs/densegnn_refpaper_torch/${TAG_ROOT}"
mkdir -p "${OUT_ROOT}/logs" "${OUT_ROOT}/preds"

echo "Prewarming graph and site-feature caches for phonons..."
"${PYTHON_BIN}" - <<'PY'
from densegnn_torch.data.matbench import load_raw_list
from densegnn_torch.prepare import compute_site_features
from densegnn_torch.preprocessing.site_features import build as build_densegnn_site_features
from densegnn_torch.preprocessing.voronoi_paper import build_voronoi_paper_cache

task = "phonons"
raw_list = load_raw_list(task)
build_voronoi_paper_cache(task, min_ridge_area=0.01)
compute_site_features(raw_list, task)
build_densegnn_site_features(task, kind="agni24_ops61")
PY

run_fold() {
  local fold="$1"
  local gpu="${GPU_ARR[$((fold % MAX_PARALLEL))]}"
  local tag="phonons_f${fold}_${TAG_ROOT}"
  [[ -f "${OUT_ROOT}/preds/${tag}.npz" ]] && return 0
  CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON_BIN}" -u -m densegnn_torch.train \
    --gpu 0 \
    --task phonons \
    --fold "${fold}" \
    --arch densegnn_phonons_source \
    --node_dim 128 \
    --depth 3 \
    --batch_size 128 \
    --max_epochs_override 200 \
    --lr 1e-3 \
    --scheduler exp_decay \
    --no_time_limit \
    --strict_matbench \
    --strict_refit_only \
    --strict_refit_strategy reference \
    --tag "${tag}" \
    --save_preds "${OUT_ROOT}/preds/${tag}.npz" \
    --voronoi_paper \
    --voronoi_min_ridge_area 0.01 \
    --densegnn_site_kind agni24_ops61 \
    --densegnn_raw_site_feat \
    --lite_pool max \
    --lite_graph_pool max \
    --lite_edge_mlp_layers 1 \
    2>&1 | tee "${OUT_ROOT}/logs/${tag}.log"
}

active=0
for fold in 0 1 2 3 4; do
  run_fold "${fold}" &
  active=$((active + 1))
  if [[ "${active}" -ge "${MAX_PARALLEL}" ]]; then
    wait -n || exit $?
    active=$((active - 1))
  fi
done
wait

"${PYTHON_BIN}" - <<PY
import glob, os, re
vals = []
for path in sorted(glob.glob("${OUT_ROOT}/logs/*.log")):
    text = open(path, errors="ignore").read()
    m = re.findall(r"test_mae:\\s*([0-9.]+)", text)
    if m:
        vals.append(float(m[-1]))
        print(os.path.basename(path), m[-1])
print("mean", sum(vals) / len(vals) if vals else "NA")
print("ref_phonons_densegnn", 24.8470)
print("delta_vs_ref", (sum(vals) / len(vals) - 24.8470) if vals else "NA")
PY
