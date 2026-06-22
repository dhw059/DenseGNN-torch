#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
PYTHON_BIN="${PYTHON:-python3}"

GPUS="${1:-0,1}"
IFS=',' read -r -a GPU_ARR <<< "${GPUS}"
GPU0="${GPU_ARR[0]}"
GPU1="${GPU_ARR[1]:-${GPU_ARR[0]}}"

ROOT="runs/densegnn_refpaper_torch/remaining3_5fold_source_depth5_20260425"
mkdir -p "${ROOT}/logs" "${ROOT}/preds"

run_log_gvrh() {
  local gpu="$1"
  local fold="$2"
  local tag="log_gvrh_f${fold}_src_d5_vor01_ridge32_agni24"
  [[ -f "${ROOT}/preds/${tag}.npz" ]] && return 0
  CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON_BIN}" -u -m densegnn_torch.train \
    --task log_gvrh --fold "${fold}" --tag "${tag}" \
    --arch densegnn_asu --depth 5 --node_dim 128 \
    --batch_size 128 --max_epochs_override 300 \
    --lr 0.001 --scheduler exp_decay --adam_eps 1e-7 \
    --no_time_limit --strict_matbench --strict_refit_only --strict_refit_strategy reference \
    --voronoi_paper --voronoi_min_ridge_area 0.1 \
    --densegnn_site_kind agni24 \
    --densegnn_atom_props mass,radius,ie,ox,mp,density \
    --asu_graph_pool mean --asu_readout source \
    --save_preds "${ROOT}/preds/${tag}.npz" \
    2>&1 | tee "${ROOT}/logs/${tag}.log"
}

run_log_kvrh() {
  local gpu="$1"
  local fold="$2"
  local tag="log_kvrh_f${fold}_src_d5_vor01_ridge32_agni24"
  [[ -f "${ROOT}/preds/${tag}.npz" ]] && return 0
  CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON_BIN}" -u -m densegnn_torch.train \
    --task log_kvrh --fold "${fold}" --tag "${tag}" \
    --arch densegnn_asu --depth 5 --node_dim 128 \
    --batch_size 128 --max_epochs_override 300 \
    --lr 0.001 --scheduler exp_decay --adam_eps 1e-7 \
    --no_time_limit --strict_matbench --strict_refit_only --strict_refit_strategy reference \
    --voronoi_paper --voronoi_min_ridge_area 0.1 \
    --densegnn_site_kind agni24 \
    --densegnn_atom_props mass,radius,ie,ox,mp,density \
    --asu_graph_pool max --asu_readout source \
    --save_preds "${ROOT}/preds/${tag}.npz" \
    2>&1 | tee "${ROOT}/logs/${tag}.log"
}

run_perovskites() {
  local gpu="$1"
  local fold="$2"
  local tag="perovskites_f${fold}_src_d5_vor01_ridge32_nosite"
  [[ -f "${ROOT}/preds/${tag}.npz" ]] && return 0
  CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON_BIN}" -u -m densegnn_torch.train \
    --task perovskites --fold "${fold}" --tag "${tag}" \
    --arch densegnn_asu --depth 5 --node_dim 128 \
    --batch_size 128 --max_epochs_override 300 \
    --lr 0.001 --scheduler exp_decay --adam_eps 1e-7 \
    --no_time_limit --strict_matbench --strict_refit_only --strict_refit_strategy reference \
    --voronoi_paper --voronoi_min_ridge_area 0.1 \
    --densegnn_no_site_feat \
    --densegnn_atom_props mass,radius,ie,ox,mp,density \
    --asu_graph_pool mean --asu_readout source \
    --save_preds "${ROOT}/preds/${tag}.npz" \
    2>&1 | tee "${ROOT}/logs/${tag}.log"
}

gpu0_queue() {
  run_log_gvrh "${GPU0}" 0
  run_log_gvrh "${GPU0}" 2
  run_log_gvrh "${GPU0}" 4
  run_log_kvrh "${GPU0}" 0
  run_log_kvrh "${GPU0}" 1
  run_log_kvrh "${GPU0}" 3
  run_perovskites "${GPU0}" 0
  run_perovskites "${GPU0}" 2
  run_perovskites "${GPU0}" 4
}

gpu1_queue() {
  run_log_gvrh "${GPU1}" 1
  run_log_gvrh "${GPU1}" 3
  run_log_kvrh "${GPU1}" 2
  run_log_kvrh "${GPU1}" 4
  run_perovskites "${GPU1}" 1
  run_perovskites "${GPU1}" 3
}

if [[ "${#GPU_ARR[@]}" -eq 1 ]]; then
  gpu0_queue
  gpu1_queue
else
  gpu0_queue &
  p0=$!
  gpu1_queue &
  p1=$!
  wait "${p0}"
  wait "${p1}"
fi

"${PYTHON_BIN}" - <<PY
import glob, os, re
root = "${ROOT}"
refs = {"log_gvrh": 0.0668, "log_kvrh": 0.0512, "perovskites": 0.0268}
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
