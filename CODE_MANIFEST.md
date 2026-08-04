# Code Manifest

This repository contains the self-contained DenseGNN PyTorch reproduction path.

## Core Package

- `src/densegnn_torch/train.py`: training, official Matbench split/refit,
  evaluation, and prediction export.
- `src/densegnn_torch/prepare.py`: graph cache handling, site features,
  dataloaders, and metrics.
- `src/densegnn_torch/models/densegnn_paper.py`: accepted DenseGNN PyTorch
  implementation.
- `src/densegnn_torch/models/dense_gnn_strict.py`: strict DenseGNN components.
- `src/densegnn_torch/models/evidential.py`: small NIG head/loss helper.
- `src/densegnn_torch/data/download.py`: public Matbench JSON/GZ downloader.
- `src/densegnn_torch/data/matbench.py`: self-contained Matbench dataset loader.
- `src/densegnn_torch/data/periodic.py`: vendored periodic neighbor helper.
- `src/densegnn_torch/data/polymer.py`: validated PSMILES-to-periodic-graph
  conversion and CSV dataset loader.
- `src/densegnn_torch/models/polymer.py`: DenseGNN edge configuration for
  topological, 2D, or 3D polymer graphs.
- `src/densegnn_torch/preprocessing/crystal_graph.py`: minimal
  source-compatible KNNUnitCell graph builder.
- `src/densegnn_torch/preprocessing/densegnn_knn12.py`: KNN12 graph cache.
- `src/densegnn_torch/preprocessing/voronoi_paper.py`: Voronoi graph cache.
- `src/densegnn_torch/preprocessing/site_features.py`: AGNI/OPS site features,
  including matminer/pymatgen `cn_opt_params.yaml` path compatibility.

## Accepted Runner Scripts

- `scripts/run_all_refpaper_5folds.sh`
- `scripts/run_jdft2d_dielectric_ref5.sh`
- `scripts/run_phonons_source_ref5.sh`
- `scripts/run_remaining3_5folds_depth5.sh`

## Polymer Examples

- `examples/polymer_quickstart.py`: PSMILES conversion and model forward pass.
- `examples/train_polymer_csv.py`: minimal single-target CSV training loop.
- `docs/POLYMER_INPUT.md`: representation rationale, limitations, and sources.

## Audit Evidence

- `docs/reproduction_audit/`: copied audit reports.

## Reproduction Test Cases

- `tests/test_smoke_imports.py`: import/resource smoke tests.
- `tests/test_data_download.py`: local Matbench JSON/GZ parser test.
- `tests/test_reproduction_smoke.py`: synthetic DenseGNN forward and KNN graph tests.
- `tests/test_polymer_input.py`: periodic/capped PSMILES, CSV, batching, and
  DenseGNN forward tests.
- `tests/run_smoke_tests.py`: no-pytest smoke runner for minimal environments.
- `tests/reproduce_densegnn_refpaper.py`: executable download/smoke/train/full
  reproduction cases.

The code path above does not require sibling repositories. External
requirements are normal Python packages listed in `requirements.txt` or the
optional extras in `pyproject.toml`.
