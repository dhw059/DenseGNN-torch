# DenseGNN-torch

PyTorch reproduction of the DenseGNN Matbench experiments from Du et al.,
npj Computational Materials 2024.

DenseGNN is a graph neural network for crystal property prediction. It encodes
periodic crystal structures with source-style periodic neighbor graphs,
geometric edge features, element descriptors, and local site fingerprints, then
uses dense message passing and graph-level pooling for Matbench regression
tasks. This repository contains the model, preprocessing, public Matbench data
loading, and accepted 5-fold reproduction scripts needed to run the benchmark
experiments end to end.

## Repository Layout

```text
DenseGNN-torch/
  src/densegnn_torch/          Python package
    data/                      Public Matbench downloader, loader, periodic helper
    models/                    DenseGNN PyTorch models
    preprocessing/             KNN/Voronoi/site-feature cache builders
    resources/                 bundled DenseGNN periodic table CSV
    train.py                   training and evaluation CLI
  scripts/                     accepted 5-fold reproduction runners
  docs/reproduction_audit/     copied audit notes
  tests/                       smoke tests
```

## Accepted 5-Fold Results

| dataset | reproduced mean MAE | paper ref MAE |
| --- | ---: | ---: |
| `jdft2d` | 32.690249 | 32.5425 |
| `phonons` | 23.811131 | 24.8470 |
| `dielectric` | 0.287708 | 0.2837 |
| `log_gvrh` | 0.067226 | 0.0668 |
| `log_kvrh` | 0.051001 | 0.0512 |
| `perovskites` | 0.026905 | 0.0268 |

See `docs/reproduction_audit/DENSEGNN_REPRODUCTION_AUDIT_AND_ABLATION_20260425.md`
for the original audit trail.

## Pre-Upload Validation

The small/medium public Matbench reproductions were rerun end-to-end from this
standalone repository on 2026-06-22:

| dataset | current 5-fold MAE | reference MAE |
| --- | ---: | ---: |
| `jdft2d` | 33.929759 | 32.5425 |
| `phonons` | 24.870066 | 24.8470 |
| `dielectric` | 0.282422 | 0.2837 |

Large datasets (`log_gvrh`, `log_kvrh`, `perovskites`) remain available through
`scripts/run_remaining3_5folds_depth5.sh`, but were not rerun in this upload
check.

## Installation

Install PyTorch and PyG for your CUDA stack first, then install the package:

```bash
pip install -e .
pip install -r requirements.txt
```

The default data path uses the in-repo public Matbench downloader in
`densegnn_torch.data.download`. Dataset files and runtime caches are written
under `.cache/` by default. Use `DENSEGNN_DATA_DIR` for raw Matbench JSON/GZ
files and `DENSEGNN_CACHE_DIR` for processed graph/feature caches.

Download the six public Matbench datasets used by the reproduction:

```bash
python -m densegnn_torch.data.download \
  --tasks jdft2d,phonons,dielectric,log_gvrh,log_kvrh,perovskites
```

Optional compatibility path:

```bash
pip install -e ".[official]"
export DENSEGNN_MATBENCH_SOURCE=matbench
```

## Run

Run all accepted official 5-fold reproductions:

```bash
bash scripts/run_all_refpaper_5folds.sh 0,1
```

Run individual groups:

```bash
bash scripts/run_jdft2d_dielectric_ref5.sh 0,1
bash scripts/run_phonons_source_ref5.sh 0,1
bash scripts/run_remaining3_5folds_depth5.sh 0,1
```

Outputs are written under `runs/densegnn_refpaper_torch/`; this generated
directory is ignored by Git.

## Reproduction Tests

Fast tests:

```bash
PYTHONPATH=src python tests/run_smoke_tests.py
```

With `pytest` installed:

```bash
pip install -e ".[dev]"
PYTHONPATH=src pytest -q
```

Executable reproduction cases are under `tests/reproduce_densegnn_refpaper.py`:

```bash
python tests/reproduce_densegnn_refpaper.py download --tasks jdft2d
python tests/reproduce_densegnn_refpaper.py smoke --task jdft2d
python tests/reproduce_densegnn_refpaper.py train-fold --task jdft2d --fold 0 --epochs 1
python tests/reproduce_densegnn_refpaper.py full --gpus 0,1
```

`train-fold --epochs 1` is a pipeline test, not the final paper number. Use the
scripts in `scripts/` or the `full` case for accepted 5-fold reproduction.

## Notes

- The accepted model implementation is `src/densegnn_torch/models/densegnn_paper.py`.
- `src/densegnn_torch/preprocessing/crystal_graph.py` contains the minimal
  source-compatible KNNUnitCell logic needed for the reproduction.
- `src/densegnn_torch/data/download.py` contains the public Matbench download
  path needed for reproduction.
- `src/densegnn_torch/data/periodic.py` contains the periodic neighbor helper.
- Historical non-DenseGNN route experiments were intentionally excluded from the
  package to keep the GitHub repository focused and self-contained.
