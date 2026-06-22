# Reproduction Test Cases

Fast unit/smoke tests:

```bash
PYTHONPATH=src python tests/run_smoke_tests.py
```

With `pytest` installed:

```bash
PYTHONPATH=src pytest -q
```

Executable reproduction cases:

```bash
python tests/reproduce_densegnn_refpaper.py download --tasks jdft2d
python tests/reproduce_densegnn_refpaper.py smoke --task jdft2d
python tests/reproduce_densegnn_refpaper.py train-fold --task jdft2d --fold 0 --epochs 1
python tests/reproduce_densegnn_refpaper.py full --gpus 0,1
```

`train-fold --epochs 1` verifies the end-to-end pipeline with the accepted
configuration shape. It is not expected to reproduce the final paper MAE. The
`full` case delegates to the official 5-fold scripts under `scripts/`.
