# DenseGNN Ref-Paper Torch Reproduction Summary

> Superseded on 2026-04-25 by
> `runs/densegnn_refpaper_torch/DENSEGNN_REPRODUCTION_AUDIT_AND_ABLATION_20260425.md`.
> This older file is retained for historical traceability only. Do not use the
> `log_gvrh`, `log_kvrh`, or `perovskites` rows below as final reproduction
> numbers.

Protocol:
- Official Matbench outer folds: `KFold(n_splits=5, shuffle=True, random_state=18012019)`.
- Full `train_val` refit, direct official test evaluation.
- Reference training strategy only: no EMA, no SWA, no strict train/val model selection.
- Outputs are under `runs/densegnn_refpaper_torch`.

Reference DenseGNN values used:
- `jdft2d`: 32.5425
- `phonons`: 24.8470
- `dielectric`: 0.2837
- `log_kvrh`: 0.0512
- `log_gvrh`: 0.0668
- `perovskites`: 0.0268

## Results

| task | tag | folds MAE | mean | std | delta vs ref |
| --- | --- | --- | ---: | ---: | ---: |
| `jdft2d` | `densegnn_refpaper_knn3_20260424_2149` | 19.114918, 34.087978, 56.333698, 20.441570, 37.315735 | 33.458780 | 13.518343 | +0.916280 |
| `phonons` | `phonons_source_kgcnnidx_agni24ops61_5fold_seq_20260424_1348` | 23.691961, 26.063499, 22.347485, 24.571165, 22.381546 | 23.811131 | 1.403637 | -1.035869 |
| `dielectric` | `densegnn_refpaper_knn3_20260424_2149` | 0.168676, 0.276033, 0.412685, 0.279597, 0.339608 | 0.295320 | 0.080491 | +0.011620 |
| `log_kvrh` | `densegnn_refpaper_voronoi2_20260424_2149` | 0.051591, 0.053379, 0.050982, 0.058150, 0.054062 | 0.053633 | 0.002524 | +0.002433 |
| `log_gvrh` | `densegnn_refpaper_knn3_20260424_2149` | 0.069470, 0.071611, 0.069983, 0.070714, 0.069933 | 0.070342 | 0.000749 | +0.003542 |
| `perovskites` | `densegnn_refpaper_voronoi2_20260424_2149` | 0.029471, 0.030634, 0.027766, 0.029113, 0.028729 | 0.029142 | 0.000938 | +0.002342 |

## Current Conclusion

The phonons reproduction is successful and stronger than the ref-paper value. The same source-aligned logic applied to the other datasets gives close but still weaker values than the ref paper on `jdft2d`, `dielectric`, `log_kvrh`, `log_gvrh`, and `perovskites`.

The largest unresolved gaps are:
- `dielectric`: high fold variance, especially fold 2 and fold 4.
- `jdft2d`: high fold variance, especially fold 2.
- `log_kvrh` and `log_gvrh`: consistent low-modulus bias.
- `perovskites`: stable but uniformly above the ref-paper mean.
