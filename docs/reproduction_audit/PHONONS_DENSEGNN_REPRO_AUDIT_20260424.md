# Phonons DenseGNN Source Reproduction Audit, 2026-04-24

Reference paper DenseGNN phonons MAE: 24.8470.

## Split audit

Local Matbench validation file:
the local Matbench validation metadata used in the original audit environment

For all six structure tasks, sklearn `KFold(n_splits=5, shuffle=True, random_state=18012019)` exactly matches official Matbench v0.1 test folds by row position:

| task | n | official == KFold18012019 |
| --- | ---: | --- |
| jdft2d | 636 | true |
| phonons | 1265 | true |
| dielectric | 4764 | true |
| log_kvrh | 10987 | true |
| log_gvrh | 10987 | true |
| perovskites | 18928 | true |

KFold42 is not an official Matbench split for phonons; fold overlaps with official folds are only 51-61 / 253. KFold42 results must not be used for Matbench/ref-paper comparison.

## Source alignment decisions

Active phonons source path:
`DenseGNN/kgcnn/literature/DenseGNN/_make_dense_lite.py::make_model`

Active hyper path:
`DenseGNN/training/hyper/hyper_mp_phonons.py`

Aligned settings used for the main reproduction:

| field | value |
| --- | --- |
| graph | VoronoiUnitCell(min_ridge_area=0.01) |
| edge index | KG-CNN `reverse_edge_indices=True` orientation |
| node fingerprint | source actual `AGNIFinger` 24d + `AGNIFinger_1` OPS 61d |
| hyper shape discrepancy | hyper says AGNIFinger 128d, but current `graph_builder.py` computes 24d |
| periodic props | atomic_mass, atomic_radius, electronegativity, ionization_energy, oxidation_states, melting_point, density |
| hidden/depth | 128 / 3 |
| GINELITE pool | max |
| graph edge pool | max |
| batch/epochs | 128 / 200 |
| target scaler | train-only StandardScaler |
| final eval | full outer-train refit, official outer-test |

## Main official Matbench reproduction

Tag root:
`runs/densegnn_refpaper_torch/phonons_source_kgcnnidx_agni24ops61_5fold_seq_20260424_1348`

Config:
official Matbench folds (`outer_seed=18012019`), Adam eps 1e-8 in PyTorch, raw site features, 389,632 params.

| fold | tag | epoch | MAE | delta vs 24.8470 |
| ---: | --- | ---: | ---: | ---: |
| 0 | phonons_f0_phonons_source_kgcnnidx_agni24ops61_5fold_seq_20260424_1348 | 200 | 23.691961 | -1.155039 |
| 1 | phonons_f1_phonons_source_kgcnnidx_agni24ops61_5fold_seq_20260424_1348 | 200 | 26.063499 | +1.216499 |
| 2 | phonons_f2_phonons_source_kgcnnidx_agni24ops61_5fold_seq_20260424_1348 | 200 | 22.347485 | -2.499515 |
| 3 | phonons_f3_phonons_source_kgcnnidx_agni24ops61_5fold_seq_20260424_1348 | 200 | 24.571165 | -0.275835 |
| 4 | phonons_f4_phonons_source_kgcnnidx_agni24ops61_5fold_seq_20260424_1348 | 200 | 22.381546 | -2.465454 |

Mean: 23.811131. Std: 1.403637. Delta vs ref: -1.035869 (-4.17%).

## Controlled diagnostics

### KFold42, same source graph/input

Tag root:
`runs/densegnn_refpaper_torch/phonons_source_kgcnnidx_agni24ops61_kfold42_5fold_20260424_1354`

Mean: 27.221511. Delta vs ref: +2.374511 (+9.56%).

This is not Matbench official and should not be compared to the paper table.

### KFold42 with PyTorch Adam eps=1e-7

Tag root:
`runs/densegnn_refpaper_torch/phonons_source_kgcnnidx_agni24ops61_kfold42_eps1e7_5fold_20260424_1415`

Mean: 26.441033. Delta vs ref: +1.594033 (+6.42%).

### Official Matbench with PyTorch Adam eps=1e-7

Tag root:
`runs/densegnn_refpaper_torch/phonons_source_kgcnnidx_agni24ops61_matbenchofficial_eps1e7_5fold_20260424_1420`

Mean: 26.962477. Delta vs ref: +2.115477 (+8.51%).

PyTorch `eps=1e-7` is not a reliable Keras-Adam equivalence in this port.

### AGNIFinger 128d probes

KFold42 f3, `agni128_cutoffs_ops61`, epoch 200:
MAE 36.009758, delta +11.162758.

KFold42 f3, `agni128_eta32_ops61`, PyTorch Adam eps=1e-7, epoch 200:
MAE 33.344028, delta +8.497028.

The 128d AGNI probes do not improve the reproduction relative to the source-current 24d + OPS61 input.

## Current conclusion

For paper/Matbench comparison, use official Matbench folds (`outer_seed=18012019`, verified against the local validation JSON). The best source-aligned PyTorch phonons reproduction currently is the official 5-fold `agni24_ops61` run with mean MAE 23.811131, which is stronger than the paper DenseGNN phonons number 24.8470.

Do not use KFold42 as the ref-paper comparison protocol. Do not chase the hyper-file `AGNIFinger(128)` shape as the primary reproduction path unless a separate historical source revision that actually generated 128d `AGNIFinger` is found.
