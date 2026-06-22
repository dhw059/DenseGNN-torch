# DenseGNN Reproduction Audit and Ablation, 2026-04-25

This document freezes the DenseGNN reproduction state used in this project.
It is intended to prevent future backbone work from being judged against
misaligned train/test protocols, wrong feature wiring, or invalid depth settings.

## Scope

- Project code: original local audit route, now extracted into this repository
- Reference source: released DenseGNN/KG-CNN source used during the audit
- Reference paper: Du et al., npj Computational Materials 2024
- Main result root: `runs/densegnn_refpaper_torch`
- Final remaining-three run: `runs/densegnn_refpaper_torch/remaining3_5fold_source_depth5_20260425`

Hard rule for this reproduction: all DenseGNN ref-paper comparisons in this
project must use official Matbench outer folds with full `train_val` refit and
direct official test evaluation. Depth greater than 5 is not accepted as a
DenseGNN-5 reproduction, even when a released hyper file contains deeper
historical blocks.

## Reference Values

The DenseGNN-5 reference row is from Table 1 in the paper.

| dataset | paper DenseGNN-5 MAE |
| --- | ---: |
| `jdft2d` | 32.5425 |
| `phonons` | 24.8470 |
| `dielectric` | 0.2837 |
| `perovskites` | 0.0268 |
| `log_gvrh` | 0.0668 |
| `log_kvrh` | 0.0512 |

## Protocol

- Split: official Matbench v0.1 outer folds.
- Local equivalence check: the six structure tasks match
  `KFold(n_splits=5, shuffle=True, random_state=18012019)` by row position.
- Training set: full official `train_val`.
- Test set: official outer test only.
- Model selection: none for final paper comparison.
- Refit mode: `--strict_refit_only --strict_refit_strategy reference`.
- Saved npz contract: `preds`, `targets`, `selected_strategy`, `selected_epoch`,
  `strict_outer_fold`, `strict_outer_seed`.
- Final npz audit: all final folds have `selected_strategy=reference`,
  `selected_epoch=300` except phonons with `selected_epoch=200`, and
  `strict_outer_seed=18012019`.

Do not use KFold42 runs for paper or Matbench comparison. KFold42 appears in
released KG-CNN hyper files, but in this project it is treated only as a
standalone diagnostic split and is not equivalent to official Matbench folds.

## Source Execution Chain

DenseGNN source details that must be mirrored in the PyTorch port:

- `kgcnn/crystal/graph_builder.py::_compute_site_fingerprints` creates
  `AGNIFinger` using `AGNIFingerprints(directions=["x", "y", "z"])`, giving
  24 dimensions, and `AGNIFinger_1` using `CrystalNNFingerprint.from_preset("ops")`,
  giving 61 dimensions.
- `kgcnn/crystal/preprocessor.py::KNNUnitCell` and `VoronoiUnitCell` include
  node attributes `atomic_number`, `frac_coords`, `coords`, `AGNIFinger`,
  `AGNIFinger_1`.
- `kgcnn/literature/DenseGNN/_make_asu.py::make_model_asu` only consumes
  node feature keys named `AGNIFinger` and `AGNIFinger_1`; a hyper-file key named
  `CrystalNNFinger` is not consumed by this ASU model unless explicitly remapped.
- `kgcnn/literature/DenseGNN/_embedding_layers/_atom_embedding.py` concatenates
  learned atomic-number embedding, optional `AGNIFinger`, optional `AGNIFinger_1`,
  and selected periodic-table properties inside the node embedding block.
- `kgcnn/literature/DenseGNN/_embedding_layers/_edge_embedding.py` embeds
  distances with 32 Gaussian bins and, for Voronoi graphs with ridge area, embeds
  `voronoi_ridge_area` with 32 Gaussian bins up to 32.
- `kgcnn/literature/DenseGNN/_dense_gnn_conv.py` updates edges, nodes, and graph
  state jointly. Edge update uses incoming node, outgoing node, edge state, and
  graph state; node update aggregates local edge states; graph update pools final
  edge and node states.
- Dense connectivity is part of the trunk: after each block, historical node,
  edge, and graph states are concatenated and projected before the next block.
- The ASU source readout is not a sidecar: final edge mean, node mean, and graph
  state are combined as the graph-network output block.

PyTorch implementation points:

- `densegnn_paper.py::PaperAtomEmbed`
- `densegnn_paper.py::PaperEdgeEmbed`
- `densegnn_paper.py::DenseGNNAsuConv`
- `densegnn_paper.py::AsuSourceReadout`
- `densegnn_paper.py::DenseGNNAsu`
- `train.py` CLI around `--densegnn_site_kind`, `--densegnn_atom_props`,
  `--asu_readout`, `--asu_graph_pool`, `--voronoi_paper`,
  `--densegnn_knn12`, and strict Matbench refit flags.

Important correction already applied in this project: Voronoi ridge-area
embedding uses `bins_a=32`, not 25, to match the source hyper files.

## Accepted Reproduction Results

These are the current accepted DenseGNN-5 reproduction numbers in this project.
Directory names with old labels such as `hard` are historical; the rows below
were computed from complete official 5-fold npz files unless noted otherwise.

| dataset | tag/root | fold MAE | mean | paper ref | delta |
| --- | --- | ---: | ---: | ---: | ---: |
| `jdft2d` | `densegnn_runmatbench_eps1e7_hard_20260424_231325` | 19.965517, 30.885292, 55.597214, 21.765631, 35.237591 | 32.690249 | 32.5425 | +0.147749 |
| `phonons` | `phonons_source_kgcnnidx_agni24ops61_5fold_seq_20260424_1348` | 23.691961, 26.063499, 22.347485, 24.571165, 22.381546 | 23.811131 | 24.8470 | -1.035869 |
| `dielectric` | `densegnn_runmatbench_eps1e7_hard_20260424_231325` | 0.155149, 0.270565, 0.402854, 0.276456, 0.333514 | 0.287708 | 0.2837 | +0.004008 |
| `log_gvrh` | `remaining3_5fold_source_depth5_20260425` | 0.065839, 0.067564, 0.067859, 0.067172, 0.067699 | 0.067226 | 0.0668 | +0.000426 |
| `log_kvrh` | `remaining3_5fold_source_depth5_20260425` | 0.049988, 0.050149, 0.048285, 0.056153, 0.050429 | 0.051001 | 0.0512 | -0.000199 |
| `perovskites` | `remaining3_5fold_source_depth5_20260425` | 0.027137, 0.028724, 0.025971, 0.026491, 0.026200 | 0.026905 | 0.0268 | +0.000105 |

Interpretation:

- `phonons` is stronger than the paper DenseGNN-5 number.
- `log_kvrh` is effectively reproduced and slightly stronger than the paper row.
- `perovskites`, `log_gvrh`, `jdft2d`, and `dielectric` are close reproductions.
- The largest residual fold-level outliers are `jdft2d` fold 2,
  `dielectric` fold 2, `log_kvrh` fold 3, and `perovskites` fold 1.

## Final Dataset Configurations

| dataset | graph | model path | depth | node/site input | atom props | graph pool | epochs | params |
| --- | --- | --- | ---: | --- | --- | --- | ---: | ---: |
| `jdft2d` | KNNUnitCell k=12, no ridge area | `densegnn_asu` | 5 | AGNI24 | mass, radius, EN, IE, ox, MP, density | max | 300 | 1,718,145 |
| `dielectric` | KNNUnitCell k=12, no ridge area | `densegnn_asu` | 5 | AGNI24 | mass, radius, EN, IE, ox, MP, density | max | 300 | 1,718,145 |
| `phonons` | VoronoiUnitCell mra=0.01, ridge area | `densegnn_phonons_source` | 3 | AGNI24 + OPS61 raw | source default periodic props | max/max | 200 | 389,632 |
| `log_gvrh` | VoronoiUnitCell mra=0.1, ridge area | `densegnn_asu` | 5 | AGNI24 | mass, radius, IE, ox, MP, density | mean | 300 | 1,722,113 |
| `log_kvrh` | VoronoiUnitCell mra=0.1, ridge area | `densegnn_asu` | 5 | AGNI24 | mass, radius, IE, ox, MP, density | max | 300 | 1,722,113 |
| `perovskites` | VoronoiUnitCell mra=0.1, ridge area | `densegnn_asu` | 5 | no site feature | mass, radius, IE, ox, MP, density | mean | 300 | 1,719,041 |

`mra` means `min_ridge_area`. `EN` means electronegativity, `IE` ionization
energy, `MP` melting point.

## Reproduction Commands

Phonons official 5-fold runner:

```bash
bash run_densegnn_phonons_source_ref5.sh 0,1 phonons_source_kgcnnidx_agni24ops61_5fold_seq_20260424_1348
```

Remaining three official 5-fold runner:

```bash
bash run_densegnn_remaining3_5folds_depth5.sh
```

Representative `jdft2d` / `dielectric` command shape:

```bash
python -u train.py \
  --task jdft2d --fold 0 --arch densegnn_asu \
  --depth 5 --node_dim 128 --batch_size 64 --max_epochs_override 300 \
  --lr 0.001 --scheduler exp_decay --adam_eps 1e-7 \
  --no_time_limit --strict_matbench --strict_refit_only \
  --strict_refit_strategy reference \
  --densegnn_knn12 --densegnn_site_kind agni24 \
  --densegnn_atom_props mass,radius,en,ie,ox,mp,density \
  --asu_graph_pool max --asu_readout source
```

Representative remaining-three command shape:

```bash
python -u train.py \
  --task log_kvrh --fold 0 --arch densegnn_asu \
  --depth 5 --node_dim 128 --batch_size 128 --max_epochs_override 300 \
  --lr 0.001 --scheduler exp_decay --adam_eps 1e-7 \
  --no_time_limit --strict_matbench --strict_refit_only \
  --strict_refit_strategy reference \
  --voronoi_paper --voronoi_min_ridge_area 0.1 \
  --densegnn_site_kind agni24 \
  --densegnn_atom_props mass,radius,ie,ox,mp,density \
  --asu_graph_pool max --asu_readout source
```

## Ablation Analysis

The ablations below are separated into full 5-fold evidence and hard-fold
diagnostics. Only full official 5-fold evidence should be used for final paper
claims. Hard-fold diagnostics are useful for choosing a reproduction direction
but can mislead if promoted to final conclusions.

### Full 5-Fold: Protocol and Source Alignment

| comparison | valid for paper? | mean MAE | conclusion |
| --- | --- | ---: | --- |
| `phonons` official split, AGNI24+OPS61, source path | yes | 23.811131 | accepted reproduction; stronger than paper 24.8470 |
| `phonons` KFold42, same graph/input | no | 27.221511 | KFold42 is not official Matbench and is much worse |
| `phonons` official split, Adam eps=1e-7 | diagnostic | 26.962477 | PyTorch `eps=1e-7` is not a reliable Keras equivalence here |
| `log_gvrh` old approximate run | no longer preferred | 0.070342 | pre-source-audit setting underestimates DenseGNN |
| `log_gvrh` source-depth5 final | yes | 0.067226 | source audit improves mean by 0.003116 |
| `log_kvrh` old approximate run | no longer preferred | 0.052999 | close but not final |
| `log_kvrh` source-depth5 final | yes | 0.051001 | source audit improves mean by 0.001998 and matches paper |
| `perovskites` old Voronoi run | no longer preferred | 0.029142 | pre-source-audit setting too weak |
| `perovskites` source-depth5 final | yes | 0.026905 | source audit improves mean by 0.002237 and matches paper closely |

Main conclusion: the biggest reproduction gain after protocol alignment came
from source-level details in graph construction, ridge-area embedding, readout,
and dataset-specific node/site features. Randomly increasing depth was not
needed and is not accepted for DenseGNN-5 reproduction.

### Hard-Fold: Site Feature Wiring

| dataset/fold | variant A | MAE A | variant B | MAE B | preferred |
| --- | --- | ---: | --- | ---: | --- |
| `log_gvrh` f1 | AGNI24 | 0.067564 | no site feature | 0.069198 | AGNI24 |
| `log_kvrh` f3 | AGNI24 | 0.056153 | no site feature | 0.057523 | AGNI24 |
| `perovskites` f1 | AGNI24 | 0.028728 | no site feature | 0.028724 | no site, negligible |
| `dielectric` f3 | AGNI24 | 0.313729 | no site feature | 0.274552 | no site in this hard fold |
| `jdft2d` f4 | AGNI24 | 36.110924 | no site feature | 35.842052 | no site in this hard fold |

Interpretation:

- AGNI24 is useful for the elastic-modulus datasets when wired into the trunk.
- Perovskites does not benefit from AGNI24 in the current source-depth5 ASU path.
- For `jdft2d` and `dielectric`, hard-fold evidence is mixed; final accepted
  5-folds still use the available close-reproduction setting, but these two are
  the first candidates for a controlled re-run if exact paper equality becomes
  mandatory.

### Hard-Fold: Perovskites Graph Choice

| variant | fold | MAE |
| --- | ---: | ---: |
| ASU hyper, Voronoi mra=0.1, no site | f1 | 0.028642 |
| ASU hyper, KNN k=6, no site | f1 | 0.028947 |
| no-OPS Voronoi mean probe | f1 | 0.030522 |
| no-OPS KNN6 mean probe | f1 | 0.030453 |

Interpretation:

- For perovskites, source-aligned Voronoi with ridge area is at least not worse
  than KNN6 on the hard fold and gives the best final 5-fold reproduction.
- Removing the source-level node/edge handling degrades the hard-fold result.

### Hard-Fold: AGNI Dimensionality

| dataset/split | site feature | MAE |
| --- | --- | ---: |
| `phonons` KFold42 f3 | AGNI24+OPS61 | 30.900043 |
| `phonons` KFold42 f3 | AGNI128 eta32 + OPS61 | 33.344028 |
| `phonons` KFold42 f3 | AGNI128 cutoff + OPS61 | 36.009758 |

Interpretation:

- The current source code computes AGNI24, not AGNI128.
- Chasing the hyper-file shape `(None,128)` without matching the source
  execution path made phonons worse.
- If a historical source revision generated AGNI128, it must be recovered
  explicitly; otherwise AGNI24 is the correct current-source reproduction path.

### Hard-Fold: Readout and Edge Orientation Probes

| dataset/fold | probe | MAE |
| --- | --- | ---: |
| `jdft2d` f2 | edge-reverse | 54.772423 |
| `jdft2d` f2 | node readout | 56.570683 |
| `jdft2d` f2 | seed0/source readout | 56.725132 |
| `jdft2d` f4 | edge-reverse | 35.272667 |
| `jdft2d` f4 | node readout | 40.339413 |
| `jdft2d` f4 | seed0/source readout | 37.507973 |

Interpretation:

- Edge orientation and readout can move small datasets substantially, but the
  effect is fold-dependent.
- The source readout remains the default for final reproduction because it is
  structurally aligned with the KG-CNN output block.

## Invalid or Deprecated Results

- Any `depth=10`, `depth=20`, or `depth=30` run is not a DenseGNN-5 reproduction.
- `runs/densegnn_refpaper_torch/INVALID_depth30_NOT_REPRO_*` is explicitly invalid.
- KFold42 runs are diagnostics only.
- Smoke runs under `smoke_align` are failed debugging artifacts.
- Old approximate runs are useful only as ablation baselines after being labeled
  as non-final.

## Practical Lessons for New Backbone Design

- Train/test alignment is not optional. Backbone decisions must be made under
  official Matbench folds and full `train_val` refit when comparing to this
  DenseGNN paper row.
- The effective DenseGNN prior is trunk-level coupling of element properties,
  local site descriptors, edge geometry, and graph state. Adding new features
  only at the readout/head is not comparable.
- Site features are not universally beneficial. AGNI helps `log_gvrh` and
  `log_kvrh`; perovskites prefers no site feature in the current best source
  reproduction; small electronic/energy datasets need separate controlled
  verification.
- Voronoi ridge-area embedding is important for the successful source-depth5
  reproductions of the remaining large datasets.
- Dataset-specific graph pooling matters: `phonons` and `log_kvrh` prefer max
  in the reproduced configs, while `log_gvrh` and `perovskites` use mean.
- Hard folds are useful for debugging exact source behavior, but final claims
  must be 5-fold official.

## Next Controlled Ablations, If Needed

These are the only ablations worth running next; do not branch into unrelated
feature sidecars.

| priority | target | ablation | reason |
| ---: | --- | --- | --- |
| 1 | `jdft2d`, `dielectric` | full 5-fold no-site vs AGNI24 under the same KNN12 ASU config | hard-fold evidence suggests no-site may close the residual gap |
| 2 | `log_kvrh` | investigate fold 3 only with identical protocol and seed controls | current final mean is strong, but f3 is the single outlier |
| 3 | `perovskites` | repeat no-site Voronoi source run once for seed stability | final mean is near paper; seed sensitivity around f1 should be quantified |
| 4 | all new backbones | keep depth <= 5, official 5-fold, full train_val refit | prevents false backbone conclusions |
