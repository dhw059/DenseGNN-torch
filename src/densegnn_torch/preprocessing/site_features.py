"""Build DenseGNN site-fingerprint caches used by the released KG-CNN code."""
from __future__ import annotations

import logging
import os
import sys
import time
from typing import Iterable

import numpy as np
import torch

from densegnn_torch.prepare import CACHE_DIR
from densegnn_torch.data.matbench import load_raw_list

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
if not logger.handlers:
    h = logging.StreamHandler()
    h.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(h)

def _raw_structures(task: str):
    from pymatgen.core import Lattice, Structure

    for d in load_raw_list(task):
        yield Structure(
            Lattice(d.lattice.numpy()),
            d.z.numpy().tolist(),
            d.pos.numpy(),
            coords_are_cartesian=True,
        )


class _ConcatSiteFeaturizer:
    def __init__(self, featurizers: Iterable[object]):
        self.featurizers = list(featurizers)

    def featurize(self, struct, idx):
        return np.hstack([
            np.asarray(feat.featurize(struct, idx), dtype=np.float32)
            for feat in self.featurizers
        ])


def _featurizer(kind: str):
    import matminer.featurizers.site.fingerprint as fingerprint

    _patch_matminer_cn_params_loader(fingerprint)
    AGNIFingerprints = fingerprint.AGNIFingerprints
    CrystalNNFingerprint = fingerprint.CrystalNNFingerprint

    if kind == "crystalnn61":
        return CrystalNNFingerprint.from_preset("ops"), 61
    if kind == "agni24":
        return AGNIFingerprints(directions=["x", "y", "z"]), 24
    if kind == "agni24_ops61":
        return _ConcatSiteFeaturizer([
            AGNIFingerprints(directions=["x", "y", "z"]),
            CrystalNNFingerprint.from_preset("ops"),
        ]), 85
    if kind == "agni32":
        return AGNIFingerprints(), 32
    if kind == "agni128_eta32":
        etas = np.logspace(np.log10(0.8), np.log10(16), 32)
        return AGNIFingerprints(directions=(None, "x", "y", "z"), etas=etas, cutoff=8), 128
    if kind == "agni128_eta32_ops61":
        etas = np.logspace(np.log10(0.8), np.log10(16), 32)
        return _ConcatSiteFeaturizer([
            AGNIFingerprints(directions=(None, "x", "y", "z"), etas=etas, cutoff=8),
            CrystalNNFingerprint.from_preset("ops"),
        ]), 189
    if kind == "agni128_cutoffs":
        return _ConcatSiteFeaturizer(
            AGNIFingerprints(directions=(None, "x", "y", "z"), cutoff=cutoff)
            for cutoff in (4, 6, 8, 10)
        ), 128
    if kind == "agni128_cutoffs_ops61":
        return _ConcatSiteFeaturizer([
            _ConcatSiteFeaturizer(
                AGNIFingerprints(directions=(None, "x", "y", "z"), cutoff=cutoff)
                for cutoff in (4, 6, 8, 10)
            ),
            CrystalNNFingerprint.from_preset("ops"),
        ]), 189
    raise ValueError(f"unknown DenseGNN site feature kind: {kind}")


def _patch_matminer_cn_params_loader(fingerprint_module):
    """Handle matminer/pymatgen releases that disagree on cn_opt_params.yaml location."""
    import pymatgen.analysis.local_env
    import pymatgen.core
    from ruamel.yaml import YAML

    analysis_path = os.path.join(
        os.path.dirname(pymatgen.analysis.local_env.__file__),
        "cn_opt_params.yaml",
    )
    if os.path.exists(analysis_path):
        return

    core_path = os.path.join(os.path.dirname(pymatgen.core.__file__), "cn_opt_params.yaml")
    if not os.path.exists(core_path):
        return

    def load_cn_motif_op_params():
        with open(core_path, encoding="utf-8") as handle:
            return YAML(typ="safe", pure=True).load(handle)

    fingerprint_module.load_cn_motif_op_params = load_cn_motif_op_params


def build(task: str, kind: str = "crystalnn61", recompute: bool = False):
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_path = os.path.join(CACHE_DIR, f"{task}_{kind}.pt")
    if os.path.exists(cache_path) and not recompute:
        logger.info("Cache exists: %s", cache_path)
        return torch.load(cache_path, weights_only=False)

    feat, dim = _featurizer(kind)
    structs = list(_raw_structures(task))
    logger.info("Building %s (%dd) for %s (n=%d)", kind, dim, task, len(structs))
    out = []
    t0 = time.time()
    for i, struct in enumerate(structs):
        rows = []
        for site_idx in range(len(struct)):
            try:
                v = np.asarray(feat.featurize(struct, site_idx), dtype=np.float32)
                v = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
                if v.shape[0] != dim:
                    raise ValueError(f"expected {dim}, got {v.shape[0]}")
            except Exception:
                v = np.zeros(dim, dtype=np.float32)
            rows.append(v)
        out.append(torch.tensor(np.stack(rows), dtype=torch.float32))
        if (i + 1) % 200 == 0:
            elapsed = time.time() - t0
            eta = elapsed * (len(structs) - i - 1) / max(i + 1, 1)
            logger.info("  %s/%s: %d/%d elapsed=%.0fs eta=%.0fs", task, kind, i + 1, len(structs), elapsed, eta)

    torch.save(out, cache_path)
    logger.info("Saved %s", cache_path)
    return out


if __name__ == "__main__":
    kind = "crystalnn61"
    tasks = []
    for arg in sys.argv[1:]:
        if arg.startswith("--kind="):
            kind = arg.split("=", 1)[1]
        else:
            tasks.append(arg)
    if not tasks:
        tasks = ["jdft2d"]
    for task in tasks:
        build(task, kind=kind)
