"""Matbench loading helpers for the DenseGNN reproduction.

This module intentionally avoids depending on the sibling kgcnn-torch
repository. By default it uses the in-repo public Matbench downloader and
converts structures to PyG `Data` objects with the fields expected by the
reproduction code.
"""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np
import torch
from torch_geometric.data import Data

from densegnn_torch.data.download import (
    MATBENCH_DATASETS,
    load_matbench_dataframe_from_json,
)

MATBENCH_NAMES = {
    task: info["matbench_name"] for task, info in MATBENCH_DATASETS.items()
}


@lru_cache(maxsize=None)
def load_matbench_dataframe(task: str):
    """Return `(df, target_col)` for a supported Matbench task."""
    if task not in MATBENCH_NAMES:
        raise ValueError(f"Unsupported Matbench task: {task}")
    source = os.environ.get("DENSEGNN_MATBENCH_SOURCE", "local").lower()
    if source == "local":
        return load_matbench_dataframe_from_json(task)
    if source not in {"matbench", "official"}:
        raise ValueError("DENSEGNN_MATBENCH_SOURCE must be 'local' or 'matbench'")
    from matbench.bench import MatbenchBenchmark

    mb = MatbenchBenchmark(subset=[MATBENCH_NAMES[task]], autoload=True)
    mb_task = list(mb.tasks)[0]
    return mb_task.df, mb_task.metadata["target"]


def structure_to_data(structure, target) -> Data:
    """Convert a pymatgen Structure and scalar target to a PyG Data object."""
    z = torch.as_tensor([site.specie.number for site in structure.sites], dtype=torch.long)
    pos = torch.as_tensor(np.array(structure.cart_coords, dtype=np.float32, copy=True))
    lattice = torch.as_tensor(np.array(structure.lattice.matrix, dtype=np.float32, copy=True))
    y = torch.as_tensor([float(target)], dtype=torch.float32)
    return Data(z=z, pos=pos, lattice=lattice, y=y, num_nodes=int(z.shape[0]))


def load_raw_list(task: str) -> list[Data]:
    """Load a supported Matbench task as a list of PyG Data objects."""
    df, target_col = load_matbench_dataframe(task)
    return [structure_to_data(row["structure"], row[target_col]) for _, row in df.iterrows()]
