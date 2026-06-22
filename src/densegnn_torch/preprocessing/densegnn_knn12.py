"""DenseGNN source-style KNNUnitCell graph cache.

This mirrors the released DenseGNN preprocessor path:
`KNNUnitCell(k=12, tolerance=1e-9) -> graph_builder.add_knn_bonds`.
The cache is kept separate from the route's default graph cache because the
edge set and edge orientation are part of the DenseGNN reproduction contract.
"""

import logging
import os
from collections import defaultdict

import numpy as np
import torch
from torch_geometric.data import Data

from densegnn_torch.data.matbench import load_matbench_dataframe
from densegnn_torch.prepare import CACHE_DIR, TASKS
from densegnn_torch.preprocessing import crystal_graph

logger = logging.getLogger(__name__)


def _cache_path(task, k=12, tolerance=1e-9):
    tol_tag = f"{tolerance:.0e}".replace("-", "m")
    return os.path.join(CACHE_DIR, f"{task}_graphs_densegnn_knn{k}_tol{tol_tag}_source.pt")


def _load_matbench_task(task):
    return load_matbench_dataframe(task)


def _source_empty_unit_graph_fast(structure):
    """Source-compatible empty unit-cell graph without unused site fingerprints.

    DenseGNN's KNNUnitCell calls graph_builder.structure_to_empty_graph(), which
    also computes AGNI+OPS node attributes. In this PyTorch reproduction those
    node features are supplied from the separate source-style site-feature cache,
    so the graph cache only needs the attributes used by add_knn_bonds and
    add_edge_information: frac_coords, coords, atomic_number and lattice_matrix.
    """
    from networkx import MultiDiGraph

    graph = MultiDiGraph()
    frac_coords = np.array([site.frac_coords for site in structure.sites])
    frac_coords = crystal_graph.to_unit_cell(frac_coords)
    for node_idx, site in enumerate(structure.sites):
        graph.add_node(
            node_idx,
            atomic_number=site.specie.number,
            frac_coords=frac_coords[node_idx],
            coords=site.coords,
            **site.properties,
        )
    setattr(graph, "lattice_matrix", structure.lattice.matrix)
    return graph


def _graph_to_data_fast(graph, row, target_col):
    edges = list(graph.edges(data=True))
    if edges:
        # GraphDict.from_networkx(..., reverse_edge_indices=True) stores
        # [target, source] for every NetworkX edge (source, target).
        edge_index = torch.as_tensor(
            np.asarray([[t, s] for s, t, _ in edges]).T,
            dtype=torch.long,
        )
        distance = torch.as_tensor(
            np.asarray([d["distance"] for _, _, d in edges], dtype=np.float32)
        ).unsqueeze(-1)
        offset = torch.as_tensor(
            np.asarray([d["offset"] for _, _, d in edges], dtype=np.float32)
        )
        cell_translation = torch.as_tensor(
            np.asarray([d["cell_translation"] for _, _, d in edges], dtype=np.float32)
        )
    else:
        edge_index = torch.zeros(2, 0, dtype=torch.long)
        distance = torch.zeros(0, 1, dtype=torch.float32)
        offset = torch.zeros(0, 3, dtype=torch.float32)
        cell_translation = torch.zeros(0, 3, dtype=torch.float32)

    z = torch.as_tensor(
        np.asarray([data["atomic_number"] for _, data in graph.nodes(data=True)]),
        dtype=torch.long,
    )
    pos = torch.as_tensor(
        np.asarray([data["coords"] for _, data in graph.nodes(data=True)], dtype=np.float32)
    )
    frac_coords = torch.as_tensor(
        np.asarray([data["frac_coords"] for _, data in graph.nodes(data=True)], dtype=np.float32)
    )
    lattice = torch.as_tensor(
        np.array(getattr(graph, "lattice_matrix"), dtype=np.float32, copy=True),
        dtype=torch.float32,
    )
    return Data(
        z=z,
        pos=pos,
        frac_coords=frac_coords,
        y=torch.tensor([float(row[target_col])], dtype=torch.float32),
        lattice=lattice,
        edge_index=edge_index,
        edge_attr=distance,
        offset=offset,
        cell_translation=cell_translation,
        angle_index=_angle_index_from_targets(edge_index),
        num_nodes=int(z.shape[0]),
    )


def _angle_index_from_targets(edge_index):
    t2e = defaultdict(list)
    for edge_id in range(edge_index.shape[1]):
        t2e[int(edge_index[0, edge_id])].append(edge_id)
    asrc, adst = [], []
    for edges in t2e.values():
        for i, e1 in enumerate(edges):
            for j, e2 in enumerate(edges):
                if i != j:
                    asrc.append(e1)
                    adst.append(e2)
    if not asrc:
        return torch.zeros(2, 0, dtype=torch.long)
    return torch.tensor([asrc, adst], dtype=torch.long)


def build_densegnn_knn_cache(task, k=12, force=False):
    cache_path = _cache_path(task, k=k)
    if os.path.exists(cache_path) and not force:
        logger.info("Loading cached DenseGNN KNNUnitCell(k=%s) graphs: %s", k, cache_path)
        return torch.load(cache_path, weights_only=False)

    logger.info("Building source DenseGNN KNNUnitCell(k=%s,tol=1e-9) graphs for %s", k, task)

    df, target_col = _load_matbench_task(task)
    graphs = []
    for i, (_, row) in enumerate(df.iterrows()):
        graph = _source_empty_unit_graph_fast(row["structure"])
        graph = crystal_graph.add_knn_bonds(graph, k=k, tolerance=1e-9, inplace=True)
        graph = crystal_graph.add_edge_information(graph, inplace=True)
        graphs.append(_graph_to_data_fast(graph, row, target_col))
        if (i + 1) % 1000 == 0:
            logger.info("  Built %d/%d", i + 1, len(df))

    os.makedirs(CACHE_DIR, exist_ok=True)
    torch.save(graphs, cache_path)
    logger.info("Saved %d DenseGNN KNNUnitCell graphs to %s", len(graphs), cache_path)
    return graphs


def build_densegnn_knn12_cache(task, force=False):
    return build_densegnn_knn_cache(task, k=12, force=force)


def build_densegnn_knn12_reverse_cache(task, force=False):
    """Diagnostic cache with edge_index rows swapped."""
    rev_path = os.path.join(CACHE_DIR, f"{task}_graphs_densegnn_knn12_reverse.pt")
    if os.path.exists(rev_path) and not force:
        logger.info("Loading cached reversed DenseGNN KNNUnitCell graphs: %s", rev_path)
        return torch.load(rev_path, weights_only=False)
    graphs = build_densegnn_knn12_cache(task, force=False)
    rev_graphs = []
    for g in graphs:
        rg = g.clone()
        rg.edge_index = g.edge_index.flip(0).contiguous()
        rev_graphs.append(rg)
    os.makedirs(CACHE_DIR, exist_ok=True)
    torch.save(rev_graphs, rev_path)
    logger.info("Saved %d reversed DenseGNN KNNUnitCell graphs to %s", len(rev_graphs), rev_path)
    return rev_graphs


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=list(TASKS))
    parser.add_argument("--k", type=int, default=12)
    parser.add_argument("--force", action="store_true", default=False)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    build_densegnn_knn_cache(args.task, k=args.k, force=args.force)
