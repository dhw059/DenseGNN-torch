"""Minimal DenseGNN crystal graph utilities.

Only the source-compatible functions required by the accepted reproduction are
included here. They are adapted from the released DenseGNN/KG-CNN crystal graph
builder to avoid importing a sibling DenseGNN checkout.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Optional, Union

import numpy as np
from networkx import MultiDiGraph
from pymatgen.optimization.neighbors import find_points_in_spheres


def to_unit_cell(frac_coords):
    """Map fractional coordinates into the [0, 1) unit cell."""
    return frac_coords % 1.0 % 1.0


def get_attr_from_graph(graph: MultiDiGraph, attr_name: str, make_copy: bool = False):
    if not hasattr(graph, attr_name):
        raise AttributeError(f"Missing graph attribute: {attr_name}")
    out = getattr(graph, attr_name)
    return deepcopy(out) if make_copy else out


def estimate_nn_radius_from_density(
    k: int,
    coordinates: np.ndarray,
    lattice: np.ndarray,
    empirical_tol_factor: float = 0.0,
) -> float:
    volume_unit_cell = np.sum(np.abs(np.cross(lattice[0], lattice[1]) * lattice[2]))
    density_unit_cell = len(coordinates) / volume_unit_cell
    estimated_nn_volume = k / density_unit_cell
    estimated_nn_radius = abs(float(np.cbrt(estimated_nn_volume / np.pi * 3 / 4)))
    return estimated_nn_radius * (1.0 + empirical_tol_factor)


def add_knn_bonds(
    graph: MultiDiGraph,
    k: int = 12,
    max_radius: float = 10.0,
    tolerance: Optional[float] = None,
    inplace: bool = False,
) -> MultiDiGraph:
    """Add source-compatible DenseGNN KNNUnitCell bonds."""
    lattice = np.asarray(get_attr_from_graph(graph, "lattice_matrix", make_copy=True), dtype=np.float64)
    frac_coords = np.asarray([data[1] for data in graph.nodes(data="frac_coords")], dtype=np.float64)
    coords = frac_coords @ lattice
    if max_radius is None:
        max_radius = estimate_nn_radius_from_density(k, coords, lattice, 0.1)

    index1, index2, offset_vectors, distances = find_points_in_spheres(
        coords,
        coords,
        r=max_radius,
        pbc=np.array([True] * 3, dtype=int),
        lattice=lattice,
        tol=1e-8,
    )
    offset_vectors = offset_vectors.astype("i2")
    no_self_loops = np.argwhere(~np.isclose(distances, 0)).reshape(-1)
    index1 = index1[no_self_loops]
    index2 = index2[no_self_loops]
    offset_vectors = offset_vectors[no_self_loops]
    distances = distances[no_self_loops]

    new_graph = graph if inplace else deepcopy(graph)
    for node_idx in range(new_graph.number_of_nodes()):
        idxs = np.argwhere(index1 == node_idx)[:, 0]
        sorted_idxs = idxs[np.argsort(distances[idxs])]
        if len(sorted_idxs) < k:
            return add_knn_bonds(new_graph, k=k, max_radius=max_radius * 2, inplace=True)
        if tolerance is not None:
            cutoff = distances[sorted_idxs[k - 1]] + tolerance
            edge_idxs = idxs[np.argwhere(distances[idxs] <= cutoff)][:, 0]
        else:
            edge_idxs = sorted_idxs[:k]
        for edge_idx in edge_idxs:
            new_graph.add_edge(
                index2[edge_idx],
                index1[edge_idx],
                cell_translation=offset_vectors[edge_idx],
                distance=distances[edge_idx],
            )
    return new_graph


def add_edge_information(
    graph: MultiDiGraph,
    inplace: bool = False,
    frac_offset: bool = False,
    offset: bool = True,
    distance: bool = True,
) -> MultiDiGraph:
    """Add DenseGNN edge offsets and distances to a unit-cell graph."""
    new_graph = graph if inplace else deepcopy(graph)
    if graph.number_of_edges() == 0:
        return new_graph

    frac_coords1 = []
    frac_coords2 = []
    cell_translations = []
    for e in new_graph.edges(data="cell_translation"):
        frac_coords1.append(new_graph.nodes[e[0]]["frac_coords"])
        cell_translations.append(e[2])
        frac_coords2.append(new_graph.nodes[e[1]]["frac_coords"])

    frac_coords1 = np.array(frac_coords1)
    frac_coords2 = np.array(frac_coords2)
    cell_translations = np.array(cell_translations)
    frac_offset_values = frac_coords2 - (frac_coords1 + cell_translations)
    offset_values = frac_offset_values @ get_attr_from_graph(new_graph, "lattice_matrix")
    distance_values = np.linalg.norm(offset_values, axis=-1) if distance else None

    for i, e in enumerate(new_graph.edges(data=True)):
        if frac_offset:
            e[2]["frac_offset"] = frac_offset_values[i]
        if offset:
            e[2]["offset"] = offset_values[i]
        if distance:
            e[2]["distance"] = distance_values[i]
    return new_graph
