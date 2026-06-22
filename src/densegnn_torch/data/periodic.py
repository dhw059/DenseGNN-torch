"""Periodic neighbor utilities vendored for the DenseGNN reproduction."""
from __future__ import annotations

from typing import Union

import numpy as np
from pymatgen.optimization.neighbors import find_points_in_spheres


def range_neighbour_lattice(
    coordinates: np.ndarray,
    lattice: np.ndarray,
    max_distance: Union[float, None] = 4.0,
    max_neighbours: Union[int, None] = None,
    self_loops: bool = False,
    exclusive: bool = True,
    numerical_tol: float = 1e-8,
    manual_super_cell_radius: float | None = None,
    super_cell_tol_factor: float = 0.25,
) -> list:
    """Generate periodic range/KNN edges for a primitive unit cell.

    This is the small helper used by the original reproduction, copied here to
    keep the GitHub project self-contained.
    """
    if max_distance is None and max_neighbours is None:
        raise ValueError("Specify at least one of max_distance or max_neighbours.")

    volume_unit_cell = np.sum(np.abs(np.cross(lattice[0], lattice[1]) * lattice[2]))
    density_unit_cell = len(coordinates) / volume_unit_cell
    if max_neighbours is not None:
        estimated_nn_volume = max_neighbours / density_unit_cell
        estimated_nn_radius = abs(float(np.cbrt(estimated_nn_volume / np.pi * 3 / 4)))
    else:
        estimated_nn_radius = None

    if manual_super_cell_radius is not None:
        radius = max_distance if max_neighbours is None else abs(manual_super_cell_radius)
    elif max_distance is None:
        radius = estimated_nn_radius
    elif max_neighbours is None:
        radius = max_distance
    elif exclusive:
        radius = min(max_distance, estimated_nn_radius)
    else:
        radius = max(max_distance, estimated_nn_radius)

    index1 = index2 = offset_vectors = distances = None
    max_iter = 100
    iter_required = 0
    for i in range(max_iter):
        iter_required = i
        index1, index2, offset_vectors, distances = find_points_in_spheres(
            coordinates,
            coordinates,
            r=radius,
            pbc=np.array([True] * 3, dtype=int),
            lattice=lattice,
            tol=numerical_tol,
        )
        offset_vectors = offset_vectors.astype("i2")

        if not self_loops:
            no_self_loops = np.argwhere(~np.isclose(distances, 0)).reshape(-1)
            index1 = index1[no_self_loops]
            index2 = index2[no_self_loops]
            offset_vectors = offset_vectors[no_self_loops]
            distances = distances[no_self_loops]

        def reorder(order, *args):
            return [x[order] for x in args]

        def limit_to(counts, k, r, id1, id2, ov, dd, logical_reduce=None):
            splits = np.cumsum(counts)[:-1]
            id1_split = np.split(id1, splits)
            id2_split = np.split(id2, splits)
            ov_split = np.split(ov, splits)
            dd_split = np.split(dd, splits)
            if k is not None:
                mask_k = []
                for x in id1_split:
                    mask = np.zeros((len(x)), dtype="bool")
                    mask[:k] = True
                    mask_k.append(mask)
            else:
                mask_k = None
            if r is not None:
                mask_r = [x <= r + abs(numerical_tol) for x in dd_split]
            else:
                mask_r = None
            if k is not None and r is not None:
                mask = [logical_reduce(x1, x2) for x1, x2 in zip(mask_r, mask_k)]
            elif k is None:
                mask = mask_r
            else:
                mask = mask_k
            out_split = []
            for arr in [id1_split, id2_split, ov_split, dd_split]:
                out_split.append(np.concatenate([x[mask[i_node]] for i_node, x in enumerate(arr)], axis=0))
            return out_split

        sort_index = np.argsort(distances, kind="stable")
        index1, index2, offset_vectors, distances = reorder(
            sort_index, index1, index2, offset_vectors, distances
        )
        sort_index = np.argsort(index1, kind="stable")
        index1, index2, offset_vectors, distances = reorder(
            sort_index, index1, index2, offset_vectors, distances
        )

        if max_neighbours is None:
            break

        _, counts = np.unique(index1, return_counts=True)
        enough_nn = not (np.any(counts < max_neighbours) if len(counts) > 0 else 0 < max_neighbours)
        if max_distance is None:
            if not enough_nn:
                radius = radius * (1.0 + super_cell_tol_factor)
                continue
            index1, index2, offset_vectors, distances = limit_to(
                counts, max_neighbours, None, index1, index2, offset_vectors, distances
            )
            break

        enough_distance = radius >= max_distance
        if exclusive:
            if enough_nn or enough_distance:
                index1, index2, offset_vectors, distances = limit_to(
                    counts,
                    max_neighbours,
                    max_distance,
                    index1,
                    index2,
                    offset_vectors,
                    distances,
                    logical_reduce=np.logical_and,
                )
                break
            radius = radius * (1.0 + super_cell_tol_factor)
            continue

        if not enough_nn or not enough_distance:
            radius = radius * (1.0 + super_cell_tol_factor)
            continue
        index1, index2, offset_vectors, distances = limit_to(
            counts,
            max_neighbours,
            max_distance,
            index1,
            index2,
            offset_vectors,
            distances,
            logical_reduce=np.logical_or,
        )
        break

    if iter_required + 1 >= max_iter:
        raise ValueError("Exceeded maximum number of range extensions.")

    out_indices = np.concatenate(
        [np.expand_dims(index1, axis=-1), np.expand_dims(index2, axis=-1)],
        axis=-1,
    )
    return [out_indices, offset_vectors, distances]
