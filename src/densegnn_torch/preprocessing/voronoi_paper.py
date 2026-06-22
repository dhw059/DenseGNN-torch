"""Build Voronoi graph cache with `voronoi_ridge_area` edge feature.

Faithful PyTorch port of DenseGNN's `VoronoiUnitCell` preprocessor
(kgcnn/crystal/graph_builder.py:add_voronoi_bonds).

Key differences from existing build_graphs_voronoi (pymatgen.VoronoiNN):
  - Uses scipy.spatial.Voronoi on a 3x3x3 supercell (proper periodic handling)
  - Computes face area via 3D polygon vertex coordinates (not VoronoiNN weight)
  - Filters edges with min_ridge_area threshold
  - Stores BOTH distance and ridge_area as 2-d edge_attr
"""
from __future__ import annotations
import os, sys, time, logging
import numpy as np
import torch
from scipy.spatial import ConvexHull, Voronoi
from torch_geometric.data import Data

from densegnn_torch.data.matbench import load_raw_list
from densegnn_torch.prepare import CACHE_DIR

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
if not logger.handlers:
    h = logging.StreamHandler()
    h.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
    logger.addHandler(h)

def _ridge_area_kgcnn(ridge_points):
    """Match kgcnn.crystal.graph_builder.get_ridge_area."""
    ridge_points = np.asarray(ridge_points, dtype=np.float64)
    if ridge_points.size == 0:
        return 0.0
    while ridge_points.shape[0] <= 3:
        ridge_points = np.append(ridge_points, np.expand_dims(ridge_points[0], 0), 0)
    return float(ConvexHull(ridge_points, qhull_options='QJ').area / 2.0)


def _supercell_grid_frac(lattice, frac, size=(1,1,1)):
    """Build 3x3x3 grid of fractional coords. Returns (sx, sy, sz, n_atoms, 3)."""
    sx, sy, sz = size
    n = len(frac)
    out = np.zeros((2*sx+1, 2*sy+1, 2*sz+1, n, 3), dtype=np.float64)
    for ix, dx in enumerate(range(-sx, sx+1)):
        for iy, dy in enumerate(range(-sy, sy+1)):
            for iz, dz in enumerate(range(-sz, sz+1)):
                out[ix, iy, iz] = frac + np.array([dx, dy, dz])
    return out


def voronoi_edges(pos_cart, lattice, min_ridge_area=0.0):
    """Compute Voronoi edges for a unit cell with periodic 3x3x3 expansion.

    Args:
      pos_cart: (N, 3) Cartesian coords of atoms in unit cell
      lattice: (3, 3) lattice matrix (row vectors)
      min_ridge_area: filter out edges with ridge area below this

    Returns:
      edge_index: (2, E) kgcnn tensor convention [target, source] after
        GraphDict.from_networkx(..., reverse_edge_indices=True)
      distance: (E,) Euclidean distance
      ridge_area: (E,) Voronoi ridge area
    """
    n = pos_cart.shape[0]
    # frac coords
    inv = np.linalg.inv(lattice)
    frac = pos_cart @ inv
    expanded_frac = _supercell_grid_frac(lattice, frac, (1, 1, 1))   # shape (3,3,3,n,3)
    expanded_cart = expanded_frac @ lattice
    flat = expanded_cart.reshape(-1, 3)

    if len(flat) < 5:
        return np.zeros((2, 0), dtype=np.int64), np.zeros(0), np.zeros(0)

    try:
        vor = Voronoi(flat)
    except Exception as e:
        logger.warning(f"Voronoi failed: {e}")
        return np.zeros((2, 0), dtype=np.int64), np.zeros(0), np.zeros(0)

    # Mirror kgcnn.crystal.graph_builder.add_voronoi_bonds:
    # unravel ridge point ids, take reversed source-in-center edges plus
    # target-in-center edges. This preserves kgcnn's edge orientation and
    # duplicates cell-internal ridges in both directions.
    ridge_points_unraveled = np.array(np.unravel_index(vor.ridge_points, expanded_cart.shape[:-1]))
    ridge_points_unraveled = np.moveaxis(ridge_points_unraveled, np.arange(3), np.roll(np.arange(3), 1))
    source_in_center = np.argwhere(np.all(ridge_points_unraveled[:, 0, :3] == 1, axis=-1))[:, 0]
    target_in_center = np.argwhere(np.all(ridge_points_unraveled[:, 1, :3] == 1, axis=-1))[:, 0]
    if len(source_in_center) + len(target_in_center) == 0:
        return np.zeros((2, 0), dtype=np.int64), np.zeros(0), np.zeros(0)

    edge_info = np.vstack([
        ridge_points_unraveled[source_in_center][:, [1, 0]],
        ridge_points_unraveled[target_in_center],
    ])
    ridge_ids = np.concatenate([source_in_center, target_in_center])
    edge_indices = edge_info[:, :, -1].astype(np.int64)

    dists = np.array([
        np.linalg.norm(expanded_cart[tuple(edge_info[i][0])] - expanded_cart[tuple(edge_info[i][1])])
        for i in range(len(edge_indices))
    ], dtype=np.float64)
    areas = np.array([
        _ridge_area_kgcnn(vor.vertices[vor.ridge_vertices[i]])
        for i in ridge_ids
    ], dtype=np.float64)

    # Filter by min_ridge_area
    if min_ridge_area > 0:
        m = areas > min_ridge_area
        edge_indices = edge_indices[m]; dists = dists[m]; areas = areas[m]

    # KG-CNN reverses networkx edge indices when converting to GraphDict:
    # graph edge (source, target) -> tensor edge_index [target, source].
    # GINELITE then aggregates messages into edge_index[:, 0].
    return edge_indices[:, [1, 0]].T.astype(np.int64), dists, areas


def build_voronoi_paper_cache(task, recompute=False, min_ridge_area=0.01):
    """Build Voronoi cache with ridge_area for a matbench task."""
    mra_tag = str(min_ridge_area).replace('.', 'p')
    cache_path = os.path.join(CACHE_DIR, f'{task}_graphs_voronoi_paper_mra{mra_tag}_kgcnnidx.pt')
    if os.path.exists(cache_path) and not recompute:
        logger.info(f"Cache exists: {cache_path}")
        return torch.load(cache_path, weights_only=False)

    raw_list = load_raw_list(task)
    logger.info(
        f"Building Voronoi+ridge_area for {task} "
        f"(n={len(raw_list)}, min_ridge_area={min_ridge_area})..."
    )

    graphs = []
    t0 = time.time()
    for i, d in enumerate(raw_list):
        try:
            pos = d.pos.numpy().astype(np.float64)
            lat = d.lattice.numpy().astype(np.float64)
            ei, dists, areas = voronoi_edges(
                pos, lat, min_ridge_area=min_ridge_area
            )
            ea = np.stack([dists, areas], axis=-1).astype(np.float32)  # (E, 2)
            ei_t = torch.tensor(ei, dtype=torch.long)
            ea_t = torch.tensor(ea, dtype=torch.float32)
            graphs.append(Data(z=d.z, pos=d.pos, y=d.y,
                               edge_index=ei_t, edge_attr=ea_t,
                               num_nodes=d.num_nodes,
                               lattice=d.lattice))
        except Exception as e:
            logger.warning(f"Skipping graph {i}: {e}")
            graphs.append(Data(z=d.z, pos=d.pos, y=d.y,
                               edge_index=torch.zeros(2, 0, dtype=torch.long),
                               edge_attr=torch.zeros(0, 2),
                               num_nodes=d.num_nodes,
                               lattice=d.lattice))
        if (i + 1) % 200 == 0:
            elapsed = time.time() - t0
            eta = elapsed * (len(raw_list) - i - 1) / (i + 1)
            logger.info(f"  {task}: {i+1}/{len(raw_list)} elapsed={elapsed:.0f}s eta={eta:.0f}s")

    os.makedirs(CACHE_DIR, exist_ok=True)
    torch.save(graphs, cache_path)
    logger.info(f"Saved {len(graphs)} graphs to {cache_path}")
    return graphs


if __name__ == '__main__':
    tasks = sys.argv[1:] if len(sys.argv) > 1 else ['jdft2d', 'phonons']
    for t in tasks:
        build_voronoi_paper_cache(t)
