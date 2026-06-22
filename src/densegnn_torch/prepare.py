"""
Fixed infrastructure for autoresearch matbench_log_kvrh / matbench_log_gvrh.
DO NOT MODIFY — this is the read-only evaluation/data harness.

Provides:
  - Constants (TIME_BUDGET, CUTOFF, etc.)
  - Data loading (matbench_log_kvrh/gvrh with official 5-fold splits)
  - Crystal graph construction with angle indices (cached)
  - Site feature computation (BOP10+GSF8+AGNI32=50d, cached)
  - Evaluation function (MAE on original scale)
  - Feedback diagnostics (tercile decomposition, R²)
  - Pre-trained embedding loaders (Mat2Vec, CGCNN)
  - Scatter operations (portable, no torch_scatter)
  - Basis functions (BesselBasis, FourierAngleBasis)

Usage:
    python prepare.py                       # build+cache graphs for default task
    python prepare.py --task log_gvrh       # build for gvrh
    python prepare.py --check               # verify caches exist
"""
import os
import sys
import copy
import math
import csv
import time
import json
import argparse
import logging
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import KFold

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants (fixed, do not modify)
# ---------------------------------------------------------------------------

TIME_BUDGET = 7200          # 2 hours max (rely on early stop + max_epochs=300)
CUTOFF = 6.0                # neighbor cutoff in Angstroms
MAX_NEIGHBORS = 16          # max neighbors per atom
KFOLD_SPLITS = 5            # official matbench 5-fold
KFOLD_SEED = 42             # official matbench seed
DEFAULT_FOLD = 0            # default fold for fast iteration
DEFAULT_TASK = "log_kvrh"   # primary optimization target

# Site feature dimensions
BOP_DIM = 10
GSF_DIM = 8
AGNI_DIM = 32
SITE_FEAT_DIM = BOP_DIM + GSF_DIM + AGNI_DIM  # 50

# Task metadata
TASKS = {
    "log_kvrh": {"cls": "MatProjectLogKVRHDataset",
                 "sota": 0.0491, "baseline": 0.0555, "n_samples": 10987},
    "log_gvrh": {"cls": "MatProjectLogGVRHDataset",
                 "sota": 0.0682, "baseline": 0.0739, "n_samples": 10987},
    "phonons":  {"cls": "MatProjectPhononsDataset",
                 "sota": 28.9, "baseline": 26.37, "n_samples": 1265},
    "dielectric": {"cls": "MatProjectDielectricDataset",
                   "sota": 0.267, "baseline": 0.2091, "n_samples": 4764},
    "jdft2d":   {"cls": "MatProjectJdft2dDataset",
                 "sota": 33.4, "baseline": 30.16, "n_samples": 636},
    "perovskites": {"cls": "MatProjectPerovskitesDataset",
                    "sota": 0.028, "baseline": 999, "n_samples": 18928},
    # --- Jarvis Benchmark Datasets ---
    "jv_form_en":   {"jarvis_key": "formation_energy_peratom", "sota": 0.022, "n_samples": 55713},
    "jv_bandgap":   {"jarvis_key": "optb88vdw_bandgap",       "sota": 0.14,  "n_samples": 55713},
    "jv_tot_en":    {"jarvis_key": "optb88vdw_total_energy",   "sota": 0.033, "n_samples": 55623},
    "jv_ehull":     {"jarvis_key": "ehull",                    "sota": 0.06,  "n_samples": 55364},
    "jv_mbj_bg":    {"jarvis_key": "mbj_bandgap",             "sota": 0.31,  "n_samples": 18169},
    "jv_bulk_mod":  {"jarvis_key": "bulk_modulus_kv",          "sota": 10.4,  "n_samples": 636},
    "jv_shear_mod": {"jarvis_key": "shear_modulus_gv",         "sota": 9.5,   "n_samples": 636},
    "jv_exfol_en":  {"jarvis_key": "exfoliation_energy",       "sota": 42.0,  "n_samples": 812},
    "jv_epsx":      {"jarvis_key": "epsx",                     "sota": 0.50,  "n_samples": 44490},
    "jv_mepsx":     {"jarvis_key": "mepsx",                    "sota": 31.0,  "n_samples": 16809},
    "jv_diel":      {"jarvis_key": "dfpt_piezo_max_dielectric","sota": 0.55,  "n_samples": 4704},
    "jv_ph_cv":     {"jarvis_key": "ph_heat_capacity",         "sota": 25.0,  "n_samples": 12054},
    "jv_spillage":  {"jarvis_key": "spillage",                 "sota": 0.52,  "n_samples": 11375},
    "jv_slme":      {"jarvis_key": "slme",                     "sota": 5.0,   "n_samples": 9062},
    "jv_magmom":    {"jarvis_key": "magmom_oszicar",           "sota": 0.31,  "n_samples": 52210},
    "jv_kpoint":    {"jarvis_key": "kpoint_length_unit",       "sota": 5.6,   "n_samples": 55393},
    "jv_encut":     {"jarvis_key": "encut",                    "sota": 42.0,  "n_samples": 55387},
    "jv_seebeck":   {"jarvis_key": "n-Seebeck",               "sota": 23.0,  "n_samples": 23210},
    "jv_powfact":   {"jarvis_key": "n_powerfact",              "sota": 500.0, "n_samples": 23210},
    "jv_efg":       {"jarvis_key": "max_efg",                  "sota": 11.0,  "n_samples": 11865},
    "jv_e_mass":    {"jarvis_key": "avg_elec_mass",            "sota": 0.37,  "n_samples": 17642},
    "jv_h_mass":    {"jarvis_key": "avg_hole_mass",            "sota": 0.52,  "n_samples": 17642},
    "jv_epsy":      {"jarvis_key": "epsy",                     "sota": 0.50,  "n_samples": 44490},
    "jv_epsz":      {"jarvis_key": "epsz",                     "sota": 0.50,  "n_samples": 44490},
    "jv_mepsy":     {"jarvis_key": "mepsy",                    "sota": 31.0,  "n_samples": 16809},
    "jv_mepsz":     {"jarvis_key": "mepsz",                    "sota": 31.0,  "n_samples": 16809},
    "jv_dij":       {"jarvis_key": "dfpt_piezo_max_dij",       "sota": 18.0,  "n_samples": 3345},
}

PACKAGE_ROOT = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(PACKAGE_ROOT, os.pardir, os.pardir))
RESOURCE_DIR = os.path.join(PACKAGE_ROOT, "resources")
CACHE_DIR = os.environ.get("DENSEGNN_CACHE_DIR", os.path.join(PROJECT_ROOT, ".cache"))
MATSCHOLAR_CSV = os.environ.get(
    "MATSCHOLAR_CSV",
    os.path.join(RESOURCE_DIR, "matscholar.csv"),
)

# ---------------------------------------------------------------------------
# Scatter operations (portable, no torch_scatter dependency)
# ---------------------------------------------------------------------------

def scatter_sum(src, index, dim_size, dim=0):
    idx = index
    for _ in range(src.dim() - 1):
        idx = idx.unsqueeze(-1)
    idx = idx.expand_as(src)
    out = torch.zeros(dim_size, *src.shape[1:], dtype=src.dtype, device=src.device)
    out.scatter_add_(dim, idx, src)
    return out

def scatter_mean(src, index, dim_size, dim=0):
    total = scatter_sum(src, index, dim_size, dim)
    count = scatter_sum(
        torch.ones(src.size(0), 1, dtype=src.dtype, device=src.device),
        index, dim_size, dim)
    return total / count.clamp(min=1)

def scatter_softmax(src, index, dim_size):
    src_max = scatter_sum(src, index, dim_size).index_select(0, index)
    out = (src - src_max).exp()
    out_sum = scatter_sum(out, index, dim_size).index_select(0, index)
    return out / (out_sum + 1e-16)

# ---------------------------------------------------------------------------
# Basis functions
# ---------------------------------------------------------------------------

class BesselBasis(nn.Module):
    """Bessel radial basis with polynomial envelope (DimeNet/ALIGNN/MACE)."""

    def __init__(self, num_radial=40, cutoff=6.0, envelope_exponent=5,
                 trainable=True):
        super().__init__()
        self.cutoff = cutoff
        self.p = envelope_exponent
        freq = torch.arange(1, num_radial + 1, dtype=torch.float) * math.pi
        if trainable:
            self.frequencies = nn.Parameter(freq)
        else:
            self.register_buffer("frequencies", freq)
        p = envelope_exponent
        self.a = -(p + 1) * (p + 2) / 2
        self.b = p * (p + 2)
        self.c = -p * (p + 1) / 2

    def forward(self, dist):
        d = dist / self.cutoff
        p = self.p
        env = (1.0 / d + self.a * d.pow(p - 1) + self.b * d.pow(p)
               + self.c * d.pow(p + 1))
        env = torch.where(d < 1.0, env, torch.zeros_like(env))
        return env * torch.sin(self.frequencies * d)


class FourierAngleBasis(nn.Module):
    """Fourier cosine expansion for bond angles."""

    def __init__(self, num_basis=40):
        super().__init__()
        k = torch.arange(0, num_basis, dtype=torch.float)
        self.register_buffer("k", k)

    def forward(self, angles):
        return torch.cos(self.k * angles)

# ---------------------------------------------------------------------------
# Readout components
# ---------------------------------------------------------------------------

class MeanPooling(nn.Module):
    def forward(self, h, batch, batch_size):
        return scatter_mean(h, batch, dim_size=batch_size)


class OutputMLP(nn.Module):
    def __init__(self, in_dim, hidden_dims=None, out_dim=1, activation="silu"):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [in_dim, in_dim // 2]
        act_fn = {"silu": nn.SiLU, "relu": nn.ReLU,
                   "gelu": nn.GELU, "tanh": nn.Tanh}.get(activation, nn.SiLU)
        layers = []
        prev_dim = in_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(act_fn())
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, out_dim))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        return self.mlp(x)

# ---------------------------------------------------------------------------
# Pre-trained embeddings
# ---------------------------------------------------------------------------

_SYMBOL_TO_Z = {
    'H': 1, 'He': 2, 'Li': 3, 'Be': 4, 'B': 5, 'C': 6, 'N': 7, 'O': 8,
    'F': 9, 'Ne': 10, 'Na': 11, 'Mg': 12, 'Al': 13, 'Si': 14, 'P': 15,
    'S': 16, 'Cl': 17, 'Ar': 18, 'K': 19, 'Ca': 20, 'Sc': 21, 'Ti': 22,
    'V': 23, 'Cr': 24, 'Mn': 25, 'Fe': 26, 'Co': 27, 'Ni': 28, 'Cu': 29,
    'Zn': 30, 'Ga': 31, 'Ge': 32, 'As': 33, 'Se': 34, 'Br': 35, 'Kr': 36,
    'Rb': 37, 'Sr': 38, 'Y': 39, 'Zr': 40, 'Nb': 41, 'Mo': 42, 'Tc': 43,
    'Ru': 44, 'Rh': 45, 'Pd': 46, 'Ag': 47, 'Cd': 48, 'In': 49, 'Sn': 50,
    'Sb': 51, 'Te': 52, 'I': 53, 'Xe': 54, 'Cs': 55, 'Ba': 56, 'La': 57,
    'Ce': 58, 'Pr': 59, 'Nd': 60, 'Pm': 61, 'Sm': 62, 'Eu': 63, 'Gd': 64,
    'Tb': 65, 'Dy': 66, 'Ho': 67, 'Er': 68, 'Tm': 69, 'Yb': 70, 'Lu': 71,
    'Hf': 72, 'Ta': 73, 'W': 74, 'Re': 75, 'Os': 76, 'Ir': 77, 'Pt': 78,
    'Au': 79, 'Hg': 80, 'Tl': 81, 'Pb': 82, 'Bi': 83, 'Po': 84, 'At': 85,
    'Rn': 86, 'Fr': 87, 'Ra': 88, 'Ac': 89, 'Th': 90, 'Pa': 91, 'U': 92,
    'Np': 93, 'Pu': 94,
}


def _symbol_dict_to_z_tensor(data, max_z=104):
    sample = next(v for v in data.values() if v is not None)
    dim = len(sample)
    tensor = torch.zeros(max_z, dim)
    for sym, vals in data.items():
        if sym in ('Null', 'null', ''):
            continue
        z = _SYMBOL_TO_Z.get(sym)
        if z is not None and z < max_z:
            tensor[z] = torch.tensor(vals, dtype=torch.float32)
    return tensor


class Mat2VecEmbedding(nn.Module):
    """Mat2Vec 200-dim element embeddings from 3.3M papers (Word2Vec)."""

    def __init__(self, output_dim=64, freeze=False, max_z=104):
        super().__init__()
        csv_path = MATSCHOLAR_CSV
        if not os.path.exists(csv_path):
            raise FileNotFoundError(
                "Mat2Vec embedding CSV is not bundled because it is not used by "
                "the accepted DenseGNN reproduction. Set MATSCHOLAR_CSV to use "
                "legacy Mat2Vec-based architectures."
            )
        data = {}
        with open(csv_path, 'r') as f:
            reader = csv.reader(f)
            next(reader)
            for row in reader:
                data[row[0].strip()] = [float(x) for x in row[1:]]
        embed_tensor = _symbol_dict_to_z_tensor(data, max_z)
        embed_dim = embed_tensor.shape[1]  # 200

        if freeze:
            self.register_buffer('embedding', embed_tensor)
        else:
            self.embedding = nn.Parameter(embed_tensor)

        self.proj = nn.Sequential(
            nn.Linear(embed_dim, output_dim), nn.SiLU(),
            nn.Linear(output_dim, output_dim))

    def forward(self, z):
        z_clamped = z.long().clamp(0, self.embedding.shape[0] - 1)
        return self.proj(self.embedding[z_clamped])


class CGCNNFeatures(nn.Module):
    """CGCNN 92-dim K-hot atom features with learnable projection."""

    def __init__(self, output_dim=64, max_z=100):
        super().__init__()
        from component_library.embeddings._khot_data import KHOT_EMBEDDINGS
        feat_dim = len(KHOT_EMBEDDINGS[1])  # 92
        embedding = torch.zeros(max_z, feat_dim)
        for i in range(max_z):
            if (i + 1) in KHOT_EMBEDDINGS:
                embedding[i] = torch.tensor(KHOT_EMBEDDINGS[i + 1],
                                            dtype=torch.float)
        self.register_buffer("embedding", embedding)
        self.fc = nn.Linear(feat_dim, output_dim)

    def forward(self, z):
        feat = self.embedding[z.long() - 1]
        return self.fc(feat)


# ---------------------------------------------------------------------------
# Bond Character Vector (physics-informed edge descriptor)
# ---------------------------------------------------------------------------

class BondCharacterVector(nn.Module):
    """7-dim physics edge features: EN diff, EN geo, reduced mass, etc."""

    EN = [0.0,
        2.20, 0.00, 0.98, 1.57, 2.04, 2.55, 3.04, 3.44, 3.98, 0.00,
        0.93, 1.31, 1.61, 1.90, 2.19, 2.58, 3.16, 0.00, 0.82, 1.00,
        1.36, 1.54, 1.63, 1.66, 1.55, 1.83, 1.88, 1.91, 1.90, 1.65,
        1.81, 2.01, 2.18, 2.55, 2.96, 3.00, 0.82, 0.95, 1.22, 1.33,
        1.60, 2.16, 1.90, 2.20, 2.28, 2.20, 1.93, 1.69, 1.78, 1.96,
        2.05, 2.10, 2.66, 2.60, 0.79, 0.89, 1.10, 1.12, 1.13, 1.14,
        1.13, 1.17, 1.20, 1.20, 1.10, 1.22, 1.23, 1.24, 1.25, 1.10,
        1.27, 1.30, 1.50, 2.36, 1.90, 2.20, 2.20, 2.28, 2.54, 2.00,
        1.62, 2.33, 2.02, 2.00, 2.20, 2.20, 0.70, 0.90, 1.10, 1.30,
        1.50, 1.38, 1.36, 1.28, 1.30, 1.30, 1.30, 1.30, 1.30, 1.30,
    ]
    MASS = [0.0,
        1.008, 4.003, 6.941, 9.012, 10.81, 12.01, 14.01, 16.00, 19.00, 20.18,
        22.99, 24.31, 26.98, 28.09, 30.97, 32.07, 35.45, 39.95, 39.10, 40.08,
        44.96, 47.87, 50.94, 52.00, 54.94, 55.85, 58.93, 58.69, 63.55, 65.38,
        69.72, 72.63, 74.92, 78.97, 79.90, 83.80, 85.47, 87.62, 88.91, 91.22,
        92.91, 95.95, 98.00, 101.1, 102.9, 106.4, 107.9, 112.4, 114.8, 118.7,
        121.8, 127.6, 126.9, 131.3, 132.9, 137.3, 138.9, 140.1, 140.9, 144.2,
        145.0, 150.4, 152.0, 157.3, 158.9, 162.5, 164.9, 167.3, 168.9, 173.0,
        175.0, 178.5, 180.9, 183.8, 186.2, 190.2, 192.2, 195.1, 197.0, 200.6,
        204.4, 207.2, 209.0, 209.0, 210.0, 222.0, 223.0, 226.0, 227.0, 232.0,
        231.0, 238.0, 237.0, 244.0, 243.0, 247.0, 247.0, 251.0, 252.0, 257.0,
    ]
    COVALENT_R = [0.0,
        0.31, 0.28, 1.28, 0.96, 0.84, 0.76, 0.71, 0.66, 0.57, 0.58,
        1.66, 1.41, 1.21, 1.11, 1.07, 1.05, 1.02, 1.06, 2.03, 1.76,
        1.70, 1.60, 1.53, 1.39, 1.39, 1.32, 1.26, 1.24, 1.32, 1.22,
        1.22, 1.20, 1.19, 1.20, 1.20, 1.16, 2.20, 1.95, 1.90, 1.75,
        1.64, 1.54, 1.47, 1.46, 1.42, 1.39, 1.45, 1.44, 1.42, 1.39,
        1.39, 1.38, 1.39, 1.40, 2.44, 2.15, 2.07, 2.04, 2.03, 2.01,
        1.99, 1.98, 1.98, 1.96, 1.94, 1.92, 1.92, 1.89, 1.90, 1.87,
        1.87, 1.75, 1.70, 1.62, 1.51, 1.44, 1.41, 1.36, 1.36, 1.32,
        1.45, 1.46, 1.48, 1.40, 1.50, 1.50, 2.60, 2.21, 2.15, 2.06,
        2.00, 1.96, 1.90, 1.87, 1.80, 1.69, 1.68, 1.68, 1.65, 1.67,
    ]

    def __init__(self, output_dim=24, max_z=100):
        super().__init__()
        self.register_buffer("en", torch.tensor(self.EN[:max_z + 1], dtype=torch.float))
        self.register_buffer("mass", torch.tensor(self.MASS[:max_z + 1], dtype=torch.float))
        self.register_buffer("cov_r", torch.tensor(self.COVALENT_R[:max_z + 1], dtype=torch.float))
        self.mlp = nn.Sequential(
            nn.Linear(7, output_dim), nn.SiLU(),
            nn.Linear(output_dim, output_dim))

    def forward(self, z_src, z_dst, dist):
        en_s = self.en[z_src.long()]
        en_d = self.en[z_dst.long()]
        m_s = self.mass[z_src.long()]
        m_d = self.mass[z_dst.long()]
        r_s = self.cov_r[z_src.long()]
        r_d = self.cov_r[z_dst.long()]
        d = dist.squeeze(-1) if dist.dim() > 1 else dist
        en_diff = (en_s - en_d).abs() / 4.0
        en_geo = (en_s * en_d).sqrt() / 4.0
        mu = (m_s * m_d) / (m_s + m_d + 1e-6)
        mu_norm = mu / 100.0
        inv_sqrt_mu = (1.0 / (mu.sqrt() + 1e-4)).clamp(max=5.0)
        r_sum = r_s + r_d + 1e-4
        bond_strain = ((d - r_sum) / r_sum).clamp(-3.0, 3.0)
        bond_ratio = (d / (r_sum + 1e-4)).clamp(0.0, 5.0)
        overlap = (torch.exp((-d / (r_sum + 1e-4)).clamp(min=-10.0))
                   * en_s * en_d / 16.0).clamp(max=2.0)
        features = torch.stack([
            en_diff, en_geo, mu_norm, inv_sqrt_mu,
            bond_strain, bond_ratio, overlap
        ], dim=-1)
        return self.mlp(features)

# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def _get_graph_cache_path(task, cutoff=CUTOFF, max_neighbors=MAX_NEIGHBORS):
    if cutoff == CUTOFF and max_neighbors == MAX_NEIGHBORS:
        return os.path.join(CACHE_DIR, f'{task}_graphs.pt')
    return os.path.join(CACHE_DIR, f'{task}_graphs_c{cutoff:.0f}_k{max_neighbors}.pt')

def _get_graph_cache_voronoi(task):
    return os.path.join(CACHE_DIR, f'{task}_graphs_voronoi.pt')


def build_graphs_voronoi(task=DEFAULT_TASK):
    """Build crystal graphs using Voronoi tessellation (coGN-style).
    Better for perovskites (5-atom structures) — no cutoff/k needed.
    """
    cache_path = _get_graph_cache_voronoi(task)
    if os.path.exists(cache_path):
        logger.info(f"Loading cached Voronoi graphs: {cache_path}")
        return torch.load(cache_path, weights_only=False)

    logger.info(f"Building Voronoi graphs for {task} (this may take a while)...")
    from pymatgen.core import Structure, Lattice
    from pymatgen.analysis.local_env import VoronoiNN
    from torch_geometric.data import Data

    from densegnn_torch.data.matbench import load_raw_list
    from densegnn_torch.data.periodic import range_neighbour_lattice

    raw_list = load_raw_list(task)
    vnn = VoronoiNN(tol=0.5, cutoff=10.0)
    graphs = []

    for i, d in enumerate(raw_list):
        try:
            struct = Structure(Lattice(d.lattice.numpy()),
                               d.z.numpy().tolist(),
                               d.pos.numpy(),
                               coords_are_cartesian=True)
            src_list, dst_list, dist_list = [], [], []
            for site_idx in range(len(struct)):
                try:
                    neighbors = vnn.get_nn_info(struct, site_idx)
                    for nn_info in neighbors:
                        j = nn_info['site_index']
                        dd = struct.get_distance(site_idx, j)
                        src_list.append(site_idx)
                        dst_list.append(j)
                        dist_list.append(dd)
                except Exception:
                    pass

            if len(src_list) == 0:
                # Fallback to simple KNN
                pos = np.ascontiguousarray(d.pos.numpy(), dtype=np.float64)
                lat = np.ascontiguousarray(d.lattice.numpy(), dtype=np.float64)
                idx, img, dist = range_neighbour_lattice(pos, lat, 6.0, 12, False)
                ei = torch.tensor(idx.T, dtype=torch.long)
                ea = torch.tensor(dist, dtype=torch.float32).unsqueeze(-1)
            else:
                ei = torch.tensor([src_list, dst_list], dtype=torch.long)
                ea = torch.tensor(dist_list, dtype=torch.float32).unsqueeze(-1)

            # Angle indices
            t2e = defaultdict(list)
            for e_i in range(ei.shape[1]):
                t2e[ei[1, e_i].item()].append(e_i)
            asrc, adst = [], []
            for elist in t2e.values():
                for a, e1 in enumerate(elist):
                    for b, e2 in enumerate(elist):
                        if a != b:
                            asrc.append(e1)
                            adst.append(e2)
            ai = (torch.tensor([asrc, adst], dtype=torch.long) if asrc
                  else torch.zeros(2, 0, dtype=torch.long))

            graphs.append(Data(z=d.z, pos=d.pos, y=d.y, edge_index=ei,
                               edge_attr=ea, angle_index=ai, num_nodes=d.num_nodes))
        except Exception as e:
            # Fallback
            graphs.append(Data(z=d.z, pos=d.pos, y=d.y,
                               edge_index=torch.zeros(2, 0, dtype=torch.long),
                               edge_attr=torch.zeros(0, 1),
                               angle_index=torch.zeros(2, 0, dtype=torch.long),
                               num_nodes=d.num_nodes))

        if (i + 1) % 500 == 0:
            logger.info(f"  Voronoi {i+1}/{len(raw_list)}")

    os.makedirs(CACHE_DIR, exist_ok=True)
    torch.save(graphs, cache_path)
    logger.info(f"Saved {len(graphs)} Voronoi graphs to {cache_path}")
    return graphs


def _get_site_feat_cache_path(task):
    return os.path.join(CACHE_DIR, f'{task}_site_feats_50d.pt')


def build_graphs(task=DEFAULT_TASK, cutoff=CUTOFF, max_neighbors=MAX_NEIGHBORS):
    """Build crystal graphs with angle indices from matbench data.

    Returns list of torch_geometric Data objects.
    """
    cache_path = _get_graph_cache_path(task, cutoff, max_neighbors)
    if os.path.exists(cache_path):
        logger.info(f"Loading cached graphs: {cache_path}")
        return torch.load(cache_path, weights_only=False)

    logger.info(f"Building graphs for {task} (first time, ~10 min for 11K)...")
    from torch_geometric.data import Data

    from densegnn_torch.data.matbench import load_raw_list
    from densegnn_torch.data.periodic import range_neighbour_lattice

    raw_list = load_raw_list(task)
    graphs = []
    for i, d in enumerate(raw_list):
        pos = np.ascontiguousarray(d.pos.numpy(), dtype=np.float64)
        lat = np.ascontiguousarray(d.lattice.numpy(), dtype=np.float64)
        idx, img, dist = range_neighbour_lattice(pos, lat, cutoff, max_neighbors, False)
        if len(idx) == 0:
            idx, img, dist = range_neighbour_lattice(
                pos, lat, cutoff * 2, max_neighbors, False)
        ei = torch.tensor(idx.T, dtype=torch.long)
        ea = torch.tensor(dist, dtype=torch.float32).unsqueeze(-1)
        # Angle indices for 3-body interaction
        t2e = defaultdict(list)
        for e_i in range(ei.shape[1]):
            t2e[ei[1, e_i].item()].append(e_i)
        asrc, adst = [], []
        for elist in t2e.values():
            for a, e1 in enumerate(elist):
                for b, e2 in enumerate(elist):
                    if a != b:
                        asrc.append(e1)
                        adst.append(e2)
        ai = (torch.tensor([asrc, adst], dtype=torch.long) if asrc
              else torch.zeros(2, 0, dtype=torch.long))
        graphs.append(Data(z=d.z, pos=d.pos, y=d.y, edge_index=ei,
                           edge_attr=ea, angle_index=ai, num_nodes=d.num_nodes))
        if (i + 1) % 1000 == 0:
            logger.info(f"  Built {i+1}/{len(raw_list)}")

    os.makedirs(CACHE_DIR, exist_ok=True)
    torch.save(graphs, cache_path)
    logger.info(f"Saved {len(graphs)} graphs to {cache_path}")
    return graphs


def build_jarvis_graphs(task, cutoff=CUTOFF, max_neighbors=MAX_NEIGHBORS):
    """Build crystal graphs from Jarvis DFT-3D data.

    Downloads via jarvis-tools, converts to pymatgen, builds graphs.
    Returns (graphs, raw_structures_for_site_feat).
    """
    jarvis_key = TASKS[task]["jarvis_key"]
    cache_path = _get_graph_cache_path(task, cutoff, max_neighbors)
    raw_cache = os.path.join(CACHE_DIR, f'{task}_raw.pt')

    if os.path.exists(cache_path) and os.path.exists(raw_cache):
        logger.info(f"Loading cached Jarvis graphs: {cache_path}")
        graphs = torch.load(cache_path, weights_only=False)
        raw_list = torch.load(raw_cache, weights_only=False)
        return graphs, raw_list

    logger.info(f"Building Jarvis graphs for {task} ({jarvis_key})...")
    from jarvis.db.figshare import data as jdata
    from pymatgen.core.structure import Structure
    from pymatgen.core.lattice import Lattice
    from torch_geometric.data import Data

    from densegnn_torch.data.periodic import range_neighbour_lattice

    dft_3d = jdata("dft_3d")
    logger.info(f"  Downloaded {len(dft_3d)} JARVIS entries")

    # Filter valid entries
    valid = []
    for entry in dft_3d:
        val = entry.get(jarvis_key)
        atoms = entry.get("atoms")
        if val is None or atoms is None:
            continue
        if isinstance(val, str) and val.lower() in ("na", "none", ""):
            continue
        try:
            val = float(val)
        except (ValueError, TypeError):
            continue
        valid.append((atoms, val))
    logger.info(f"  {len(valid)} valid entries for {jarvis_key}")

    graphs = []
    raw_list = []
    for i, (atoms_dict, label) in enumerate(valid):
        try:
            struct = Structure(
                Lattice(atoms_dict["lattice_mat"]),
                atoms_dict["elements"],
                atoms_dict["coords"],
                coords_are_cartesian=atoms_dict.get("cartesian", False))

            z = torch.tensor([s.specie.Z for s in struct.sites], dtype=torch.long)
            pos = torch.tensor(struct.cart_coords, dtype=torch.float32)
            lattice = torch.tensor(struct.lattice.matrix, dtype=torch.float32)
            y = torch.tensor([label], dtype=torch.float32)

            pos_np = np.ascontiguousarray(pos.numpy(), dtype=np.float64)
            lat_np = np.ascontiguousarray(lattice.numpy(), dtype=np.float64)
            idx_arr, img, dist = range_neighbour_lattice(
                pos_np, lat_np, cutoff, max_neighbors, False)
            if len(idx_arr) == 0:
                idx_arr, img, dist = range_neighbour_lattice(
                    pos_np, lat_np, cutoff * 2, max_neighbors, False)
            if len(idx_arr) == 0:
                continue

            ei = torch.tensor(idx_arr.T, dtype=torch.long)
            ea = torch.tensor(dist, dtype=torch.float32).unsqueeze(-1)

            # Angle indices
            t2e = defaultdict(list)
            for e_i in range(ei.shape[1]):
                t2e[ei[1, e_i].item()].append(e_i)
            asrc, adst = [], []
            for elist in t2e.values():
                for a, e1 in enumerate(elist):
                    for b, e2 in enumerate(elist):
                        if a != b:
                            asrc.append(e1); adst.append(e2)
            ai = (torch.tensor([asrc, adst], dtype=torch.long) if asrc
                  else torch.zeros(2, 0, dtype=torch.long))

            g = Data(z=z, pos=pos, y=y, edge_index=ei, edge_attr=ea,
                     angle_index=ai, num_nodes=len(z))
            graphs.append(g)

            # Raw data for site features
            raw_list.append(Data(z=z, pos=pos, lattice=lattice,
                                 y=y, num_nodes=len(z)))
        except Exception as e:
            if i < 5:
                logger.warning(f"  Skip entry {i}: {e}")
            continue

        if (i + 1) % 5000 == 0:
            logger.info(f"  Processed {i+1}/{len(valid)} ({len(graphs)} ok)")

    os.makedirs(CACHE_DIR, exist_ok=True)
    torch.save(graphs, cache_path)
    torch.save(raw_list, raw_cache)
    logger.info(f"Saved {len(graphs)} Jarvis graphs to {cache_path}")
    return graphs, raw_list


def build_raw_list(task=DEFAULT_TASK):
    """Load raw dataset (needed for site feature computation)."""
    from densegnn_torch.data.matbench import load_raw_list

    return load_raw_list(task)

# ---------------------------------------------------------------------------
# Site features
# ---------------------------------------------------------------------------

def _featurize_single(args):
    """Compute 50d site features for one structure (worker function)."""
    from matminer.featurizers.site.bonding import BondOrientationalParameter
    from matminer.featurizers.site.rdf import GaussianSymmFunc
    from matminer.featurizers.site.fingerprint import AGNIFingerprints
    from pymatgen.core import Structure, Lattice

    idx, z_np, pos_np, lattice_np = args
    try:
        struct = Structure(Lattice(lattice_np), z_np.tolist(), pos_np,
                           coords_are_cartesian=True)
        n = len(struct)
        bop = BondOrientationalParameter(max_l=BOP_DIM, compute_w=False,
                                          compute_w_hat=False)
        gsf = GaussianSymmFunc()
        agni = AGNIFingerprints()
        feats = np.zeros((n, SITE_FEAT_DIM), dtype=np.float32)
        for i in range(n):
            off = 0
            for obj, dim in [(bop, BOP_DIM), (gsf, GSF_DIM), (agni, AGNI_DIM)]:
                try:
                    f = obj.featurize(struct, i)
                    feats[i, off:off+dim] = np.array(f[:dim], dtype=np.float32)
                except Exception:
                    pass
                off += dim
        return idx, np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    except Exception:
        return idx, None


def load_site_features(task=DEFAULT_TASK):
    """Load cached site features (fast, no raw data needed)."""
    cache_path = _get_site_feat_cache_path(task)
    if os.path.exists(cache_path):
        logger.info(f"Loading cached site features: {cache_path}")
        cached = torch.load(cache_path, weights_only=False)
        if cached and len(cached) > 0 and cached[0].shape[-1] == SITE_FEAT_DIM:
            return cached
    return None


def compute_site_features(raw_list, task=DEFAULT_TASK, n_workers=8):
    """Compute and cache 50d site features (BOP10+GSF8+AGNI32)."""
    cached = load_site_features(task)
    if cached is not None:
        return cached
    cache_path = _get_site_feat_cache_path(task)

    from concurrent.futures import ProcessPoolExecutor, as_completed
    logger.info(f"Computing {SITE_FEAT_DIM}d features for {len(raw_list)} structs "
                f"(workers={n_workers})...")
    t0 = time.time()
    work = [(i, d.z.numpy(), d.pos.numpy(), d.lattice.numpy())
            for i, d in enumerate(raw_list)]
    results = [None] * len(raw_list)
    n_done = n_failed = 0
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futs = {pool.submit(_featurize_single, w): w[0] for w in work}
        for fut in as_completed(futs):
            idx, feats = fut.result()
            if feats is not None:
                results[idx] = torch.tensor(feats, dtype=torch.float32)
            else:
                results[idx] = torch.zeros(len(raw_list[idx].z), SITE_FEAT_DIM,
                                            dtype=torch.float32)
                n_failed += 1
            n_done += 1
            if n_done % 1000 == 0:
                r = n_done / (time.time() - t0)
                logger.info(f"  {n_done}/{len(raw_list)} "
                            f"({n_failed} fail, {r:.0f}/s)")

    os.makedirs(CACHE_DIR, exist_ok=True)
    torch.save(results, cache_path)
    logger.info(f"Done: {n_failed} failures, {time.time()-t0:.0f}s -> {cache_path}")
    return results

# ---------------------------------------------------------------------------
# Data splits & dataloaders
# ---------------------------------------------------------------------------

def get_fold_splits(n_samples, fold=DEFAULT_FOLD):
    """Get train/val indices for a given fold."""
    kfold = KFold(n_splits=KFOLD_SPLITS, shuffle=True, random_state=KFOLD_SEED)
    splits = list(kfold.split(np.zeros(n_samples)))
    return splits[fold]


def make_dataloaders(graphs, site_feats, fold=DEFAULT_FOLD, batch_size=128,
                     train_idx=None, val_idx=None, train_workers=4, val_workers=2,
                     normalize_site_feats=True):
    """Create train/val dataloaders with z-score normalization.

    Avoids deepcopy: normalizes in-place on first call, caches stats.
    Returns: train_loader, val_loader, label_mean, label_std, sf_mean, sf_std
    """
    from torch_geometric.loader import DataLoader

    # Attach site features to graphs (in-place, fast)
    for g, sf in zip(graphs, site_feats):
        g.site_feat = sf

    if train_idx is None or val_idx is None:
        train_idx, val_idx = get_fold_splits(len(graphs), fold)
    train_idx = list(train_idx)
    val_idx = list(val_idx)
    train_data = [graphs[i] for i in train_idx]
    val_data = [graphs[i] for i in val_idx]

    # Check if already normalized (avoid double-normalization on reuse)
    if not getattr(graphs[0], '_normalized', False):
        # Label normalization (z-score from training set)
        labels = torch.stack([d.y for d in train_data])
        label_mean = labels.mean().item()
        # Match sklearn StandardScaler used by Matbench/DenseGNN reference code
        # (population standard deviation, ddof=0).
        label_std = max(labels.std(unbiased=False).item(), 1e-8)

        if normalize_site_feats:
            # Existing project default: z-score site descriptors from the train split.
            all_sf = torch.cat([d.site_feat for d in train_data], dim=0)
            sf_mean = all_sf.mean(dim=0)
            sf_std = all_sf.std(dim=0, unbiased=False).clamp(min=1e-6)
        else:
            # DenseGNN source uses AGNI/OPS node descriptors as raw model inputs;
            # the hyper-file scaler is for targets, not node attributes.
            sf_mean = torch.zeros_like(train_data[0].site_feat[0])
            sf_std = torch.ones_like(train_data[0].site_feat[0])

        # Normalize all graphs in-place
        for d in graphs:
            d.y = (d.y - label_mean) / label_std
            d.site_feat = (d.site_feat - sf_mean) / sf_std
            d._normalized = True

        # Store stats on first graph for retrieval
        graphs[0]._label_mean = label_mean
        graphs[0]._label_std = label_std
        graphs[0]._sf_mean = sf_mean
        graphs[0]._sf_std = sf_std
    else:
        label_mean = graphs[0]._label_mean
        label_std = graphs[0]._label_std
        sf_mean = graphs[0]._sf_mean
        sf_std = graphs[0]._sf_std

    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        num_workers=train_workers,
        pin_memory=True,
        persistent_workers=(train_workers > 0),
    )
    val_loader = DataLoader(
        val_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=val_workers,
        pin_memory=True,
        persistent_workers=(val_workers > 0),
    )
    return train_loader, val_loader, label_mean, label_std, sf_mean, sf_std

# ---------------------------------------------------------------------------
# Evaluation (DO NOT CHANGE -- this is the fixed metric)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_mae(model, val_loader, label_mean, label_std, device):
    """Evaluate model on validation set. Returns MAE on original scale.

    This is the GROUND TRUTH metric. Lower is better.
    Current best: 0.0518 (V12, fold-0, log_kvrh)
    SOTA target:  0.0491 (coNGN)
    """
    model.eval()
    preds, targets = [], []
    for batch in val_loader:
        batch = batch.to(device)
        pred = model(batch).squeeze(-1)
        preds.append((pred * label_std + label_mean).cpu())
        targets.append((batch.y.squeeze(-1) * label_std + label_mean).cpu())
    preds = torch.cat(preds).numpy()
    targets = torch.cat(targets).numpy()
    mae = float(np.abs(preds - targets).mean())
    return mae, preds, targets

# ---------------------------------------------------------------------------
# Feedback diagnostics
# ---------------------------------------------------------------------------

def feedback(preds, targets):
    """Compute feedback metrics: MAE, RMSE, R², tercile decomposition."""
    fb = {}
    fb["mae"] = float(np.abs(preds - targets).mean())
    fb["rmse"] = float(np.sqrt(np.mean((preds - targets) ** 2)))

    order = np.argsort(targets)
    n = len(targets)
    lo, mi, hi = order[:n // 3], order[n // 3:2 * n // 3], order[2 * n // 3:]
    fb["mae_low"] = float(np.abs(preds[lo] - targets[lo]).mean())
    fb["mae_mid"] = float(np.abs(preds[mi] - targets[mi]).mean())
    fb["mae_high"] = float(np.abs(preds[hi] - targets[hi]).mean())
    fb["lf_ratio"] = float(fb["mae_high"] / max(fb["mae_low"], 1e-8))

    ss_res = np.sum((preds - targets) ** 2)
    ss_tot = np.sum((targets - targets.mean()) ** 2)
    fb["r2"] = float(1 - ss_res / max(ss_tot, 1e-8))

    # Diagnosis
    diag = []
    lf = fb["lf_ratio"]
    if lf < 0.5:
        diag.append(f"LOW_MODULUS_BIAS: SEVERE (ratio={lf:.2f}, soft materials hardest)")
    elif lf < 0.8:
        diag.append(f"LOW_MODULUS_BIAS: MODERATE (ratio={lf:.2f})")
    else:
        diag.append(f"BALANCE: OK (ratio={lf:.2f})")
    diag.append(f"R2={fb['r2']:.4f}")
    fb["diagnosis"] = diag
    return fb

# ---------------------------------------------------------------------------
# Main (one-time data prep)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default=DEFAULT_TASK, choices=list(TASKS.keys()))
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--n_workers", type=int, default=8)
    args = parser.parse_args()

    task = args.task
    graph_cache = _get_graph_cache_path(task)
    sf_cache = _get_site_feat_cache_path(task)

    if args.check:
        g_ok = os.path.exists(graph_cache)
        s_ok = os.path.exists(sf_cache)
        print(f"Graphs: {'OK' if g_ok else 'MISSING'} ({graph_cache})")
        print(f"SiteFeats: {'OK' if s_ok else 'MISSING'} ({sf_cache})")
        if not (g_ok and s_ok):
            print(f"\nRun: python prepare.py --task {task}")
            sys.exit(1)
        else:
            graphs = torch.load(graph_cache, weights_only=False)
            print(f"\n{len(graphs)} graphs ready for autoresearch!")
    else:
        t0 = time.time()
        # Build graphs
        graphs = build_graphs(task)
        print(f"Graphs: {len(graphs)} ({time.time()-t0:.0f}s)")

        # Compute site features
        raw_list = build_raw_list(task)
        site_feats = compute_site_features(raw_list, task, args.n_workers)
        print(f"Site features: {len(site_feats)} x {SITE_FEAT_DIM}d")

        # Verify fold split
        ti, vi = get_fold_splits(len(graphs))
        print(f"Fold 0: {len(ti)} train, {len(vi)} val")
        print(f"Total time: {time.time()-t0:.0f}s")
        print(f"\nReady for autoresearch on {task}!")
