"""
Autoresearch matbench_log_kvrh — V12 architecture optimization.
Baseline: FreqGNN V12 + Site Features (MAE=0.0518, fold-0).
Target: Beat SOTA 0.0491 (coNGN).

THIS IS THE ONLY FILE THE AGENT MODIFIES.
Usage: python train.py
       python train.py --task log_gvrh
"""
import os, sys, copy, gc, math, time, json, atexit
from collections import Counter
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import KFold

from densegnn_torch.prepare import (
    CUTOFF, TIME_BUDGET, SITE_FEAT_DIM, TASKS, DEFAULT_TASK, CACHE_DIR,
    build_graphs, build_raw_list, compute_site_features, load_site_features,
    make_dataloaders, evaluate_mae, feedback, get_fold_splits,
    scatter_sum, scatter_softmax, scatter_mean,
    BesselBasis, FourierAngleBasis,
    MeanPooling, OutputMLP,
    Mat2VecEmbedding, CGCNNFeatures, BondCharacterVector,
)

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------

NODE_DIM = 64
EDGE_DIM = 64
STATE_DIM = 32
DEPTH = 6
EMBED_MODE = 'tri'  # global: 'tri', 'no_site', 'no_mat2vec', 'cgcnn_only'
NUM_RADIAL = 40
BCV_DIM = 24
NUM_ANGLE_BASIS = 40

BATCH_SIZE = 128
LR = 5e-4
WEIGHT_DECAY = 0.0
DROPOUT = 0.0
GRAD_CLIP = 5.0
PATIENCE = 40
LR_PATIENCE = 20
LR_FACTOR = 0.5
MIN_LR = 1e-6
MAX_EPOCHS = 300
FOLD = 0

LOSS_TYPE = 'l1'           # 'l1' or 'huber'
HUBER_DELTA = 0.1
SCHEDULER_TYPE = 'plateau'  # 'plateau' or 'cosine' or 'onecycle'
PEROV_DESC_DIM = 8
MATMINER_FEAT_DIM = 160
SELECTED_MATMINER_DIM = 24

# ---------------------------------------------------------------------------
# Site Feature Embedding
# ---------------------------------------------------------------------------

class SiteFeatureEmbed(nn.Module):
    """Project pre-computed 50d site features to node embedding dimension."""
    def __init__(self, site_feat_dim, output_dim=64):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(site_feat_dim, output_dim), nn.SiLU(),
            nn.Linear(output_dim, output_dim))

    def forward(self, site_feat):
        site_feat = torch.nan_to_num(site_feat, nan=0.0)
        return self.proj(site_feat)

# ---------------------------------------------------------------------------
# Node Embedding: TriSource (Mat2Vec + CGCNN + SiteFeatures)
# ---------------------------------------------------------------------------

class TriSourceNodeEmbed(nn.Module):
    """Mat2Vec(64) + CGCNN(64) + SiteFeatures(64) → concat → MLP → 64.

    embed_mode controls which sources are active:
      'tri'        = all 3 (default)
      'no_site'    = Mat2Vec + CGCNN only
      'no_mat2vec' = CGCNN + SiteFeatures only
      'cgcnn_only' = CGCNN only
    """
    def __init__(self, site_feat_dim, output_dim=64, embed_mode=None):
        super().__init__()
        if embed_mode is None:
            embed_mode = EMBED_MODE  # use global default
        self.embed_mode = embed_mode
        n_sources = 0
        if embed_mode != 'cgcnn_only' and embed_mode != 'no_mat2vec':
            self.mat2vec = Mat2VecEmbedding(output_dim=output_dim, freeze=False)
            n_sources += 1
        else:
            self.mat2vec = None
        self.cgcnn = CGCNNFeatures(output_dim=output_dim)
        n_sources += 1
        if embed_mode != 'no_site' and embed_mode != 'cgcnn_only':
            self.site_embed = SiteFeatureEmbed(site_feat_dim, output_dim)
            n_sources += 1
        else:
            self.site_embed = None
        self.fuse = nn.Sequential(
            nn.Linear(output_dim * n_sources, output_dim), nn.SiLU(),
            nn.Linear(output_dim, output_dim))

    def forward(self, z, site_feat):
        parts = [self.cgcnn(z)]
        if self.mat2vec is not None:
            parts.insert(0, self.mat2vec(z))
        if self.site_embed is not None:
            parts.append(self.site_embed(site_feat))
        return self.fuse(torch.cat(parts, dim=-1))

# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Paper DenseGNN Embedding: Mat2Vec + mass + en + AGNI (exact paper config)
# ---------------------------------------------------------------------------

class PaperDenseGNNEmbed(nn.Module):
    """Exact DenseGNN paper embedding: Mat2Vec(200) + mass(1) + en(1) + AGNI(32) → MLP → dim.

    AGNI fingerprints are extracted from the last 32 dims of the 50d site_feat
    vector (which is [BOP(10)|GSF(8)|AGNI(32)]).
    """
    def __init__(self, output_dim=64):
        super().__init__()
        self.mat2vec = Mat2VecEmbedding(output_dim=200, freeze=False)
        # mat2vec proj outputs 200d (we override to keep raw 200d)
        # Actually Mat2VecEmbedding projects to output_dim. We need raw 200d.
        # Rebuild: just use the raw embedding + simple proj at the end
        self.mat2vec.proj = nn.Identity()  # bypass internal projection, keep 200d

        # mass + en from BCV lookup tables
        from densegnn_torch.prepare import BondCharacterVector
        bcv = BondCharacterVector(output_dim=24)
        self.register_buffer('mass', bcv.mass.clone())  # (max_z,)
        self.register_buffer('en', bcv.en.clone())      # (max_z,)

        # AGNI: last 32 dims of 50d site_feat
        self.agni_start = 18  # BOP(10) + GSF(8) = 18, AGNI starts at 18

        # Concat: mat2vec(200) + mass(1) + en(1) + agni(32) = 234d → project
        self.fuse = nn.Sequential(
            nn.Linear(200 + 1 + 1 + 32, output_dim), nn.SiLU(),
            nn.Linear(output_dim, output_dim))

    def forward(self, z, site_feat):
        z_long = z.long().clamp(0, self.mat2vec.embedding.shape[0] - 1)
        mv = self.mat2vec.embedding[z_long]  # (N, 200) raw Mat2Vec
        m = self.mass[z_long].unsqueeze(-1)  # (N, 1)
        e = self.en[z_long].unsqueeze(-1)    # (N, 1)
        agni = site_feat[:, self.agni_start:]  # (N, 32)
        return self.fuse(torch.cat([mv, m, e, agni], dim=-1))


# Edge Embedding: BCV + BesselBasis + Physics Bypass
# ---------------------------------------------------------------------------

class BCVConcatEdge(nn.Module):
    """BesselBasis(64) + BCV(24) + PhysicsBypass(3) → concat → MLP → 64."""
    def __init__(self, rbf_dim=40, bcv_dim=24, edge_dim=64,
                 use_physics_bypass=True):
        super().__init__()
        self.use_physics_bypass = use_physics_bypass
        self.rbf_proj = nn.Sequential(
            nn.Linear(rbf_dim, edge_dim), nn.SiLU(),
            nn.Linear(edge_dim, edge_dim))
        self.bcv_proj = nn.Sequential(
            nn.Linear(bcv_dim, edge_dim), nn.SiLU(),
            nn.Linear(edge_dim, edge_dim))
        bypass_dim = 3 if use_physics_bypass else 0
        self.fuse = nn.Sequential(
            nn.Linear(edge_dim * 2 + bypass_dim, edge_dim), nn.SiLU(),
            nn.Linear(edge_dim, edge_dim))

    def forward(self, rbf, bcv, physics_bypass=None):
        parts = [self.rbf_proj(rbf), self.bcv_proj(bcv)]
        if self.use_physics_bypass and physics_bypass is not None:
            parts.append(physics_bypass)
        return self.fuse(torch.cat(parts, dim=-1))

# ---------------------------------------------------------------------------
# EFA: Euclidean Fast Attention (adapted from Nature Machine Intelligence)
# Linear O(n) global attention with 3D Rotary Position Embedding
# ---------------------------------------------------------------------------

def _lebedev_grid_50():
    """Lebedev quadrature grid with 50 points on the unit sphere.
    Returns: grid_u (50, 3), grid_w (50,) — directions and weights."""
    # 50-point Lebedev grid (octahedral symmetry)
    # Pre-computed points and weights for spherical integration
    pts = []
    wts = []
    # 6 vertices of octahedron (weight a1)
    a1 = 0.012698412698412698
    for signs in [(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)]:
        pts.append(signs); wts.append(a1)
    # 12 edge midpoints (weight a2)
    a2 = 0.022574955908289243
    s = 1.0 / math.sqrt(2.0)
    for i in range(3):
        for s1 in [s, -s]:
            for s2 in [s, -s]:
                p = [0.0, 0.0, 0.0]
                p[i] = s1; p[(i+1)%3] = s2
                pts.append(tuple(p)); wts.append(a2)
    # 8 face centers (weight a3)
    a3 = 0.021093750000000000
    s = 1.0 / math.sqrt(3.0)
    for s1 in [s, -s]:
        for s2 in [s, -s]:
            for s3 in [s, -s]:
                pts.append((s1, s2, s3)); wts.append(a3)
    # 24 additional points (weight b)
    b = 0.020173335537918873
    u = 0.30151134457776363
    v = 0.9534625892455924
    for i in range(3):
        for su in [u, -u]:
            for sv in [v, -v]:
                p = [0.0, 0.0, 0.0]
                p[i] = su; p[(i+1)%3] = sv
                pts.append(tuple(p)); wts.append(b)
                p2 = [0.0, 0.0, 0.0]
                p2[i] = sv; p2[(i+1)%3] = su
                pts.append(tuple(p2)); wts.append(b)
    # Normalize weights to sum to 4π (surface of unit sphere)
    import torch
    grid_u = torch.tensor(pts[:50], dtype=torch.float32)
    grid_w = torch.tensor(wts[:50], dtype=torch.float32)
    grid_w = grid_w / grid_w.sum() * 4.0 * math.pi
    # Normalize directions
    grid_u = grid_u / grid_u.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    return grid_u, grid_w


class EuclideanFastAttention(nn.Module):
    """Euclidean Fast Attention — O(n) global attention with 3D RoPE.

    Core idea from arxiv:2412.08541 (Nature Machine Intelligence):
    1. Project atom positions onto Lebedev grid directions
    2. Apply Rotary Position Embedding (RoPE) to encode 3D geometry
    3. Linear attention (no softmax) → O(n) complexity
    4. Numerical integration over sphere via quadrature weights

    Simplified for scalar features (no equivariant tensors needed for kvrh).
    """

    def __init__(self, node_dim, num_heads=4, max_freq=math.pi,
                 num_grid=50):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = node_dim // num_heads
        assert node_dim % num_heads == 0

        # Q, K, V projections
        self.q_proj = nn.Linear(node_dim, node_dim)
        self.k_proj = nn.Linear(node_dim, node_dim)
        self.v_proj = nn.Linear(node_dim, node_dim)
        self.out_proj = nn.Linear(node_dim, node_dim)

        # RoPE frequencies: theta_i = max_freq * i / (head_dim/2)
        half_d = self.head_dim // 2
        theta = max_freq * torch.arange(half_d, dtype=torch.float32) / half_d
        self.register_buffer('theta', theta)

        # Lebedev quadrature grid (50 points on unit sphere)
        grid_u, grid_w = _lebedev_grid_50()
        self.register_buffer('grid_u', grid_u)   # (M, 3)
        self.register_buffer('grid_w', grid_w)   # (M,)

        self.norm = nn.LayerNorm(node_dim)

    def _apply_rope(self, x, sin, cos):
        """Apply rotary position embedding: x * cos + rotate(x) * sin."""
        # x: (N, M, H, D), sin/cos: (N, M, D)
        sin = sin.unsqueeze(2)  # (N, M, 1, D)
        cos = cos.unsqueeze(2)  # (N, M, 1, D)
        # Rotate pairs: [-x1, x0, -x3, x2, ...]
        x_rot = torch.stack([-x[..., 1::2], x[..., ::2]], dim=-1)
        x_rot = x_rot.reshape(x.shape)
        return x * cos + x_rot * sin

    def forward(self, h, pos, batch, batch_size):
        """Global attention over all atoms in each graph.

        Args:
            h: (N, node_dim) node features
            pos: (N, 3) atom positions
            batch: (N,) graph membership
            batch_size: number of graphs
        Returns:
            h_updated: (N, node_dim)
        """
        N, D = h.shape
        H = self.num_heads
        Dh = self.head_dim
        M = self.grid_u.shape[0]  # grid points

        # Q, K, V projections → multi-head
        q = self.q_proj(h).view(N, H, Dh)  # (N, H, Dh)
        k = self.k_proj(h).view(N, H, Dh)  # (N, H, Dh)
        v = self.v_proj(h).view(N, H, Dh)  # (N, H, Dh)

        # Project positions onto grid directions: x_ij = pos_i · grid_j
        x = torch.einsum('nd,md->nm', pos, self.grid_u)  # (N, M)

        # Compute RoPE sin/cos
        angles = x.unsqueeze(-1) * self.theta.unsqueeze(0).unsqueeze(0)  # (N,M,Dh/2)
        sin = torch.sin(angles).repeat(1, 1, 2)  # (N, M, Dh)
        cos = torch.cos(angles).repeat(1, 1, 2)  # (N, M, Dh)

        # Expand q, k for grid: (N, H, Dh) → (N, M, H, Dh)
        q = q.unsqueeze(1).expand(-1, M, -1, -1)
        k = k.unsqueeze(1).expand(-1, M, -1, -1)

        # Apply RoPE
        q = self._apply_rope(q, sin, cos)  # (N, M, H, Dh)
        k = self._apply_rope(k, sin, cos)  # (N, M, H, Dh)

        # Scale queries
        q = q / math.sqrt(Dh)

        # Flatten heads into feature dim for linear attention
        q = q.reshape(N, M, -1)      # (N, M, H*Dh)
        k = k.reshape(N, M, -1)      # (N, M, H*Dh)
        v_flat = v.reshape(N, -1)     # (N, H*Dh)

        # Linear attention: kv = sum_i(k_i ⊗ v_i) per graph, then q · kv
        # kv: (N, M, D_qk, D_v)
        kv = torch.einsum('nmk,nv->nmkv', k, v_flat)  # (N, M, HD, HD)

        # Aggregate per graph
        kv_graph = scatter_sum(kv, batch, dim_size=batch_size)  # (B, M, HD, HD)
        kv_per_node = kv_graph[batch]  # (N, M, HD, HD) broadcast back

        # Attention output with numerical integration
        y = torch.einsum('nmd,nmdv,m->nv', q, kv_per_node, self.grid_w)  # (N, HD)

        # Output projection + residual
        out = self.out_proj(y.view(N, D))
        return self.norm(h + out)


# ---------------------------------------------------------------------------
# Convolution: AttentiveGRU (proven best from v1-v6)
# ---------------------------------------------------------------------------

class AttentiveGRUConv(nn.Module):
    def __init__(self, units, edge_dim=0):
        super().__init__()
        in_dim = 2 * units + (edge_dim if edge_dim > 0 else 0)
        self.use_edges = edge_dim > 0
        self.align = nn.Sequential(nn.Linear(in_dim, 1), nn.LeakyReLU(0.2))
        self.context = nn.Sequential(nn.Linear(in_dim, units), nn.ELU())
        self.gru = nn.GRUCell(units, units)

    def forward(self, h, edge_index, edge_attr=None):
        N = h.size(0)
        src, dst = edge_index[0], edge_index[1]
        parts = [h[dst], h[src]]
        if self.use_edges and edge_attr is not None:
            parts.append(edge_attr)
        cat = torch.cat(parts, dim=-1)
        alpha = scatter_softmax(self.align(cat).squeeze(-1), dst, dim_size=N)
        msg = scatter_sum(alpha.unsqueeze(-1) * self.context(cat), dst, dim_size=N)
        return self.gru(msg, h)

# ---------------------------------------------------------------------------
# 3-Body: SimpleTripletUpdate (reduces HF bias)
# ---------------------------------------------------------------------------

class SimpleTripletUpdate(nn.Module):
    def __init__(self, edge_dim, num_angle_basis=40, hidden_dim=64):
        super().__init__()
        self.angle_basis = FourierAngleBasis(num_basis=num_angle_basis)
        self.triplet_mlp = nn.Sequential(
            nn.Linear(num_angle_basis + edge_dim, hidden_dim),
            nn.SiLU(), nn.Linear(hidden_dim, edge_dim))

    def forward(self, e, pos, edge_index, angle_index):
        if angle_index.shape[1] == 0:
            return e
        src, dst = edge_index[0], edge_index[1]
        vec = pos[dst] - pos[src]
        va, vb = vec[angle_index[0]], vec[angle_index[1]]
        cos_a = (torch.sum(va * vb, dim=-1, keepdim=True) /
                 (va.norm(dim=-1, keepdim=True) * vb.norm(dim=-1, keepdim=True) + 1e-8))
        angles = torch.acos(cos_a.clamp(-1, 1))
        feat = torch.cat([self.angle_basis(angles), e[angle_index[0]]], dim=-1)
        agg = scatter_sum(self.triplet_mlp(feat), angle_index[0], dim_size=e.size(0))
        return e + agg

# ---------------------------------------------------------------------------
# mHC-FusionBlock: Multi-Head Cross-channel 3D Stereoscopic Fusion
# ---------------------------------------------------------------------------
#
# V12 problem: sequential pipeline (edges→nodes, angles→edges, n+e→state)
# mHC solution: simultaneous 3-channel update with cross-channel attention
#
#   ┌──────┐    cross     ┌──────┐    cross     ┌──────┐
#   │ Node │◄────────────►│ Edge │◄────────────►│Graph │
#   │  h   │              │  e   │              │  s   │
#   └──┬───┘              └──┬───┘              └──┬───┘
#      │ 3D residual         │ 3D residual         │ 3D residual
#      │ h + Δh + g_e·Δe    │ e + Δe + g_n·Δn    │ s + Δs
#      │     + g_s·Δs       │     + g_s·Δs       │
#      ▼                     ▼                     ▼
#   h_out                  e_out                  s_out

class CrossChannelGate(nn.Module):
    """Learnable gate for cross-channel injection: g = sigmoid(W·x + b)."""
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        return torch.sigmoid(self.proj(x))


class mHCFusionBlock(nn.Module):
    """Multi-Head Cross-channel 3D Fusion Block.

    Three channels update simultaneously, each receiving input from the other two:
      Node channel: AttentiveGRU(h, e) + state_injection + edge_injection
      Edge channel: Triplet(e, angles) + node_pair_injection + state_injection
      Graph channel: aggregate(h, e) + self_update

    3D Residual: h_out = h + Δh + gate_e2n·Δe_agg + gate_s2n·Δs_broadcast
    """

    def __init__(self, node_dim, edge_dim, state_dim, num_angle_basis=40):
        super().__init__()
        # --- Channel 1: Node update ---
        self.conv = AttentiveGRUConv(node_dim, edge_dim=edge_dim)
        self.node_norm = nn.LayerNorm(node_dim)

        # Cross: state → node injection
        self.state_to_node = nn.Sequential(
            nn.Linear(state_dim, node_dim), nn.SiLU())
        self.gate_s2n = CrossChannelGate(state_dim, node_dim)

        # Cross: edge → node injection (aggregate neighbor edge updates)
        self.edge_to_node = nn.Sequential(
            nn.Linear(edge_dim, node_dim), nn.SiLU())
        self.gate_e2n = CrossChannelGate(edge_dim, node_dim)

        # --- Channel 2: Edge update ---
        self.triplet = SimpleTripletUpdate(edge_dim, num_angle_basis)
        self.edge_norm = nn.LayerNorm(edge_dim)

        # Cross: node pair → edge injection
        self.node_to_edge = nn.Sequential(
            nn.Linear(2 * node_dim, edge_dim), nn.SiLU())
        self.gate_n2e = CrossChannelGate(2 * node_dim, edge_dim)

        # Cross: state → edge injection
        self.state_to_edge = nn.Sequential(
            nn.Linear(state_dim, edge_dim), nn.SiLU())
        self.gate_s2e = CrossChannelGate(state_dim, edge_dim)

        # --- Channel 3: Graph state update ---
        s_in = node_dim + edge_dim + state_dim
        self.state_mlp = nn.Sequential(
            nn.Linear(s_in, state_dim), nn.SiLU(),
            nn.Linear(state_dim, state_dim))
        self.state_norm = nn.LayerNorm(state_dim)

    def forward(self, h, e, state, pos, edge_index, angle_index,
                batch, batch_edge, batch_size):
        src, dst = edge_index[0], edge_index[1]
        N = h.size(0)

        # ============ Channel 1: Node update ============
        # Core: attention-weighted message passing with GRU
        h_conv = self.conv(h, edge_index, e)

        # Cross-injection from state (broadcast to all nodes)
        s_broadcast = state[batch]                          # (N, state_dim)
        g_s2n = self.gate_s2n(s_broadcast)                  # (N, node_dim)
        h_from_s = g_s2n * self.state_to_node(s_broadcast)  # gated state→node

        # Cross-injection from edges (aggregate neighbor edges to node)
        e_agg = scatter_mean(e, dst, dim_size=N)            # (N, edge_dim)
        g_e2n = self.gate_e2n(e_agg)                        # (N, node_dim)
        h_from_e = g_e2n * self.edge_to_node(e_agg)         # gated edge→node

        # 3D Residual: node skip + conv update + edge injection + state injection
        h_new = h + self.node_norm(h_conv + h_from_s + h_from_e)

        # ============ Channel 2: Edge update ============
        # Core: 3-body angle interaction
        e_3b = self.triplet(e, pos, edge_index, angle_index)

        # Cross-injection from node pairs
        n_pair = torch.cat([h[src], h[dst]], dim=-1)        # (M, 2*node_dim)
        g_n2e = self.gate_n2e(n_pair)                       # (M, edge_dim)
        e_from_n = g_n2e * self.node_to_edge(n_pair)        # gated node→edge

        # Cross-injection from state (broadcast to all edges)
        s_edge = state[batch_edge]                           # (M, state_dim)
        g_s2e = self.gate_s2e(s_edge)                        # (M, edge_dim)
        e_from_s = g_s2e * self.state_to_edge(s_edge)        # gated state→edge

        # 3D Residual: edge skip + triplet update + node injection + state injection
        e_new = e + self.edge_norm(e_3b - e + e_from_n + e_from_s)

        # ============ Channel 3: Graph state update ============
        # Aggregate updated nodes and edges
        mean_h = scatter_mean(h_new, batch, dim_size=batch_size)
        mean_e = scatter_mean(e_new, batch_edge, dim_size=batch_size)
        s_new = self.state_mlp(torch.cat([mean_h, mean_e, state], dim=-1))

        # Residual for state
        state_new = state + self.state_norm(s_new)

        return h_new, e_new, state_new


# Keep original FusionBlock for comparison
class FusionBlock(nn.Module):
    """Original V12 sequential block (for reference/fallback)."""
    def __init__(self, node_dim, edge_dim, state_dim, num_angle_basis=40):
        super().__init__()
        self.conv = AttentiveGRUConv(node_dim, edge_dim=edge_dim)
        self.triplet = SimpleTripletUpdate(edge_dim, num_angle_basis)
        e_in = 2 * node_dim + edge_dim + state_dim
        self.edge_mlp = nn.Sequential(
            nn.Linear(e_in, edge_dim), nn.SiLU(),
            nn.Linear(edge_dim, edge_dim))
        s_in = edge_dim + node_dim + state_dim
        self.state_mlp = nn.Sequential(
            nn.Linear(s_in, state_dim), nn.SiLU(),
            nn.Linear(state_dim, state_dim))
        self.node_norm = nn.LayerNorm(node_dim)
        self.edge_norm = nn.LayerNorm(edge_dim)

    def forward(self, h, e, state, pos, edge_index, angle_index,
                batch, batch_edge, batch_size):
        src, dst = edge_index[0], edge_index[1]
        h_new = self.node_norm(self.conv(h, edge_index, e))
        e_3b = self.edge_norm(self.triplet(e, pos, edge_index, angle_index))
        e_new = self.edge_mlp(torch.cat([h_new[dst], h_new[src], e_3b,
                                          state[batch_edge]], dim=-1))
        mean_e = scatter_mean(e_new, batch_edge, dim_size=batch_size)
        mean_n = scatter_mean(h_new, batch, dim_size=batch_size)
        state_new = self.state_mlp(torch.cat([mean_e, mean_n, state], dim=-1))
        return h_new, e_new, state_new

# ---------------------------------------------------------------------------
# Full Model: FreqGNN V12
# ---------------------------------------------------------------------------

def _scatter(src, index, dim_size, reduce='sum'):
    """Flexible scatter: sum, mean, or max (pure PyTorch, no torch_scatter)."""
    if reduce == 'sum':
        return scatter_sum(src, index, dim_size=dim_size)
    elif reduce == 'mean':
        return scatter_mean(src, index, dim_size=dim_size)
    elif reduce == 'max':
        # Pure PyTorch scatter_max
        idx = index.unsqueeze(-1).expand_as(src)
        out = torch.full((dim_size, *src.shape[1:]), float('-inf'),
                         dtype=src.dtype, device=src.device)
        out.scatter_reduce_(0, idx, src, reduce='amax')
        out = out.clamp(min=-1e12)
        return out
    else:
        raise ValueError(f"Unknown reduce: {reduce}")


def _infer_perov_roles(z):
    """Infer approximate A/B/X roles from composition statistics.

    X is chosen as the most frequent species (ties: more electronegative).
    Remaining species are split into A/B by covalent radius.
    """
    z_list = [int(v) for v in z.tolist()]
    counts = Counter(z_list)
    en = BondCharacterVector.EN
    cov_r = BondCharacterVector.COVALENT_R

    species = sorted(counts.keys(), key=lambda s: (counts[s], en[s]), reverse=True)
    x_species = species[0]
    others = [s for s in species if s != x_species]
    if not others:
        a_species = x_species
        b_species = x_species
    else:
        others = sorted(others, key=lambda s: cov_r[s], reverse=True)
        a_species = others[0]
        b_species = others[-1]

    role_feat = torch.zeros(len(z_list), 3, dtype=torch.float32)
    for i, specie in enumerate(z_list):
        if specie == x_species:
            role_feat[i, 2] = 1.0
        elif specie == a_species:
            role_feat[i, 0] = 1.0
        else:
            role_feat[i, 1] = 1.0
    return role_feat, (a_species, b_species, x_species)


def _composition_entropy(z):
    counts = Counter(int(v) for v in z.tolist())
    probs = np.array(list(counts.values()), dtype=np.float32)
    probs = probs / max(probs.sum(), 1.0)
    return float(-(probs * np.log(probs + 1e-12)).sum())


def _edge_multiplicity(edge_index):
    pairs = [tuple(pair) for pair in edge_index.t().cpu().tolist()]
    counts = Counter(pairs)
    vals = [counts[pair] for pair in pairs]
    return torch.tensor(vals, dtype=torch.float32).unsqueeze(-1)


def _perov_global_desc(raw, role_triplet):
    a_species, b_species, x_species = role_triplet
    cov_r = BondCharacterVector.COVALENT_R
    en = BondCharacterVector.EN
    mass = BondCharacterVector.MASS

    ra = cov_r[a_species]
    rb = cov_r[b_species]
    rx = cov_r[x_species]

    tol = (ra + rx) / max(math.sqrt(2.0) * (rb + rx), 1e-6)
    octa = rb / max(rx, 1e-6)
    lattice = raw.lattice.float()
    lat_norms = torch.linalg.norm(lattice, dim=-1)
    anis = float(lat_norms.std() / lat_norms.mean().clamp(min=1e-6))
    volume = float(torch.abs(torch.linalg.det(lattice)))
    volume_pa = volume / max(float(raw.num_nodes), 1.0)

    z = raw.z.long()
    en_vals = torch.tensor([en[int(v)] for v in z.tolist()], dtype=torch.float32)
    mass_vals = torch.tensor([mass[int(v)] for v in z.tolist()], dtype=torch.float32)

    desc = torch.tensor([
        tol,
        octa,
        anis,
        math.log1p(max(volume_pa, 0.0)),
        _composition_entropy(z),
        float(en_vals.mean()),
        float(en_vals.std(unbiased=False)),
        math.log1p(float(mass_vals.mean())),
    ], dtype=torch.float32)
    return torch.nan_to_num(desc, nan=0.0, posinf=0.0, neginf=0.0).unsqueeze(0)


def attach_perovskite_features(graphs, raw_list):
    """Attach role-aware node/edge/global descriptors to cached graphs."""
    if getattr(graphs[0], '_perov_features', False):
        return
    for graph, raw in zip(graphs, raw_list):
        role_feat, role_triplet = _infer_perov_roles(raw.z)
        graph.role_feat = role_feat
        graph.global_desc = _perov_global_desc(raw, role_triplet)
        graph.edge_mult = _edge_multiplicity(graph.edge_index)
        graph._perov_features = True


class PerovRoleMoE(nn.Module):
    """Role-aware perovskite MoE with shared trunk and specialized readout experts."""

    def __init__(self, depth=4, top_k=2):
        super().__init__()
        self.depth = depth
        self.top_k = top_k
        self.num_experts = 4

        self.node_embed = TriSourceNodeEmbed(SITE_FEAT_DIM, output_dim=NODE_DIM)
        self.role_proj = nn.Sequential(
            nn.Linear(3, NODE_DIM), nn.SiLU(),
            nn.Linear(NODE_DIM, NODE_DIM))

        self.bessel = BesselBasis(num_radial=NUM_RADIAL, cutoff=CUTOFF,
                                  envelope_exponent=5, trainable=True)
        self.bcv = BondCharacterVector(output_dim=BCV_DIM)
        self.edge_embed = BCVConcatEdge(rbf_dim=NUM_RADIAL, bcv_dim=BCV_DIM,
                                        edge_dim=EDGE_DIM)
        self.edge_mult_proj = nn.Sequential(
            nn.Linear(1, EDGE_DIM), nn.SiLU(),
            nn.Linear(EDGE_DIM, EDGE_DIM))

        self.comp_state_proj = nn.Sequential(
            nn.Linear(NODE_DIM, STATE_DIM), nn.SiLU(),
            nn.Linear(STATE_DIM, STATE_DIM))
        self.desc_proj = nn.Sequential(
            nn.Linear(PEROV_DESC_DIM, STATE_DIM), nn.SiLU(),
            nn.Linear(STATE_DIM, STATE_DIM))

        self.blocks = nn.ModuleList([
            DualPathBlock(NODE_DIM, EDGE_DIM, STATE_DIM, NUM_ANGLE_BASIS)
            for _ in range(depth)
        ])

        local_in = NODE_DIM + EDGE_DIM + STATE_DIM + PEROV_DESC_DIM
        role_in = NODE_DIM * 3 + STATE_DIM + PEROV_DESC_DIM
        state_in = STATE_DIM + PEROV_DESC_DIM + EDGE_DIM
        hidden_dim = 96

        self.local_encoder = nn.Sequential(
            nn.Linear(local_in, 128), nn.SiLU(),
            nn.Linear(128, hidden_dim), nn.SiLU())
        self.weak_encoder = nn.Sequential(
            nn.Linear(local_in, 128), nn.SiLU(),
            nn.Linear(128, hidden_dim), nn.SiLU())
        self.role_encoder = nn.Sequential(
            nn.Linear(role_in, 160), nn.SiLU(),
            nn.Linear(160, hidden_dim), nn.SiLU())
        self.state_encoder = nn.Sequential(
            nn.Linear(state_in, 128), nn.SiLU(),
            nn.Linear(128, hidden_dim), nn.SiLU())

        self.local_head = nn.Linear(hidden_dim, 1)
        self.weak_head = nn.Linear(hidden_dim, 1)
        self.role_head = nn.Linear(hidden_dim, 1)
        self.state_head = nn.Linear(hidden_dim, 1)

        gate_in = STATE_DIM + PEROV_DESC_DIM + NODE_DIM * 2 + EDGE_DIM
        self.gate = nn.Sequential(
            nn.Linear(gate_in, 128), nn.SiLU(),
            nn.Linear(128, self.num_experts))

        self.diversity_weight = 0.005
        self._last_expert_hidden = None

    def _pool_roles(self, h, batch, role_feat, bs):
        role_counts = scatter_sum(role_feat, batch, dim_size=bs).clamp(min=1.0)
        pools = []
        for idx in range(3):
            weighted = h * role_feat[:, idx:idx+1]
            pools.append(scatter_sum(weighted, batch, dim_size=bs) /
                         role_counts[:, idx:idx+1])
        return pools

    def _topk_weights(self, scores):
        if self.top_k >= self.num_experts:
            return torch.softmax(scores, dim=-1)
        top_vals, top_idx = scores.topk(self.top_k, dim=-1)
        masked = torch.full_like(scores, -1e9)
        masked.scatter_(1, top_idx, top_vals)
        return torch.softmax(masked, dim=-1)

    def _embed(self, data):
        z, pos = data.z, data.pos
        ei, edge_attr, batch = data.edge_index, data.edge_attr, data.batch
        site_feat = data.site_feat
        role_feat = getattr(data, 'role_feat',
                            torch.zeros(z.size(0), 3, device=z.device))
        global_desc = getattr(data, 'global_desc',
                              torch.zeros(1, PEROV_DESC_DIM, device=z.device))
        edge_mult = getattr(data, 'edge_mult',
                            torch.ones(edge_attr.size(0), 1, device=z.device))
        if global_desc.dim() == 1:
            global_desc = global_desc.unsqueeze(0)
        angle_index = getattr(data, 'angle_index',
                              torch.zeros(2, 0, dtype=torch.long, device=z.device))
        src, dst = ei[0], ei[1]
        bs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        batch_edge = batch[src]

        h = self.node_embed(z, site_feat) + self.role_proj(role_feat)

        rbf = self.bessel(edge_attr)
        bcv = self.bcv(z[src], z[dst], edge_attr)
        d = edge_attr.squeeze(-1) if edge_attr.dim() > 1 else edge_attr
        en_vals = self.bcv.en[z.long()]
        en_s, en_d = en_vals[src], en_vals[dst]
        cov_s = self.bcv.cov_r[z.long()][src]
        cov_d = self.bcv.cov_r[z.long()][dst]
        r_sum = cov_s + cov_d + 1e-4
        ionicity = (en_s - en_d).abs() / 4.0
        bond_strain = ((d - r_sum) / r_sum).clamp(-3.0, 3.0)
        stiff_proxy = (en_s * en_d / (d * d + 1e-6)).clamp(max=5.0)
        physics_bypass = torch.stack([ionicity, bond_strain, stiff_proxy], dim=-1)
        e = self.edge_embed(rbf, bcv, physics_bypass)
        e = e + self.edge_mult_proj(torch.log1p(edge_mult))

        mean_h = scatter_mean(h, batch, dim_size=bs)
        state = self.comp_state_proj(mean_h) + self.desc_proj(global_desc)

        return (h, e, state, pos, ei, angle_index, batch, batch_edge,
                bs, role_feat, global_desc)

    def forward(self, data):
        h, e, state, pos, ei, angle_index, batch, batch_edge, bs, role_feat, global_desc = \
            self._embed(data)

        for block in self.blocks:
            h, e, state = block(h, e, state, pos, ei, angle_index,
                                batch, batch_edge, bs)

        n_mean = _scatter(h, batch, bs, 'mean')
        n_max = _scatter(h, batch, bs, 'max')
        e_mean = _scatter(e, batch_edge, bs, 'mean')
        e_max = _scatter(e, batch_edge, bs, 'max')
        a_pool, b_pool, x_pool = self._pool_roles(h, batch, role_feat, bs)

        local_h = self.local_encoder(torch.cat([n_mean, e_mean, state, global_desc], dim=-1))
        weak_h = self.weak_encoder(torch.cat([n_max, e_max, state, global_desc], dim=-1))
        role_h = self.role_encoder(torch.cat([a_pool, b_pool, x_pool, state, global_desc], dim=-1))
        state_h = self.state_encoder(torch.cat([state, global_desc, e_mean], dim=-1))

        hidden = torch.stack([local_h, weak_h, role_h, state_h], dim=1)
        preds = torch.stack([
            self.local_head(local_h).squeeze(-1),
            self.weak_head(weak_h).squeeze(-1),
            self.role_head(role_h).squeeze(-1),
            self.state_head(state_h).squeeze(-1),
        ], dim=-1)

        gate_in = torch.cat([state, global_desc, n_mean, n_max, e_mean], dim=-1)
        weights = self._topk_weights(self.gate(gate_in))
        self._last_expert_hidden = hidden

        out = (weights * preds).sum(dim=-1, keepdim=True)
        return out

    def diversity_loss(self, data):
        if self._last_expert_hidden is None:
            return torch.tensor(0.0, device=self.gate[0].weight.device)
        pooled = self._last_expert_hidden
        pooled = pooled / (pooled.norm(dim=-1, keepdim=True) + 1e-8)
        sim = torch.bmm(pooled, pooled.transpose(1, 2))
        mask = ~torch.eye(self.num_experts, device=sim.device, dtype=torch.bool)
        return sim[:, mask].mean()


class PerovDirectionalExpert(nn.Module):
    """Role-aware perovskite expert with explicit directional/angle readout."""

    def __init__(self, depth=4):
        super().__init__()
        self.depth = depth

        self.node_embed = TriSourceNodeEmbed(SITE_FEAT_DIM, output_dim=NODE_DIM)
        self.role_proj = nn.Sequential(
            nn.Linear(3, NODE_DIM), nn.SiLU(),
            nn.Linear(NODE_DIM, NODE_DIM))

        self.bessel = BesselBasis(num_radial=NUM_RADIAL, cutoff=CUTOFF,
                                  envelope_exponent=5, trainable=True)
        self.bcv = BondCharacterVector(output_dim=BCV_DIM)
        self.edge_embed = BCVConcatEdge(rbf_dim=NUM_RADIAL, bcv_dim=BCV_DIM,
                                        edge_dim=EDGE_DIM)
        self.edge_mult_proj = nn.Sequential(
            nn.Linear(1, EDGE_DIM), nn.SiLU(),
            nn.Linear(EDGE_DIM, EDGE_DIM))

        self.comp_state_proj = nn.Sequential(
            nn.Linear(NODE_DIM, STATE_DIM), nn.SiLU(),
            nn.Linear(STATE_DIM, STATE_DIM))
        self.desc_proj = nn.Sequential(
            nn.Linear(PEROV_DESC_DIM, STATE_DIM), nn.SiLU(),
            nn.Linear(STATE_DIM, STATE_DIM))

        self.blocks = nn.ModuleList([
            DualPathBlock(NODE_DIM, EDGE_DIM, STATE_DIM, NUM_ANGLE_BASIS)
            for _ in range(depth)
        ])

        self.angle_basis = FourierAngleBasis(num_basis=NUM_ANGLE_BASIS)
        self.dir_encoder = nn.Sequential(
            nn.Linear(NUM_ANGLE_BASIS + EDGE_DIM + 4, 128), nn.SiLU(),
            nn.Linear(128, 96), nn.SiLU())

        role_in = NODE_DIM * 3 + STATE_DIM + PEROV_DESC_DIM
        graph_in = NODE_DIM * 2 + EDGE_DIM * 2 + STATE_DIM + PEROV_DESC_DIM + 96 + 4
        self.role_encoder = nn.Sequential(
            nn.Linear(role_in, 160), nn.SiLU(),
            nn.Linear(160, 96), nn.SiLU())
        self.graph_encoder = nn.Sequential(
            nn.Linear(graph_in, 192), nn.SiLU(),
            nn.Linear(192, 128), nn.SiLU())
        self.out = nn.Sequential(
            nn.Linear(128 + 96, 128), nn.SiLU(),
            nn.Linear(128, 1))

    def _pool_roles(self, h, batch, role_feat, bs):
        role_counts = scatter_sum(role_feat, batch, dim_size=bs).clamp(min=1.0)
        pools = []
        for idx in range(3):
            weighted = h * role_feat[:, idx:idx+1]
            pools.append(scatter_sum(weighted, batch, dim_size=bs) / role_counts[:, idx:idx+1])
        return pools

    def _directional_pool(self, pos, edge_index, angle_index, e, batch_edge, bs):
        src, dst = edge_index[0], edge_index[1]
        vec = pos[dst] - pos[src]
        dist = vec.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        unit = vec / dist
        shell_stats = torch.cat([unit.abs(), torch.log1p(dist)], dim=-1)
        edge_shell = scatter_mean(shell_stats, batch_edge, dim_size=bs)

        if angle_index.shape[1] == 0:
            dir_graph = torch.zeros(bs, 96, device=pos.device)
            return dir_graph, edge_shell

        va = vec[angle_index[0]]
        vb = vec[angle_index[1]]
        cosang = (va * vb).sum(dim=-1) / (va.norm(dim=-1) * vb.norm(dim=-1) + 1e-8)
        ang = torch.acos(cosang.clamp(-0.999999, 0.999999))
        pair_stats = torch.cat([
            self.angle_basis(ang.unsqueeze(-1)),
            e[angle_index[0]],
            cosang.unsqueeze(-1),
            cosang.abs().unsqueeze(-1),
            torch.sin(ang).unsqueeze(-1),
            torch.cos(ang).unsqueeze(-1),
        ], dim=-1)
        edge_dir = self.dir_encoder(pair_stats)
        edge_dir = scatter_mean(edge_dir, angle_index[0], dim_size=e.size(0))
        dir_graph = scatter_mean(edge_dir, batch_edge, dim_size=bs)
        return dir_graph, edge_shell

    def forward(self, data):
        z, pos = data.z, data.pos
        ei, edge_attr, batch = data.edge_index, data.edge_attr, data.batch
        site_feat = data.site_feat
        role_feat = getattr(data, 'role_feat',
                            torch.zeros(z.size(0), 3, device=z.device))
        global_desc = getattr(data, 'global_desc',
                              torch.zeros(1, PEROV_DESC_DIM, device=z.device))
        edge_mult = getattr(data, 'edge_mult',
                            torch.ones(edge_attr.size(0), 1, device=z.device))
        if global_desc.dim() == 1:
            global_desc = global_desc.unsqueeze(0)
        angle_index = getattr(data, 'angle_index',
                              torch.zeros(2, 0, dtype=torch.long, device=z.device))
        src, dst = ei[0], ei[1]
        bs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        batch_edge = batch[src]

        h = self.node_embed(z, site_feat) + self.role_proj(role_feat)
        rbf = self.bessel(edge_attr)
        bcv = self.bcv(z[src], z[dst], edge_attr)
        d = edge_attr.squeeze(-1) if edge_attr.dim() > 1 else edge_attr
        en_vals = self.bcv.en[z.long()]
        en_s, en_d = en_vals[src], en_vals[dst]
        cov_s = self.bcv.cov_r[z.long()][src]
        cov_d = self.bcv.cov_r[z.long()][dst]
        r_sum = cov_s + cov_d + 1e-4
        ionicity = (en_s - en_d).abs() / 4.0
        bond_strain = ((d - r_sum) / r_sum).clamp(-3.0, 3.0)
        stiff_proxy = (en_s * en_d / (d * d + 1e-6)).clamp(max=5.0)
        physics_bypass = torch.stack([ionicity, bond_strain, stiff_proxy], dim=-1)
        e = self.edge_embed(rbf, bcv, physics_bypass)
        e = e + self.edge_mult_proj(torch.log1p(edge_mult))

        mean_h = scatter_mean(h, batch, dim_size=bs)
        state = self.comp_state_proj(mean_h) + self.desc_proj(global_desc)

        for block in self.blocks:
            h, e, state = block(h, e, state, pos, ei, angle_index, batch, batch_edge, bs)

        n_mean = _scatter(h, batch, bs, 'mean')
        n_max = _scatter(h, batch, bs, 'max')
        e_mean = _scatter(e, batch_edge, bs, 'mean')
        e_max = _scatter(e, batch_edge, bs, 'max')
        a_pool, b_pool, x_pool = self._pool_roles(h, batch, role_feat, bs)
        dir_graph, edge_shell = self._directional_pool(pos, ei, angle_index, e, batch_edge, bs)

        role_h = self.role_encoder(torch.cat([a_pool, b_pool, x_pool, state, global_desc], dim=-1))
        graph_h = self.graph_encoder(torch.cat([n_mean, n_max, e_mean, e_max, state, global_desc, dir_graph, edge_shell], dim=-1))
        return self.out(torch.cat([graph_h, role_h], dim=-1))


class PerovHybridMoE(PerovRoleMoE):
    """Perovskite MoE with an additional explicit directional expert."""

    def __init__(self, depth=4, top_k=2):
        super().__init__(depth=depth, top_k=top_k)
        self.num_experts = 5
        hidden_dim = 96
        self.angle_basis = FourierAngleBasis(num_basis=NUM_ANGLE_BASIS)
        self.dir_encoder = nn.Sequential(
            nn.Linear(NUM_ANGLE_BASIS + EDGE_DIM + 4, 128), nn.SiLU(),
            nn.Linear(128, hidden_dim), nn.SiLU())
        self.dir_head = nn.Linear(hidden_dim, 1)
        gate_in = STATE_DIM + PEROV_DESC_DIM + NODE_DIM * 2 + EDGE_DIM + hidden_dim
        self.gate = nn.Sequential(
            nn.Linear(gate_in, 128), nn.SiLU(),
            nn.Linear(128, self.num_experts))

    def _directional_graph(self, pos, edge_index, angle_index, e, batch_edge, bs):
        if angle_index.shape[1] == 0:
            return torch.zeros(bs, 96, device=pos.device)
        src, dst = edge_index[0], edge_index[1]
        vec = pos[dst] - pos[src]
        va = vec[angle_index[0]]
        vb = vec[angle_index[1]]
        cosang = (va * vb).sum(dim=-1) / (va.norm(dim=-1) * vb.norm(dim=-1) + 1e-8)
        ang = torch.acos(cosang.clamp(-0.999999, 0.999999))
        pair_stats = torch.cat([
            self.angle_basis(ang.unsqueeze(-1)),
            e[angle_index[0]],
            cosang.unsqueeze(-1),
            cosang.abs().unsqueeze(-1),
            torch.sin(ang).unsqueeze(-1),
            torch.cos(ang).unsqueeze(-1),
        ], dim=-1)
        edge_dir = self.dir_encoder(pair_stats)
        edge_dir = scatter_mean(edge_dir, angle_index[0], dim_size=e.size(0))
        return scatter_mean(edge_dir, batch_edge, dim_size=bs)

    def forward(self, data):
        h, e, state, pos, ei, angle_index, batch, batch_edge, bs, role_feat, global_desc = self._embed(data)

        for block in self.blocks:
            h, e, state = block(h, e, state, pos, ei, angle_index, batch, batch_edge, bs)

        n_mean = _scatter(h, batch, bs, 'mean')
        n_max = _scatter(h, batch, bs, 'max')
        e_mean = _scatter(e, batch_edge, bs, 'mean')
        e_max = _scatter(e, batch_edge, bs, 'max')
        a_pool, b_pool, x_pool = self._pool_roles(h, batch, role_feat, bs)
        dir_h = self._directional_graph(pos, ei, angle_index, e, batch_edge, bs)

        local_h = self.local_encoder(torch.cat([n_mean, e_mean, state, global_desc], dim=-1))
        weak_h = self.weak_encoder(torch.cat([n_max, e_max, state, global_desc], dim=-1))
        role_h = self.role_encoder(torch.cat([a_pool, b_pool, x_pool, state, global_desc], dim=-1))
        state_h = self.state_encoder(torch.cat([state, global_desc, e_mean], dim=-1))

        hidden = torch.stack([local_h, weak_h, role_h, state_h, dir_h], dim=1)
        preds = torch.stack([
            self.local_head(local_h).squeeze(-1),
            self.weak_head(weak_h).squeeze(-1),
            self.role_head(role_h).squeeze(-1),
            self.state_head(state_h).squeeze(-1),
            self.dir_head(dir_h).squeeze(-1),
        ], dim=-1)

        gate_in = torch.cat([state, global_desc, n_mean, n_max, e_mean, dir_h], dim=-1)
        weights = self._topk_weights(self.gate(gate_in))
        self._last_expert_hidden = hidden
        return (weights * preds).sum(dim=-1, keepdim=True)


class PerovKMoE(PerovRoleMoE):
    """Perovskite MoE with explicit k-diversity experts on a shared k=12 graph."""

    def __init__(self, depth=4, top_k=2, k_values=(6, 8, 12)):
        super().__init__(depth=depth, top_k=top_k)
        self.k_values = tuple(k_values)
        self.num_experts = len(self.k_values) + 2
        hidden_dim = 96
        self.k_encoders = nn.ModuleList([
            nn.Sequential(
                nn.Linear(NODE_DIM + EDGE_DIM + STATE_DIM + PEROV_DESC_DIM + 1, 128), nn.SiLU(),
                nn.Linear(128, hidden_dim), nn.SiLU())
            for _ in self.k_values
        ])
        self.k_heads = nn.ModuleList([nn.Linear(hidden_dim, 1) for _ in self.k_values])
        gate_in = STATE_DIM + PEROV_DESC_DIM + NODE_DIM * 2 + EDGE_DIM + len(self.k_values)
        self.gate = nn.Sequential(
            nn.Linear(gate_in, 128), nn.SiLU(),
            nn.Linear(128, self.num_experts))

    def _edge_ranks(self, edge_index, edge_attr, num_nodes):
        src = edge_index[0]
        dist = edge_attr.squeeze(-1) if edge_attr.dim() > 1 else edge_attr
        ranks = torch.zeros(src.size(0), dtype=torch.long, device=src.device)
        for node in src.unique(sorted=False).tolist():
            mask = (src == node)
            idx = torch.nonzero(mask, as_tuple=False).view(-1)
            if idx.numel() <= 1:
                ranks[idx] = 1
                continue
            order = torch.argsort(dist[idx], dim=0)
            ranks[idx[order]] = torch.arange(1, idx.numel() + 1, device=src.device)
        return ranks

    def forward(self, data):
        h, e, state, pos, ei, angle_index, batch, batch_edge, bs, role_feat, global_desc = self._embed(data)

        for block in self.blocks:
            h, e, state = block(h, e, state, pos, ei, angle_index, batch, batch_edge, bs)

        n_mean = _scatter(h, batch, bs, 'mean')
        n_max = _scatter(h, batch, bs, 'max')
        e_mean = _scatter(e, batch_edge, bs, 'mean')
        a_pool, b_pool, x_pool = self._pool_roles(h, batch, role_feat, bs)

        ranks = self._edge_ranks(ei, data.edge_attr, int(data.num_nodes))
        k_hidden = []
        k_preds = []
        k_cover = []
        for i, k in enumerate(self.k_values):
            mask = ranks <= k
            if mask.any():
                e_k = scatter_mean(e[mask], batch_edge[mask], dim_size=bs)
                cover = scatter_mean(mask.float().unsqueeze(-1), batch_edge, dim_size=bs)
            else:
                e_k = torch.zeros(bs, e.size(-1), device=e.device)
                cover = torch.zeros(bs, 1, device=e.device)
            feat = torch.cat([n_mean, e_k, state, global_desc, cover], dim=-1)
            h_k = self.k_encoders[i](feat)
            k_hidden.append(h_k)
            k_preds.append(self.k_heads[i](h_k).squeeze(-1))
            k_cover.append(cover)

        role_h = self.role_encoder(torch.cat([a_pool, b_pool, x_pool, state, global_desc], dim=-1))
        state_h = self.state_encoder(torch.cat([state, global_desc, e_mean], dim=-1))
        hidden = torch.stack(k_hidden + [role_h, state_h], dim=1)
        preds = torch.stack(k_preds + [self.role_head(role_h).squeeze(-1), self.state_head(state_h).squeeze(-1)], dim=-1)
        gate_in = torch.cat([state, global_desc, n_mean, n_max, e_mean] + k_cover, dim=-1)
        weights = self._topk_weights(self.gate(gate_in))
        self._last_expert_hidden = hidden
        return (weights * preds).sum(dim=-1, keepdim=True)


class PerovALIGNNLite(nn.Module):
    """Perovskite expert with ALIGNN-style edge-edge nested updates."""

    def __init__(self, depth=4):
        super().__init__()
        self.depth = depth

        self.node_embed = TriSourceNodeEmbed(SITE_FEAT_DIM, output_dim=NODE_DIM)
        self.role_proj = nn.Sequential(
            nn.Linear(3, NODE_DIM), nn.SiLU(),
            nn.Linear(NODE_DIM, NODE_DIM))

        self.bessel = BesselBasis(num_radial=NUM_RADIAL, cutoff=CUTOFF,
                                  envelope_exponent=5, trainable=True)
        self.bcv = BondCharacterVector(output_dim=BCV_DIM)
        self.edge_embed = BCVConcatEdge(rbf_dim=NUM_RADIAL, bcv_dim=BCV_DIM,
                                        edge_dim=EDGE_DIM)
        self.edge_mult_proj = nn.Sequential(
            nn.Linear(1, EDGE_DIM), nn.SiLU(),
            nn.Linear(EDGE_DIM, EDGE_DIM))

        self.comp_state_proj = nn.Sequential(
            nn.Linear(NODE_DIM, STATE_DIM), nn.SiLU(),
            nn.Linear(STATE_DIM, STATE_DIM))
        self.desc_proj = nn.Sequential(
            nn.Linear(PEROV_DESC_DIM, STATE_DIM), nn.SiLU(),
            nn.Linear(STATE_DIM, STATE_DIM))

        self.blocks = nn.ModuleList([
            DualPathBlock(NODE_DIM, EDGE_DIM, STATE_DIM, NUM_ANGLE_BASIS)
            for _ in range(depth)
        ])

        self.angle_basis = FourierAngleBasis(num_basis=NUM_ANGLE_BASIS)
        self.line_edge_mlp = nn.Sequential(
            nn.Linear(EDGE_DIM * 2 + NUM_ANGLE_BASIS + 3, EDGE_DIM), nn.SiLU(),
            nn.Linear(EDGE_DIM, EDGE_DIM))
        self.edge_residual = nn.Sequential(
            nn.Linear(EDGE_DIM, EDGE_DIM), nn.SiLU(),
            nn.Linear(EDGE_DIM, EDGE_DIM))
        self.node_from_edge = nn.Sequential(
            nn.Linear(NODE_DIM + EDGE_DIM + STATE_DIM, NODE_DIM), nn.SiLU(),
            nn.Linear(NODE_DIM, NODE_DIM))
        self.state_from_nested = nn.Sequential(
            nn.Linear(NODE_DIM + EDGE_DIM + STATE_DIM + PEROV_DESC_DIM, STATE_DIM), nn.SiLU(),
            nn.Linear(STATE_DIM, STATE_DIM))

        role_in = NODE_DIM * 3 + STATE_DIM + PEROV_DESC_DIM
        graph_in = NODE_DIM * 2 + EDGE_DIM * 2 + STATE_DIM + PEROV_DESC_DIM + EDGE_DIM
        self.role_encoder = nn.Sequential(
            nn.Linear(role_in, 160), nn.SiLU(),
            nn.Linear(160, 96), nn.SiLU())
        self.graph_encoder = nn.Sequential(
            nn.Linear(graph_in, 192), nn.SiLU(),
            nn.Linear(192, 128), nn.SiLU())
        self.out = nn.Sequential(
            nn.Linear(128 + 96, 128), nn.SiLU(),
            nn.Linear(128, 1))

    def _pool_roles(self, h, batch, role_feat, bs):
        role_counts = scatter_sum(role_feat, batch, dim_size=bs).clamp(min=1.0)
        pools = []
        for idx in range(3):
            weighted = h * role_feat[:, idx:idx+1]
            pools.append(scatter_sum(weighted, batch, dim_size=bs) / role_counts[:, idx:idx+1])
        return pools

    def _nested_edge_update(self, e, pos, edge_index, angle_index):
        if angle_index.shape[1] == 0:
            return e
        src, dst = edge_index[0], edge_index[1]
        vec = pos[dst] - pos[src]
        va = vec[angle_index[0]]
        vb = vec[angle_index[1]]
        cosang = (va * vb).sum(dim=-1) / (va.norm(dim=-1) * vb.norm(dim=-1) + 1e-8)
        ang = torch.acos(cosang.clamp(-0.999999, 0.999999))
        pair_feat = torch.cat([
            e[angle_index[0]],
            e[angle_index[1]],
            self.angle_basis(ang.unsqueeze(-1)),
            cosang.unsqueeze(-1),
            torch.sin(ang).unsqueeze(-1),
            torch.cos(ang).unsqueeze(-1),
        ], dim=-1)
        msg = self.line_edge_mlp(pair_feat)
        agg = scatter_mean(msg, angle_index[0], dim_size=e.size(0))
        return e + self.edge_residual(agg)

    def forward(self, data):
        z, pos = data.z, data.pos
        ei, edge_attr, batch = data.edge_index, data.edge_attr, data.batch
        site_feat = data.site_feat
        role_feat = getattr(data, 'role_feat',
                            torch.zeros(z.size(0), 3, device=z.device))
        global_desc = getattr(data, 'global_desc',
                              torch.zeros(1, PEROV_DESC_DIM, device=z.device))
        edge_mult = getattr(data, 'edge_mult',
                            torch.ones(edge_attr.size(0), 1, device=z.device))
        if global_desc.dim() == 1:
            global_desc = global_desc.unsqueeze(0)
        angle_index = getattr(data, 'angle_index',
                              torch.zeros(2, 0, dtype=torch.long, device=z.device))
        src, dst = ei[0], ei[1]
        bs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        batch_edge = batch[src]

        h = self.node_embed(z, site_feat) + self.role_proj(role_feat)
        rbf = self.bessel(edge_attr)
        bcv = self.bcv(z[src], z[dst], edge_attr)
        d = edge_attr.squeeze(-1) if edge_attr.dim() > 1 else edge_attr
        en_vals = self.bcv.en[z.long()]
        en_s, en_d = en_vals[src], en_vals[dst]
        cov_s = self.bcv.cov_r[z.long()][src]
        cov_d = self.bcv.cov_r[z.long()][dst]
        r_sum = cov_s + cov_d + 1e-4
        ionicity = (en_s - en_d).abs() / 4.0
        bond_strain = ((d - r_sum) / r_sum).clamp(-3.0, 3.0)
        stiff_proxy = (en_s * en_d / (d * d + 1e-6)).clamp(max=5.0)
        physics_bypass = torch.stack([ionicity, bond_strain, stiff_proxy], dim=-1)
        e = self.edge_embed(rbf, bcv, physics_bypass)
        e = e + self.edge_mult_proj(torch.log1p(edge_mult))

        mean_h = scatter_mean(h, batch, dim_size=bs)
        state = self.comp_state_proj(mean_h) + self.desc_proj(global_desc)

        for block in self.blocks:
            h, e, state = block(h, e, state, pos, ei, angle_index, batch, batch_edge, bs)
            e = self._nested_edge_update(e, pos, ei, angle_index)
            edge_to_node = scatter_mean(e, dst, dim_size=h.size(0))
            h = h + self.node_from_edge(torch.cat([h, edge_to_node, state[batch]], dim=-1))
            nested_node = scatter_mean(h, batch, dim_size=bs)
            nested_edge = scatter_mean(e, batch_edge, dim_size=bs)
            state = state + self.state_from_nested(torch.cat([nested_node, nested_edge, state, global_desc], dim=-1))

        n_mean = _scatter(h, batch, bs, 'mean')
        n_max = _scatter(h, batch, bs, 'max')
        e_mean = _scatter(e, batch_edge, bs, 'mean')
        e_max = _scatter(e, batch_edge, bs, 'max')
        a_pool, b_pool, x_pool = self._pool_roles(h, batch, role_feat, bs)

        role_h = self.role_encoder(torch.cat([a_pool, b_pool, x_pool, state, global_desc], dim=-1))
        graph_h = self.graph_encoder(torch.cat([n_mean, n_max, e_mean, e_max, state, global_desc, e_max - e_mean], dim=-1))
        return self.out(torch.cat([graph_h, role_h], dim=-1))


class PerovCompStateExpert(nn.Module):
    """Perovskite expert emphasizing composition, role chemistry, and global state."""

    def __init__(self, depth=3):
        super().__init__()
        self.depth = depth

        self.node_embed = TriSourceNodeEmbed(SITE_FEAT_DIM, output_dim=NODE_DIM)
        self.role_proj = nn.Sequential(
            nn.Linear(3, NODE_DIM), nn.SiLU(),
            nn.Linear(NODE_DIM, NODE_DIM))
        self.z_proj = nn.Sequential(
            nn.Linear(4, NODE_DIM), nn.SiLU(),
            nn.Linear(NODE_DIM, NODE_DIM))

        self.bessel = BesselBasis(num_radial=NUM_RADIAL, cutoff=CUTOFF,
                                  envelope_exponent=5, trainable=True)
        self.bcv = BondCharacterVector(output_dim=BCV_DIM)
        self.edge_embed = BCVConcatEdge(rbf_dim=NUM_RADIAL, bcv_dim=BCV_DIM,
                                        edge_dim=EDGE_DIM)

        self.comp_state_proj = nn.Sequential(
            nn.Linear(NODE_DIM, STATE_DIM), nn.SiLU(),
            nn.Linear(STATE_DIM, STATE_DIM))
        self.desc_proj = nn.Sequential(
            nn.Linear(PEROV_DESC_DIM, STATE_DIM), nn.SiLU(),
            nn.Linear(STATE_DIM, STATE_DIM))

        self.blocks = nn.ModuleList([
            DenseGNNConvOrig(NODE_DIM, EDGE_DIM, STATE_DIM,
                             local_agg='mean', global_agg='mean')
            for _ in range(depth)
        ])

        role_in = NODE_DIM * 3 + 12 + STATE_DIM + PEROV_DESC_DIM
        comp_in = NODE_DIM * 2 + EDGE_DIM * 2 + STATE_DIM + PEROV_DESC_DIM + 12 + 3
        self.role_encoder = nn.Sequential(
            nn.Linear(role_in, 192), nn.SiLU(),
            nn.Linear(192, 128), nn.SiLU())
        self.comp_encoder = nn.Sequential(
            nn.Linear(comp_in, 192), nn.SiLU(),
            nn.Linear(192, 128), nn.SiLU())
        self.out = nn.Sequential(
            nn.Linear(256, 128), nn.SiLU(),
            nn.Linear(128, 1))

    def _node_chem_feat(self, z):
        zf = z.float().unsqueeze(-1)
        en = torch.tensor(BondCharacterVector.EN, device=z.device, dtype=torch.float32)[z.long()].unsqueeze(-1)
        cov = torch.tensor(BondCharacterVector.COVALENT_R, device=z.device, dtype=torch.float32)[z.long()].unsqueeze(-1)
        mass = torch.tensor(BondCharacterVector.MASS, device=z.device, dtype=torch.float32)[z.long()].unsqueeze(-1)
        return torch.cat([
            zf / 100.0,
            en / 4.0,
            cov / 3.0,
            torch.log1p(mass) / 5.0,
        ], dim=-1)

    def _pool_roles(self, h, batch, role_feat, bs):
        role_counts = scatter_sum(role_feat, batch, dim_size=bs).clamp(min=1.0)
        pools = []
        for idx in range(3):
            weighted = h * role_feat[:, idx:idx+1]
            pools.append(scatter_sum(weighted, batch, dim_size=bs) / role_counts[:, idx:idx+1])
        return pools, role_counts / role_counts.sum(dim=-1, keepdim=True).clamp(min=1.0)

    def _role_chem_stats(self, chem, batch, role_feat, bs):
        stats = []
        role_counts = scatter_sum(role_feat, batch, dim_size=bs).clamp(min=1.0)
        for idx in range(3):
            weighted = chem * role_feat[:, idx:idx+1]
            stats.append(scatter_sum(weighted, batch, dim_size=bs) / role_counts[:, idx:idx+1])
        return torch.cat(stats, dim=-1)

    def forward(self, data):
        z, pos = data.z, data.pos
        ei, edge_attr, batch = data.edge_index, data.edge_attr, data.batch
        site_feat = data.site_feat
        role_feat = getattr(data, 'role_feat',
                            torch.zeros(z.size(0), 3, device=z.device))
        global_desc = getattr(data, 'global_desc',
                              torch.zeros(1, PEROV_DESC_DIM, device=z.device))
        if global_desc.dim() == 1:
            global_desc = global_desc.unsqueeze(0)
        src, dst = ei[0], ei[1]
        bs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        batch_edge = batch[src]
        angle_index = getattr(data, 'angle_index',
                              torch.zeros(2, 0, dtype=torch.long, device=z.device))

        chem = self._node_chem_feat(z)
        h = self.node_embed(z, site_feat) + self.role_proj(role_feat) + self.z_proj(chem)

        rbf = self.bessel(edge_attr)
        bcv = self.bcv(z[src], z[dst], edge_attr)
        d = edge_attr.squeeze(-1) if edge_attr.dim() > 1 else edge_attr
        en_vals = self.bcv.en[z.long()]
        en_s, en_d = en_vals[src], en_vals[dst]
        cov_s = self.bcv.cov_r[z.long()][src]
        cov_d = self.bcv.cov_r[z.long()][dst]
        r_sum = cov_s + cov_d + 1e-4
        ionicity = (en_s - en_d).abs() / 4.0
        bond_strain = ((d - r_sum) / r_sum).clamp(-3.0, 3.0)
        stiff_proxy = (en_s * en_d / (d * d + 1e-6)).clamp(max=5.0)
        physics_bypass = torch.stack([ionicity, bond_strain, stiff_proxy], dim=-1)
        e = self.edge_embed(rbf, bcv, physics_bypass)

        mean_h = scatter_mean(h, batch, dim_size=bs)
        state = self.comp_state_proj(mean_h) + self.desc_proj(global_desc)

        for block in self.blocks:
            h, e, state = block(h, e, state, pos, ei, angle_index, batch, batch_edge, bs)

        n_mean = _scatter(h, batch, bs, 'mean')
        n_max = _scatter(h, batch, bs, 'max')
        e_mean = _scatter(e, batch_edge, bs, 'mean')
        e_max = _scatter(e, batch_edge, bs, 'max')
        role_pools, role_frac = self._pool_roles(h, batch, role_feat, bs)
        role_chem = self._role_chem_stats(chem, batch, role_feat, bs)

        role_h = self.role_encoder(torch.cat([role_pools[0], role_pools[1], role_pools[2], role_chem, state, global_desc], dim=-1))
        comp_h = self.comp_encoder(torch.cat([n_mean, n_max, e_mean, e_max, state, global_desc, role_frac, role_chem], dim=-1))
        return self.out(torch.cat([role_h, comp_h], dim=-1))


class JMPGeoLiteExpert(nn.Module):
    """Generic higher-order geometry expert inspired by JMP/GemNet triplet interactions."""

    def __init__(self, depth=4):
        super().__init__()
        self.depth = depth

        self.node_embed = TriSourceNodeEmbed(SITE_FEAT_DIM, output_dim=NODE_DIM)
        self.bessel = BesselBasis(num_radial=NUM_RADIAL, cutoff=CUTOFF,
                                  envelope_exponent=5, trainable=True)
        self.bcv = BondCharacterVector(output_dim=BCV_DIM)
        self.edge_embed = BCVConcatEdge(rbf_dim=NUM_RADIAL, bcv_dim=BCV_DIM,
                                        edge_dim=EDGE_DIM)
        self.comp_state_proj = nn.Sequential(
            nn.Linear(NODE_DIM, STATE_DIM), nn.SiLU(),
            nn.Linear(STATE_DIM, STATE_DIM))

        self.blocks = nn.ModuleList([
            DualPathBlock(NODE_DIM, EDGE_DIM, STATE_DIM, NUM_ANGLE_BASIS)
            for _ in range(depth)
        ])

        self.angle_basis = FourierAngleBasis(num_basis=NUM_ANGLE_BASIS)
        self.triplet_edge_mlp = nn.Sequential(
            nn.Linear(EDGE_DIM * 2 + NUM_ANGLE_BASIS + 5, EDGE_DIM), nn.SiLU(),
            nn.Linear(EDGE_DIM, EDGE_DIM))
        self.edge_residual = nn.Sequential(
            nn.Linear(EDGE_DIM, EDGE_DIM), nn.SiLU(),
            nn.Linear(EDGE_DIM, EDGE_DIM))
        self.node_from_edge = nn.Sequential(
            nn.Linear(NODE_DIM + EDGE_DIM + STATE_DIM, NODE_DIM), nn.SiLU(),
            nn.Linear(NODE_DIM, NODE_DIM))
        self.state_from_nested = nn.Sequential(
            nn.Linear(NODE_DIM + EDGE_DIM + STATE_DIM + 4, STATE_DIM), nn.SiLU(),
            nn.Linear(STATE_DIM, STATE_DIM))

        graph_in = NODE_DIM * 2 + EDGE_DIM * 2 + STATE_DIM + EDGE_DIM + 4
        self.graph_encoder = nn.Sequential(
            nn.Linear(graph_in, 192), nn.SiLU(),
            nn.Linear(192, 128), nn.SiLU())
        self.out = nn.Sequential(
            nn.Linear(128, 96), nn.SiLU(),
            nn.Linear(96, 1))

    def _nested_edge_update(self, e, pos, edge_index, angle_index):
        if angle_index.shape[1] == 0:
            return e
        src, dst = edge_index[0], edge_index[1]
        vec = pos[dst] - pos[src]
        va = vec[angle_index[0]]
        vb = vec[angle_index[1]]
        na = va.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        nb = vb.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        cosang = (va * vb).sum(dim=-1, keepdim=True) / (na * nb)
        ang = torch.acos(cosang.clamp(-0.999999, 0.999999))
        cross = torch.cross(va, vb, dim=-1).norm(dim=-1, keepdim=True) / (na * nb)
        pair_feat = torch.cat([
            e[angle_index[0]],
            e[angle_index[1]],
            self.angle_basis(ang),
            cosang,
            torch.sin(ang),
            torch.cos(ang),
            cross,
            (na - nb).abs(),
        ], dim=-1)
        msg = self.triplet_edge_mlp(pair_feat)
        agg = scatter_mean(msg, angle_index[0], dim_size=e.size(0))
        return e + self.edge_residual(agg)

    def forward(self, data):
        z, pos = data.z, data.pos
        ei, edge_attr, batch = data.edge_index, data.edge_attr, data.batch
        site_feat = data.site_feat
        angle_index = getattr(data, 'angle_index',
                              torch.zeros(2, 0, dtype=torch.long, device=z.device))
        src, dst = ei[0], ei[1]
        bs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        batch_edge = batch[src]

        h = self.node_embed(z, site_feat)
        rbf = self.bessel(edge_attr)
        bcv = self.bcv(z[src], z[dst], edge_attr)
        d = edge_attr.squeeze(-1) if edge_attr.dim() > 1 else edge_attr
        en_vals = self.bcv.en[z.long()]
        en_s, en_d = en_vals[src], en_vals[dst]
        cov_s = self.bcv.cov_r[z.long()][src]
        cov_d = self.bcv.cov_r[z.long()][dst]
        r_sum = cov_s + cov_d + 1e-4
        ionicity = (en_s - en_d).abs() / 4.0
        bond_strain = ((d - r_sum) / r_sum).clamp(-3.0, 3.0)
        stiff_proxy = (en_s * en_d / (d * d + 1e-6)).clamp(max=5.0)
        physics_bypass = torch.stack([ionicity, bond_strain, stiff_proxy], dim=-1)
        e = self.edge_embed(rbf, bcv, physics_bypass)

        mean_h = scatter_mean(h, batch, dim_size=bs)
        state = self.comp_state_proj(mean_h)

        for block in self.blocks:
            h, e, state = block(h, e, state, pos, ei, angle_index, batch, batch_edge, bs)
            e = self._nested_edge_update(e, pos, ei, angle_index)
            edge_to_node = scatter_mean(e, dst, dim_size=h.size(0))
            h = h + self.node_from_edge(torch.cat([h, edge_to_node, state[batch]], dim=-1))
            nested_node = scatter_mean(h, batch, dim_size=bs)
            nested_edge = scatter_mean(e, batch_edge, dim_size=bs)
            stats = torch.stack([
                scatter_mean(ionicity.unsqueeze(-1), batch_edge, dim_size=bs).squeeze(-1),
                scatter_mean(bond_strain.unsqueeze(-1), batch_edge, dim_size=bs).squeeze(-1),
                scatter_mean(stiff_proxy.unsqueeze(-1), batch_edge, dim_size=bs).squeeze(-1),
                (nested_edge.abs().mean(dim=-1) - nested_node.abs().mean(dim=-1)),
            ], dim=-1)
            state = state + self.state_from_nested(torch.cat([nested_node, nested_edge, state, stats], dim=-1))

        n_mean = _scatter(h, batch, bs, 'mean')
        n_max = _scatter(h, batch, bs, 'max')
        e_mean = _scatter(e, batch_edge, bs, 'mean')
        e_max = _scatter(e, batch_edge, bs, 'max')
        global_stats = torch.stack([
            scatter_mean(ionicity.unsqueeze(-1), batch_edge, dim_size=bs).squeeze(-1),
            scatter_mean(bond_strain.abs().unsqueeze(-1), batch_edge, dim_size=bs).squeeze(-1),
            scatter_mean(stiff_proxy.unsqueeze(-1), batch_edge, dim_size=bs).squeeze(-1),
            (e_max - e_mean).abs().mean(dim=-1),
        ], dim=-1)
        graph_h = self.graph_encoder(torch.cat([n_mean, n_max, e_mean, e_max, state, e_max - e_mean, global_stats], dim=-1))
        return self.out(graph_h)




class JMPGeoLiteExpertV2(nn.Module):
    """Edge-focused higher-order geometry expert with lighter state coupling."""

    def __init__(self, depth=4):
        super().__init__()
        self.depth = depth
        self.node_embed = TriSourceNodeEmbed(SITE_FEAT_DIM, output_dim=NODE_DIM)
        self.bessel = BesselBasis(num_radial=NUM_RADIAL, cutoff=CUTOFF, envelope_exponent=5, trainable=True)
        self.bcv = BondCharacterVector(output_dim=BCV_DIM)
        self.edge_embed = BCVConcatEdge(rbf_dim=NUM_RADIAL, bcv_dim=BCV_DIM, edge_dim=EDGE_DIM)
        self.comp_state_proj = nn.Sequential(nn.Linear(NODE_DIM, STATE_DIM), nn.SiLU(), nn.Linear(STATE_DIM, STATE_DIM))
        self.blocks = nn.ModuleList([DualPathBlock(NODE_DIM, EDGE_DIM, STATE_DIM, NUM_ANGLE_BASIS) for _ in range(depth)])
        self.angle_basis = FourierAngleBasis(num_basis=NUM_ANGLE_BASIS)
        self.triplet_edge_mlp = nn.Sequential(
            nn.Linear(EDGE_DIM * 2 + NUM_ANGLE_BASIS + 5, EDGE_DIM), nn.SiLU(),
            nn.Linear(EDGE_DIM, EDGE_DIM))
        self.edge_refine = nn.Sequential(nn.Linear(EDGE_DIM, EDGE_DIM), nn.SiLU(), nn.Linear(EDGE_DIM, EDGE_DIM))
        self.edge_head = nn.Sequential(
            nn.Linear(EDGE_DIM * 3 + NODE_DIM + 4, 192), nn.SiLU(),
            nn.Linear(192, 96), nn.SiLU(),
            nn.Linear(96, 1))

    def _nested_edge_update(self, e, pos, edge_index, angle_index):
        if angle_index.shape[1] == 0:
            return e
        src, dst = edge_index[0], edge_index[1]
        vec = pos[dst] - pos[src]
        va = vec[angle_index[0]]
        vb = vec[angle_index[1]]
        na = va.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        nb = vb.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        cosang = (va * vb).sum(dim=-1, keepdim=True) / (na * nb)
        ang = torch.acos(cosang.clamp(-0.999999, 0.999999))
        cross = torch.cross(va, vb, dim=-1).norm(dim=-1, keepdim=True) / (na * nb)
        pair_feat = torch.cat([e[angle_index[0]], e[angle_index[1]], self.angle_basis(ang), cosang, torch.sin(ang), torch.cos(ang), cross, (na - nb).abs()], dim=-1)
        msg = self.triplet_edge_mlp(pair_feat)
        agg = scatter_mean(msg, angle_index[0], dim_size=e.size(0))
        return e + self.edge_refine(agg)

    def forward(self, data):
        z, pos = data.z, data.pos
        ei, edge_attr, batch = data.edge_index, data.edge_attr, data.batch
        site_feat = data.site_feat
        angle_index = getattr(data, 'angle_index', torch.zeros(2, 0, dtype=torch.long, device=z.device))
        src, dst = ei[0], ei[1]
        bs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        batch_edge = batch[src]
        h = self.node_embed(z, site_feat)
        rbf = self.bessel(edge_attr)
        bcv = self.bcv(z[src], z[dst], edge_attr)
        d = edge_attr.squeeze(-1) if edge_attr.dim() > 1 else edge_attr
        en_vals = self.bcv.en[z.long()]
        en_s, en_d = en_vals[src], en_vals[dst]
        cov_s = self.bcv.cov_r[z.long()][src]
        cov_d = self.bcv.cov_r[z.long()][dst]
        r_sum = cov_s + cov_d + 1e-4
        ionicity = (en_s - en_d).abs() / 4.0
        bond_strain = ((d - r_sum) / r_sum).clamp(-3.0, 3.0)
        stiff_proxy = (en_s * en_d / (d * d + 1e-6)).clamp(max=5.0)
        physics_bypass = torch.stack([ionicity, bond_strain, stiff_proxy], dim=-1)
        e = self.edge_embed(rbf, bcv, physics_bypass)
        state = self.comp_state_proj(scatter_mean(h, batch, dim_size=bs))
        for block in self.blocks:
            h, e, state = block(h, e, state, pos, ei, angle_index, batch, batch_edge, bs)
            e = self._nested_edge_update(e, pos, ei, angle_index)
        e_mean = _scatter(e, batch_edge, bs, 'mean')
        e_max = _scatter(e, batch_edge, bs, 'max')
        e_var = _scatter((e - e_mean[batch_edge]) ** 2, batch_edge, bs, 'mean')
        n_mean = _scatter(h, batch, bs, 'mean')
        stats = torch.stack([
            scatter_mean(ionicity.unsqueeze(-1), batch_edge, dim_size=bs).squeeze(-1),
            scatter_mean(bond_strain.abs().unsqueeze(-1), batch_edge, dim_size=bs).squeeze(-1),
            scatter_mean(stiff_proxy.unsqueeze(-1), batch_edge, dim_size=bs).squeeze(-1),
            e_var.mean(dim=-1),
        ], dim=-1)
        return self.edge_head(torch.cat([e_mean, e_max, e_var, n_mean, stats], dim=-1))


class MatminerSelectedAdapterExpert(nn.Module):
    """Graph expert with selected matminer descriptors for tail/regime support."""

    def __init__(self, task_name, trunk_depth=4):
        super().__init__()
        self.task_name = task_name
        self.task_names = list(TASKS.keys())
        self.task_to_idx = {name: i for i, name in enumerate(self.task_names)}
        self.task_idx = self.task_to_idx.get(task_name, 0)
        self.node_embed = TriSourceNodeEmbed(SITE_FEAT_DIM, output_dim=NODE_DIM)
        self.bessel = BesselBasis(num_radial=NUM_RADIAL, cutoff=CUTOFF, envelope_exponent=5, trainable=True)
        self.bcv = BondCharacterVector(output_dim=BCV_DIM)
        self.edge_embed = BCVConcatEdge(rbf_dim=NUM_RADIAL, bcv_dim=BCV_DIM, edge_dim=EDGE_DIM)
        self.comp_state_proj = nn.Sequential(nn.Linear(NODE_DIM, STATE_DIM), nn.SiLU(), nn.Linear(STATE_DIM, STATE_DIM))
        self.task_embed = nn.Embedding(len(self.task_names), 16)
        self.trunk = nn.ModuleList([DualPathBlock(NODE_DIM, EDGE_DIM, STATE_DIM, NUM_ANGLE_BASIS) for _ in range(trunk_depth)])
        self.knowledge_proj = nn.Sequential(nn.Linear(SELECTED_MATMINER_DIM, 64), nn.SiLU(), nn.Linear(64, 32))
        self.main_encoder = nn.Sequential(nn.Linear(NODE_DIM * 2 + EDGE_DIM * 2 + STATE_DIM + 16 + 32, 192), nn.SiLU(), nn.Linear(192, 96), nn.SiLU())
        self.tail_encoder = nn.Sequential(nn.Linear(NODE_DIM * 2 + EDGE_DIM * 2 + STATE_DIM + 16 + 32 + 6, 192), nn.SiLU(), nn.Linear(192, 96), nn.SiLU())
        self.main_head = nn.Linear(96, 1)
        self.task_tau = nn.ParameterDict({
            'log_kvrh': nn.Parameter(torch.tensor(1.60)),
            'log_gvrh': nn.Parameter(torch.tensor(1.26)),
        })
        self.task_scale = nn.ParameterDict({
            'log_kvrh': nn.Parameter(torch.tensor(4.0)),
            'log_gvrh': nn.Parameter(torch.tensor(5.0)),
        })
        self.tail_gate = nn.Sequential(nn.Linear(STATE_DIM + NODE_DIM * 2 + EDGE_DIM * 2 + 16 + 6 + 32, 96), nn.SiLU(), nn.Linear(96, 1))
        self.tail_delta = nn.Sequential(nn.Linear(96 + 32 + 6, 96), nn.SiLU(), nn.Linear(96, 1))

    def forward(self, data):
        z, pos = data.z, data.pos
        ei, edge_attr, batch = data.edge_index, data.edge_attr, data.batch
        site_feat = data.site_feat
        src, dst = ei[0], ei[1]
        bs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        batch_edge = batch[src]
        angle_index = getattr(data, 'angle_index', torch.zeros(2, 0, dtype=torch.long, device=z.device))
        task_emb = self.task_embed.weight[self.task_idx].unsqueeze(0).expand(bs, -1)
        h = self.node_embed(z, site_feat)
        rbf = self.bessel(edge_attr)
        bcv = self.bcv(z[src], z[dst], edge_attr)
        d = edge_attr.squeeze(-1) if edge_attr.dim() > 1 else edge_attr
        en_vals = self.bcv.en[z.long()]
        en_s, en_d = en_vals[src], en_vals[dst]
        cov_s = self.bcv.cov_r[z.long()][src]
        cov_d = self.bcv.cov_r[z.long()][dst]
        r_sum = cov_s + cov_d + 1e-4
        ionicity = (en_s - en_d).abs() / 4.0
        bond_strain = ((d - r_sum) / r_sum).clamp(-3.0, 3.0)
        stiff_proxy = (en_s * en_d / (d * d + 1e-6)).clamp(max=5.0)
        physics_bypass = torch.stack([ionicity, bond_strain, stiff_proxy], dim=-1)
        e = self.edge_embed(rbf, bcv, physics_bypass)
        state = self.comp_state_proj(scatter_mean(h, batch, dim_size=bs))
        for block in self.trunk:
            h, e, state = block(h, e, state, pos, ei, angle_index, batch, batch_edge, bs)
        n_mean = _scatter(h, batch, bs, 'mean')
        n_max = _scatter(h, batch, bs, 'max')
        e_mean = _scatter(e, batch_edge, bs, 'mean')
        e_max = _scatter(e, batch_edge, bs, 'max')
        regime_stats = torch.stack([ionicity.mean().expand(bs), bond_strain.abs().mean().expand(bs), stiff_proxy.mean().expand(bs), (n_max - n_mean).abs().mean(dim=-1), (e_max - e_mean).abs().mean(dim=-1), state.mean(dim=-1)], dim=-1)
        knowledge = self.knowledge_proj(_get_graph_selected_knowledge_feat(data, bs))
        main_h = self.main_encoder(torch.cat([n_mean, n_max, e_mean, e_max, state, task_emb, knowledge], dim=-1))
        tail_h = self.tail_encoder(torch.cat([n_mean, n_max, e_mean, e_max, state, task_emb, knowledge, regime_stats], dim=-1))
        p_main = self.main_head(main_h).squeeze(-1)
        tau = self.task_tau['log_kvrh' if self.task_name == 'log_kvrh' else 'log_gvrh']
        scale = self.task_scale['log_kvrh' if self.task_name == 'log_kvrh' else 'log_gvrh']
        prior_low = torch.sigmoid(scale.abs() * (tau - p_main))
        gate = torch.sigmoid(self.tail_gate(torch.cat([state, n_mean, n_max, e_mean, e_max, task_emb, regime_stats, knowledge], dim=-1)).squeeze(-1))
        delta = F.softplus(self.tail_delta(torch.cat([tail_h, knowledge, regime_stats], dim=-1)).squeeze(-1))
        pred = p_main - prior_low * gate * delta
        return pred.unsqueeze(-1)


class GeoKnowledgeHybridExpert(nn.Module):
    """Low-correlation expert: edge-focused geometry + selected knowledge residual."""

    def __init__(self, task_name, depth=4):
        super().__init__()
        self.task_name = task_name
        self.node_embed = TriSourceNodeEmbed(SITE_FEAT_DIM, output_dim=NODE_DIM)
        self.bessel = BesselBasis(num_radial=NUM_RADIAL, cutoff=CUTOFF, envelope_exponent=5, trainable=True)
        self.bcv = BondCharacterVector(output_dim=BCV_DIM)
        self.edge_embed = BCVConcatEdge(rbf_dim=NUM_RADIAL, bcv_dim=BCV_DIM, edge_dim=EDGE_DIM)
        self.comp_state_proj = nn.Sequential(nn.Linear(NODE_DIM, STATE_DIM), nn.SiLU(), nn.Linear(STATE_DIM, STATE_DIM))
        self.blocks = nn.ModuleList([DualPathBlock(NODE_DIM, EDGE_DIM, STATE_DIM, NUM_ANGLE_BASIS) for _ in range(depth)])
        self.angle_basis = FourierAngleBasis(num_basis=NUM_ANGLE_BASIS)
        self.triplet_edge_mlp = nn.Sequential(
            nn.Linear(EDGE_DIM * 2 + NUM_ANGLE_BASIS + 5, EDGE_DIM), nn.SiLU(),
            nn.Linear(EDGE_DIM, EDGE_DIM)
        )
        self.edge_refine = nn.Sequential(
            nn.Linear(EDGE_DIM, EDGE_DIM), nn.SiLU(), nn.Linear(EDGE_DIM, EDGE_DIM)
        )
        self.geo_proj = nn.Sequential(
            nn.Linear(EDGE_DIM * 3 + NODE_DIM + STATE_DIM + 4, 192), nn.SiLU(),
            nn.Linear(192, 96), nn.SiLU()
        )
        self.knowledge_proj = nn.Sequential(
            nn.Linear(SELECTED_MATMINER_DIM, 64), nn.SiLU(),
            nn.Linear(64, 32), nn.SiLU()
        )
        self.mix_gate = nn.Sequential(
            nn.Linear(96 + 32 + 6, 96), nn.SiLU(),
            nn.Linear(96, 2)
        )
        self.geo_head = nn.Linear(96, 1)
        self.knowledge_head = nn.Sequential(
            nn.Linear(32 + 6, 64), nn.SiLU(), nn.Linear(64, 1)
        )
        self.hybrid_head = nn.Sequential(
            nn.Linear(96 + 32 + 6, 96), nn.SiLU(), nn.Linear(96, 1)
        )

    def _nested_edge_update(self, e, pos, edge_index, angle_index):
        if angle_index.shape[1] == 0:
            return e
        src, dst = edge_index[0], edge_index[1]
        vec = pos[dst] - pos[src]
        va = vec[angle_index[0]]
        vb = vec[angle_index[1]]
        na = va.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        nb = vb.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        cosang = (va * vb).sum(dim=-1, keepdim=True) / (na * nb)
        ang = torch.acos(cosang.clamp(-0.999999, 0.999999))
        cross = torch.cross(va, vb, dim=-1).norm(dim=-1, keepdim=True) / (na * nb)
        pair_feat = torch.cat([
            e[angle_index[0]], e[angle_index[1]], self.angle_basis(ang),
            cosang, torch.sin(ang), torch.cos(ang), cross, (na - nb).abs()
        ], dim=-1)
        msg = self.triplet_edge_mlp(pair_feat)
        agg = scatter_mean(msg, angle_index[0], dim_size=e.size(0))
        return e + self.edge_refine(agg)

    def forward(self, data):
        z, pos = data.z, data.pos
        ei, edge_attr, batch = data.edge_index, data.edge_attr, data.batch
        site_feat = data.site_feat
        angle_index = getattr(data, 'angle_index', torch.zeros(2, 0, dtype=torch.long, device=z.device))
        src, dst = ei[0], ei[1]
        bs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        batch_edge = batch[src]

        h = self.node_embed(z, site_feat)
        rbf = self.bessel(edge_attr)
        bcv = self.bcv(z[src], z[dst], edge_attr)
        d = edge_attr.squeeze(-1) if edge_attr.dim() > 1 else edge_attr
        en_vals = self.bcv.en[z.long()]
        en_s, en_d = en_vals[src], en_vals[dst]
        cov_s = self.bcv.cov_r[z.long()][src]
        cov_d = self.bcv.cov_r[z.long()][dst]
        r_sum = cov_s + cov_d + 1e-4
        ionicity = (en_s - en_d).abs() / 4.0
        bond_strain = ((d - r_sum) / r_sum).clamp(-3.0, 3.0)
        stiff_proxy = (en_s * en_d / (d * d + 1e-6)).clamp(max=5.0)
        physics_bypass = torch.stack([ionicity, bond_strain, stiff_proxy], dim=-1)
        e = self.edge_embed(rbf, bcv, physics_bypass)
        state = self.comp_state_proj(scatter_mean(h, batch, dim_size=bs))
        for block in self.blocks:
            h, e, state = block(h, e, state, pos, ei, angle_index, batch, batch_edge, bs)
            e = self._nested_edge_update(e, pos, ei, angle_index)

        e_mean = _scatter(e, batch_edge, bs, 'mean')
        e_max = _scatter(e, batch_edge, bs, 'max')
        e_var = _scatter((e - e_mean[batch_edge]) ** 2, batch_edge, bs, 'mean')
        n_mean = _scatter(h, batch, bs, 'mean')
        stats = torch.stack([
            scatter_mean(ionicity.unsqueeze(-1), batch_edge, dim_size=bs).squeeze(-1),
            scatter_mean(bond_strain.abs().unsqueeze(-1), batch_edge, dim_size=bs).squeeze(-1),
            scatter_mean(stiff_proxy.unsqueeze(-1), batch_edge, dim_size=bs).squeeze(-1),
            e_var.mean(dim=-1),
            state.mean(dim=-1),
            (e_max - e_mean).abs().mean(dim=-1),
        ], dim=-1)
        geo_h = self.geo_proj(torch.cat([e_mean, e_max, e_var, n_mean, state, stats[:, :4]], dim=-1))
        know = self.knowledge_proj(_get_graph_selected_knowledge_feat(data, bs))
        mix_in = torch.cat([geo_h, know, stats], dim=-1)
        mix = torch.softmax(self.mix_gate(mix_in), dim=-1)
        geo_pred = self.geo_head(geo_h).squeeze(-1)
        know_pred = self.knowledge_head(torch.cat([know, stats], dim=-1)).squeeze(-1)
        hybrid = self.hybrid_head(mix_in).squeeze(-1)
        pred = mix[:, 0] * geo_pred + mix[:, 1] * know_pred + hybrid
        return pred.unsqueeze(-1)


class PerovPhaseProxyExpert(nn.Module):
    """Perovskite expert emphasizing phase proxies and role chemistry."""

    def __init__(self, depth=3):
        super().__init__()
        self.depth = depth
        self.node_embed = TriSourceNodeEmbed(SITE_FEAT_DIM, output_dim=NODE_DIM)
        self.role_proj = nn.Sequential(nn.Linear(3, NODE_DIM), nn.SiLU(), nn.Linear(NODE_DIM, NODE_DIM))
        self.bessel = BesselBasis(num_radial=NUM_RADIAL, cutoff=CUTOFF, envelope_exponent=5, trainable=True)
        self.bcv = BondCharacterVector(output_dim=BCV_DIM)
        self.edge_embed = BCVConcatEdge(rbf_dim=NUM_RADIAL, bcv_dim=BCV_DIM, edge_dim=EDGE_DIM)
        self.comp_state_proj = nn.Sequential(nn.Linear(NODE_DIM, STATE_DIM), nn.SiLU(), nn.Linear(STATE_DIM, STATE_DIM))
        self.desc_proj = nn.Sequential(nn.Linear(PEROV_DESC_DIM, STATE_DIM), nn.SiLU(), nn.Linear(STATE_DIM, STATE_DIM))
        self.blocks = nn.ModuleList([DenseGNNConvOrig(NODE_DIM, EDGE_DIM, STATE_DIM, local_agg='sum', global_agg='max') for _ in range(depth)])
        self.phase_proxy = nn.Sequential(nn.Linear(PEROV_DESC_DIM + 9, 96), nn.SiLU(), nn.Linear(96, 48), nn.SiLU())
        self.graph_encoder = nn.Sequential(nn.Linear(NODE_DIM * 2 + EDGE_DIM * 2 + STATE_DIM + 48 + 9, 192), nn.SiLU(), nn.Linear(192, 96), nn.SiLU())
        self.out = nn.Linear(96, 1)

    def _role_counts(self, role_feat, batch, bs):
        counts = scatter_sum(role_feat, batch, dim_size=bs)
        frac = counts / counts.sum(dim=-1, keepdim=True).clamp(min=1.0)
        return counts, frac

    def forward(self, data):
        z, pos = data.z, data.pos
        ei, edge_attr, batch = data.edge_index, data.edge_attr, data.batch
        site_feat = data.site_feat
        role_feat = getattr(data, 'role_feat', torch.zeros(z.size(0), 3, device=z.device))
        global_desc = getattr(data, 'global_desc', torch.zeros(1, PEROV_DESC_DIM, device=z.device))
        if global_desc.dim() == 1:
            global_desc = global_desc.unsqueeze(0)
        src, dst = ei[0], ei[1]
        bs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        batch_edge = batch[src]
        angle_index = getattr(data, 'angle_index', torch.zeros(2, 0, dtype=torch.long, device=z.device))
        h = self.node_embed(z, site_feat) + self.role_proj(role_feat)
        rbf = self.bessel(edge_attr)
        bcv = self.bcv(z[src], z[dst], edge_attr)
        d = edge_attr.squeeze(-1) if edge_attr.dim() > 1 else edge_attr
        en_vals = self.bcv.en[z.long()]
        en_s, en_d = en_vals[src], en_vals[dst]
        cov_s = self.bcv.cov_r[z.long()][src]
        cov_d = self.bcv.cov_r[z.long()][dst]
        r_sum = cov_s + cov_d + 1e-4
        ionicity = (en_s - en_d).abs() / 4.0
        bond_strain = ((d - r_sum) / r_sum).clamp(-3.0, 3.0)
        stiff_proxy = (en_s * en_d / (d * d + 1e-6)).clamp(max=5.0)
        physics_bypass = torch.stack([ionicity, bond_strain, stiff_proxy], dim=-1)
        e = self.edge_embed(rbf, bcv, physics_bypass)
        state = self.comp_state_proj(scatter_mean(h, batch, dim_size=bs)) + self.desc_proj(global_desc)
        for block in self.blocks:
            h, e, state = block(h, e, state, pos, ei, angle_index, batch, batch_edge, bs)
        n_mean = _scatter(h, batch, bs, 'mean')
        n_max = _scatter(h, batch, bs, 'max')
        e_mean = _scatter(e, batch_edge, bs, 'mean')
        e_max = _scatter(e, batch_edge, bs, 'max')
        counts, frac = self._role_counts(role_feat, batch, bs)
        phase_stats = torch.cat([frac, counts / counts.sum(dim=-1, keepdim=True).clamp(min=1.0), global_desc[:, :3]], dim=-1)
        proxy = self.phase_proxy(torch.cat([global_desc, phase_stats], dim=-1))
        graph_h = self.graph_encoder(torch.cat([n_mean, n_max, e_mean, e_max, state, proxy, phase_stats], dim=-1))
        return self.out(graph_h)


class DenseGNNConvOrig(nn.Module):
    """Original DenseGNN convolution: edge→node→global with configurable aggregation.

    local_agg options: 'sum', 'mean', 'max', 'concat_max' (concat sum+max)
    global_agg options: 'sum', 'mean', 'max'
    """

    def __init__(self, node_dim, edge_dim, state_dim, local_agg='sum', global_agg='mean'):
        super().__init__()
        self.local_agg = local_agg
        self.global_agg = global_agg
        # Edge: concat(n_src, n_dst, edge, state) → MLP → residual + act
        self.edge_mlp = nn.Sequential(
            nn.Linear(node_dim * 2 + edge_dim + state_dim, edge_dim), nn.SiLU())
        # Node: concat(node, agg_edges, state) → MLP → residual + act
        # If concat_*: input has 2x edge_dim (two aggregations concatenated)
        node_edge_in = edge_dim * 2 if local_agg in ('concat_max', 'concat_mean') else edge_dim
        self.node_mlp = nn.Sequential(
            nn.Linear(node_dim + node_edge_in + state_dim, node_dim), nn.SiLU())
        # Global: concat(pool_edges, pool_nodes, state) → MLP → residual + act
        self.global_mlp = nn.Sequential(
            nn.Linear(edge_dim + node_dim + state_dim, state_dim), nn.SiLU())

    def forward(self, h, e, state, pos, edge_index, angle_index,
                batch, batch_edge, batch_size):
        src, dst = edge_index[0], edge_index[1]
        N = h.size(0)

        # Edge update
        g_e = state[batch_edge]
        ed_cat = torch.cat([h[dst], h[src], e, g_e], dim=-1)
        e_new = self.edge_mlp(ed_cat) + e

        # Node update with configurable local aggregation
        if self.local_agg == 'concat_max':
            agg_sum = _scatter(e_new, dst, N, 'sum')
            agg_max = _scatter(e_new, dst, N, 'max')
            agg_e = torch.cat([agg_sum, agg_max], dim=-1)
        elif self.local_agg == 'concat_mean':
            agg_sum = _scatter(e_new, dst, N, 'sum')
            agg_mean = _scatter(e_new, dst, N, 'mean')
            agg_e = torch.cat([agg_sum, agg_mean], dim=-1)
        else:
            agg_e = _scatter(e_new, dst, N, self.local_agg)
        g_n = state[batch]
        nd_cat = torch.cat([h, agg_e, g_n], dim=-1)
        h_new = self.node_mlp(nd_cat) + h

        # Global update with configurable global aggregation
        pool_e = _scatter(e_new, batch_edge, batch_size, self.global_agg)
        pool_n = _scatter(h_new, batch, batch_size, self.global_agg)
        ug_cat = torch.cat([pool_e, pool_n, state], dim=-1)
        state_new = self.global_mlp(ug_cat) + state

        return h_new, e_new, state_new


class MultiAggConv(nn.Module):
    """Context-Adaptive Multi-Aggregation Convolution.

    Instead of a single fixed aggregation (sum or mean or max), computes
    ALL THREE simultaneously and combines them with weights modulated by
    the material-level state vector. The state encodes composition info,
    so the aggregation strategy adapts per-material:
      - ionic crystals may favor sum (total charge)
      - metals may favor mean (average coordination)
      - molecular crystals may favor max (strongest interaction)

    Only ~600 extra params per layer vs DenseGNNConvOrig.
    """

    def __init__(self, node_dim, edge_dim, state_dim):
        super().__init__()
        # Edge update (same as DenseGNNConvOrig)
        self.edge_mlp = nn.Sequential(
            nn.Linear(node_dim * 2 + edge_dim + state_dim, edge_dim), nn.SiLU())
        # Context-adaptive aggregation: state → softmax(3) weights for sum/mean/max
        self.agg_gate = nn.Sequential(
            nn.Linear(state_dim, 16), nn.SiLU(),
            nn.Linear(16, 3))
        # Node update
        self.node_mlp = nn.Sequential(
            nn.Linear(node_dim + edge_dim + state_dim, node_dim), nn.SiLU())
        # Global update
        self.global_mlp = nn.Sequential(
            nn.Linear(edge_dim + node_dim + state_dim, state_dim), nn.SiLU())

    def forward(self, h, e, state, pos, edge_index, angle_index,
                batch, batch_edge, batch_size):
        src, dst = edge_index[0], edge_index[1]
        N = h.size(0)

        # Edge update
        g_e = state[batch_edge]
        e_new = self.edge_mlp(torch.cat([h[dst], h[src], e, g_e], dim=-1)) + e

        # Multi-aggregation: compute all 3
        agg_sum = _scatter(e_new, dst, N, 'sum')
        agg_mean = _scatter(e_new, dst, N, 'mean')
        agg_max = _scatter(e_new, dst, N, 'max')

        # Context-adaptive weights from state (material-level → per-node)
        w = torch.softmax(self.agg_gate(state), dim=-1)  # (B, 3)
        w_n = w[batch]  # (N, 3)
        agg = w_n[:, 0:1] * agg_sum + w_n[:, 1:2] * agg_mean + w_n[:, 2:3] * agg_max

        # Node update
        g_n = state[batch]
        h_new = self.node_mlp(torch.cat([h, agg, g_n], dim=-1)) + h

        # Global update (mean pooling for stability)
        pool_e = _scatter(e_new, batch_edge, batch_size, 'mean')
        pool_n = _scatter(h_new, batch, batch_size, 'mean')
        state_new = self.global_mlp(torch.cat([pool_e, pool_n, state], dim=-1)) + state

        return h_new, e_new, state_new


# ---------------------------------------------------------------------------
# MultiAggV3 components: lightweight V2 + state-context adapters
# ---------------------------------------------------------------------------

class StateContextAdapter(nn.Module):
    """Lightweight state-context adapter on top of a V2 block.

    Keeps the strong local inductive bias of MultiAggV2 intact and only adds
    a low-cost graph-conditioned correction path. This is intentionally much
    cheaper than the earlier heavy three-branch V3 attempt.
    """

    def __init__(self, node_dim, edge_dim, state_dim):
        super().__init__()
        self.node_film = nn.Linear(state_dim, node_dim * 2)
        self.edge_film = nn.Linear(state_dim, edge_dim * 2)
        self.graph_gate = nn.Sequential(
            nn.Linear(node_dim + edge_dim + state_dim, 64), nn.SiLU(),
            nn.Linear(64, 2))
        self.state_delta = nn.Sequential(
            nn.Linear(node_dim + edge_dim + state_dim, state_dim), nn.SiLU(),
            nn.Linear(state_dim, state_dim))
        self.node_norm = nn.LayerNorm(node_dim)
        self.edge_norm = nn.LayerNorm(edge_dim)
        self.state_norm = nn.LayerNorm(state_dim)

    def forward(self, h, e, state, batch, batch_edge, batch_size):
        node_scale, node_shift = self.node_film(state).chunk(2, dim=-1)
        edge_scale, edge_shift = self.edge_film(state).chunk(2, dim=-1)

        h_ctx = h + 0.1 * (h * torch.tanh(node_scale[batch]) + node_shift[batch])
        e_ctx = e + 0.1 * (e * torch.tanh(edge_scale[batch_edge]) + edge_shift[batch_edge])

        n_base = scatter_mean(h, batch, dim_size=batch_size)
        e_base = scatter_mean(e, batch_edge, dim_size=batch_size)
        gate = torch.softmax(self.graph_gate(torch.cat([n_base, e_base, state], dim=-1)), dim=-1)
        gate_n = gate[batch]
        gate_e = gate[batch_edge]

        h_out = gate_n[:, :1] * h + gate_n[:, 1:2] * h_ctx
        e_out = gate_e[:, :1] * e + gate_e[:, 1:2] * e_ctx

        n_out = scatter_mean(h_out, batch, dim_size=batch_size)
        e_out_pool = scatter_mean(e_out, batch_edge, dim_size=batch_size)
        s_out = state + self.state_delta(torch.cat([n_out, e_out_pool, state], dim=-1))

        return self.node_norm(h_out), self.edge_norm(e_out), self.state_norm(s_out), gate


class MultiAggV3(nn.Module):
    """MultiAggV3.1: MultiAggV2 trunk + lightweight context adapters.

    Design goal:
      - preserve the strong MultiAggV2 local physics path
      - add only a small graph-conditioned correction path
      - keep parameter growth moderate and inference single-pass
    """

    N_DIM = 128
    E_DIM = 128
    S_DIM = 64
    PHYS_DIM = 32

    def __init__(self, depth=12):
        super().__init__()
        ND, ED, SD, PD = self.N_DIM, self.E_DIM, self.S_DIM, self.PHYS_DIM
        self.depth = depth
        self._last_gate = None

        self.node_embed = TriSourceNodeEmbed(SITE_FEAT_DIM, output_dim=ND)
        self.bessel = BesselBasis(num_radial=NUM_RADIAL, cutoff=CUTOFF,
                                  envelope_exponent=5, trainable=True)
        self.bcv = BondCharacterVector(output_dim=BCV_DIM)
        self.edge_embed = BCVConcatEdge(rbf_dim=NUM_RADIAL, bcv_dim=BCV_DIM,
                                        edge_dim=ED)
        self.comp_state_proj = nn.Sequential(
            nn.Linear(ND, SD), nn.SiLU(), nn.Linear(SD, SD))
        self.phys_condense = nn.Sequential(
            nn.Linear(NUM_RADIAL + BCV_DIM + 3, PD), nn.SiLU())

        self.blocks = nn.ModuleList([
            MultiAggV2Conv(ND, ED, SD, PD) for _ in range(depth)
        ])
        self.adapters = nn.ModuleList([
            StateContextAdapter(ND, ED, SD) for _ in range(depth)
        ])

        self.node_transitions = nn.ModuleList()
        self.edge_transitions = nn.ModuleList()
        self.state_transitions = nn.ModuleList()
        for i in range(1, depth):
            self.node_transitions.append(nn.Sequential(
                nn.Linear(ND * (i + 1), ND), nn.SiLU()))
            self.edge_transitions.append(nn.Sequential(
                nn.Linear(ED * (i + 1), ED), nn.SiLU()))
            self.state_transitions.append(nn.Sequential(
                nn.Linear(SD * (i + 1), SD), nn.SiLU()))

        final_n = ND * (depth + 1)
        final_e = ED * (depth + 1)
        final_s = SD * (depth + 1)
        readout_dim = (final_n + final_e) * 2 + final_s
        self.pool = MeanPooling()
        self.output_mlp = OutputMLP(in_dim=readout_dim, hidden_dims=[256, 128], out_dim=1)
        self.regime_head = OutputMLP(in_dim=ND + ED + SD, hidden_dims=[128, 64], out_dim=1)
        self.regime_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, data):
        z, pos = data.z, data.pos
        ei, edge_attr, batch = data.edge_index, data.edge_attr, data.batch
        site_feat = data.site_feat
        src, dst = ei[0], ei[1]
        bs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        batch_edge = batch[src]

        h = self.node_embed(z, site_feat)
        rbf = self.bessel(edge_attr)
        bcv = self.bcv(z[src], z[dst], edge_attr)
        d = edge_attr.squeeze(-1) if edge_attr.dim() > 1 else edge_attr
        en_vals = self.bcv.en[z.long()]
        en_s, en_d = en_vals[src], en_vals[dst]
        cov_s = self.bcv.cov_r[z.long()][src]
        cov_d = self.bcv.cov_r[z.long()][dst]
        r_sum = cov_s + cov_d + 1e-4
        ionicity = (en_s - en_d).abs() / 4.0
        bond_strain = ((d - r_sum) / r_sum).clamp(-3.0, 3.0)
        stiff_proxy = (en_s * en_d / (d * d + 1e-6)).clamp(max=5.0)
        physics_bypass = torch.stack([ionicity, bond_strain, stiff_proxy], dim=-1)
        e = self.edge_embed(rbf, bcv, physics_bypass)
        phys_edge = self.phys_condense(torch.cat([rbf, bcv, physics_bypass], dim=-1))

        mean_h = scatter_mean(h, batch, dim_size=bs)
        state = self.comp_state_proj(mean_h)

        list_n, list_e, list_s = [h], [e], [state]
        gate_stats = []
        for i, block in enumerate(self.blocks):
            if i > 0:
                h_in = self.node_transitions[i - 1](torch.cat(list_n, dim=-1))
                e_in = self.edge_transitions[i - 1](torch.cat(list_e, dim=-1))
                s_in = self.state_transitions[i - 1](torch.cat(list_s, dim=-1))
            else:
                h_in, e_in, s_in = h, e, state

            h_out, e_out, s_out = block(h_in, e_in, s_in, ei, batch, batch_edge, bs, phys_edge)
            h_out, e_out, s_out, gate = self.adapters[i](h_out, e_out, s_out, batch, batch_edge, bs)
            gate_stats.append(gate)
            list_n.append(h_out)
            list_e.append(e_out)
            list_s.append(s_out)

        self._last_gate = torch.stack(gate_stats, dim=0).mean(dim=0)

        n_final = torch.cat(list_n, dim=-1)
        e_final = torch.cat(list_e, dim=-1)
        s_final = torch.cat(list_s, dim=-1)
        n_mean = self.pool(n_final, batch, bs)
        n_max = _scatter(n_final, batch, bs, 'max')
        e_mean = self.pool(e_final, batch_edge, bs)
        e_max = _scatter(e_final, batch_edge, bs, 'max')
        graph_feat = torch.cat([n_mean, n_max, e_mean, e_max, s_final], dim=-1)
        main_pred = self.output_mlp(graph_feat)

        regime_feat = torch.cat([
            scatter_mean(list_n[-1], batch, dim_size=bs),
            scatter_mean(list_e[-1], batch_edge, dim_size=bs),
            list_s[-1],
        ], dim=-1)
        delta = self.regime_head(regime_feat)
        return main_pred + self.regime_scale * delta
class PrototypeResidualAdapter(nn.Module):
    """Prototype-routed graph residual head.

    Learns a small set of chemistry prototypes and predicts a residual correction
    conditioned on the soft prototype assignment of the current graph.
    """

    def __init__(self, in_dim, hidden_dim=128, num_prototypes=8, proto_dim=64):
        super().__init__()
        self.num_prototypes = num_prototypes
        self.proto_dim = proto_dim
        self.query = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, proto_dim))
        self.prototypes = nn.Parameter(torch.randn(num_prototypes, proto_dim) * 0.02)
        self.proto_value = nn.Parameter(torch.randn(num_prototypes, proto_dim) * 0.02)
        self.residual_mlp = nn.Sequential(
            nn.Linear(in_dim + proto_dim + num_prototypes, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1))
        self.scale = nn.Parameter(torch.tensor(0.2))
        self._last_weights = None

    def forward(self, graph_feat):
        q = self.query(graph_feat)
        logits = q @ self.prototypes.t() / (self.proto_dim ** 0.5)
        weights = torch.softmax(logits, dim=-1)
        proto_context = weights @ self.proto_value
        self._last_weights = weights
        residual = self.residual_mlp(torch.cat([graph_feat, proto_context, weights], dim=-1))
        return self.scale * residual

    def regularization(self):
        proto = self.prototypes / (self.prototypes.norm(dim=-1, keepdim=True) + 1e-8)
        sim = proto @ proto.t()
        mask = ~torch.eye(self.num_prototypes, device=sim.device, dtype=torch.bool)
        sim_loss = sim[mask].mean()
        weights = self._last_weights
        if weights is None:
            return sim_loss
        entropy = -(weights * (weights.clamp(min=1e-8).log())).sum(dim=-1).mean()
        target_entropy = math.log(float(self.num_prototypes)) * 0.6
        entropy_loss = (target_entropy - entropy).clamp(min=0.0)
        return sim_loss + 0.1 * entropy_loss


class GraphChannelNorm(nn.Module):
    """Per-sample channel normalization for graph-level feature vectors."""
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=-1, keepdim=True)
        x_hat = (x - mean) / torch.sqrt(var + self.eps)
        return x_hat * self.weight + self.bias


class ShellSEBlock(nn.Module):
    """Lightweight channel recalibration over concatenated shell tokens."""
    def __init__(self, dim, reduction=8):
        super().__init__()
        hidden = max(dim // reduction, 16)
        self.norm = GraphChannelNorm(dim)
        self.gate = nn.Sequential(
            nn.Linear(dim, hidden), nn.SiLU(),
            nn.Linear(hidden, dim), nn.Sigmoid(),
        )

    def forward(self, x):
        x = self.norm(x)
        return x * self.gate(x)


class MultiAggV5(nn.Module):
    """AutoSOTA-inspired V5: shell patches + channel recalibration + suitability routing.

    Borrowed ideas:
      - xPatch: represent the graph through multiple scale-specific "patches"
        (here: short / mid / long distance shells)
      - ChannelNorm / SE: stabilize and recalibrate graph-level shell channels
      - SuitabilityFilter: route with a disciplined 3-feature subset instead of
        a large free-form router
    """

    N_DIM = 128
    E_DIM = 128
    S_DIM = 64
    PHYS_DIM = 32

    def __init__(self, depth=12, shell_splits=(0.4, 0.75)):
        super().__init__()
        ND, ED, SD, PD = self.N_DIM, self.E_DIM, self.S_DIM, self.PHYS_DIM
        self.depth = depth
        self.shell_splits = shell_splits
        self.diversity_weight = 5.0e-4

        self.node_embed = TriSourceNodeEmbed(SITE_FEAT_DIM, output_dim=ND)
        self.bessel = BesselBasis(num_radial=NUM_RADIAL, cutoff=CUTOFF,
                                  envelope_exponent=5, trainable=True)
        self.bcv = BondCharacterVector(output_dim=BCV_DIM)
        self.edge_embed = BCVConcatEdge(rbf_dim=NUM_RADIAL, bcv_dim=BCV_DIM,
                                         edge_dim=ED)
        self.comp_state_proj = nn.Sequential(
            nn.Linear(ND, SD), nn.SiLU(), nn.Linear(SD, SD))
        self.phys_condense = nn.Sequential(
            nn.Linear(NUM_RADIAL + BCV_DIM + 3, PD), nn.SiLU())

        self.blocks = nn.ModuleList([
            MultiAggV2Conv(ND, ED, SD, PD) for _ in range(depth)])
        self.node_transitions = nn.ModuleList()
        self.edge_transitions = nn.ModuleList()
        self.state_transitions = nn.ModuleList()
        for i in range(1, depth):
            self.node_transitions.append(nn.Sequential(
                nn.Linear(ND * (i + 1), ND), nn.SiLU()))
            self.edge_transitions.append(nn.Sequential(
                nn.Linear(ED * (i + 1), ED), nn.SiLU()))
            self.state_transitions.append(nn.Sequential(
                nn.Linear(SD * (i + 1), SD), nn.SiLU()))

        final_n = ND * (depth + 1)
        final_e = ED * (depth + 1)
        final_s = SD * (depth + 1)
        readout_dim = (final_n + final_e) * 2 + final_s
        self.pool = MeanPooling()
        self.output_mlp = OutputMLP(
            in_dim=readout_dim, hidden_dims=[256, 128], out_dim=1)

        shell_in = ND + ED * 2 + SD + 4
        self.shell_mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(shell_in, 128), nn.SiLU(),
                nn.Linear(128, 96), nn.SiLU())
            for _ in range(3)
        ])
        self.shell_heads = nn.ModuleList([
            nn.Sequential(nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 1))
            for _ in range(3)
        ])
        self.shell_fuse = ShellSEBlock(96 * 3, reduction=12)
        self.router = nn.Sequential(
            nn.Linear(3, 32), nn.SiLU(),
            nn.Linear(32, 3)
        )
        self.route_temp = nn.Parameter(torch.tensor(1.0))
        self._last_shell_tokens = None

    def _masked_mean(self, src, batch, mask, dim_size):
        w = mask.float().unsqueeze(-1)
        numer = scatter_sum(src * w, batch, dim_size=dim_size)
        denom = scatter_sum(w, batch, dim_size=dim_size).clamp(min=1.0)
        return numer / denom

    def _masked_max(self, src, batch, mask, dim_size):
        masked = src.masked_fill(~mask.unsqueeze(-1), float('-inf'))
        out = _scatter(masked, batch, dim_size, 'max')
        valid = scatter_sum(mask.float().unsqueeze(-1), batch, dim_size=dim_size) > 0
        out = torch.where(valid, out, torch.zeros_like(out))
        return out

    def _masked_scalar_stats(self, values, batch, mask, dim_size):
        v = values.unsqueeze(-1)
        mean = self._masked_mean(v, batch, mask, dim_size)
        mean2 = self._masked_mean(v * v, batch, mask, dim_size)
        std = (mean2 - mean * mean).clamp(min=0.0).sqrt()
        frac = scatter_sum(mask.float().unsqueeze(-1), batch, dim_size=dim_size)
        frac = frac / frac.sum(dim=0, keepdim=True).clamp(min=1.0)
        return mean, std, frac

    def diversity_loss(self, batch=None):
        if self._last_shell_tokens is None:
            return torch.tensor(0.0, device=self.route_temp.device)
        toks = self._last_shell_tokens
        toks = toks / (toks.norm(dim=-1, keepdim=True) + 1e-6)
        sim = torch.matmul(toks, toks.transpose(1, 2))
        eye = torch.eye(sim.size(1), device=sim.device, dtype=torch.bool).unsqueeze(0)
        return sim.masked_select(~eye).mean()

    def forward(self, data):
        z = data.z
        ei, edge_attr, batch = data.edge_index, data.edge_attr, data.batch
        site_feat = data.site_feat
        src, dst = ei[0], ei[1]
        bs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        batch_edge = batch[src]

        h = self.node_embed(z, site_feat)
        rbf = self.bessel(edge_attr)
        bcv = self.bcv(z[src], z[dst], edge_attr)
        d = edge_attr.squeeze(-1) if edge_attr.dim() > 1 else edge_attr
        en_vals = self.bcv.en[z.long()]
        en_s, en_d = en_vals[src], en_vals[dst]
        cov_s = self.bcv.cov_r[z.long()][src]
        cov_d = self.bcv.cov_r[z.long()][dst]
        r_sum = cov_s + cov_d + 1e-4
        ionicity = (en_s - en_d).abs() / 4.0
        bond_strain = ((d - r_sum) / r_sum).clamp(-3.0, 3.0)
        stiff_proxy = (en_s * en_d / (d * d + 1e-6)).clamp(max=5.0)
        physics_bypass = torch.stack([ionicity, bond_strain, stiff_proxy], dim=-1)
        e = self.edge_embed(rbf, bcv, physics_bypass)
        phys_edge = self.phys_condense(torch.cat([rbf, bcv, physics_bypass], dim=-1))

        mean_h = scatter_mean(h, batch, dim_size=bs)
        state = self.comp_state_proj(mean_h)

        list_n, list_e, list_s = [h], [e], [state]
        for i, block in enumerate(self.blocks):
            if i > 0:
                h_in = self.node_transitions[i - 1](torch.cat(list_n, dim=-1))
                e_in = self.edge_transitions[i - 1](torch.cat(list_e, dim=-1))
                s_in = self.state_transitions[i - 1](torch.cat(list_s, dim=-1))
            else:
                h_in, e_in, s_in = h, e, state
            h_out, e_out, s_out = block(h_in, e_in, s_in, ei, batch,
                                        batch_edge, bs, phys_edge)
            list_n.append(h_out)
            list_e.append(e_out)
            list_s.append(s_out)

        n_final = torch.cat(list_n, dim=-1)
        e_final = torch.cat(list_e, dim=-1)
        s_final = torch.cat(list_s, dim=-1)
        n_mean = self.pool(n_final, batch, bs)
        n_max = _scatter(n_final, batch, bs, 'max')
        e_mean = self.pool(e_final, batch_edge, bs)
        e_max = _scatter(e_final, batch_edge, bs, 'max')
        graph_feat = torch.cat([n_mean, n_max, e_mean, e_max, s_final], dim=-1)
        main_pred = self.output_mlp(graph_feat)

        last_node = scatter_mean(list_n[-1], batch, dim_size=bs)
        last_edge = list_e[-1]
        last_state = list_s[-1]

        short_thr = CUTOFF * self.shell_splits[0]
        mid_thr = CUTOFF * self.shell_splits[1]
        shell_masks = [
            d <= short_thr,
            (d > short_thr) & (d <= mid_thr),
            d > mid_thr,
        ]

        shell_tokens = []
        shell_residuals = []
        count_fracs = []
        total_edges = scatter_sum(torch.ones_like(d).unsqueeze(-1), batch_edge, dim_size=bs).clamp(min=1.0)
        for i, mask in enumerate(shell_masks):
            e_shell_mean = self._masked_mean(last_edge, batch_edge, mask, bs)
            e_shell_max = self._masked_max(last_edge, batch_edge, mask, bs)
            d_mean, d_std, raw_count = self._masked_scalar_stats(d, batch_edge, mask, bs)
            count_frac = raw_count / total_edges
            count_fracs.append(count_frac)
            shell_input = torch.cat([
                last_node,
                e_shell_mean,
                e_shell_max,
                last_state,
                d_mean,
                d_std,
                count_frac,
                count_frac * d_mean,
            ], dim=-1)
            tok = self.shell_mlps[i](shell_input)
            shell_tokens.append(tok)
            shell_residuals.append(self.shell_heads[i](tok))

        shell_tokens = torch.stack(shell_tokens, dim=1)
        fused_flat = self.shell_fuse(shell_tokens.reshape(bs, -1))
        shell_tokens = fused_flat.reshape(bs, 3, -1)
        self._last_shell_tokens = shell_tokens

        shell_residuals = torch.stack(shell_residuals, dim=1).squeeze(-1)
        disagreement = shell_residuals.std(dim=1, unbiased=False, keepdim=True)
        state_energy = last_state.abs().mean(dim=-1, keepdim=True)
        long_frac = count_fracs[-1]
        route_feat = torch.cat([disagreement, state_energy, long_frac], dim=-1)
        route_feat = (route_feat - route_feat.mean(dim=0, keepdim=True)) / (route_feat.std(dim=0, keepdim=True) + 1e-6)
        temp = self.route_temp.abs() + 1e-3
        weights = torch.softmax(self.router(route_feat) / temp, dim=-1)
        residual = (weights * shell_residuals).sum(dim=-1, keepdim=True)
        return main_pred + residual


class MultiAggV5Max(MultiAggV5):
    """Max-dominant variant of MultiAggV5 for testing whether extreme-value pooling helps."""

    def forward(self, data):
        z = data.z
        ei, edge_attr, batch = data.edge_index, data.edge_attr, data.batch
        site_feat = data.site_feat
        src, dst = ei[0], ei[1]
        bs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        batch_edge = batch[src]

        h = self.node_embed(z, site_feat)
        rbf = self.bessel(edge_attr)
        bcv = self.bcv(z[src], z[dst], edge_attr)
        d = edge_attr.squeeze(-1) if edge_attr.dim() > 1 else edge_attr
        en_vals = self.bcv.en[z.long()]
        en_s, en_d = en_vals[src], en_vals[dst]
        cov_s = self.bcv.cov_r[z.long()][src]
        cov_d = self.bcv.cov_r[z.long()][dst]
        r_sum = cov_s + cov_d + 1e-4
        ionicity = (en_s - en_d).abs() / 4.0
        bond_strain = ((d - r_sum) / r_sum).clamp(-3.0, 3.0)
        stiff_proxy = (en_s * en_d / (d * d + 1e-6)).clamp(max=5.0)
        physics_bypass = torch.stack([ionicity, bond_strain, stiff_proxy], dim=-1)
        e = self.edge_embed(rbf, bcv, physics_bypass)
        phys_edge = self.phys_condense(torch.cat([rbf, bcv, physics_bypass], dim=-1))

        max_h = _scatter(h, batch, bs, 'max')
        state = self.comp_state_proj(max_h)

        list_n, list_e, list_s = [h], [e], [state]
        for i, block in enumerate(self.blocks):
            if i > 0:
                h_in = self.node_transitions[i - 1](torch.cat(list_n, dim=-1))
                e_in = self.edge_transitions[i - 1](torch.cat(list_e, dim=-1))
                s_in = self.state_transitions[i - 1](torch.cat(list_s, dim=-1))
            else:
                h_in, e_in, s_in = h, e, state
            h_out, e_out, s_out = block(h_in, e_in, s_in, ei, batch,
                                        batch_edge, bs, phys_edge)
            list_n.append(h_out)
            list_e.append(e_out)
            list_s.append(s_out)

        n_final = torch.cat(list_n, dim=-1)
        e_final = torch.cat(list_e, dim=-1)
        s_final = torch.cat(list_s, dim=-1)
        n_max = _scatter(n_final, batch, bs, 'max')
        e_max = _scatter(e_final, batch_edge, bs, 'max')
        graph_feat = torch.cat([n_max, n_max, e_max, e_max, s_final], dim=-1)
        main_pred = self.output_mlp(graph_feat)

        last_node = _scatter(list_n[-1], batch, bs, 'max')
        last_edge = list_e[-1]
        last_state = list_s[-1]

        short_thr = CUTOFF * self.shell_splits[0]
        mid_thr = CUTOFF * self.shell_splits[1]
        shell_masks = [
            d <= short_thr,
            (d > short_thr) & (d <= mid_thr),
            d > mid_thr,
        ]

        shell_tokens = []
        shell_residuals = []
        count_fracs = []
        total_edges = scatter_sum(torch.ones_like(d).unsqueeze(-1), batch_edge, dim_size=bs).clamp(min=1.0)
        for i, mask in enumerate(shell_masks):
            e_shell_max = self._masked_max(last_edge, batch_edge, mask, bs)
            d_mean, d_std, raw_count = self._masked_scalar_stats(d, batch_edge, mask, bs)
            count_frac = raw_count / total_edges
            count_fracs.append(count_frac)
            shell_input = torch.cat([
                last_node,
                e_shell_max,
                e_shell_max,
                last_state,
                d_mean,
                d_std,
                count_frac,
                count_frac * d_mean,
            ], dim=-1)
            tok = self.shell_mlps[i](shell_input)
            shell_tokens.append(tok)
            shell_residuals.append(self.shell_heads[i](tok))

        shell_tokens = torch.stack(shell_tokens, dim=1)
        fused_flat = self.shell_fuse(shell_tokens.reshape(bs, -1))
        shell_tokens = fused_flat.reshape(bs, 3, -1)
        self._last_shell_tokens = shell_tokens

        shell_residuals = torch.stack(shell_residuals, dim=1).squeeze(-1)
        disagreement = shell_residuals.std(dim=1, unbiased=False, keepdim=True)
        state_energy = last_state.abs().max(dim=-1, keepdim=True).values
        long_frac = count_fracs[-1]
        route_feat = torch.cat([disagreement, state_energy, long_frac], dim=-1)
        route_feat = (route_feat - route_feat.mean(dim=0, keepdim=True)) / (route_feat.std(dim=0, keepdim=True) + 1e-6)
        temp = self.route_temp.abs() + 1e-3
        weights = torch.softmax(self.router(route_feat) / temp, dim=-1)
        residual = (weights * shell_residuals).sum(dim=-1, keepdim=True)
        return main_pred + residual


class MultiAggV6(nn.Module):
    """Shared MultiAggV2 trunk + stable/extreme dual heads + shell residual routing."""

    N_DIM = 128
    E_DIM = 128
    S_DIM = 64
    PHYS_DIM = 32

    def __init__(self, depth=12, shell_splits=(0.4, 0.75)):
        super().__init__()
        ND, ED, SD, PD = self.N_DIM, self.E_DIM, self.S_DIM, self.PHYS_DIM
        self.depth = depth
        self.shell_splits = shell_splits
        self.diversity_weight = 7.5e-4

        self.node_embed = TriSourceNodeEmbed(SITE_FEAT_DIM, output_dim=ND)
        self.bessel = BesselBasis(num_radial=NUM_RADIAL, cutoff=CUTOFF,
                                  envelope_exponent=5, trainable=True)
        self.bcv = BondCharacterVector(output_dim=BCV_DIM)
        self.edge_embed = BCVConcatEdge(rbf_dim=NUM_RADIAL, bcv_dim=BCV_DIM,
                                         edge_dim=ED)
        self.comp_state_proj = nn.Sequential(
            nn.Linear(ND, SD), nn.SiLU(), nn.Linear(SD, SD))
        self.phys_condense = nn.Sequential(
            nn.Linear(NUM_RADIAL + BCV_DIM + 3, PD), nn.SiLU())

        self.blocks = nn.ModuleList([
            MultiAggV2Conv(ND, ED, SD, PD) for _ in range(depth)])
        self.node_transitions = nn.ModuleList()
        self.edge_transitions = nn.ModuleList()
        self.state_transitions = nn.ModuleList()
        for i in range(1, depth):
            self.node_transitions.append(nn.Sequential(
                nn.Linear(ND * (i + 1), ND), nn.SiLU()))
            self.edge_transitions.append(nn.Sequential(
                nn.Linear(ED * (i + 1), ED), nn.SiLU()))
            self.state_transitions.append(nn.Sequential(
                nn.Linear(SD * (i + 1), SD), nn.SiLU()))

        final_n = ND * (depth + 1)
        final_e = ED * (depth + 1)
        final_s = SD * (depth + 1)
        readout_dim = (final_n + final_e) * 2 + final_s
        self.pool = MeanPooling()
        self.readout_norm = GraphChannelNorm(readout_dim)

        self.stable_proj = nn.Sequential(
            nn.Linear(readout_dim, 192), nn.SiLU(),
            nn.Linear(192, 96), nn.SiLU())
        self.extreme_proj = nn.Sequential(
            nn.Linear(readout_dim, 192), nn.SiLU(),
            nn.Linear(192, 96), nn.SiLU())
        self.stable_out = nn.Linear(96, 1)
        self.extreme_out = nn.Linear(96, 1)

        shell_in = ND * 2 + ED * 2 + SD + 4
        self.shell_mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(shell_in, 160), nn.SiLU(),
                nn.Linear(160, 96), nn.SiLU())
            for _ in range(3)
        ])
        self.shell_heads = nn.ModuleList([
            nn.Sequential(nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 1))
            for _ in range(3)
        ])
        self.shell_fuse = ShellSEBlock(96 * 3, reduction=12)
        self.head_router = nn.Sequential(
            nn.Linear(5, 48), nn.SiLU(),
            nn.Linear(48, 2)
        )
        self.shell_router = nn.Sequential(
            nn.Linear(5, 48), nn.SiLU(),
            nn.Linear(48, 3)
        )
        self.residual_scale = nn.Sequential(
            nn.Linear(5, 32), nn.SiLU(),
            nn.Linear(32, 1)
        )
        self.route_temp = nn.Parameter(torch.tensor(1.0))
        self._last_shell_tokens = None
        self._last_head_feats = None

    def _masked_mean(self, src, batch, mask, dim_size):
        w = mask.float().unsqueeze(-1)
        numer = scatter_sum(src * w, batch, dim_size=dim_size)
        denom = scatter_sum(w, batch, dim_size=dim_size).clamp(min=1.0)
        return numer / denom

    def _masked_max(self, src, batch, mask, dim_size):
        masked = src.masked_fill(~mask.unsqueeze(-1), float('-inf'))
        out = _scatter(masked, batch, dim_size, 'max')
        valid = scatter_sum(mask.float().unsqueeze(-1), batch, dim_size=dim_size) > 0
        return torch.where(valid, out, torch.zeros_like(out))

    def _masked_scalar_stats(self, values, batch, mask, dim_size):
        v = values.unsqueeze(-1)
        mean = self._masked_mean(v, batch, mask, dim_size)
        mean2 = self._masked_mean(v * v, batch, mask, dim_size)
        std = (mean2 - mean * mean).clamp(min=0.0).sqrt()
        frac = scatter_sum(mask.float().unsqueeze(-1), batch, dim_size=dim_size)
        denom = frac.sum(dim=0, keepdim=True).clamp(min=1.0)
        frac = frac / denom
        return mean, std, frac

    def diversity_loss(self, batch=None):
        losses = []
        if self._last_shell_tokens is not None:
            toks = self._last_shell_tokens
            toks = toks / (toks.norm(dim=-1, keepdim=True) + 1e-6)
            sim = torch.matmul(toks, toks.transpose(1, 2))
            eye = torch.eye(sim.size(1), device=sim.device, dtype=torch.bool).unsqueeze(0)
            losses.append(sim.masked_select(~eye).mean())
        if self._last_head_feats is not None:
            feats = self._last_head_feats
            feats = feats / (feats.norm(dim=-1, keepdim=True) + 1e-6)
            sim = (feats[:, 0] * feats[:, 1]).sum(dim=-1).mean()
            losses.append(sim)
        if not losses:
            return torch.tensor(0.0, device=self.route_temp.device)
        return sum(losses) / len(losses)

    def forward(self, data):
        z = data.z
        ei, edge_attr, batch = data.edge_index, data.edge_attr, data.batch
        site_feat = data.site_feat
        src, dst = ei[0], ei[1]
        bs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        batch_edge = batch[src]

        h = self.node_embed(z, site_feat)
        rbf = self.bessel(edge_attr)
        bcv = self.bcv(z[src], z[dst], edge_attr)
        d = edge_attr.squeeze(-1) if edge_attr.dim() > 1 else edge_attr
        en_vals = self.bcv.en[z.long()]
        en_s, en_d = en_vals[src], en_vals[dst]
        cov_s = self.bcv.cov_r[z.long()][src]
        cov_d = self.bcv.cov_r[z.long()][dst]
        r_sum = cov_s + cov_d + 1e-4
        ionicity = (en_s - en_d).abs() / 4.0
        bond_strain = ((d - r_sum) / r_sum).clamp(-3.0, 3.0)
        stiff_proxy = (en_s * en_d / (d * d + 1e-6)).clamp(max=5.0)
        physics_bypass = torch.stack([ionicity, bond_strain, stiff_proxy], dim=-1)
        e = self.edge_embed(rbf, bcv, physics_bypass)
        phys_edge = self.phys_condense(torch.cat([rbf, bcv, physics_bypass], dim=-1))

        mean_h = scatter_mean(h, batch, dim_size=bs)
        state = self.comp_state_proj(mean_h)

        list_n, list_e, list_s = [h], [e], [state]
        for i, block in enumerate(self.blocks):
            if i > 0:
                h_in = self.node_transitions[i - 1](torch.cat(list_n, dim=-1))
                e_in = self.edge_transitions[i - 1](torch.cat(list_e, dim=-1))
                s_in = self.state_transitions[i - 1](torch.cat(list_s, dim=-1))
            else:
                h_in, e_in, s_in = h, e, state
            h_out, e_out, s_out = block(h_in, e_in, s_in, ei, batch,
                                        batch_edge, bs, phys_edge)
            list_n.append(h_out)
            list_e.append(e_out)
            list_s.append(s_out)

        n_final = torch.cat(list_n, dim=-1)
        e_final = torch.cat(list_e, dim=-1)
        s_final = torch.cat(list_s, dim=-1)
        n_mean = self.pool(n_final, batch, bs)
        n_max = _scatter(n_final, batch, bs, 'max')
        e_mean = self.pool(e_final, batch_edge, bs)
        e_max = _scatter(e_final, batch_edge, bs, 'max')

        stable_feat = torch.cat([
            n_mean,
            0.5 * (n_mean + n_max),
            e_mean,
            0.5 * (e_mean + e_max),
            s_final,
        ], dim=-1)
        extreme_feat = torch.cat([
            n_max,
            n_max - n_mean,
            e_max,
            e_max - e_mean,
            s_final,
        ], dim=-1)
        stable_feat = self.readout_norm(stable_feat)
        extreme_feat = self.readout_norm(extreme_feat)
        stable_hidden = self.stable_proj(stable_feat)
        extreme_hidden = self.extreme_proj(extreme_feat)
        stable_pred = self.stable_out(stable_hidden)
        extreme_pred = self.extreme_out(extreme_hidden)
        self._last_head_feats = torch.stack([stable_hidden, extreme_hidden], dim=1)

        last_node_mean = scatter_mean(list_n[-1], batch, dim_size=bs)
        last_node_max = _scatter(list_n[-1], batch, bs, 'max')
        last_edge = list_e[-1]
        last_state = list_s[-1]

        short_thr = CUTOFF * self.shell_splits[0]
        mid_thr = CUTOFF * self.shell_splits[1]
        shell_masks = [
            d <= short_thr,
            (d > short_thr) & (d <= mid_thr),
            d > mid_thr,
        ]

        shell_tokens = []
        shell_residuals = []
        count_fracs = []
        total_edges = scatter_sum(torch.ones_like(d).unsqueeze(-1), batch_edge, dim_size=bs).clamp(min=1.0)
        for i, mask in enumerate(shell_masks):
            e_shell_mean = self._masked_mean(last_edge, batch_edge, mask, bs)
            e_shell_max = self._masked_max(last_edge, batch_edge, mask, bs)
            d_mean, _, raw_count = self._masked_scalar_stats(d, batch_edge, mask, bs)
            ion_mean = self._masked_mean(ionicity.unsqueeze(-1), batch_edge, mask, bs)
            _, strain_std, _ = self._masked_scalar_stats(bond_strain, batch_edge, mask, bs)
            count_frac = raw_count / total_edges
            count_fracs.append(count_frac)
            shell_input = torch.cat([
                last_node_mean,
                last_node_max,
                e_shell_mean,
                e_shell_max,
                last_state,
                d_mean,
                ion_mean,
                strain_std,
                count_frac,
            ], dim=-1)
            tok = self.shell_mlps[i](shell_input)
            shell_tokens.append(tok)
            shell_residuals.append(self.shell_heads[i](tok))

        shell_tokens = torch.stack(shell_tokens, dim=1)
        fused_flat = self.shell_fuse(shell_tokens.reshape(bs, -1))
        shell_tokens = fused_flat.reshape(bs, 3, -1)
        self._last_shell_tokens = shell_tokens
        shell_residuals = torch.stack(shell_residuals, dim=1).squeeze(-1)

        ion_global = scatter_mean(ionicity.unsqueeze(-1), batch_edge, dim_size=bs)
        strain_global = ((scatter_mean((bond_strain ** 2).unsqueeze(-1), batch_edge, dim_size=bs) -
                          scatter_mean(bond_strain.unsqueeze(-1), batch_edge, dim_size=bs) ** 2).clamp(min=0.0).sqrt())
        long_frac = count_fracs[-1]
        shell_disagreement = shell_residuals.std(dim=1, unbiased=False, keepdim=True)
        state_energy = last_state.abs().mean(dim=-1, keepdim=True)
        route_feat = torch.cat([
            shell_disagreement,
            long_frac,
            ion_global,
            strain_global,
            state_energy,
        ], dim=-1)
        route_feat = (route_feat - route_feat.mean(dim=0, keepdim=True)) / (route_feat.std(dim=0, keepdim=True) + 1e-6)

        temp = self.route_temp.abs() + 1e-3
        head_mix = torch.softmax(self.head_router(route_feat) / temp, dim=-1)
        shell_mix = torch.softmax(self.shell_router(route_feat) / temp, dim=-1)
        residual_scale = torch.sigmoid(self.residual_scale(route_feat))
        shell_residual = (shell_mix * shell_residuals).sum(dim=-1, keepdim=True)
        main_pred = head_mix[:, 0:1] * stable_pred + head_mix[:, 1:2] * extreme_pred
        return main_pred + residual_scale * shell_residual


class MultiAggV7(nn.Module):
    """Shared trunk with multi-route lightweight experts.

    Experts:
      - stable expert: mean-balanced graph readout
      - extreme expert: max-dominant graph readout
      - shell expert: short/mid/long shell residuals
      - prototype expert: chemistry-prototype residual

    Routers:
      - regime router: stable vs extreme
      - shell router: among shell residual experts
      - residual router: shell vs prototype residual scaling
    """

    N_DIM = 128
    E_DIM = 128
    S_DIM = 64
    PHYS_DIM = 32

    def __init__(self, depth=12, shell_splits=(0.4, 0.75), num_prototypes=8):
        super().__init__()
        ND, ED, SD, PD = self.N_DIM, self.E_DIM, self.S_DIM, self.PHYS_DIM
        self.depth = depth
        self.shell_splits = shell_splits
        self.diversity_weight = 1.0e-3

        self.node_embed = TriSourceNodeEmbed(SITE_FEAT_DIM, output_dim=ND)
        self.bessel = BesselBasis(num_radial=NUM_RADIAL, cutoff=CUTOFF,
                                  envelope_exponent=5, trainable=True)
        self.bcv = BondCharacterVector(output_dim=BCV_DIM)
        self.edge_embed = BCVConcatEdge(rbf_dim=NUM_RADIAL, bcv_dim=BCV_DIM,
                                         edge_dim=ED)
        self.comp_state_proj = nn.Sequential(
            nn.Linear(ND, SD), nn.SiLU(), nn.Linear(SD, SD))
        self.phys_condense = nn.Sequential(
            nn.Linear(NUM_RADIAL + BCV_DIM + 3, PD), nn.SiLU())

        self.blocks = nn.ModuleList([
            MultiAggV2Conv(ND, ED, SD, PD) for _ in range(depth)])
        self.node_transitions = nn.ModuleList()
        self.edge_transitions = nn.ModuleList()
        self.state_transitions = nn.ModuleList()
        for i in range(1, depth):
            self.node_transitions.append(nn.Sequential(
                nn.Linear(ND * (i + 1), ND), nn.SiLU()))
            self.edge_transitions.append(nn.Sequential(
                nn.Linear(ED * (i + 1), ED), nn.SiLU()))
            self.state_transitions.append(nn.Sequential(
                nn.Linear(SD * (i + 1), SD), nn.SiLU()))

        final_n = ND * (depth + 1)
        final_e = ED * (depth + 1)
        final_s = SD * (depth + 1)
        readout_dim = (final_n + final_e) * 2 + final_s
        self.pool = MeanPooling()
        self.readout_norm = GraphChannelNorm(readout_dim)

        self.stable_proj = nn.Sequential(
            nn.Linear(readout_dim, 192), nn.SiLU(),
            nn.Linear(192, 96), nn.SiLU())
        self.extreme_proj = nn.Sequential(
            nn.Linear(readout_dim, 192), nn.SiLU(),
            nn.Linear(192, 96), nn.SiLU())
        self.stable_out = nn.Linear(96, 1)
        self.extreme_out = nn.Linear(96, 1)

        shell_in = ND * 2 + ED * 2 + SD + 4
        self.shell_mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(shell_in, 160), nn.SiLU(),
                nn.Linear(160, 96), nn.SiLU())
            for _ in range(3)
        ])
        self.shell_heads = nn.ModuleList([
            nn.Sequential(nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 1))
            for _ in range(3)
        ])
        self.shell_fuse = ShellSEBlock(96 * 3, reduction=12)

        proto_in = ND * 2 + ED + SD + 5
        self.prototype_adapter = PrototypeResidualAdapter(
            proto_in, hidden_dim=128, num_prototypes=num_prototypes, proto_dim=64)

        self.regime_router = nn.Sequential(
            nn.Linear(6, 64), nn.SiLU(),
            nn.Linear(64, 2)
        )
        self.shell_router = nn.Sequential(
            nn.Linear(6, 64), nn.SiLU(),
            nn.Linear(64, 3)
        )
        self.residual_router = nn.Sequential(
            nn.Linear(6, 64), nn.SiLU(),
            nn.Linear(64, 2)
        )
        self.route_temp = nn.Parameter(torch.tensor(1.0))
        self._last_shell_tokens = None
        self._last_head_feats = None

    def _masked_mean(self, src, batch, mask, dim_size):
        w = mask.float().unsqueeze(-1)
        numer = scatter_sum(src * w, batch, dim_size=dim_size)
        denom = scatter_sum(w, batch, dim_size=dim_size).clamp(min=1.0)
        return numer / denom

    def _masked_max(self, src, batch, mask, dim_size):
        masked = src.masked_fill(~mask.unsqueeze(-1), float('-inf'))
        out = _scatter(masked, batch, dim_size, 'max')
        valid = scatter_sum(mask.float().unsqueeze(-1), batch, dim_size=dim_size) > 0
        return torch.where(valid, out, torch.zeros_like(out))

    def _masked_scalar_stats(self, values, batch, mask, dim_size):
        v = values.unsqueeze(-1)
        mean = self._masked_mean(v, batch, mask, dim_size)
        mean2 = self._masked_mean(v * v, batch, mask, dim_size)
        std = (mean2 - mean * mean).clamp(min=0.0).sqrt()
        frac = scatter_sum(mask.float().unsqueeze(-1), batch, dim_size=dim_size)
        denom = frac.sum(dim=0, keepdim=True).clamp(min=1.0)
        frac = frac / denom
        return mean, std, frac

    def diversity_loss(self, batch=None):
        losses = []
        if self._last_shell_tokens is not None:
            toks = self._last_shell_tokens
            toks = toks / (toks.norm(dim=-1, keepdim=True) + 1e-6)
            sim = torch.matmul(toks, toks.transpose(1, 2))
            eye = torch.eye(sim.size(1), device=sim.device, dtype=torch.bool).unsqueeze(0)
            losses.append(sim.masked_select(~eye).mean())
        if self._last_head_feats is not None:
            feats = self._last_head_feats
            feats = feats / (feats.norm(dim=-1, keepdim=True) + 1e-6)
            losses.append((feats[:, 0] * feats[:, 1]).sum(dim=-1).mean())
        losses.append(self.prototype_adapter.regularization())
        return sum(losses) / len(losses)

    def forward(self, data):
        z = data.z
        ei, edge_attr, batch = data.edge_index, data.edge_attr, data.batch
        site_feat = data.site_feat
        src, dst = ei[0], ei[1]
        bs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        batch_edge = batch[src]

        h = self.node_embed(z, site_feat)
        rbf = self.bessel(edge_attr)
        bcv = self.bcv(z[src], z[dst], edge_attr)
        d = edge_attr.squeeze(-1) if edge_attr.dim() > 1 else edge_attr
        en_vals = self.bcv.en[z.long()]
        en_s, en_d = en_vals[src], en_vals[dst]
        cov_s = self.bcv.cov_r[z.long()][src]
        cov_d = self.bcv.cov_r[z.long()][dst]
        r_sum = cov_s + cov_d + 1e-4
        ionicity = (en_s - en_d).abs() / 4.0
        bond_strain = ((d - r_sum) / r_sum).clamp(-3.0, 3.0)
        stiff_proxy = (en_s * en_d / (d * d + 1e-6)).clamp(max=5.0)
        physics_bypass = torch.stack([ionicity, bond_strain, stiff_proxy], dim=-1)
        e = self.edge_embed(rbf, bcv, physics_bypass)
        phys_edge = self.phys_condense(torch.cat([rbf, bcv, physics_bypass], dim=-1))

        mean_h = scatter_mean(h, batch, dim_size=bs)
        state = self.comp_state_proj(mean_h)

        list_n, list_e, list_s = [h], [e], [state]
        for i, block in enumerate(self.blocks):
            if i > 0:
                h_in = self.node_transitions[i - 1](torch.cat(list_n, dim=-1))
                e_in = self.edge_transitions[i - 1](torch.cat(list_e, dim=-1))
                s_in = self.state_transitions[i - 1](torch.cat(list_s, dim=-1))
            else:
                h_in, e_in, s_in = h, e, state
            h_out, e_out, s_out = block(h_in, e_in, s_in, ei, batch,
                                        batch_edge, bs, phys_edge)
            list_n.append(h_out)
            list_e.append(e_out)
            list_s.append(s_out)

        n_final = torch.cat(list_n, dim=-1)
        e_final = torch.cat(list_e, dim=-1)
        s_final = torch.cat(list_s, dim=-1)
        n_mean = self.pool(n_final, batch, bs)
        n_max = _scatter(n_final, batch, bs, 'max')
        e_mean = self.pool(e_final, batch_edge, bs)
        e_max = _scatter(e_final, batch_edge, bs, 'max')

        stable_feat = torch.cat([
            n_mean,
            0.5 * (n_mean + n_max),
            e_mean,
            0.5 * (e_mean + e_max),
            s_final,
        ], dim=-1)
        extreme_feat = torch.cat([
            n_max,
            n_max - n_mean,
            e_max,
            e_max - e_mean,
            s_final,
        ], dim=-1)
        stable_hidden = self.stable_proj(self.readout_norm(stable_feat))
        extreme_hidden = self.extreme_proj(self.readout_norm(extreme_feat))
        stable_pred = self.stable_out(stable_hidden)
        extreme_pred = self.extreme_out(extreme_hidden)
        self._last_head_feats = torch.stack([stable_hidden, extreme_hidden], dim=1)

        last_node_mean = scatter_mean(list_n[-1], batch, dim_size=bs)
        last_node_max = _scatter(list_n[-1], batch, bs, 'max')
        last_edge = list_e[-1]
        last_state = list_s[-1]

        short_thr = CUTOFF * self.shell_splits[0]
        mid_thr = CUTOFF * self.shell_splits[1]
        shell_masks = [
            d <= short_thr,
            (d > short_thr) & (d <= mid_thr),
            d > mid_thr,
        ]

        shell_tokens = []
        shell_residuals = []
        count_fracs = []
        total_edges = scatter_sum(torch.ones_like(d).unsqueeze(-1), batch_edge, dim_size=bs).clamp(min=1.0)
        for i, mask in enumerate(shell_masks):
            e_shell_mean = self._masked_mean(last_edge, batch_edge, mask, bs)
            e_shell_max = self._masked_max(last_edge, batch_edge, mask, bs)
            d_mean, _, raw_count = self._masked_scalar_stats(d, batch_edge, mask, bs)
            ion_mean = self._masked_mean(ionicity.unsqueeze(-1), batch_edge, mask, bs)
            _, strain_std, _ = self._masked_scalar_stats(bond_strain, batch_edge, mask, bs)
            count_frac = raw_count / total_edges
            count_fracs.append(count_frac)
            shell_input = torch.cat([
                last_node_mean,
                last_node_max,
                e_shell_mean,
                e_shell_max,
                last_state,
                d_mean,
                ion_mean,
                strain_std,
                count_frac,
            ], dim=-1)
            tok = self.shell_mlps[i](shell_input)
            shell_tokens.append(tok)
            shell_residuals.append(self.shell_heads[i](tok))
        shell_tokens = torch.stack(shell_tokens, dim=1)
        fused_flat = self.shell_fuse(shell_tokens.reshape(bs, -1))
        shell_tokens = fused_flat.reshape(bs, 3, -1)
        self._last_shell_tokens = shell_tokens
        shell_residuals = torch.stack(shell_residuals, dim=1).squeeze(-1)

        ion_global = scatter_mean(ionicity.unsqueeze(-1), batch_edge, dim_size=bs)
        strain_mean = scatter_mean(bond_strain.unsqueeze(-1), batch_edge, dim_size=bs)
        strain_global = ((scatter_mean((bond_strain ** 2).unsqueeze(-1), batch_edge, dim_size=bs) -
                          strain_mean ** 2).clamp(min=0.0).sqrt())
        long_frac = count_fracs[-1]
        shell_disagreement = shell_residuals.std(dim=1, unbiased=False, keepdim=True)
        head_disagreement = (extreme_pred - stable_pred).abs()
        state_energy = last_state.abs().mean(dim=-1, keepdim=True)
        route_feat = torch.cat([
            shell_disagreement,
            long_frac,
            ion_global,
            strain_global,
            state_energy,
            head_disagreement,
        ], dim=-1)
        route_feat = (route_feat - route_feat.mean(dim=0, keepdim=True)) / (route_feat.std(dim=0, keepdim=True) + 1e-6)
        temp = self.route_temp.abs() + 1e-3

        regime_mix = torch.softmax(self.regime_router(route_feat) / temp, dim=-1)
        shell_mix = torch.softmax(self.shell_router(route_feat) / temp, dim=-1)
        residual_mix = torch.softmax(self.residual_router(route_feat) / temp, dim=-1)

        shell_residual = (shell_mix * shell_residuals).sum(dim=-1, keepdim=True)
        proto_feat = torch.cat([
            last_node_mean,
            last_node_max,
            scatter_mean(last_edge, batch_edge, dim_size=bs),
            last_state,
            ion_global,
            strain_global,
            long_frac,
            shell_disagreement,
            head_disagreement,
        ], dim=-1)
        proto_residual = self.prototype_adapter(proto_feat)
        main_pred = regime_mix[:, 0:1] * stable_pred + regime_mix[:, 1:2] * extreme_pred
        residual = residual_mix[:, 0:1] * shell_residual + residual_mix[:, 1:2] * proto_residual
        return main_pred + residual


class PortfolioArbiter(MultiAggV7):
    """Single-pass shared encoder + portfolio arbitration over specialist experts.

    This keeps the useful components relatively independent:
      1. stable expert
      2. extreme expert
      3. shell-residual expert
      4. prototype-residual expert
    and lets a separate arbiter combine them using compact suitability signals.
    """

    def __init__(self, depth=12, shell_splits=(0.4, 0.75), num_prototypes=8):
        super().__init__(depth=depth, shell_splits=shell_splits, num_prototypes=num_prototypes)
        self.arbiter = nn.Sequential(
            nn.Linear(10, 64), nn.SiLU(),
            nn.Linear(64, 4)
        )
        self.arbiter_temp = nn.Parameter(torch.tensor(1.0))

    def forward(self, data):
        z = data.z
        ei, edge_attr, batch = data.edge_index, data.edge_attr, data.batch
        site_feat = data.site_feat
        src, dst = ei[0], ei[1]
        bs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        batch_edge = batch[src]

        h = self.node_embed(z, site_feat)
        rbf = self.bessel(edge_attr)
        bcv = self.bcv(z[src], z[dst], edge_attr)
        d = edge_attr.squeeze(-1) if edge_attr.dim() > 1 else edge_attr
        en_vals = self.bcv.en[z.long()]
        en_s, en_d = en_vals[src], en_vals[dst]
        cov_s = self.bcv.cov_r[z.long()][src]
        cov_d = self.bcv.cov_r[z.long()][dst]
        r_sum = cov_s + cov_d + 1e-4
        ionicity = (en_s - en_d).abs() / 4.0
        bond_strain = ((d - r_sum) / r_sum).clamp(-3.0, 3.0)
        stiff_proxy = (en_s * en_d / (d * d + 1e-6)).clamp(max=5.0)
        physics_bypass = torch.stack([ionicity, bond_strain, stiff_proxy], dim=-1)
        e = self.edge_embed(rbf, bcv, physics_bypass)
        phys_edge = self.phys_condense(torch.cat([rbf, bcv, physics_bypass], dim=-1))

        mean_h = scatter_mean(h, batch, dim_size=bs)
        state = self.comp_state_proj(mean_h)

        list_n, list_e, list_s = [h], [e], [state]
        for i, block in enumerate(self.blocks):
            if i > 0:
                h_in = self.node_transitions[i - 1](torch.cat(list_n, dim=-1))
                e_in = self.edge_transitions[i - 1](torch.cat(list_e, dim=-1))
                s_in = self.state_transitions[i - 1](torch.cat(list_s, dim=-1))
            else:
                h_in, e_in, s_in = h, e, state
            h_out, e_out, s_out = block(h_in, e_in, s_in, ei, batch,
                                        batch_edge, bs, phys_edge)
            list_n.append(h_out)
            list_e.append(e_out)
            list_s.append(s_out)

        n_final = torch.cat(list_n, dim=-1)
        e_final = torch.cat(list_e, dim=-1)
        s_final = torch.cat(list_s, dim=-1)
        n_mean = self.pool(n_final, batch, bs)
        n_max = _scatter(n_final, batch, bs, 'max')
        e_mean = self.pool(e_final, batch_edge, bs)
        e_max = _scatter(e_final, batch_edge, bs, 'max')

        stable_feat = torch.cat([
            n_mean,
            0.5 * (n_mean + n_max),
            e_mean,
            0.5 * (e_mean + e_max),
            s_final,
        ], dim=-1)
        extreme_feat = torch.cat([
            n_max,
            n_max - n_mean,
            e_max,
            e_max - e_mean,
            s_final,
        ], dim=-1)
        stable_hidden = self.stable_proj(self.readout_norm(stable_feat))
        extreme_hidden = self.extreme_proj(self.readout_norm(extreme_feat))
        stable_pred = self.stable_out(stable_hidden)
        extreme_pred = self.extreme_out(extreme_hidden)
        self._last_head_feats = torch.stack([stable_hidden, extreme_hidden], dim=1)

        last_node_mean = scatter_mean(list_n[-1], batch, dim_size=bs)
        last_node_max = _scatter(list_n[-1], batch, bs, 'max')
        last_edge = list_e[-1]
        last_state = list_s[-1]

        short_thr = CUTOFF * self.shell_splits[0]
        mid_thr = CUTOFF * self.shell_splits[1]
        shell_masks = [
            d <= short_thr,
            (d > short_thr) & (d <= mid_thr),
            d > mid_thr,
        ]

        shell_tokens = []
        shell_residuals = []
        count_fracs = []
        total_edges = scatter_sum(torch.ones_like(d).unsqueeze(-1), batch_edge, dim_size=bs).clamp(min=1.0)
        for i, mask in enumerate(shell_masks):
            e_shell_mean = self._masked_mean(last_edge, batch_edge, mask, bs)
            e_shell_max = self._masked_max(last_edge, batch_edge, mask, bs)
            d_mean, _, raw_count = self._masked_scalar_stats(d, batch_edge, mask, bs)
            ion_mean = self._masked_mean(ionicity.unsqueeze(-1), batch_edge, mask, bs)
            _, strain_std, _ = self._masked_scalar_stats(bond_strain, batch_edge, mask, bs)
            count_frac = raw_count / total_edges
            count_fracs.append(count_frac)
            shell_input = torch.cat([
                last_node_mean,
                last_node_max,
                e_shell_mean,
                e_shell_max,
                last_state,
                d_mean,
                ion_mean,
                strain_std,
                count_frac,
            ], dim=-1)
            tok = self.shell_mlps[i](shell_input)
            shell_tokens.append(tok)
            shell_residuals.append(self.shell_heads[i](tok))
        shell_tokens = torch.stack(shell_tokens, dim=1)
        fused_flat = self.shell_fuse(shell_tokens.reshape(bs, -1))
        shell_tokens = fused_flat.reshape(bs, 3, -1)
        self._last_shell_tokens = shell_tokens
        shell_residuals = torch.stack(shell_residuals, dim=1).squeeze(-1)

        ion_global = scatter_mean(ionicity.unsqueeze(-1), batch_edge, dim_size=bs)
        strain_mean = scatter_mean(bond_strain.unsqueeze(-1), batch_edge, dim_size=bs)
        strain_global = ((scatter_mean((bond_strain ** 2).unsqueeze(-1), batch_edge, dim_size=bs) -
                          strain_mean ** 2).clamp(min=0.0).sqrt())
        long_frac = count_fracs[-1]
        shell_disagreement = shell_residuals.std(dim=1, unbiased=False, keepdim=True)
        head_disagreement = (extreme_pred - stable_pred).abs()
        state_energy = last_state.abs().mean(dim=-1, keepdim=True)

        shell_mix = torch.softmax(self.shell_router(torch.cat([
            shell_disagreement,
            long_frac,
            ion_global,
            strain_global,
            state_energy,
            head_disagreement,
        ], dim=-1)) / (self.route_temp.abs() + 1e-3), dim=-1)
        shell_residual = (shell_mix * shell_residuals).sum(dim=-1, keepdim=True)

        proto_feat = torch.cat([
            last_node_mean,
            last_node_max,
            scatter_mean(last_edge, batch_edge, dim_size=bs),
            last_state,
            ion_global,
            strain_global,
            long_frac,
            shell_disagreement,
            head_disagreement,
        ], dim=-1)
        proto_residual = self.prototype_adapter(proto_feat)

        base_pred = 0.5 * (stable_pred + extreme_pred)
        expert_preds = torch.cat([
            stable_pred,
            extreme_pred,
            base_pred + shell_residual,
            base_pred + proto_residual,
        ], dim=-1)

        expert_mean = expert_preds.mean(dim=-1, keepdim=True)
        expert_std = expert_preds.std(dim=-1, unbiased=False, keepdim=True)
        arbiter_feat = torch.cat([
            shell_disagreement,
            long_frac,
            ion_global,
            strain_global,
            state_energy,
            head_disagreement,
            expert_mean,
            expert_std,
            (expert_preds[:, 0:1] - expert_preds[:, 1:2]).abs(),
            (expert_preds[:, 2:3] - expert_preds[:, 3:4]).abs(),
        ], dim=-1)
        arbiter_feat = (arbiter_feat - arbiter_feat.mean(dim=0, keepdim=True)) / (
            arbiter_feat.std(dim=0, keepdim=True) + 1e-6)
        weights = torch.softmax(self.arbiter(arbiter_feat) / (self.arbiter_temp.abs() + 1e-3), dim=-1)
        return (weights * expert_preds).sum(dim=-1, keepdim=True)


class MultiAggV4(nn.Module):
    """MultiAggV4: MultiAggV2 trunk + prototype-routed residual adapters."""

    N_DIM = 128
    E_DIM = 128
    S_DIM = 64
    PHYS_DIM = 32

    def __init__(self, depth=12, num_prototypes=8):
        super().__init__()
        ND, ED, SD, PD = self.N_DIM, self.E_DIM, self.S_DIM, self.PHYS_DIM
        self.depth = depth
        self.diversity_weight = 1.0e-3

        self.node_embed = TriSourceNodeEmbed(SITE_FEAT_DIM, output_dim=ND)
        self.bessel = BesselBasis(num_radial=NUM_RADIAL, cutoff=CUTOFF,
                                  envelope_exponent=5, trainable=True)
        self.bcv = BondCharacterVector(output_dim=BCV_DIM)
        self.edge_embed = BCVConcatEdge(rbf_dim=NUM_RADIAL, bcv_dim=BCV_DIM,
                                         edge_dim=ED)
        self.comp_state_proj = nn.Sequential(
            nn.Linear(ND, SD), nn.SiLU(), nn.Linear(SD, SD))
        self.phys_condense = nn.Sequential(
            nn.Linear(NUM_RADIAL + BCV_DIM + 3, PD), nn.SiLU())

        self.blocks = nn.ModuleList([
            MultiAggV2Conv(ND, ED, SD, PD) for _ in range(depth)])
        self.node_transitions = nn.ModuleList()
        self.edge_transitions = nn.ModuleList()
        self.state_transitions = nn.ModuleList()
        for i in range(1, depth):
            self.node_transitions.append(nn.Sequential(
                nn.Linear(ND * (i + 1), ND), nn.SiLU()))
            self.edge_transitions.append(nn.Sequential(
                nn.Linear(ED * (i + 1), ED), nn.SiLU()))
            self.state_transitions.append(nn.Sequential(
                nn.Linear(SD * (i + 1), SD), nn.SiLU()))

        final_n = ND * (depth + 1)
        final_e = ED * (depth + 1)
        final_s = SD * (depth + 1)
        readout_dim = (final_n + final_e) * 2 + final_s
        self.pool = MeanPooling()
        self.output_mlp = OutputMLP(in_dim=readout_dim, hidden_dims=[256, 128], out_dim=1)

        adapter_in = ND + ED + SD + 6
        self.adapter = PrototypeResidualAdapter(adapter_in, hidden_dim=128,
                                                num_prototypes=num_prototypes,
                                                proto_dim=64)

    def diversity_loss(self, batch=None):
        return self.adapter.regularization()

    def forward(self, data):
        z, pos = data.z, data.pos
        ei, edge_attr, batch = data.edge_index, data.edge_attr, data.batch
        site_feat = data.site_feat
        src, dst = ei[0], ei[1]
        bs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        batch_edge = batch[ei[0]]

        h = self.node_embed(z, site_feat)
        rbf = self.bessel(edge_attr)
        bcv = self.bcv(z[src], z[dst], edge_attr)
        d = edge_attr.squeeze(-1) if edge_attr.dim() > 1 else edge_attr
        en_vals = self.bcv.en[z.long()]
        en_s, en_d = en_vals[src], en_vals[dst]
        cov_s = self.bcv.cov_r[z.long()][src]
        cov_d = self.bcv.cov_r[z.long()][dst]
        r_sum = cov_s + cov_d + 1e-4
        ionicity = (en_s - en_d).abs() / 4.0
        bond_strain = ((d - r_sum) / r_sum).clamp(-3.0, 3.0)
        stiff_proxy = (en_s * en_d / (d * d + 1e-6)).clamp(max=5.0)
        physics_bypass = torch.stack([ionicity, bond_strain, stiff_proxy], dim=-1)
        e = self.edge_embed(rbf, bcv, physics_bypass)
        phys_edge = self.phys_condense(torch.cat([rbf, bcv, physics_bypass], dim=-1))

        mean_h = scatter_mean(h, batch, dim_size=bs)
        state = self.comp_state_proj(mean_h)

        list_n, list_e, list_s = [h], [e], [state]
        for i, block in enumerate(self.blocks):
            if i > 0:
                h_in = self.node_transitions[i - 1](torch.cat(list_n, dim=-1))
                e_in = self.edge_transitions[i - 1](torch.cat(list_e, dim=-1))
                s_in = self.state_transitions[i - 1](torch.cat(list_s, dim=-1))
            else:
                h_in, e_in, s_in = h, e, state
            h_out, e_out, s_out = block(h_in, e_in, s_in, ei, batch, batch_edge, bs, phys_edge)
            list_n.append(h_out)
            list_e.append(e_out)
            list_s.append(s_out)

        n_final = torch.cat(list_n, dim=-1)
        e_final = torch.cat(list_e, dim=-1)
        s_final = torch.cat(list_s, dim=-1)
        n_mean = self.pool(n_final, batch, bs)
        n_max = _scatter(n_final, batch, bs, 'max')
        e_mean = self.pool(e_final, batch_edge, bs)
        e_max = _scatter(e_final, batch_edge, bs, 'max')
        graph_feat = torch.cat([n_mean, n_max, e_mean, e_max, s_final], dim=-1)
        main_pred = self.output_mlp(graph_feat)

        last_node = scatter_mean(list_n[-1], batch, dim_size=bs)
        last_edge = scatter_mean(list_e[-1], batch_edge, dim_size=bs)
        last_state = list_s[-1]
        stats = torch.cat([
            last_node[:, :2],
            last_edge[:, :2],
            last_state[:, :2],
        ], dim=-1)
        adapter_feat = torch.cat([last_node, last_edge, last_state, stats], dim=-1)
        delta = self.adapter(adapter_feat)
        return main_pred + delta


# ---------------------------------------------------------------------------
# Multi-Expert GNN: 6 diverse parallel experts with cross-attention
# ---------------------------------------------------------------------------

class LightConv(nn.Module):
    """Lightweight conv for one expert. Configurable aggregation.
    Expert operates on (expert_dim) node features but shared (edge_dim) edges."""
    def __init__(self, dim, edge_dim, state_dim, local_agg='sum'):
        super().__init__()
        self.local_agg = local_agg
        # Edge update: output stays edge_dim (shared)
        self.edge_mlp = nn.Sequential(
            nn.Linear(dim * 2 + edge_dim + state_dim, edge_dim), nn.SiLU())
        # Node update: expert aggregates edges then updates node
        self.node_mlp = nn.Sequential(
            nn.Linear(dim + edge_dim + state_dim, dim), nn.SiLU())
        # State update
        self.state_mlp = nn.Sequential(
            nn.Linear(edge_dim + dim + state_dim, state_dim), nn.SiLU())

    def forward(self, h, e, state, edge_index, batch, batch_edge, batch_size):
        src, dst = edge_index[0], edge_index[1]
        N = h.size(0)
        g_e = state[batch_edge]
        e_new = self.edge_mlp(torch.cat([h[dst], h[src], e, g_e], -1)) + e
        agg = _scatter(e_new, dst, N, self.local_agg)
        g_n = state[batch]
        h_new = self.node_mlp(torch.cat([h, agg, g_n], -1)) + h
        pe = _scatter(e_new, batch_edge, batch_size, 'mean')
        pn = _scatter(h_new, batch, batch_size, 'mean')
        s_new = self.state_mlp(torch.cat([pe, pn, state], -1)) + state
        return h_new, e_new, s_new


class CrossExpertAttention(nn.Module):
    """Multi-head attention across experts: each expert attends to all others."""
    def __init__(self, expert_dim, num_experts, num_heads=4):
        super().__init__()
        self.num_experts = num_experts
        self.num_heads = num_heads
        total_dim = expert_dim * num_experts
        self.qkv = nn.Linear(total_dim, total_dim * 3)
        self.out_proj = nn.Linear(total_dim, total_dim)
        self.norm = nn.LayerNorm(total_dim)
        self.scale = (expert_dim * num_experts // num_heads) ** -0.5

    def forward(self, expert_feats):
        """expert_feats: (N, num_experts * expert_dim)"""
        N, D = expert_feats.shape
        H = self.num_heads
        Dh = D // H

        qkv = self.qkv(expert_feats).reshape(N, 3, H, Dh).permute(1, 0, 2, 3)
        q, k, v = qkv[0], qkv[1], qkv[2]  # each (N, H, Dh)

        attn = (q @ k.transpose(-2, -1)) * self.scale  # (N, H, H)
        attn = torch.softmax(attn, dim=-1)
        out = (attn @ v).reshape(N, D)  # (N, D)
        return self.norm(expert_feats + self.out_proj(out))


class MultiExpertBlock(nn.Module):
    """One layer of Multi-Expert GNN: 6 parallel experts + cross-attention."""
    def __init__(self, expert_dim, edge_dim, state_dim, num_experts=6):
        super().__init__()
        self.num_experts = num_experts
        self.expert_dim = expert_dim

        # 6 diverse experts with different aggregations
        agg_types = ['sum', 'mean', 'max', 'sum', 'mean', 'max']
        self.experts = nn.ModuleList([
            LightConv(expert_dim, edge_dim, state_dim, local_agg=agg_types[i])
            for i in range(num_experts)
        ])

        # Cross-expert attention on node features
        self.cross_attn = CrossExpertAttention(expert_dim, num_experts, num_heads=6)

        # Edge fusion: project concatenated expert edges → shared edge dim
        self.edge_fuse = nn.Sequential(
            nn.Linear(edge_dim * num_experts, edge_dim), nn.SiLU())
        # State fusion
        self.state_fuse = nn.Sequential(
            nn.Linear(state_dim * num_experts, state_dim), nn.SiLU())

    def forward(self, h_experts, e_shared, state_shared, pos, edge_index,
                angle_index, batch, batch_edge, batch_size):
        """
        h_experts: (N, num_experts * expert_dim) — concatenated expert node features
        e_shared:  (M, edge_dim) — shared edge features
        state_shared: (B, state_dim) — shared global state
        """
        E = self.num_experts
        D = self.expert_dim

        # Split into per-expert features
        h_list = h_experts.split(D, dim=-1)  # list of (N, D)

        # Run each expert independently
        h_outs, e_outs, s_outs = [], [], []
        for i, expert in enumerate(self.experts):
            h_o, e_o, s_o = expert(h_list[i], e_shared, state_shared,
                                    edge_index, batch, batch_edge, batch_size)
            h_outs.append(h_o)
            e_outs.append(e_o)
            s_outs.append(s_o)

        # Concatenate expert outputs
        h_cat = torch.cat(h_outs, dim=-1)  # (N, E*D)

        # Cross-expert attention: experts communicate
        h_cat = self.cross_attn(h_cat)

        # Fuse edges and state
        e_cat = torch.cat(e_outs, dim=-1)
        e_fused = self.edge_fuse(e_cat)
        s_cat = torch.cat(s_outs, dim=-1)
        s_fused = self.state_fuse(s_cat)

        return h_cat, e_fused, s_fused


class MultiExpertGNN(nn.Module):
    """Multi-Expert GNN: 6 diverse experts with cross-attention fusion.

    Each expert sees the problem from a different angle (different aggregation).
    Cross-expert attention allows them to share information while maintaining diversity.
    Diversity loss prevents representation collapse.
    """
    def __init__(self, num_experts=6, expert_dim=32, edge_dim=64, state_dim=32,
                 depth=4, global_agg='max'):
        super().__init__()
        self.num_experts = num_experts
        self.expert_dim = expert_dim
        self.depth = depth
        self.global_agg = global_agg
        total_node_dim = expert_dim * num_experts  # 192

        # Shared embedding
        self.node_embed = TriSourceNodeEmbed(SITE_FEAT_DIM, output_dim=total_node_dim)
        self.bessel = BesselBasis(num_radial=NUM_RADIAL, cutoff=CUTOFF,
                                  envelope_exponent=5, trainable=True)
        self.bcv = BondCharacterVector(output_dim=BCV_DIM)
        self.edge_embed = BCVConcatEdge(rbf_dim=NUM_RADIAL, bcv_dim=BCV_DIM,
                                         edge_dim=edge_dim)

        # Composition-aware state
        self.comp_state_proj = nn.Sequential(
            nn.Linear(total_node_dim, state_dim), nn.SiLU(),
            nn.Linear(state_dim, state_dim))

        # Multi-expert blocks
        self.blocks = nn.ModuleList([
            MultiExpertBlock(expert_dim, edge_dim, state_dim, num_experts)
            for _ in range(depth)])

        # Dense connectivity transitions
        self.node_transitions = nn.ModuleList()
        self.edge_transitions = nn.ModuleList()
        self.state_transitions = nn.ModuleList()
        for i in range(1, depth):
            self.node_transitions.append(nn.Sequential(
                nn.Linear(total_node_dim * (i + 1), total_node_dim), nn.SiLU()))
            self.edge_transitions.append(nn.Sequential(
                nn.Linear(edge_dim * (i + 1), edge_dim), nn.SiLU()))
            self.state_transitions.append(nn.Sequential(
                nn.Linear(state_dim * (i + 1), state_dim), nn.SiLU()))

        # Readout: pool experts independently, then attention-weighted combination
        # Each expert pools (mean+max) → 2*expert_dim per expert → attention → output
        self.expert_readout_attn = nn.Sequential(
            nn.Linear(expert_dim * 2, 1))  # score per expert per graph

        # Dense concat: (depth+1) layers per channel, mean+max for nodes and edges
        n_dense = total_node_dim * (depth + 1)
        e_dense = edge_dim * (depth + 1)
        s_dense = state_dim * (depth + 1)
        final_dim = n_dense * 2 + e_dense * 2 + s_dense
        self.output_mlp = OutputMLP(in_dim=final_dim, hidden_dims=[256, 128], out_dim=1)

        # Diversity loss weight (regularization)
        self.diversity_weight = 0.01

    def _embed(self, data):
        z, pos = data.z, data.pos
        ei, edge_attr, batch = data.edge_index, data.edge_attr, data.batch
        site_feat = data.site_feat
        src, dst = ei[0], ei[1]
        bs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        batch_edge = batch[ei[0]]

        h = self.node_embed(z, site_feat)  # (N, total_node_dim=192)

        rbf = self.bessel(edge_attr)
        bcv = self.bcv(z[src], z[dst], edge_attr)
        d = edge_attr.squeeze(-1) if edge_attr.dim() > 1 else edge_attr
        en_vals = self.bcv.en[z.long()]
        en_s, en_d = en_vals[src], en_vals[dst]
        cov_s = self.bcv.cov_r[z.long()][src]
        cov_d = self.bcv.cov_r[z.long()][dst]
        r_sum = cov_s + cov_d + 1e-4
        ionicity = (en_s - en_d).abs() / 4.0
        bond_strain = ((d - r_sum) / r_sum).clamp(-3.0, 3.0)
        stiff_proxy = (en_s * en_d / (d * d + 1e-6)).clamp(max=5.0)
        physics_bypass = torch.stack([ionicity, bond_strain, stiff_proxy], dim=-1)
        e = self.edge_embed(rbf, bcv, physics_bypass)

        mean_h = scatter_mean(h, batch, dim_size=bs)
        state = self.comp_state_proj(mean_h)

        return h, e, state, pos, ei, None, batch, batch_edge, bs

    def forward(self, data):
        h, e, state, pos, ei, _, batch, batch_edge, bs = self._embed(data)

        # Dense message passing with multi-expert blocks
        list_h, list_e, list_s = [h], [e], [state]

        for i, block in enumerate(self.blocks):
            if i > 0:
                h_in = self.node_transitions[i-1](torch.cat(list_h, dim=-1))
                e_in = self.edge_transitions[i-1](torch.cat(list_e, dim=-1))
                s_in = self.state_transitions[i-1](torch.cat(list_s, dim=-1))
            else:
                h_in, e_in, s_in = h, e, state

            h_out, e_out, s_out = block(h_in, e_in, s_in, pos, ei, None,
                                         batch, batch_edge, bs)
            list_h.append(h_out)
            list_e.append(e_out)
            list_s.append(s_out)

        # Final node features: last layer's expert outputs
        h_final = list_h[-1]  # (N, num_experts * expert_dim)

        # Per-expert readout with attention weighting
        E, D = self.num_experts, self.expert_dim
        h_experts = h_final.split(D, dim=-1)  # list of 6 × (N, 32)

        # Pool each expert: mean + max
        expert_graphs = []
        for h_exp in h_experts:
            h_mean = _scatter(h_exp, batch, bs, 'mean')  # (B, D)
            h_max = _scatter(h_exp, batch, bs, 'max')    # (B, D)
            expert_graphs.append(torch.cat([h_mean, h_max], dim=-1))  # (B, 2D)

        # Attention scores per expert
        scores = torch.stack([self.expert_readout_attn(eg).squeeze(-1)
                              for eg in expert_graphs], dim=-1)  # (B, E)
        weights = torch.softmax(scores, dim=-1)  # (B, E)

        # Weighted combination of expert graph representations
        expert_stack = torch.stack(expert_graphs, dim=1)  # (B, E, 2D)
        h_graph = (weights.unsqueeze(-1) * expert_stack).sum(dim=1)  # (B, 2D)

        # Also concat full node mean+max and edge mean+max
        h_all = torch.cat(list_h, dim=-1)
        n_mean = _scatter(h_all, batch, bs, 'mean')
        n_max = _scatter(h_all, batch, bs, 'max')

        e_all = torch.cat(list_e, dim=-1)
        e_mean = _scatter(e_all, batch_edge, bs, 'mean')
        e_max = _scatter(e_all, batch_edge, bs, 'max')

        s_all = torch.cat(list_s, dim=-1)

        # Final: expert-weighted nodes + dense edges + dense state
        # Simplify: use h_graph(expert-weighted) for nodes
        # n_mean+n_max from dense concat for full info
        graph_feat = torch.cat([n_mean, n_max, e_mean, e_max, s_all], dim=-1)

        return self.output_mlp(graph_feat)

    def diversity_loss(self, data):
        """Compute cosine similarity between expert representations as diversity penalty."""
        h, e, state, pos, ei, _, batch, batch_edge, bs = self._embed(data)
        # Run one forward to get expert features
        h_out = h
        for i, block in enumerate(self.blocks):
            h_out, _, _ = block(h_out, e, state, pos, ei, None,
                                 batch, batch_edge, bs)

        # Split into expert features
        E, D = self.num_experts, self.expert_dim
        experts = h_out.split(D, dim=-1)  # 6 × (N, 32)

        # Pool to graph level
        pooled = [_scatter(exp, batch, bs, 'mean') for exp in experts]  # 6 × (B, 32)
        pooled = torch.stack(pooled, dim=1)  # (B, 6, 32)

        # Normalize
        pooled = pooled / (pooled.norm(dim=-1, keepdim=True) + 1e-8)

        # Cosine similarity matrix between experts
        sim = torch.bmm(pooled, pooled.transpose(1, 2))  # (B, 6, 6)

        # Off-diagonal mean (want to minimize)
        mask = ~torch.eye(E, device=sim.device, dtype=torch.bool)
        div_loss = sim[:, mask].mean()

        return div_loss


# ---------------------------------------------------------------------------
# HeteroMoE: Heterogeneous Mixture-of-Experts GNN
# ---------------------------------------------------------------------------

class ExpertTokenAttention(nn.Module):
    """Cross-expert attention: each expert is a token per node.
    Allows experts to communicate while preserving expert boundaries.

    Input:  (N, E, D) — N nodes, E experts, D dims per expert
    Output: (N, E, D) — residual-connected attended features
    """
    def __init__(self, expert_dim, num_experts, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = expert_dim // num_heads
        assert expert_dim % num_heads == 0
        self.scale = self.head_dim ** -0.5
        self.q = nn.Linear(expert_dim, expert_dim)
        self.k = nn.Linear(expert_dim, expert_dim)
        self.v = nn.Linear(expert_dim, expert_dim)
        self.out_proj = nn.Linear(expert_dim, expert_dim)
        self.norm = nn.LayerNorm(expert_dim)

    def forward(self, x):
        """x: (N, E, D)"""
        N, E, D = x.shape
        H, Dh = self.num_heads, self.head_dim
        q = self.q(x).reshape(N, E, H, Dh).permute(0, 2, 1, 3)  # (N, H, E, Dh)
        k = self.k(x).reshape(N, E, H, Dh).permute(0, 2, 1, 3)
        v = self.v(x).reshape(N, E, H, Dh).permute(0, 2, 1, 3)
        attn = (q @ k.transpose(-2, -1)) * self.scale  # (N, H, E, E)
        attn = torch.softmax(attn, dim=-1)
        out = (attn @ v).permute(0, 2, 1, 3).reshape(N, E, D)  # (N, E, D)
        return self.norm(x + self.out_proj(out))


class HeteroMoEBlock(nn.Module):
    """One layer of Heterogeneous MoE: 4 different-architecture experts
    + cross-expert token attention.

    Experts: LightConv(sum), LightConv(max), mHCFusionBlock, DenseGNNConvOrig
    """
    def __init__(self, expert_dim, edge_dim, state_dim, num_angle_basis=40):
        super().__init__()
        self.expert_dim = expert_dim
        self.num_experts = 4

        # 4 heterogeneous experts — each with different inductive bias
        self.experts = nn.ModuleList([
            LightConv(expert_dim, edge_dim, state_dim, local_agg='sum'),
            LightConv(expert_dim, edge_dim, state_dim, local_agg='max'),
            mHCFusionBlock(expert_dim, edge_dim, state_dim, num_angle_basis),
            DenseGNNConvOrig(expert_dim, edge_dim, state_dim,
                             local_agg='sum', global_agg='max'),
        ])
        self.expert_types = ['light', 'light', 'mhc', 'dense']

        # Cross-expert token attention
        self.cross_attn = ExpertTokenAttention(expert_dim, self.num_experts,
                                                num_heads=4)

        # Edge fusion: combine 4 expert edge updates → shared edge_dim
        self.edge_fuse = nn.Sequential(
            nn.Linear(edge_dim * self.num_experts, edge_dim), nn.SiLU(),
            nn.Linear(edge_dim, edge_dim))

        # State fusion
        self.state_fuse = nn.Sequential(
            nn.Linear(state_dim * self.num_experts, state_dim), nn.SiLU(),
            nn.Linear(state_dim, state_dim))

    def forward(self, h_experts, e_shared, state_shared, pos, edge_index,
                angle_index, batch, batch_edge, batch_size):
        """
        h_experts: (N, 4 * expert_dim) — concatenated expert node features
        e_shared:  (M, edge_dim) — shared edge features
        state_shared: (B, state_dim)
        """
        D = self.expert_dim
        h_list = h_experts.split(D, dim=-1)  # list of 4 × (N, D)

        h_outs, e_outs, s_outs = [], [], []
        for i, (expert, etype) in enumerate(zip(self.experts, self.expert_types)):
            if etype == 'mhc' or etype == 'dense':
                # mHC and DenseGNNConvOrig accept full args including pos/angle_index
                h_o, e_o, s_o = expert(h_list[i], e_shared, state_shared,
                                        pos, edge_index, angle_index,
                                        batch, batch_edge, batch_size)
            else:
                # LightConv: no pos/angle_index
                h_o, e_o, s_o = expert(h_list[i], e_shared, state_shared,
                                        edge_index, batch, batch_edge, batch_size)
            h_outs.append(h_o)
            e_outs.append(e_o)
            s_outs.append(s_o)

        # Stack experts for token attention: (N, 4, D)
        h_stack = torch.stack(h_outs, dim=1)
        h_stack = self.cross_attn(h_stack)  # (N, 4, D)
        h_cat = h_stack.reshape(h_stack.size(0), -1)  # (N, 4*D)

        # Fuse edges and state
        e_cat = torch.cat(e_outs, dim=-1)
        e_fused = self.edge_fuse(e_cat) + e_shared  # residual
        s_cat = torch.cat(s_outs, dim=-1)
        s_fused = self.state_fuse(s_cat) + state_shared  # residual

        return h_cat, e_fused, s_fused


class HeteroMoEGNN(nn.Module):
    """Heterogeneous Mixture-of-Experts GNN.

    4 structurally-diverse experts (LightConv×2, mHCFusion, DenseGNNConv)
    with cross-expert token attention and DenseNet connectivity.
    """
    def __init__(self, expert_dim=48, edge_dim=64, state_dim=32,
                 depth=4, global_agg='max'):
        super().__init__()
        self.num_experts = 4
        self.expert_dim = expert_dim
        self.depth = depth
        self.global_agg = global_agg
        total_node_dim = expert_dim * self.num_experts

        # Shared embeddings
        self.node_embed = TriSourceNodeEmbed(SITE_FEAT_DIM, output_dim=total_node_dim)
        self.bessel = BesselBasis(num_radial=NUM_RADIAL, cutoff=CUTOFF,
                                  envelope_exponent=5, trainable=True)
        self.bcv = BondCharacterVector(output_dim=BCV_DIM)
        self.edge_embed = BCVConcatEdge(rbf_dim=NUM_RADIAL, bcv_dim=BCV_DIM,
                                         edge_dim=edge_dim)

        # Composition-aware state
        self.comp_state_proj = nn.Sequential(
            nn.Linear(total_node_dim, state_dim), nn.SiLU(),
            nn.Linear(state_dim, state_dim))

        # HeteroMoE blocks with DenseNet connectivity
        self.blocks = nn.ModuleList([
            HeteroMoEBlock(expert_dim, edge_dim, state_dim)
            for _ in range(depth)])

        # Dense connectivity transitions
        self.node_transitions = nn.ModuleList()
        self.edge_transitions = nn.ModuleList()
        self.state_transitions = nn.ModuleList()
        for i in range(1, depth):
            self.node_transitions.append(nn.Sequential(
                nn.Linear(total_node_dim * (i + 1), total_node_dim), nn.SiLU()))
            self.edge_transitions.append(nn.Sequential(
                nn.Linear(edge_dim * (i + 1), edge_dim), nn.SiLU()))
            self.state_transitions.append(nn.Sequential(
                nn.Linear(state_dim * (i + 1), state_dim), nn.SiLU()))

        # Readout: dense concat + mean+max dual pooling
        n_dense = total_node_dim * (depth + 1)
        e_dense = edge_dim * (depth + 1)
        s_dense = state_dim * (depth + 1)
        if global_agg == 'max':
            final_dim = n_dense * 2 + e_dense * 2 + s_dense
        else:
            final_dim = n_dense + e_dense + s_dense
        self.output_mlp = OutputMLP(in_dim=final_dim, hidden_dims=[256, 128], out_dim=1)

        # Diversity loss weight
        self.diversity_weight = 0.01

    def _embed(self, data):
        z, pos = data.z, data.pos
        ei, edge_attr, batch = data.edge_index, data.edge_attr, data.batch
        site_feat = data.site_feat
        src, dst = ei[0], ei[1]
        bs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        batch_edge = batch[ei[0]]
        angle_index = getattr(data, 'angle_index',
                              torch.zeros(2, 0, dtype=torch.long, device=z.device))

        h = self.node_embed(z, site_feat)  # (N, 4*expert_dim)
        rbf = self.bessel(edge_attr)
        bcv = self.bcv(z[src], z[dst], edge_attr)
        d = edge_attr.squeeze(-1) if edge_attr.dim() > 1 else edge_attr
        en_vals = self.bcv.en[z.long()]
        en_s, en_d = en_vals[src], en_vals[dst]
        cov_s = self.bcv.cov_r[z.long()][src]
        cov_d = self.bcv.cov_r[z.long()][dst]
        r_sum = cov_s + cov_d + 1e-4
        ionicity = (en_s - en_d).abs() / 4.0
        bond_strain = ((d - r_sum) / r_sum).clamp(-3.0, 3.0)
        stiff_proxy = (en_s * en_d / (d * d + 1e-6)).clamp(max=5.0)
        physics_bypass = torch.stack([ionicity, bond_strain, stiff_proxy], dim=-1)
        e = self.edge_embed(rbf, bcv, physics_bypass)

        mean_h = scatter_mean(h, batch, dim_size=bs)
        state = self.comp_state_proj(mean_h)

        return h, e, state, pos, ei, angle_index, batch, batch_edge, bs

    def forward(self, data):
        h, e, state, pos, ei, angle_index, batch, batch_edge, bs = self._embed(data)

        # Dense message passing with heterogeneous expert blocks
        list_h, list_e, list_s = [h], [e], [state]

        for i, block in enumerate(self.blocks):
            if i > 0:
                h_in = self.node_transitions[i-1](torch.cat(list_h, dim=-1))
                e_in = self.edge_transitions[i-1](torch.cat(list_e, dim=-1))
                s_in = self.state_transitions[i-1](torch.cat(list_s, dim=-1))
            else:
                h_in, e_in, s_in = h, e, state

            h_out, e_out, s_out = block(h_in, e_in, s_in, pos, ei, angle_index,
                                         batch, batch_edge, bs)
            list_h.append(h_out)
            list_e.append(e_out)
            list_s.append(s_out)

        # Readout: dense concat + dual pooling
        h_all = torch.cat(list_h, dim=-1)
        e_all = torch.cat(list_e, dim=-1)
        s_all = torch.cat(list_s, dim=-1)

        n_mean = _scatter(h_all, batch, bs, 'mean')
        e_mean = _scatter(e_all, batch_edge, bs, 'mean')

        if self.global_agg == 'max':
            n_max = _scatter(h_all, batch, bs, 'max')
            e_max = _scatter(e_all, batch_edge, bs, 'max')
            graph_feat = torch.cat([n_mean, n_max, e_mean, e_max, s_all], dim=-1)
        else:
            graph_feat = torch.cat([n_mean, e_mean, s_all], dim=-1)

        return self.output_mlp(graph_feat)

    def diversity_loss(self, data):
        """Cosine similarity penalty between expert representations."""
        h, e, state, pos, ei, angle_index, batch, batch_edge, bs = self._embed(data)
        h_out = h
        for block in self.blocks:
            h_out, _, _ = block(h_out, e, state, pos, ei, angle_index,
                                 batch, batch_edge, bs)
        D = self.expert_dim
        experts = h_out.split(D, dim=-1)
        pooled = [_scatter(exp, batch, bs, 'mean') for exp in experts]
        pooled = torch.stack(pooled, dim=1)  # (B, 4, D)
        pooled = pooled / (pooled.norm(dim=-1, keepdim=True) + 1e-8)
        sim = torch.bmm(pooled, pooled.transpose(1, 2))  # (B, 4, 4)
        mask = ~torch.eye(self.num_experts, device=sim.device, dtype=torch.bool)
        return sim[:, mask].mean()


class NIGOutputHead(nn.Module):
    """Normal-Inverse-Gamma output: graph_feat → (gamma, nu, alpha, beta)."""
    def __init__(self, input_dim, hidden_dims=None):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 64]
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(prev, h), nn.SiLU()])
            prev = h
        self.backbone = nn.Sequential(*layers)
        self.gamma_head = nn.Linear(prev, 1)
        self.nu_head = nn.Linear(prev, 1)
        self.alpha_head = nn.Linear(prev, 1)
        self.beta_head = nn.Linear(prev, 1)

    def forward(self, x):
        h = self.backbone(x)
        gamma = self.gamma_head(h)
        nu = F.softplus(self.nu_head(h)) + 1e-6
        alpha = F.softplus(self.alpha_head(h)) + 1.0 + 1e-6
        beta = F.softplus(self.beta_head(h)) + 1e-6
        return gamma, nu, alpha, beta


def evidential_loss_fn(gamma, nu, alpha, beta, target, lmbda=0.001, beta_nll=0.5):
    """Evidential regression loss with beta-NLL fix."""
    omega = 2.0 * beta * (1.0 + nu)
    nll = (0.5 * torch.log(np.pi / nu + 1e-10)
           - alpha * torch.log(omega + 1e-10)
           + (alpha + 0.5) * torch.log((target - gamma) ** 2 * nu + omega + 1e-10)
           + torch.lgamma(alpha) - torch.lgamma(alpha + 0.5))
    reg = torch.abs(target - gamma) * (2.0 * nu + alpha)
    if beta_nll > 0:
        with torch.no_grad():
            var = beta / (alpha - 1.0 + 1e-6)
            weight = var.detach() ** beta_nll
        return (weight * nll + lmbda * reg).mean()
    return (nll + lmbda * reg).mean()


class HeteroMoE_Evidential(nn.Module):
    """HeteroMoE backbone + Evidential NIG output.

    Combines:
    - TriSource embedding (Mat2Vec + CGCNN + SiteFeatures) for strong predictions
    - 4 heterogeneous experts (LightConv×2 + mHC + DenseConv) with cross-attention
    - DenseNet connectivity
    - Evidential NIG output with beta-NLL for calibrated uncertainty

    Single forward pass → (prediction, uncertainty, aux_dict).
    """
    def __init__(self, expert_dim=48, edge_dim=64, state_dim=32,
                 depth=4, global_agg='max',
                 evidential_lambda=0.001, beta_nll=0.5):
        super().__init__()
        self.num_experts = 4
        self.expert_dim = expert_dim
        self.depth = depth
        self.global_agg = global_agg
        self.evidential_lambda = evidential_lambda
        self.beta_nll = beta_nll
        total_node_dim = expert_dim * 4

        # Shared TriSource embeddings (the key advantage over DenseGNN)
        self.node_embed = TriSourceNodeEmbed(SITE_FEAT_DIM, output_dim=total_node_dim)
        self.bessel = BesselBasis(num_radial=NUM_RADIAL, cutoff=CUTOFF,
                                  envelope_exponent=5, trainable=True)
        self.bcv = BondCharacterVector(output_dim=BCV_DIM)
        self.edge_embed = BCVConcatEdge(rbf_dim=NUM_RADIAL, bcv_dim=BCV_DIM,
                                         edge_dim=edge_dim)
        self.comp_state_proj = nn.Sequential(
            nn.Linear(total_node_dim, state_dim), nn.SiLU(),
            nn.Linear(state_dim, state_dim))

        # HeteroMoE blocks (same as HeteroMoEGNN)
        self.blocks = nn.ModuleList([
            HeteroMoEBlock(expert_dim, edge_dim, state_dim)
            for _ in range(depth)])

        # Dense transitions
        self.node_transitions = nn.ModuleList()
        self.edge_transitions = nn.ModuleList()
        self.state_transitions = nn.ModuleList()
        for i in range(1, depth):
            self.node_transitions.append(nn.Sequential(
                nn.Linear(total_node_dim * (i + 1), total_node_dim), nn.SiLU()))
            self.edge_transitions.append(nn.Sequential(
                nn.Linear(edge_dim * (i + 1), edge_dim), nn.SiLU()))
            self.state_transitions.append(nn.Sequential(
                nn.Linear(state_dim * (i + 1), state_dim), nn.SiLU()))

        # Readout dimension
        n_dense = total_node_dim * (depth + 1)
        e_dense = edge_dim * (depth + 1)
        s_dense = state_dim * (depth + 1)
        if global_agg == 'max':
            readout_dim = n_dense * 2 + e_dense * 2 + s_dense
        else:
            readout_dim = n_dense + e_dense + s_dense

        # Evidential NIG output (replaces standard OutputMLP)
        self.nig_output = NIGOutputHead(readout_dim, hidden_dims=[128, 64])

    def forward(self, data):
        z, pos = data.z, data.pos
        ei, edge_attr, batch = data.edge_index, data.edge_attr, data.batch
        site_feat = data.site_feat
        src, dst = ei[0], ei[1]
        bs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        batch_edge = batch[ei[0]]
        angle_index = getattr(data, 'angle_index',
                              torch.zeros(2, 0, dtype=torch.long, device=z.device))

        h = self.node_embed(z, site_feat)
        rbf = self.bessel(edge_attr)
        bcv = self.bcv(z[src], z[dst], edge_attr)
        d = edge_attr.squeeze(-1) if edge_attr.dim() > 1 else edge_attr
        en_vals = self.bcv.en[z.long()]
        en_s, en_d = en_vals[src], en_vals[dst]
        cov_s = self.bcv.cov_r[z.long()][src]
        cov_d = self.bcv.cov_r[z.long()][dst]
        r_sum = cov_s + cov_d + 1e-4
        ionicity = (en_s - en_d).abs() / 4.0
        bond_strain = ((d - r_sum) / r_sum).clamp(-3.0, 3.0)
        stiff_proxy = (en_s * en_d / (d * d + 1e-6)).clamp(max=5.0)
        physics_bypass = torch.stack([ionicity, bond_strain, stiff_proxy], dim=-1)
        e = self.edge_embed(rbf, bcv, physics_bypass)

        mean_h = scatter_mean(h, batch, dim_size=bs)
        state = self.comp_state_proj(mean_h)

        # Dense message passing
        list_h, list_e, list_s = [h], [e], [state]
        for i, block in enumerate(self.blocks):
            if i > 0:
                h_in = self.node_transitions[i-1](torch.cat(list_h, dim=-1))
                e_in = self.edge_transitions[i-1](torch.cat(list_e, dim=-1))
                s_in = self.state_transitions[i-1](torch.cat(list_s, dim=-1))
            else:
                h_in, e_in, s_in = h, e, state
            h_out, e_out, s_out = block(h_in, e_in, s_in, pos, ei, angle_index,
                                         batch, batch_edge, bs)
            list_h.append(h_out)
            list_e.append(e_out)
            list_s.append(s_out)

        # Readout
        h_all = torch.cat(list_h, dim=-1)
        e_all = torch.cat(list_e, dim=-1)
        s_all = torch.cat(list_s, dim=-1)
        n_mean = _scatter(h_all, batch, bs, 'mean')
        e_mean = _scatter(e_all, batch_edge, bs, 'mean')
        if self.global_agg == 'max':
            n_max = _scatter(h_all, batch, bs, 'max')
            e_max = _scatter(e_all, batch_edge, bs, 'max')
            graph_feat = torch.cat([n_mean, n_max, e_mean, e_max, s_all], dim=-1)
        else:
            graph_feat = torch.cat([n_mean, e_mean, s_all], dim=-1)

        # NIG output
        gamma, nu, alpha, beta = self.nig_output(graph_feat)

        var_ale = beta / (alpha - 1.0 + 1e-6)
        var_epi = beta / (nu * (alpha - 1.0 + 1e-6))
        var_total = var_ale + var_epi

        aux = {
            'gamma': gamma, 'nu': nu, 'alpha': alpha, 'beta': beta,
            'var_epi': var_epi.squeeze(-1),
            'var_ale': var_ale.squeeze(-1),
        }
        return gamma, var_total, aux


class AsymHeteroMoEBlock(nn.Module):
    """Asymmetric HeteroMoE block: mHC primary (large dim) + auxiliary experts (small dim).

    Expert layout: [mHC(primary_dim), LightSum(aux_dim), LightMax(aux_dim), DenseConv(aux_dim)]
    Cross-expert attention projects all to common dim for communication.
    """
    def __init__(self, primary_dim, aux_dim, edge_dim, state_dim, num_angle_basis=40):
        super().__init__()
        self.primary_dim = primary_dim
        self.aux_dim = aux_dim
        self.num_aux = 3
        self.total_dim = primary_dim + aux_dim * self.num_aux

        # Primary expert: mHC (most powerful, gets most parameters)
        self.primary = mHCFusionBlock(primary_dim, edge_dim, state_dim, num_angle_basis)

        # Auxiliary experts: lightweight, different inductive biases
        self.aux_experts = nn.ModuleList([
            LightConv(aux_dim, edge_dim, state_dim, local_agg='sum'),
            LightConv(aux_dim, edge_dim, state_dim, local_agg='max'),
            DenseGNNConvOrig(aux_dim, edge_dim, state_dim,
                             local_agg='sum', global_agg='max'),
        ])
        self.aux_types = ['light', 'light', 'dense']

        # Cross-expert communication: project all to common dim, then back
        common_dim = aux_dim  # use aux_dim as common attention dim
        self.primary_to_common = nn.Linear(primary_dim, common_dim)
        self.common_to_primary = nn.Linear(common_dim, primary_dim)
        self.cross_attn = ExpertTokenAttention(common_dim, num_experts=4, num_heads=4)

        # Edge/state fusion
        self.edge_fuse = nn.Sequential(
            nn.Linear(edge_dim * 4, edge_dim), nn.SiLU(),
            nn.Linear(edge_dim, edge_dim))
        self.state_fuse = nn.Sequential(
            nn.Linear(state_dim * 4, state_dim), nn.SiLU(),
            nn.Linear(state_dim, state_dim))

    def forward(self, h_all, e_shared, state_shared, pos, edge_index,
                angle_index, batch, batch_edge, batch_size):
        """h_all: (N, primary_dim + 3*aux_dim)"""
        pd, ad = self.primary_dim, self.aux_dim
        # Split: first primary_dim for mHC, rest for auxiliaries
        h_primary = h_all[:, :pd]
        h_aux_list = h_all[:, pd:].split(ad, dim=-1)  # 3 × (N, aux_dim)

        # Run primary expert (mHC with full args)
        h_p, e_p, s_p = self.primary(h_primary, e_shared, state_shared,
                                      pos, edge_index, angle_index,
                                      batch, batch_edge, batch_size)

        # Run auxiliary experts
        h_aux_outs, e_outs, s_outs = [], [e_p], [s_p]
        for i, (expert, etype) in enumerate(zip(self.aux_experts, self.aux_types)):
            if etype == 'dense':
                h_o, e_o, s_o = expert(h_aux_list[i], e_shared, state_shared,
                                        pos, edge_index, angle_index,
                                        batch, batch_edge, batch_size)
            else:
                h_o, e_o, s_o = expert(h_aux_list[i], e_shared, state_shared,
                                        edge_index, batch, batch_edge, batch_size)
            h_aux_outs.append(h_o)
            e_outs.append(e_o)
            s_outs.append(s_o)

        # Cross-expert attention in common dim space
        h_p_common = self.primary_to_common(h_p)  # (N, aux_dim)
        tokens = torch.stack([h_p_common] + h_aux_outs, dim=1)  # (N, 4, aux_dim)
        tokens = self.cross_attn(tokens)  # (N, 4, aux_dim)

        # Reconstruct: primary gets attention feedback, aux stay in common dim
        h_p_out = h_p + self.common_to_primary(tokens[:, 0])  # residual back to primary_dim
        h_aux_out = tokens[:, 1:].reshape(tokens.size(0), -1)  # (N, 3*aux_dim)
        h_cat = torch.cat([h_p_out, h_aux_out], dim=-1)  # (N, total_dim)

        # Fuse edges and state
        e_fused = self.edge_fuse(torch.cat(e_outs, dim=-1)) + e_shared
        s_fused = self.state_fuse(torch.cat(s_outs, dim=-1)) + state_shared

        return h_cat, e_fused, s_fused


class AsymHeteroMoEGNN(nn.Module):
    """Asymmetric Heterogeneous MoE GNN.

    mHC as primary expert (64d) + 3 auxiliary experts (32d each) = 160d total.
    Large datasets: mHC dominates with full capacity.
    Small datasets: auxiliary experts add diversity.
    """
    def __init__(self, primary_dim=64, aux_dim=32, edge_dim=64, state_dim=32,
                 depth=6, global_agg='max'):
        super().__init__()
        self.primary_dim = primary_dim
        self.aux_dim = aux_dim
        self.num_aux = 3
        self.depth = depth
        self.global_agg = global_agg
        total_node_dim = primary_dim + aux_dim * self.num_aux  # 64+96=160

        # Shared embeddings
        self.node_embed = TriSourceNodeEmbed(SITE_FEAT_DIM, output_dim=total_node_dim)
        self.bessel = BesselBasis(num_radial=NUM_RADIAL, cutoff=CUTOFF,
                                  envelope_exponent=5, trainable=True)
        self.bcv = BondCharacterVector(output_dim=BCV_DIM)
        self.edge_embed = BCVConcatEdge(rbf_dim=NUM_RADIAL, bcv_dim=BCV_DIM,
                                         edge_dim=edge_dim)

        # Composition-aware state
        self.comp_state_proj = nn.Sequential(
            nn.Linear(total_node_dim, state_dim), nn.SiLU(),
            nn.Linear(state_dim, state_dim))

        # Asymmetric HeteroMoE blocks
        self.blocks = nn.ModuleList([
            AsymHeteroMoEBlock(primary_dim, aux_dim, edge_dim, state_dim)
            for _ in range(depth)])

        # Dense connectivity transitions
        self.node_transitions = nn.ModuleList()
        self.edge_transitions = nn.ModuleList()
        self.state_transitions = nn.ModuleList()
        for i in range(1, depth):
            self.node_transitions.append(nn.Sequential(
                nn.Linear(total_node_dim * (i + 1), total_node_dim), nn.SiLU()))
            self.edge_transitions.append(nn.Sequential(
                nn.Linear(edge_dim * (i + 1), edge_dim), nn.SiLU()))
            self.state_transitions.append(nn.Sequential(
                nn.Linear(state_dim * (i + 1), state_dim), nn.SiLU()))

        # Readout
        n_dense = total_node_dim * (depth + 1)
        e_dense = edge_dim * (depth + 1)
        s_dense = state_dim * (depth + 1)
        if global_agg == 'max':
            final_dim = n_dense * 2 + e_dense * 2 + s_dense
        else:
            final_dim = n_dense + e_dense + s_dense
        self.output_mlp = OutputMLP(in_dim=final_dim, hidden_dims=[256, 128], out_dim=1)
        # No diversity_loss — experts are structurally diverse by design,
        # and the second forward pass doubles GPU memory (caused OOM on large datasets)

    def forward(self, data):
        z, pos = data.z, data.pos
        ei, edge_attr, batch = data.edge_index, data.edge_attr, data.batch
        site_feat = data.site_feat
        src, dst = ei[0], ei[1]
        bs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        batch_edge = batch[ei[0]]
        angle_index = getattr(data, 'angle_index',
                              torch.zeros(2, 0, dtype=torch.long, device=z.device))

        h = self.node_embed(z, site_feat)
        rbf = self.bessel(edge_attr)
        bcv = self.bcv(z[src], z[dst], edge_attr)
        d = edge_attr.squeeze(-1) if edge_attr.dim() > 1 else edge_attr
        en_vals = self.bcv.en[z.long()]
        en_s, en_d = en_vals[src], en_vals[dst]
        cov_s = self.bcv.cov_r[z.long()][src]
        cov_d = self.bcv.cov_r[z.long()][dst]
        r_sum = cov_s + cov_d + 1e-4
        ionicity = (en_s - en_d).abs() / 4.0
        bond_strain = ((d - r_sum) / r_sum).clamp(-3.0, 3.0)
        stiff_proxy = (en_s * en_d / (d * d + 1e-6)).clamp(max=5.0)
        physics_bypass = torch.stack([ionicity, bond_strain, stiff_proxy], dim=-1)
        e = self.edge_embed(rbf, bcv, physics_bypass)

        mean_h = scatter_mean(h, batch, dim_size=bs)
        state = self.comp_state_proj(mean_h)

        list_h, list_e, list_s = [h], [e], [state]
        for i, block in enumerate(self.blocks):
            if i > 0:
                h_in = self.node_transitions[i-1](torch.cat(list_h, dim=-1))
                e_in = self.edge_transitions[i-1](torch.cat(list_e, dim=-1))
                s_in = self.state_transitions[i-1](torch.cat(list_s, dim=-1))
            else:
                h_in, e_in, s_in = h, e, state
            h_out, e_out, s_out = block(h_in, e_in, s_in, pos, ei, angle_index,
                                         batch, batch_edge, bs)
            list_h.append(h_out)
            list_e.append(e_out)
            list_s.append(s_out)

        h_all = torch.cat(list_h, dim=-1)
        e_all = torch.cat(list_e, dim=-1)
        s_all = torch.cat(list_s, dim=-1)
        n_mean = _scatter(h_all, batch, bs, 'mean')
        e_mean = _scatter(e_all, batch_edge, bs, 'mean')
        if self.global_agg == 'max':
            n_max = _scatter(h_all, batch, bs, 'max')
            e_max = _scatter(e_all, batch_edge, bs, 'max')
            graph_feat = torch.cat([n_mean, n_max, e_mean, e_max, s_all], dim=-1)
        else:
            graph_feat = torch.cat([n_mean, e_mean, s_all], dim=-1)
        return self.output_mlp(graph_feat)


# ---------------------------------------------------------------------------
# PhysMoE: Physics-Informed Heterogeneous Mixture-of-Experts GNN
# ---------------------------------------------------------------------------
#
# Each expert captures a distinct physical mechanism:
#   Distance Expert:  2-body radial interactions (bond strength, stiffness)
#   Angle Expert:     3-body angular interactions (vibration modes, phonons)
#   Chemistry Expert: local chemical environment (electronegativity, oxidation)
#   Topology Expert:  graph connectivity patterns (coordination, packing)
#
# Property-Aware Gating learns which physics matters for each material.

class DistanceExpert(nn.Module):
    """2-body radial expert: focuses on bond distances and pair interactions.
    Uses distance-weighted message passing without angular information."""
    def __init__(self, dim, edge_dim, state_dim):
        super().__init__()
        # Distance-aware edge update: emphasize radial features
        self.edge_mlp = nn.Sequential(
            nn.Linear(dim * 2 + edge_dim + state_dim, edge_dim), nn.SiLU(),
            nn.Linear(edge_dim, edge_dim))
        # Node update with distance-weighted aggregation
        self.node_mlp = nn.Sequential(
            nn.Linear(dim + edge_dim + state_dim, dim), nn.SiLU(),
            nn.Linear(dim, dim))
        self.state_mlp = nn.Sequential(
            nn.Linear(edge_dim + dim + state_dim, state_dim), nn.SiLU())

    def forward(self, h, e, state, pos, edge_index, angle_index,
                batch, batch_edge, batch_size):
        src, dst = edge_index[0], edge_index[1]
        N = h.size(0)
        # Distance weighting: closer atoms get stronger messages
        dist = (pos[dst] - pos[src]).norm(dim=-1, keepdim=True).clamp(min=0.1)
        dist_weight = 1.0 / dist  # inverse distance weighting
        g_e = state[batch_edge]
        e_new = self.edge_mlp(torch.cat([h[dst], h[src], e, g_e], -1)) + e
        # Weighted aggregation by distance
        agg = scatter_sum(e_new * dist_weight, dst, dim_size=N) / \
              (scatter_sum(dist_weight, dst, dim_size=N) + 1e-8)
        g_n = state[batch]
        h_new = self.node_mlp(torch.cat([h, agg, g_n], -1)) + h
        pe = _scatter(e_new, batch_edge, batch_size, 'mean')
        pn = _scatter(h_new, batch, batch_size, 'mean')
        s_new = self.state_mlp(torch.cat([pe, pn, state], -1)) + state
        return h_new, e_new, s_new


class AngleExpert(nn.Module):
    """3-body angular expert: captures bond angles and dihedral interactions.
    Essential for vibrational properties (phonons) and elastic anisotropy."""
    def __init__(self, dim, edge_dim, state_dim, num_angle_basis=40):
        super().__init__()
        # Node update via attentive message passing
        self.conv = AttentiveGRUConv(dim, edge_dim=edge_dim)
        # 3-body angle update for edges
        self.triplet = SimpleTripletUpdate(edge_dim, num_angle_basis)
        self.edge_norm = nn.LayerNorm(edge_dim)
        # State update
        self.state_mlp = nn.Sequential(
            nn.Linear(dim + edge_dim + state_dim, state_dim), nn.SiLU())

    def forward(self, h, e, state, pos, edge_index, angle_index,
                batch, batch_edge, batch_size):
        # Node: attentive GRU message passing
        h_new = self.conv(h, edge_index, e) + h
        # Edge: 3-body angle interaction (key differentiator)
        e_3b = self.triplet(e, pos, edge_index, angle_index)
        e_new = self.edge_norm(e_3b)
        # State
        pn = _scatter(h_new, batch, batch_size, 'mean')
        pe = _scatter(e_new, batch_edge, batch_size, 'mean')
        s_new = self.state_mlp(torch.cat([pn, pe, state], -1)) + state
        return h_new, e_new, s_new


class ChemistryExpert(nn.Module):
    """Local chemistry expert: focuses on electronegativity, oxidation state,
    and chemical bonding character. Captures electronic properties."""
    def __init__(self, dim, edge_dim, state_dim):
        super().__init__()
        # Chemistry-aware edge: pair electronegativity differences drive update
        self.edge_mlp = nn.Sequential(
            nn.Linear(dim * 2 + edge_dim + state_dim, edge_dim), nn.SiLU(),
            nn.Linear(edge_dim, edge_dim))
        # Node update with max aggregation (extreme chemistry dominates)
        self.node_mlp = nn.Sequential(
            nn.Linear(dim + edge_dim * 2 + state_dim, dim), nn.SiLU(),
            nn.Linear(dim, dim))
        self.state_mlp = nn.Sequential(
            nn.Linear(edge_dim + dim + state_dim, state_dim), nn.SiLU())

    def forward(self, h, e, state, pos, edge_index, angle_index,
                batch, batch_edge, batch_size):
        src, dst = edge_index[0], edge_index[1]
        N = h.size(0)
        g_e = state[batch_edge]
        e_new = self.edge_mlp(torch.cat([h[dst], h[src], e, g_e], -1)) + e
        # Dual aggregation: sum (total contribution) + max (dominant interaction)
        agg_sum = _scatter(e_new, dst, N, 'sum')
        agg_max = _scatter(e_new, dst, N, 'max')
        g_n = state[batch]
        h_new = self.node_mlp(torch.cat([h, agg_sum, agg_max, g_n], -1)) + h
        pe = _scatter(e_new, batch_edge, batch_size, 'mean')
        pn = _scatter(h_new, batch, batch_size, 'mean')
        s_new = self.state_mlp(torch.cat([pe, pn, state], -1)) + state
        return h_new, e_new, s_new


class TopologyExpert(nn.Module):
    """Graph topology expert: captures coordination environment and packing.
    Uses mean aggregation (coordination-normalized) + global state coupling."""
    def __init__(self, dim, edge_dim, state_dim):
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(dim * 2 + edge_dim + state_dim, edge_dim), nn.SiLU(),
            nn.Linear(edge_dim, edge_dim))
        # Mean aggregation: normalize by coordination number
        self.node_mlp = nn.Sequential(
            nn.Linear(dim + edge_dim + state_dim, dim), nn.SiLU(),
            nn.Linear(dim, dim))
        # Strong global state coupling for topology-level patterns
        self.state_gate = CrossChannelGate(state_dim, dim)
        self.state_inject = nn.Linear(state_dim, dim)
        self.state_mlp = nn.Sequential(
            nn.Linear(edge_dim + dim + state_dim, state_dim), nn.SiLU())

    def forward(self, h, e, state, pos, edge_index, angle_index,
                batch, batch_edge, batch_size):
        src, dst = edge_index[0], edge_index[1]
        N = h.size(0)
        g_e = state[batch_edge]
        e_new = self.edge_mlp(torch.cat([h[dst], h[src], e, g_e], -1)) + e
        agg = _scatter(e_new, dst, N, 'mean')  # coordination-normalized
        g_n = state[batch]
        h_conv = self.node_mlp(torch.cat([h, agg, g_n], -1))
        # Topology expert has strong state→node coupling
        gate = self.state_gate(g_n)
        h_new = h + h_conv + gate * self.state_inject(g_n)
        pe = _scatter(e_new, batch_edge, batch_size, 'mean')
        pn = _scatter(h_new, batch, batch_size, 'mean')
        s_new = self.state_mlp(torch.cat([pe, pn, state], -1)) + state
        return h_new, e_new, s_new


class PhysMoEBlock(nn.Module):
    """One layer of Physics-Informed MoE: 4 physics-driven experts
    + property-aware cross-expert attention."""
    def __init__(self, expert_dim, edge_dim, state_dim, num_angle_basis=40):
        super().__init__()
        self.expert_dim = expert_dim
        self.num_experts = 4

        self.experts = nn.ModuleList([
            DistanceExpert(expert_dim, edge_dim, state_dim),
            AngleExpert(expert_dim, edge_dim, state_dim, num_angle_basis),
            ChemistryExpert(expert_dim, edge_dim, state_dim),
            TopologyExpert(expert_dim, edge_dim, state_dim),
        ])

        # Property-aware cross-expert attention
        self.cross_attn = ExpertTokenAttention(expert_dim, self.num_experts,
                                                num_heads=4)

        # Edge/state fusion from all experts
        self.edge_fuse = nn.Sequential(
            nn.Linear(edge_dim * 4, edge_dim), nn.SiLU(),
            nn.Linear(edge_dim, edge_dim))
        self.state_fuse = nn.Sequential(
            nn.Linear(state_dim * 4, state_dim), nn.SiLU(),
            nn.Linear(state_dim, state_dim))

    def forward(self, h_experts, e_shared, state_shared, pos, edge_index,
                angle_index, batch, batch_edge, batch_size):
        D = self.expert_dim
        h_list = h_experts.split(D, dim=-1)

        h_outs, e_outs, s_outs = [], [], []
        for i, expert in enumerate(self.experts):
            h_o, e_o, s_o = expert(h_list[i], e_shared, state_shared,
                                    pos, edge_index, angle_index,
                                    batch, batch_edge, batch_size)
            h_outs.append(h_o)
            e_outs.append(e_o)
            s_outs.append(s_o)

        # Cross-expert attention: experts communicate and learn routing
        h_stack = torch.stack(h_outs, dim=1)  # (N, 4, D)
        h_stack = self.cross_attn(h_stack)     # (N, 4, D)
        h_cat = h_stack.reshape(h_stack.size(0), -1)  # (N, 4D)

        # Fuse edges and state
        e_fused = self.edge_fuse(torch.cat(e_outs, dim=-1)) + e_shared
        s_fused = self.state_fuse(torch.cat(s_outs, dim=-1)) + state_shared

        return h_cat, e_fused, s_fused


class PhysMoEGNN(nn.Module):
    """Physics-Informed Heterogeneous Mixture-of-Experts GNN.

    4 physics-motivated experts (Distance, Angle, Chemistry, Topology)
    with property-aware cross-expert attention and DenseNet connectivity.
    Each expert encodes a distinct physical interaction mechanism.
    """
    def __init__(self, expert_dim=48, edge_dim=64, state_dim=32,
                 depth=4, global_agg='max'):
        super().__init__()
        self.num_experts = 4
        self.expert_dim = expert_dim
        self.depth = depth
        self.global_agg = global_agg
        total_node_dim = expert_dim * 4

        # Shared embeddings
        self.node_embed = TriSourceNodeEmbed(SITE_FEAT_DIM, output_dim=total_node_dim)
        self.bessel = BesselBasis(num_radial=NUM_RADIAL, cutoff=CUTOFF,
                                  envelope_exponent=5, trainable=True)
        self.bcv = BondCharacterVector(output_dim=BCV_DIM)
        self.edge_embed = BCVConcatEdge(rbf_dim=NUM_RADIAL, bcv_dim=BCV_DIM,
                                         edge_dim=edge_dim)
        self.comp_state_proj = nn.Sequential(
            nn.Linear(total_node_dim, state_dim), nn.SiLU(),
            nn.Linear(state_dim, state_dim))

        # PhysMoE blocks with DenseNet connectivity
        self.blocks = nn.ModuleList([
            PhysMoEBlock(expert_dim, edge_dim, state_dim)
            for _ in range(depth)])

        # Dense transitions
        self.node_transitions = nn.ModuleList()
        self.edge_transitions = nn.ModuleList()
        self.state_transitions = nn.ModuleList()
        for i in range(1, depth):
            self.node_transitions.append(nn.Sequential(
                nn.Linear(total_node_dim * (i + 1), total_node_dim), nn.SiLU()))
            self.edge_transitions.append(nn.Sequential(
                nn.Linear(edge_dim * (i + 1), edge_dim), nn.SiLU()))
            self.state_transitions.append(nn.Sequential(
                nn.Linear(state_dim * (i + 1), state_dim), nn.SiLU()))

        # Readout
        n_dense = total_node_dim * (depth + 1)
        e_dense = edge_dim * (depth + 1)
        s_dense = state_dim * (depth + 1)
        if global_agg == 'max':
            final_dim = n_dense * 2 + e_dense * 2 + s_dense
        else:
            final_dim = n_dense + e_dense + s_dense
        self.output_mlp = OutputMLP(in_dim=final_dim, hidden_dims=[256, 128], out_dim=1)

    def forward(self, data):
        z, pos = data.z, data.pos
        ei, edge_attr, batch = data.edge_index, data.edge_attr, data.batch
        site_feat = data.site_feat
        src, dst = ei[0], ei[1]
        bs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        batch_edge = batch[ei[0]]
        angle_index = getattr(data, 'angle_index',
                              torch.zeros(2, 0, dtype=torch.long, device=z.device))

        h = self.node_embed(z, site_feat)
        rbf = self.bessel(edge_attr)
        bcv = self.bcv(z[src], z[dst], edge_attr)
        d = edge_attr.squeeze(-1) if edge_attr.dim() > 1 else edge_attr
        en_vals = self.bcv.en[z.long()]
        en_s, en_d = en_vals[src], en_vals[dst]
        cov_s = self.bcv.cov_r[z.long()][src]
        cov_d = self.bcv.cov_r[z.long()][dst]
        r_sum = cov_s + cov_d + 1e-4
        ionicity = (en_s - en_d).abs() / 4.0
        bond_strain = ((d - r_sum) / r_sum).clamp(-3.0, 3.0)
        stiff_proxy = (en_s * en_d / (d * d + 1e-6)).clamp(max=5.0)
        physics_bypass = torch.stack([ionicity, bond_strain, stiff_proxy], dim=-1)
        e = self.edge_embed(rbf, bcv, physics_bypass)

        mean_h = scatter_mean(h, batch, dim_size=bs)
        state = self.comp_state_proj(mean_h)

        list_h, list_e, list_s = [h], [e], [state]
        for i, block in enumerate(self.blocks):
            if i > 0:
                h_in = self.node_transitions[i-1](torch.cat(list_h, dim=-1))
                e_in = self.edge_transitions[i-1](torch.cat(list_e, dim=-1))
                s_in = self.state_transitions[i-1](torch.cat(list_s, dim=-1))
            else:
                h_in, e_in, s_in = h, e, state
            h_out, e_out, s_out = block(h_in, e_in, s_in, pos, ei, angle_index,
                                         batch, batch_edge, bs)
            list_h.append(h_out)
            list_e.append(e_out)
            list_s.append(s_out)

        h_all = torch.cat(list_h, dim=-1)
        e_all = torch.cat(list_e, dim=-1)
        s_all = torch.cat(list_s, dim=-1)
        n_mean = _scatter(h_all, batch, bs, 'mean')
        e_mean = _scatter(e_all, batch_edge, bs, 'mean')
        if self.global_agg == 'max':
            n_max = _scatter(h_all, batch, bs, 'max')
            e_max = _scatter(e_all, batch_edge, bs, 'max')
            graph_feat = torch.cat([n_mean, n_max, e_mean, e_max, s_all], dim=-1)
        else:
            graph_feat = torch.cat([n_mean, e_mean, s_all], dim=-1)
        return self.output_mlp(graph_feat)


# ---------------------------------------------------------------------------
# UQ-MoE: Uncertainty-Aware Heterogeneous Mixture-of-Experts GNN
# ---------------------------------------------------------------------------

class PropertyGating(nn.Module):
    """Material-level gating: graph features → expert weights.
    Learns which expert is most relevant for each material."""
    def __init__(self, graph_dim, num_experts=4, temperature=1.0):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(graph_dim, 64), nn.SiLU(),
            nn.Linear(64, num_experts))
        self.temperature = temperature

    def forward(self, graph_feat):
        logits = self.gate(graph_feat) / self.temperature
        return torch.softmax(logits, dim=-1)  # (B, num_experts)


class UQMoEBlock(nn.Module):
    """One layer of UQ-MoE: 4 heterogeneous experts + cross-expert attention.
    Same as HeteroMoEBlock but with unified interface for all experts."""
    def __init__(self, expert_dim, edge_dim, state_dim, num_angle_basis=40):
        super().__init__()
        self.expert_dim = expert_dim
        self.num_experts = 4

        self.experts = nn.ModuleList([
            LightConv(expert_dim, edge_dim, state_dim, local_agg='sum'),
            LightConv(expert_dim, edge_dim, state_dim, local_agg='max'),
            mHCFusionBlock(expert_dim, edge_dim, state_dim, num_angle_basis),
            DenseGNNConvOrig(expert_dim, edge_dim, state_dim,
                             local_agg='sum', global_agg='max'),
        ])
        self.expert_types = ['light', 'light', 'mhc', 'dense']

        self.cross_attn = ExpertTokenAttention(expert_dim, self.num_experts,
                                                num_heads=4)
        self.edge_fuse = nn.Sequential(
            nn.Linear(edge_dim * 4, edge_dim), nn.SiLU(),
            nn.Linear(edge_dim, edge_dim))
        self.state_fuse = nn.Sequential(
            nn.Linear(state_dim * 4, state_dim), nn.SiLU(),
            nn.Linear(state_dim, state_dim))

    def forward(self, h_experts, e_shared, state_shared, pos, edge_index,
                angle_index, batch, batch_edge, batch_size):
        D = self.expert_dim
        h_list = h_experts.split(D, dim=-1)

        h_outs, e_outs, s_outs = [], [], []
        for i, (expert, etype) in enumerate(zip(self.experts, self.expert_types)):
            if etype in ('mhc', 'dense'):
                h_o, e_o, s_o = expert(h_list[i], e_shared, state_shared,
                                        pos, edge_index, angle_index,
                                        batch, batch_edge, batch_size)
            else:
                h_o, e_o, s_o = expert(h_list[i], e_shared, state_shared,
                                        edge_index, batch, batch_edge, batch_size)
            h_outs.append(h_o)
            e_outs.append(e_o)
            s_outs.append(s_o)

        h_stack = torch.stack(h_outs, dim=1)
        h_stack = self.cross_attn(h_stack)
        h_cat = h_stack.reshape(h_stack.size(0), -1)

        e_fused = self.edge_fuse(torch.cat(e_outs, dim=-1)) + e_shared
        s_fused = self.state_fuse(torch.cat(s_outs, dim=-1)) + state_shared

        return h_cat, e_fused, s_fused, h_outs  # also return per-expert features


class UQMoEGNN(nn.Module):
    """Uncertainty-Aware Heterogeneous Mixture-of-Experts GNN.

    4 structurally-diverse experts produce independent predictions.
    Expert disagreement = epistemic uncertainty.
    Learned aleatoric head captures data noise.

    Output: (mu, var_total, aux_dict) where aux_dict contains
            expert_preds, gating_weights, var_epi, var_ale.
    """
    def __init__(self, expert_dim=48, edge_dim=64, state_dim=32,
                 depth=4, global_agg='max'):
        super().__init__()
        self.num_experts = 4
        self.expert_dim = expert_dim
        self.depth = depth
        self.global_agg = global_agg
        total_node_dim = expert_dim * 4

        # Shared embeddings
        self.node_embed = TriSourceNodeEmbed(SITE_FEAT_DIM, output_dim=total_node_dim)
        self.bessel = BesselBasis(num_radial=NUM_RADIAL, cutoff=CUTOFF,
                                  envelope_exponent=5, trainable=True)
        self.bcv = BondCharacterVector(output_dim=BCV_DIM)
        self.edge_embed = BCVConcatEdge(rbf_dim=NUM_RADIAL, bcv_dim=BCV_DIM,
                                         edge_dim=edge_dim)
        self.comp_state_proj = nn.Sequential(
            nn.Linear(total_node_dim, state_dim), nn.SiLU(),
            nn.Linear(state_dim, state_dim))

        # UQ-MoE blocks with DenseNet connectivity
        self.blocks = nn.ModuleList([
            UQMoEBlock(expert_dim, edge_dim, state_dim)
            for _ in range(depth)])

        # Dense transitions
        self.node_transitions = nn.ModuleList()
        self.edge_transitions = nn.ModuleList()
        self.state_transitions = nn.ModuleList()
        for i in range(1, depth):
            self.node_transitions.append(nn.Sequential(
                nn.Linear(total_node_dim * (i + 1), total_node_dim), nn.SiLU()))
            self.edge_transitions.append(nn.Sequential(
                nn.Linear(edge_dim * (i + 1), edge_dim), nn.SiLU()))
            self.state_transitions.append(nn.Sequential(
                nn.Linear(state_dim * (i + 1), state_dim), nn.SiLU()))

        # Per-expert prediction heads: each expert → scalar prediction
        self.expert_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(expert_dim, expert_dim // 2), nn.SiLU(),
                nn.Linear(expert_dim // 2, 1))
            for _ in range(4)])

        # Property-aware gating: graph representation → expert weights
        # Uses pooled node features from last layer as graph representation
        gate_dim = total_node_dim + state_dim
        self.gating = PropertyGating(gate_dim, num_experts=4)

        # Aleatoric uncertainty head: learned data noise
        self.aleatoric_head = nn.Sequential(
            nn.Linear(gate_dim, 64), nn.SiLU(),
            nn.Linear(64, 1), nn.Softplus())  # ensures σ²_ale > 0

    def forward(self, data):
        z, pos = data.z, data.pos
        ei, edge_attr, batch = data.edge_index, data.edge_attr, data.batch
        site_feat = data.site_feat
        src, dst = ei[0], ei[1]
        bs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        batch_edge = batch[ei[0]]
        angle_index = getattr(data, 'angle_index',
                              torch.zeros(2, 0, dtype=torch.long, device=z.device))

        # Shared embedding
        h = self.node_embed(z, site_feat)
        rbf = self.bessel(edge_attr)
        bcv = self.bcv(z[src], z[dst], edge_attr)
        d = edge_attr.squeeze(-1) if edge_attr.dim() > 1 else edge_attr
        en_vals = self.bcv.en[z.long()]
        en_s, en_d = en_vals[src], en_vals[dst]
        cov_s = self.bcv.cov_r[z.long()][src]
        cov_d = self.bcv.cov_r[z.long()][dst]
        r_sum = cov_s + cov_d + 1e-4
        ionicity = (en_s - en_d).abs() / 4.0
        bond_strain = ((d - r_sum) / r_sum).clamp(-3.0, 3.0)
        stiff_proxy = (en_s * en_d / (d * d + 1e-6)).clamp(max=5.0)
        physics_bypass = torch.stack([ionicity, bond_strain, stiff_proxy], dim=-1)
        e = self.edge_embed(rbf, bcv, physics_bypass)

        mean_h = scatter_mean(h, batch, dim_size=bs)
        state = self.comp_state_proj(mean_h)

        # Dense message passing
        list_h, list_e, list_s = [h], [e], [state]
        last_expert_h = None

        for i, block in enumerate(self.blocks):
            if i > 0:
                h_in = self.node_transitions[i-1](torch.cat(list_h, dim=-1))
                e_in = self.edge_transitions[i-1](torch.cat(list_e, dim=-1))
                s_in = self.state_transitions[i-1](torch.cat(list_s, dim=-1))
            else:
                h_in, e_in, s_in = h, e, state

            h_out, e_out, s_out, expert_h_list = block(
                h_in, e_in, s_in, pos, ei, angle_index,
                batch, batch_edge, bs)
            list_h.append(h_out)
            list_e.append(e_out)
            list_s.append(s_out)
            last_expert_h = expert_h_list  # keep last layer's per-expert features

        # Per-expert graph-level pooling and prediction
        D = self.expert_dim
        expert_preds = []
        for i, (h_exp, head) in enumerate(zip(last_expert_h, self.expert_heads)):
            # Pool expert node features to graph level
            h_graph = _scatter(h_exp, batch, bs, 'mean')  # (B, D)
            pred_i = head(h_graph)  # (B, 1)
            expert_preds.append(pred_i)

        mu_stack = torch.stack(expert_preds, dim=1)  # (B, 4, 1)

        # Gating: graph-level features → expert weights
        h_final = list_h[-1]
        graph_feat = torch.cat([
            _scatter(h_final, batch, bs, 'mean'),
            list_s[-1]
        ], dim=-1)  # (B, total_node_dim + state_dim)

        weights = self.gating(graph_feat)  # (B, 4)

        # Weighted mean prediction
        w = weights.unsqueeze(-1)  # (B, 4, 1)
        mu = (w * mu_stack).sum(dim=1)  # (B, 1)

        # Epistemic uncertainty: weighted variance of expert predictions
        var_epi = (w * (mu_stack - mu.unsqueeze(1)) ** 2).sum(dim=1)  # (B, 1)

        # Aleatoric uncertainty: learned data noise
        var_ale = self.aleatoric_head(graph_feat)  # (B, 1)

        # Total uncertainty
        var_total = var_epi + var_ale

        aux = {
            'expert_preds': mu_stack.squeeze(-1),   # (B, 4)
            'gating_weights': weights,               # (B, 4)
            'var_epi': var_epi.squeeze(-1),          # (B,)
            'var_ale': var_ale.squeeze(-1),           # (B,)
        }

        return mu, var_total, aux


class DualPathBlock(nn.Module):
    """Dual-path fusion: simple MLP conv + mHC conv with learnable gate."""

    def __init__(self, node_dim, edge_dim, state_dim, num_angle_basis):
        super().__init__()
        self.simple = DenseGNNConvOrig(node_dim, edge_dim, state_dim,
                                        local_agg='sum', global_agg='mean')
        self.complex = mHCFusionBlock(node_dim, edge_dim, state_dim, num_angle_basis)
        # Learnable gates per channel: 0=simple, 1=complex
        self.gate_n = nn.Parameter(torch.tensor(0.0))
        self.gate_e = nn.Parameter(torch.tensor(0.0))
        self.gate_s = nn.Parameter(torch.tensor(0.0))

    def forward(self, h, e, state, pos, edge_index, angle_index,
                batch, batch_edge, batch_size):
        # Simple path (MLP + sum aggregation)
        h_s, e_s, s_s = self.simple(h, e, state, pos, edge_index, angle_index,
                                     batch, batch_edge, batch_size)
        # Complex path (mHC: 3-body + cross-channel gating)
        h_c, e_c, s_c = self.complex(h, e, state, pos, edge_index, angle_index,
                                      batch, batch_edge, batch_size)
        # Learnable fusion
        gn = torch.sigmoid(self.gate_n)
        ge = torch.sigmoid(self.gate_e)
        gs = torch.sigmoid(self.gate_s)
        h_out = (1 - gn) * h_s + gn * h_c
        e_out = (1 - ge) * e_s + ge * e_c
        s_out = (1 - gs) * s_s + gs * s_c
        return h_out, e_out, s_out


# ---------------------------------------------------------------------------
# CompactFusionMoE: single model capturing diversity of 6-expert ensemble
# ---------------------------------------------------------------------------
#
# Architecture:
#   Shared: TriSourceNodeEmbed + BCVConcatEdge + trunk_depth × DualPathBlock
#   Head A (dense_orig, sum+mean): 2 blocks → mean pool → MLP → y_A
#   Head B (mHC, 3-body):         2 blocks → mean pool → MLP → y_B
#   Head C (dense_orig, sum+max): 2 blocks → mean pool → MLP → y_C
#   Gate: MLP(state + n_mean + e_mean → softmax(3)) → Σ w_k · y_k
#   Diversity: L += λ · cosine_sim(A, B, C) (minimize head similarity)
#
# ~1M params, ~1.5× inference time  vs  6 separate models × ~700K = 4.2M, 6× time

class CompactFusionMoE(nn.Module):
    """Compact single-model MoE replacing 6-expert ensemble.

    Captures ensemble diversity within one model via:
      1. Diverse head architectures (dense_orig vs mHC vs dense_orig+max)
      2. Diversity regularization (cosine similarity penalty between heads)
      3. Context-aware gating (learned per-sample mix weights)
    """

    def __init__(self, trunk_depth=4, head_depth=2):
        super().__init__()
        self.trunk_depth = trunk_depth
        self.head_depth = head_depth
        self.diversity_weight = 0.01
        self._last_head_feats = None  # cached for diversity_loss

        # --- Shared: node + edge embedding ---
        self.node_embed = TriSourceNodeEmbed(SITE_FEAT_DIM, output_dim=NODE_DIM)
        self.bessel = BesselBasis(num_radial=NUM_RADIAL, cutoff=CUTOFF,
                                  envelope_exponent=5, trainable=True)
        self.bcv = BondCharacterVector(output_dim=BCV_DIM)
        self.edge_embed = BCVConcatEdge(rbf_dim=NUM_RADIAL, bcv_dim=BCV_DIM,
                                        edge_dim=EDGE_DIM)
        self.comp_state_proj = nn.Sequential(
            nn.Linear(NODE_DIM, STATE_DIM), nn.SiLU(),
            nn.Linear(STATE_DIM, STATE_DIM))

        # --- Shared trunk: DualPathBlock × trunk_depth ---
        self.trunk = nn.ModuleList([
            DualPathBlock(NODE_DIM, EDGE_DIM, STATE_DIM, NUM_ANGLE_BASIS)
            for _ in range(trunk_depth)])

        # --- Head A: Dense-orig, sum local + mean global ---
        self.head_a = nn.ModuleList([
            DenseGNNConvOrig(NODE_DIM, EDGE_DIM, STATE_DIM,
                             local_agg='sum', global_agg='mean')
            for _ in range(head_depth)])

        # --- Head B: mHC with 3-body cross-channel ---
        self.head_b = nn.ModuleList([
            mHCFusionBlock(NODE_DIM, EDGE_DIM, STATE_DIM, NUM_ANGLE_BASIS)
            for _ in range(head_depth)])

        # --- Head C: Dense-orig, sum local + max global ---
        self.head_c = nn.ModuleList([
            DenseGNNConvOrig(NODE_DIM, EDGE_DIM, STATE_DIM,
                             local_agg='sum', global_agg='max')
            for _ in range(head_depth)])

        # --- Per-head readout: (node64 + edge64 + state32) → 64 → 1 ---
        readout_in = NODE_DIM + EDGE_DIM + STATE_DIM  # 160
        self.head_a_out = OutputMLP(in_dim=readout_in, hidden_dims=[64], out_dim=1)
        self.head_b_out = OutputMLP(in_dim=readout_in, hidden_dims=[64], out_dim=1)
        self.head_c_out = OutputMLP(in_dim=readout_in, hidden_dims=[64], out_dim=1)

        # --- Gate: context → softmax(3) ---
        gate_in = STATE_DIM + NODE_DIM + EDGE_DIM  # 160
        self.gate = nn.Sequential(
            nn.Linear(gate_in, 128), nn.SiLU(),
            nn.Linear(128, 3))

    def _embed(self, data):
        z, pos = data.z, data.pos
        ei, edge_attr, batch = data.edge_index, data.edge_attr, data.batch
        site_feat = data.site_feat
        angle_index = getattr(data, 'angle_index',
                              torch.zeros(2, 0, dtype=torch.long, device=z.device))
        src, dst = ei[0], ei[1]
        bs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        batch_edge = batch[ei[0]]

        h = self.node_embed(z, site_feat)
        rbf = self.bessel(edge_attr)
        bcv = self.bcv(z[src], z[dst], edge_attr)
        d = edge_attr.squeeze(-1) if edge_attr.dim() > 1 else edge_attr
        en_vals = self.bcv.en[z.long()]
        en_s, en_d = en_vals[src], en_vals[dst]
        cov_s = self.bcv.cov_r[z.long()][src]
        cov_d = self.bcv.cov_r[z.long()][dst]
        r_sum = cov_s + cov_d + 1e-4
        ionicity = (en_s - en_d).abs() / 4.0
        bond_strain = ((d - r_sum) / r_sum).clamp(-3.0, 3.0)
        stiff_proxy = (en_s * en_d / (d * d + 1e-6)).clamp(max=5.0)
        physics_bypass = torch.stack([ionicity, bond_strain, stiff_proxy], dim=-1)
        e = self.edge_embed(rbf, bcv, physics_bypass)

        mean_h = scatter_mean(h, batch, dim_size=bs)
        state = self.comp_state_proj(mean_h)
        return h, e, state, pos, ei, angle_index, batch, batch_edge, bs

    def _run_blocks(self, blocks, h, e, state, pos, ei, angle_index,
                    batch, batch_edge, bs):
        for block in blocks:
            h, e, state = block(h, e, state, pos, ei, angle_index,
                                batch, batch_edge, bs)
        return h, e, state

    def forward(self, data):
        h, e, state, pos, ei, angle_index, batch, batch_edge, bs = self._embed(data)

        # Shared trunk
        for block in self.trunk:
            h, e, state = block(h, e, state, pos, ei, angle_index,
                                batch, batch_edge, bs)

        # Trunk-level context for gate (computed before branching)
        n_trunk = scatter_mean(h, batch, dim_size=bs)
        e_trunk = scatter_mean(e, batch_edge, dim_size=bs)

        # Head A: dense_orig (sum + mean)
        h_a, e_a, s_a = self._run_blocks(self.head_a, h, e, state, pos, ei,
                                          angle_index, batch, batch_edge, bs)
        n_a = scatter_mean(h_a, batch, dim_size=bs)
        e_a_p = scatter_mean(e_a, batch_edge, dim_size=bs)
        y_a = self.head_a_out(torch.cat([n_a, e_a_p, s_a], dim=-1)).squeeze(-1)

        # Head B: mHC (3-body cross-channel)
        h_b, e_b, s_b = self._run_blocks(self.head_b, h, e, state, pos, ei,
                                          angle_index, batch, batch_edge, bs)
        n_b = scatter_mean(h_b, batch, dim_size=bs)
        e_b_p = scatter_mean(e_b, batch_edge, dim_size=bs)
        y_b = self.head_b_out(torch.cat([n_b, e_b_p, s_b], dim=-1)).squeeze(-1)

        # Head C: dense_orig (sum + max, captures extremes)
        h_c, e_c, s_c = self._run_blocks(self.head_c, h, e, state, pos, ei,
                                          angle_index, batch, batch_edge, bs)
        n_c = scatter_mean(h_c, batch, dim_size=bs)
        e_c_p = scatter_mean(e_c, batch_edge, dim_size=bs)
        y_c = self.head_c_out(torch.cat([n_c, e_c_p, s_c], dim=-1)).squeeze(-1)

        # Cache head node reprs for diversity loss
        self._last_head_feats = torch.stack([n_a, n_b, n_c], dim=1)  # (B, 3, 64)

        # Gate: context-aware mixing
        weights = torch.softmax(
            self.gate(torch.cat([state, n_trunk, e_trunk], dim=-1)), dim=-1)  # (B, 3)
        preds = torch.stack([y_a, y_b, y_c], dim=-1)  # (B, 3)
        return (weights * preds).sum(dim=-1, keepdim=True)

    def diversity_loss(self, data):
        """Cosine similarity between head representations — minimize for diversity."""
        if self._last_head_feats is None:
            return torch.tensor(0.0)
        pooled = self._last_head_feats  # (B, 3, 64)
        pooled = pooled / (pooled.norm(dim=-1, keepdim=True) + 1e-8)
        sim = torch.bmm(pooled, pooled.transpose(1, 2))  # (B, 3, 3)
        mask = ~torch.eye(3, device=sim.device, dtype=torch.bool)
        return sim[:, mask].mean()


class UniMatSMoE(nn.Module):
    """Unified sparse MoE with a shared expert library across Matbench tasks."""

    def __init__(self, task_name, trunk_depth=4, top_k=2):
        super().__init__()
        self.task_name = task_name
        self.top_k = top_k
        self.num_experts = 4
        self.task_names = list(TASKS.keys())
        self.task_to_idx = {name: i for i, name in enumerate(self.task_names)}
        self.task_idx = self.task_to_idx.get(task_name, 0)
        self.diversity_weight = 0.01
        self._last_expert_hidden = None

        self.node_embed = TriSourceNodeEmbed(SITE_FEAT_DIM, output_dim=NODE_DIM)
        self.bessel = BesselBasis(num_radial=NUM_RADIAL, cutoff=CUTOFF,
                                  envelope_exponent=5, trainable=True)
        self.bcv = BondCharacterVector(output_dim=BCV_DIM)
        self.edge_embed = BCVConcatEdge(rbf_dim=NUM_RADIAL, bcv_dim=BCV_DIM,
                                        edge_dim=EDGE_DIM)
        self.comp_state_proj = nn.Sequential(
            nn.Linear(NODE_DIM, STATE_DIM), nn.SiLU(),
            nn.Linear(STATE_DIM, STATE_DIM))
        self.task_embed = nn.Embedding(len(self.task_names), 16)
        self.role_proj = nn.Sequential(
            nn.Linear(3, NODE_DIM), nn.SiLU(),
            nn.Linear(NODE_DIM, NODE_DIM))
        self.desc_proj = nn.Sequential(
            nn.Linear(PEROV_DESC_DIM, STATE_DIM), nn.SiLU(),
            nn.Linear(STATE_DIM, STATE_DIM))
        self.angle_basis = FourierAngleBasis(num_basis=NUM_ANGLE_BASIS)

        self.trunk = nn.ModuleList([
            DualPathBlock(NODE_DIM, EDGE_DIM, STATE_DIM, NUM_ANGLE_BASIS)
            for _ in range(trunk_depth)
        ])

        hidden_dim = 96
        self.local_encoder = nn.Sequential(
            nn.Linear(NODE_DIM + EDGE_DIM + STATE_DIM + 16, 128), nn.SiLU(),
            nn.Linear(128, hidden_dim), nn.SiLU())
        self.angle_encoder = nn.Sequential(
            nn.Linear(NUM_ANGLE_BASIS + EDGE_DIM + 4, 128), nn.SiLU(),
            nn.Linear(128, hidden_dim), nn.SiLU())
        self.comp_encoder = nn.Sequential(
            nn.Linear(NODE_DIM * 3 + EDGE_DIM + STATE_DIM + PEROV_DESC_DIM + 16, 160), nn.SiLU(),
            nn.Linear(160, hidden_dim), nn.SiLU())
        self.extreme_encoder = nn.Sequential(
            nn.Linear(NODE_DIM + EDGE_DIM + STATE_DIM + 16, 128), nn.SiLU(),
            nn.Linear(128, hidden_dim), nn.SiLU())

        self.local_head = nn.Linear(hidden_dim, 1)
        self.angle_head = nn.Linear(hidden_dim, 1)
        self.comp_head = nn.Linear(hidden_dim, 1)
        self.extreme_head = nn.Linear(hidden_dim, 1)

        gate_in = STATE_DIM + NODE_DIM * 2 + EDGE_DIM + PEROV_DESC_DIM + 16
        self.gate = nn.Sequential(
            nn.Linear(gate_in, 128), nn.SiLU(),
            nn.Linear(128, self.num_experts))

    def _topk_weights(self, scores):
        if self.top_k >= self.num_experts:
            return torch.softmax(scores, dim=-1)
        top_vals, top_idx = scores.topk(self.top_k, dim=-1)
        masked = torch.full_like(scores, -1e9)
        masked.scatter_(1, top_idx, top_vals)
        return torch.softmax(masked, dim=-1)

    def _pool_roles(self, h, batch, role_feat, bs):
        role_counts = scatter_sum(role_feat, batch, dim_size=bs).clamp(min=1.0)
        pools = []
        for idx in range(3):
            weighted = h * role_feat[:, idx:idx+1]
            pools.append(scatter_sum(weighted, batch, dim_size=bs) / role_counts[:, idx:idx+1])
        return pools

    def _angle_graph(self, pos, edge_index, angle_index, e, batch_edge, bs):
        if angle_index.shape[1] == 0:
            return torch.zeros(bs, 96, device=pos.device)
        src, dst = edge_index[0], edge_index[1]
        vec = pos[dst] - pos[src]
        va = vec[angle_index[0]]
        vb = vec[angle_index[1]]
        cosang = (va * vb).sum(dim=-1) / (va.norm(dim=-1) * vb.norm(dim=-1) + 1e-8)
        ang = torch.acos(cosang.clamp(-0.999999, 0.999999))
        pair = torch.cat([
            self.angle_basis(ang.unsqueeze(-1)),
            e[angle_index[0]],
            cosang.unsqueeze(-1),
            torch.sin(ang).unsqueeze(-1),
            torch.cos(ang).unsqueeze(-1),
            cosang.abs().unsqueeze(-1),
        ], dim=-1)
        edge_dir = self.angle_encoder(pair)
        edge_dir = scatter_mean(edge_dir, angle_index[0], dim_size=e.size(0))
        return scatter_mean(edge_dir, batch_edge, dim_size=bs)

    def forward(self, data):
        z, pos = data.z, data.pos
        ei, edge_attr, batch = data.edge_index, data.edge_attr, data.batch
        site_feat = data.site_feat
        src, dst = ei[0], ei[1]
        bs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        batch_edge = batch[src]
        angle_index = getattr(data, 'angle_index',
                              torch.zeros(2, 0, dtype=torch.long, device=z.device))
        role_feat = getattr(data, 'role_feat',
                            torch.zeros(z.size(0), 3, device=z.device))
        global_desc = getattr(data, 'global_desc',
                              torch.zeros(bs, PEROV_DESC_DIM, device=z.device))
        if global_desc.dim() == 1:
            global_desc = global_desc.unsqueeze(0)
        if global_desc.size(0) == 1 and bs > 1:
            global_desc = global_desc.expand(bs, -1)
        task_emb = self.task_embed.weight[self.task_idx].unsqueeze(0).expand(bs, -1)

        h = self.node_embed(z, site_feat) + self.role_proj(role_feat)
        rbf = self.bessel(edge_attr)
        bcv = self.bcv(z[src], z[dst], edge_attr)
        d = edge_attr.squeeze(-1) if edge_attr.dim() > 1 else edge_attr
        en_vals = self.bcv.en[z.long()]
        en_s, en_d = en_vals[src], en_vals[dst]
        cov_s = self.bcv.cov_r[z.long()][src]
        cov_d = self.bcv.cov_r[z.long()][dst]
        r_sum = cov_s + cov_d + 1e-4
        ionicity = (en_s - en_d).abs() / 4.0
        bond_strain = ((d - r_sum) / r_sum).clamp(-3.0, 3.0)
        stiff_proxy = (en_s * en_d / (d * d + 1e-6)).clamp(max=5.0)
        physics_bypass = torch.stack([ionicity, bond_strain, stiff_proxy], dim=-1)
        e = self.edge_embed(rbf, bcv, physics_bypass)

        mean_h = scatter_mean(h, batch, dim_size=bs)
        state = self.comp_state_proj(mean_h) + self.desc_proj(global_desc)

        for block in self.trunk:
            h, e, state = block(h, e, state, pos, ei, angle_index, batch, batch_edge, bs)

        n_mean = _scatter(h, batch, bs, 'mean')
        n_max = _scatter(h, batch, bs, 'max')
        e_mean = _scatter(e, batch_edge, bs, 'mean')
        e_max = _scatter(e, batch_edge, bs, 'max')
        role_a, role_b, role_x = self._pool_roles(h, batch, role_feat, bs)
        angle_h = self._angle_graph(pos, ei, angle_index, e, batch_edge, bs)

        local_h = self.local_encoder(torch.cat([n_mean, e_mean, state, task_emb], dim=-1))
        comp_h = self.comp_encoder(torch.cat([role_a, role_b, role_x, e_mean, state, global_desc, task_emb], dim=-1))
        extreme_h = self.extreme_encoder(torch.cat([n_max, e_max, state, task_emb], dim=-1))

        hidden = torch.stack([local_h, angle_h, comp_h, extreme_h], dim=1)
        preds = torch.stack([
            self.local_head(local_h).squeeze(-1),
            self.angle_head(angle_h).squeeze(-1),
            self.comp_head(comp_h).squeeze(-1),
            self.extreme_head(extreme_h).squeeze(-1),
        ], dim=-1)
        gate_in = torch.cat([state, n_mean, n_max, e_mean, global_desc, task_emb], dim=-1)
        weights = self._topk_weights(self.gate(gate_in))
        self._last_expert_hidden = hidden
        return (weights * preds).sum(dim=-1, keepdim=True)

    def diversity_loss(self, data):
        if self._last_expert_hidden is None:
            return torch.tensor(0.0, device=self.task_embed.weight.device)
        pooled = self._last_expert_hidden
        pooled = pooled / (pooled.norm(dim=-1, keepdim=True) + 1e-8)
        sim = torch.bmm(pooled, pooled.transpose(1, 2))
        mask = ~torch.eye(self.num_experts, device=sim.device, dtype=torch.bool)
        return sim[:, mask].mean()


class UniMatSMoEV2(UniMatSMoE):
    """UniMat-SMoE v2 with task/regime-aware routing."""

    def __init__(self, task_name, trunk_depth=4, top_k=2):
        super().__init__(task_name=task_name, trunk_depth=trunk_depth, top_k=top_k)
        self.task_gate_bias = nn.Embedding(len(self.task_names), self.num_experts)
        regime_in = STATE_DIM + NODE_DIM * 2 + EDGE_DIM * 2 + PEROV_DESC_DIM + 16 + EDGE_DIM * 2
        self.regime_encoder = nn.Sequential(
            nn.Linear(regime_in, 160), nn.SiLU(),
            nn.Linear(160, 96), nn.SiLU())
        self.regime_to_gate = nn.Sequential(
            nn.Linear(96, 64), nn.SiLU(),
            nn.Linear(64, self.num_experts))
        self.comp_residual = nn.Sequential(
            nn.Linear(hidden_dim := 96, 64), nn.SiLU(),
            nn.Linear(64, 1))
        self.extreme_residual = nn.Sequential(
            nn.Linear(hidden_dim, 64), nn.SiLU(),
            nn.Linear(64, 1))

    def forward(self, data):
        z, pos = data.z, data.pos
        ei, edge_attr, batch = data.edge_index, data.edge_attr, data.batch
        site_feat = data.site_feat
        src, dst = ei[0], ei[1]
        bs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        batch_edge = batch[src]
        angle_index = getattr(data, 'angle_index',
                              torch.zeros(2, 0, dtype=torch.long, device=z.device))
        role_feat = getattr(data, 'role_feat',
                            torch.zeros(z.size(0), 3, device=z.device))
        global_desc = getattr(data, 'global_desc',
                              torch.zeros(bs, PEROV_DESC_DIM, device=z.device))
        if global_desc.dim() == 1:
            global_desc = global_desc.unsqueeze(0)
        if global_desc.size(0) == 1 and bs > 1:
            global_desc = global_desc.expand(bs, -1)
        task_emb = self.task_embed.weight[self.task_idx].unsqueeze(0).expand(bs, -1)

        h = self.node_embed(z, site_feat) + self.role_proj(role_feat)
        rbf = self.bessel(edge_attr)
        bcv = self.bcv(z[src], z[dst], edge_attr)
        d = edge_attr.squeeze(-1) if edge_attr.dim() > 1 else edge_attr
        en_vals = self.bcv.en[z.long()]
        en_s, en_d = en_vals[src], en_vals[dst]
        cov_s = self.bcv.cov_r[z.long()][src]
        cov_d = self.bcv.cov_r[z.long()][dst]
        r_sum = cov_s + cov_d + 1e-4
        ionicity = (en_s - en_d).abs() / 4.0
        bond_strain = ((d - r_sum) / r_sum).clamp(-3.0, 3.0)
        stiff_proxy = (en_s * en_d / (d * d + 1e-6)).clamp(max=5.0)
        physics_bypass = torch.stack([ionicity, bond_strain, stiff_proxy], dim=-1)
        e = self.edge_embed(rbf, bcv, physics_bypass)

        mean_h = scatter_mean(h, batch, dim_size=bs)
        state = self.comp_state_proj(mean_h) + self.desc_proj(global_desc)

        for block in self.trunk:
            h, e, state = block(h, e, state, pos, ei, angle_index, batch, batch_edge, bs)

        n_mean = _scatter(h, batch, bs, 'mean')
        n_max = _scatter(h, batch, bs, 'max')
        e_mean = _scatter(e, batch_edge, bs, 'mean')
        e_max = _scatter(e, batch_edge, bs, 'max')
        role_a, role_b, role_x = self._pool_roles(h, batch, role_feat, bs)
        angle_h = self._angle_graph(pos, ei, angle_index, e, batch_edge, bs)

        local_h = self.local_encoder(torch.cat([n_mean, e_mean, state, task_emb], dim=-1))
        comp_h = self.comp_encoder(torch.cat([role_a, role_b, role_x, e_mean, state, global_desc, task_emb], dim=-1))
        extreme_h = self.extreme_encoder(torch.cat([n_max, e_max, state, task_emb], dim=-1))

        preds = torch.stack([
            self.local_head(local_h).squeeze(-1),
            self.angle_head(angle_h).squeeze(-1),
            self.comp_head(comp_h).squeeze(-1) + self.comp_residual(comp_h).squeeze(-1),
            self.extreme_head(extreme_h).squeeze(-1) + self.extreme_residual(extreme_h).squeeze(-1),
        ], dim=-1)
        hidden = torch.stack([local_h, angle_h, comp_h, extreme_h], dim=1)

        regime_feat = self.regime_encoder(torch.cat([
            state, n_mean, n_max, e_mean, e_max,
            global_desc, task_emb,
            (n_max - n_mean).abs(), (e_max - e_mean).abs()
        ], dim=-1))
        gate_base = self.gate(torch.cat([state, n_mean, n_max, e_mean, global_desc, task_emb], dim=-1))
        gate_bias = self.task_gate_bias.weight[self.task_idx].unsqueeze(0).expand(bs, -1)
        gate_scores = gate_base + gate_bias + self.regime_to_gate(regime_feat)
        weights = self._topk_weights(gate_scores)
        self._last_expert_hidden = hidden
        return (weights * preds).sum(dim=-1, keepdim=True)


class HierarchicalSparseExpertSystem(nn.Module):
    """Semi-shared expert system: shared embeddings, expert-specific trunks, unified router."""

    def __init__(self, task_name, top_k=2):
        super().__init__()
        self.task_name = task_name
        self.top_k = top_k
        self.num_experts = 4
        self.task_names = list(TASKS.keys())
        self.task_to_idx = {name: i for i, name in enumerate(self.task_names)}
        self.task_idx = self.task_to_idx.get(task_name, 0)
        self.diversity_weight = 0.01
        self._last_expert_hidden = None

        self.node_embed = TriSourceNodeEmbed(SITE_FEAT_DIM, output_dim=NODE_DIM)
        self.bessel = BesselBasis(num_radial=NUM_RADIAL, cutoff=CUTOFF,
                                  envelope_exponent=5, trainable=True)
        self.bcv = BondCharacterVector(output_dim=BCV_DIM)
        self.edge_embed = BCVConcatEdge(rbf_dim=NUM_RADIAL, bcv_dim=BCV_DIM,
                                        edge_dim=EDGE_DIM)
        self.comp_state_proj = nn.Sequential(
            nn.Linear(NODE_DIM, STATE_DIM), nn.SiLU(),
            nn.Linear(STATE_DIM, STATE_DIM))
        self.task_embed = nn.Embedding(len(self.task_names), 16)
        self.role_proj = nn.Sequential(
            nn.Linear(3, NODE_DIM), nn.SiLU(),
            nn.Linear(NODE_DIM, NODE_DIM))
        self.desc_proj = nn.Sequential(
            nn.Linear(PEROV_DESC_DIM, STATE_DIM), nn.SiLU(),
            nn.Linear(STATE_DIM, STATE_DIM))
        self.angle_basis = FourierAngleBasis(num_basis=NUM_ANGLE_BASIS)

        self.local_blocks = nn.ModuleList([
            DenseGNNConvOrig(NODE_DIM, EDGE_DIM, STATE_DIM, local_agg='sum', global_agg='mean')
            for _ in range(3)
        ])
        self.angle_blocks = nn.ModuleList([
            mHCFusionBlock(NODE_DIM, EDGE_DIM, STATE_DIM, NUM_ANGLE_BASIS)
            for _ in range(3)
        ])
        self.comp_blocks = nn.ModuleList([
            DenseGNNConvOrig(NODE_DIM, EDGE_DIM, STATE_DIM, local_agg='mean', global_agg='mean')
            for _ in range(3)
        ])
        self.extreme_blocks = nn.ModuleList([
            DenseGNNConvOrig(NODE_DIM, EDGE_DIM, STATE_DIM, local_agg='sum', global_agg='max')
            for _ in range(3)
        ])

        hidden_dim = 96
        self.local_encoder = nn.Sequential(
            nn.Linear(NODE_DIM + EDGE_DIM + STATE_DIM + 16, 128), nn.SiLU(),
            nn.Linear(128, hidden_dim), nn.SiLU())
        self.angle_encoder = nn.Sequential(
            nn.Linear(NODE_DIM + EDGE_DIM + STATE_DIM + NUM_ANGLE_BASIS + 4 + 16, 160), nn.SiLU(),
            nn.Linear(160, hidden_dim), nn.SiLU())
        self.comp_encoder = nn.Sequential(
            nn.Linear(NODE_DIM * 3 + EDGE_DIM + STATE_DIM + PEROV_DESC_DIM + 16, 160), nn.SiLU(),
            nn.Linear(160, hidden_dim), nn.SiLU())
        self.extreme_encoder = nn.Sequential(
            nn.Linear(NODE_DIM + EDGE_DIM + STATE_DIM + 16, 128), nn.SiLU(),
            nn.Linear(128, hidden_dim), nn.SiLU())

        self.local_head = nn.Linear(hidden_dim, 1)
        self.angle_head = nn.Linear(hidden_dim, 1)
        self.comp_head = nn.Linear(hidden_dim, 1)
        self.extreme_head = nn.Linear(hidden_dim, 1)

        gate_in = STATE_DIM + NODE_DIM * 2 + EDGE_DIM * 2 + PEROV_DESC_DIM + 16
        self.gate = nn.Sequential(
            nn.Linear(gate_in, 160), nn.SiLU(),
            nn.Linear(160, self.num_experts))
        self.task_gate_bias = nn.Embedding(len(self.task_names), self.num_experts)

    def _topk_weights(self, scores):
        if self.top_k >= self.num_experts:
            return torch.softmax(scores, dim=-1)
        top_vals, top_idx = scores.topk(self.top_k, dim=-1)
        masked = torch.full_like(scores, -1e9)
        masked.scatter_(1, top_idx, top_vals)
        return torch.softmax(masked, dim=-1)

    def _pool_roles(self, h, batch, role_feat, bs):
        role_counts = scatter_sum(role_feat, batch, dim_size=bs).clamp(min=1.0)
        pools = []
        for idx in range(3):
            weighted = h * role_feat[:, idx:idx+1]
            pools.append(scatter_sum(weighted, batch, dim_size=bs) / role_counts[:, idx:idx+1])
        return pools

    def _run_blocks(self, blocks, h, e, state, pos, ei, angle_index, batch, batch_edge, bs):
        for block in blocks:
            h, e, state = block(h, e, state, pos, ei, angle_index, batch, batch_edge, bs)
        return h, e, state

    def _angle_graph_feat(self, pos, edge_index, angle_index, e, batch_edge, bs):
        if angle_index.shape[1] == 0:
            return torch.zeros(bs, NUM_ANGLE_BASIS + 4, device=pos.device)
        src, dst = edge_index[0], edge_index[1]
        vec = pos[dst] - pos[src]
        va = vec[angle_index[0]]
        vb = vec[angle_index[1]]
        cosang = (va * vb).sum(dim=-1) / (va.norm(dim=-1) * vb.norm(dim=-1) + 1e-8)
        ang = torch.acos(cosang.clamp(-0.999999, 0.999999))
        feat = torch.cat([
            self.angle_basis(ang.unsqueeze(-1)),
            cosang.unsqueeze(-1),
            torch.sin(ang).unsqueeze(-1),
            torch.cos(ang).unsqueeze(-1),
            cosang.abs().unsqueeze(-1),
        ], dim=-1)
        edge_feat = scatter_mean(feat, angle_index[0], dim_size=e.size(0))
        return scatter_mean(edge_feat, batch_edge, dim_size=bs)

    def forward(self, data):
        z, pos = data.z, data.pos
        ei, edge_attr, batch = data.edge_index, data.edge_attr, data.batch
        site_feat = data.site_feat
        src, dst = ei[0], ei[1]
        bs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        batch_edge = batch[src]
        angle_index = getattr(data, 'angle_index',
                              torch.zeros(2, 0, dtype=torch.long, device=z.device))
        role_feat = getattr(data, 'role_feat',
                            torch.zeros(z.size(0), 3, device=z.device))
        global_desc = getattr(data, 'global_desc',
                              torch.zeros(bs, PEROV_DESC_DIM, device=z.device))
        if global_desc.dim() == 1:
            global_desc = global_desc.unsqueeze(0)
        if global_desc.size(0) == 1 and bs > 1:
            global_desc = global_desc.expand(bs, -1)
        task_emb = self.task_embed.weight[self.task_idx].unsqueeze(0).expand(bs, -1)

        h0 = self.node_embed(z, site_feat) + self.role_proj(role_feat)
        rbf = self.bessel(edge_attr)
        bcv = self.bcv(z[src], z[dst], edge_attr)
        d = edge_attr.squeeze(-1) if edge_attr.dim() > 1 else edge_attr
        en_vals = self.bcv.en[z.long()]
        en_s, en_d = en_vals[src], en_vals[dst]
        cov_s = self.bcv.cov_r[z.long()][src]
        cov_d = self.bcv.cov_r[z.long()][dst]
        r_sum = cov_s + cov_d + 1e-4
        ionicity = (en_s - en_d).abs() / 4.0
        bond_strain = ((d - r_sum) / r_sum).clamp(-3.0, 3.0)
        stiff_proxy = (en_s * en_d / (d * d + 1e-6)).clamp(max=5.0)
        physics_bypass = torch.stack([ionicity, bond_strain, stiff_proxy], dim=-1)
        e0 = self.edge_embed(rbf, bcv, physics_bypass)
        mean_h = scatter_mean(h0, batch, dim_size=bs)
        state0 = self.comp_state_proj(mean_h) + self.desc_proj(global_desc)

        h_l, e_l, s_l = self._run_blocks(self.local_blocks, h0.clone(), e0.clone(), state0.clone(), pos, ei, angle_index, batch, batch_edge, bs)
        h_a, e_a, s_a = self._run_blocks(self.angle_blocks, h0.clone(), e0.clone(), state0.clone(), pos, ei, angle_index, batch, batch_edge, bs)
        h_c, e_c, s_c = self._run_blocks(self.comp_blocks, h0.clone(), e0.clone(), state0.clone(), pos, ei, angle_index, batch, batch_edge, bs)
        h_x, e_x, s_x = self._run_blocks(self.extreme_blocks, h0.clone(), e0.clone(), state0.clone(), pos, ei, angle_index, batch, batch_edge, bs)

        role_a, role_b, role_x = self._pool_roles(h_c, batch, role_feat, bs)
        angle_graph = self._angle_graph_feat(pos, ei, angle_index, e_a, batch_edge, bs)

        local_h = self.local_encoder(torch.cat([_scatter(h_l, batch, bs, 'mean'), _scatter(e_l, batch_edge, bs, 'mean'), s_l, task_emb], dim=-1))
        angle_h = self.angle_encoder(torch.cat([_scatter(h_a, batch, bs, 'mean'), _scatter(e_a, batch_edge, bs, 'mean'), s_a, angle_graph, task_emb], dim=-1))
        comp_h = self.comp_encoder(torch.cat([role_a, role_b, role_x, _scatter(e_c, batch_edge, bs, 'mean'), s_c, global_desc, task_emb], dim=-1))
        extreme_h = self.extreme_encoder(torch.cat([_scatter(h_x, batch, bs, 'max'), _scatter(e_x, batch_edge, bs, 'max'), s_x, task_emb], dim=-1))

        preds = torch.stack([
            self.local_head(local_h).squeeze(-1),
            self.angle_head(angle_h).squeeze(-1),
            self.comp_head(comp_h).squeeze(-1),
            self.extreme_head(extreme_h).squeeze(-1),
        ], dim=-1)
        hidden = torch.stack([local_h, angle_h, comp_h, extreme_h], dim=1)

        gate_in = torch.cat([
            state0,
            _scatter(h0, batch, bs, 'mean'),
            _scatter(h0, batch, bs, 'max'),
            _scatter(e0, batch_edge, bs, 'mean'),
            _scatter(e0, batch_edge, bs, 'max'),
            global_desc,
            task_emb,
        ], dim=-1)
        gate_scores = self.gate(gate_in) + self.task_gate_bias.weight[self.task_idx].unsqueeze(0).expand(bs, -1)
        weights = self._topk_weights(gate_scores)
        self._last_expert_hidden = hidden
        return (weights * preds).sum(dim=-1, keepdim=True)

    def diversity_loss(self, data):
        if self._last_expert_hidden is None:
            return torch.tensor(0.0, device=self.task_embed.weight.device)
        pooled = self._last_expert_hidden
        pooled = pooled / (pooled.norm(dim=-1, keepdim=True) + 1e-8)
        sim = torch.bmm(pooled, pooled.transpose(1, 2))
        mask = ~torch.eye(self.num_experts, device=sim.device, dtype=torch.bool)
        return sim[:, mask].mean()


class HierarchicalSparseExpertSystemV2(nn.Module):
    """Semi-shared sparse expert system with family-aligned expert bodies and regime-aware routing."""

    def __init__(self, task_name, top_k=2):
        super().__init__()
        self.task_name = task_name
        self.top_k = top_k
        self.num_experts = 4
        self.task_names = list(TASKS.keys())
        self.task_to_idx = {name: i for i, name in enumerate(self.task_names)}
        self.task_idx = self.task_to_idx.get(task_name, 0)
        self.diversity_weight = 0.01
        self._last_expert_hidden = None

        self.base_node_embed = TriSourceNodeEmbed(SITE_FEAT_DIM, output_dim=NODE_DIM)
        self.base_bessel = BesselBasis(num_radial=NUM_RADIAL, cutoff=CUTOFF,
                                       envelope_exponent=5, trainable=True)
        self.base_bcv = BondCharacterVector(output_dim=BCV_DIM)
        self.task_embed = nn.Embedding(len(self.task_names), 16)
        self.role_proj = nn.Sequential(
            nn.Linear(3, NODE_DIM), nn.SiLU(),
            nn.Linear(NODE_DIM, NODE_DIM))
        self.desc_proj = nn.Sequential(
            nn.Linear(PEROV_DESC_DIM, STATE_DIM), nn.SiLU(),
            nn.Linear(STATE_DIM, STATE_DIM))
        self.angle_basis = FourierAngleBasis(num_basis=NUM_ANGLE_BASIS)

        self.node_expert_proj = nn.ModuleList([
            nn.Sequential(nn.Linear(NODE_DIM, NODE_DIM), nn.SiLU(), nn.Linear(NODE_DIM, NODE_DIM))
            for _ in range(self.num_experts)
        ])
        self.edge_expert_proj = nn.ModuleList([
            BCVConcatEdge(rbf_dim=NUM_RADIAL, bcv_dim=BCV_DIM, edge_dim=EDGE_DIM)
            for _ in range(self.num_experts)
        ])
        self.state_expert_proj = nn.ModuleList([
            nn.Sequential(nn.Linear(NODE_DIM + PEROV_DESC_DIM, STATE_DIM), nn.SiLU(), nn.Linear(STATE_DIM, STATE_DIM))
            for _ in range(self.num_experts)
        ])

        self.dense_blocks = nn.ModuleList([
            DenseGNNConvOrig(NODE_DIM, EDGE_DIM, STATE_DIM, local_agg='sum', global_agg='mean')
            for _ in range(2)
        ])
        self.multiagg_phys_proj = nn.Sequential(
            nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, 32))
        self.multiagg_blocks = nn.ModuleList([
            MultiAggV2Conv(node_dim=NODE_DIM, edge_dim=EDGE_DIM, state_dim=STATE_DIM, phys_dim=32)
            for _ in range(2)
        ])
        self.angle_blocks = nn.ModuleList([
            mHCFusionBlock(NODE_DIM, EDGE_DIM, STATE_DIM, NUM_ANGLE_BASIS)
            for _ in range(2)
        ])
        self.comp_blocks = nn.ModuleList([
            DenseGNNConvOrig(NODE_DIM, EDGE_DIM, STATE_DIM, local_agg='mean', global_agg='mean')
            for _ in range(2)
        ])

        hidden_dim = 96
        self.dense_encoder = nn.Sequential(
            nn.Linear(NODE_DIM * 2 + EDGE_DIM + STATE_DIM + 16, 160), nn.SiLU(),
            nn.Linear(160, hidden_dim), nn.SiLU())
        self.multiagg_encoder = nn.Sequential(
            nn.Linear(NODE_DIM * 2 + EDGE_DIM * 2 + STATE_DIM + 16, 192), nn.SiLU(),
            nn.Linear(192, hidden_dim), nn.SiLU())
        self.angle_encoder = nn.Sequential(
            nn.Linear(NODE_DIM + EDGE_DIM + STATE_DIM + NUM_ANGLE_BASIS + 4 + 16, 160), nn.SiLU(),
            nn.Linear(160, hidden_dim), nn.SiLU())
        self.comp_encoder = nn.Sequential(
            nn.Linear(NODE_DIM * 3 + EDGE_DIM + STATE_DIM + PEROV_DESC_DIM + 16, 160), nn.SiLU(),
            nn.Linear(160, hidden_dim), nn.SiLU())

        self.dense_head = nn.Linear(hidden_dim, 1)
        self.multiagg_head = nn.Linear(hidden_dim, 1)
        self.angle_head = nn.Linear(hidden_dim, 1)
        self.comp_head = nn.Linear(hidden_dim, 1)

        gate_in = STATE_DIM + NODE_DIM * 2 + EDGE_DIM * 2 + PEROV_DESC_DIM + 16 + 8
        self.task_gate = nn.Sequential(
            nn.Linear(16 + PEROV_DESC_DIM, 64), nn.SiLU(),
            nn.Linear(64, self.num_experts))
        self.regime_encoder = nn.Sequential(
            nn.Linear(gate_in, 192), nn.SiLU(),
            nn.Linear(192, 96), nn.SiLU())
        self.regime_gate = nn.Linear(96, self.num_experts)
        self.task_gate_bias = nn.Embedding(len(self.task_names), self.num_experts)
        self.router_temp = nn.Parameter(torch.tensor(1.0))

    def _topk_weights(self, scores):
        scores = scores / self.router_temp.clamp(min=0.5, max=2.0)
        if self.top_k >= self.num_experts:
            return torch.softmax(scores, dim=-1)
        top_vals, top_idx = scores.topk(self.top_k, dim=-1)
        masked = torch.full_like(scores, -1e9)
        masked.scatter_(1, top_idx, top_vals)
        return torch.softmax(masked, dim=-1)

    def _pool_roles(self, h, batch, role_feat, bs):
        role_counts = scatter_sum(role_feat, batch, dim_size=bs).clamp(min=1.0)
        pools = []
        for idx in range(3):
            weighted = h * role_feat[:, idx:idx+1]
            pools.append(scatter_sum(weighted, batch, dim_size=bs) / role_counts[:, idx:idx+1])
        return pools

    def _run_blocks(self, blocks, h, e, state, pos, ei, angle_index, batch, batch_edge, bs):
        for block in blocks:
            h, e, state = block(h, e, state, pos, ei, angle_index, batch, batch_edge, bs)
        return h, e, state

    def _angle_graph_feat(self, pos, edge_index, angle_index, e, batch_edge, bs):
        if angle_index.shape[1] == 0:
            return torch.zeros(bs, NUM_ANGLE_BASIS + 4, device=pos.device)
        src, dst = edge_index[0], edge_index[1]
        vec = pos[dst] - pos[src]
        va = vec[angle_index[0]]
        vb = vec[angle_index[1]]
        cosang = (va * vb).sum(dim=-1) / (va.norm(dim=-1) * vb.norm(dim=-1) + 1e-8)
        ang = torch.acos(cosang.clamp(-0.999999, 0.999999))
        feat = torch.cat([
            self.angle_basis(ang.unsqueeze(-1)),
            cosang.unsqueeze(-1),
            torch.sin(ang).unsqueeze(-1),
            torch.cos(ang).unsqueeze(-1),
            cosang.abs().unsqueeze(-1),
        ], dim=-1)
        edge_feat = scatter_mean(feat, angle_index[0], dim_size=e.size(0))
        return scatter_mean(edge_feat, batch_edge, dim_size=bs)

    def forward(self, data):
        z, pos = data.z, data.pos
        ei, edge_attr, batch = data.edge_index, data.edge_attr, data.batch
        site_feat = data.site_feat
        src, dst = ei[0], ei[1]
        bs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        batch_edge = batch[src]
        angle_index = getattr(data, 'angle_index',
                              torch.zeros(2, 0, dtype=torch.long, device=z.device))
        role_feat = getattr(data, 'role_feat',
                            torch.zeros(z.size(0), 3, device=z.device))
        global_desc = getattr(data, 'global_desc',
                              torch.zeros(bs, PEROV_DESC_DIM, device=z.device))
        if global_desc.dim() == 1:
            global_desc = global_desc.unsqueeze(0)
        if global_desc.size(0) == 1 and bs > 1:
            global_desc = global_desc.expand(bs, -1)
        task_emb = self.task_embed.weight[self.task_idx].unsqueeze(0).expand(bs, -1)

        h_base = self.base_node_embed(z, site_feat) + self.role_proj(role_feat)
        rbf = self.base_bessel(edge_attr)
        bcv = self.base_bcv(z[src], z[dst], edge_attr)
        d = edge_attr.squeeze(-1) if edge_attr.dim() > 1 else edge_attr
        en_vals = self.base_bcv.en[z.long()]
        en_s, en_d = en_vals[src], en_vals[dst]
        cov_s = self.base_bcv.cov_r[z.long()][src]
        cov_d = self.base_bcv.cov_r[z.long()][dst]
        r_sum = cov_s + cov_d + 1e-4
        ionicity = (en_s - en_d).abs() / 4.0
        bond_strain = ((d - r_sum) / r_sum).clamp(-3.0, 3.0)
        stiff_proxy = (en_s * en_d / (d * d + 1e-6)).clamp(max=5.0)
        physics_bypass = torch.stack([ionicity, bond_strain, stiff_proxy], dim=-1)

        base_mean_h = scatter_mean(h_base, batch, dim_size=bs)
        state_seed = torch.cat([base_mean_h, global_desc], dim=-1)

        expert_nodes, expert_edges, expert_states = [], [], []
        for idx in range(self.num_experts):
            h0 = self.node_expert_proj[idx](h_base)
            e0 = self.edge_expert_proj[idx](rbf, bcv, physics_bypass)
            s0 = self.state_expert_proj[idx](state_seed)
            expert_nodes.append(h0)
            expert_edges.append(e0)
            expert_states.append(s0)

        h_d, e_d, s_d = self._run_blocks(self.dense_blocks, expert_nodes[0], expert_edges[0], expert_states[0], pos, ei, angle_index, batch, batch_edge, bs)
        h_m, e_m, s_m = expert_nodes[1], expert_edges[1], expert_states[1]
        phys_multi = self.multiagg_phys_proj(physics_bypass)
        for block in self.multiagg_blocks:
            h_m, e_m, s_m = block(h_m, e_m, s_m, ei, batch, batch_edge, bs, phys_multi)
        h_a, e_a, s_a = self._run_blocks(self.angle_blocks, expert_nodes[2], expert_edges[2], expert_states[2], pos, ei, angle_index, batch, batch_edge, bs)
        h_c, e_c, s_c = self._run_blocks(self.comp_blocks, expert_nodes[3], expert_edges[3], expert_states[3], pos, ei, angle_index, batch, batch_edge, bs)

        role_a, role_b, role_x = self._pool_roles(h_c, batch, role_feat, bs)
        angle_graph = self._angle_graph_feat(pos, ei, angle_index, e_a, batch_edge, bs)

        dense_h = self.dense_encoder(torch.cat([
            _scatter(h_d, batch, bs, 'mean'),
            _scatter(h_d, batch, bs, 'max'),
            _scatter(e_d, batch_edge, bs, 'mean'),
            s_d, task_emb
        ], dim=-1))
        multiagg_h = self.multiagg_encoder(torch.cat([
            _scatter(h_m, batch, bs, 'mean'),
            _scatter(h_m, batch, bs, 'max'),
            _scatter(e_m, batch_edge, bs, 'mean'),
            _scatter(e_m, batch_edge, bs, 'max'),
            s_m, task_emb
        ], dim=-1))
        angle_h = self.angle_encoder(torch.cat([
            _scatter(h_a, batch, bs, 'mean'),
            _scatter(e_a, batch_edge, bs, 'mean'),
            s_a, angle_graph, task_emb
        ], dim=-1))
        comp_h = self.comp_encoder(torch.cat([
            role_a, role_b, role_x,
            _scatter(e_c, batch_edge, bs, 'mean'),
            s_c, global_desc, task_emb
        ], dim=-1))

        preds = torch.stack([
            self.dense_head(dense_h).squeeze(-1),
            self.multiagg_head(multiagg_h).squeeze(-1),
            self.angle_head(angle_h).squeeze(-1),
            self.comp_head(comp_h).squeeze(-1),
        ], dim=-1)
        hidden = torch.stack([dense_h, multiagg_h, angle_h, comp_h], dim=1)

        n_mean = _scatter(h_base, batch, bs, 'mean')
        n_max = _scatter(h_base, batch, bs, 'max')
        e_mean = _scatter(expert_edges[0], batch_edge, bs, 'mean')
        e_max = _scatter(expert_edges[0], batch_edge, bs, 'max')
        regime_stats = torch.stack([
            ionicity.mean().expand(bs),
            bond_strain.abs().mean().expand(bs),
            stiff_proxy.mean().expand(bs),
            (n_max - n_mean).abs().mean(dim=-1),
            (e_max - e_mean).abs().mean(dim=-1),
            s_m.mean(dim=-1),
            s_c.mean(dim=-1),
            angle_graph.abs().mean(dim=-1),
        ], dim=-1)
        regime_in = torch.cat([s_m, n_mean, n_max, e_mean, e_max, global_desc, task_emb, regime_stats], dim=-1)
        task_scores = self.task_gate(torch.cat([task_emb, global_desc], dim=-1))
        regime_feat = self.regime_encoder(regime_in)
        gate_scores = task_scores + self.regime_gate(regime_feat) + self.task_gate_bias.weight[self.task_idx].unsqueeze(0).expand(bs, -1)
        weights = self._topk_weights(gate_scores)
        self._last_expert_hidden = hidden
        return (weights * preds).sum(dim=-1, keepdim=True)

    def diversity_loss(self, data):
        if self._last_expert_hidden is None:
            return torch.tensor(0.0, device=self.task_embed.weight.device)
        pooled = self._last_expert_hidden
        pooled = pooled / (pooled.norm(dim=-1, keepdim=True) + 1e-8)
        sim = torch.bmm(pooled, pooled.transpose(1, 2))
        mask = ~torch.eye(self.num_experts, device=sim.device, dtype=torch.bool)
        return sim[:, mask].mean()


class HierarchicalSparseExpertSystemConstrained(HierarchicalSparseExpertSystemV2):
    """Oracle-prior constrained HSES with task prior plus small regime residual routing."""

    def __init__(self, task_name, top_k=2):
        super().__init__(task_name=task_name, top_k=top_k)
        priors = {
            'jdft2d': [1.2, 1.1, 1.0, -0.2],
            'phonons': [1.0, 1.1, 0.9, -0.1],
            'dielectric': [1.3, 0.4, -0.4, 0.8],
            'log_kvrh': [1.35, 1.15, -0.6, 0.45],
            'log_gvrh': [1.30, 1.20, -0.7, 0.35],
            'perovskites': [0.8, 0.9, 0.1, 1.25],
        }
        masks = {
            'jdft2d': [1.0, 1.0, 1.0, 0.8],
            'phonons': [1.0, 1.0, 1.0, 0.8],
            'dielectric': [1.0, 0.9, 0.6, 1.0],
            'log_kvrh': [1.0, 1.0, 0.45, 1.0],
            'log_gvrh': [1.0, 1.0, 0.40, 1.0],
            'perovskites': [0.9, 1.0, 0.7, 1.0],
        }
        prior_tensor = torch.tensor([priors[name] for name in self.task_names], dtype=torch.float32)
        mask_tensor = torch.tensor([masks[name] for name in self.task_names], dtype=torch.float32)
        self.register_buffer('oracle_priors', prior_tensor)
        self.register_buffer('oracle_masks', mask_tensor)
        route_in = STATE_DIM + NODE_DIM * 2 + EDGE_DIM * 2 + PEROV_DESC_DIM + 16 + 8
        self.route_residual = nn.Sequential(
            nn.Linear(route_in, 96), nn.SiLU(),
            nn.Linear(96, self.num_experts))
        self.prior_strength = nn.Parameter(torch.tensor(2.0))
        self.residual_strength = nn.Parameter(torch.tensor(0.35))
        self.base_strength = nn.Parameter(torch.tensor(0.20))

    def forward(self, data):
        z, pos = data.z, data.pos
        ei, edge_attr, batch = data.edge_index, data.edge_attr, data.batch
        site_feat = data.site_feat
        src, dst = ei[0], ei[1]
        bs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        batch_edge = batch[src]
        angle_index = getattr(data, 'angle_index', torch.zeros(2, 0, dtype=torch.long, device=z.device))
        role_feat = getattr(data, 'role_feat', torch.zeros(z.size(0), 3, device=z.device))
        global_desc = getattr(data, 'global_desc', torch.zeros(bs, PEROV_DESC_DIM, device=z.device))
        if global_desc.dim() == 1:
            global_desc = global_desc.unsqueeze(0)
        if global_desc.size(0) == 1 and bs > 1:
            global_desc = global_desc.expand(bs, -1)
        task_emb = self.task_embed.weight[self.task_idx].unsqueeze(0).expand(bs, -1)

        h_base = self.base_node_embed(z, site_feat) + self.role_proj(role_feat)
        rbf = self.base_bessel(edge_attr)
        bcv = self.base_bcv(z[src], z[dst], edge_attr)
        d = edge_attr.squeeze(-1) if edge_attr.dim() > 1 else edge_attr
        en_vals = self.base_bcv.en[z.long()]
        en_s, en_d = en_vals[src], en_vals[dst]
        cov_s = self.base_bcv.cov_r[z.long()][src]
        cov_d = self.base_bcv.cov_r[z.long()][dst]
        r_sum = cov_s + cov_d + 1e-4
        ionicity = (en_s - en_d).abs() / 4.0
        bond_strain = ((d - r_sum) / r_sum).clamp(-3.0, 3.0)
        stiff_proxy = (en_s * en_d / (d * d + 1e-6)).clamp(max=5.0)
        physics_bypass = torch.stack([ionicity, bond_strain, stiff_proxy], dim=-1)

        base_mean_h = scatter_mean(h_base, batch, dim_size=bs)
        state_seed = torch.cat([base_mean_h, global_desc], dim=-1)

        expert_nodes, expert_edges, expert_states = [], [], []
        for idx in range(self.num_experts):
            h0 = self.node_expert_proj[idx](h_base)
            e0 = self.edge_expert_proj[idx](rbf, bcv, physics_bypass)
            s0 = self.state_expert_proj[idx](state_seed)
            expert_nodes.append(h0)
            expert_edges.append(e0)
            expert_states.append(s0)

        h_d, e_d, s_d = self._run_blocks(self.dense_blocks, expert_nodes[0], expert_edges[0], expert_states[0], pos, ei, angle_index, batch, batch_edge, bs)
        h_m, e_m, s_m = expert_nodes[1], expert_edges[1], expert_states[1]
        phys_multi = self.multiagg_phys_proj(physics_bypass)
        for block in self.multiagg_blocks:
            h_m, e_m, s_m = block(h_m, e_m, s_m, ei, batch, batch_edge, bs, phys_multi)
        h_a, e_a, s_a = self._run_blocks(self.angle_blocks, expert_nodes[2], expert_edges[2], expert_states[2], pos, ei, angle_index, batch, batch_edge, bs)
        h_c, e_c, s_c = self._run_blocks(self.comp_blocks, expert_nodes[3], expert_edges[3], expert_states[3], pos, ei, angle_index, batch, batch_edge, bs)

        role_a, role_b, role_x = self._pool_roles(h_c, batch, role_feat, bs)
        angle_graph = self._angle_graph_feat(pos, ei, angle_index, e_a, batch_edge, bs)

        dense_h = self.dense_encoder(torch.cat([_scatter(h_d, batch, bs, 'mean'), _scatter(h_d, batch, bs, 'max'), _scatter(e_d, batch_edge, bs, 'mean'), s_d, task_emb], dim=-1))
        multiagg_h = self.multiagg_encoder(torch.cat([_scatter(h_m, batch, bs, 'mean'), _scatter(h_m, batch, bs, 'max'), _scatter(e_m, batch_edge, bs, 'mean'), _scatter(e_m, batch_edge, bs, 'max'), s_m, task_emb], dim=-1))
        angle_h = self.angle_encoder(torch.cat([_scatter(h_a, batch, bs, 'mean'), _scatter(e_a, batch_edge, bs, 'mean'), s_a, angle_graph, task_emb], dim=-1))
        comp_h = self.comp_encoder(torch.cat([role_a, role_b, role_x, _scatter(e_c, batch_edge, bs, 'mean'), s_c, global_desc, task_emb], dim=-1))

        preds = torch.stack([
            self.dense_head(dense_h).squeeze(-1),
            self.multiagg_head(multiagg_h).squeeze(-1),
            self.angle_head(angle_h).squeeze(-1),
            self.comp_head(comp_h).squeeze(-1),
        ], dim=-1)
        hidden = torch.stack([dense_h, multiagg_h, angle_h, comp_h], dim=1)

        n_mean = _scatter(h_base, batch, bs, 'mean')
        n_max = _scatter(h_base, batch, bs, 'max')
        e_mean = _scatter(expert_edges[0], batch_edge, bs, 'mean')
        e_max = _scatter(expert_edges[0], batch_edge, bs, 'max')
        regime_stats = torch.stack([
            ionicity.mean().expand(bs),
            bond_strain.abs().mean().expand(bs),
            stiff_proxy.mean().expand(bs),
            (n_max - n_mean).abs().mean(dim=-1),
            (e_max - e_mean).abs().mean(dim=-1),
            s_m.mean(dim=-1),
            s_c.mean(dim=-1),
            angle_graph.abs().mean(dim=-1),
        ], dim=-1)
        route_in = torch.cat([s_m, n_mean, n_max, e_mean, e_max, global_desc, task_emb, regime_stats], dim=-1)
        prior = self.oracle_priors[self.task_idx].unsqueeze(0).expand(bs, -1)
        mask = self.oracle_masks[self.task_idx].unsqueeze(0).expand(bs, -1)
        base_scores = self.task_gate(torch.cat([task_emb, global_desc], dim=-1))
        residual = torch.tanh(self.route_residual(route_in))
        gate_scores = self.prior_strength * prior + self.base_strength * base_scores + self.residual_strength * residual
        gate_scores = gate_scores + mask.log().clamp(min=-3.0)
        weights = self._topk_weights(gate_scores)
        self._last_expert_hidden = hidden
        return (weights * preds).sum(dim=-1, keepdim=True)


class PrototypeSparseExpertSystem(nn.Module):
    """Hard 4-prototype sparse expert system aligned to oracle winner families."""

    def __init__(self, task_name, top_k=2):
        super().__init__()
        self.task_name = task_name
        self.top_k = top_k
        self.num_experts = 4
        self.task_names = list(TASKS.keys())
        self.task_to_idx = {name: i for i, name in enumerate(self.task_names)}
        self.task_idx = self.task_to_idx.get(task_name, 0)
        self.diversity_weight = 0.01
        self._last_expert_hidden = None

        self.base_node_embed = TriSourceNodeEmbed(SITE_FEAT_DIM, output_dim=NODE_DIM)
        self.base_bessel = BesselBasis(num_radial=NUM_RADIAL, cutoff=CUTOFF, envelope_exponent=5, trainable=True)
        self.base_bcv = BondCharacterVector(output_dim=BCV_DIM)
        self.task_embed = nn.Embedding(len(self.task_names), 16)
        self.desc_proj = nn.Sequential(nn.Linear(PEROV_DESC_DIM, STATE_DIM), nn.SiLU(), nn.Linear(STATE_DIM, STATE_DIM))
        self.role_proj = nn.Sequential(nn.Linear(3, NODE_DIM), nn.SiLU(), nn.Linear(NODE_DIM, NODE_DIM))

        self.node_proj = nn.ModuleList([nn.Sequential(nn.Linear(NODE_DIM, NODE_DIM), nn.SiLU(), nn.Linear(NODE_DIM, NODE_DIM)) for _ in range(self.num_experts)])
        self.edge_proj = nn.ModuleList([BCVConcatEdge(rbf_dim=NUM_RADIAL, bcv_dim=BCV_DIM, edge_dim=EDGE_DIM) for _ in range(self.num_experts)])
        self.state_proj = nn.ModuleList([nn.Sequential(nn.Linear(NODE_DIM + PEROV_DESC_DIM, STATE_DIM), nn.SiLU(), nn.Linear(STATE_DIM, STATE_DIM)) for _ in range(self.num_experts)])

        self.proto_dense_mean = nn.ModuleList([DenseGNNConvOrig(NODE_DIM, EDGE_DIM, STATE_DIM, local_agg='sum', global_agg='mean') for _ in range(2)])
        self.proto_dense_max = nn.ModuleList([DenseGNNConvOrig(NODE_DIM, EDGE_DIM, STATE_DIM, local_agg='sum', global_agg='max') for _ in range(2)])
        self.proto_multiagg_phys = nn.Sequential(nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, 32))
        self.proto_multiagg = nn.ModuleList([MultiAggV2Conv(node_dim=NODE_DIM, edge_dim=EDGE_DIM, state_dim=STATE_DIM, phys_dim=32) for _ in range(2)])
        self.proto_comp = nn.ModuleList([DenseGNNConvOrig(NODE_DIM, EDGE_DIM, STATE_DIM, local_agg='mean', global_agg='mean') for _ in range(2)])

        hid = 96
        self.proto1_enc = nn.Sequential(nn.Linear(NODE_DIM * 2 + EDGE_DIM + STATE_DIM + 16, 160), nn.SiLU(), nn.Linear(160, hid), nn.SiLU())
        self.proto2_enc = nn.Sequential(nn.Linear(NODE_DIM + EDGE_DIM * 2 + STATE_DIM + 16, 160), nn.SiLU(), nn.Linear(160, hid), nn.SiLU())
        self.proto3_enc = nn.Sequential(nn.Linear(NODE_DIM * 2 + EDGE_DIM * 2 + STATE_DIM + 16, 192), nn.SiLU(), nn.Linear(192, hid), nn.SiLU())
        self.proto4_enc = nn.Sequential(nn.Linear(NODE_DIM * 3 + EDGE_DIM + STATE_DIM + PEROV_DESC_DIM + 16, 160), nn.SiLU(), nn.Linear(160, hid), nn.SiLU())

        self.proto1_head = nn.Linear(hid, 1)
        self.proto2_head = nn.Linear(hid, 1)
        self.proto3_head = nn.Linear(hid, 1)
        self.proto4_head = nn.Linear(hid, 1)

        priors = {
            'jdft2d': [1.1, 1.0, 1.2, -0.2],
            'phonons': [1.0, 1.0, 1.2, -0.2],
            'dielectric': [1.2, 0.8, 0.4, 0.8],
            'log_kvrh': [1.25, 1.20, 1.15, 0.45],
            'log_gvrh': [1.20, 1.25, 1.10, 0.35],
            'perovskites': [0.8, 0.7, 1.0, 1.25],
        }
        self.register_buffer('oracle_priors', torch.tensor([priors[name] for name in self.task_names], dtype=torch.float32))
        route_in = STATE_DIM + NODE_DIM * 2 + EDGE_DIM * 2 + PEROV_DESC_DIM + 16 + 6
        self.route_residual = nn.Sequential(nn.Linear(route_in, 96), nn.SiLU(), nn.Linear(96, self.num_experts))
        self.prior_strength = nn.Parameter(torch.tensor(2.5))
        self.residual_strength = nn.Parameter(torch.tensor(0.25))
        self.router_temp = nn.Parameter(torch.tensor(1.0))

    def _topk_weights(self, scores):
        scores = scores / self.router_temp.clamp(min=0.5, max=2.0)
        if self.top_k >= self.num_experts:
            return torch.softmax(scores, dim=-1)
        top_vals, top_idx = scores.topk(self.top_k, dim=-1)
        masked = torch.full_like(scores, -1e9)
        masked.scatter_(1, top_idx, top_vals)
        return torch.softmax(masked, dim=-1)

    def _run_blocks(self, blocks, h, e, state, pos, ei, angle_index, batch, batch_edge, bs):
        for block in blocks:
            h, e, state = block(h, e, state, pos, ei, angle_index, batch, batch_edge, bs)
        return h, e, state

    def _pool_roles(self, h, batch, role_feat, bs):
        role_counts = scatter_sum(role_feat, batch, dim_size=bs).clamp(min=1.0)
        pools = []
        for idx in range(3):
            weighted = h * role_feat[:, idx:idx+1]
            pools.append(scatter_sum(weighted, batch, dim_size=bs) / role_counts[:, idx:idx+1])
        return pools

    def forward(self, data):
        z, pos = data.z, data.pos
        ei, edge_attr, batch = data.edge_index, data.edge_attr, data.batch
        site_feat = data.site_feat
        src, dst = ei[0], ei[1]
        bs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        batch_edge = batch[src]
        angle_index = getattr(data, 'angle_index', torch.zeros(2, 0, dtype=torch.long, device=z.device))
        role_feat = getattr(data, 'role_feat', torch.zeros(z.size(0), 3, device=z.device))
        global_desc = getattr(data, 'global_desc', torch.zeros(bs, PEROV_DESC_DIM, device=z.device))
        if global_desc.dim() == 1:
            global_desc = global_desc.unsqueeze(0)
        if global_desc.size(0) == 1 and bs > 1:
            global_desc = global_desc.expand(bs, -1)
        task_emb = self.task_embed.weight[self.task_idx].unsqueeze(0).expand(bs, -1)

        h_base = self.base_node_embed(z, site_feat) + self.role_proj(role_feat)
        rbf = self.base_bessel(edge_attr)
        bcv = self.base_bcv(z[src], z[dst], edge_attr)
        d = edge_attr.squeeze(-1) if edge_attr.dim() > 1 else edge_attr
        en_vals = self.base_bcv.en[z.long()]
        en_s, en_d = en_vals[src], en_vals[dst]
        cov_s = self.base_bcv.cov_r[z.long()][src]
        cov_d = self.base_bcv.cov_r[z.long()][dst]
        r_sum = cov_s + cov_d + 1e-4
        ionicity = (en_s - en_d).abs() / 4.0
        bond_strain = ((d - r_sum) / r_sum).clamp(-3.0, 3.0)
        stiff_proxy = (en_s * en_d / (d * d + 1e-6)).clamp(max=5.0)
        physics_bypass = torch.stack([ionicity, bond_strain, stiff_proxy], dim=-1)
        base_mean_h = scatter_mean(h_base, batch, dim_size=bs)
        state_seed = torch.cat([base_mean_h, global_desc], dim=-1)

        expert_nodes, expert_edges, expert_states = [], [], []
        for idx in range(self.num_experts):
            expert_nodes.append(self.node_proj[idx](h_base))
            expert_edges.append(self.edge_proj[idx](rbf, bcv, physics_bypass))
            expert_states.append(self.state_proj[idx](state_seed))

        h1, e1, s1 = self._run_blocks(self.proto_dense_mean, expert_nodes[0], expert_edges[0], expert_states[0], pos, ei, angle_index, batch, batch_edge, bs)
        h2, e2, s2 = self._run_blocks(self.proto_dense_max, expert_nodes[1], expert_edges[1], expert_states[1], pos, ei, angle_index, batch, batch_edge, bs)
        h3, e3, s3 = expert_nodes[2], expert_edges[2], expert_states[2]
        phys3 = self.proto_multiagg_phys(physics_bypass)
        for block in self.proto_multiagg:
            h3, e3, s3 = block(h3, e3, s3, ei, batch, batch_edge, bs, phys3)
        h4, e4, s4 = self._run_blocks(self.proto_comp, expert_nodes[3], expert_edges[3], expert_states[3], pos, ei, angle_index, batch, batch_edge, bs)

        role_a, role_b, role_x = self._pool_roles(h4, batch, role_feat, bs)

        p1 = self.proto1_enc(torch.cat([_scatter(h1, batch, bs, 'mean'), _scatter(h1, batch, bs, 'max'), _scatter(e1, batch_edge, bs, 'mean'), s1, task_emb], dim=-1))
        p2 = self.proto2_enc(torch.cat([_scatter(h2, batch, bs, 'max'), _scatter(e2, batch_edge, bs, 'mean'), _scatter(e2, batch_edge, bs, 'max'), s2, task_emb], dim=-1))
        p3 = self.proto3_enc(torch.cat([_scatter(h3, batch, bs, 'mean'), _scatter(h3, batch, bs, 'max'), _scatter(e3, batch_edge, bs, 'mean'), _scatter(e3, batch_edge, bs, 'max'), s3, task_emb], dim=-1))
        p4 = self.proto4_enc(torch.cat([role_a, role_b, role_x, _scatter(e4, batch_edge, bs, 'mean'), s4, global_desc, task_emb], dim=-1))

        preds = torch.stack([self.proto1_head(p1).squeeze(-1), self.proto2_head(p2).squeeze(-1), self.proto3_head(p3).squeeze(-1), self.proto4_head(p4).squeeze(-1)], dim=-1)
        hidden = torch.stack([p1, p2, p3, p4], dim=1)

        n_mean = _scatter(h_base, batch, bs, 'mean')
        n_max = _scatter(h_base, batch, bs, 'max')
        e_mean = _scatter(expert_edges[0], batch_edge, bs, 'mean')
        e_max = _scatter(expert_edges[0], batch_edge, bs, 'max')
        regime_stats = torch.stack([
            ionicity.mean().expand(bs),
            bond_strain.abs().mean().expand(bs),
            stiff_proxy.mean().expand(bs),
            (n_max - n_mean).abs().mean(dim=-1),
            (e_max - e_mean).abs().mean(dim=-1),
            s4.mean(dim=-1),
        ], dim=-1)
        route_in = torch.cat([s3, n_mean, n_max, e_mean, e_max, global_desc, task_emb, regime_stats], dim=-1)
        prior = self.oracle_priors[self.task_idx].unsqueeze(0).expand(bs, -1)
        residual = torch.tanh(self.route_residual(route_in))
        gate_scores = self.prior_strength * prior + self.residual_strength * residual
        weights = self._topk_weights(gate_scores)
        self._last_expert_hidden = hidden
        return (weights * preds).sum(dim=-1, keepdim=True)

    def diversity_loss(self, data):
        if self._last_expert_hidden is None:
            return torch.tensor(0.0, device=self.task_embed.weight.device)
        pooled = self._last_expert_hidden
        pooled = pooled / (pooled.norm(dim=-1, keepdim=True) + 1e-8)
        sim = torch.bmm(pooled, pooled.transpose(1, 2))
        mask = ~torch.eye(self.num_experts, device=sim.device, dtype=torch.bool)
        return sim[:, mask].mean()


class TailSpecialistV1(nn.Module):
    """Shared trunk with explicit downward low-tail correction head."""

    def __init__(self, task_name, trunk_depth=4):
        super().__init__()
        self.task_name = task_name
        self.task_names = list(TASKS.keys())
        self.task_to_idx = {name: i for i, name in enumerate(self.task_names)}
        self.task_idx = self.task_to_idx.get(task_name, 0)

        self.node_embed = TriSourceNodeEmbed(SITE_FEAT_DIM, output_dim=NODE_DIM)
        self.bessel = BesselBasis(num_radial=NUM_RADIAL, cutoff=CUTOFF, envelope_exponent=5, trainable=True)
        self.bcv = BondCharacterVector(output_dim=BCV_DIM)
        self.edge_embed = BCVConcatEdge(rbf_dim=NUM_RADIAL, bcv_dim=BCV_DIM, edge_dim=EDGE_DIM)
        self.comp_state_proj = nn.Sequential(nn.Linear(NODE_DIM, STATE_DIM), nn.SiLU(), nn.Linear(STATE_DIM, STATE_DIM))
        self.task_embed = nn.Embedding(len(self.task_names), 16)
        self.trunk = nn.ModuleList([DualPathBlock(NODE_DIM, EDGE_DIM, STATE_DIM, NUM_ANGLE_BASIS) for _ in range(trunk_depth)])

        self.main_encoder = nn.Sequential(
            nn.Linear(NODE_DIM * 2 + EDGE_DIM * 2 + STATE_DIM + 16, 160), nn.SiLU(),
            nn.Linear(160, 96), nn.SiLU())
        self.tail_encoder = nn.Sequential(
            nn.Linear(NODE_DIM * 2 + EDGE_DIM * 2 + STATE_DIM + 16 + 6, 160), nn.SiLU(),
            nn.Linear(160, 96), nn.SiLU())
        self.main_head = nn.Linear(96, 1)
        self.tail_gate = nn.Sequential(
            nn.Linear(STATE_DIM + NODE_DIM * 2 + EDGE_DIM * 2 + 16 + 6, 96), nn.SiLU(),
            nn.Linear(96, 1))
        self.tail_mag = nn.Sequential(
            nn.Linear(96, 64), nn.SiLU(),
            nn.Linear(64, 1))
        self.tail_strength = nn.Parameter(torch.tensor(1.0))

    def forward(self, data):
        z, pos = data.z, data.pos
        ei, edge_attr, batch = data.edge_index, data.edge_attr, data.batch
        site_feat = data.site_feat
        src, dst = ei[0], ei[1]
        bs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        batch_edge = batch[src]
        angle_index = getattr(data, 'angle_index', torch.zeros(2, 0, dtype=torch.long, device=z.device))
        task_emb = self.task_embed.weight[self.task_idx].unsqueeze(0).expand(bs, -1)

        h = self.node_embed(z, site_feat)
        rbf = self.bessel(edge_attr)
        bcv = self.bcv(z[src], z[dst], edge_attr)
        d = edge_attr.squeeze(-1) if edge_attr.dim() > 1 else edge_attr
        en_vals = self.bcv.en[z.long()]
        en_s, en_d = en_vals[src], en_vals[dst]
        cov_s = self.bcv.cov_r[z.long()][src]
        cov_d = self.bcv.cov_r[z.long()][dst]
        r_sum = cov_s + cov_d + 1e-4
        ionicity = (en_s - en_d).abs() / 4.0
        bond_strain = ((d - r_sum) / r_sum).clamp(-3.0, 3.0)
        stiff_proxy = (en_s * en_d / (d * d + 1e-6)).clamp(max=5.0)
        physics_bypass = torch.stack([ionicity, bond_strain, stiff_proxy], dim=-1)
        e = self.edge_embed(rbf, bcv, physics_bypass)

        mean_h = scatter_mean(h, batch, dim_size=bs)
        state = self.comp_state_proj(mean_h)
        for block in self.trunk:
            h, e, state = block(h, e, state, pos, ei, angle_index, batch, batch_edge, bs)

        n_mean = _scatter(h, batch, bs, 'mean')
        n_max = _scatter(h, batch, bs, 'max')
        e_mean = _scatter(e, batch_edge, bs, 'mean')
        e_max = _scatter(e, batch_edge, bs, 'max')
        regime_stats = torch.stack([
            ionicity.mean().expand(bs),
            bond_strain.abs().mean().expand(bs),
            stiff_proxy.mean().expand(bs),
            (n_max - n_mean).abs().mean(dim=-1),
            (e_max - e_mean).abs().mean(dim=-1),
            state.mean(dim=-1),
        ], dim=-1)

        main_h = self.main_encoder(torch.cat([n_mean, n_max, e_mean, e_max, state, task_emb], dim=-1))
        tail_h = self.tail_encoder(torch.cat([n_mean, n_max, e_mean, e_max, state, task_emb, regime_stats], dim=-1))
        main_pred = self.main_head(main_h).squeeze(-1)
        gate = torch.sigmoid(self.tail_gate(torch.cat([state, n_mean, n_max, e_mean, e_max, task_emb, regime_stats], dim=-1))).squeeze(-1)
        # Only allow downward correction; current dominant failure mode is overestimation on low-tail samples.
        downward = F.softplus(self.tail_mag(tail_h).squeeze(-1))
        pred = main_pred - self.tail_strength.abs() * gate * downward
        return pred.unsqueeze(-1)


class TwoStageRegimeV1(nn.Module):
    """Two-stage regime model: explicit low-tail routing then specialist prediction."""

    def __init__(self, task_name, trunk_depth=4):
        super().__init__()
        self.task_name = task_name
        self.task_names = list(TASKS.keys())
        self.task_to_idx = {name: i for i, name in enumerate(self.task_names)}
        self.task_idx = self.task_to_idx.get(task_name, 0)

        self.node_embed = TriSourceNodeEmbed(SITE_FEAT_DIM, output_dim=NODE_DIM)
        self.bessel = BesselBasis(num_radial=NUM_RADIAL, cutoff=CUTOFF, envelope_exponent=5, trainable=True)
        self.bcv = BondCharacterVector(output_dim=BCV_DIM)
        self.edge_embed = BCVConcatEdge(rbf_dim=NUM_RADIAL, bcv_dim=BCV_DIM, edge_dim=EDGE_DIM)
        self.comp_state_proj = nn.Sequential(nn.Linear(NODE_DIM, STATE_DIM), nn.SiLU(), nn.Linear(STATE_DIM, STATE_DIM))
        self.task_embed = nn.Embedding(len(self.task_names), 16)
        self.trunk = nn.ModuleList([DualPathBlock(NODE_DIM, EDGE_DIM, STATE_DIM, NUM_ANGLE_BASIS) for _ in range(trunk_depth)])

        self.regime_encoder = nn.Sequential(
            nn.Linear(NODE_DIM * 2 + EDGE_DIM * 2 + STATE_DIM + 16 + 6, 160), nn.SiLU(),
            nn.Linear(160, 96), nn.SiLU())
        self.regime_logit = nn.Linear(96, 1)
        self.main_encoder = nn.Sequential(
            nn.Linear(NODE_DIM * 2 + EDGE_DIM * 2 + STATE_DIM + 16, 160), nn.SiLU(),
            nn.Linear(160, 96), nn.SiLU())
        self.tail_encoder = nn.Sequential(
            nn.Linear(NODE_DIM * 2 + EDGE_DIM * 2 + STATE_DIM + 16 + 6, 160), nn.SiLU(),
            nn.Linear(160, 96), nn.SiLU())
        self.main_head = nn.Linear(96, 1)
        self.tail_head = nn.Sequential(nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 1))
        self.tail_bias = nn.Parameter(torch.tensor(0.0))

    def forward(self, data):
        z, pos = data.z, data.pos
        ei, edge_attr, batch = data.edge_index, data.edge_attr, data.batch
        site_feat = data.site_feat
        src, dst = ei[0], ei[1]
        bs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        batch_edge = batch[src]
        angle_index = getattr(data, 'angle_index', torch.zeros(2, 0, dtype=torch.long, device=z.device))
        task_emb = self.task_embed.weight[self.task_idx].unsqueeze(0).expand(bs, -1)

        h = self.node_embed(z, site_feat)
        rbf = self.bessel(edge_attr)
        bcv = self.bcv(z[src], z[dst], edge_attr)
        d = edge_attr.squeeze(-1) if edge_attr.dim() > 1 else edge_attr
        en_vals = self.bcv.en[z.long()]
        en_s, en_d = en_vals[src], en_vals[dst]
        cov_s = self.bcv.cov_r[z.long()][src]
        cov_d = self.bcv.cov_r[z.long()][dst]
        r_sum = cov_s + cov_d + 1e-4
        ionicity = (en_s - en_d).abs() / 4.0
        bond_strain = ((d - r_sum) / r_sum).clamp(-3.0, 3.0)
        stiff_proxy = (en_s * en_d / (d * d + 1e-6)).clamp(max=5.0)
        physics_bypass = torch.stack([ionicity, bond_strain, stiff_proxy], dim=-1)
        e = self.edge_embed(rbf, bcv, physics_bypass)

        mean_h = scatter_mean(h, batch, dim_size=bs)
        state = self.comp_state_proj(mean_h)
        for block in self.trunk:
            h, e, state = block(h, e, state, pos, ei, angle_index, batch, batch_edge, bs)

        n_mean = _scatter(h, batch, bs, 'mean')
        n_max = _scatter(h, batch, bs, 'max')
        e_mean = _scatter(e, batch_edge, bs, 'mean')
        e_max = _scatter(e, batch_edge, bs, 'max')
        regime_stats = torch.stack([
            ionicity.mean().expand(bs),
            bond_strain.abs().mean().expand(bs),
            stiff_proxy.mean().expand(bs),
            (n_max - n_mean).abs().mean(dim=-1),
            (e_max - e_mean).abs().mean(dim=-1),
            state.mean(dim=-1),
        ], dim=-1)

        main_h = self.main_encoder(torch.cat([n_mean, n_max, e_mean, e_max, state, task_emb], dim=-1))
        tail_h = self.tail_encoder(torch.cat([n_mean, n_max, e_mean, e_max, state, task_emb, regime_stats], dim=-1))
        regime_h = self.regime_encoder(torch.cat([n_mean, n_max, e_mean, e_max, state, task_emb, regime_stats], dim=-1))

        p_main = self.main_head(main_h).squeeze(-1)
        p_tail = self.tail_head(tail_h).squeeze(-1) + self.tail_bias
        low_prob = torch.sigmoid(self.regime_logit(regime_h).squeeze(-1))
        pred = (1.0 - low_prob) * p_main + low_prob * p_tail
        return pred.unsqueeze(-1)


class TailSpecialistKvrhV2(TailSpecialistV1):
    """KVRH-specific stronger downward calibration using predicted low-tail prior."""

    def __init__(self, task_name, trunk_depth=4):
        super().__init__(task_name=task_name, trunk_depth=trunk_depth)
        self.low_tau = nn.Parameter(torch.tensor(1.60))
        self.low_scale = nn.Parameter(torch.tensor(4.0))
        self.calib_encoder = nn.Sequential(
            nn.Linear(96 + 6, 96), nn.SiLU(),
            nn.Linear(96, 64), nn.SiLU())
        self.calib_head = nn.Linear(64, 1)

    def forward(self, data):
        z, pos = data.z, data.pos
        ei, edge_attr, batch = data.edge_index, data.edge_attr, data.batch
        site_feat = data.site_feat
        src, dst = ei[0], ei[1]
        bs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        batch_edge = batch[src]
        angle_index = getattr(data, 'angle_index', torch.zeros(2, 0, dtype=torch.long, device=z.device))
        task_emb = self.task_embed.weight[self.task_idx].unsqueeze(0).expand(bs, -1)

        h = self.node_embed(z, site_feat)
        rbf = self.bessel(edge_attr)
        bcv = self.bcv(z[src], z[dst], edge_attr)
        d = edge_attr.squeeze(-1) if edge_attr.dim() > 1 else edge_attr
        en_vals = self.bcv.en[z.long()]
        en_s, en_d = en_vals[src], en_vals[dst]
        cov_s = self.bcv.cov_r[z.long()][src]
        cov_d = self.bcv.cov_r[z.long()][dst]
        r_sum = cov_s + cov_d + 1e-4
        ionicity = (en_s - en_d).abs() / 4.0
        bond_strain = ((d - r_sum) / r_sum).clamp(-3.0, 3.0)
        stiff_proxy = (en_s * en_d / (d * d + 1e-6)).clamp(max=5.0)
        physics_bypass = torch.stack([ionicity, bond_strain, stiff_proxy], dim=-1)
        e = self.edge_embed(rbf, bcv, physics_bypass)

        mean_h = scatter_mean(h, batch, dim_size=bs)
        state = self.comp_state_proj(mean_h)
        for block in self.trunk:
            h, e, state = block(h, e, state, pos, ei, angle_index, batch, batch_edge, bs)

        n_mean = _scatter(h, batch, bs, 'mean')
        n_max = _scatter(h, batch, bs, 'max')
        e_mean = _scatter(e, batch_edge, bs, 'mean')
        e_max = _scatter(e, batch_edge, bs, 'max')
        regime_stats = torch.stack([
            ionicity.mean().expand(bs),
            bond_strain.abs().mean().expand(bs),
            stiff_proxy.mean().expand(bs),
            (n_max - n_mean).abs().mean(dim=-1),
            (e_max - e_mean).abs().mean(dim=-1),
            state.mean(dim=-1),
        ], dim=-1)

        main_h = self.main_encoder(torch.cat([n_mean, n_max, e_mean, e_max, state, task_emb], dim=-1))
        tail_h = self.tail_encoder(torch.cat([n_mean, n_max, e_mean, e_max, state, task_emb, regime_stats], dim=-1))
        main_pred = self.main_head(main_h).squeeze(-1)
        prior_low = torch.sigmoid(self.low_scale.abs() * (self.low_tau - main_pred))
        gate_logits = self.tail_gate(torch.cat([state, n_mean, n_max, e_mean, e_max, task_emb, regime_stats], dim=-1)).squeeze(-1)
        gate = torch.sigmoid(gate_logits) * prior_low
        tail_feat = self.calib_encoder(torch.cat([tail_h, regime_stats], dim=-1))
        downward = F.softplus(self.tail_mag(tail_h).squeeze(-1) + self.calib_head(tail_feat).squeeze(-1))
        pred = main_pred - self.tail_strength.abs() * gate * downward
        return pred.unsqueeze(-1)



class KnowledgeTailKvrhV1(TailSpecialistKvrhV2):
    """KVRH tail specialist with matminer knowledge adapter."""

    def __init__(self, task_name, trunk_depth=4):
        super().__init__(task_name=task_name, trunk_depth=trunk_depth)
        self.knowledge_proj = nn.Sequential(
            nn.Linear(MATMINER_FEAT_DIM, 96), nn.SiLU(),
            nn.Linear(96, 32))
        self.main_knowledge = nn.Linear(32, 1)
        self.tail_knowledge = nn.Sequential(
            nn.Linear(32 + 6, 64), nn.SiLU(),
            nn.Linear(64, 1))

    def forward(self, data):
        z, pos = data.z, data.pos
        ei, edge_attr, batch = data.edge_index, data.edge_attr, data.batch
        site_feat = data.site_feat
        src, dst = ei[0], ei[1]
        bs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        batch_edge = batch[src]
        angle_index = getattr(data, 'angle_index', torch.zeros(2, 0, dtype=torch.long, device=z.device))
        task_emb = self.task_embed.weight[self.task_idx].unsqueeze(0).expand(bs, -1)

        h = self.node_embed(z, site_feat)
        rbf = self.bessel(edge_attr)
        bcv = self.bcv(z[src], z[dst], edge_attr)
        d = edge_attr.squeeze(-1) if edge_attr.dim() > 1 else edge_attr
        en_vals = self.bcv.en[z.long()]
        en_s, en_d = en_vals[src], en_vals[dst]
        cov_s = self.bcv.cov_r[z.long()][src]
        cov_d = self.bcv.cov_r[z.long()][dst]
        r_sum = cov_s + cov_d + 1e-4
        ionicity = (en_s - en_d).abs() / 4.0
        bond_strain = ((d - r_sum) / r_sum).clamp(-3.0, 3.0)
        stiff_proxy = (en_s * en_d / (d * d + 1e-6)).clamp(max=5.0)
        physics_bypass = torch.stack([ionicity, bond_strain, stiff_proxy], dim=-1)
        e = self.edge_embed(rbf, bcv, physics_bypass)

        mean_h = scatter_mean(h, batch, dim_size=bs)
        state = self.comp_state_proj(mean_h)
        for block in self.trunk:
            h, e, state = block(h, e, state, pos, ei, angle_index, batch, batch_edge, bs)

        n_mean = _scatter(h, batch, bs, 'mean')
        n_max = _scatter(h, batch, bs, 'max')
        e_mean = _scatter(e, batch_edge, bs, 'mean')
        e_max = _scatter(e, batch_edge, bs, 'max')
        regime_stats = torch.stack([
            ionicity.mean().expand(bs),
            bond_strain.abs().mean().expand(bs),
            stiff_proxy.mean().expand(bs),
            (n_max - n_mean).abs().mean(dim=-1),
            (e_max - e_mean).abs().mean(dim=-1),
            state.mean(dim=-1),
        ], dim=-1)
        knowledge = self.knowledge_proj(_get_graph_knowledge_feat(data, bs))

        main_h = self.main_encoder(torch.cat([n_mean, n_max, e_mean, e_max, state, task_emb], dim=-1))
        tail_h = self.tail_encoder(torch.cat([n_mean, n_max, e_mean, e_max, state, task_emb, regime_stats], dim=-1))
        main_pred = self.main_head(main_h).squeeze(-1) + self.main_knowledge(knowledge).squeeze(-1)
        prior_low = torch.sigmoid(self.low_scale.abs() * (self.low_tau - main_pred))
        gate_logits = self.tail_gate(torch.cat([state, n_mean, n_max, e_mean, e_max, task_emb, regime_stats], dim=-1)).squeeze(-1)
        gate = torch.sigmoid(gate_logits) * prior_low
        tail_feat = self.calib_encoder(torch.cat([tail_h, regime_stats], dim=-1))
        knowledge_tail = self.tail_knowledge(torch.cat([knowledge, regime_stats], dim=-1)).squeeze(-1)
        downward = F.softplus(self.tail_mag(tail_h).squeeze(-1) + self.calib_head(tail_feat).squeeze(-1) + knowledge_tail)
        pred = main_pred - self.tail_strength.abs() * gate * downward
        return pred.unsqueeze(-1)


class KnowledgeRegimeGvrhV1(TwoStageRegimeV1):
    """GVRH regime split with matminer knowledge adapter."""

    def __init__(self, task_name, trunk_depth=4):
        super().__init__(task_name=task_name, trunk_depth=trunk_depth)
        self.low_tau = nn.Parameter(torch.tensor(1.26))
        self.low_scale = nn.Parameter(torch.tensor(5.0))
        self.tail_delta = nn.Sequential(nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 1))
        self.knowledge_proj = nn.Sequential(
            nn.Linear(MATMINER_FEAT_DIM, 96), nn.SiLU(),
            nn.Linear(96, 32))
        self.main_knowledge = nn.Linear(32, 1)
        self.tail_knowledge = nn.Sequential(
            nn.Linear(32 + 6, 64), nn.SiLU(),
            nn.Linear(64, 1))
        self.route_knowledge = nn.Sequential(
            nn.Linear(32 + 6, 64), nn.SiLU(),
            nn.Linear(64, 1))

    def forward(self, data):
        z, pos = data.z, data.pos
        ei, edge_attr, batch = data.edge_index, data.edge_attr, data.batch
        site_feat = data.site_feat
        src, dst = ei[0], ei[1]
        bs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        batch_edge = batch[src]
        angle_index = getattr(data, 'angle_index', torch.zeros(2, 0, dtype=torch.long, device=z.device))
        task_emb = self.task_embed.weight[self.task_idx].unsqueeze(0).expand(bs, -1)

        h = self.node_embed(z, site_feat)
        rbf = self.bessel(edge_attr)
        bcv = self.bcv(z[src], z[dst], edge_attr)
        d = edge_attr.squeeze(-1) if edge_attr.dim() > 1 else edge_attr
        en_vals = self.bcv.en[z.long()]
        en_s, en_d = en_vals[src], en_vals[dst]
        cov_s = self.bcv.cov_r[z.long()][src]
        cov_d = self.bcv.cov_r[z.long()][dst]
        r_sum = cov_s + cov_d + 1e-4
        ionicity = (en_s - en_d).abs() / 4.0
        bond_strain = ((d - r_sum) / r_sum).clamp(-3.0, 3.0)
        stiff_proxy = (en_s * en_d / (d * d + 1e-6)).clamp(max=5.0)
        physics_bypass = torch.stack([ionicity, bond_strain, stiff_proxy], dim=-1)
        e = self.edge_embed(rbf, bcv, physics_bypass)

        mean_h = scatter_mean(h, batch, dim_size=bs)
        state = self.comp_state_proj(mean_h)
        for block in self.trunk:
            h, e, state = block(h, e, state, pos, ei, angle_index, batch, batch_edge, bs)

        n_mean = _scatter(h, batch, bs, 'mean')
        n_max = _scatter(h, batch, bs, 'max')
        e_mean = _scatter(e, batch_edge, bs, 'mean')
        e_max = _scatter(e, batch_edge, bs, 'max')
        regime_stats = torch.stack([
            ionicity.mean().expand(bs),
            bond_strain.abs().mean().expand(bs),
            stiff_proxy.mean().expand(bs),
            (n_max - n_mean).abs().mean(dim=-1),
            (e_max - e_mean).abs().mean(dim=-1),
            state.mean(dim=-1),
        ], dim=-1)
        knowledge = self.knowledge_proj(_get_graph_knowledge_feat(data, bs))

        main_h = self.main_encoder(torch.cat([n_mean, n_max, e_mean, e_max, state, task_emb], dim=-1))
        tail_h = self.tail_encoder(torch.cat([n_mean, n_max, e_mean, e_max, state, task_emb, regime_stats], dim=-1))
        regime_h = self.regime_encoder(torch.cat([n_mean, n_max, e_mean, e_max, state, task_emb, regime_stats], dim=-1))

        p_main = self.main_head(main_h).squeeze(-1) + self.main_knowledge(knowledge).squeeze(-1)
        prior_low = torch.sigmoid(self.low_scale.abs() * (self.low_tau - p_main))
        knowledge_route = torch.sigmoid(self.route_knowledge(torch.cat([knowledge, regime_stats], dim=-1)).squeeze(-1))
        low_prob = torch.sigmoid(self.regime_logit(regime_h).squeeze(-1))
        low_prob = (low_prob + prior_low + knowledge_route) / 3.0
        p_tail = p_main - F.softplus(self.tail_delta(tail_h).squeeze(-1) + self.tail_knowledge(torch.cat([knowledge, regime_stats], dim=-1)).squeeze(-1)) + self.tail_bias
        pred = (1.0 - low_prob) * p_main + low_prob * p_tail
        return pred.unsqueeze(-1)


class TwoStageRegimeGvrhV2(TwoStageRegimeV1):
    """GVRH-specific regime split with explicit low-tail prior from predicted value."""

    def __init__(self, task_name, trunk_depth=4):
        super().__init__(task_name=task_name, trunk_depth=trunk_depth)
        self.low_tau = nn.Parameter(torch.tensor(1.26))
        self.low_scale = nn.Parameter(torch.tensor(5.0))
        self.tail_delta = nn.Sequential(nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, data):
        z, pos = data.z, data.pos
        ei, edge_attr, batch = data.edge_index, data.edge_attr, data.batch
        site_feat = data.site_feat
        src, dst = ei[0], ei[1]
        bs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        batch_edge = batch[src]
        angle_index = getattr(data, 'angle_index', torch.zeros(2, 0, dtype=torch.long, device=z.device))
        task_emb = self.task_embed.weight[self.task_idx].unsqueeze(0).expand(bs, -1)

        h = self.node_embed(z, site_feat)
        rbf = self.bessel(edge_attr)
        bcv = self.bcv(z[src], z[dst], edge_attr)
        d = edge_attr.squeeze(-1) if edge_attr.dim() > 1 else edge_attr
        en_vals = self.bcv.en[z.long()]
        en_s, en_d = en_vals[src], en_vals[dst]
        cov_s = self.bcv.cov_r[z.long()][src]
        cov_d = self.bcv.cov_r[z.long()][dst]
        r_sum = cov_s + cov_d + 1e-4
        ionicity = (en_s - en_d).abs() / 4.0
        bond_strain = ((d - r_sum) / r_sum).clamp(-3.0, 3.0)
        stiff_proxy = (en_s * en_d / (d * d + 1e-6)).clamp(max=5.0)
        physics_bypass = torch.stack([ionicity, bond_strain, stiff_proxy], dim=-1)
        e = self.edge_embed(rbf, bcv, physics_bypass)

        mean_h = scatter_mean(h, batch, dim_size=bs)
        state = self.comp_state_proj(mean_h)
        for block in self.trunk:
            h, e, state = block(h, e, state, pos, ei, angle_index, batch, batch_edge, bs)

        n_mean = _scatter(h, batch, bs, 'mean')
        n_max = _scatter(h, batch, bs, 'max')
        e_mean = _scatter(e, batch_edge, bs, 'mean')
        e_max = _scatter(e, batch_edge, bs, 'max')
        regime_stats = torch.stack([
            ionicity.mean().expand(bs),
            bond_strain.abs().mean().expand(bs),
            stiff_proxy.mean().expand(bs),
            (n_max - n_mean).abs().mean(dim=-1),
            (e_max - e_mean).abs().mean(dim=-1),
            state.mean(dim=-1),
        ], dim=-1)

        main_h = self.main_encoder(torch.cat([n_mean, n_max, e_mean, e_max, state, task_emb], dim=-1))
        tail_h = self.tail_encoder(torch.cat([n_mean, n_max, e_mean, e_max, state, task_emb, regime_stats], dim=-1))
        regime_h = self.regime_encoder(torch.cat([n_mean, n_max, e_mean, e_max, state, task_emb, regime_stats], dim=-1))

        p_main = self.main_head(main_h).squeeze(-1)
        prior_low = torch.sigmoid(self.low_scale.abs() * (self.low_tau - p_main))
        low_prob = torch.sigmoid(self.regime_logit(regime_h).squeeze(-1))
        low_prob = 0.5 * low_prob + 0.5 * prior_low
        p_tail = p_main - F.softplus(self.tail_delta(tail_h).squeeze(-1)) + self.tail_bias
        pred = (1.0 - low_prob) * p_main + low_prob * p_tail
        return pred.unsqueeze(-1)


class PhysRegimeMoE(nn.Module):
    """Physics-aware regime MoE for modulus tasks.

    The regime split is defined in raw modulus space:
      ultra-soft < 10, soft 10-30, medium 30-80, hard 80-200, ultra-hard > 200.
    For current log tasks, thresholds are mapped into log10 space.
    """

    def __init__(self, task_name, trunk_depth=4, num_experts=5):
        super().__init__()
        self.task_name = task_name
        self.num_experts = num_experts
        self.task_names = list(TASKS.keys())
        self.task_to_idx = {name: i for i, name in enumerate(self.task_names)}
        self.task_idx = self.task_to_idx.get(task_name, 0)

        # raw modulus thresholds in GPa -> log10 thresholds for current labels
        th = torch.tensor([10.0, 30.0, 80.0, 200.0], dtype=torch.float32)
        self.register_buffer("regime_thresholds", torch.log10(th))
        self.task_embed = nn.Embedding(len(self.task_names), 16)

        self.node_embed = TriSourceNodeEmbed(SITE_FEAT_DIM, output_dim=NODE_DIM)
        self.bessel = BesselBasis(num_radial=NUM_RADIAL, cutoff=CUTOFF, envelope_exponent=5, trainable=True)
        self.bcv = BondCharacterVector(output_dim=BCV_DIM)
        self.edge_embed = BCVConcatEdge(rbf_dim=NUM_RADIAL, bcv_dim=BCV_DIM, edge_dim=EDGE_DIM)
        self.comp_state_proj = nn.Sequential(
            nn.Linear(NODE_DIM, STATE_DIM), nn.SiLU(), nn.Linear(STATE_DIM, STATE_DIM)
        )
        self.trunk = nn.ModuleList([
            DualPathBlock(NODE_DIM, EDGE_DIM, STATE_DIM, NUM_ANGLE_BASIS) for _ in range(trunk_depth)
        ])

        feat_dim = NODE_DIM * 2 + EDGE_DIM * 2 + STATE_DIM + 16
        route_dim = feat_dim + 6 + num_experts
        self.shared_encoder = nn.Sequential(
            nn.Linear(feat_dim, 192), nn.SiLU(),
            nn.Linear(192, 128), nn.SiLU()
        )
        self.base_head = nn.Linear(128, 1)
        self.regime_route = nn.Sequential(
            nn.Linear(route_dim, 160), nn.SiLU(),
            nn.Linear(160, 96), nn.SiLU(),
            nn.Linear(96, num_experts)
        )
        self.expert_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(128 + 6, 96), nn.SiLU(),
                nn.Linear(96, 48), nn.SiLU(),
                nn.Linear(48, 1)
            ) for _ in range(num_experts)
        ])
        self.expert_bias = nn.Parameter(torch.zeros(num_experts))
        self.regime_sharpness = nn.Parameter(torch.tensor(8.0))
        self.regime_temp = nn.Parameter(torch.tensor(1.0))

    def _regime_prior(self, pred):
        # Differentiable bucket membership based on cumulative sigmoids.
        s = self.regime_sharpness.abs() + 1.0
        t = self.regime_thresholds.to(pred.device)
        c1 = torch.sigmoid(s * (pred - t[0]))
        c2 = torch.sigmoid(s * (pred - t[1]))
        c3 = torch.sigmoid(s * (pred - t[2]))
        c4 = torch.sigmoid(s * (pred - t[3]))
        w0 = 1.0 - c1
        w1 = (c1 - c2).clamp(min=0.0)
        w2 = (c2 - c3).clamp(min=0.0)
        w3 = (c3 - c4).clamp(min=0.0)
        w4 = c4
        prior = torch.stack([w0, w1, w2, w3, w4], dim=-1)
        return prior / prior.sum(dim=-1, keepdim=True).clamp(min=1e-6)

    def forward(self, data):
        z, pos = data.z, data.pos
        ei, edge_attr, batch = data.edge_index, data.edge_attr, data.batch
        site_feat = data.site_feat
        src, dst = ei[0], ei[1]
        bs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        batch_edge = batch[src]
        angle_index = getattr(data, 'angle_index', torch.zeros(2, 0, dtype=torch.long, device=z.device))
        task_emb = self.task_embed.weight[self.task_idx].unsqueeze(0).expand(bs, -1)

        h = self.node_embed(z, site_feat)
        rbf = self.bessel(edge_attr)
        bcv = self.bcv(z[src], z[dst], edge_attr)
        d = edge_attr.squeeze(-1) if edge_attr.dim() > 1 else edge_attr
        en_vals = self.bcv.en[z.long()]
        en_s, en_d = en_vals[src], en_vals[dst]
        cov_s = self.bcv.cov_r[z.long()][src]
        cov_d = self.bcv.cov_r[z.long()][dst]
        r_sum = cov_s + cov_d + 1e-4
        ionicity = (en_s - en_d).abs() / 4.0
        bond_strain = ((d - r_sum) / r_sum).clamp(-3.0, 3.0)
        stiff_proxy = (en_s * en_d / (d * d + 1e-6)).clamp(max=5.0)
        physics_bypass = torch.stack([ionicity, bond_strain, stiff_proxy], dim=-1)
        e = self.edge_embed(rbf, bcv, physics_bypass)

        mean_h = scatter_mean(h, batch, dim_size=bs)
        state = self.comp_state_proj(mean_h)
        for block in self.trunk:
            h, e, state = block(h, e, state, pos, ei, angle_index, batch, batch_edge, bs)

        n_mean = _scatter(h, batch, bs, 'mean')
        n_max = _scatter(h, batch, bs, 'max')
        e_mean = _scatter(e, batch_edge, bs, 'mean')
        e_max = _scatter(e, batch_edge, bs, 'max')
        regime_stats = torch.stack([
            ionicity.mean().expand(bs),
            bond_strain.abs().mean().expand(bs),
            stiff_proxy.mean().expand(bs),
            (n_max - n_mean).abs().mean(dim=-1),
            (e_max - e_mean).abs().mean(dim=-1),
            state.mean(dim=-1),
        ], dim=-1)

        shared_in = torch.cat([n_mean, n_max, e_mean, e_max, state, task_emb], dim=-1)
        shared_h = self.shared_encoder(shared_in)
        base_pred = self.base_head(shared_h).squeeze(-1)
        regime_prior = self._regime_prior(base_pred)
        route_in = torch.cat([shared_in, regime_stats, regime_prior], dim=-1)
        route_logits = self.regime_route(route_in) / self.regime_temp.abs().clamp(min=0.35)
        route_w = torch.softmax(route_logits, dim=-1)
        gate = 0.65 * regime_prior + 0.35 * route_w
        gate = gate / gate.sum(dim=-1, keepdim=True).clamp(min=1e-6)

        expert_in = torch.cat([shared_h, regime_stats], dim=-1)
        expert_preds = []
        for i, head in enumerate(self.expert_heads):
            expert_preds.append(head(expert_in).squeeze(-1) + self.expert_bias[i])
        expert_preds = torch.stack(expert_preds, dim=-1)
        pred = (gate * expert_preds).sum(dim=-1)
        return pred.unsqueeze(-1)


class PhysPseudoLabelExpert(PhysRegimeMoE):
    """Hard regime-supervised specialist model.

    Uses the same physics-aware regime heads as PhysRegimeMoE, but trains the
    route and chosen expert with hard pseudo labels derived from the target's
    physical regime.
    """

    def forward(self, data):
        z, pos = data.z, data.pos
        ei, edge_attr, batch = data.edge_index, data.edge_attr, data.batch
        site_feat = data.site_feat
        src, dst = ei[0], ei[1]
        bs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        batch_edge = batch[src]
        angle_index = getattr(data, 'angle_index', torch.zeros(2, 0, dtype=torch.long, device=z.device))
        task_emb = self.task_embed.weight[self.task_idx].unsqueeze(0).expand(bs, -1)

        h = self.node_embed(z, site_feat)
        rbf = self.bessel(edge_attr)
        bcv = self.bcv(z[src], z[dst], edge_attr)
        d = edge_attr.squeeze(-1) if edge_attr.dim() > 1 else edge_attr
        en_vals = self.bcv.en[z.long()]
        en_s, en_d = en_vals[src], en_vals[dst]
        cov_s = self.bcv.cov_r[z.long()][src]
        cov_d = self.bcv.cov_r[z.long()][dst]
        r_sum = cov_s + cov_d + 1e-4
        ionicity = (en_s - en_d).abs() / 4.0
        bond_strain = ((d - r_sum) / r_sum).clamp(-3.0, 3.0)
        stiff_proxy = (en_s * en_d / (d * d + 1e-6)).clamp(max=5.0)
        physics_bypass = torch.stack([ionicity, bond_strain, stiff_proxy], dim=-1)
        e = self.edge_embed(rbf, bcv, physics_bypass)

        mean_h = scatter_mean(h, batch, dim_size=bs)
        state = self.comp_state_proj(mean_h)
        for block in self.trunk:
            h, e, state = block(h, e, state, pos, ei, angle_index, batch, batch_edge, bs)

        n_mean = _scatter(h, batch, bs, 'mean')
        n_max = _scatter(h, batch, bs, 'max')
        e_mean = _scatter(e, batch_edge, bs, 'mean')
        e_max = _scatter(e, batch_edge, bs, 'max')
        regime_stats = torch.stack([
            ionicity.mean().expand(bs),
            bond_strain.abs().mean().expand(bs),
            stiff_proxy.mean().expand(bs),
            (n_max - n_mean).abs().mean(dim=-1),
            (e_max - e_mean).abs().mean(dim=-1),
            state.mean(dim=-1),
        ], dim=-1)

        shared_in = torch.cat([n_mean, n_max, e_mean, e_max, state, task_emb], dim=-1)
        shared_h = self.shared_encoder(shared_in)
        base_pred = self.base_head(shared_h).squeeze(-1)
        regime_prior = self._regime_prior(base_pred)
        route_in = torch.cat([shared_in, regime_stats, regime_prior], dim=-1)
        regime_logits = self.regime_route(route_in) / self.regime_temp.abs().clamp(min=0.35)
        route_w = torch.softmax(regime_logits, dim=-1)
        gate = 0.55 * regime_prior + 0.45 * route_w
        gate = gate / gate.sum(dim=-1, keepdim=True).clamp(min=1e-6)

        expert_in = torch.cat([shared_h, regime_stats], dim=-1)
        expert_preds = []
        for i, head in enumerate(self.expert_heads):
            expert_preds.append(head(expert_in).squeeze(-1) + self.expert_bias[i])
        expert_preds = torch.stack(expert_preds, dim=-1)
        pred = (gate * expert_preds).sum(dim=-1)
        aux = {
            "regime_logits": regime_logits,
            "expert_preds": expert_preds,
            "gate": gate,
        }
        return pred.unsqueeze(-1), aux


FAMILY_BUCKETS = {
    "log_kvrh": {
        (3, 1, 8, 0),
        (3, 2, 8, 0),
        (2, 2, 8, 0),
        (2, 3, 8, 0),
        (2, 1, 8, 0),
        (4, 1, 8, 0),
        (2, 4, 8, 0),
    },
    "log_gvrh": {
        (3, 1, 8, 0),
        (2, 4, 8, 0),
        (2, 3, 8, 0),
        (3, 2, 8, 0),
        (2, 2, 8, 0),
        (3, 4, 8, 0),
        (2, 0, 8, 0),
    },
}


def family_bucket_labels_from_batch(task_name, batch):
    z = batch.z
    ei = batch.edge_index
    edge_attr = batch.edge_attr.view(-1)
    graph_ids = batch.batch
    src = ei[0]
    bs = int(graph_ids.max().item()) + 1 if graph_ids.numel() > 0 else 1
    out = torch.zeros(bs, dtype=torch.long, device=z.device)
    targets = FAMILY_BUCKETS.get(task_name, set())
    if not targets:
        return out
    for gid in range(bs):
        node_mask = graph_ids == gid
        z_g = z[node_mask]
        if z_g.numel() == 0:
            continue
        edge_mask = graph_ids[src] == gid
        d_g = edge_attr[edge_mask]
        n_unique = min(int(torch.unique(z_g).numel()), 6)
        mean_z_bucket = int(torch.floor(z_g.float().mean() / 10.0).item())
        deg_bucket = int((float(edge_mask.sum().item()) / max(int(node_mask.sum().item()), 1)) // 2)
        if d_g.numel() > 0:
            thr = torch.quantile(d_g, 0.8)
            layered_proxy = float((d_g > thr).float().mean().item())
        else:
            layered_proxy = 0.0
        layered_bucket = int(layered_proxy * 4.0)
        key = (n_unique, mean_z_bucket, deg_bucket, layered_bucket)
        out[gid] = 1 if key in targets else 0
    return out


class FamilySupervisedExpert(nn.Module):
    """Binary family-conditioned specialist guided by failure-bank buckets."""

    def __init__(self, task_name, trunk_depth=4):
        super().__init__()
        self.task_name = task_name
        self.task_names = list(TASKS.keys())
        self.task_to_idx = {name: i for i, name in enumerate(self.task_names)}
        self.task_idx = self.task_to_idx.get(task_name, 0)
        self.task_embed = nn.Embedding(len(self.task_names), 16)

        self.node_embed = TriSourceNodeEmbed(SITE_FEAT_DIM, output_dim=NODE_DIM)
        self.bessel = BesselBasis(num_radial=NUM_RADIAL, cutoff=CUTOFF, envelope_exponent=5, trainable=True)
        self.bcv = BondCharacterVector(output_dim=BCV_DIM)
        self.edge_embed = BCVConcatEdge(rbf_dim=NUM_RADIAL, bcv_dim=BCV_DIM, edge_dim=EDGE_DIM)
        self.comp_state_proj = nn.Sequential(
            nn.Linear(NODE_DIM, STATE_DIM), nn.SiLU(), nn.Linear(STATE_DIM, STATE_DIM)
        )
        self.trunk = nn.ModuleList([
            DualPathBlock(NODE_DIM, EDGE_DIM, STATE_DIM, NUM_ANGLE_BASIS) for _ in range(trunk_depth)
        ])

        feat_dim = NODE_DIM * 2 + EDGE_DIM * 2 + STATE_DIM + 16
        self.shared_encoder = nn.Sequential(
            nn.Linear(feat_dim, 192), nn.SiLU(),
            nn.Linear(192, 128), nn.SiLU()
        )
        self.family_stats = nn.Sequential(
            nn.Linear(6, 64), nn.SiLU(),
            nn.Linear(64, 32), nn.SiLU()
        )
        self.family_logits = nn.Linear(128 + 32, 2)
        self.general_head = nn.Sequential(
            nn.Linear(128, 96), nn.SiLU(),
            nn.Linear(96, 48), nn.SiLU(),
            nn.Linear(48, 1)
        )
        self.family_head = nn.Sequential(
            nn.Linear(128 + 32, 96), nn.SiLU(),
            nn.Linear(96, 48), nn.SiLU(),
            nn.Linear(48, 1)
        )
        self.family_bias = nn.Parameter(torch.tensor(-0.15))
        self.gate_temp = nn.Parameter(torch.tensor(1.0))

    def forward(self, data):
        z, pos = data.z, data.pos
        ei, edge_attr, batch = data.edge_index, data.edge_attr, data.batch
        site_feat = data.site_feat
        src, dst = ei[0], ei[1]
        bs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        batch_edge = batch[src]
        angle_index = getattr(data, 'angle_index', torch.zeros(2, 0, dtype=torch.long, device=z.device))
        task_emb = self.task_embed.weight[self.task_idx].unsqueeze(0).expand(bs, -1)

        h = self.node_embed(z, site_feat)
        rbf = self.bessel(edge_attr)
        bcv = self.bcv(z[src], z[dst], edge_attr)
        d = edge_attr.squeeze(-1) if edge_attr.dim() > 1 else edge_attr
        en_vals = self.bcv.en[z.long()]
        en_s, en_d = en_vals[src], en_vals[dst]
        cov_s = self.bcv.cov_r[z.long()][src]
        cov_d = self.bcv.cov_r[z.long()][dst]
        r_sum = cov_s + cov_d + 1e-4
        ionicity = (en_s - en_d).abs() / 4.0
        bond_strain = ((d - r_sum) / r_sum).clamp(-3.0, 3.0)
        stiff_proxy = (en_s * en_d / (d * d + 1e-6)).clamp(max=5.0)
        physics_bypass = torch.stack([ionicity, bond_strain, stiff_proxy], dim=-1)
        e = self.edge_embed(rbf, bcv, physics_bypass)

        mean_h = scatter_mean(h, batch, dim_size=bs)
        state = self.comp_state_proj(mean_h)
        for block in self.trunk:
            h, e, state = block(h, e, state, pos, ei, angle_index, batch, batch_edge, bs)

        n_mean = _scatter(h, batch, bs, 'mean')
        n_max = _scatter(h, batch, bs, 'max')
        e_mean = _scatter(e, batch_edge, bs, 'mean')
        e_max = _scatter(e, batch_edge, bs, 'max')
        family_stats = torch.stack([
            ionicity.mean().expand(bs),
            bond_strain.abs().mean().expand(bs),
            stiff_proxy.mean().expand(bs),
            (n_max - n_mean).abs().mean(dim=-1),
            (e_max - e_mean).abs().mean(dim=-1),
            state.mean(dim=-1),
        ], dim=-1)

        shared_in = torch.cat([n_mean, n_max, e_mean, e_max, state, task_emb], dim=-1)
        shared_h = self.shared_encoder(shared_in)
        fam_h = self.family_stats(family_stats)
        fam_in = torch.cat([shared_h, fam_h], dim=-1)
        family_logits = self.family_logits(fam_in) / self.gate_temp.abs().clamp(min=0.35)
        family_gate = torch.softmax(family_logits, dim=-1)

        pred_general = self.general_head(shared_h).squeeze(-1)
        pred_family = self.family_head(fam_in).squeeze(-1) + self.family_bias
        pred = family_gate[:, 0] * pred_general + family_gate[:, 1] * pred_family
        expert_preds = torch.stack([pred_general, pred_family], dim=-1)
        return pred.unsqueeze(-1), {
            "family_logits": family_logits,
            "expert_preds": expert_preds,
            "gate": family_gate,
        }


# ---------------------------------------------------------------------------
# MultiAgg V2: Context-Adaptive Multi-Aggregation DenseGNN
# 128-dim, 15 layers, per-node gate, physics bypass at every layer
# ---------------------------------------------------------------------------

class MultiAggV2Conv(nn.Module):
    """Per-node context-adaptive multi-aggregation convolution with physics bypass.

    Key differences from V1:
      1. Gate is per-NODE (from h), not per-graph (from state) → different atoms
         use different aggregation strategies → no gate collapse
      2. Physics bypass (rbf+bcv condensed) injected at every layer → physics
         signal doesn't decay in deep (15-layer) networks
      3. Designed for 128-dim features (matches DenseGNN paper)
    """

    def __init__(self, node_dim, edge_dim, state_dim, phys_dim):
        super().__init__()
        # Edge update: includes physics bypass at every layer
        self.edge_mlp = nn.Sequential(
            nn.Linear(node_dim * 2 + edge_dim + state_dim + phys_dim, edge_dim),
            nn.SiLU())
        # Per-node adaptive aggregation gate: h → softmax(3)
        self.agg_gate = nn.Sequential(
            nn.Linear(node_dim, 32), nn.SiLU(),
            nn.Linear(32, 3))
        # Node update
        self.node_mlp = nn.Sequential(
            nn.Linear(node_dim + edge_dim + state_dim, node_dim), nn.SiLU())
        # Global update
        self.global_mlp = nn.Sequential(
            nn.Linear(edge_dim + node_dim + state_dim, state_dim), nn.SiLU())

    def forward(self, h, e, state, edge_index, batch, batch_edge, batch_size,
                phys_edge):
        src, dst = edge_index[0], edge_index[1]
        N = h.size(0)

        # Edge update with physics bypass
        g_e = state[batch_edge]
        e_new = self.edge_mlp(torch.cat([h[dst], h[src], e, g_e, phys_edge],
                                         dim=-1)) + e

        # Multi-aggregation
        agg_sum = _scatter(e_new, dst, N, 'sum')
        agg_mean = _scatter(e_new, dst, N, 'mean')
        agg_max = _scatter(e_new, dst, N, 'max')

        # Per-node gate from node features (NOT state)
        w = torch.softmax(self.agg_gate(h), dim=-1)  # (N, 3)
        agg = w[:, 0:1] * agg_sum + w[:, 1:2] * agg_mean + w[:, 2:3] * agg_max

        # Node update
        g_n = state[batch]
        h_new = self.node_mlp(torch.cat([h, agg, g_n], dim=-1)) + h

        # Global update
        pool_e = _scatter(e_new, batch_edge, batch_size, 'mean')
        pool_n = _scatter(h_new, batch, batch_size, 'mean')
        state_new = self.global_mlp(
            torch.cat([pool_e, pool_n, state], dim=-1)) + state

        return h_new, e_new, state_new


class MultiAggV2(nn.Module):
    """MultiAgg V2: 128-dim, 15-layer, per-node gate, physics bypass per layer.

    Architecture:
      - TriSource node embed → 128d
      - BCV + Bessel edge embed → 128d
      - Physics condensed → phys_dim (injected at every layer)
      - 15 × MultiAggV2Conv with DCN (dense connectivity)
      - Dual-pool readout (mean+max for nodes/edges, concat state)
    """

    # Internal dims (independent of module-level NODE_DIM etc.)
    N_DIM = 128
    E_DIM = 128
    S_DIM = 64
    PHYS_DIM = 32  # condensed physics bypass dimension

    def __init__(self, depth=15):
        super().__init__()
        ND, ED, SD, PD = self.N_DIM, self.E_DIM, self.S_DIM, self.PHYS_DIM
        self.depth = depth

        # --- Embeddings (128-dim) ---
        self.node_embed = TriSourceNodeEmbed(SITE_FEAT_DIM, output_dim=ND)
        self.bessel = BesselBasis(num_radial=NUM_RADIAL, cutoff=CUTOFF,
                                  envelope_exponent=5, trainable=True)
        self.bcv = BondCharacterVector(output_dim=BCV_DIM)
        self.edge_embed = BCVConcatEdge(rbf_dim=NUM_RADIAL, bcv_dim=BCV_DIM,
                                         edge_dim=ED)

        # Composition-aware state
        self.comp_state_proj = nn.Sequential(
            nn.Linear(ND, SD), nn.SiLU(), nn.Linear(SD, SD))

        # Physics condensation: rbf(40) + bcv(24) + bypass(3) → phys_dim
        self.phys_condense = nn.Sequential(
            nn.Linear(NUM_RADIAL + BCV_DIM + 3, PD), nn.SiLU())

        # --- 15 × MultiAggV2Conv ---
        self.blocks = nn.ModuleList([
            MultiAggV2Conv(ND, ED, SD, PD) for _ in range(depth)])

        # --- DCN transitions ---
        self.node_transitions = nn.ModuleList()
        self.edge_transitions = nn.ModuleList()
        self.state_transitions = nn.ModuleList()
        for i in range(1, depth):
            self.node_transitions.append(nn.Sequential(
                nn.Linear(ND * (i + 1), ND), nn.SiLU()))
            self.edge_transitions.append(nn.Sequential(
                nn.Linear(ED * (i + 1), ED), nn.SiLU()))
            self.state_transitions.append(nn.Sequential(
                nn.Linear(SD * (i + 1), SD), nn.SiLU()))

        # --- Dual-pool readout ---
        final_n = ND * (depth + 1)
        final_e = ED * (depth + 1)
        final_s = SD * (depth + 1)
        readout_dim = (final_n + final_e) * 2 + final_s  # mean+max
        self.pool = MeanPooling()
        self.output_mlp = OutputMLP(
            in_dim=readout_dim, hidden_dims=[256, 128], out_dim=1)

    def forward(self, data):
        z, pos = data.z, data.pos
        ei, edge_attr, batch = data.edge_index, data.edge_attr, data.batch
        site_feat = data.site_feat
        src, dst = ei[0], ei[1]
        bs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        batch_edge = batch[ei[0]]

        # Node embedding
        h = self.node_embed(z, site_feat)

        # Edge embedding
        rbf = self.bessel(edge_attr)
        bcv = self.bcv(z[src], z[dst], edge_attr)
        d = edge_attr.squeeze(-1) if edge_attr.dim() > 1 else edge_attr
        en_vals = self.bcv.en[z.long()]
        en_s, en_d = en_vals[src], en_vals[dst]
        cov_s = self.bcv.cov_r[z.long()][src]
        cov_d = self.bcv.cov_r[z.long()][dst]
        r_sum = cov_s + cov_d + 1e-4
        ionicity = (en_s - en_d).abs() / 4.0
        bond_strain = ((d - r_sum) / r_sum).clamp(-3.0, 3.0)
        stiff_proxy = (en_s * en_d / (d * d + 1e-6)).clamp(max=5.0)
        physics_bypass = torch.stack([ionicity, bond_strain, stiff_proxy], dim=-1)
        e = self.edge_embed(rbf, bcv, physics_bypass)

        # Physics condensed (injected at every layer)
        phys_edge = self.phys_condense(
            torch.cat([rbf, bcv, physics_bypass], dim=-1))

        # State init
        mean_h = scatter_mean(h, batch, dim_size=bs)
        state = self.comp_state_proj(mean_h)

        # === DCN message passing ===
        list_n, list_e, list_s = [h], [e], [state]
        for i, block in enumerate(self.blocks):
            if i > 0:
                h_in = self.node_transitions[i - 1](torch.cat(list_n, dim=-1))
                e_in = self.edge_transitions[i - 1](torch.cat(list_e, dim=-1))
                s_in = self.state_transitions[i - 1](torch.cat(list_s, dim=-1))
            else:
                h_in, e_in, s_in = h, e, state

            h_out, e_out, s_out = block(h_in, e_in, s_in, ei, batch,
                                         batch_edge, bs, phys_edge)
            list_n.append(h_out)
            list_e.append(e_out)
            list_s.append(s_out)

        # === Dual-pool readout ===
        n_final = torch.cat(list_n, dim=-1)
        e_final = torch.cat(list_e, dim=-1)
        s_final = torch.cat(list_s, dim=-1)

        n_mean = self.pool(n_final, batch, bs)
        n_max = _scatter(n_final, batch, bs, 'max')
        e_mean = self.pool(e_final, batch_edge, bs)
        e_max = _scatter(e_final, batch_edge, bs, 'max')

        graph_feat = torch.cat([n_mean, n_max, e_mean, e_max, s_final], dim=-1)
        return self.output_mlp(graph_feat)


class ModulusGNN(nn.Module):
    """Configurable GNN with architecture variants:
      - v12:     Original FusionBlock (baseline)
      - mhc:     mHC cross-channel 3D fusion
      - mhc_efa: mHC + Euclidean Fast Attention
      - dense:   DenseGNN-style (mHC blocks + dense connectivity)
      - dense_orig: Faithful DenseGNN (simple conv + sum agg + dense connectivity)
      - fusion:  Dual-path (simple+mHC) + dense connectivity + mean/max readout
      - perov_moe: Role-aware perovskite MoE (implemented separately)
      - perov_dir: Role-aware directional perovskite expert
      - perov_hybrid_moe: Perov MoE + directional expert
      - perov_kmoe: Perov MoE with k-diversity experts
      - perov_alignn_lite: Perov expert with ALIGNN-style nested edge-edge updates
      - perov_comp_state: Perov expert emphasizing composition/state chemistry
    """
    def __init__(self, arch="mhc", local_agg="sum", global_agg="mean"):
        super().__init__()
        self.arch = arch
        self._local_agg = local_agg
        # multiagg: force max readout (proven best from dense_orig experiments)
        if arch == 'multiagg':
            global_agg = 'max'
        self._global_agg = global_agg
        self.use_dense = (arch in ("dense", "dense_orig", "dense_paper", "fusion", "multiagg"))

        # Node embedding
        if arch == 'dense_paper':
            # Exact paper config: Mat2Vec + mass + en + AGNI
            self.node_embed = PaperDenseGNNEmbed(output_dim=NODE_DIM)
        else:
            # TriSource: Mat2Vec + CGCNN + SiteFeatures (our enhanced version)
            self.node_embed = TriSourceNodeEmbed(SITE_FEAT_DIM, output_dim=NODE_DIM)

        # Edge: BesselBasis + BCV + PhysicsBypass
        self.bessel = BesselBasis(num_radial=NUM_RADIAL, cutoff=CUTOFF,
                                  envelope_exponent=5, trainable=True)
        self.bcv = BondCharacterVector(output_dim=BCV_DIM)
        self.edge_embed = BCVConcatEdge(rbf_dim=NUM_RADIAL, bcv_dim=BCV_DIM,
                                         edge_dim=EDGE_DIM)

        # Composition-aware state init
        self.comp_state_proj = nn.Sequential(
            nn.Linear(NODE_DIM, STATE_DIM), nn.SiLU(),
            nn.Linear(STATE_DIM, STATE_DIM))

        # Interaction blocks
        if arch == "v12":
            block_cls = FusionBlock
        elif arch in ("dense_orig", "dense_paper", "multiagg"):
            block_cls = DenseGNNConvOrig if arch in ("dense_orig", "dense_paper") else MultiAggConv
        elif arch == "fusion":
            block_cls = DualPathBlock
        elif arch in ("mhc", "mhc_efa", "dense"):
            block_cls = mHCFusionBlock
        else:
            block_cls = FusionBlock

        if arch in ("dense_orig", "dense_paper"):
            self.blocks = nn.ModuleList([
                block_cls(NODE_DIM, EDGE_DIM, STATE_DIM,
                          local_agg=getattr(self, '_local_agg', 'sum'),
                          global_agg=getattr(self, '_global_agg', 'mean'))
                for _ in range(DEPTH)])
        elif arch == "multiagg":
            self.blocks = nn.ModuleList([
                block_cls(NODE_DIM, EDGE_DIM, STATE_DIM)
                for _ in range(DEPTH)])
        elif arch == "fusion":
            self.blocks = nn.ModuleList([
                block_cls(NODE_DIM, EDGE_DIM, STATE_DIM, NUM_ANGLE_BASIS)
                for _ in range(DEPTH)])
        else:
            self.blocks = nn.ModuleList([
                block_cls(NODE_DIM, EDGE_DIM, STATE_DIM, NUM_ANGLE_BASIS)
                for _ in range(DEPTH)])

        # EFA global attention (only for mhc_efa)
        self.use_efa = (arch == "mhc_efa")
        if self.use_efa:
            self.efa_layers = {2, 4}
            self.efa = EuclideanFastAttention(NODE_DIM, num_heads=4)
            self.efa_gate = nn.Parameter(torch.tensor(0.0))

        if self.use_dense:
            # --- DenseGNN: transition MLPs to compress concatenated history ---
            self.node_transitions = nn.ModuleList()
            self.edge_transitions = nn.ModuleList()
            self.state_transitions = nn.ModuleList()
            for i in range(1, DEPTH):
                # At layer i, concat dim = base_dim * (i+1)
                self.node_transitions.append(nn.Sequential(
                    nn.Linear(NODE_DIM * (i + 1), NODE_DIM), nn.SiLU()))
                self.edge_transitions.append(nn.Sequential(
                    nn.Linear(EDGE_DIM * (i + 1), EDGE_DIM), nn.SiLU()))
                self.state_transitions.append(nn.Sequential(
                    nn.Linear(STATE_DIM * (i + 1), STATE_DIM), nn.SiLU()))

            # --- DenseGNN: triple-channel readout (nodes + edges + global) ---
            final_n = NODE_DIM * (DEPTH + 1)
            final_e = EDGE_DIM * (DEPTH + 1)
            final_g = STATE_DIM * (DEPTH + 1)
            # Dual pooling: mean + max concatenated for richer graph representation
            if global_agg == 'max':
                readout_dim = (final_n + final_e) * 2 + final_g  # mean+max for n,e
            else:
                readout_dim = final_n + final_e + final_g
            self.readout_agg = global_agg
            self.pool = MeanPooling()
            self.output_mlp = OutputMLP(
                in_dim=readout_dim, hidden_dims=[128, 64],
                out_dim=1)
        else:
            # --- Standard: Weighted JK readout (nodes + state) ---
            self.jk_mlps = nn.ModuleList([
                nn.Sequential(nn.Linear(NODE_DIM, NODE_DIM), nn.SiLU(),
                              nn.Linear(NODE_DIM, NODE_DIM))
                for _ in range(DEPTH + 1)])
            self.jk_weights = nn.Parameter(torch.zeros(DEPTH + 1))
            self.jk_pool = MeanPooling()
            self.output_mlp = OutputMLP(
                in_dim=NODE_DIM + STATE_DIM, hidden_dims=[NODE_DIM, NODE_DIM // 2],
                out_dim=1)

    def _embed(self, data):
        """Shared embedding for all architectures."""
        z, pos = data.z, data.pos
        ei, edge_attr, batch = data.edge_index, data.edge_attr, data.batch
        site_feat = data.site_feat
        angle_index = getattr(data, 'angle_index',
                              torch.zeros(2, 0, dtype=torch.long, device=z.device))
        src, dst = ei[0], ei[1]
        bs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        batch_edge = batch[ei[0]]

        h = self.node_embed(z, site_feat)

        rbf = self.bessel(edge_attr)
        bcv = self.bcv(z[src], z[dst], edge_attr)
        d = edge_attr.squeeze(-1) if edge_attr.dim() > 1 else edge_attr
        en_vals = self.bcv.en[z.long()]
        en_s, en_d = en_vals[src], en_vals[dst]
        cov_s = self.bcv.cov_r[z.long()][src]
        cov_d = self.bcv.cov_r[z.long()][dst]
        r_sum = cov_s + cov_d + 1e-4
        ionicity = (en_s - en_d).abs() / 4.0
        bond_strain = ((d - r_sum) / r_sum).clamp(-3.0, 3.0)
        stiff_proxy = (en_s * en_d / (d * d + 1e-6)).clamp(max=5.0)
        physics_bypass = torch.stack([ionicity, bond_strain, stiff_proxy], dim=-1)
        e = self.edge_embed(rbf, bcv, physics_bypass)

        mean_h = scatter_mean(h, batch, dim_size=bs)
        state = self.comp_state_proj(mean_h)

        return h, e, state, pos, ei, angle_index, batch, batch_edge, bs

    def forward(self, data):
        h, e, state, pos, ei, angle_index, batch, batch_edge, bs = self._embed(data)

        if self.use_dense:
            # === DenseGNN path: dense connectivity + triple readout ===
            list_n = [h]
            list_e = [e]
            list_s = [state]

            for i, block in enumerate(self.blocks):
                # Dense concat of all previous layers
                if i > 0:
                    h_in = self.node_transitions[i - 1](torch.cat(list_n, dim=-1))
                    e_in = self.edge_transitions[i - 1](torch.cat(list_e, dim=-1))
                    s_in = self.state_transitions[i - 1](torch.cat(list_s, dim=-1))
                else:
                    h_in, e_in, s_in = h, e, state

                h_out, e_out, s_out = block(h_in, e_in, s_in, pos, ei,
                                             angle_index, batch, batch_edge, bs)
                list_n.append(h_out)
                list_e.append(e_out)
                list_s.append(s_out)

            # Triple-channel readout: pool(all_nodes) + pool(all_edges) + all_states
            n_final = torch.cat(list_n, dim=-1)   # (N, NODE_DIM*(DEPTH+1))
            e_final = torch.cat(list_e, dim=-1)   # (M, EDGE_DIM*(DEPTH+1))
            s_final = torch.cat(list_s, dim=-1)   # (B, STATE_DIM*(DEPTH+1))

            n_mean = self.pool(n_final, batch, bs)
            e_mean = self.pool(e_final, batch_edge, bs)

            if self.readout_agg == 'max':
                # Dual pooling: concat(mean, max) for nodes and edges
                n_max = _scatter(n_final, batch, bs, 'max')
                e_max = _scatter(e_final, batch_edge, bs, 'max')
                graph_feat = torch.cat([n_mean, n_max, e_mean, e_max, s_final], dim=-1)
            else:
                graph_feat = torch.cat([n_mean, e_mean, s_final], dim=-1)

            return self.output_mlp(graph_feat)

        else:
            # === Standard path: message passing + JK readout ===
            layers = [h]
            for i, block in enumerate(self.blocks):
                h, e, state = block(h, e, state, pos, ei, angle_index,
                                    batch, batch_edge, bs)
                if self.use_efa and i in self.efa_layers:
                    g = torch.sigmoid(self.efa_gate)
                    h_global = self.efa(h, pos, batch, bs)
                    h = (1 - g) * h + g * h_global
                layers.append(h)

            w = torch.softmax(self.jk_weights, dim=0)
            jk = torch.zeros(bs, NODE_DIM, device=data.z.device)
            for i, emb in enumerate(layers):
                pooled = self.jk_pool(emb, batch, bs)
                jk = jk + w[i] * self.jk_mlps[i](pooled)

            return self.output_mlp(torch.cat([jk, state], dim=-1))

class ModulusGNN_Evidential(ModulusGNN):
    """ModulusGNN (any arch) + Evidential NIG output for uncertainty.

    Inherits the FULL backbone (TriSource + DenseNet + triple readout etc.)
    from ModulusGNN, only replaces the final output with NIG parameterization.
    Training uses evidential_loss_fn with beta-NLL to prevent accuracy degradation.
    """
    def __init__(self, arch='dense_orig', local_agg='sum', global_agg='max',
                 evidential_lambda=0.001, beta_nll=0.5):
        super().__init__(arch=arch, local_agg=local_agg, global_agg=global_agg)
        self.evidential_lambda = evidential_lambda
        self.beta_nll = beta_nll
        # Replace output_mlp with NIG output head (same input dim)
        in_dim = self.output_mlp.mlp[0].in_features
        self.output_mlp = NIGOutputHead(in_dim, hidden_dims=[128, 64])

    def forward(self, data):
        h, e, state, pos, ei, angle_index, batch, batch_edge, bs = self._embed(data)

        if self.use_dense:
            list_n, list_e, list_s = [h], [e], [state]
            for i, block in enumerate(self.blocks):
                if i > 0:
                    h_in = self.node_transitions[i-1](torch.cat(list_n, dim=-1))
                    e_in = self.edge_transitions[i-1](torch.cat(list_e, dim=-1))
                    s_in = self.state_transitions[i-1](torch.cat(list_s, dim=-1))
                else:
                    h_in, e_in, s_in = h, e, state
                h_out, e_out, s_out = block(h_in, e_in, s_in, pos, ei,
                                             angle_index, batch, batch_edge, bs)
                list_n.append(h_out)
                list_e.append(e_out)
                list_s.append(s_out)
            n_final = torch.cat(list_n, dim=-1)
            e_final = torch.cat(list_e, dim=-1)
            s_final = torch.cat(list_s, dim=-1)
            n_mean = self.pool(n_final, batch, bs)
            e_mean = self.pool(e_final, batch_edge, bs)
            if self.readout_agg == 'max':
                n_max = _scatter(n_final, batch, bs, 'max')
                e_max = _scatter(e_final, batch_edge, bs, 'max')
                graph_feat = torch.cat([n_mean, n_max, e_mean, e_max, s_final], dim=-1)
            else:
                graph_feat = torch.cat([n_mean, e_mean, s_final], dim=-1)
        else:
            layers = [h]
            for i, block in enumerate(self.blocks):
                h, e, state = block(h, e, state, pos, ei, angle_index,
                                    batch, batch_edge, bs)
                layers.append(h)
            w = torch.softmax(self.jk_weights, dim=0)
            jk = torch.zeros(bs, NODE_DIM, device=data.z.device)
            for i, emb in enumerate(layers):
                pooled = self.jk_pool(emb, batch, bs)
                jk = jk + w[i] * self.jk_mlps[i](pooled)
            graph_feat = torch.cat([jk, state], dim=-1)

        # NIG output
        gamma, nu, alpha, beta = self.output_mlp(graph_feat)
        var_ale = beta / (alpha - 1.0 + 1e-6)
        var_epi = beta / (nu * (alpha - 1.0 + 1e-6))
        var_total = var_ale + var_epi
        aux = {
            'gamma': gamma, 'nu': nu, 'alpha': alpha, 'beta': beta,
            'var_epi': var_epi.squeeze(-1), 'var_ale': var_ale.squeeze(-1),
        }
        return gamma, var_total, aux


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def _gaussian_kernel1d(ks, sigma):
    radius = ks // 2
    xs = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-(xs ** 2) / (2 * sigma * sigma))
    return kernel / np.clip(kernel.sum(), 1e-8, None)


def build_lds_reweight(targets, num_bins=40, ks=5, sigma=2.0, max_weight_ratio=5.0):
    """Data-driven label-balance sample weights (Yang et al. 2021 LDS variant).

    Key design points (derived from jdft2d per-sample error analysis):

    1. Compute histogram of targets, smoothed with gaussian kernel (handles sparse
       bins by borrowing density from neighbors).
    2. Weight per bin = 1 / sqrt(smoothed_density) (paper-standard).
    3. Normalize so that the MAJORITY bin (median density) gets weight ≈ 1.0.
       This is the critical fix: normalizing by global mean includes empty bins
       and pushes real-sample weights below 1, while rare bins get clipped.
       Normalizing by median density keeps body samples at weight 1 and scales
       tail samples above 1 proportionally to rarity.
    4. Clip weights to [0.5, max_weight_ratio] to prevent gradient explosion
       from extreme single samples.
    """
    targets = np.asarray(targets, dtype=np.float32)
    if targets.size == 0:
        return None
    tmin, tmax = float(targets.min()), float(targets.max())
    if tmax <= tmin + 1e-8:
        return None
    edges = np.linspace(tmin, tmax, num_bins + 1, dtype=np.float32)
    hist, _ = np.histogram(targets, bins=edges)
    smooth = np.convolve(hist.astype(np.float32), _gaussian_kernel1d(ks, sigma), mode="same")
    smooth = np.clip(smooth, 1e-3, None)
    # sqrt-inverse → reduces dynamic range vs pure 1/density
    inv = 1.0 / np.sqrt(smooth)
    # Normalize by MEDIAN of OCCUPIED bins (not mean over all bins).
    # This anchors "typical" samples at weight ~1 and makes rare samples >1.
    occupied_mask = hist > 0
    if occupied_mask.sum() > 0:
        anchor = float(np.median(inv[occupied_mask]))
    else:
        anchor = float(inv.mean())
    inv = inv / max(anchor, 1e-9)
    # Clip to reasonable range
    inv = np.clip(inv, 0.5, max_weight_ratio)
    return {"edges": edges, "inv": inv.astype(np.float32)}


def lds_lookup_weights(targets, lds_stats):
    if lds_stats is None:
        return torch.ones_like(targets)
    edges = torch.as_tensor(lds_stats["edges"], device=targets.device, dtype=targets.dtype)
    inv = torch.as_tensor(lds_stats["inv"], device=targets.device, dtype=targets.dtype)
    idx = torch.bucketize(targets.detach(), edges[1:-1], right=False)
    idx = idx.clamp(min=0, max=inv.numel() - 1)
    return inv[idx]


def focal_r_loss(pred, target, sample_weight=None, beta=0.2, gamma=1.0):
    err = (pred - target).abs()
    focal = torch.pow(torch.sigmoid(beta * err.detach()), gamma)
    loss = focal * err
    if sample_weight is not None:
        loss = loss * sample_weight
    return loss.mean()


def low_modulus_reweight(target_denorm, task_name, alpha=1.0, temp=0.12):
    """Smoothly upweight low-modulus samples for log_kvrh/log_gvrh.

    target_denorm is already in raw label space used by the task, which for the
    modulus datasets is log10(GPa). We center the weight around log10(30 GPa),
    because the current failure mode is persistent low-modulus underfitting.
    """
    if task_name not in ("log_kvrh", "log_gvrh"):
        return torch.ones_like(target_denorm)
    tau = math.log10(30.0)
    # Lower target -> larger weight, bounded in [1, 1 + alpha]
    w = 1.0 + alpha * torch.sigmoid((tau - target_denorm) / max(temp, 1e-4))
    return w


def attach_matminer_knowledge_features(graphs, task):
    cache = os.path.join(os.path.dirname(__file__), '.cache', f'{task}_matminer_knowledge_feats.npz')
    if not os.path.exists(cache):
        raise FileNotFoundError(f'matminer cache missing: {cache}')
    obj = np.load(cache)
    X = obj['X']
    if len(X) != len(graphs):
        raise ValueError(f'matminer feature count mismatch for {task}: {len(X)} vs {len(graphs)}')
    for g, feat in zip(graphs, X):
        g.knowledge_feat = torch.tensor(feat, dtype=torch.float32)


def _get_graph_knowledge_feat(data, bs):
    feat = getattr(data, 'knowledge_feat', None)
    if feat is None:
        device = data.y.device if hasattr(data, 'y') else data.z.device
        return torch.zeros(bs, MATMINER_FEAT_DIM, device=device)
    if feat.dim() == 1:
        return feat.view(bs, -1)
    if feat.size(0) == bs:
        return feat
    return feat.view(bs, -1)


def attach_selected_matminer_features(graphs, task, fold=0, topk=SELECTED_MATMINER_DIM):
    cache = os.path.join(os.path.dirname(__file__), '.cache', f'{task}_matminer_knowledge_feats.npz')
    if not os.path.exists(cache):
        raise FileNotFoundError(f'matminer cache missing: {cache}')
    obj = np.load(cache)
    X = np.asarray(obj['X'], dtype=np.float32)
    y = np.asarray(obj['y'], dtype=np.float32).reshape(-1)
    if len(X) != len(graphs):
        raise ValueError(f'selected matminer feature count mismatch for {task}: {len(X)} vs {len(graphs)}')
    tr_idx, _ = get_fold_splits(len(graphs), fold=fold)
    Xtr = X[tr_idx]
    ytr = y[tr_idx]
    q20 = float(np.quantile(ytr, 0.2))
    low = (ytr <= q20).astype(np.float32)
    scores = []
    for j in range(Xtr.shape[1]):
        col = np.nan_to_num(Xtr[:, j], nan=0.0, posinf=0.0, neginf=0.0)
        if float(col.std()) < 1e-8:
            scores.append(0.0)
            continue
        cy = abs(np.corrcoef(col, ytr)[0, 1]) if len(ytr) > 2 else 0.0
        cl = abs(np.corrcoef(col, low)[0, 1]) if len(np.unique(low)) > 1 else 0.0
        scores.append(float(np.nan_to_num(cy, nan=0.0) + 0.8 * np.nan_to_num(cl, nan=0.0)))
    idx = np.argsort(scores)[::-1][:topk]
    Xsel = X[:, idx]
    mu = Xtr[:, idx].mean(axis=0, keepdims=True)
    std = Xtr[:, idx].std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    Xsel = (Xsel - mu) / std
    for g, feat in zip(graphs, Xsel):
        g.selected_knowledge_feat = torch.tensor(feat, dtype=torch.float32)
    return idx.tolist()


def _get_graph_selected_knowledge_feat(data, bs, dim=SELECTED_MATMINER_DIM):
    feat = getattr(data, 'selected_knowledge_feat', None)
    if feat is None:
        device = data.y.device if hasattr(data, 'y') else data.z.device
        return torch.zeros(bs, dim, device=device)
    if feat.dim() == 1:
        return feat.view(bs, -1)
    if feat.size(0) == bs:
        return feat
    return feat.view(bs, -1)


def phys_regime_labels_from_target(target_denorm):
    """Map log10 modulus labels to 5 physical regimes."""
    th = torch.log10(torch.tensor([10.0, 30.0, 80.0, 200.0], device=target_denorm.device))
    labels = torch.zeros_like(target_denorm, dtype=torch.long)
    labels = labels + (target_denorm > th[0]).long()
    labels = labels + (target_denorm > th[1]).long()
    labels = labels + (target_denorm > th[2]).long()
    labels = labels + (target_denorm > th[3]).long()
    return labels.clamp(max=4)


def load_custom_split(split_json):
    with open(split_json, "r", encoding="utf-8") as fh:
        obj = json.load(fh)
    train_idx = obj.get("train_idx")
    val_idx = obj.get("val_idx")
    if train_idx is None or val_idx is None:
        raise ValueError(f"split_json missing train_idx/val_idx: {split_json}")
    return list(train_idx), list(val_idx)


STRICT_MATBENCH_SEED = 18012019


def get_strict_matbench_outer_split(n_samples, fold, seed=STRICT_MATBENCH_SEED):
    kfold = KFold(n_splits=5, shuffle=True, random_state=seed)
    splits = list(kfold.split(np.zeros(n_samples)))
    train_idx, test_idx = splits[fold]
    return list(train_idx), list(test_idx)


def get_strict_matbench_nested_split(
        n_samples,
        outer_fold,
        outer_seed=STRICT_MATBENCH_SEED,
        inner_splits=5,
        inner_fold=-1):
    outer_train_idx, outer_test_idx = get_strict_matbench_outer_split(
        n_samples, outer_fold, seed=outer_seed)
    outer_train_idx = np.asarray(outer_train_idx, dtype=np.int64)
    inner_kfold = KFold(n_splits=inner_splits, shuffle=True, random_state=outer_seed)
    inner_splits_list = list(inner_kfold.split(np.zeros(len(outer_train_idx))))
    chosen_inner_fold = (outer_fold % inner_splits) if inner_fold < 0 else inner_fold
    inner_train_rel, inner_val_rel = inner_splits_list[chosen_inner_fold]
    inner_train_idx = outer_train_idx[inner_train_rel].tolist()
    inner_val_idx = outer_train_idx[inner_val_rel].tolist()
    return inner_train_idx, inner_val_idx, list(outer_test_idx), chosen_inner_fold


def main():
    global DEPTH, EMBED_MODE
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default=DEFAULT_TASK, choices=list(TASKS.keys()))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--tag", type=str, default="")
    # Sweepable hyperparameters (CLI overrides module-level defaults)
    parser.add_argument("--loss", type=str, default=LOSS_TYPE)
    parser.add_argument("--huber_delta", type=float, default=HUBER_DELTA)
    parser.add_argument("--use_lds", action="store_true", default=False)
    parser.add_argument("--lds_bins", type=int, default=40)
    parser.add_argument("--lds_ks", type=int, default=5)
    parser.add_argument("--lds_sigma", type=float, default=2.0)
    parser.add_argument("--focal_beta", type=float, default=0.2)
    parser.add_argument("--focal_gamma", type=float, default=1.0)
    parser.add_argument("--low_modulus_alpha", type=float, default=0.0,
                        help="Smooth low-modulus reweight strength for log_kvrh/log_gvrh")
    parser.add_argument("--low_modulus_temp", type=float, default=0.12,
                        help="Temperature for low-modulus reweight sigmoid in log10 space")
    parser.add_argument("--high_target_alpha", type=float, default=0.0,
                        help="Smoothly upweight high-target samples using train-split quantile")
    parser.add_argument("--high_target_quantile", type=float, default=0.85,
                        help="Train-split quantile threshold for high-target reweighting")
    parser.add_argument("--high_target_temp", type=float, default=0.20,
                        help="Temperature as a fraction of train target std for high-target reweighting")
    parser.add_argument("--high_under_alpha", type=float, default=0.0,
                        help="Extra weight for under-predicted high-target samples")
    parser.add_argument("--high_mse_alpha", type=float, default=0.0,
                        help="Extra squared-error penalty for high-target samples")
    parser.add_argument("--quantile_robust_alpha", type=float, default=0.0,
                        help="Symmetric clipped tail reweighting from train-split target quantiles.")
    parser.add_argument("--quantile_robust_low", type=float, default=0.15,
                        help="Low quantile for symmetric robust reweighting.")
    parser.add_argument("--quantile_robust_high", type=float, default=0.85,
                        help="High quantile for symmetric robust reweighting.")
    parser.add_argument("--quantile_robust_clip", type=float, default=2.0,
                        help="Maximum total sample weight for quantile robust reweighting.")
    parser.add_argument("--reweight_after", type=int, default=0,
                        help="Enable low-modulus reweighting only after this epoch")
    parser.add_argument("--weight_decay", type=float, default=WEIGHT_DECAY)
    # Sharpness-Aware Minimization
    parser.add_argument("--use_sam", action="store_true", default=False,
                        help="Wrap optimizer with SAM (Sharpness-Aware Minimization)")
    parser.add_argument("--sam_rho", type=float, default=0.05,
                        help="SAM perturbation radius rho (default 0.05; small N try 0.02)")
    parser.add_argument("--sam_adaptive", action="store_true", default=False,
                        help="Use adaptive SAM (ASAM) variant with per-param scaling")
    parser.add_argument("--dropout", type=float, default=DROPOUT)
    parser.add_argument("--grad_clip", type=float, default=GRAD_CLIP)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--scheduler", type=str, default=SCHEDULER_TYPE)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--train_workers", type=int, default=4)
    parser.add_argument("--val_workers", type=int, default=2)
    parser.add_argument("--disable_precache", action="store_true", default=False)
    parser.add_argument("--node_residual", action="store_true", default=False)
    parser.add_argument("--edge_residual", action="store_true", default=False)
    parser.add_argument("--optimizer", type=str, default="adam",
                        choices=["adam", "adamw"])
    parser.add_argument("--adam_eps", type=float, default=1e-8,
                        help="Adam/AdamW epsilon. Keras Adam default is 1e-7.")
    parser.add_argument("--arch", type=str, default="mhc",
                        choices=["v12", "mhc", "mhc_efa", "dense", "dense_orig", "dense_paper", "dense_paper_v2", "spec_c", "hier_c", "spec_hier", "spec_emb_p0", "spec_emb", "spectral", "em4_entropy", "ecmp", "em3_plus", "em3_madual", "em3_3d", "em3_dual", "emb_moe_f", "emb_moe_v2", "emb_moe", "emb_moe_3", "emb_moe_2", "emb_moe_2a", "em3_mhc", "fusion", "dense_orig_evi", "mhc_evi", "hetmoe_evi", "densegnn_evi", "densegnn_uq", "uq_moe", "phys_moe", "asym_moe", "hetero_moe", "moe", "perov_moe", "perov_dir", "perov_hybrid_moe", "perov_kmoe", "perov_alignn_lite", "perov_comp_state", "unimat_smoe", "unimat_smoe_v2", "hses_v1", "hses_v2", "hses_c", "proto4", "tail_specialist_v1", "two_stage_regime_v1", "tail_specialist_kvrh_v2", "two_stage_regime_gvrh_v2", "knowledge_tail_kvrh_v1", "knowledge_regime_gvrh_v1", "matminer_selected_adapter", "geo_knowledge_hybrid", "perov_phase_proxy_expert", "jmp_geo_lite_v2", "physregime_moe", "phys_pseudo_expert", "family_supervised_expert", "compact_moe", "multiagg", "multiagg_v2", "multiagg_v3", "multiagg_v4", "multiagg_v5", "multiagg_v5max", "multiagg_v6", "multiagg_v7", "portfolio_arbiter", "jmp_geo_lite", "spec_adapt", "spec_v2", "spec_v3", "spec_plus", "spec_ortho", "spec_aug", "se_ft_a", "se_ft_b", "se_ft_c", "se_jmp", "se_jmp_deep", "se_jmp_mean", "se_jmp_2e",
                         "jmp_edge_gated", "jmp_gated_mlp", "jmp_cont_filter",
                         "bb_painn", "bb_egnn", "bb_schnet", "bb_cgcnn", "bb_megnet",
                         "bb_dimenet", "bb_mxmnet", "bb_attentivefp",
                         "bb_matbench_opt", "bb_matbench_v2", "bb_matbench_v3", "bb_hdnnp",
                         "se_hybrid", "se_hybrid3", "se_dwa", "se_dwa7",
                         "se_tri_prior", "se_tri_prior6", "se_tri_prior8",
                         "se_tri_prior_ft", "tpt_dense", "tpt_dense_v4", "tpt_dense_v5_elastic", "tpt_dense_v5_perov", "tpt_dense_v6_jmp", "tpt_dense_v7_jmppt",
                         "tpt_dense_a_nojmp", "tpt_dense_a_nojmp_angle", "tpt_dense_a_nojmp_pg", "tpt_dense_a_nojmp_pgv2", "tpt_dense_a_nojmp_pgv3", "tpt_dense_b_jmpin", "tpt_dense_c_jmpdeep", "tpt_dense_cfa",
                         "tpt_dense_d_kspace", "tpt_dense_e_comp", "tpt_dense_f_cse",
                         "tpt_dense_a_nojmp_boost", "tpt_dense_e_comp_boost",
                         "tpt_dense_e_comp_resboost",
                         "tpt_dense_e_comp_phys_boost",
                         "tpt_dense_e_comp_mr_boost",
                         "tpt_dense_e_comp_boost_v4attn",
                         "tpt_dense_e_comp_boost_last",
                         "tpt_dense_compact_boost", "tpt_dense_compact_boost_v4",
                         "tpt_dense_6m_boost", "tpt_dense_6m_boost_v4", "tpt_dense_6m_boost_v5",
                         "tpt_dense_6m_eqv3geo_boost", "tpt_dense_6m_eqv3lite_boost", "tpt_dense_6m_localedge_v4", "tpt_dense_6m_boo_v1",
                         "tpt_dense_6m_v3_equiv", "tpt_dense_6m_v3_equiv_evi",
                        "tpt_dense_6m_phaseedge_v1", "tpt_dense_6m_optaniso_v1", "tpt_dense_6m_rectoken_v1",
                        "tpt_dense_6m_repfuse_v1", "tpt_dense_6m_router_v1", "tpt_dense_6m_symmrouter_v1", "tpt_dense_6m_lateangle_v1", "tpt_dense_6m_boostdec_v1",
                        "tpt_dense_6m_dualtoken_v1", "tpt_dense_6m_dualcross_v1", "tpt_dense_6m_dualfeedback_v1",
                         "tpt_dense_6m_align_none_v1", "tpt_dense_6m_align_barlow_v1", "tpt_dense_6m_align_vicreg_v1",
                         "tpt_dense_6m_align_coral_v1", "tpt_dense_6m_align_cca_v1", "tpt_dense_6m_align_misa_v1",
                        "tpt_dense_6m_stage_v4", "tpt_dense_6m_stage_mr_v4", "tpt_dense_6m_stageangle_v1", "tpt_dense_6m_stagegraph_v1", "tpt_dense_6m_chemenv_v1", "tpt_dense_6m_envshell_v1",
                         "tpt_dense_6m_angle_v4", "tpt_dense_6m_periodic_v4", "tpt_dense_6m_paq_v4",
                         "tpt_dense_ctg_graphbank", "tpt_dense_ctg_stage", "tpt_dense_ctg_full",
                         "tpt_dense_ctg_stage_evi", "tpt_dense_ctg_stage_pure",
                         "dense_gnn_strict", "dense_gnn_strict_evi",
                         "dense_gnn_strict_max", "dense_gnn_strict_max_evi",
                         "dense_gnn_strict_meanmax", "dense_gnn_strict_meanmax_evi",
                         "dense_gnn_hybrid", "dense_gnn_hybrid_evi",
                         "densegnn_make_model_source", "densegnn_make_model_source_evi",
                         "densegnn_phonons_source", "densegnn_phonons_source_evi",
                         "densegnn_lite", "densegnn_lite_evi",
                         "densegnn_asu", "densegnn_asu_evi",
                         "tpt_dense_e_comp_align_boost",
                         "tpt_dense_e_comp_disentangle_boost",
                         "tpt_dense_e_comp_graphalign_boost",
                         "tpt_dense_e_comp_filmalign_boost",
                         "tpt_dense_e_comp_sta_boost",
                         "tpt_dense_elastic_coupled",
                         "tpt_dense_perov_role_prior",
                         "tpt_dense_xattn_align_boost",
                         "tpt_dense_xattn_resalign_boost",
                         "tpt_dense_xattn_ctxalign_boost",
                         "tpt_equi_v1", "tpt_equi_v2", "tpt_equi_v3",
                         "tpt_equi_dense",
                         "tpt_dense_mt",
                         "rf_gnn_a", "rf_gnn_b", "rf_gnn_c",
                         "het_prior_rf", "het_boost_rf",
                         "forest_boost",
                         "boost_lite_slim", "boost_lite_dense",
                         "dense_boost"])
    parser.add_argument("--cutoff", type=float, default=CUTOFF)
    parser.add_argument("--max_neighbors", type=int, default=16)
    parser.add_argument("--local_agg", type=str, default="sum",
                        choices=["sum", "mean", "max", "concat_max", "concat_mean"])
    parser.add_argument("--global_agg", type=str, default="mean",
                        choices=["sum", "mean", "max"])
    parser.add_argument("--depth", type=int, default=DEPTH)
    parser.add_argument("--target_transform", type=str, default="none",
                        choices=["none", "log1p"],
                        help="Apply transform to targets for heavy-tail datasets. "
                             "log1p: y_new = log1p(y - y_min + 1e-3). Inverse applied at pred save.")
    parser.add_argument("--extra_graph_feat_cache", type=str, default="",
                        help="Path to a .pt cache file containing targeted graph-level "
                             "features (output of matdata_diagnose feature library). "
                             "Loads {'feats': (N, D)} and attaches feats[i] as "
                             "selected_knowledge_feat[i] on each graph. Works with "
                             "tpt_dense_cfa or any arch that has compact_feat_dim > 0.")
    parser.add_argument("--aux_task", type=str, default="",
                        help="Auxiliary regression target task (for multi-task learning). "
                             "E.g. --task log_kvrh --aux_task log_gvrh. Must share same structures.")
    parser.add_argument("--aux_weight", type=float, default=0.5,
                        help="Weight of auxiliary task loss (multi-task only).")
    parser.add_argument("--aux_consistency_weight", type=float, default=0.1,
                        help="Weight of physical consistency regularizer: "
                             "|aux_pred - (a * main_pred + b)| where (a,b) fit from data.")
    parser.add_argument("--rf_branches", type=int, default=5,
                        help="RFGNN: number of tree branches in the forest.")
    parser.add_argument("--rf_branch_depth", type=int, default=3,
                        help="RFGNN: MP layers per branch.")
    parser.add_argument("--rf_feature_drop", type=float, default=0.4,
                        help="RFGNN: per-branch fixed random feature mask drop ratio.")
    parser.add_argument("--rf_edge_drop", type=float, default=0.4,
                        help="RFGNN: per-forward DropEdge probability per branch.")
    parser.add_argument("--rf_bootstrap_ratio", type=float, default=1.0,
                        help="RFGNN: per-branch bootstrap sample fraction (1.0=disabled, "
                             "0.7=each branch sees 70%% of each batch; true RF bagging).")
    parser.add_argument("--het_div_lambda", type=float, default=0.05,
                        help="HetPrior-RFGNN: diversity regularization weight.")
    parser.add_argument("--het_branch_lambda", type=float, default=0.5,
                        help="HetPrior-RFGNN: auxiliary per-branch loss weight.")
    parser.add_argument("--het_gate_temp", type=float, default=1.0,
                        help="HetPrior-RFGNN: reliability gate temperature.")
    parser.add_argument("--boost_shrinkage", type=float, default=0.3,
                        help="BoostedPrior-RFGNN: FIXED learning rate (sklearn GBM style).")
    parser.add_argument("--boost_stage_lambda", type=float, default=0.25,
                        help="BoostedPrior-RFGNN: stage prediction loss weight.")
    parser.add_argument("--boost_residual_lambda", type=float, default=0.5,
                        help="BoostedPrior-RFGNN: residual correction loss weight.")
    parser.add_argument("--boost_warmup", type=int, default=0,
                        help="TPT readout boost: train base head only before this epoch.")
    parser.add_argument("--boost_delta_penalty", type=float, default=0.0,
                        help="TPT readout boost: L2 penalty on residual delta magnitude.")
    parser.add_argument("--boost_delta_bound", type=float, default=0.0,
                        help="TPT readout boost: if >0, bound residual delta by c*tanh(delta/c).")
    parser.add_argument("--boost_gate_bias", type=float, default=-2.0,
                        help="TPT readout boost: initial residual gate bias; lower is more conservative.")
    parser.add_argument("--tri_align_lambda", type=float, default=0.0,
                        help="TPT tri-prior alignment loss weight.")
    parser.add_argument("--tri_private_lambda", type=float, default=0.0,
                        help="TPT tri-prior private/decorrelation loss weight.")
    parser.add_argument("--charge_neutral_lambda", type=float, default=0.0,
                        help="TPT PAQ latent-charge graph-neutrality regularization weight.")
    parser.add_argument("--ema_decay", type=float, default=0.0,
                        help="If >0, maintain EMA weights and evaluate/save the best EMA state.")
    parser.add_argument("--ema_consistency_lambda", type=float, default=0.0,
                        help="If >0, train online predictions to match EMA-teacher predictions.")
    parser.add_argument("--ema_consistency_after", type=int, default=20,
                        help="Start EMA-teacher consistency after this epoch.")
    parser.add_argument("--swa_start_epoch", type=int, default=0,
                        help="If >0, average checkpoints from this epoch onward at swa_freq.")
    parser.add_argument("--swa_freq", type=int, default=10,
                        help="SWA checkpoint averaging frequency in epochs.")
    parser.add_argument("--residual_reweight_alpha", type=float, default=0.0,
                        help="Dynamic hard-sample weight from detached residual magnitude.")
    parser.add_argument("--residual_reweight_after", type=int, default=0,
                        help="Enable dynamic residual reweighting after this epoch.")
    parser.add_argument("--boost_all_trisource", action="store_true", default=False,
                        help="BoostedPrior-RFGNN: all 4 experts use TriSource embedding "
                             "(fixes partial-info problem on phonons).")
    parser.add_argument("--fb_embed_mode", type=str, default="full", choices=["light", "full"],
                        help="ForestBoostGNN: 'light'=234d (phonons-opt), 'full'=344d.")
    parser.add_argument("--save_preds", type=str, default="",
                        help="Save val predictions to this file for ensemble")
    parser.add_argument("--fold", type=int, default=FOLD,
                        help="CV fold index (0-4) for ensemble training")
    parser.add_argument("--split_json", type=str, default="",
                        help="Optional explicit split JSON with train_idx/val_idx")
    parser.add_argument("--strict_matbench", action="store_true", default=False,
                        help="Use strict matbench protocol: official outer test folds with inner-train validation only")
    parser.add_argument("--strict_outer_seed", type=int, default=STRICT_MATBENCH_SEED,
                        help="Official outer-fold seed for strict matbench protocol")
    parser.add_argument("--strict_inner_splits", type=int, default=5,
                        help="Number of inner splits for strict matbench protocol")
    parser.add_argument("--strict_inner_fold", type=int, default=-1,
                        help="Inner fold id for strict matbench protocol (-1 means outer_fold mod inner_splits)")
    parser.add_argument("--strict_strategy_pool", type=str, default="none",
                        choices=["none", "boostv4_v1"],
                        help="Strict nested strategy selection pool. "
                             "boostv4_v1 jointly tracks reference/ema990/ema997/swa60 on inner-val.")
    parser.add_argument("--strict_inner_selection_only", action="store_true", default=False,
                        help="Strict protocol: run inner selection only, save selected strategy/epoch, and skip outer-test eval.")
    parser.add_argument("--strict_refit_only", action="store_true", default=False,
                        help="Strict protocol: refit on the full outer-train set using a preselected strategy/epoch, then eval on outer-test.")
    parser.add_argument("--strict_refit_strategy", type=str, default="reference",
                        choices=["reference", "ema990_opt", "ema997_opt", "swa60_fix"],
                        help="Strategy to use during strict outer-train refit.")
    parser.add_argument("--strict_selected_val_mae", type=float, default=float("nan"),
                        help="Inner-val MAE associated with the selected strict strategy, for metadata only.")
    parser.add_argument("--max_epochs_override", type=int, default=0,
                        help="Override MAX_EPOCHS. Used by strict refit to train for the selected epoch count.")
    parser.add_argument("--augment", action="store_true", default=False,
                        help="Enable data augmentation (coord jitter + DropEdge)")
    parser.add_argument("--log_target", action="store_true", default=False,
                        help="Apply log1p transform to targets (for heavy-tailed distributions)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    parser.add_argument("--no_time_limit", action="store_true", default=False,
                        help="Disable TIME_BUDGET, run full MAX_EPOCHS")
    parser.add_argument("--no_early_stop", action="store_true", default=False,
                        help="Disable patience-based early stopping, run all MAX_EPOCHS")
    parser.add_argument("--patience_override", type=int, default=0,
                        help="Override default PATIENCE (40); 0=keep default")
    parser.add_argument("--voronoi", action="store_true", default=False,
                        help="Use Voronoi graph construction instead of KNN")
    parser.add_argument("--voronoi_paper", action="store_true", default=False,
                        help="Use DenseGNN paper's Voronoi+ridge_area cache (.cache/{task}_graphs_voronoi_paper.pt)")
    parser.add_argument("--voronoi_min_ridge_area", type=float, default=-1.0,
                        help="DenseGNN VoronoiUnitCell min_ridge_area. Negative uses ref-paper task default.")
    parser.add_argument("--densegnn_no_ridge_area", action="store_true", default=False,
                        help="Use Voronoi graph topology but do not feed voronoi_ridge_area to DenseGNN edge embedding.")
    parser.add_argument("--densegnn_knn12", action="store_true", default=False,
                        help="Use DenseGNN source KNNUnitCell(k=12,tolerance=1e-9) graph cache")
    parser.add_argument("--densegnn_knn_k", type=int, default=0,
                        help="Use DenseGNN source KNNUnitCell(k=K,tolerance=1e-9) graph cache")
    parser.add_argument("--densegnn_knn12_reverse", action="store_true", default=False,
                        help="Diagnostic: use DenseGNN KNN12 graph cache with edge_index rows swapped")
    parser.add_argument("--site_feat_slice", type=str, default="",
                        help="Slice site_feat: 'start:end' (e.g. '18:50' for AGNI32 only). Empty=full 50d.")
    parser.add_argument("--init_uniform", action="store_true", default=False,
                        help="Use RandomUniform(-0.05, 0.05) initialization for densegnn_lite (paper init)")
    parser.add_argument("--agni24", action="store_true", default=False,
                        help="Override site_feats with AGNI 24-d cache (paper exact: 3 dirs × 8 etas)")
    parser.add_argument("--crystalnn61", action="store_true", default=False,
                        help="Override site_feats with CrystalNNFingerprint.from_preset('ops') 61-d cache")
    parser.add_argument("--densegnn_site_kind", type=str, default="",
                        choices=["", "agni24", "agni24_ops61", "agni32", "agni128_eta32",
                                 "agni128_eta32_ops61", "agni128_cutoffs",
                                 "crystalnn61", "agni128_cutoffs_ops61"],
                        help="Override DenseGNN site_feats with a source-style cache. "
                             "agni128_* are real 128-d AGNI features, not zero padding.")
    parser.add_argument("--densegnn_site_dim", type=int, default=0,
                        help="DenseGNN reproduction: pad/truncate site_feat to this input dim "
                             "(hyper files use AGNIFinger shape 128). 0=use actual dim.")
    parser.add_argument("--densegnn_no_site_feat", action="store_true", default=False,
                        help="DenseGNN reproduction: ignore site_feat/AGNI in atom embedding "
                             "(matches released run_matbench.py input-name mismatch)")
    parser.add_argument("--densegnn_raw_site_feat", action="store_true", default=False,
                        help="Do not z-score DenseGNN AGNI/OPS node inputs; kgcnn scaler applies to targets only.")
    parser.add_argument("--densegnn_no_mp_density", action="store_true", default=False,
                        help="DenseGNN reproduction: disable melting_point and density atom props; "
                             "matches the 1,717,889-param DenseGNN table configuration.")
    parser.add_argument("--densegnn_atom_props", type=str, default="",
                        help="Comma list of DenseGNN AtomEmbedding periodic-table props to include. "
                             "Allowed: mass,radius,en,ie,ox,mp,density. Empty keeps legacy defaults.")
    parser.add_argument("--poly_dataset_size", type=int, default=0,
                        help="KerasPolynomialDecaySchedule dataset_size for --scheduler poly_keras.")
    parser.add_argument("--poly_decay_epochs", type=int, default=800,
                        help="KerasPolynomialDecaySchedule epochs for --scheduler poly_keras.")
    parser.add_argument("--poly_lr_stop", type=float, default=1.0e-5,
                        help="KerasPolynomialDecaySchedule end learning rate for --scheduler poly_keras.")
    parser.add_argument("--asu_readout", type=str, default="source", choices=["source", "node"],
                        help="DenseGNN ASU readout. source matches released run_matbench.py; "
                             "node matches global_mlp=[1] with node-only input.")
    parser.add_argument("--asu_graph_pool", type=str, default="max", choices=["max", "sum", "mean"],
                        help="DenseGNN ASU graph-state pooling inside conv (released run_matbench.py: max)")
    parser.add_argument("--allow_big", action="store_true", default=False, help="Allow >6M params")
    parser.add_argument("--use_angle", action="store_true", default=False, help="Enable 3-body angle messages in TPT-Dense")
    parser.add_argument("--lite_pool", type=str, default="max", choices=["max", "sum", "mean"],
                        help="GINELITE edges→nodes pooling for densegnn_lite (paper: max)")
    parser.add_argument("--lite_graph_pool", type=str, default="max", choices=["max", "sum", "mean"],
                        help="GINELITE output edge→graph pooling for densegnn_lite (paper: max)")
    parser.add_argument("--lite_edge_mlp_layers", type=int, default=1,
                        help="GINELITE edge GraphMLP depth. Paper phonons/perov make_model configs use 1.")
    parser.add_argument("--head", type=str, default="l1", choices=["l1", "evi"],
                        help="Output head: l1 (single) or evi (NIG evidential)")
    parser.add_argument("--evi_lam", type=float, default=1.0,
                        help="Evidential reg coefficient")
    parser.add_argument("--evi_warmup", type=int, default=20,
                        help="L1 warmup epochs before switching to NIG NLL")
    parser.add_argument("--use_diffraction", action="store_true", default=False,
                        help="Enable reciprocal-space diffraction prior in TPT-Dense")
    parser.add_argument("--save_ckpt", type=str, default="",
                        help="Save best model checkpoint to this path after training")
    parser.add_argument("--load_ckpt", type=str, default="",
                        help="Load pretrained checkpoint before training (skip mismatched head)")
    parser.add_argument("--finetune_lr_factor", type=float, default=0.0,
                        help="If >0, backbone params use lr*factor, head uses lr (JMP-style fine-tune)")
    parser.add_argument("--node_dim", type=int, default=128,
                        help="Hidden dim for tpt_dense_* architectures (default 128; try 64 to match SE-series)")
    parser.add_argument("--readout_mode", type=str, default="triple",
                        choices=["triple", "edge_mean", "node_mean", "property_gate"],
                        help="Readout variant for TPT-Dense A search")
    parser.add_argument("--selected_topk", type=int, default=16,
                        help="Top-k selected matminer graph features for compact feature adapter")
    parser.add_argument("--feature_dropout", type=float, default=0.1,
                        help="Dropout on compact selected-feature adapter")
    parser.add_argument("--llrd", action="store_true", default=False,
                        help="JMP-style layer-wise LR decay for TPT-Dense: embed 0.3x, early 0.5x, late 0.7x, head 1.0x")
    parser.add_argument("--warmup_epochs", type=int, default=0,
                        help="Linear warmup epochs (10%%->100%%) before cosine decay (0=disabled). Use with --scheduler cosine or --llrd")
    parser.add_argument("--embed_mode", type=str, default="tri",
                        choices=["tri", "no_site", "no_mat2vec", "cgcnn_only"],
                        help="Node embedding mode: tri=all3, no_site, no_mat2vec, cgcnn_only")
    parser.add_argument("--aux_jmp_coef", type=float, default=0.0,
                        help="Auxiliary JMP feature reconstruction coefficient for JMP-inspired pretraining")
    parser.add_argument("--aux_jmp_only", action="store_true", default=False,
                        help="Train only with auxiliary JMP reconstruction loss")
    parser.add_argument("--num_experts", type=int, default=6,
                        help="Number of experts for MoE architecture")
    parser.add_argument("--expert_dim", type=int, default=32,
                        help="Per-expert hidden dimension for MoE")
    args = parser.parse_args()

    save_lock_path = None
    save_lock_fd = None
    if args.save_preds:
        save_path = Path(args.save_preds)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_lock_path = save_path.with_suffix(save_path.suffix + ".lock")
        try:
            save_lock_fd = os.open(str(save_lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(save_lock_fd, str(os.getpid()).encode("utf-8"))
        except FileExistsError:
            print(f"SKIP_IN_PROGRESS: {args.save_preds} lock exists at {save_lock_path}")
            return

        def _cleanup_save_lock():
            try:
                if save_lock_fd is not None:
                    os.close(save_lock_fd)
            except OSError:
                pass
            try:
                if save_lock_path is not None and save_lock_path.exists():
                    save_lock_path.unlink()
            except OSError:
                pass

        atexit.register(_cleanup_save_lock)

    task = args.task
    task_info = TASKS[task]

    t_start = time.time()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    # Load data
    tag = args.tag or "default"
    print(f"=== Autoresearch: {task} (SOTA={task_info['sota']}) tag={tag} ===")
    print(f"  Config: arch={args.arch} loss={args.loss} huber_d={args.huber_delta} "
          f"wd={args.weight_decay} drop={args.dropout} "
          f"gc={args.grad_clip} lr={args.lr} sched={args.scheduler} "
          f"opt={args.optimizer} node_res={args.node_residual} "
          f"edge_res={args.edge_residual} lds={args.use_lds}")
    # Override global DEPTH if specified
    if args.depth != DEPTH:
        DEPTH = args.depth
        print(f"  DEPTH overridden to {DEPTH}")
    # Override global EMBED_MODE if specified
    if args.embed_mode != 'tri':
        EMBED_MODE = args.embed_mode
        print(f"  EMBED_MODE overridden to {EMBED_MODE}")

    if task.startswith("jv_"):
        # Jarvis benchmark dataset
        from densegnn_torch.prepare import build_jarvis_graphs
        graphs, jarvis_raw = build_jarvis_graphs(
            task, cutoff=args.cutoff, max_neighbors=args.max_neighbors)
    elif args.densegnn_knn12_reverse:
        from densegnn_torch.preprocessing.densegnn_knn12 import build_densegnn_knn12_reverse_cache
        graphs = build_densegnn_knn12_reverse_cache(task)
    elif args.densegnn_knn_k > 0:
        from densegnn_torch.preprocessing.densegnn_knn12 import build_densegnn_knn_cache
        graphs = build_densegnn_knn_cache(task, k=args.densegnn_knn_k)
    elif args.densegnn_knn12:
        from densegnn_torch.preprocessing.densegnn_knn12 import build_densegnn_knn12_cache
        graphs = build_densegnn_knn12_cache(task)
    elif args.voronoi_paper:
        # Paper-faithful Voronoi cache with ridge_area (E,2) edge_attr
        min_ridge_area = args.voronoi_min_ridge_area
        if min_ridge_area < 0:
            min_ridge_area = 0.1 if task == 'perovskites' else 0.01
        mra_tag = str(min_ridge_area).replace('.', 'p')
        cache_path = os.path.join('.cache', f'{task}_graphs_voronoi_paper_mra{mra_tag}_kgcnnidx.pt')
        if not os.path.exists(cache_path):
            from densegnn_torch.preprocessing.voronoi_paper import build_voronoi_paper_cache
            graphs = build_voronoi_paper_cache(task, min_ridge_area=min_ridge_area)
        else:
            graphs = torch.load(cache_path, weights_only=False)
    elif args.voronoi:
        from densegnn_torch.prepare import build_graphs_voronoi
        graphs = build_graphs_voronoi(task)
    else:
        graphs = build_graphs(task, cutoff=args.cutoff, max_neighbors=args.max_neighbors)

    # Extra graph-level features (from matdata_diagnose failure analysis)
    if args.extra_graph_feat_cache:
        if not os.path.exists(args.extra_graph_feat_cache):
            raise FileNotFoundError(f'extra graph feat cache not found: {args.extra_graph_feat_cache}')
        _extra_data = torch.load(args.extra_graph_feat_cache, weights_only=False)
        _extra_feats = _extra_data['feats']  # (N, D)
        _extra_names = _extra_data.get('names', [])
        if _extra_feats.shape[0] != len(graphs):
            raise ValueError(f'extra feat count mismatch: {_extra_feats.shape[0]} vs {len(graphs)}')
        for g, f in zip(graphs, _extra_feats):
            g.selected_knowledge_feat = f.float()
        print(f"  Attached targeted graph-level features: {_extra_feats.shape} "
              f"({', '.join(_extra_names[:5])}{'...' if len(_extra_names) > 5 else ''})")

    # Auxiliary target for multi-task learning (e.g., log_kvrh + log_gvrh)
    _aux_task_info = None
    if args.aux_task:
        aux_cache = os.path.join(CACHE_DIR, f'{args.aux_task}_graphs.pt')
        if not os.path.exists(aux_cache):
            raise FileNotFoundError(f'aux_task cache missing: {aux_cache}')
        aux_graphs = torch.load(aux_cache, weights_only=False)
        if len(aux_graphs) != len(graphs):
            raise ValueError(f'aux_task length mismatch: {args.aux_task}={len(aux_graphs)} vs {task}={len(graphs)}')
        aux_ys = [float(g.y.item()) for g in aux_graphs]
        for g, ay in zip(graphs, aux_ys):
            g.y_aux = torch.tensor([ay], dtype=g.y.dtype)
        # Fit linear coupling: y_aux ≈ a * y_main + b  (physical consistency)
        _main_ys = np.array([float(g.y.item()) for g in graphs])
        _aux_ys_arr = np.array(aux_ys)
        _a, _b = np.polyfit(_main_ys, _aux_ys_arr, 1)
        _aux_task_info = {
            'task': args.aux_task,
            'weight': args.aux_weight,
            'consistency_weight': args.aux_consistency_weight,
            'linear_a': float(_a),
            'linear_b': float(_b),
        }
        _residual = _aux_ys_arr - (_a * _main_ys + _b)
        _r2 = 1 - _residual.var() / (_aux_ys_arr.var() + 1e-12)
        print(f"  Multi-task: {task} + aux={args.aux_task}")
        print(f"    linear coupling: y_aux ≈ {_a:+.3f}*y_main {_b:+.3f}  (R²={_r2:.3f})")
        print(f"    aux_weight={args.aux_weight}, consistency_weight={args.aux_consistency_weight}")

    custom_train_idx, custom_val_idx = (None, None)
    strict_test_idx = None
    strict_inner_fold = None
    if args.split_json and args.strict_matbench:
        raise ValueError("--split_json and --strict_matbench cannot be used together")
    if args.strict_inner_selection_only and args.strict_refit_only:
        raise ValueError("--strict_inner_selection_only and --strict_refit_only are mutually exclusive")
    if args.strict_matbench and not args.strict_refit_only:
        raise ValueError(
            "The inner-split strict Matbench protocol has been removed from the "
            "active workflow because it is not aligned with ref-paper/Matbench "
            "benchmark submissions. Use --strict_matbench --strict_refit_only "
            "to train on the full official train_val split and evaluate the "
            "official test split."
        )
    if args.split_json:
        custom_train_idx, custom_val_idx = load_custom_split(args.split_json)
        print(f"  Using custom split: train={len(custom_train_idx)} val={len(custom_val_idx)}")
    elif args.strict_matbench:
        if args.strict_refit_only:
            custom_train_idx, strict_test_idx = get_strict_matbench_outer_split(
                len(graphs), args.fold, seed=args.strict_outer_seed
            )
            custom_train_idx = list(custom_train_idx)
            custom_val_idx = list(custom_train_idx)
            strict_inner_fold = None
            print(
                f"  Strict matbench refit: outer_seed={args.strict_outer_seed} "
                f"outer_fold={args.fold} train={len(custom_train_idx)} "
                f"test={len(strict_test_idx)} strategy={args.strict_refit_strategy} "
                f"epochs={args.max_epochs_override or MAX_EPOCHS}"
            )
        else:
            custom_train_idx, custom_val_idx, strict_test_idx, strict_inner_fold = get_strict_matbench_nested_split(
                len(graphs),
                args.fold,
                outer_seed=args.strict_outer_seed,
                inner_splits=args.strict_inner_splits,
                inner_fold=args.strict_inner_fold,
            )
            print(
                f"  Strict matbench protocol: outer_seed={args.strict_outer_seed} "
                f"outer_fold={args.fold} inner_fold={strict_inner_fold} "
                f"train={len(custom_train_idx)} val={len(custom_val_idx)} test={len(strict_test_idx)}"
            )

    # Target transform (for heavy-tail datasets like dielectric, skew>5)
    _y_transform_info = None
    if args.target_transform == "log1p":
        import math as _math
        _y_orig = [float(g.y.item()) for g in graphs]
        if args.strict_matbench:
            fit_idx = custom_train_idx
            _y_fit = [_y_orig[i] for i in fit_idx]
        else:
            _y_fit = _y_orig
        _y_min = min(_y_fit)
        _y_offset = float(-_y_min + 1e-3)    # ensures all positive after shift
        for g in graphs:
            _v = float(g.y.item())
            g.y = torch.tensor([_math.log1p(_v + _y_offset)], dtype=g.y.dtype)
        _y_transform_info = ("log1p", _y_offset)
        _orig_y_arr = np.asarray(_y_orig)
        print(f"  Target transform: log1p with offset={_y_offset:.4f}  "
              f"[raw y: {_y_min:.3f}..{max(_y_fit):.3f}, "
              f"log y: {float(graphs[0].y.item()):.3f}..{_math.log1p(_orig_y_arr.max()+_y_offset):.3f}]")

    # Pre-compute entropy features for entropy-aware architectures
    if args.arch == 'em4_entropy':
        raise RuntimeError(
            "em4_entropy is an archived route experiment and is not part of the "
            "self-contained DenseGNN reproduction package."
        )
    raw_list = None
    site_feats = load_site_features(task)
    if site_feats is None:
        # Try to compute, but fall back to zeros if too slow / fails
        try:
            if task.startswith("jv_"):
                raw_list = jarvis_raw  # already loaded above
            else:
                raw_list = build_raw_list(task)
            site_feats = compute_site_features(raw_list, task)
        except Exception as e:
            print(f"  Site features failed ({e}), using zeros")
            site_feats = None
    if site_feats is None:
        # Zero-fill site features (model still works via Mat2Vec+CGCNN)
        print(f"  WARNING: Using zero site features for {task}")
        site_feats = [torch.zeros(g.z.shape[0], SITE_FEAT_DIM) for g in graphs]

    # Override site_feats with DenseGNN paper/source site-feature caches if requested.
    densegnn_site_kind = args.densegnn_site_kind
    if args.agni24:
        densegnn_site_kind = 'agni24'
    if args.crystalnn61:
        densegnn_site_kind = 'crystalnn61'
    densegnn_site_dim_actual = int(site_feats[0].shape[-1]) if len(site_feats) else SITE_FEAT_DIM

    if densegnn_site_kind:
        kind = densegnn_site_kind
        cache_path = os.path.join('.cache', f'{task}_{kind}.pt')
        if not os.path.exists(cache_path):
            from densegnn_torch.preprocessing.site_features import build as build_densegnn_site_features
            site_feats = build_densegnn_site_features(task, kind=kind)
        else:
            print(f"  Overriding site_feats with {kind} cache: {cache_path}")
            site_feats = torch.load(cache_path, weights_only=False)
        densegnn_site_dim_actual = int(site_feats[0].shape[-1]) if len(site_feats) else densegnn_site_dim_actual

    if args.densegnn_site_dim > 0 and args.arch.startswith("densegnn_"):
        target_dim = int(args.densegnn_site_dim)
        coerced = []
        for sf in site_feats:
            cur_dim = int(sf.shape[-1])
            if cur_dim < target_dim:
                pad = torch.zeros(sf.shape[0], target_dim - cur_dim, dtype=sf.dtype)
                sf = torch.cat([sf, pad], dim=-1)
            elif cur_dim > target_dim:
                sf = sf[:, :target_dim]
            coerced.append(sf)
        site_feats = coerced
        print(f"  DenseGNN site_feat coerced to {target_dim}d "
              f"(source dim {cur_dim}d on last graph)")
        densegnn_site_dim_actual = target_dim

    # Ortho architecture: compute composition + structure features
    if args.arch in ("spec_ortho", "spec_aug", "se_ft_b", "se_ft_c"):
        from spectral_ortho import compute_composition_features, compute_structure_features
        comp_feats = compute_composition_features(graphs, task)
        for g, cf in zip(graphs, comp_feats):
            g.comp_feat = cf
        if raw_list is None:
            if task.startswith("jv_"):
                raw_list = jarvis_raw
            else:
                raw_list = build_raw_list(task)
        struct_feats = compute_structure_features(raw_list, task)
        for g, sf in zip(graphs, struct_feats):
            g.struct_feat = sf
        print(f"  Attached comp_feat(20d) + struct_feat(10d) for spec_ortho")

    # K-space diffraction: attach fractional coordinates for tpt_dense_d_kspace
    if args.arch in ("tpt_dense_d_kspace", "tpt_dense_6m_periodic_v4", "tpt_dense_6m_paq_v4"):
        if raw_list is None:
            if task.startswith("jv_") and 'jarvis_raw' in locals():
                raw_list = jarvis_raw
            else:
                raw_list = build_raw_list(task)
        print(f"  Attaching lattice + fractional coords (frac_pos) for {args.arch}...")
        _first = graphs[0]
        if not getattr(_first, '_has_frac_pos', False):
            for _g, _raw in zip(graphs, raw_list):
                _lattice = _raw.lattice.float()                        # (3, 3) rows=lattice vecs
                _lattice_inv = torch.linalg.inv(_lattice)              # (3, 3)
                _g.lattice = _lattice
                _g.frac_pos = (_g.pos @ _lattice_inv.T).clamp(0.0, 1.0)  # (N, 3) fractional
                _g._has_frac_pos = True
        print(f"  lattice + frac_pos attached to {len(graphs)} graphs")

    # Composition features for TPTDense composition-enhanced variants
    if args.arch in ("tpt_dense_e_comp", "tpt_dense_f_cse", "tpt_dense_e_comp_boost", "tpt_dense_e_comp_resboost", "tpt_dense_elastic_coupled", "tpt_dense_xattn_align_boost", "tpt_dense_xattn_resalign_boost", "tpt_dense_xattn_ctxalign_boost", "tpt_dense_e_comp_phys_boost", "tpt_dense_e_comp_mr_boost", "tpt_dense_e_comp_boost_v4attn", "tpt_dense_e_comp_boost_last", "tpt_dense_e_comp_align_boost", "tpt_dense_e_comp_disentangle_boost", "tpt_dense_e_comp_graphalign_boost", "tpt_dense_e_comp_filmalign_boost", "tpt_dense_e_comp_sta_boost", "tpt_dense_6m_repfuse_v1", "tpt_dense_6m_router_v1") or args.arch.startswith("tpt_dense_6m_align_"):
        from spectral_ortho import compute_composition_features
        comp_feats = compute_composition_features(graphs, task)
        for g, cf in zip(graphs, comp_feats):
            g.comp_feat = cf
        print(f"  Attached comp_feat(20d) for {args.arch}: {len(graphs)} graphs")
    if args.arch in ("tpt_dense_e_comp_phys_boost", "tpt_dense_e_comp_mr_boost", "tpt_dense_6m_symmrouter_v1"):
        from spectral_ortho import compute_structure_features
        if raw_list is None:
            if task.startswith("jv_") and 'jarvis_raw' in locals():
                raw_list = jarvis_raw
            else:
                raw_list = build_raw_list(task)
        struct_feats = compute_structure_features(raw_list, task)
        for g, sf in zip(graphs, struct_feats):
            g.struct_feat = sf
        print(f"  Attached struct_feat(10d) for {args.arch}: {len(graphs)} graphs")

    # Equivariant backbones need per-graph lattice for PBC edge wrapping
    if args.arch in ("tpt_equi_v1", "tpt_equi_v2", "tpt_equi_v3", "tpt_equi_dense"):
        os.environ.setdefault('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD', '1')
        if raw_list is None:
            raw_list = build_raw_list(task)
        for _g, _raw in zip(graphs, raw_list):
            _g.lattice = _raw.lattice.float()                        # (3, 3)
        print(f"  Attached lattice (3,3) for equivariant arch: {len(graphs)} graphs")

    # JMP graphs for se_tri_prior_ft (full JMP backbone fine-tuning)
    if args.arch == "se_tri_prior_ft":
        from build_jmp_graphs import build_jmp_graphs_for_task
        jmp_graphs = build_jmp_graphs_for_task(task, max_neighbors=30)
        # Attach JMP graph attributes (main_*, a2a_*, a2ee2a_*, qint_*, cell, natoms, tags, fixed)
        # to existing graphs so the dataloader yields one Batch with both formats
        jmp_attr_keys = ['cell', 'natoms', 'tags', 'fixed', 'atomic_numbers']
        graph_prefixes = ['main_', 'a2a_', 'a2ee2a_', 'qint_']
        for g, jg in zip(graphs, jmp_graphs):
            # Per-graph attrs
            for k in jmp_attr_keys:
                if hasattr(jg, k):
                    setattr(g, k, getattr(jg, k))
            # Sub-graph attrs (all keys starting with main_/a2a_/a2ee2a_/qint_)
            for k in jg.keys():
                if any(k.startswith(p) for p in graph_prefixes):
                    setattr(g, k, getattr(jg, k))
        print(f"  Attached JMP cutoff-12 graphs (main/a2a/a2ee2a/qint) to {len(graphs)} structures")

    # JMP deep features for se_jmp_deep
    if args.arch in ("se_jmp_deep", "se_jmp_mean", "se_jmp_2e",
                     "jmp_edge_gated", "jmp_gated_mlp", "jmp_cont_filter",
                     "se_hybrid", "se_hybrid3", "se_dwa", "se_dwa7",
                   "se_tri_prior", "se_tri_prior6", "se_tri_prior8",
                   "tpt_dense", "tpt_dense_v4", "tpt_dense_v5_elastic", "tpt_dense_v5_perov", "tpt_dense_v6_jmp",
                   "tpt_dense_a_nojmp", "tpt_dense_b_jmpin", "tpt_dense_c_jmpdeep",
                   "tpt_dense_v7_jmppt"):
        jmp_cache = os.path.join(CACHE_DIR, f'{task}_jmp_deep_256d.pt')
        if os.path.exists(jmp_cache):
            jmp_feats = torch.load(jmp_cache, weights_only=False)
            for g, jf in zip(graphs, jmp_feats):
                g.jmp_feat = jf
            print(f"  Attached JMP deep features (256d) for {len(graphs)} graphs")
        else:
            print(f"  WARNING: JMP deep features not found at {jmp_cache}")
            print(f"  Run: python extract_jmp_features.py --task {task}")
            for g in graphs:
                g.jmp_feat = torch.zeros(g.z.shape[0], 256)

    if task == "perovskites" and args.arch in ("perov_moe", "perov_dir", "perov_hybrid_moe", "perov_kmoe", "perov_alignn_lite", "perov_comp_state", "perov_phase_proxy_expert", "unimat_smoe", "unimat_smoe_v2", "hses_v1", "hses_v2", "hses_c", "proto4", "tpt_dense_perov_role_prior"):
        if raw_list is None:
            raw_list = build_raw_list(task)
        attach_perovskite_features(graphs, raw_list)
        print("  Attached perovskite role/global/edge descriptors")

    if task in ('log_kvrh', 'log_gvrh') and args.arch in ('knowledge_tail_kvrh_v1', 'knowledge_regime_gvrh_v1'):
        attach_matminer_knowledge_features(graphs, task)
        print('  Attached matminer knowledge descriptors')

    if task in ('log_kvrh', 'log_gvrh') and args.arch in ('matminer_selected_adapter', 'geo_knowledge_hybrid', 'tpt_dense_cfa'):
        sel_idx = attach_selected_matminer_features(graphs, task, fold=args.fold, topk=args.selected_topk)
        print(f'  Attached selected matminer descriptors: {len(sel_idx)} dims')

    # Log-transform targets for heavy-tailed distributions (jdft2d)
    if args.log_target:
        print("  Applying log1p target transform")
        for g in graphs:
            g.y = torch.log1p(g.y.clamp(min=0))  # clamp for safety

    train_loader, val_loader, label_mean, label_std, sf_mean, sf_std = \
        make_dataloaders(
            graphs,
            site_feats,
            fold=args.fold,
            batch_size=args.batch_size,
            train_idx=custom_train_idx,
            val_idx=custom_val_idx,
            train_workers=args.train_workers,
            val_workers=args.val_workers,
            normalize_site_feats=not args.densegnn_raw_site_feat,
        )
    test_loader = None
    if strict_test_idx is not None:
        from torch_geometric.loader import DataLoader
        test_data = [graphs[i] for i in strict_test_idx]
        test_loader = DataLoader(
            test_data,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.val_workers,
            pin_memory=True,
            persistent_workers=(args.val_workers > 0),
        )

    pgv2_graph_desc = None
    if args.arch in ("tpt_dense_a_nojmp_pgv2", "tpt_dense_a_nojmp_pgv3"):
        if custom_train_idx is not None:
            _tr_idx = custom_train_idx
        else:
            _tr_idx, _ = get_fold_splits(len(graphs), fold=args.fold)
        _y = np.asarray([
            float(torch.as_tensor(graphs[int(i)].y).reshape(-1)[0].item())
            for i in _tr_idx
        ], dtype=np.float32)
        _q10, _q50, _q90, _q95 = np.quantile(_y, [0.10, 0.50, 0.90, 0.95])
        _iqr = float(np.quantile(_y, 0.75) - np.quantile(_y, 0.25))
        _eps = 1e-6
        _dist_desc = [
            float(np.log1p(abs(_y.mean()))),
            float(np.log1p(_y.std())),
            float((_q90 - _q50) / (abs(_q50 - _q10) + _eps)),
            float((_y.max() - _q90) / (abs(_q90 - _q10) + _eps)),
            float(_iqr / (abs(_q50) + _eps)),
            float(np.mean(_y > _q90)),
            float(np.mean(_y > _q95)),
            float(np.log1p(abs(_y.max()))),
        ]
        _task_desc = {
            'jdft2d':      [1.0, 0.0, 0.0, 0.0, 0.0, 0.3],
            'phonons':     [0.0, 1.0, 0.0, 0.0, 0.0, 0.6],
            'dielectric':  [0.0, 0.0, 1.0, 0.0, 0.0, 0.7],
            'log_kvrh':    [0.0, 0.0, 0.0, 1.0, 0.0, 1.0],
            'log_gvrh':    [0.0, 0.0, 0.0, 1.0, 0.0, 1.0],
            'perovskites': [0.0, 0.0, 0.0, 0.0, 1.0, 0.5],
        }.get(task, [0.0, 0.0, 0.0, 0.0, 0.0, 0.5])
        pgv2_graph_desc = _task_desc + _dist_desc
        print("  PG train-distribution descriptor: "
              f"q10={_q10:.4g} q50={_q50:.4g} q90={_q90:.4g} "
              f"q95={_q95:.4g} max={_y.max():.4g}")

    # Model — apply architectural flags
    if args.node_residual:
        # Monkey-patch FusionBlock to add node residual
        _orig_fb_forward = FusionBlock.forward
        def _fb_forward_with_residual(self, h, e, state, pos, edge_index,
                                       angle_index, batch, batch_edge, batch_size):
            h_new = h + self.node_norm(self.conv(h, edge_index, e))
            e_3b = self.edge_norm(self.triplet(e, pos, edge_index, angle_index))
            e_new, state_new = self.state_update(
                h_new, e_3b, state, edge_index, batch, batch_edge, batch_size)
            return h_new, e_new, state_new
        FusionBlock.forward = _fb_forward_with_residual

    if args.edge_residual:
        _orig_gsu_forward = GraphStateUpdate.forward
        def _gsu_forward_with_residual(self, n, e, state, edge_index, batch,
                                        batch_edge, batch_size):
            src, dst = edge_index[0], edge_index[1]
            e_new = self.edge_mlp(torch.cat([n[dst], n[src], e,
                                              state[batch_edge]], dim=-1))
            mean_e = scatter_mean(e_new, batch_edge, dim_size=batch_size)
            mean_n = scatter_mean(n, batch, dim_size=batch_size)
            state_new = self.state_mlp(torch.cat([mean_e, mean_n, state], dim=-1))
            return e + e_new, state_new  # edge residual
        GraphStateUpdate.forward = _gsu_forward_with_residual

    _densegnn_atom_props = None
    if args.densegnn_atom_props:
        allowed_props = {"mass", "radius", "en", "ie", "ox", "mp", "density"}
        requested_props = {
            x.strip() for x in args.densegnn_atom_props.split(",") if x.strip()
        }
        unknown_props = sorted(requested_props - allowed_props)
        if unknown_props:
            raise ValueError(f"Unknown --densegnn_atom_props entries: {unknown_props}")
        _densegnn_atom_props = {k: (k in requested_props) for k in allowed_props}

    if args.arch == "se_dwa":
        from spectral_dwa import SpectralDWA
        model = SpectralDWA(node_dim=128, edge_dim=128, state_dim=128, depth=5).to(device)
    elif args.arch == "se_dwa7":
        from spectral_dwa import SpectralDWA
        model = SpectralDWA(node_dim=128, edge_dim=128, state_dim=128, depth=7).to(device)
    elif args.arch == "se_tri_prior":
        from spectral_tri_prior import SpectralTriPrior
        model = SpectralTriPrior(node_dim=128, edge_dim=128, state_dim=128,
                                  depth=6, block_size=2).to(device)
    elif args.arch == "se_tri_prior6":
        from spectral_tri_prior import SpectralTriPrior
        model = SpectralTriPrior(node_dim=128, edge_dim=128, state_dim=128,
                                  depth=6, block_size=3).to(device)
    elif args.arch == "se_tri_prior8":
        from spectral_tri_prior import SpectralTriPrior
        model = SpectralTriPrior(node_dim=128, edge_dim=128, state_dim=128,
                                  depth=8, block_size=2).to(device)
    elif args.arch == "se_tri_prior_ft":
        from spectral_tri_prior_ft import SpectralTriPriorFT
        # phonons benefits from max reduction (per JMP recipe)
        reduction = 'max' if args.task == 'phonons' else 'mean'
        model = SpectralTriPriorFT(node_dim=128, edge_dim=128, state_dim=128,
                                    depth=6, block_size=2,
                                    reduction=reduction).to(device)
        print(f"  SE-TriPrior-FT loaded with reduction={reduction}")
        print(f"  JMP params: {sum(p.numel() for p in model.jmp_parameters()):,}")
        print(f"  non-JMP params: {sum(p.numel() for p in model.non_jmp_parameters()):,}")
    elif args.arch == "se_hybrid":
        from spectral_hybrid import SpectralHybrid
        model = SpectralHybrid(node_dim=128, edge_dim=128, state_dim=128, depth=5).to(device)
    elif args.arch == "se_hybrid3":
        from spectral_hybrid import SpectralHybrid
        model = SpectralHybrid(node_dim=128, edge_dim=128, state_dim=128, depth=3).to(device)
    elif args.arch.startswith("bb_"):
        from backbone_sweep import create_backbone
        model = create_backbone(args.arch).to(device)
    elif args.arch in ("jmp_edge_gated", "jmp_gated_mlp", "jmp_cont_filter"):
        from spectral_jmp_backbones import SpectralJMPBackbone
        conv_type = args.arch.replace('jmp_', '')
        model = SpectralJMPBackbone(node_dim=128, edge_dim=128, state_dim=128,
                                     conv_type=conv_type).to(device)
    elif args.arch == "se_jmp_2e":
        from spectral_jmp_2e import SpectralJMP2Expert
        model = SpectralJMP2Expert(node_dim=128, edge_dim=128, state_dim=128).to(device)
    elif args.arch == "se_jmp_mean":
        from spectral_jmp_deep_mean import SpectralJMPDeepMean
        model = SpectralJMPDeepMean(node_dim=128, edge_dim=128, state_dim=128).to(device)
    elif args.arch == "se_jmp_deep":
        from spectral_jmp_deep import SpectralJMPDeep
        model = SpectralJMPDeep(node_dim=128, edge_dim=128, state_dim=128).to(device)
    elif args.arch == "se_jmp":
        from spectral_jmp import SpectralJMP
        model = SpectralJMP(node_dim=128, edge_dim=128, state_dim=128).to(device)
    elif args.arch in ("se_ft_a", "se_ft_b", "se_ft_c"):
        from spectral_finetune import SpectralFinetune
        variant = args.arch[-1].upper()  # 'A', 'B', 'C'
        model = SpectralFinetune(node_dim=128, edge_dim=128, state_dim=128, variant=variant).to(device)
    elif args.arch == "spec_aug":
        from spectral_aug import SpectralAug
        model = SpectralAug(node_dim=128, edge_dim=128, state_dim=128).to(device)
    elif args.arch == "spec_ortho":
        from spectral_ortho import SpectralOrtho
        model = SpectralOrtho(node_dim=128, edge_dim=128, state_dim=128).to(device)
    elif args.arch == "spec_plus":
        from spectral_plus import SpectralEmbMoEPlus
        model = SpectralEmbMoEPlus(node_dim=128, edge_dim=128, state_dim=128).to(device)
    elif args.arch == "spec_adapt":
        from spectral_adaptive import SpectralAdaptive
        model = SpectralAdaptive(node_dim=128, edge_dim=128, state_dim=128).to(device)
    elif args.arch == "spec_v2":
        from spectral_adaptive_v2 import SpectralCrossEnrich
        model = SpectralCrossEnrich(node_dim=128, edge_dim=128, state_dim=128).to(device)
    elif args.arch == "spec_v3":
        from spectral_adaptive_v2 import SpectralHierExpert
        model = SpectralHierExpert(node_dim=128, edge_dim=128, state_dim=128).to(device)
    elif args.arch == "spec_c":
        from spectral_compact import SpectralCompact
        model = SpectralCompact(node_dim=128, edge_dim=128, state_dim=128).to(device)
    elif args.arch == "hier_c":
        from spectral_compact import SpectralHierCompact
        model = SpectralHierCompact(node_dim=128, edge_dim=128, state_dim=128).to(device)
    elif args.arch == "spec_hier":
        from spectral_hier import SpectralHierarchical
        model = SpectralHierarchical(node_dim=128, edge_dim=128, state_dim=128).to(device)
    elif args.arch == "spec_emb_p0":
        from spectral_emb_moe import SpectralEmbMoE
        _nd = args.node_dim
        model = SpectralEmbMoE(node_dim=_nd, edge_dim=_nd, state_dim=_nd).to(device)
    elif args.arch == "spec_emb":
        from spectral_emb_moe import SpectralEmbMoE
        _nd = args.node_dim
        model = SpectralEmbMoE(node_dim=_nd, edge_dim=_nd, state_dim=_nd).to(device)
    elif args.arch == "tpt_dense":
        from densegnn_torch.models.tpt_dense import TPTDense
        _nd = args.node_dim
        model = TPTDense(
            node_dim=_nd, edge_dim=_nd, global_dim=_nd,
            depth=args.depth, snapshot_every=2,
            gauss_bins=32, gauss_distance=10.0,
            head_type=args.head,
            use_diffraction=args.use_diffraction,
        ).to(device)
    elif args.arch == "tpt_dense_v4":
        from densegnn_torch.models.tpt_dense import TPTDense
        model = TPTDense(
            node_dim=128, edge_dim=128, global_dim=128,
            depth=6, snapshot_every=2,
            gauss_bins=32, gauss_distance=10.0,
            head_type=args.head,
            use_angle=True, attn_mode='v4',
        ).to(device)
    elif args.arch == "tpt_dense_v5_elastic":
        from densegnn_torch.models.tpt_dense import TPTDense
        model = TPTDense(
            node_dim=128, edge_dim=128, global_dim=128,
            depth=6, snapshot_every=2,
            gauss_bins=32, gauss_distance=10.0,
            head_type=args.head,
            use_angle=False, attn_mode='v3',
            specialist_mode='elastic',
        ).to(device)
    elif args.arch == "tpt_dense_v5_perov":
        from densegnn_torch.models.tpt_dense import TPTDense
        model = TPTDense(
            node_dim=128, edge_dim=128, global_dim=128,
            depth=6, snapshot_every=2,
            gauss_bins=32, gauss_distance=10.0,
            head_type=args.head,
            use_angle=False, attn_mode='v3',
            specialist_mode='perov',
        ).to(device)
    elif args.arch == "tpt_dense_v6_jmp":
        from densegnn_torch.models.tpt_dense import TPTDense
        model = TPTDense(
            node_dim=128, edge_dim=128, global_dim=128,
            depth=6, snapshot_every=2,
            gauss_bins=32, gauss_distance=10.0,
            head_type=args.head,
            use_angle=False, attn_mode='v3',
            adapter_mode='jmp',
        ).to(device)
    elif args.arch == "tpt_dense_v7_jmppt":
        from densegnn_torch.models.tpt_dense import TPTDense
        model = TPTDense(
            node_dim=128, edge_dim=128, global_dim=128,
            depth=6, snapshot_every=2,
            gauss_bins=32, gauss_distance=10.0,
            head_type='l1',
            use_angle=False, attn_mode='v3',
            aux_mode='jmp_recon',
        ).to(device)
    elif args.arch == "tpt_dense_a_nojmp":
        from densegnn_torch.models.tpt_dense import TPTDense
        _nd = args.node_dim
        model = TPTDense(
            node_dim=_nd, edge_dim=_nd, global_dim=_nd,
            depth=args.depth, snapshot_every=2,
            gauss_bins=32, gauss_distance=10.0,
            head_type=args.head,
            use_angle=False, attn_mode='v3',
            readout_mode=args.readout_mode,
            jmp_mode='none',
        ).to(device)
    elif args.arch == "tpt_dense_a_nojmp_angle":
        from densegnn_torch.models.tpt_dense import TPTDense
        _nd = args.node_dim
        model = TPTDense(
            node_dim=_nd, edge_dim=_nd, global_dim=_nd,
            depth=args.depth, snapshot_every=2,
            gauss_bins=32, gauss_distance=10.0,
            head_type=args.head,
            use_angle=True, attn_mode='v3',
            readout_mode=args.readout_mode,
            jmp_mode='none',
        ).to(device)
    elif args.arch == "tpt_dense_a_nojmp_pg":
        # Property-aware graph/readout strategy: no JMP, angle-enabled backbone,
        # and a physics descriptor that gates triple vs edge_mean readout.
        from densegnn_torch.models.tpt_dense import TPTDense
        _nd = args.node_dim
        _prop_desc = {
            # [2D, vibrational, dielectric, elastic, perovskite, edge-dominated]
            'jdft2d':      [1.0, 0.0, 0.0, 0.0, 0.0, 0.3],
            'phonons':     [0.0, 1.0, 0.0, 0.0, 0.0, 0.6],
            'dielectric':  [0.0, 0.0, 1.0, 0.0, 0.0, 0.7],
            'log_kvrh':    [0.0, 0.0, 0.0, 1.0, 0.0, 1.0],
            'log_gvrh':    [0.0, 0.0, 0.0, 1.0, 0.0, 1.0],
            'perovskites': [0.0, 0.0, 0.0, 0.0, 1.0, 0.5],
        }.get(task, [0.0, 0.0, 0.0, 0.0, 0.0, 0.5])
        model = TPTDense(
            node_dim=_nd, edge_dim=_nd, global_dim=_nd,
            depth=args.depth, snapshot_every=2,
            gauss_bins=32, gauss_distance=10.0,
            head_type=args.head,
            use_angle=True, attn_mode='v3',
            readout_mode='property_gate',
            jmp_mode='none',
            property_descriptor=_prop_desc,
        ).to(device)
    elif args.arch == "tpt_dense_a_nojmp_pgv2":
        # PG-v2: no JMP, angle-enabled backbone, property-gated readout, and
        # train-distribution-aware short/mid/long edge strategy gate.
        from densegnn_torch.models.tpt_dense import TPTDense
        _nd = args.node_dim
        _prop_desc = {
            # [2D, vibrational, dielectric, elastic, perovskite, edge-dominated]
            'jdft2d':      [1.0, 0.0, 0.0, 0.0, 0.0, 0.3],
            'phonons':     [0.0, 1.0, 0.0, 0.0, 0.0, 0.6],
            'dielectric':  [0.0, 0.0, 1.0, 0.0, 0.0, 0.7],
            'log_kvrh':    [0.0, 0.0, 0.0, 1.0, 0.0, 1.0],
            'log_gvrh':    [0.0, 0.0, 0.0, 1.0, 0.0, 1.0],
            'perovskites': [0.0, 0.0, 0.0, 0.0, 1.0, 0.5],
        }.get(task, [0.0, 0.0, 0.0, 0.0, 0.0, 0.5])
        model = TPTDense(
            node_dim=_nd, edge_dim=_nd, global_dim=_nd,
            depth=args.depth, snapshot_every=2,
            gauss_bins=32, gauss_distance=10.0,
            head_type=args.head,
            use_angle=True, attn_mode='v3',
            readout_mode='property_gate',
            jmp_mode='none',
            property_descriptor=_prop_desc,
            graph_gate_descriptor=pgv2_graph_desc,
        ).to(device)
    elif args.arch == "tpt_dense_a_nojmp_pgv3":
        # PG-v3: no JMP, angle-enabled backbone, property-gated readout, and
        # sample-level graph-stat tail adapter. This targets heavy-tail folds
        # where fold-level edge scaling was insufficient.
        from densegnn_torch.models.tpt_dense import TPTDense
        _nd = args.node_dim
        _prop_desc = {
            'jdft2d':      [1.0, 0.0, 0.0, 0.0, 0.0, 0.3],
            'phonons':     [0.0, 1.0, 0.0, 0.0, 0.0, 0.6],
            'dielectric':  [0.0, 0.0, 1.0, 0.0, 0.0, 0.7],
            'log_kvrh':    [0.0, 0.0, 0.0, 1.0, 0.0, 1.0],
            'log_gvrh':    [0.0, 0.0, 0.0, 1.0, 0.0, 1.0],
            'perovskites': [0.0, 0.0, 0.0, 0.0, 1.0, 0.5],
        }.get(task, [0.0, 0.0, 0.0, 0.0, 0.0, 0.5])
        model = TPTDense(
            node_dim=_nd, edge_dim=_nd, global_dim=_nd,
            depth=args.depth, snapshot_every=2,
            gauss_bins=32, gauss_distance=10.0,
            head_type=args.head,
            use_angle=True, attn_mode='v3',
            readout_mode='property_gate',
            jmp_mode='none',
            property_descriptor=_prop_desc,
            graph_stat_descriptor=pgv2_graph_desc,
        ).to(device)
    elif args.arch == "tpt_dense_d_kspace":
        # K-space diffraction prior: dim=320 (fixed optimal), use_diffraction=True
        # DiffractionPrior uses fractional coords (frac_pos attached above) for
        # physically correct structure factors F(H) = Σ_n f_n·exp(2πi·r_frac·H)
        from densegnn_torch.models.tpt_dense import TPTDense
        _nd = args.node_dim  # default 320 recommended
        model = TPTDense(
            node_dim=_nd, edge_dim=_nd, global_dim=_nd,
            depth=args.depth, snapshot_every=2,
            gauss_bins=32, gauss_distance=10.0,
            head_type=args.head,
            use_angle=False, attn_mode='v3',
            readout_mode=args.readout_mode,
            jmp_mode='none',
            use_diffraction=True,
            diffraction_max_hkl=2,   # 26 symmetry-closed HKL indices
            diffraction_num_hkl=26,
        ).to(device)
    elif args.arch == "tpt_dense_cfa":
        from densegnn_torch.models.tpt_dense import TPTDense
        _nd = args.node_dim
        model = TPTDense(
            node_dim=_nd, edge_dim=_nd, global_dim=_nd,
            depth=args.depth, snapshot_every=2,
            gauss_bins=32, gauss_distance=10.0,
            head_type='l1',
            use_angle=False, attn_mode='v3',
            readout_mode='edge_mean',
            jmp_mode='none',
            compact_feat_dim=args.selected_topk,
            compact_feat_dropout=args.feature_dropout,
        ).to(device)
    elif args.arch == "tpt_dense_e_comp":
        # Composition-augmented TPTDense: comp_feats_20d pooled (mean+max→40d→32d) appended to readout
        # Use optimal dims: kvrh/gvrh dim=320, perovskites dim=256 (set via --node_dim)
        from densegnn_torch.models.tpt_dense import TPTDense
        _nd = args.node_dim
        model = TPTDense(
            node_dim=_nd, edge_dim=_nd, global_dim=_nd,
            depth=args.depth, snapshot_every=2,
            gauss_bins=32, gauss_distance=10.0,
            head_type=args.head,
            use_angle=False, attn_mode='v3',
            readout_mode=args.readout_mode,
            jmp_mode='none',
            use_comp_feat=True,
        ).to(device)
    elif args.arch == "tpt_dense_f_cse":
        # CSE: compact composition-sensitive embedding.
        # Same A_noJMP DenseMP backbone; comp_feat(20d) enters both atom input
        # fusion and graph readout. No JMP, no RF/boost, no architecture routing.
        from densegnn_torch.models.tpt_dense import TPTDense
        _nd = args.node_dim
        model = TPTDense(
            node_dim=_nd, edge_dim=_nd, global_dim=_nd,
            depth=args.depth, snapshot_every=2,
            gauss_bins=32, gauss_distance=10.0,
            head_type=args.head,
            use_angle=False, attn_mode='v3',
            readout_mode=args.readout_mode,
            jmp_mode='none',
            use_comp_feat=True,
            use_comp_input=True,
        ).to(device)
    elif args.arch == "tpt_dense_elastic_coupled":
        # Elastic Coupled Residual Head:
        # shared TPTDense trunk + comp readout + two base heads (main/aux)
        # followed by a zero-initialized coupled residual correction using
        # (main_base, aux_base, main-aux). This is not ordinary tpt_dense_mt:
        # the two elastic targets explicitly correct each other's residuals.
        if not args.aux_task:
            raise ValueError('tpt_dense_elastic_coupled requires --aux_task=log_gvrh/log_kvrh')
        from densegnn_torch.models.tpt_dense import TPTDense
        _nd = args.node_dim
        model = TPTDense(
            node_dim=_nd, edge_dim=_nd, global_dim=_nd,
            depth=args.depth, snapshot_every=2,
            gauss_bins=32, gauss_distance=10.0,
            head_type='l1',
            use_angle=False, attn_mode='v3',
            readout_mode=args.readout_mode,
            jmp_mode='none',
            use_comp_feat=True,
            dual_head=True,
            elastic_coupled=True,
        ).to(device)
        print(f"  tpt_dense_elastic_coupled: node_dim={_nd} aux_task={args.aux_task}")
    elif args.arch == "tpt_dense_perov_role_prior":
        # TPTDense trunk + lightweight zero-initialized role-prior residual.
        # Uses attached role_feat/global_desc only in the head, not as a separate
        # perovskite expert or MoE.
        from densegnn_torch.models.tpt_dense import TPTDense
        _nd = args.node_dim
        model = TPTDense(
            node_dim=_nd, edge_dim=_nd, global_dim=_nd,
            depth=args.depth, snapshot_every=2,
            gauss_bins=32, gauss_distance=10.0,
            head_type='l1',
            use_angle=False, attn_mode='v3',
            readout_mode=args.readout_mode,
            jmp_mode='none',
            perov_role_prior=True,
        ).to(device)
        print(f"  tpt_dense_perov_role_prior: node_dim={_nd} role-prior residual")
    elif args.arch == "tpt_dense_xattn_align_boost":
        # Cross-prior token alignment:
        # K learnable query tokens cross-attend to atomic/site/comp tokens
        # separately. The resulting aligned graph token is appended to the
        # TPTDense readout and trained with the same residual boost recipe.
        from densegnn_torch.models.tpt_dense import TPTDense
        _nd = args.node_dim
        model = TPTDense(
            node_dim=_nd, edge_dim=_nd, global_dim=_nd,
            depth=args.depth, snapshot_every=2,
            gauss_bins=32, gauss_distance=10.0,
            head_type='l1',
            use_angle=False,
            attn_mode='v3',
            readout_mode=args.readout_mode,
            jmp_mode='none',
            use_cross_prior_align=True,
            cross_align_dim=64,
            cross_align_queries=4,
            use_boost_readout=True,
            boost_init=args.boost_shrinkage,
        ).to(device)
        print(f"  tpt_dense_xattn_align_boost: node_dim={_nd} queries=4 cross_dim=64")
    elif args.arch == "tpt_dense_xattn_resalign_boost":
        # Conservative align: graph-level modality tokens are used only as
        # residual-boost features. Base TPTDense trunk/head remains unchanged.
        from densegnn_torch.models.tpt_dense import TPTDense
        _nd = args.node_dim
        model = TPTDense(
            node_dim=_nd, edge_dim=_nd, global_dim=_nd,
            depth=args.depth, snapshot_every=2,
            gauss_bins=32, gauss_distance=10.0,
            head_type='l1',
            use_angle=False,
            attn_mode='v3',
            readout_mode=args.readout_mode,
            jmp_mode='none',
            use_cross_prior_resalign=True,
            cross_align_dim=32,
            cross_align_queries=2,
            use_boost_readout=True,
            boost_init=args.boost_shrinkage,
        ).to(device)
        print(f"  tpt_dense_xattn_resalign_boost: node_dim={_nd} queries=2 cross_dim=32 residual-only")
    elif args.arch == "tpt_dense_xattn_ctxalign_boost":
        # Context align: TPTDense readout generates cross-attention queries.
        # The aligned prior feature is still residual-only, not base-head input.
        from densegnn_torch.models.tpt_dense import TPTDense
        _nd = args.node_dim
        model = TPTDense(
            node_dim=_nd, edge_dim=_nd, global_dim=_nd,
            depth=args.depth, snapshot_every=2,
            gauss_bins=32, gauss_distance=10.0,
            head_type='l1',
            use_angle=False,
            attn_mode='v3',
            readout_mode=args.readout_mode,
            jmp_mode='none',
            use_cross_prior_ctxalign=True,
            cross_align_dim=32,
            cross_align_queries=2,
            use_boost_readout=True,
            boost_init=args.boost_shrinkage,
        ).to(device)
        print(f"  tpt_dense_xattn_ctxalign_boost: node_dim={_nd} queries=2 cross_dim=32 context residual-only")
    elif args.arch in ("tpt_dense_compact_boost", "tpt_dense_compact_boost_v4"):
        # Publishable compact mainline:
        # no JMP, no comp/readout side feature, no align/physics/specialist
        # branches. Only TPTDense trunk + compact residual boost head.
        from densegnn_torch.models.tpt_dense import TPTDense
        _nd = args.node_dim
        model = TPTDense(
            node_dim=_nd, edge_dim=_nd, global_dim=_nd,
            depth=args.depth, snapshot_every=2,
            gauss_bins=32, gauss_distance=10.0,
            head_type='l1',
            use_angle=False,
            attn_mode=('v4' if args.arch == "tpt_dense_compact_boost_v4" else 'v3'),
            readout_mode=args.readout_mode,
            jmp_mode='none',
            use_boost_readout=True,
            boost_init=args.boost_shrinkage,
        ).to(device)
        print(f"  {args.arch}: node_dim={_nd} depth={args.depth} readout={args.readout_mode} no-jmp/no-comp/no-align")
    elif args.arch in ("tpt_dense_6m_boost", "tpt_dense_6m_boost_v4", "tpt_dense_6m_boost_v5", "tpt_dense_6m_eqv3geo_boost", "tpt_dense_6m_eqv3lite_boost", "tpt_dense_6m_localedge_v4", "tpt_dense_6m_boo_v1", "tpt_dense_6m_phaseedge_v1", "tpt_dense_6m_optaniso_v1", "tpt_dense_6m_rectoken_v1", "tpt_dense_6m_repfuse_v1", "tpt_dense_6m_router_v1", "tpt_dense_6m_symmrouter_v1", "tpt_dense_6m_lateangle_v1", "tpt_dense_6m_boostdec_v1", "tpt_dense_6m_dualtoken_v1", "tpt_dense_6m_dualcross_v1", "tpt_dense_6m_dualfeedback_v1", "tpt_dense_6m_align_none_v1", "tpt_dense_6m_align_barlow_v1", "tpt_dense_6m_align_vicreg_v1", "tpt_dense_6m_align_coral_v1", "tpt_dense_6m_align_cca_v1", "tpt_dense_6m_align_misa_v1", "tpt_dense_6m_v3_equiv", "tpt_dense_6m_v3_equiv_evi"):
        # Strict <=6M publishable model: compact trunk + fused-small tail.
        # Recommended setting: node_dim=256, depth=4. The arch intentionally
        # avoids comp/JMP/align/physics branches and shrinks readout/head/boost.
        from densegnn_torch.models.tpt_dense import TPTDense
        _nd = args.node_dim
        _is_align6m = args.arch.startswith("tpt_dense_6m_align_")
        _is_repfuse6m = (args.arch == "tpt_dense_6m_repfuse_v1")
        _is_router6m = (args.arch == "tpt_dense_6m_router_v1")
        _align_mode = (
            'barlow' if args.arch == "tpt_dense_6m_align_barlow_v1"
            else ('vicreg' if args.arch == "tpt_dense_6m_align_vicreg_v1"
                  else ('coral' if args.arch == "tpt_dense_6m_align_coral_v1"
                        else ('cca' if args.arch == "tpt_dense_6m_align_cca_v1"
                              else ('misa' if args.arch == "tpt_dense_6m_align_misa_v1"
                                    else ('complement' if args.arch == "tpt_dense_6m_repfuse_v1"
                                          else ('router' if args.arch == "tpt_dense_6m_router_v1"
                                                else 'none')))))))
        model = TPTDense(
            node_dim=_nd, edge_dim=_nd, global_dim=_nd,
            depth=args.depth, snapshot_every=2,
            gauss_bins=32, gauss_distance=10.0,
            head_type=('evi' if args.arch == "tpt_dense_6m_v3_equiv_evi" else 'l1'),
            use_angle=(args.arch == "tpt_dense_6m_lateangle_v1"),
            angle_start_layer=(max(args.depth - 2, 0) if args.arch == "tpt_dense_6m_lateangle_v1" else 0),
            attn_mode=('v4' if args.arch in ("tpt_dense_6m_boost_v4", "tpt_dense_6m_boost_v5", "tpt_dense_6m_eqv3geo_boost", "tpt_dense_6m_eqv3lite_boost", "tpt_dense_6m_localedge_v4", "tpt_dense_6m_boo_v1", "tpt_dense_6m_phaseedge_v1", "tpt_dense_6m_optaniso_v1", "tpt_dense_6m_rectoken_v1", "tpt_dense_6m_repfuse_v1", "tpt_dense_6m_router_v1", "tpt_dense_6m_symmrouter_v1", "tpt_dense_6m_lateangle_v1", "tpt_dense_6m_boostdec_v1", "tpt_dense_6m_dualtoken_v1", "tpt_dense_6m_dualcross_v1", "tpt_dense_6m_dualfeedback_v1", "tpt_dense_6m_v3_equiv", "tpt_dense_6m_v3_equiv_evi") or _is_align6m else 'v3'),
            readout_mode=args.readout_mode,
            jmp_mode='none',
            use_boost_readout=True,
            boost_init=args.boost_shrinkage,
            readout_dim=96,
            head_hidden=32,
            boost_hidden=(24 if args.arch in ("tpt_dense_6m_localedge_v4", "tpt_dense_6m_boo_v1", "tpt_dense_6m_phaseedge_v1", "tpt_dense_6m_optaniso_v1", "tpt_dense_6m_rectoken_v1", "tpt_dense_6m_repfuse_v1", "tpt_dense_6m_router_v1", "tpt_dense_6m_lateangle_v1", "tpt_dense_6m_boostdec_v1", "tpt_dense_6m_dualtoken_v1", "tpt_dense_6m_dualcross_v1", "tpt_dense_6m_dualfeedback_v1") or _is_align6m else 32),
            boost_gate_hidden=(12 if args.arch in ("tpt_dense_6m_localedge_v4", "tpt_dense_6m_boo_v1", "tpt_dense_6m_phaseedge_v1", "tpt_dense_6m_optaniso_v1", "tpt_dense_6m_rectoken_v1", "tpt_dense_6m_repfuse_v1", "tpt_dense_6m_router_v1", "tpt_dense_6m_lateangle_v1", "tpt_dense_6m_boostdec_v1", "tpt_dense_6m_dualtoken_v1", "tpt_dense_6m_dualcross_v1", "tpt_dense_6m_dualfeedback_v1") or _is_align6m else 16),
            boost_delta_bound=(args.boost_delta_bound if args.boost_delta_bound > 0 else (1.5 if args.arch == "tpt_dense_6m_boost_v5" else 0.0)),
            boost_gate_bias=(args.boost_gate_bias if args.boost_gate_bias != -2.0 else (-3.0 if args.arch == "tpt_dense_6m_boost_v5" else -2.0)),
            use_comp_input=(_is_align6m or _is_repfuse6m or _is_router6m),
            align_mode=_align_mode,
            use_eqv3_geo_residual=(args.arch in ("tpt_dense_6m_eqv3geo_boost", "tpt_dense_6m_eqv3lite_boost")),
            use_eqv3_geo_lite=(args.arch == "tpt_dense_6m_eqv3lite_boost"),
            eqv3_geo_dim=(8 if args.arch == "tpt_dense_6m_eqv3lite_boost" else 16),
            use_boo_context=(args.arch == "tpt_dense_6m_boo_v1"),
            boo_hidden=24,
            use_phase_edge=(args.arch == "tpt_dense_6m_phaseedge_v1"),
            phase_hidden=16,
            use_optaniso_context=(args.arch == "tpt_dense_6m_optaniso_v1"),
            optaniso_hidden=24,
            use_recip_token=(args.arch == "tpt_dense_6m_rectoken_v1"),
            recip_hidden=16,
            use_symmetry_router=(args.arch == "tpt_dense_6m_symmrouter_v1"),
            symmetry_hidden=16,
            use_dualspace_token=(args.arch == "tpt_dense_6m_dualtoken_v1"),
            use_dualspace_cross=(args.arch == "tpt_dense_6m_dualcross_v1"),
            use_dualspace_feedback=(args.arch == "tpt_dense_6m_dualfeedback_v1"),
            dualspace_hidden=48,
            dualspace_num_k=8,
            use_local_edge_kernel=(args.arch == "tpt_dense_6m_localedge_v4"),
            local_edge_kernel_rank=16,
            use_equi_dual_track=(args.arch in ("tpt_dense_6m_v3_equiv", "tpt_dense_6m_v3_equiv_evi")),
            equi_dim=16,
        ).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        if n_params > 6_000_000 and not args.allow_big:
            raise RuntimeError(f"{args.arch} exceeds 6M params: {n_params:,}")
        print(f"  {args.arch}: node_dim={_nd} depth={args.depth} readout={args.readout_mode} params={n_params:,} <=6M")
    elif args.arch in ("tpt_dense_6m_stage_v4", "tpt_dense_6m_stage_mr_v4"):
        # Current-best compact trunk with in-trunk low-rank residual adapters.
        # This keeps dim=272/depth=4 viable under 6M by trimming only the tail,
        # not the graph representation. MR variant adds a tiny tree-like
        # multi-residual head while staying below the parameter cap.
        from densegnn_torch.models.tpt_dense import TPTDense
        _nd = args.node_dim
        _mr = args.arch == "tpt_dense_6m_stage_mr_v4"
        model = TPTDense(
            node_dim=_nd, edge_dim=_nd, global_dim=_nd,
            depth=args.depth, snapshot_every=2,
            gauss_bins=32, gauss_distance=10.0,
            head_type='l1',
            use_angle=False,
            attn_mode='v4',
            readout_mode=args.readout_mode,
            jmp_mode='none',
            use_boost_readout=True,
            use_decoupled_boost_readout=(args.arch == "tpt_dense_6m_boostdec_v1"),
            residual_readout_mode='edge_mean',
            residual_readout_dim=64,
            boost_init=args.boost_shrinkage,
            use_multi_residual=_mr,
            num_residual_heads=3,
            readout_dim=(64 if _mr else 80),
            head_hidden=24,
            boost_hidden=24,
            boost_gate_hidden=8,
            use_stage_adapters=True,
            stage_adapter_rank=4,
        ).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        if n_params > 6_000_000 and not args.allow_big:
            raise RuntimeError(f"{args.arch} exceeds 6M params: {n_params:,}")
        print(f"  {args.arch}: node_dim={_nd} depth={args.depth} readout={args.readout_mode} params={n_params:,} <=6M")
    elif args.arch == "tpt_dense_6m_stageangle_v1":
        # Deep-fusion compact trunk:
        #   - full-depth 3-body angle updates inside every SharedDenseGNNConv
        #   - low-rank stage adapters after every block
        # This is intentionally different from lateangle: angles are not a
        # late two-layer patch, but part of the trunk from layer 0 onward.
        from densegnn_torch.models.tpt_dense import TPTDense
        _nd = args.node_dim
        model = TPTDense(
            node_dim=_nd, edge_dim=_nd, global_dim=_nd,
            depth=args.depth, snapshot_every=2,
            gauss_bins=32, gauss_distance=10.0,
            head_type='l1',
            use_angle=True,
            attn_mode='v4',
            readout_mode=args.readout_mode,
            jmp_mode='none',
            use_boost_readout=True,
            boost_init=args.boost_shrinkage,
            readout_dim=96,
            head_hidden=32,
            boost_hidden=24,
            boost_gate_hidden=12,
            use_stage_adapters=True,
            stage_adapter_rank=4,
        ).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        if n_params > 6_000_000 and not args.allow_big:
            raise RuntimeError(f"{args.arch} exceeds 6M params: {n_params:,}")
        print(f"  {args.arch}: node_dim={_nd} depth={args.depth} readout={args.readout_mode} params={n_params:,} <=6M")
    elif args.arch == "tpt_dense_6m_stagegraph_v1":
        # Deep-fusion compact trunk:
        #   - low-rank stage adapters after every block
        #   - short/mid/long graph-kernel bank injected directly on edge states
        # No token/readout sidecar; all extra bias lives in the trunk.
        from densegnn_torch.models.tpt_dense import TPTDense
        _nd = args.node_dim
        model = TPTDense(
            node_dim=_nd, edge_dim=_nd, global_dim=_nd,
            depth=args.depth, snapshot_every=2,
            gauss_bins=32, gauss_distance=10.0,
            head_type='l1',
            use_angle=False,
            attn_mode='v4',
            readout_mode=args.readout_mode,
            jmp_mode='none',
            use_boost_readout=True,
            boost_init=args.boost_shrinkage,
            readout_dim=96,
            head_hidden=32,
            boost_hidden=24,
            boost_gate_hidden=12,
            use_graph_kernel_bank=True,
            use_stage_adapters=True,
            stage_adapter_rank=4,
        ).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        if n_params > 6_000_000 and not args.allow_big:
            raise RuntimeError(f"{args.arch} exceeds 6M params: {n_params:,}")
        print(f"  {args.arch}: node_dim={_nd} depth={args.depth} readout={args.readout_mode} params={n_params:,} <=6M")
    elif args.arch == "tpt_dense_6m_chemenv_v1":
        # Conservative trunk-only redesign:
        #   - keep current 6M boost-v4 input fusion / dense connectivity / tail
        #   - replace fixed sum/max reducers inside every conv with
        #     local-environment-adaptive aggregation driven by coordination and
        #     bond-length statistics
        # No extra readout branch, token, or graph-level sidecar.
        from densegnn_torch.models.tpt_dense import TPTDense
        _nd = args.node_dim
        model = TPTDense(
            node_dim=_nd, edge_dim=_nd, global_dim=_nd,
            depth=args.depth, snapshot_every=2,
            gauss_bins=32, gauss_distance=10.0,
            head_type='l1',
            use_angle=False,
            attn_mode='v4',
            readout_mode=args.readout_mode,
            jmp_mode='none',
            use_boost_readout=True,
            boost_init=args.boost_shrinkage,
            readout_dim=96,
            head_hidden=32,
            boost_hidden=24,
            boost_gate_hidden=12,
            use_chem_env_agg=True,
            chem_env_hidden=32,
        ).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        if n_params > 6_000_000 and not args.allow_big:
            raise RuntimeError(f"{args.arch} exceeds 6M params: {n_params:,}")
        print(f"  {args.arch}: node_dim={_nd} depth={args.depth} readout={args.readout_mode} params={n_params:,} <=6M")
    elif args.arch == "tpt_dense_6m_envshell_v1":
        # Trunk-integrated shell environment FiLM:
        #   - local short/mid/long coordination descriptors are computed from
        #     the actual message graph
        #   - every block's node/edge/state inputs are modulated before message
        #     passing, so this is not a readout/head sidecar
        #   - unlike chemenv, aggregation remains unchanged; unlike
        #     localedge/graphkernel, the bias acts on all three trunk streams
        from densegnn_torch.models.tpt_dense import TPTDense
        _nd = args.node_dim
        model = TPTDense(
            node_dim=_nd, edge_dim=_nd, global_dim=_nd,
            depth=args.depth, snapshot_every=2,
            gauss_bins=32, gauss_distance=10.0,
            head_type='l1',
            use_angle=False,
            attn_mode='v4',
            readout_mode=args.readout_mode,
            jmp_mode='none',
            use_boost_readout=True,
            boost_init=args.boost_shrinkage,
            readout_dim=96,
            head_hidden=32,
            boost_hidden=24,
            boost_gate_hidden=12,
            use_env_shell_film=True,
            env_shell_hidden=16,
        ).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        if n_params > 6_000_000 and not args.allow_big:
            raise RuntimeError(f"{args.arch} exceeds 6M params: {n_params:,}")
        print(f"  {args.arch}: node_dim={_nd} depth={args.depth} readout={args.readout_mode} params={n_params:,} <=6M")
    elif args.arch in ("tpt_dense_6m_angle_v4", "tpt_dense_6m_periodic_v4", "tpt_dense_6m_paq_v4"):
        # TPT-PAQ compact line:
        # angle_v4    = ALIGNN-style gated 3-body angle updates.
        # periodic_v4 = fractional Fourier edge bias + lattice readout.
        # paq_v4      = periodic + angle + latent charge/electronic proxy gate.
        from densegnn_torch.models.tpt_dense import TPTDense
        _nd = args.node_dim
        _periodic = args.arch in ("tpt_dense_6m_periodic_v4", "tpt_dense_6m_paq_v4")
        _paq = args.arch == "tpt_dense_6m_paq_v4"
        model = TPTDense(
            node_dim=_nd, edge_dim=_nd, global_dim=_nd,
            depth=args.depth, snapshot_every=2,
            gauss_bins=32, gauss_distance=10.0,
            head_type='l1',
            use_angle=(args.arch in ("tpt_dense_6m_angle_v4", "tpt_dense_6m_paq_v4")),
            attn_mode='v4',
            readout_mode=args.readout_mode,
            jmp_mode='none',
            use_boost_readout=True,
            boost_init=args.boost_shrinkage,
            readout_dim=96,
            head_hidden=32,
            boost_hidden=32,
            boost_gate_hidden=16,
            use_periodic_fourier_bias=_periodic,
            use_lattice_readout=_periodic,
            use_latent_charge_gate=_paq,
            charge_dim=1,
        ).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        if n_params > 6_000_000 and not args.allow_big:
            raise RuntimeError(f"{args.arch} exceeds 6M params: {n_params:,}")
        print(f"  {args.arch}: node_dim={_nd} depth={args.depth} readout={args.readout_mode} params={n_params:,} <=6M")
    elif args.arch in ("tpt_dense_ctg_graphbank", "tpt_dense_ctg_stage", "tpt_dense_ctg_full"):
        # CompactTreeGraph: no JMP/no comp/no align. Capacity is moved from
        # the tail into graph-kernel routing and low-rank in-trunk adapters.
        from densegnn_torch.models.tpt_dense import TPTDense
        _nd = args.node_dim
        model = TPTDense(
            node_dim=_nd, edge_dim=_nd, global_dim=_nd,
            depth=args.depth, snapshot_every=1,
            gauss_bins=32, gauss_distance=10.0,
            head_type='l1',
            use_angle=False,
            attn_mode='v4',
            readout_mode=args.readout_mode,
            jmp_mode='none',
            use_boost_readout=True,
            boost_init=args.boost_shrinkage,
            readout_dim=96,
            head_hidden=32,
            boost_hidden=32,
            boost_gate_hidden=16,
            use_graph_kernel_bank=(args.arch in ("tpt_dense_ctg_graphbank", "tpt_dense_ctg_full")),
            use_stage_adapters=(args.arch in ("tpt_dense_ctg_stage", "tpt_dense_ctg_full")),
            stage_adapter_rank=32,
        ).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        if n_params > 6_000_000 and not args.allow_big:
            raise RuntimeError(f"{args.arch} exceeds 6M params: {n_params:,}")
        print(f"  {args.arch}: node_dim={_nd} depth={args.depth} readout={args.readout_mode} params={n_params:,} <=6M")
    elif args.arch in ("tpt_dense_ctg_stage_evi", "tpt_dense_ctg_stage_pure"):
        # Paper-worthy clean compact model: single CTG-Stage backbone + single head.
        #   - tpt_dense_ctg_stage_pure: L1 head, no boost residual (compact baseline)
        #   - tpt_dense_ctg_stage_evi: Evidential NIG head for built-in UQ
        # No multi-expert, no ensemble, no MoE. Only stage adapters as architectural innovation.
        from densegnn_torch.models.tpt_dense import TPTDense
        _nd = args.node_dim
        _head = 'evi' if args.arch == 'tpt_dense_ctg_stage_evi' else 'l1'
        model = TPTDense(
            node_dim=_nd, edge_dim=_nd, global_dim=_nd,
            depth=args.depth, snapshot_every=1,
            gauss_bins=32, gauss_distance=10.0,
            head_type=_head,
            use_angle=args.use_angle,
            attn_mode='v4',
            readout_mode=args.readout_mode,
            jmp_mode='none',
            use_boost_readout=False,           # no residual correction head
            readout_dim=96,
            head_hidden=32,
            use_graph_kernel_bank=False,
            use_stage_adapters=True,           # the only architectural innovation
            stage_adapter_rank=32,
        ).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        if n_params > 6_000_000 and not args.allow_big:
            raise RuntimeError(f"{args.arch} exceeds 6M params: {n_params:,}")
        print(f"  {args.arch}: node_dim={_nd} depth={args.depth} head={_head} readout={args.readout_mode} params={n_params:,} <=6M")
    elif args.arch in ("densegnn_make_model_source", "densegnn_make_model_source_evi",
                       "densegnn_phonons_source", "densegnn_phonons_source_evi",
                       "densegnn_lite", "densegnn_lite_evi"):
        # Faithful PyTorch port of DenseGNN source `make_model`.
        from densegnn_torch.models.densegnn_paper import DenseGNNLite
        _head = 'evi' if args.arch.endswith('_evi') else 'l1'
        _slice = None
        if args.site_feat_slice:
            a, b = args.site_feat_slice.split(':')
            _slice = (int(a), int(b))
        _site_dim = densegnn_site_dim_actual
        model = DenseGNNLite(
            hidden_dim=args.node_dim if args.node_dim else 128,
            depth=args.depth if args.depth else 3,
            site_feat_dim=_site_dim,
            bins_d=32, max_d=8.0,
            bins_a=32, max_a=32.0,
            use_ridge_area=(args.voronoi_paper and not args.densegnn_no_ridge_area),
            pool=args.lite_pool, graph_pool=args.lite_graph_pool,
            head_type=_head,
            site_feat_slice=_slice,
            init_uniform=args.init_uniform,
            use_site_feat=not args.densegnn_no_site_feat,
            edge_mlp_layers=args.lite_edge_mlp_layers,
            use_mp_density=not args.densegnn_no_mp_density,
            atom_props=_densegnn_atom_props,
        ).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"  {args.arch}: hidden={args.node_dim or 128} depth={args.depth or 3} "
              f"head={_head} use_ridge_area={args.voronoi_paper and not args.densegnn_no_ridge_area} "
              f"site_kind={densegnn_site_kind or 'default'} site_dim={_site_dim} "
              f"slice={_slice} init_uniform={args.init_uniform} "
              f"lite_pool={args.lite_pool} lite_graph_pool={args.lite_graph_pool} "
              f"edge_mlp_layers={args.lite_edge_mlp_layers} "
              f"use_mp_density={not args.densegnn_no_mp_density} "
              f"atom_props={args.densegnn_atom_props or 'legacy'} params={n_params:,}")
    elif args.arch in ("densegnn_asu", "densegnn_asu_evi"):
        # Faithful PyTorch port of DenseGNN paper's ASU model (`make_model_asu`).
        from densegnn_torch.models.densegnn_paper import DenseGNNAsu
        _head = 'evi' if args.arch.endswith('_evi') else 'l1'
        _slice = None
        if args.site_feat_slice:
            a, b = args.site_feat_slice.split(':')
            _slice = (int(a), int(b))
        _site_dim = densegnn_site_dim_actual
        model = DenseGNNAsu(
            hidden_dim=args.node_dim if args.node_dim else 128,
            depth=args.depth if args.depth else 5,
            site_feat_dim=_site_dim,
            bins_d=32, max_d=8.0,
            bins_a=32, max_a=32.0,
            use_ridge_area=(args.voronoi_paper and not args.densegnn_no_ridge_area),
            edge_pool='sum',
            graph_pool=args.asu_graph_pool,
            head_type=_head,
            site_feat_slice=_slice,
            init_uniform=args.init_uniform,
            use_site_feat=not args.densegnn_no_site_feat,
            readout=args.asu_readout,
            use_mp_density=not args.densegnn_no_mp_density,
            atom_props=_densegnn_atom_props,
        ).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        if n_params > 6_000_000 and not args.allow_big:
            raise RuntimeError(f"{args.arch} exceeds 6M params: {n_params:,}")
        print(f"  {args.arch}: hidden={args.node_dim or 128} depth={args.depth or 5} head={_head} use_ridge_area={args.voronoi_paper and not args.densegnn_no_ridge_area} site_kind={densegnn_site_kind or 'default'} site_dim={_site_dim} slice={_slice} init_uniform={args.init_uniform} asu_readout={args.asu_readout} asu_graph_pool={args.asu_graph_pool} use_site_feat={not args.densegnn_no_site_feat} use_mp_density={not args.densegnn_no_mp_density} atom_props={args.densegnn_atom_props or 'legacy'} params={n_params:,}")
    elif args.arch in ("dense_gnn_hybrid", "dense_gnn_hybrid_evi"):
        # Hybrid: DenseGNN backbone + SnapshotAttention + attention-weighted readout + Evi
        from dense_gnn_hybrid import DenseGNNHybrid
        _head = 'evi' if args.arch == 'dense_gnn_hybrid_evi' else 'l1'
        model = DenseGNNHybrid(
            hidden_dim=args.node_dim if args.node_dim else 128,
            depth=args.depth if args.depth else 6,
            site_feat_dim=50,
            gauss_bins=32, gauss_max=8.0,
            snapshot_every=2,
            head_type=_head,
            edge_pool='sum', graph_pool='max',
        ).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"  {args.arch}: hidden={args.node_dim or 128} depth={args.depth or 6} head={_head} params={n_params:,}")
    elif args.arch in ("dense_gnn_strict", "dense_gnn_strict_evi",
                        "dense_gnn_strict_max", "dense_gnn_strict_max_evi",
                        "dense_gnn_strict_meanmax", "dense_gnn_strict_meanmax_evi"):
        # Faithful PyTorch port of DenseGNN (Du et al. npj CompMater 2024).
        # Three-level dense connectivity (node/edge/graph), HRN, LOPE-style site_feat,
        # AtomEmbedding with periodic-table properties, depth=5, hidden=128.
        # Variants: _max → readout uses MAX (author tip), _meanmax → mean+max concat.
        from densegnn_torch.models.dense_gnn_strict import DenseGNNStrict
        _head = 'evi' if args.arch.endswith('_evi') else 'l1'
        if 'meanmax' in args.arch:
            _readout = 'mean_max'
        elif '_max' in args.arch:
            _readout = 'max'
        else:
            _readout = 'mean'
        model = DenseGNNStrict(
            hidden_dim=args.node_dim if args.node_dim else 128,
            depth=args.depth if args.depth else 5,
            site_feat_dim=50,
            gauss_bins=32,
            gauss_max=8.0,
            head_type=_head,
            edge_pool='sum',
            graph_pool='max',
            readout_pool=_readout,
        ).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"  {args.arch}: hidden={args.node_dim or 128} depth={args.depth or 5} head={_head} params={n_params:,}")
    elif args.arch in ("tpt_dense_a_nojmp_boost", "tpt_dense_e_comp_boost", "tpt_dense_e_comp_resboost", "tpt_dense_e_comp_phys_boost", "tpt_dense_e_comp_mr_boost", "tpt_dense_e_comp_boost_v4attn", "tpt_dense_e_comp_boost_last", "tpt_dense_e_comp_align_boost", "tpt_dense_e_comp_disentangle_boost", "tpt_dense_e_comp_graphalign_boost", "tpt_dense_e_comp_filmalign_boost", "tpt_dense_e_comp_sta_boost"):
        # TPT-Boost: single A_noJMP backbone + tiny readout-level residual boost.
        # No JMP and no extra MP branch; comp features are readout-only for e_comp_boost.
        from densegnn_torch.models.tpt_dense import TPTDense
        _nd = args.node_dim
        model = TPTDense(
            node_dim=_nd, edge_dim=_nd, global_dim=_nd,
            depth=args.depth, snapshot_every=2,
            gauss_bins=32, gauss_distance=10.0,
            head_type=args.head,
            use_angle=False,
            attn_mode=('v4' if args.arch == "tpt_dense_e_comp_boost_v4attn" else ('last' if args.arch == "tpt_dense_e_comp_boost_last" else 'v3')),
            readout_mode=args.readout_mode,
            jmp_mode='none',
            use_comp_feat=(args.arch in ("tpt_dense_e_comp_boost", "tpt_dense_e_comp_phys_boost", "tpt_dense_e_comp_mr_boost", "tpt_dense_e_comp_boost_v4attn", "tpt_dense_e_comp_boost_last", "tpt_dense_e_comp_align_boost", "tpt_dense_e_comp_disentangle_boost", "tpt_dense_e_comp_graphalign_boost", "tpt_dense_e_comp_filmalign_boost", "tpt_dense_e_comp_sta_boost")),
            use_comp_residual=(args.arch == "tpt_dense_e_comp_resboost"),
            use_comp_input=(args.arch in ("tpt_dense_e_comp_align_boost", "tpt_dense_e_comp_disentangle_boost", "tpt_dense_e_comp_graphalign_boost", "tpt_dense_e_comp_filmalign_boost", "tpt_dense_e_comp_sta_boost")),
            align_mode=(
                'disentangle' if args.arch == "tpt_dense_e_comp_disentangle_boost"
                else ('graph_barlow' if args.arch == "tpt_dense_e_comp_graphalign_boost"
                      else ('film' if args.arch == "tpt_dense_e_comp_filmalign_boost"
                            else ('sta' if args.arch == "tpt_dense_e_comp_sta_boost"
                                  else ('barlow' if args.arch == "tpt_dense_e_comp_align_boost" else 'none'))))
            ),
            use_physics_gate=(args.arch in ("tpt_dense_e_comp_phys_boost", "tpt_dense_e_comp_mr_boost")),
            use_boost_readout=True,
            use_multi_residual=(args.arch == "tpt_dense_e_comp_mr_boost"),
            num_residual_heads=3,
            boost_init=args.boost_shrinkage,
        ).to(device)
    elif args.arch in ("tpt_equi_v1", "tpt_equi_v2", "tpt_equi_v3"):
        # Pure-PyTorch equivariant TPTDense variants (all on CUDA, no e3nn)
        #   tpt_equi_v1: PaiNN (l=0 + l=1)
        #   tpt_equi_v2: PaiNN + 3-body angular scalar update
        #   tpt_equi_v3: PaiNN + rank-2 symmetric-traceless tensor (l=0 + l=1 + l=2)
        from tpt_equi import TPTEqui
        _mode_map = {
            'tpt_equi_v1': 'painn',
            'tpt_equi_v2': 'angular',
            'tpt_equi_v3': 'tensor',
        }
        _mode = _mode_map[args.arch]
        _nd = args.node_dim            # scalar fusion dim
        _vd = max(32, _nd // 2)        # vector channel dim
        _td = max(16, _nd // 4)        # tensor channel dim (only used by v3)
        model = TPTEqui(
            mode=_mode,
            node_dim=_nd,
            vec_dim=_vd,
            tensor_dim=_td,
            depth=args.depth,
            rbf_dim=32,
            max_dist=10.0,
            head_type='l1',
        ).to(device)
        print(f"  TPTEqui mode={_mode} node_dim={_nd} vec_dim={_vd} tensor_dim={_td} depth={args.depth}")
    elif args.arch == "tpt_dense_mt":
        # Multi-task TPTDense: shared backbone with 2 regression heads (main + aux).
        # Used for jointly predicting coupled targets (e.g., log_kvrh + log_gvrh, R²=0.78).
        # Requires --aux_task to provide the auxiliary target.
        if not args.aux_task:
            raise ValueError('tpt_dense_mt requires --aux_task to be specified')
        from densegnn_torch.models.tpt_dense import TPTDense
        _nd = args.node_dim
        model = TPTDense(
            node_dim=_nd, edge_dim=_nd, global_dim=_nd,
            depth=args.depth, snapshot_every=2,
            gauss_bins=32, gauss_distance=10.0,
            head_type='l1',
            use_angle=False, attn_mode='v3',
            readout_mode=args.readout_mode,
            jmp_mode='none',
            dual_head=True,
        ).to(device)
        print(f"  tpt_dense_mt: node_dim={_nd} dual_head=True aux_task={args.aux_task}")
    elif args.arch in ("rf_gnn_a", "rf_gnn_b", "rf_gnn_c"):
        from rf_gnn import RFGNN
        _share = {'rf_gnn_a': 'none', 'rf_gnn_b': 'embed', 'rf_gnn_c': 'all'}[args.arch]
        _nd = args.node_dim
        model = RFGNN(
            node_dim=_nd,
            n_branches=args.rf_branches,
            branch_depth=args.rf_branch_depth,
            feature_drop=args.rf_feature_drop,
            edge_drop=args.rf_edge_drop,
            weight_share=_share,
            gauss_bins=32, gauss_max=10.0,
        ).to(device)
        print(f"  RFGNN({_share}): node_dim={_nd} branches={args.rf_branches} "
              f"depth={args.rf_branch_depth} f_drop={args.rf_feature_drop} "
              f"e_drop={args.rf_edge_drop}")
    elif args.arch == "het_prior_rf":
        from het_prior_rf_gnn import HetPriorRFGNN
        _nd = args.node_dim
        model = HetPriorRFGNN(
            node_dim=_nd,
            shared_depth=max(1, args.depth - 1),
            indep_depth=1,
            edge_drop=args.rf_edge_drop,
            div_lambda=args.het_div_lambda,
            gate_temp=args.het_gate_temp,
            gauss_bins=32, gauss_max=10.0,
        ).to(device)
        print(f"  HetPrior-RFGNN: node_dim={_nd} shared_depth={max(1,args.depth-1)} "
              f"indep_depth=1 edge_drop={args.rf_edge_drop} "
              f"div_lambda={args.het_div_lambda} gate_temp={args.het_gate_temp}")
    elif args.arch == "het_boost_rf":
        from het_prior_rf_gnn import BoostedPriorRFGNN
        _nd = args.node_dim
        model = BoostedPriorRFGNN(
            node_dim=_nd,
            branch_depth=args.depth,
            edge_drop=args.rf_edge_drop,
            gauss_bins=32, gauss_max=10.0,
            init_shrinkage=0.35,
            all_trisource=args.boost_all_trisource,
        ).to(device)
        print(f"  BoostedPrior-RFGNN(v1): node_dim={_nd} depth={args.depth} "
              f"edge_drop={args.rf_edge_drop} all_trisource={args.boost_all_trisource} "
              f"stage_lambda={args.boost_stage_lambda} "
              f"residual_lambda={args.boost_residual_lambda}")
    elif args.arch == "forest_boost":
        from forest_boost_gnn import ForestBoostGNN
        _nd = args.node_dim
        model = ForestBoostGNN(
            node_dim=_nd,
            base_depth=args.depth,
            rf_n_branches=args.rf_branches,
            rf_depth=max(2, args.depth // 2),
            shrinkage=args.boost_shrinkage,
            edge_drop=args.rf_edge_drop,
            embed_mode=args.fb_embed_mode,
            gauss_bins=32, gauss_max=10.0,
        ).to(device)
        print(f"  ForestBoostGNN: node_dim={_nd} base_depth={args.depth} "
              f"rf_branches={args.rf_branches} rf_depth={max(2,args.depth//2)} "
              f"shrinkage={args.boost_shrinkage} embed={args.fb_embed_mode}")
    elif args.arch in ("boost_lite_slim", "boost_lite_dense"):
        from boost_lite import BoostLite
        _nd = args.node_dim
        _mode = 'slim' if args.arch == 'boost_lite_slim' else 'dense'
        model = BoostLite(
            mode=_mode, node_dim=_nd, base_depth=args.depth,
            residual_depth=2, snapshot_every=2,
            gauss_bins=32, gauss_max=10.0,
        ).to(device)
        print(f"  BoostLite({_mode}): {sum(p.numel() for p in model.parameters())/1e6:.2f}M params, depth={args.depth}")
    elif args.arch == "dense_boost":
        from dense_boost_gnn import DenseBoostGNN
        _nd = args.node_dim
        model = DenseBoostGNN(
            node_dim=_nd, base_depth=args.depth, res_depth=2,
            snapshot_every=2, shrinkage_init=0.3,
            gauss_bins=32, gauss_max=10.0,
        ).to(device)
        print(f"  DenseBoostGNN: {sum(p.numel() for p in model.parameters())/1e6:.2f}M params, depth={args.depth}")
    elif args.arch == "tpt_equi_dense":
        # Full TPTDense backbone with equivariant convs (scalar+vector channels).
        # Mirrors TPTDense exactly: DenseNet skip, SnapshotAttention, Triple readout.
        # Only SharedDenseGNNConv is replaced with EquivDenseConv (PaiNN-style vector).
        from tpt_equi import TPTEquiDense
        _nd = args.node_dim
        _vd = max(32, _nd // 2)
        model = TPTEquiDense(
            node_dim=_nd,
            vec_dim=_vd,
            depth=args.depth,
            snapshot_every=2,
            gauss_bins=32,
            gauss_distance=10.0,
            head_type='l1',
        ).to(device)
        print(f"  TPTEquiDense node_dim={_nd} vec_dim={_vd} depth={args.depth}")
    elif args.arch == "tpt_dense_b_jmpin":
        from densegnn_torch.models.tpt_dense import TPTDense
        model = TPTDense(
            node_dim=128, edge_dim=128, global_dim=128,
            depth=6, snapshot_every=2,
            gauss_bins=32, gauss_distance=10.0,
            head_type=args.head,
            use_angle=False, attn_mode='v3',
            jmp_mode='input_only',
        ).to(device)
    elif args.arch == "tpt_dense_c_jmpdeep":
        from densegnn_torch.models.tpt_dense import TPTDense
        model = TPTDense(
            node_dim=128, edge_dim=128, global_dim=128,
            depth=6, snapshot_every=2,
            gauss_bins=32, gauss_distance=10.0,
            head_type=args.head,
            use_angle=False, attn_mode='v3',
            jmp_mode='deep_adapter',
        ).to(device)
    elif args.arch == "spectral":
        from emb_moe_spectral import SpectralMoE
        model = SpectralMoE(node_dim=128, edge_dim=128, state_dim=128).to(device)
    elif args.arch == "em4_entropy":
        from emb_moe_entropy import EmbMoE_Entropy
        model = EmbMoE_Entropy(
            node_dim=128, edge_dim=128, global_dim=128,
            depth=5, gauss_bins=32, gauss_distance=float(args.cutoff),
        ).to(device)
    elif args.arch == "ecmp":
        from emb_moe_ecmp import EmbMoE_ECMP
        model = EmbMoE_ECMP(
            node_dim=128, edge_dim=128, global_dim=128,
            depth=5, gauss_bins=32, gauss_distance=float(args.cutoff),
        ).to(device)
    elif args.arch == "em3_plus":
        from emb_moe_plus import EmbMoE_Plus
        model = EmbMoE_Plus(
            node_dim=128, edge_dim=128, global_dim=128,
            depth=5, gauss_bins=32, gauss_distance=float(args.cutoff),
        ).to(device)
    elif args.arch == "em3_madual":
        from emb_moe_madual import EmbMoE_MADual
        model = EmbMoE_MADual(
            node_dim=128, edge_dim=128, global_dim=128,
            depth=5, gauss_bins=32, gauss_distance=float(args.cutoff),
        ).to(device)
    elif args.arch == "em3_3d":
        from emb_moe_3d import EmbMoE_3D
        model = EmbMoE_3D(
            node_dim=128, edge_dim=128, global_dim=128,
            depth=5, gauss_bins=32, gauss_distance=float(args.cutoff),
        ).to(device)
    elif args.arch == "emb_moe_f":
        from emb_moe_fusion import EmbMoE_Fusion
        model = EmbMoE_Fusion(
            node_dim=128, edge_dim=128, global_dim=128,
            depth=5, gauss_bins=32, gauss_distance=float(args.cutoff),
        ).to(device)
    elif args.arch == "emb_moe_v2":
        from emb_moe_v2 import EmbMoE_v2
        model = EmbMoE_v2(
            node_dim=128, edge_dim=128, global_dim=128,
            depth=5, gauss_bins=32, gauss_distance=float(args.cutoff),
        ).to(device)
    elif args.arch in ("emb_moe", "emb_moe_3", "emb_moe_2", "emb_moe_2a", "em3_mhc", "em3_dual"):
        from emb_moe import EmbMoE
        n_exp = {'emb_moe': 4, 'emb_moe_3': 3, 'emb_moe_2': 2, 'emb_moe_2a': 2, 'em3_mhc': 3, 'em3_dual': 3}[args.arch]
        use_angle = {'emb_moe_2a': True, 'em3_mhc': True, 'em3_dual': 'dual'}.get(args.arch, False)
        model = EmbMoE(
            node_dim=128, edge_dim=128, global_dim=128,
            depth=5, gauss_bins=32, gauss_distance=float(args.cutoff),
            num_experts=n_exp, use_angle=use_angle,
        ).to(device)
    elif args.arch == "dense_paper_v2":
        from run_densegnn_paper import PaperDenseGNN
        model = PaperDenseGNN(
            node_dim=128, edge_dim=128, global_dim=128,
            depth=5, fp_dim=SITE_FEAT_DIM,
            gauss_bins=32, gauss_distance=float(args.cutoff),
        ).to(device)
    elif args.arch == "dense_orig_evi":
        model = ModulusGNN_Evidential(
            arch='dense_orig', local_agg=args.local_agg, global_agg=args.global_agg,
            evidential_lambda=0.001, beta_nll=0.5).to(device)
    elif args.arch == "mhc_evi":
        model = ModulusGNN_Evidential(
            arch='mhc', local_agg=args.local_agg, global_agg=args.global_agg,
            evidential_lambda=0.001, beta_nll=0.5).to(device)
    elif args.arch == "hetmoe_evi":
        e_dim = getattr(args, 'expert_dim', 48)
        model = HeteroMoE_Evidential(
            expert_dim=e_dim, edge_dim=EDGE_DIM, state_dim=STATE_DIM,
            depth=DEPTH, global_agg=args.global_agg,
            evidential_lambda=0.001, beta_nll=0.5).to(device)
    elif args.arch == "densegnn_evi":
        raise RuntimeError(
            "densegnn_evi was an archived kgcnn-torch experiment and is not "
            "part of the accepted self-contained DenseGNN reproduction."
        )
    elif args.arch == "densegnn_uq":
        raise RuntimeError(
            "densegnn_uq was an archived kgcnn-torch experiment and is not "
            "part of the accepted self-contained DenseGNN reproduction."
        )
    elif args.arch == "uq_moe":
        e_dim = getattr(args, 'expert_dim', 48)
        model = UQMoEGNN(expert_dim=e_dim, edge_dim=EDGE_DIM,
                          state_dim=STATE_DIM, depth=DEPTH,
                          global_agg=args.global_agg).to(device)
    elif args.arch == "phys_moe":
        e_dim = getattr(args, 'expert_dim', 48)
        model = PhysMoEGNN(expert_dim=e_dim, edge_dim=EDGE_DIM,
                            state_dim=STATE_DIM, depth=DEPTH,
                            global_agg=args.global_agg).to(device)
    elif args.arch == "asym_moe":
        p_dim = getattr(args, 'expert_dim', 64)  # primary (mHC) dim
        a_dim = p_dim // 2  # auxiliary dim = half of primary
        model = AsymHeteroMoEGNN(primary_dim=p_dim, aux_dim=a_dim,
                                  edge_dim=EDGE_DIM, state_dim=STATE_DIM,
                                  depth=DEPTH, global_agg=args.global_agg).to(device)
    elif args.arch == "hetero_moe":
        e_dim = getattr(args, 'expert_dim', 48)
        model = HeteroMoEGNN(expert_dim=e_dim, edge_dim=EDGE_DIM,
                              state_dim=STATE_DIM, depth=DEPTH,
                              global_agg=args.global_agg).to(device)
    elif args.arch == "moe":
        n_exp = getattr(args, 'num_experts', 6)
        e_dim = getattr(args, 'expert_dim', 32)
        model = MultiExpertGNN(num_experts=n_exp, expert_dim=e_dim, edge_dim=EDGE_DIM,
                                state_dim=STATE_DIM, depth=DEPTH,
                                global_agg=args.global_agg).to(device)
    elif args.arch == "perov_moe":
        model = PerovRoleMoE(depth=min(DEPTH, 4), top_k=2).to(device)
    elif args.arch == "perov_dir":
        model = PerovDirectionalExpert(depth=min(DEPTH, 4)).to(device)
    elif args.arch == "perov_hybrid_moe":
        model = PerovHybridMoE(depth=min(DEPTH, 4), top_k=2).to(device)
    elif args.arch == "perov_kmoe":
        model = PerovKMoE(depth=min(DEPTH, 4), top_k=2).to(device)
    elif args.arch == "perov_alignn_lite":
        model = PerovALIGNNLite(depth=min(DEPTH, 4)).to(device)
    elif args.arch == "perov_comp_state":
        model = PerovCompStateExpert(depth=min(DEPTH, 3)).to(device)
    elif args.arch == "unimat_smoe":
        model = UniMatSMoE(task_name=task, trunk_depth=min(DEPTH, 4), top_k=2).to(device)
    elif args.arch == "unimat_smoe_v2":
        model = UniMatSMoEV2(task_name=task, trunk_depth=min(DEPTH, 4), top_k=2).to(device)
    elif args.arch == "hses_v1":
        model = HierarchicalSparseExpertSystem(task_name=task, top_k=2).to(device)
    elif args.arch == "hses_v2":
        model = HierarchicalSparseExpertSystemV2(task_name=task, top_k=2).to(device)
    elif args.arch == "hses_c":
        model = HierarchicalSparseExpertSystemConstrained(task_name=task, top_k=2).to(device)
    elif args.arch == "proto4":
        model = PrototypeSparseExpertSystem(task_name=task, top_k=2).to(device)
    elif args.arch == "tail_specialist_v1":
        model = TailSpecialistV1(task_name=task, trunk_depth=min(DEPTH, 4)).to(device)
    elif args.arch == "two_stage_regime_v1":
        model = TwoStageRegimeV1(task_name=task, trunk_depth=min(DEPTH, 4)).to(device)
    elif args.arch == "tail_specialist_kvrh_v2":
        model = TailSpecialistKvrhV2(task_name=task, trunk_depth=min(DEPTH, 4)).to(device)
    elif args.arch == "two_stage_regime_gvrh_v2":
        model = TwoStageRegimeGvrhV2(task_name=task, trunk_depth=min(DEPTH, 4)).to(device)
    elif args.arch == "knowledge_tail_kvrh_v1":
        model = KnowledgeTailKvrhV1(task_name=task, trunk_depth=min(DEPTH, 4)).to(device)
    elif args.arch == "knowledge_regime_gvrh_v1":
        model = KnowledgeRegimeGvrhV1(task_name=task, trunk_depth=min(DEPTH, 4)).to(device)
    elif args.arch == "matminer_selected_adapter":
        model = MatminerSelectedAdapterExpert(task_name=task, trunk_depth=min(DEPTH, 4)).to(device)
    elif args.arch == "geo_knowledge_hybrid":
        model = GeoKnowledgeHybridExpert(task_name=task, depth=min(DEPTH, 4)).to(device)
    elif args.arch == "perov_phase_proxy_expert":
        model = PerovPhaseProxyExpert(depth=min(DEPTH, 3)).to(device)
    elif args.arch == "jmp_geo_lite_v2":
        model = JMPGeoLiteExpertV2(depth=min(DEPTH, 4)).to(device)
    elif args.arch == "physregime_moe":
        model = PhysRegimeMoE(task_name=task, trunk_depth=min(DEPTH, 4), num_experts=5).to(device)
    elif args.arch == "phys_pseudo_expert":
        model = PhysPseudoLabelExpert(task_name=task, trunk_depth=min(DEPTH, 4), num_experts=5).to(device)
    elif args.arch == "family_supervised_expert":
        model = FamilySupervisedExpert(task_name=task, trunk_depth=min(DEPTH, 4)).to(device)
    elif args.arch == "compact_moe":
        model = CompactFusionMoE(trunk_depth=4, head_depth=2).to(device)
    elif args.arch == "multiagg_v2":
        model = MultiAggV2(depth=DEPTH).to(device)
    elif args.arch == "multiagg_v3":
        model = MultiAggV3(depth=DEPTH).to(device)
    elif args.arch == "multiagg_v4":
        model = MultiAggV4(depth=DEPTH, num_prototypes=8).to(device)
    elif args.arch == "multiagg_v5":
        model = MultiAggV5(depth=DEPTH).to(device)
    elif args.arch == "multiagg_v5max":
        model = MultiAggV5Max(depth=DEPTH).to(device)
    elif args.arch == "multiagg_v6":
        model = MultiAggV6(depth=DEPTH).to(device)
    elif args.arch == "multiagg_v7":
        model = MultiAggV7(depth=DEPTH).to(device)
    elif args.arch == "portfolio_arbiter":
        model = PortfolioArbiter(depth=DEPTH).to(device)
    elif args.arch == "jmp_geo_lite":
        model = JMPGeoLiteExpert(depth=min(DEPTH, 4)).to(device)
    else:
        model = ModulusGNN(arch=args.arch, local_agg=args.local_agg,
                            global_agg=args.global_agg).to(device)

    # Optional: add dropout to output MLP
    if args.dropout > 0 and hasattr(model, 'output_mlp') and hasattr(model.output_mlp, 'mlp'):
        old_mlp = model.output_mlp.mlp
        new_layers = []
        for layer in old_mlp:
            new_layers.append(layer)
            if isinstance(layer, nn.SiLU):
                new_layers.append(nn.Dropout(args.dropout))
        model.output_mlp.mlp = nn.Sequential(*new_layers)
        model = model.to(device)

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {num_params:,} params, depth={args.depth}, dim={args.node_dim}")

    # -----------------------------------------------------------------------
    # JMP-style LLRD helpers (used when --llrd is set with tpt_dense arches)
    # -----------------------------------------------------------------------
    def _build_tpt_llrd_optimizer(model, base_lr, weight_decay=0.1):
        """Build JMP-style Layer-wise LR Decay optimizer for TPT-Dense.

        Groups:
          embedding  : input_fusion + gauss + edge_proj + global_init  → 0.30× LR
          early_conv : convs[0..depth//2-1] + their transitions         → 0.50× LR
          late_conv  : convs[depth//2..depth-1] + their transitions     → 0.70× LR
          head       : attn + readout + output head                     → 1.00× LR
        """
        import itertools as _it
        depth = getattr(model, 'depth', 6)
        half = depth // 2

        # Group 1: Embedding / input layers
        emb_mods = [model.input_fusion, model.gauss, model.edge_proj, model.global_init]
        emb_ids = set()
        emb_params = []
        for p in _it.chain(*[m.parameters() for m in emb_mods]):
            if id(p) not in emb_ids:
                emb_ids.add(id(p)); emb_params.append(p)

        # Group 2: Early conv (0 .. half-1) + associated dense transitions
        early_ids = set()
        early_params = []
        for i in range(half):
            srcs = [model.convs[i]]
            # transition after conv i uses index i-1 (no transition after conv 0)
            if i > 0 and (i - 1) < len(model.node_transitions):
                srcs += [model.node_transitions[i-1],
                         model.edge_transitions[i-1],
                         model.state_transitions[i-1]]
            for p in _it.chain(*[m.parameters() for m in srcs]):
                if id(p) not in early_ids and id(p) not in emb_ids:
                    early_ids.add(id(p)); early_params.append(p)

        # Group 3: Late conv (half .. depth-1) + associated dense transitions
        late_ids = set()
        late_params = []
        for i in range(half, depth):
            srcs = [model.convs[i]]
            if (i - 1) < len(model.node_transitions):
                srcs += [model.node_transitions[i-1],
                         model.edge_transitions[i-1],
                         model.state_transitions[i-1]]
            for p in _it.chain(*[m.parameters() for m in srcs]):
                if id(p) not in late_ids and id(p) not in early_ids and id(p) not in emb_ids:
                    late_ids.add(id(p)); late_params.append(p)

        # Group 4: Head — everything else (attn, readout, head, anchor_scales, adapters)
        all_grouped = emb_ids | early_ids | late_ids
        head_params = [p for p in model.parameters()
                       if id(p) not in all_grouped and p.requires_grad]

        param_groups = [
            {'params': emb_params,   'lr': base_lr * 0.3, 'initial_lr': base_lr * 0.3, 'name': 'embedding'},
            {'params': early_params, 'lr': base_lr * 0.5, 'initial_lr': base_lr * 0.5, 'name': 'early_conv'},
            {'params': late_params,  'lr': base_lr * 0.7, 'initial_lr': base_lr * 0.7, 'name': 'late_conv'},
            {'params': head_params,  'lr': base_lr,       'initial_lr': base_lr,       'name': 'head'},
        ]
        opt = torch.optim.AdamW(param_groups, lr=base_lr,
                                betas=(0.9, 0.95), weight_decay=weight_decay)
        n_e = sum(p.numel() for p in emb_params)
        n_ec = sum(p.numel() for p in early_params)
        n_lc = sum(p.numel() for p in late_params)
        n_h  = sum(p.numel() for p in head_params)
        print(f"  LLRD groups: embed({n_e:,},lr={base_lr*0.3:.1e}) | "
              f"early({n_ec:,},lr={base_lr*0.5:.1e}) | "
              f"late({n_lc:,},lr={base_lr*0.7:.1e}) | "
              f"head({n_h:,},lr={base_lr:.1e})")
        return opt

    def _build_specemb_llrd_optimizer(model, base_lr, weight_decay=0.1):
        """Layer-wise LR decay for SpectralEmbMoE (SE baseline).

        Groups:
          embedding  : embed_experts + composition gate                → 0.30×
          early_bb   : shallow backbone experts / edge encoders        → 0.50×
          late_bb    : deeper backbone experts                         → 0.70×
          head       : expert_projs + expert_heads + gating            → 1.00×
        """
        import itertools as _it

        emb_ids, emb_params = set(), []
        emb_mods = list(model.embed_experts) + [model.comp_gate]
        for p in _it.chain(*[m.parameters() for m in emb_mods]):
            if p.requires_grad and id(p) not in emb_ids:
                emb_ids.add(id(p)); emb_params.append(p)

        early_ids, early_params = set(), []
        late_ids, late_params = set(), []
        for idx, bb in enumerate(model.backbones):
            target_ids = early_ids if idx < 2 else late_ids
            target_params = early_params if idx < 2 else late_params
            mods = [bb['edge_proj'], bb['global_init']] + list(bb['convs']) + list(bb['n_trans']) + list(bb['e_trans']) + list(bb['u_trans'])
            for p in _it.chain(*[m.parameters() for m in mods]):
                if p.requires_grad and id(p) not in emb_ids and id(p) not in early_ids and id(p) not in late_ids:
                    target_ids.add(id(p)); target_params.append(p)

        grouped = emb_ids | early_ids | late_ids
        head_mods = list(model.expert_projs) + list(model.expert_heads) + [model.gating]
        head_params = []
        head_ids = set()
        for p in _it.chain(*[m.parameters() for m in head_mods]):
            if p.requires_grad and id(p) not in grouped and id(p) not in head_ids:
                head_ids.add(id(p)); head_params.append(p)
        grouped |= head_ids

        # Any leftover trainable params
        for p in model.parameters():
            if p.requires_grad and id(p) not in grouped:
                head_params.append(p)
                grouped.add(id(p))

        param_groups = [
            {'params': emb_params,   'lr': base_lr * 0.3, 'initial_lr': base_lr * 0.3, 'name': 'embedding'},
            {'params': early_params, 'lr': base_lr * 0.5, 'initial_lr': base_lr * 0.5, 'name': 'early_bb'},
            {'params': late_params,  'lr': base_lr * 0.7, 'initial_lr': base_lr * 0.7, 'name': 'late_bb'},
            {'params': head_params,  'lr': base_lr,       'initial_lr': base_lr,       'name': 'head'},
        ]
        opt = torch.optim.AdamW(param_groups, lr=base_lr,
                                betas=(0.9, 0.95), weight_decay=weight_decay)
        n_e = sum(p.numel() for p in emb_params)
        n_ec = sum(p.numel() for p in early_params)
        n_lc = sum(p.numel() for p in late_params)
        n_h = sum(p.numel() for p in head_params)
        print(f"  LLRD groups: embed({n_e:,},lr={base_lr*0.3:.1e}) | "
              f"early({n_ec:,},lr={base_lr*0.5:.1e}) | "
              f"late({n_lc:,},lr={base_lr*0.7:.1e}) | "
              f"head({n_h:,},lr={base_lr:.1e})")
        return opt

    class WarmupCosineScheduler:
        """Linear warmup + cosine decay.  Supports per-group initial_lr (LLRD).

        Call .step() once per epoch.  Compatible with existing scheduler.step() calls.
        """
        def __init__(self, optimizer, warmup_epochs, max_epochs, min_lr_factor=0.01):
            self.optimizer = optimizer
            self.warmup_epochs = max(1, warmup_epochs)
            self.max_epochs = max_epochs
            self.min_lr_factor = min_lr_factor
            self._epoch = 0
            # Store initial_lr per group (supports LLRD)
            for pg in optimizer.param_groups:
                if 'initial_lr' not in pg:
                    pg['initial_lr'] = pg['lr']

        def step(self, val_loss=None):
            """val_loss arg ignored — kept for drop-in scheduler.step(val_mae) compat."""
            e = self._epoch
            w = self.warmup_epochs
            M = self.max_epochs
            m = self.min_lr_factor
            if e < w:
                factor = 0.1 + 0.9 * (e / w)
            else:
                progress = (e - w) / max(1, M - w)
                factor = m + (1.0 - m) * 0.5 * (1.0 + math.cos(math.pi * progress))
            for pg in self.optimizer.param_groups:
                pg['lr'] = pg['initial_lr'] * factor
            self._epoch += 1

        def get_last_lr(self):
            return [pg['lr'] for pg in self.optimizer.param_groups]

    # Optimizer
    if args.arch == "se_tri_prior_ft":
        # JMP fine-tuning recipe: AdamW, JMP backbone at 5e-6 with per-layer scaling,
        # non-JMP (E1/E2/heads/router) at higher LR (use args.lr, default 1e-3)
        jmp_lr_base = 5e-6
        param_groups = []
        # Group 1: JMP atom embedding (slowest, 0.3x base)
        emb_params = list(model.jmp_embedding.parameters())
        param_groups.append({
            'params': emb_params,
            'lr': jmp_lr_base * 0.3,
            'name': 'jmp_emb',
        })
        # Group 2: JMP backbone interaction blocks — use a single LR for simplicity
        # (per-layer scaling 0.55–0.625x averaged ~0.59x)
        bb_params = list(model.jmp_backbone.parameters())
        param_groups.append({
            'params': bb_params,
            'lr': jmp_lr_base * 0.6,
            'name': 'jmp_backbone',
        })
        # Group 3: non-JMP (E1/E2/heads/router) at high LR
        param_groups.append({
            'params': model.non_jmp_parameters(),
            'lr': args.lr,
            'name': 'non_jmp',
        })
        optimizer = torch.optim.AdamW(
            param_groups, lr=args.lr,
            betas=(0.9, 0.95), weight_decay=0.1)
        n_emb = sum(p.numel() for p in emb_params)
        n_bb = sum(p.numel() for p in bb_params)
        n_other = sum(p.numel() for p in model.non_jmp_parameters())
        print(f"  Per-group LR: jmp_emb (n={n_emb:,}, lr={jmp_lr_base*0.3:.1e})  "
              f"jmp_bb (n={n_bb:,}, lr={jmp_lr_base*0.6:.1e})  "
              f"non_jmp (n={n_other:,}, lr={args.lr:.1e})")
    elif args.load_ckpt and os.path.exists(args.load_ckpt):
        # Load pretrained checkpoint, skip mismatched keys (head)
        ckpt_sd = torch.load(args.load_ckpt, map_location=device, weights_only=False)
        model_sd = model.state_dict()
        loaded, skipped = 0, 0
        for k, v in ckpt_sd.items():
            if k in model_sd and model_sd[k].shape == v.shape:
                model_sd[k] = v
                loaded += 1
            else:
                skipped += 1
        model.load_state_dict(model_sd)
        print(f"  Loaded pretrained ckpt: {loaded} params loaded, {skipped} skipped (head mismatch)")
    if args.finetune_lr_factor > 0 and hasattr(model, 'head'):
        # JMP-style per-group LR: backbone low, head high
        head_ids = {id(p) for p in model.head.parameters()}
        backbone_params = [p for p in model.parameters() if id(p) not in head_ids and p.requires_grad]
        head_params = [p for p in model.head.parameters() if p.requires_grad]
        param_groups = [
            {'params': backbone_params, 'lr': args.lr * args.finetune_lr_factor, 'name': 'backbone'},
            {'params': head_params, 'lr': args.lr, 'name': 'head'},
        ]
        n_bb = sum(p.numel() for p in backbone_params)
        n_hd = sum(p.numel() for p in head_params)
        optimizer = torch.optim.Adam(param_groups, lr=args.lr, weight_decay=args.weight_decay)
        print(f"  Fine-tune LR: backbone (n={n_bb:,}, lr={args.lr*args.finetune_lr_factor:.1e}) "
              f"head (n={n_hd:,}, lr={args.lr:.1e})")
    elif args.llrd and args.arch in ('tpt_dense', 'tpt_dense_v4',
                                      'tpt_dense_v5_elastic', 'tpt_dense_v5_perov',
                                      'tpt_dense_v6_jmp', 'tpt_dense_v7_jmppt',
                                      'tpt_dense_a_nojmp', 'tpt_dense_a_nojmp_angle', 'tpt_dense_a_nojmp_pg',
                                      'tpt_dense_a_nojmp_pgv2', 'tpt_dense_a_nojmp_pgv3',
                                      'tpt_dense_b_jmpin', 'tpt_dense_c_jmpdeep',
                                      'tpt_dense_d_kspace', 'tpt_dense_e_comp', 'tpt_dense_f_cse',
                                      'tpt_dense_a_nojmp_boost', 'tpt_dense_e_comp_boost',
                                      'tpt_dense_e_comp_resboost',
                                      'tpt_dense_e_comp_phys_boost',
                                      'tpt_dense_e_comp_mr_boost',
                                      'tpt_dense_e_comp_boost_v4attn',
                                      'tpt_dense_e_comp_boost_last',
                                      'tpt_dense_compact_boost',
                                      'tpt_dense_compact_boost_v4',
                                      'tpt_dense_6m_boost',
                                      'tpt_dense_6m_boost_v4',
                                      'tpt_dense_6m_stage_v4',
                                      'tpt_dense_6m_stage_mr_v4',
                                      'tpt_dense_6m_stageangle_v1',
                                      'tpt_dense_6m_stagegraph_v1',
                                      'tpt_dense_6m_chemenv_v1',
                                      'tpt_dense_6m_envshell_v1',
                                      'tpt_dense_6m_angle_v4',
                                      'tpt_dense_6m_periodic_v4',
                                      'tpt_dense_6m_paq_v4',
                                      'tpt_dense_ctg_graphbank',
                                      'tpt_dense_ctg_stage',
                                      'tpt_dense_ctg_full',
                                      'tpt_dense_e_comp_align_boost',
                                      'tpt_dense_e_comp_disentangle_boost',
                                      'tpt_dense_e_comp_graphalign_boost',
                                      'tpt_dense_e_comp_filmalign_boost',
                                      'tpt_dense_e_comp_sta_boost',
                                      'tpt_dense_elastic_coupled',
                                      'tpt_dense_perov_role_prior',
                                      'tpt_dense_xattn_align_boost',
                                      'tpt_dense_xattn_resalign_boost',
                                      'tpt_dense_xattn_ctxalign_boost',
                                      'tpt_dense_mt'):
        optimizer = _build_tpt_llrd_optimizer(model, args.lr, weight_decay=0.1)
    elif args.llrd and args.arch in ('spec_emb', 'spec_emb_p0'):
        optimizer = _build_specemb_llrd_optimizer(model, args.lr, weight_decay=0.1)
    elif args.llrd and args.arch == 'tpt_equi_dense':
        # Use TPTDense-style LLRD: embed + early_conv + late_conv + head
        # This works for tpt_equi_dense because it has the same module names
        # (input_fusion, gauss, edge_proj, global_init, convs, *_transitions)
        import itertools as _it
        depth = model.depth
        half = depth // 2
        emb_mods = [model.input_fusion, model.gauss, model.edge_proj, model.global_init]
        emb_ids, emb_params = set(), []
        for p in _it.chain(*[m.parameters() for m in emb_mods]):
            if id(p) not in emb_ids: emb_ids.add(id(p)); emb_params.append(p)
        early_ids, early_params = set(), []
        for i in range(half):
            srcs = [model.convs[i]]
            if i > 0 and (i - 1) < len(model.node_transitions):
                srcs += [model.node_transitions[i-1], model.vec_transitions[i-1],
                         model.edge_transitions[i-1], model.state_transitions[i-1]]
            for p in _it.chain(*[m.parameters() for m in srcs]):
                if id(p) not in early_ids and id(p) not in emb_ids:
                    early_ids.add(id(p)); early_params.append(p)
        late_ids, late_params = set(), []
        for i in range(half, depth):
            srcs = [model.convs[i]]
            if (i - 1) < len(model.node_transitions):
                srcs += [model.node_transitions[i-1], model.vec_transitions[i-1],
                         model.edge_transitions[i-1], model.state_transitions[i-1]]
            for p in _it.chain(*[m.parameters() for m in srcs]):
                if id(p) not in late_ids and id(p) not in early_ids and id(p) not in emb_ids:
                    late_ids.add(id(p)); late_params.append(p)
        all_grouped = emb_ids | early_ids | late_ids
        head_params = [p for p in model.parameters()
                       if id(p) not in all_grouped and p.requires_grad]
        param_groups = [
            {'params': emb_params,   'lr': args.lr * 0.3, 'initial_lr': args.lr * 0.3, 'name': 'embedding'},
            {'params': early_params, 'lr': args.lr * 0.5, 'initial_lr': args.lr * 0.5, 'name': 'early_conv'},
            {'params': late_params,  'lr': args.lr * 0.7, 'initial_lr': args.lr * 0.7, 'name': 'late_conv'},
            {'params': head_params,  'lr': args.lr,       'initial_lr': args.lr,       'name': 'head'},
        ]
        optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
        print(f"  TPTEquiDense LLRD groups: embed({sum(p.numel() for p in emb_params):,}) | "
              f"early({sum(p.numel() for p in early_params):,}) | "
              f"late({sum(p.numel() for p in late_params):,}) | "
              f"head({sum(p.numel() for p in head_params):,})")
    elif args.llrd and args.arch in ('tpt_equi_v1', 'tpt_equi_v2', 'tpt_equi_v3'):
        # LLRD for TPTEqui: embedding(input_fusion) / early conv / late conv / head
        import itertools as _it
        depth = model.depth
        half = depth // 2
        emb_ids, emb_params = set(), []
        for p in model.input_fusion.parameters():
            if id(p) not in emb_ids: emb_ids.add(id(p)); emb_params.append(p)
        early_ids, early_params = set(), []
        for i in range(half):
            for p in model.convs[i].parameters():
                if id(p) not in early_ids and id(p) not in emb_ids:
                    early_ids.add(id(p)); early_params.append(p)
        late_ids, late_params = set(), []
        for i in range(half, depth):
            for p in model.convs[i].parameters():
                if id(p) not in late_ids and id(p) not in emb_ids and id(p) not in early_ids:
                    late_ids.add(id(p)); late_params.append(p)
        all_grouped = emb_ids | early_ids | late_ids
        head_params = [p for p in model.parameters()
                       if id(p) not in all_grouped and p.requires_grad]
        param_groups = [
            {'params': emb_params,   'lr': args.lr * 0.3, 'initial_lr': args.lr * 0.3, 'name': 'embedding'},
            {'params': early_params, 'lr': args.lr * 0.5, 'initial_lr': args.lr * 0.5, 'name': 'early_conv'},
            {'params': late_params,  'lr': args.lr * 0.7, 'initial_lr': args.lr * 0.7, 'name': 'late_conv'},
            {'params': head_params,  'lr': args.lr,       'initial_lr': args.lr,       'name': 'head'},
        ]
        optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
        print(f"  TPTEqui LLRD groups: embed({sum(p.numel() for p in emb_params):,}) | "
              f"early({sum(p.numel() for p in early_params):,}) | "
              f"late({sum(p.numel() for p in late_params):,}) | "
              f"head({sum(p.numel() for p in head_params):,})")
    elif args.optimizer == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                       weight_decay=args.weight_decay,
                                       eps=args.adam_eps)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                      weight_decay=args.weight_decay,
                                      eps=args.adam_eps)

    # SAM wrapper (Sharpness-Aware Minimization) — two-pass training
    sam_opt = None
    if args.use_sam:
        from sam import SAM
        sam_opt = SAM(model.parameters(), optimizer,
                      rho=args.sam_rho, adaptive=args.sam_adaptive)
        print(f"  SAM enabled: rho={args.sam_rho} adaptive={args.sam_adaptive}")

    # Loss
    if args.loss == 'huber':
        loss_fn = nn.HuberLoss(delta=args.huber_delta)
    else:
        loss_fn = nn.L1Loss()

    max_epochs = args.max_epochs_override if args.max_epochs_override > 0 else MAX_EPOCHS
    refit_only = args.strict_refit_only
    active_ema_decay = args.ema_decay
    active_swa_start = args.swa_start_epoch
    active_swa_freq = args.swa_freq
    if refit_only:
        if args.strict_strategy_pool != "none":
            raise ValueError("--strict_refit_only cannot be combined with --strict_strategy_pool")
        if args.strict_refit_strategy == "ema990_opt":
            active_ema_decay = 0.990
        elif args.strict_refit_strategy == "ema997_opt":
            active_ema_decay = 0.997
        elif args.strict_refit_strategy == "swa60_fix":
            active_swa_start = 60
            active_swa_freq = 10
        print(f"  Strict refit mode: strategy={args.strict_refit_strategy} epochs={max_epochs}")

    # Scheduler
    if args.warmup_epochs > 0 and args.scheduler in ('cosine', 'plateau'):
        # JMP-style: linear warmup (10%→100%) + cosine decay; plateau arg ignored
        scheduler = WarmupCosineScheduler(
            optimizer,
            warmup_epochs=args.warmup_epochs,
            max_epochs=max_epochs,
            min_lr_factor=MIN_LR / max(args.lr, 1e-9)
        )
        use_epoch_step = True
        print(f"  Scheduler: WarmupCosine (warmup={args.warmup_epochs}, "
              f"max={max_epochs}, min_lr_factor={MIN_LR/max(args.lr,1e-9):.3f})")
    elif args.scheduler == 'exp_decay':
        # Paper DenseGNN: ExponentialDecay(initial=lr, decay_steps=5800, rate=0.5)
        # Keras applies this per optimizer step, not per epoch.
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=lambda step: 0.5 ** (float(step) / 5800.0))
        use_epoch_step = False
    elif args.scheduler == 'poly_keras':
        # kgcnn>KerasPolynomialDecaySchedule wraps tf.keras PolynomialDecay
        # with decay_steps = epochs * dataset_size / batch_size and power=1.
        dataset_size = args.poly_dataset_size if args.poly_dataset_size > 0 else len(train_loader.dataset)
        decay_steps = max(1.0, float(args.poly_decay_epochs) * float(dataset_size) / float(args.batch_size))
        lr_start = float(args.lr)
        lr_stop = float(args.poly_lr_stop)

        def _poly_lambda(step):
            frac = min(float(step), decay_steps) / decay_steps
            lr_now = (lr_start - lr_stop) * (1.0 - frac) + lr_stop
            return lr_now / max(lr_start, 1e-12)

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_poly_lambda)
        use_epoch_step = False
        print(f"  Scheduler: KerasPolynomialDecay(dataset_size={dataset_size}, "
              f"batch_size={args.batch_size}, epochs={args.poly_decay_epochs}, "
              f"lr_start={lr_start:g}, lr_stop={lr_stop:g}, decay_steps={decay_steps:.1f})")
    elif args.scheduler == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max_epochs, eta_min=MIN_LR)
        use_epoch_step = True
    elif args.scheduler == 'onecycle':
        steps_per_epoch = len(train_loader)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=args.lr, steps_per_epoch=steps_per_epoch,
            epochs=max_epochs, pct_start=0.1, anneal_strategy='cos')
        use_epoch_step = False
    else:  # plateau
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=LR_PATIENCE, factor=LR_FACTOR, min_lr=MIN_LR)
        use_epoch_step = True

    train_batches = None
    val_batches = None
    test_batches = None
    if args.disable_precache:
        print("  Pre-caching disabled")
    else:
        print("  Pre-caching batches to GPU...")
        train_batches = [b.to(device) for b in train_loader]
        val_batches = [b.to(device) for b in val_loader]
        if test_loader is not None:
            test_batches = [b.to(device) for b in test_loader]
            print(
                f"  Cached {len(train_batches)} train + {len(val_batches)} val + "
                f"{len(test_batches)} test batches"
            )
        else:
            print(f"  Cached {len(train_batches)} train + {len(val_batches)} val batches")
    train_targets_denorm = None
    if (args.use_lds or args.high_target_alpha > 0 or args.high_under_alpha > 0
            or args.high_mse_alpha > 0 or args.quantile_robust_alpha > 0):
        if train_batches is None:
            train_targets_denorm = torch.cat([
                (b.y.squeeze(-1) * label_std + label_mean).detach().cpu()
                for b in [tb.to(device) for tb in train_loader]
            ]).numpy()
        else:
            train_targets_denorm = torch.cat([
                (b.y.squeeze(-1) * label_std + label_mean).detach().cpu()
                for b in train_batches
            ]).numpy()
    lds_stats = None
    if args.use_lds:
        lds_stats = build_lds_reweight(
            train_targets_denorm,
            num_bins=args.lds_bins,
            ks=args.lds_ks,
            sigma=args.lds_sigma,
        )
        if lds_stats is not None:
            print(f"  LDS enabled: bins={args.lds_bins} ks={args.lds_ks} sigma={args.lds_sigma}")
    high_target_stats = None
    if args.high_target_alpha > 0 or args.high_under_alpha > 0 or args.high_mse_alpha > 0:
        q = float(np.quantile(train_targets_denorm, args.high_target_quantile))
        scale = float(np.std(train_targets_denorm) * args.high_target_temp + 1e-8)
        high_target_stats = (q, scale)
        print(
            f"  High-target reweight enabled: alpha={args.high_target_alpha} "
            f"under_alpha={args.high_under_alpha} "
            f"mse_alpha={args.high_mse_alpha} "
            f"q={args.high_target_quantile} thr={q:.6g} scale={scale:.6g}"
        )
    quantile_robust_stats = None
    if args.quantile_robust_alpha > 0:
        qlo = float(np.quantile(train_targets_denorm, args.quantile_robust_low))
        qhi = float(np.quantile(train_targets_denorm, args.quantile_robust_high))
        scale = float(np.std(train_targets_denorm) * 0.20 + 1e-8)
        quantile_robust_stats = (qlo, qhi, scale)
        print(
            f"  Quantile-robust reweight enabled: alpha={args.quantile_robust_alpha} "
            f"qlo={args.quantile_robust_low}:{qlo:.6g} "
            f"qhi={args.quantile_robust_high}:{qhi:.6g} "
            f"clip={args.quantile_robust_clip}"
        )
    if train_batches is not None and val_batches is not None:
        if test_batches is not None:
            del train_loader, val_loader, test_loader
        else:
            del train_loader, val_loader
        gc.collect()

    def _evaluate_state_mae(state_dict=None):
        restore_state = None
        if state_dict is not None:
            restore_state = copy.deepcopy(model.state_dict())
            merged = restore_state.copy()
            merged.update({k: v.detach().clone() for k, v in state_dict.items()})
            model.load_state_dict(merged)
        model.eval()
        with torch.no_grad():
            vp, vt, val_aux_parts_local = [], [], []
            val_iter_local = val_batches if val_batches is not None else val_loader
            for batch in val_iter_local:
                if val_batches is None:
                    batch = batch.to(device)
                out = model(batch)
                aux_local = None
                if isinstance(out, tuple) and len(out) == 3:
                    pred, _, aux_local = out
                elif isinstance(out, tuple) and len(out) == 2:
                    pred, aux_local = out
                else:
                    pred = out
                pred = pred.squeeze(-1)
                pred = pred.clamp(-100, 100)
                pred = torch.where(torch.isnan(pred), torch.zeros_like(pred), pred)
                p = (pred * label_std + label_mean).cpu()
                t = (batch.y.squeeze(-1) * label_std + label_mean).cpu()
                if args.log_target:
                    p = torch.expm1(p)
                    t = torch.expm1(t)
                vp.append(p)
                vt.append(t)
                if pretrain_aux_only and aux_local is not None and 'jmp_recon' in aux_local:
                    val_aux_parts_local.append(F.mse_loss(aux_local['jmp_recon'], batch.jmp_feat).detach().cpu())
        if restore_state is not None:
            model.load_state_dict(restore_state)
        vp_final_local = torch.cat(vp)
        vt_final_local = torch.cat(vt)
        if _y_transform_info is not None:
            kind, offset = _y_transform_info
            if kind == "log1p":
                vp_final_local = torch.expm1(vp_final_local) - offset
                vt_final_local = torch.expm1(vt_final_local) - offset
        mae_local = (vp_final_local - vt_final_local).abs().mean().item()
        if np.isnan(mae_local) or np.isinf(mae_local):
            mae_local = float('inf')
        aux_metric_local = None
        if val_aux_parts_local:
            aux_metric_local = torch.stack(val_aux_parts_local).mean().item()
            if np.isnan(aux_metric_local) or np.isinf(aux_metric_local):
                aux_metric_local = float('inf')
        return mae_local, aux_metric_local

    # Training loop
    pretrain_aux_only = (args.arch == 'tpt_dense_v7_jmppt' and args.aux_jmp_only)
    best_mae, best_aux, best_state, pcnt = float('inf'), float('inf'), None, 0
    best_epoch = 0
    best_state_source = "reference"
    ema_state = None
    swa_state = None
    swa_n = 0
    strict_strategy_pool = args.strict_strategy_pool
    use_strict_strategy_pool = strict_strategy_pool != "none"
    pool_ema_states = {}
    pool_ema_decays = {}
    pool_swa_state = None
    pool_swa_n = 0
    pool_swa_start = 0
    pool_swa_freq = 10
    if use_strict_strategy_pool:
        if not args.strict_matbench:
            raise ValueError("--strict_strategy_pool requires --strict_matbench")
        if args.ema_decay > 0 or args.swa_start_epoch > 0:
            raise ValueError("--strict_strategy_pool cannot be combined with --ema_decay/--swa_start_epoch")
        if strict_strategy_pool == "boostv4_v1":
            pool_ema_decays = {
                "ema990_opt": 0.990,
                "ema997_opt": 0.997,
            }
            pool_ema_states = {
                name: {
                    k: v.detach().clone()
                    for k, v in model.state_dict().items()
                    if torch.is_floating_point(v)
                }
                for name in pool_ema_decays
            }
            pool_swa_start = 60
            pool_swa_freq = 10
            print("  Strict strategy pool: boostv4_v1 "
                  "(reference + ema990_opt + ema997_opt + swa60_fix)")
        else:
            raise ValueError(f"Unknown strict strategy pool: {strict_strategy_pool}")
    else:
        if active_ema_decay > 0:
            ema_state = {
                k: v.detach().clone()
                for k, v in model.state_dict().items()
                if torch.is_floating_point(v)
            }
            print(f"  EMA enabled: decay={active_ema_decay}")
        if active_swa_start > 0:
            print(f"  SWA enabled: start={active_swa_start} freq={active_swa_freq}")
    t_train_start = time.time()

    for epoch in range(1, max_epochs + 1):
        # Time budget enforcement
        elapsed = time.time() - t_train_start
        if not args.no_time_limit and elapsed > TIME_BUDGET:
            print(f"  Time budget {TIME_BUDGET}s reached at epoch {epoch}")
            break

        if train_batches is not None:
            import random
            random.shuffle(train_batches)

        model.train()
        tl, nb = 0.0, 0
        train_iter = train_batches if train_batches is not None else train_loader
        for batch in train_iter:
            if train_batches is None:
                batch = batch.to(device)
            # Data augmentation (coord jitter + DropEdge)
            if args.augment:
                batch = batch.clone()
                # Coordinate jitter: N(0, 0.01Å)
                batch.pos = batch.pos + torch.randn_like(batch.pos) * 0.01
                # DropEdge: randomly drop 10% of edges
                if batch.edge_index.shape[1] > 10:
                    n_edges = batch.edge_index.shape[1]
                    mask = torch.rand(n_edges, device=batch.edge_index.device) > 0.1
                    batch.edge_index = batch.edge_index[:, mask]
                    batch.edge_attr = batch.edge_attr[mask]
                    if hasattr(batch, 'angle_index') and batch.angle_index.numel() > 0:
                        batch.angle_index = torch.zeros(2, 0, dtype=torch.long,
                                                         device=batch.edge_index.device)

            teacher_pred_consistency = None
            if (args.ema_consistency_lambda > 0 and ema_state is not None
                    and epoch >= max(args.ema_consistency_after, 1)):
                # Run EMA teacher before the online forward. Loading EMA weights
                # after online forward would mutate parameters referenced by the
                # autograd graph and break backward version checks.
                restore_state = copy.deepcopy(model.state_dict())
                merged_state = restore_state.copy()
                merged_state.update({k: v.detach().clone() for k, v in ema_state.items()})
                model.load_state_dict(merged_state)
                model.eval()
                with torch.no_grad():
                    teacher_out = model(batch)
                    if isinstance(teacher_out, tuple) and len(teacher_out) == 3:
                        teacher_pred_consistency = teacher_out[0]
                    elif isinstance(teacher_out, tuple):
                        teacher_pred_consistency = teacher_out[0]
                    else:
                        teacher_pred_consistency = teacher_out
                    teacher_pred_consistency = teacher_pred_consistency.squeeze(-1).detach()
                model.load_state_dict(restore_state)
                model.train()

            optimizer.zero_grad()
            out = model(batch)
            aux = None
            uq_var = None
            if isinstance(out, tuple) and len(out) == 3:
                # UQ-MoE: (mu, var, aux_dict)
                pred, uq_var, aux = out
            elif isinstance(out, tuple):
                pred, aux = out
            else:
                pred = out
            pred = pred.squeeze(-1)
            if uq_var is not None:
                uq_var = uq_var.squeeze(-1)
            target = batch.y.squeeze(-1)
            sample_weight = None
            if args.use_lds:
                target_denorm = target * label_std + label_mean
                sample_weight = lds_lookup_weights(target_denorm, lds_stats)
            if args.low_modulus_alpha > 0 and epoch >= max(args.reweight_after, 1):
                target_denorm = target * label_std + label_mean
                low_w = low_modulus_reweight(
                    target_denorm, task,
                    alpha=args.low_modulus_alpha,
                    temp=args.low_modulus_temp,
                )
                sample_weight = low_w if sample_weight is None else (sample_weight * low_w)
            if args.high_target_alpha > 0 and epoch >= max(args.reweight_after, 1):
                target_denorm = target * label_std + label_mean
                q, scale = high_target_stats
                high_w = 1.0 + args.high_target_alpha * torch.sigmoid((target_denorm - q) / scale)
                sample_weight = high_w if sample_weight is None else (sample_weight * high_w)
            if args.high_under_alpha > 0 and epoch >= max(args.reweight_after, 1):
                target_denorm = target * label_std + label_mean
                q, scale = high_target_stats
                high_gate = torch.sigmoid((target_denorm - q) / scale)
                under_gate = (pred.detach() < target).to(target.dtype)
                under_w = 1.0 + args.high_under_alpha * high_gate * under_gate
                sample_weight = under_w if sample_weight is None else (sample_weight * under_w)
            if args.residual_reweight_alpha > 0 and epoch >= max(args.residual_reweight_after, 1):
                res = (pred.detach() - target).abs()
                scale = res.detach().median().clamp(min=1e-6)
                hard_w = 1.0 + args.residual_reweight_alpha * torch.tanh(res / scale)
                sample_weight = hard_w if sample_weight is None else (sample_weight * hard_w)
            if args.quantile_robust_alpha > 0 and epoch >= max(args.reweight_after, 1):
                target_denorm = target * label_std + label_mean
                qlo, qhi, qscale = quantile_robust_stats
                low_tail = torch.sigmoid((qlo - target_denorm) / qscale)
                high_tail = torch.sigmoid((target_denorm - qhi) / qscale)
                q_w = 1.0 + args.quantile_robust_alpha * (low_tail + high_tail)
                q_w = q_w.clamp(max=args.quantile_robust_clip)
                sample_weight = q_w if sample_weight is None else (sample_weight * q_w)
            if (args.arch == 'tpt_dense' and args.head == 'evi' or
                    args.arch == 'tpt_dense_ctg_stage_evi' or
                    args.arch == 'dense_gnn_strict_evi' or
                    args.arch == 'dense_gnn_strict_max_evi' or
                    args.arch == 'dense_gnn_strict_meanmax_evi' or
                    args.arch == 'dense_gnn_hybrid_evi' or
                    args.arch == 'densegnn_lite_evi') and aux is not None and 'gamma' in aux:
                # TPT-Dense NIG evidential loss with L1 warmup
                from densegnn_torch.models.evidential import nig_nll_loss, nig_reg
                tgt = target.unsqueeze(-1)
                if epoch < args.evi_warmup:
                    loss = F.l1_loss(aux['gamma'], tgt)
                else:
                    loss = nig_nll_loss(tgt, aux['gamma'], aux['nu'], aux['alpha'], aux['beta']) \
                         + args.evi_lam * nig_reg(tgt, aux['gamma'], aux['nu'], aux['alpha'])
            elif args.arch in ('densegnn_evi', 'hetmoe_evi', 'dense_orig_evi', 'mhc_evi') and aux is not None and 'gamma' in aux:
                # Evidential loss with beta-NLL (use local function for hetmoe_evi)
                loss = evidential_loss_fn(
                    aux['gamma'].squeeze(-1), aux['nu'].squeeze(-1),
                    aux['alpha'].squeeze(-1), aux['beta'].squeeze(-1),
                    target,
                    lmbda=model.evidential_lambda, beta_nll=model.beta_nll)
            elif args.arch == 'dense_boost' and aux is not None and 'stage_preds' in aux:
                stages = aux['stage_preds']
                def _pl(a, b):
                    return F.smooth_l1_loss(a, b, beta=args.huber_delta) if args.loss == 'smooth_l1' else F.l1_loss(a, b)
                final_loss = _pl(pred, target)
                stage_target = target.unsqueeze(0).expand_as(stages)
                stage_loss = _pl(stages, stage_target)
                # Residual targets = raw residual from previous stage
                res_targets = target.unsqueeze(0) - stages[:-1].detach()
                res_deltas = aux['residual_deltas']
                res_loss = _pl(res_deltas, res_targets)
                loss = final_loss + args.boost_stage_lambda * stage_loss + args.boost_residual_lambda * res_loss
            elif args.arch in ('boost_lite_slim', 'boost_lite_dense') and aux is not None and 'base_pred' in aux:
                base_p = aux['base_pred']
                if args.loss == 'smooth_l1':
                    final_loss = F.smooth_l1_loss(pred, target, beta=args.huber_delta)
                    base_loss = F.smooth_l1_loss(base_p, target, beta=args.huber_delta)
                else:
                    final_loss = F.l1_loss(pred, target)
                    base_loss = F.l1_loss(base_p, target)
                loss = final_loss + args.boost_stage_lambda * base_loss
            elif (args.arch in ('tpt_dense_a_nojmp_boost', 'tpt_dense_e_comp_boost', 'tpt_dense_e_comp_resboost', 'tpt_dense_compact_boost', 'tpt_dense_compact_boost_v4', 'tpt_dense_6m_boost', 'tpt_dense_6m_boost_v4', 'tpt_dense_6m_boost_v5', 'tpt_dense_6m_eqv3geo_boost', 'tpt_dense_6m_eqv3lite_boost', 'tpt_dense_6m_localedge_v4', 'tpt_dense_6m_boo_v1', 'tpt_dense_6m_phaseedge_v1', 'tpt_dense_6m_optaniso_v1', 'tpt_dense_6m_rectoken_v1', 'tpt_dense_6m_repfuse_v1', 'tpt_dense_6m_router_v1', 'tpt_dense_6m_symmrouter_v1', 'tpt_dense_6m_lateangle_v1', 'tpt_dense_6m_boostdec_v1', 'tpt_dense_6m_dualtoken_v1', 'tpt_dense_6m_dualcross_v1', 'tpt_dense_6m_dualfeedback_v1', 'tpt_dense_6m_stage_v4', 'tpt_dense_6m_stage_mr_v4', 'tpt_dense_6m_stageangle_v1', 'tpt_dense_6m_stagegraph_v1', 'tpt_dense_6m_chemenv_v1', 'tpt_dense_6m_envshell_v1', 'tpt_dense_6m_angle_v4', 'tpt_dense_6m_periodic_v4', 'tpt_dense_6m_paq_v4', 'tpt_dense_ctg_graphbank', 'tpt_dense_ctg_stage', 'tpt_dense_ctg_full', 'tpt_dense_xattn_align_boost', 'tpt_dense_xattn_resalign_boost', 'tpt_dense_xattn_ctxalign_boost', 'tpt_dense_e_comp_phys_boost', 'tpt_dense_e_comp_mr_boost', 'tpt_dense_e_comp_boost_v4attn', 'tpt_dense_e_comp_boost_last', 'tpt_dense_e_comp_align_boost', 'tpt_dense_e_comp_disentangle_boost', 'tpt_dense_e_comp_graphalign_boost', 'tpt_dense_e_comp_filmalign_boost', 'tpt_dense_e_comp_sta_boost') or args.arch.startswith('tpt_dense_6m_align_')) and aux is not None and 'base_pred' in aux:
                base_p = aux['base_pred']
                delta = aux['residual_delta']
                residual_target = target - base_p.detach()
                def _boost_point_loss(a, b):
                    if args.loss == 'smooth_l1':
                        point = F.smooth_l1_loss(a, b, beta=args.huber_delta, reduction='none')
                    else:
                        point = (a - b).abs()
                    if sample_weight is not None:
                        sw = sample_weight
                        while sw.dim() < point.dim():
                            sw = sw.unsqueeze(0)
                        point = point * sw
                    return point.mean()
                final_loss = _boost_point_loss(pred, target)
                base_loss = _boost_point_loss(base_p, target)
                if args.arch in ('tpt_dense_e_comp_mr_boost', 'tpt_dense_6m_stage_mr_v4') and 'residual_deltas' in aux:
                    rds = aux['residual_deltas']
                    residual_loss = _boost_point_loss(rds, residual_target.unsqueeze(0).expand_as(rds))
                else:
                    residual_loss = _boost_point_loss(delta, residual_target)
                if args.boost_warmup > 0 and epoch < args.boost_warmup:
                    loss = base_loss
                    if args.tri_align_lambda > 0 and aux is not None and 'tri_align_loss' in aux:
                        loss = loss + args.tri_align_lambda * aux['tri_align_loss']
                    if args.tri_private_lambda > 0 and aux is not None and 'tri_private_loss' in aux:
                        loss = loss + args.tri_private_lambda * aux['tri_private_loss']
                    if args.charge_neutral_lambda > 0 and aux is not None and 'charge_neutral_loss' in aux:
                        loss = loss + args.charge_neutral_lambda * aux['charge_neutral_loss']
                else:
                    loss = final_loss \
                        + args.boost_stage_lambda * base_loss \
                        + args.boost_residual_lambda * residual_loss
                    if args.boost_delta_penalty > 0:
                        loss = loss + args.boost_delta_penalty * (delta ** 2).mean()
                    if args.tri_align_lambda > 0 and aux is not None and 'tri_align_loss' in aux:
                        loss = loss + args.tri_align_lambda * aux['tri_align_loss']
                    if args.tri_private_lambda > 0 and aux is not None and 'tri_private_loss' in aux:
                        loss = loss + args.tri_private_lambda * aux['tri_private_loss']
                    if args.charge_neutral_lambda > 0 and aux is not None and 'charge_neutral_loss' in aux:
                        loss = loss + args.charge_neutral_lambda * aux['charge_neutral_loss']
            elif args.arch == 'forest_boost' and aux is not None and 'base_pred' in aux:
                base_p = aux['base_pred']
                rf_deltas = aux['rf_deltas']  # (N_branches, B)
                residual_target = (target - base_p.detach()).unsqueeze(0).expand_as(rf_deltas)
                if args.loss == 'smooth_l1':
                    final_loss = F.smooth_l1_loss(pred, target, beta=args.huber_delta)
                    base_loss = F.smooth_l1_loss(base_p, target, beta=args.huber_delta)
                    rf_loss = F.smooth_l1_loss(rf_deltas, residual_target, beta=args.huber_delta)
                else:
                    final_loss = F.l1_loss(pred, target)
                    base_loss = F.l1_loss(base_p, target)
                    rf_loss = F.l1_loss(rf_deltas, residual_target)
                loss = final_loss + args.boost_stage_lambda * base_loss \
                     + args.boost_residual_lambda * rf_loss
            elif args.loss == 'focal_r':
                loss = focal_r_loss(
                    pred, target,
                    sample_weight=sample_weight,
                    beta=args.focal_beta,
                    gamma=args.focal_gamma,
                )
            elif args.arch == 'het_prior_rf' and aux is not None and 'branch_preds' in aux:
                bp = aux['branch_preds']  # (n_experts, B)
                tgt_b = target.unsqueeze(0).expand_as(bp)
                if args.loss == 'smooth_l1':
                    branch_loss = F.smooth_l1_loss(bp, tgt_b, beta=args.huber_delta)
                    fused_loss = F.smooth_l1_loss(pred, target, beta=args.huber_delta)
                else:
                    branch_loss = F.l1_loss(bp, tgt_b)
                    fused_loss = F.l1_loss(pred, target)
                # Diversity penalty: mean pairwise cosine similarity of branch residuals
                residuals = bp - tgt_b  # (n_experts, B)
                n_exp = residuals.size(0)
                div_loss = torch.tensor(0.0, device=residuals.device)
                n_pairs = 0
                for ii in range(n_exp):
                    for jj in range(ii + 1, n_exp):
                        cos = F.cosine_similarity(residuals[ii], residuals[jj], dim=0)
                        div_loss = div_loss + cos.abs()
                    n_pairs += 1
                if n_pairs > 0:
                    div_loss = div_loss / n_pairs
                loss = fused_loss + args.het_branch_lambda * branch_loss + args.het_div_lambda * div_loss
            elif args.arch == 'het_boost_rf' and aux is not None and 'stage_preds' in aux:
                stages = aux['stage_preds']          # (n_stages, B)

                def _point_loss(a, b):
                    if args.loss == 'smooth_l1':
                        point = F.smooth_l1_loss(a, b, beta=args.huber_delta, reduction='none')
                    else:
                        point = (a - b).abs()
                    if sample_weight is not None:
                        sw = sample_weight
                        while sw.dim() < point.dim():
                            sw = sw.unsqueeze(0)
                        point = point * sw
                    return point.mean()

                target_stages = target.unsqueeze(0).expand_as(stages)
                # v1: residual branches learn raw residual (y - F_{m-1})
                residual_targets = target.unsqueeze(0) - stages[:-1].detach()
                deltas = aux.get('residual_deltas', stages[1:] - stages[:-1])
                final_loss = _point_loss(pred, target)
                stage_loss = _point_loss(stages, target_stages)
                residual_loss = _point_loss(deltas, residual_targets)
                loss = final_loss \
                    + args.boost_stage_lambda * stage_loss \
                    + args.boost_residual_lambda * residual_loss
            elif args.arch in ('rf_gnn_a', 'rf_gnn_b', 'rf_gnn_c') and aux is not None and 'branch_preds' in aux:
                bp = aux['branch_preds']  # (n_branches, B)
                tgt_b = target.unsqueeze(0).expand_as(bp)
                if args.loss == 'smooth_l1':
                    point = F.smooth_l1_loss(bp, tgt_b, beta=args.huber_delta, reduction='none')
                else:
                    point = (bp - tgt_b).abs()
                if args.rf_bootstrap_ratio < 1.0:
                    # With-replacement bootstrap (sklearn RF style)
                    B = bp.size(1)
                    n_boot = max(1, int(args.rf_bootstrap_ratio * B))
                    boot_losses = []
                    for bi in range(bp.size(0)):
                        idx = torch.randint(0, B, (n_boot,), device=bp.device)
                        boot_losses.append(point[bi][idx].mean())
                    loss = torch.stack(boot_losses).mean()
                else:
                    loss = point.mean()
            else:
                if sample_weight is None:
                    loss = loss_fn(pred, target)
                else:
                    point = (pred - target).abs()
                    if args.loss == 'huber':
                        point = torch.where(
                            point <= args.huber_delta,
                            0.5 * point.pow(2) / args.huber_delta,
                            point - 0.5 * args.huber_delta,
                        )
                    loss = (point * sample_weight).mean()
                if args.high_mse_alpha > 0 and epoch >= max(args.reweight_after, 1):
                    target_denorm = target * label_std + label_mean
                    q, scale = high_target_stats
                    high_gate = torch.sigmoid((target_denorm - q) / scale)
                    loss = loss + args.high_mse_alpha * (high_gate * (pred - target).pow(2)).mean()
            if teacher_pred_consistency is not None:
                consistency_loss = F.smooth_l1_loss(pred, teacher_pred_consistency, beta=args.huber_delta)
                loss = loss + args.ema_consistency_lambda * consistency_loss
            # Multi-task auxiliary loss (ordinary MT and elastic coupled head)
            if args.arch in ('tpt_dense_mt', 'tpt_dense_elastic_coupled') and aux is not None and 'pred_aux' in aux:
                pred_aux = aux['pred_aux'].squeeze(-1)
                # Get aux target from batch — batch.y_aux was normalized same as y
                if hasattr(batch, 'y_aux'):
                    y_aux_raw = batch.y_aux.view(-1)
                    # Apply same normalization as main target
                    target_aux = (y_aux_raw - label_mean) / max(label_std, 1e-9)
                    aux_loss = (pred_aux - target_aux).abs().mean()
                    loss = loss + args.aux_weight * aux_loss
                    # Physical consistency regularizer
                    if _aux_task_info is not None and args.aux_consistency_weight > 0:
                        a = _aux_task_info['linear_a']
                        b = _aux_task_info['linear_b']
                        # Note: a, b are on raw-y scale; on normalized scale y_aux = a*y_main + b_norm
                        # Derivation: (y_a - mean)/std = a*(y_m - mean)/std + (a*mean + b - mean)/std
                        #           = a*pred_main + (a-1)*mean/std + b/std
                        b_norm = ((a - 1) * label_mean + b) / max(label_std, 1e-9)
                        consistency = (pred_aux - (a * pred + b_norm)).abs().mean()
                        loss = loss + args.aux_consistency_weight * consistency

            if aux is not None and args.arch == 'phys_pseudo_expert':
                target_denorm = target * label_std + label_mean
                reg_labels = phys_regime_labels_from_target(target_denorm)
                route_ce = F.cross_entropy(aux["regime_logits"], reg_labels)
                chosen_pred = aux["expert_preds"].gather(1, reg_labels.unsqueeze(-1)).squeeze(-1)
                expert_l1 = (chosen_pred - target).abs().mean()
                gate_nll = F.nll_loss((aux["gate"] + 1e-8).log(), reg_labels)
                loss = loss + 0.20 * route_ce + 0.30 * expert_l1 + 0.10 * gate_nll
            if aux is not None and args.arch == 'family_supervised_expert':
                fam_labels = family_bucket_labels_from_batch(task, batch)
                fam_ce = F.cross_entropy(aux["family_logits"], fam_labels)
                chosen_pred = aux["expert_preds"].gather(1, fam_labels.unsqueeze(-1)).squeeze(-1)
                fam_l1 = (chosen_pred - target).abs().mean()
                gate_nll = F.nll_loss((aux["gate"] + 1e-8).log(), fam_labels)
                loss = loss + 0.20 * fam_ce + 0.30 * fam_l1 + 0.10 * gate_nll
            if aux is not None and args.arch == 'tpt_dense_v7_jmppt' and 'jmp_recon' in aux:
                aux_loss = F.mse_loss(aux['jmp_recon'], batch.jmp_feat)
                if args.aux_jmp_only:
                    loss = aux_loss
                elif args.aux_jmp_coef > 0:
                    loss = loss + args.aux_jmp_coef * aux_loss
            # Diversity regularization for multi-expert model
            if hasattr(model, 'diversity_loss'):
                div_loss = model.diversity_loss(batch)
                loss = loss + model.diversity_weight * div_loss
            if torch.isnan(loss):
                continue
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            if sam_opt is not None:
                # SAM first_step: perturb weights along grad direction
                sam_opt.first_step(zero_grad=True)
                # SAM second pass: re-forward on perturbed weights, simplified L1 loss.
                # For Evi/Boost heads we use L1 on the predictive mean (γ for evi, pred for others)
                # — this is SAM-lite (Foret et al. §4.1 variant), still captures sharpness direction.
                out2 = model(batch)
                if isinstance(out2, tuple) and len(out2) == 3:
                    pred2, _, aux2 = out2
                elif isinstance(out2, tuple):
                    pred2, aux2 = out2
                else:
                    pred2, aux2 = out2, None
                pred2 = pred2.squeeze(-1)
                tgt2 = batch.y.squeeze(-1)
                if aux2 is not None and 'gamma' in aux2:
                    loss2 = F.l1_loss(aux2['gamma'].squeeze(-1), tgt2)
                else:
                    loss2 = F.l1_loss(pred2, tgt2)
                if not torch.isnan(loss2):
                    loss2.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                sam_opt.second_step(zero_grad=True)
            else:
                optimizer.step()
            if use_strict_strategy_pool:
                with torch.no_grad():
                    cur_state = model.state_dict()
                    for name, decay in pool_ema_decays.items():
                        state = pool_ema_states[name]
                        for k, v in state.items():
                            v.mul_(decay).add_(cur_state[k].detach(), alpha=1.0 - decay)
            elif ema_state is not None:
                with torch.no_grad():
                    cur_state = model.state_dict()
                    for k, v in ema_state.items():
                        v.mul_(active_ema_decay).add_(cur_state[k].detach(), alpha=1.0 - active_ema_decay)
            if args.scheduler in ('onecycle', 'exp_decay', 'poly_keras'):
                scheduler.step()
            tl += loss.item()
            nb += 1

        val_mae, val_aux = (None, None)
        ema_val_mae, ema_val_aux = (None, None)
        pool_val_metrics = {}
        if use_strict_strategy_pool and epoch >= pool_swa_start and epoch % max(pool_swa_freq, 1) == 0:
            cur_state = copy.deepcopy(model.state_dict())
            if pool_swa_state is None:
                pool_swa_state = cur_state
                pool_swa_n = 1
            else:
                pool_swa_n += 1
                with torch.no_grad():
                    for k, v in pool_swa_state.items():
                        if torch.is_floating_point(v):
                            v.add_(cur_state[k] - v, alpha=1.0 / pool_swa_n)
                        else:
                            v.copy_(cur_state[k])
        elif active_swa_start > 0 and epoch >= active_swa_start and epoch % max(active_swa_freq, 1) == 0:
            cur_state = copy.deepcopy(model.state_dict())
            if swa_state is None:
                swa_state = cur_state
                swa_n = 1
            else:
                swa_n += 1
                with torch.no_grad():
                    for k, v in swa_state.items():
                        if torch.is_floating_point(v):
                            v.add_(cur_state[k] - v, alpha=1.0 / swa_n)
                        else:
                            v.copy_(cur_state[k])

        if not refit_only:
            # Validation (also from GPU cache)
            val_mae, val_aux = _evaluate_state_mae()
            if use_strict_strategy_pool:
                for name, state in pool_ema_states.items():
                    cand_mae, cand_aux = _evaluate_state_mae(state)
                    pool_val_metrics[name] = (
                        cand_aux if pretrain_aux_only and cand_aux is not None else cand_mae,
                        cand_mae,
                    )
                if pool_swa_state is not None:
                    cand_mae, cand_aux = _evaluate_state_mae(pool_swa_state)
                    pool_val_metrics["swa60_fix"] = (
                        cand_aux if pretrain_aux_only and cand_aux is not None else cand_mae,
                        cand_mae,
                    )
            elif ema_state is not None:
                ema_val_mae, ema_val_aux = _evaluate_state_mae(ema_state)

            # Scheduler step
            if use_epoch_step:
                if args.scheduler == 'plateau':
                    scheduler.step(val_mae)
                else:
                    scheduler.step()
        elif use_epoch_step:
            if args.scheduler == 'plateau':
                scheduler.step(tl / max(nb, 1))
            else:
                scheduler.step()

        if epoch % 10 == 0 or epoch == 1:
            lr_now = optimizer.param_groups[0]['lr']
            dt = time.time() - t_train_start
            remain = TIME_BUDGET - dt
            if refit_only:
                print(f"  ep {epoch:3d} | loss {tl/max(nb,1):.4f} | "
                      f"refit_strategy {args.strict_refit_strategy} | "
                      f"lr {lr_now:.1e} | dt {dt:.0f}s | remain {remain:.0f}s")
            else:
                gap = (val_mae - task_info['sota']) / task_info['sota'] * 100
                if pretrain_aux_only and val_aux is not None:
                    print(f"  ep {epoch:3d} | aux {tl/max(nb,1):.4f} | "
                          f"val_aux {val_aux:.4f} | MAE {val_mae:.4f} | vs SOTA {gap:+.1f}% | "
                          f"lr {lr_now:.1e} | dt {dt:.0f}s | remain {remain:.0f}s")
                else:
                    print(f"  ep {epoch:3d} | loss {tl/max(nb,1):.4f} | "
                          f"MAE {val_mae:.4f} | vs SOTA {gap:+.1f}% | "
                          f"lr {lr_now:.1e} | dt {dt:.0f}s | remain {remain:.0f}s")
                if use_strict_strategy_pool:
                    pool_parts = []
                    for name in ("ema990_opt", "ema997_opt", "swa60_fix"):
                        if name in pool_val_metrics:
                            pool_parts.append(f"{name} {pool_val_metrics[name][1]:.4f}")
                    if pool_parts:
                        print("           " + " | ".join(pool_parts))
                elif ema_val_mae is not None:
                    ema_gap = (ema_val_mae - task_info['sota']) / task_info['sota'] * 100
                    print(f"           EMA_MAE {ema_val_mae:.4f} | vs SOTA {ema_gap:+.1f}%")

        if not refit_only:
            metric_to_track = val_aux if pretrain_aux_only and val_aux is not None else val_mae
            state_to_save = copy.deepcopy(model.state_dict())
            state_source = "reference"
            if use_strict_strategy_pool:
                for name, (cand_metric, _cand_mae) in pool_val_metrics.items():
                    if cand_metric < metric_to_track:
                        metric_to_track = cand_metric
                        state_source = name
                        if name == "swa60_fix":
                            state_to_save = copy.deepcopy(pool_swa_state)
                        else:
                            state_to_save = copy.deepcopy(model.state_dict())
                            for k, v in pool_ema_states[name].items():
                                state_to_save[k] = v.detach().clone()
            elif ema_val_mae is not None:
                ema_metric = ema_val_aux if pretrain_aux_only and ema_val_aux is not None else ema_val_mae
                if ema_metric < metric_to_track:
                    metric_to_track = ema_metric
                    state_source = "ema"
                    state_to_save = copy.deepcopy(model.state_dict())
                    for k, v in ema_state.items():
                        state_to_save[k] = v.detach().clone()
            if metric_to_track < (best_aux if pretrain_aux_only else best_mae):
                if pretrain_aux_only:
                    best_aux = metric_to_track
                else:
                    best_mae = metric_to_track
                best_state = state_to_save
                best_epoch = epoch
                best_state_source = state_source
                pcnt = 0
            else:
                pcnt += 1
                _patience = args.patience_override if args.patience_override > 0 else PATIENCE
                if not args.no_early_stop and pcnt >= _patience:
                    print(f"  Early stop at epoch {epoch}")
                    break

    # Save checkpoint if requested
    if args.save_ckpt:
        os.makedirs(os.path.dirname(args.save_ckpt) if os.path.dirname(args.save_ckpt) else '.', exist_ok=True)
        torch.save(best_state, args.save_ckpt)
        print(f"  Saved checkpoint to {args.save_ckpt}")

    if pretrain_aux_only:
        print()
        print("---")
        print(f"task:             {task}")
        print(f"pretrain_aux_mse: {best_aux:.6f}")
        print(f"monitor_mae:      {val_mae:.6f}")
        print("mode:             jmp_feature_reconstruction_pretrain")
        raise SystemExit(0)

    if refit_only:
        if args.strict_refit_strategy == "swa60_fix" and swa_state is not None:
            best_state = swa_state
            best_state_source = "swa60_fix"
        elif args.strict_refit_strategy in ("ema990_opt", "ema997_opt") and ema_state is not None:
            best_state = copy.deepcopy(model.state_dict())
            for k, v in ema_state.items():
                best_state[k] = v.detach().clone()
            best_state_source = args.strict_refit_strategy
        else:
            best_state = copy.deepcopy(model.state_dict())
            best_state_source = "reference"
        best_epoch = max_epochs
        selected_val_mae = args.strict_selected_val_mae
        selected_val_aux = None
        print(f"  Refit final state: {best_state_source} @ epoch {best_epoch}")
    elif (not use_strict_strategy_pool) and active_swa_start > 0 and swa_state is not None:
        best_state = swa_state
        best_state_source = "swa60_fix"
        best_epoch = epoch
        print(f"  Using SWA averaged state for final eval: n={swa_n}")
    else:
        selected_val_mae = best_mae
        selected_val_aux = best_aux if pretrain_aux_only else None
        if not pretrain_aux_only:
            print(f"  Selected strategy/state: {best_state_source} @ epoch {best_epoch} "
                  f"(inner_val_mae={selected_val_mae:.6f})")

    if args.strict_inner_selection_only:
        if args.save_preds:
            save_dict = {
                "selected_strategy": np.array(best_state_source, dtype=object),
                "selected_epoch": np.asarray(best_epoch, dtype=np.int64),
                "selected_val_mae": np.asarray(selected_val_mae, dtype=np.float64),
                "strict_strategy_pool": np.array(strict_strategy_pool, dtype=object),
                "strict_outer_fold": np.asarray(args.fold, dtype=np.int64),
                "strict_inner_fold": np.asarray(-1 if strict_inner_fold is None else strict_inner_fold, dtype=np.int64),
                "strict_outer_seed": np.asarray(args.strict_outer_seed, dtype=np.int64),
            }
            if strict_test_idx is not None:
                save_dict["strict_outer_test_idx"] = np.asarray(strict_test_idx, dtype=np.int64)
            np.savez(args.save_preds, **save_dict)
            print(f"  Saved strict selection to {args.save_preds}")
        print()
        print("---")
        print(f"task:             {task}")
        print(f"selected_strategy:{best_state_source}")
        print(f"selected_epoch:   {best_epoch}")
        print(f"selected_val_mae: {selected_val_mae:.6f}")
        print("mode:             strict_inner_selection_only")
        raise SystemExit(0)

    # Final evaluation: strict matbench uses outer test fold; legacy path uses val fold.
    # Robust: try/except around the entire eval+save to guarantee pred output
    model.load_state_dict(best_state)
    model.eval()
    uq_aux_list = []  # collect raw aux dicts for post-processing
    final_iter = test_batches if test_batches is not None else (
        test_loader if test_loader is not None else (
            val_batches if val_batches is not None else val_loader
        )
    )
    with torch.no_grad():
        vp, vt, vvar = [], [], []
        for batch in final_iter:
            if test_batches is None and val_batches is None:
                batch = batch.to(device)
            out = model(batch)
            # Universal output parsing: handle any return format
            if isinstance(out, tuple) and len(out) == 3:
                pred, var_total, aux = out
                vvar.append(var_total.squeeze(-1).cpu())
                uq_aux_list.append({k: v.cpu() if torch.is_tensor(v) else v
                                     for k, v in aux.items()})
            elif isinstance(out, tuple) and len(out) == 2:
                pred, aux = out
            else:
                pred = out
            pred = pred.squeeze(-1)
            pred = pred.clamp(-100, 100)
            pred = torch.where(torch.isnan(pred), torch.zeros_like(pred), pred)
            p = (pred * label_std + label_mean).cpu()
            t = (batch.y.squeeze(-1) * label_std + label_mean).cpu()
            if args.log_target:
                p = torch.expm1(p)
                t = torch.expm1(t)
            vp.append(p)
            vt.append(t)
    preds = torch.cat(vp).numpy()
    targets = torch.cat(vt).numpy()

    # Inverse-transform predictions if target_transform was applied
    _preds_transformed = None
    _targets_transformed = None
    if _y_transform_info is not None:
        kind, offset = _y_transform_info
        if kind == "log1p":
            _preds_transformed = preds.copy()
            _targets_transformed = targets.copy()
            preds = np.expm1(preds) - offset
            targets = np.expm1(targets) - offset
            print(f"  Inverse transform applied (log1p → original scale)")

    final_mae = float(np.abs(preds - targets).mean())

    # Save predictions — ALWAYS saves at least (preds, targets), UQ extras are best-effort
    if args.save_preds:
        save_dict = dict(preds=preds, targets=targets)
        save_dict["selected_strategy"] = np.array(best_state_source, dtype=object)
        save_dict["selected_epoch"] = np.asarray(best_epoch, dtype=np.int64)
        save_dict["selected_val_mae"] = np.asarray(selected_val_mae, dtype=np.float64)
        save_dict["final_mae"] = np.asarray(final_mae, dtype=np.float64)
        save_dict["strict_strategy_pool"] = np.array(strict_strategy_pool, dtype=object)
        if strict_test_idx is not None:
            save_dict["strict_outer_test_idx"] = np.asarray(strict_test_idx, dtype=np.int64)
            save_dict["strict_outer_fold"] = np.asarray(args.fold, dtype=np.int64)
            save_dict["strict_inner_fold"] = np.asarray(
                -1 if strict_inner_fold is None else strict_inner_fold, dtype=np.int64
            )
            save_dict["strict_outer_seed"] = np.asarray(args.strict_outer_seed, dtype=np.int64)
        if _preds_transformed is not None:
            save_dict['preds_transformed'] = _preds_transformed
            save_dict['targets_transformed'] = _targets_transformed
            save_dict['transform_kind'] = np.array(_y_transform_info[0], dtype=object)
            save_dict['transform_offset'] = np.array(_y_transform_info[1])
        try:
            if vvar:
                std_val = float(label_std) if not isinstance(label_std, float) else label_std
                mean_val = float(label_mean) if not isinstance(label_mean, float) else label_mean
                # Collect UQ fields from aux dicts
                for key in ['var_epi', 'var_ale']:
                    parts = [a[key] for a in uq_aux_list if key in a]
                    if parts:
                        save_dict[key] = torch.cat(parts).numpy() * std_val**2
                for key in ['head_preds', 'expert_preds']:
                    parts = [a[key] for a in uq_aux_list if key in a]
                    if parts:
                        save_dict[key] = (torch.cat(parts).numpy() * std_val + mean_val)
                for key in ['gating_weights']:
                    parts = [a[key] for a in uq_aux_list if key in a]
                    if parts:
                        save_dict[key] = torch.cat(parts).numpy()
                # UQ summary
                var_t = save_dict.get('var_epi', torch.cat(vvar).numpy() * std_val**2)
                if 'var_ale' in save_dict:
                    var_t = var_t + save_dict['var_ale']
                errors = np.abs(preds - targets)
                from scipy.stats import spearmanr
                rho, _ = spearmanr(var_t, errors)
                coverage = np.mean(errors < 1.96 * np.sqrt(np.maximum(var_t, 1e-10)))
                print(f"  UQ: Spearman(var,|err|)={rho:.3f}  95%CI coverage={coverage:.1%}")
        except Exception as e:
            print(f"  WARNING: UQ save failed ({e}), saving preds+targets only")
        np.savez(args.save_preds, **save_dict)
        print(f"  Saved predictions to {args.save_preds}")

    fb = feedback(preds, targets)
    peak_vram_mb = torch.cuda.max_memory_allocated() / 1024 / 1024
    t_end = time.time()

    gap_sota = (final_mae - task_info['sota']) / task_info['sota'] * 100
    gap_bl = (final_mae - task_info['baseline']) / task_info['baseline'] * 100

    print()
    print("---")
    print(f"task:             {task}")
    metric_name = "test_mae" if strict_test_idx is not None else "val_mae"
    print(f"{metric_name}:          {final_mae:.6f}")
    print(f"gap_sota_pct:     {gap_sota:+.1f}%")
    print(f"gap_baseline_pct: {gap_bl:+.1f}%")
    print(f"training_seconds: {t_end - t_train_start:.1f}")
    print(f"total_seconds:    {t_end - t_start:.1f}")
    print(f"peak_vram_mb:     {peak_vram_mb:.1f}")
    print(f"num_epochs:       {epoch}")
    print(f"num_params:       {num_params}")
    print(f"depth:            {DEPTH}")
    print(f"mae_low:          {fb['mae_low']:.4f}")
    print(f"mae_mid:          {fb['mae_mid']:.4f}")
    print(f"mae_high:         {fb['mae_high']:.4f}")
    print(f"lf_ratio:         {fb['lf_ratio']:.3f}")
    print(f"r2:               {fb['r2']:.4f}")
    for d in fb["diagnosis"]:
        print(f"  {d}")

if __name__ == "__main__":
    main()
