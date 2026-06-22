"""DenseGNN strict port — faithful PyTorch port of Du et al. npj Comp Mater 2024.

Architecture (from the released DenseGNN reference implementation):
  Input: atomic_number, edge_index, edge_distance, site_feat (≥AGNIFinger 24d), charge (global)
  AtomEmbed: 64-d learned embedding + atomic_mass + atomic_radius + EN + IE + oxidation_states(9d)
             + melting_point + density + site_feat → MLP → 128-d
  EdgeEmbed: distance → 32-Gaussian basis [0..8Å] → MLP → 128-d
  GlobalEmbed: charge (scalar, default 0) → 128-d

  Depth=5 message passing, with DENSE three-level concatenation:
    layer i:
      n_i_in = GraphMLP(concat(n_0..n_{i-1}))   # if i>0
      e_i_in = GraphMLP(concat(e_0..e_{i-1}))
      u_i_in = GraphMLP(concat(u_0..u_{i-1}))
      n_i, e_i, u_i = DenseGNNConv(n_in, e_in, u_in, edge_index)

  DenseGNNConv: synchronous 3-level Hierarchical Residual update
    edge: gather sender + receiver + edge + global → MLP[128,128,128] → residual + swish
    node: scatter_sum(edges) + node + global → MLP[128] → residual + swish
    graph: scatter(edges, max) + scatter(nodes, max) + global → MLP[128] → residual + swish

  Output: aggregate edges (sum→graph), aggregate nodes (mean→graph), global → concat → linear[1]

Heads:
  l1: scalar prediction
  evi: NIG (γ, ν, α, β) for evidential UQ
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import scatter

from densegnn_torch.models.evidential import EvidentialHead, nig_nll_loss, nig_reg


# Element properties (Z=1..118), padded to 119 indices (0 = unused).
# Source: kgcnn.crystal.periodic_table.periodic_table; clipped to floats.
# Will be loaded lazily from a small constants block to keep file self-contained.

def _periodic_table_props():
    """Return dict of {prop: torch.Tensor[119]} for atomic_mass, radius, EN, IE,
    oxidation_states (9d), melting_point, density."""
    # We mirror DenseGNN's PeriodicTable lookups. Values from pymatgen / Mendeleev.
    # For brevity, we reuse BondCharacterVector buffers (mass, en) and add others.
    # Other properties we approximate using pymatgen's Element table at module load.
    from pymatgen.core import Element
    props = {
        'mass': torch.zeros(119),
        'radius': torch.zeros(119),
        'en': torch.zeros(119),
        'ie': torch.zeros(119),
        'mp': torch.zeros(119),
        'dens': torch.zeros(119),
    }
    # 9-d oxidation state one-hot: -4,-3,-2,-1,0,+1,+2,+3,+4
    ox_table = torch.zeros(119, 9)
    ox_states = list(range(-4, 5))  # [-4,-3,-2,-1,0,1,2,3,4]
    for z in range(1, 119):
        try:
            el = Element.from_Z(z)
        except Exception:
            continue
        props['mass'][z] = float(el.atomic_mass) if el.atomic_mass else 0.0
        props['radius'][z] = float(el.atomic_radius) if el.atomic_radius else 0.0
        props['en'][z] = float(el.X) if el.X else 0.0
        if el.ionization_energies:
            props['ie'][z] = float(el.ionization_energies[0])
        if el.melting_point:
            props['mp'][z] = float(el.melting_point)
        try:
            d = el.density_of_solid
            if d is not None:
                props['dens'][z] = float(d)
        except Exception:
            pass
        # Oxidation states one-hot
        try:
            for s in el.oxidation_states or []:
                if s in ox_states:
                    ox_table[z, ox_states.index(s)] = 1.0
        except Exception:
            pass
    # Standardize per-channel (zero mean, unit std over Z=1..118), so MLP doesn't see huge scales.
    for k, v in props.items():
        v = torch.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
        m, s = v[1:].mean(), v[1:].std().clamp(min=1e-6)
        props[k] = (v - m) / s
        props[k][0] = 0.0  # padding
    props['ox'] = ox_table  # already binary {0,1}, no normalization
    return props


_PROPS_CACHE = None
def get_periodic_props():
    global _PROPS_CACHE
    if _PROPS_CACHE is None:
        _PROPS_CACHE = _periodic_table_props()
    return _PROPS_CACHE


# ---------------------------------------------------------------------------
# Embedding modules
# ---------------------------------------------------------------------------

class DenseGNNAtomEmbed(nn.Module):
    """Atomic embedding with PT properties + site_feat.

    Output: (N, hidden_dim)
    """
    def __init__(self, hidden_dim=128, site_feat_dim=50, embed_dim=64):
        super().__init__()
        self.embed = nn.Embedding(119, embed_dim)
        nn.init.uniform_(self.embed.weight, -0.05, 0.05)
        props = get_periodic_props()
        for k, v in props.items():
            self.register_buffer(f'pt_{k}', v.float())
        # 6 scalar PT props + 9-d ox + site_feat + 64 embed = 6+9+site_feat+64
        in_dim = embed_dim + 6 + 9 + site_feat_dim
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
        )

    def forward(self, z, site_feat):
        idx = z.long().clamp(0, 118)
        emb = self.embed(idx)                       # (N, embed_dim)
        feats = [
            emb,
            self.pt_mass[idx].unsqueeze(-1),
            self.pt_radius[idx].unsqueeze(-1),
            self.pt_en[idx].unsqueeze(-1),
            self.pt_ie[idx].unsqueeze(-1),
            self.pt_mp[idx].unsqueeze(-1),
            self.pt_dens[idx].unsqueeze(-1),
            self.pt_ox[idx],                        # (N, 9)
            site_feat,                              # (N, site_feat_dim)
        ]
        return self.proj(torch.cat(feats, dim=-1))


class GaussBasis(nn.Module):
    """Distance → 32 Gaussians over [0, max_d]. Deterministic (no learned params)."""
    def __init__(self, bins=32, max_d=8.0):
        super().__init__()
        offsets = torch.linspace(0.0, max_d, bins)
        sigma = (max_d / bins)
        self.register_buffer('offsets', offsets)
        self.register_buffer('sigma_inv2', torch.tensor(1.0 / (2.0 * sigma * sigma)))

    def forward(self, d):
        # d: (E,) or (E,1)
        if d.dim() == 2:
            d = d.squeeze(-1)
        return torch.exp(-((d.unsqueeze(-1) - self.offsets) ** 2) * self.sigma_inv2)


class DenseGNNEdgeEmbed(nn.Module):
    """distance → 32-Gauss → 128 MLP."""
    def __init__(self, hidden_dim=128, bins=32, max_d=8.0):
        super().__init__()
        self.gauss = GaussBasis(bins, max_d)
        self.proj = nn.Sequential(
            nn.Linear(bins, hidden_dim),
            nn.SiLU(),
        )

    def forward(self, dist):
        return self.proj(self.gauss(dist))


# ---------------------------------------------------------------------------
# DenseGNNConv — single message-passing block (3-level HRN)
# ---------------------------------------------------------------------------

class GraphMLP(nn.Module):
    """N-layer MLP with swish activation."""
    def __init__(self, in_dim, hidden_dims):
        super().__init__()
        layers = []
        d = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(d, h))
            layers.append(nn.SiLU())
            d = h
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class DenseGNNConv(nn.Module):
    """One DenseGNN message-passing layer (synchronous 3-level update with residual).

    From _dense_gnn_conv.py:
      Edge: concat[in, out, edge, global] → 3-MLP → +edge → swish
      Node: scatter_sum(edges) → concat[node, agg, global] → 1-MLP → +node → swish
      Graph: pool(edges,max) + pool(nodes,max) + global → 1-MLP → +global → swish

    Args:
      hidden_dim: feature dim (128 by default)
      edge_pool: how to aggregate edges→nodes ('sum' or 'mean'); DenseGNN uses 'sum'
      graph_pool: how to aggregate nodes/edges→graph state ('max' or 'mean'); DenseGNN uses 'max'
    """
    def __init__(self, hidden_dim=128, edge_pool='sum', graph_pool='max'):
        super().__init__()
        self.edge_mlp = GraphMLP(4 * hidden_dim, [hidden_dim, hidden_dim, hidden_dim])
        self.node_mlp = GraphMLP(3 * hidden_dim, [hidden_dim])
        self.graph_mlp = GraphMLP(3 * hidden_dim, [hidden_dim])
        self.edge_pool = edge_pool
        self.graph_pool = graph_pool

    def forward(self, n, e, u, edge_index, batch, batch_e, n_graphs):
        """Inputs:
          n: (N, F) node features
          e: (E, F) edge features
          u: (B, F) global features (per-graph)
          edge_index: (2, E)
          batch: (N,) graph index per node
          batch_e: (E,) graph index per edge
          n_graphs: int
        """
        src, dst = edge_index[0], edge_index[1]
        # ===== Edge update =====
        n_src = n[src]                              # (E, F)
        n_dst = n[dst]
        u_e = u[batch_e]                            # (E, F)
        e_in = torch.cat([n_src, n_dst, e, u_e], dim=-1)
        e_out = self.edge_mlp(e_in)
        e_new = F.silu(e_out + e)                   # residual + swish

        # ===== Node update =====
        agg_e = scatter(e_new, dst, dim=0, dim_size=n.size(0), reduce=self.edge_pool)
        u_n = u[batch]                              # (N, F)
        n_in = torch.cat([n, agg_e, u_n], dim=-1)
        n_out = self.node_mlp(n_in)
        n_new = F.silu(n_out + n)

        # ===== Graph update =====
        es = scatter(e_new, batch_e, dim=0, dim_size=n_graphs, reduce=self.graph_pool)
        vs = scatter(n_new, batch, dim=0, dim_size=n_graphs, reduce=self.graph_pool)
        u_in = torch.cat([es, vs, u], dim=-1)
        u_out = self.graph_mlp(u_in)
        u_new = F.silu(u_out + u)

        return n_new, e_new, u_new


# ---------------------------------------------------------------------------
# Output block — pool edges + nodes + global, then MLP
# ---------------------------------------------------------------------------

class DenseGNNOutput(nn.Module):
    """Output block: aggregate(edges) + aggregate(nodes) + global → linear[1].

    Args:
      readout_pool: 'mean', 'max', 'sum', or 'mean_max' (concat both)
        Author note (DenseGNN paper, Du et al. 2024 author): switching aggregation
        to MAX in the output block produced better results. The 'mean_max' option
        concatenates both, similar to TripleReadout (mean + max gives richer signal).
    """
    def __init__(self, hidden_dim=128, head_type='l1', readout_pool='mean'):
        super().__init__()
        self.head_type = head_type
        self.readout_pool = readout_pool
        if readout_pool == 'mean_max':
            in_dim = 5 * hidden_dim    # node(mean+max) + edge(mean+max) + global
        else:
            in_dim = 3 * hidden_dim
        if head_type == 'l1':
            self.head = nn.Linear(in_dim, 1)
        elif head_type == 'evi':
            self.head = EvidentialHead(in_dim, hidden=hidden_dim // 2)
        else:
            raise ValueError(f'unknown head_type={head_type}')

    def forward(self, n, e, u, batch, batch_e, n_graphs):
        if self.readout_pool == 'mean_max':
            n_mean = scatter(n, batch, dim=0, dim_size=n_graphs, reduce='mean')
            n_max = scatter(n, batch, dim=0, dim_size=n_graphs, reduce='max')
            e_mean = scatter(e, batch_e, dim=0, dim_size=n_graphs, reduce='mean')
            e_max = scatter(e, batch_e, dim=0, dim_size=n_graphs, reduce='max')
            g = torch.cat([n_mean, n_max, e_mean, e_max, u], dim=-1)
        else:
            es = scatter(e, batch_e, dim=0, dim_size=n_graphs, reduce=self.readout_pool)
            vs = scatter(n, batch, dim=0, dim_size=n_graphs, reduce=self.readout_pool)
            g = torch.cat([es, vs, u], dim=-1)
        if self.head_type == 'l1':
            return self.head(g).squeeze(-1)
        else:
            gamma, nu, alpha, beta = self.head(g)
            return gamma.squeeze(-1), nu.squeeze(-1), alpha.squeeze(-1), beta.squeeze(-1)


# ---------------------------------------------------------------------------
# Full DenseGNN-strict model
# ---------------------------------------------------------------------------

class DenseGNNStrict(nn.Module):
    """Faithful PyTorch port of DenseGNN (Du et al. 2024).

    Args:
      hidden_dim: 128 (paper default)
      depth: 5 (paper default)
      site_feat_dim: 50 (our existing site_feat; DenseGNN uses 24d AGNIFinger)
      head_type: 'l1' or 'evi'
      edge_pool: 'sum' (paper default for edges→nodes)
      graph_pool: 'max' (paper default for nodes/edges→graph state)
    """
    def __init__(
        self,
        hidden_dim: int = 128,
        depth: int = 5,
        site_feat_dim: int = 50,
        gauss_bins: int = 32,
        gauss_max: float = 8.0,
        head_type: str = 'l1',
        edge_pool: str = 'sum',
        graph_pool: str = 'max',
        readout_pool: str = 'mean',
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.depth = depth
        self.head_type = head_type

        self.atom_embed = DenseGNNAtomEmbed(hidden_dim, site_feat_dim)
        self.edge_embed = DenseGNNEdgeEmbed(hidden_dim, gauss_bins, gauss_max)
        self.global_embed = nn.Sequential(
            nn.Linear(1, hidden_dim), nn.SiLU(),
        )

        self.convs = nn.ModuleList([
            DenseGNNConv(hidden_dim, edge_pool, graph_pool) for _ in range(depth)
        ])
        # GraphMLP transitions for layers 1..depth-1: bring concatenated dim back to hidden_dim
        self.node_trans = nn.ModuleList([
            GraphMLP(hidden_dim * (i + 1), [hidden_dim]) for i in range(1, depth)
        ])
        self.edge_trans = nn.ModuleList([
            GraphMLP(hidden_dim * (i + 1), [hidden_dim]) for i in range(1, depth)
        ])
        self.global_trans = nn.ModuleList([
            GraphMLP(hidden_dim * (i + 1), [hidden_dim]) for i in range(1, depth)
        ])

        self.output = DenseGNNOutput(hidden_dim, head_type, readout_pool=readout_pool)

    def forward(self, data):
        z = data.z
        site_feat = data.site_feat
        edge_index = data.edge_index
        edge_dist = data.edge_attr
        if edge_dist.dim() == 2:
            edge_dist = edge_dist[:, 0]
        batch = data.batch
        n_graphs = int(batch.max().item()) + 1
        batch_e = batch[edge_index[0]]
        # Charge: zero by default (matbench data has no charge field)
        charge = torch.zeros(n_graphs, 1, device=z.device)

        n0 = self.atom_embed(z, site_feat)
        e0 = self.edge_embed(edge_dist)
        u0 = self.global_embed(charge)

        list_n, list_e, list_u = [n0], [e0], [u0]
        n, e, u = n0, e0, u0
        for i, conv in enumerate(self.convs):
            if i > 0:
                n_in = self.node_trans[i - 1](torch.cat(list_n, dim=-1))
                e_in = self.edge_trans[i - 1](torch.cat(list_e, dim=-1))
                u_in = self.global_trans[i - 1](torch.cat(list_u, dim=-1))
            else:
                n_in, e_in, u_in = n0, e0, u0
            n, e, u = conv(n_in, e_in, u_in, edge_index, batch, batch_e, n_graphs)
            list_n.append(n); list_e.append(e); list_u.append(u)

        if self.head_type == 'l1':
            pred = self.output(n, e, u, batch, batch_e, n_graphs)
            return pred  # (B,)
        else:
            gamma, nu, alpha, beta = self.output(n, e, u, batch, batch_e, n_graphs)
            # Variance estimates for UQ
            var_ale = beta / (alpha - 1.0).clamp(min=1e-3)
            var_epi = beta / (nu.clamp(min=1e-6) * (alpha - 1.0).clamp(min=1e-3))
            aux = {
                'gamma': gamma.unsqueeze(-1),
                'nu': nu.unsqueeze(-1),
                'alpha': alpha.unsqueeze(-1),
                'beta': beta.unsqueeze(-1),
                'var_ale': var_ale.unsqueeze(-1),
                'var_epi': var_epi.unsqueeze(-1),
            }
            return gamma, var_epi + var_ale, aux
