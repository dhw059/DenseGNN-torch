"""DenseGNN — faithful PyTorch reproduction of Du et al. npj CompMater 2024.

Two source paths matching the paper's matbench configurations:

  1. DenseGNN `make_model` path (`densegnn_make_model_source`) — phonons/perovskites
     - Uses GINELITE conv (no node identity preserved, no graph state)
     - Output: PoolingGlobalEdges → MLP[128, 64, 1]

  2. DenseGNNAsu (`densegnn_asu`) — for ASU `make_model_asu` configs
     - Uses 3-level GraphNetwork (node + edge + global)
     - hidden=128, dataset-specific depth from the released hyper files
     - Output: attention-weighted readout MLPs + global MLP

Inputs (both):
  - z (atomic_number)
  - edge_index
  - edge_attr (E, 2): [distance, voronoi_ridge_area]
  - site_feat (optional AGNIFinger/site descriptor; the released matbench script
    accidentally names this CrystalNNFinger and does not feed it into make_model_asu)

Edge embedding:
  - distance → 32-d Gauss [0, 8 Å]
  - ridge_area → 32-d Gauss [0, 32 Å²]
  - concat → 64-d → MLP → 128-d

Atom embedding:
  - 128-d learned + selected PT scalars + optional ox state/site_feat -> MLP -> 128-d
"""
from __future__ import annotations
from importlib import resources

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import scatter

from densegnn_torch.models.dense_gnn_strict import get_periodic_props
from densegnn_torch.models.evidential import EvidentialHead

SOURCE_PERIODIC_TABLE_CSV = resources.files("densegnn_torch.resources").joinpath("periodic_table.csv")


def _source_periodic_props():
    """Mirror DenseGNN's kgcnn.crystal.periodic_table.PeriodicTable defaults."""
    import pandas as pd

    data = pd.read_csv(SOURCE_PERIODIC_TABLE_CSV)
    fill_values = {
        "AtomicRadius": 209.46,
        "Electronegativity": 1.18,
        "IonizationEnergy": 8.0,
        "MeltingPoint": 1287.0,
        "Density": 7.69,
        "Mendeleev": 23.0,
        "MolarVolume": 17.83,
        "VanDerWaalsRadius": 2.17,
        "VelocitySound": 3552.0,
        "ThermalConductivity": 23.0,
        "ElectricalResistivity": 0.0,
        "RigidityModulus": 47.0,
    }
    for col, val in fill_values.items():
        data[col] = data[col].fillna(val)
    for col in [
        "AtomicMass",
        "AtomicRadius",
        "Electronegativity",
        "IonizationEnergy",
        "MeltingPoint",
        "Density",
    ]:
        data[col] = (data[col] - data[col].mean()) / data[col].std()

    # KG-CNN PeriodicTable getters return lists ordered by z - 1, and
    # AtomEmbedding gathers all periodic properties with idxs = atomic_number - 1.
    props = {
        "mass": torch.zeros(119),
        "radius": torch.zeros(119),
        "en": torch.zeros(119),
        "ie": torch.zeros(119),
        "mp": torch.zeros(119),
        "dens": torch.zeros(119),
        "ox": torch.zeros(119, 14),
    }
    for _, row in data.iterrows():
        z = int(row["AtomicNumber"])
        idx = z - 1
        props["mass"][idx] = float(row["AtomicMass"])
        props["radius"][idx] = float(row["AtomicRadius"])
        props["en"][idx] = float(row["Electronegativity"])
        props["ie"][idx] = float(row["IonizationEnergy"])
        props["mp"][idx] = float(row["MeltingPoint"])
        props["dens"][idx] = float(row["Density"])
        ox = row["OxidationStates"]
        if not isinstance(ox, float):
            for item in str(ox).split(","):
                item = item.strip()
                if item:
                    props["ox"][idx, int(item) - 7] = 1.0
    return props


_SOURCE_PROPS_CACHE = None


def get_source_periodic_props():
    global _SOURCE_PROPS_CACHE
    if _SOURCE_PROPS_CACHE is None:
        _SOURCE_PROPS_CACHE = _source_periodic_props()
    return _SOURCE_PROPS_CACHE


def _init_keras_dense(module, init_uniform=False):
    for m in module.modules():
        if isinstance(m, nn.Linear):
            if init_uniform:
                nn.init.uniform_(m.weight, -0.05, 0.05)
            else:
                nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------

def _swish_mlp(sizes, activate_last=True):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if activate_last or i < len(sizes) - 2:
            layers.append(nn.SiLU())
    return nn.Sequential(*layers)


DEFAULT_ATOM_PROPS = {
    "mass": True,
    "radius": True,
    "en": True,
    "ie": True,
    "ox": True,
    "mp": True,
    "density": True,
}


class PaperAtomEmbed(nn.Module):
    """Paper atom embedding: 128-d learned + PT scalars + ox state + site_feat -> MLP -> 128.

    Args:
        site_feat_slice: optional (start, end) tuple to slice site_feat (e.g. (18, 50) for AGNI32 only)
        init_uniform: if True, use RandomUniform(-0.05, 0.05) for ALL Linear layers (paper init)
    """
    def __init__(self, hidden_dim=128, site_feat_dim=50, embed_dim=128,
                 site_feat_slice=None, init_uniform=False, use_site_feat=True,
                 source_props=True, input_activation=False,
                 use_mp_density=True, atom_props=None):
        super().__init__()
        self.use_site_feat = use_site_feat
        self.site_feat_slice = site_feat_slice
        self.input_activation = input_activation
        if atom_props is None:
            atom_props = dict(DEFAULT_ATOM_PROPS)
            if not use_mp_density:
                atom_props["mp"] = False
                atom_props["density"] = False
        self.atom_props = dict(atom_props)
        if site_feat_slice is not None:
            site_feat_dim = site_feat_slice[1] - site_feat_slice[0]
        self.embed = nn.Embedding(119, embed_dim)
        nn.init.uniform_(self.embed.weight, -0.05, 0.05)
        props = get_source_periodic_props() if source_props else get_periodic_props()
        for k, v in props.items():
            self.register_buffer(f'pt_{k}', v.float())
        n_scalar_props = sum(
            1 for key in ("mass", "radius", "en", "ie", "mp", "density")
            if self.atom_props.get(key, False)
        )
        ox_dim = self.pt_ox.shape[1] if self.atom_props.get("ox", False) else 0
        in_dim = embed_dim + n_scalar_props + ox_dim + (site_feat_dim if use_site_feat else 0)
        layers = [nn.Linear(in_dim, hidden_dim)]
        if input_activation:
            layers.append(nn.SiLU())
        self.proj = nn.Sequential(*layers)
        _init_keras_dense(self.proj, init_uniform=init_uniform)

    def forward(self, z, site_feat):
        # KG-CNN AtomEmbedding shifts atomic_number to zero-based indices.
        idx = (z.long() - 1).clamp(0, 118)
        feats = [
            self.embed(idx),
        ]
        if self.use_site_feat:
            if self.site_feat_slice is not None:
                site_feat = site_feat[:, self.site_feat_slice[0]:self.site_feat_slice[1]]
            feats.append(site_feat)
        if self.atom_props.get("mass", False):
            feats.append(self.pt_mass[idx].unsqueeze(-1))
        if self.atom_props.get("radius", False):
            feats.append(self.pt_radius[idx].unsqueeze(-1))
        if self.atom_props.get("en", False):
            feats.append(self.pt_en[idx].unsqueeze(-1))
        if self.atom_props.get("ie", False):
            feats.append(self.pt_ie[idx].unsqueeze(-1))
        if self.atom_props.get("ox", False):
            feats.append(self.pt_ox[idx])
        if self.atom_props.get("mp", False):
            feats.append(self.pt_mp[idx].unsqueeze(-1))
        if self.atom_props.get("density", False):
            feats.append(self.pt_dens[idx].unsqueeze(-1))
        return self.proj(torch.cat(feats, dim=-1))


class GaussExpand(nn.Module):
    """KG-CNN GaussBasisExpansion.from_bounds."""
    def __init__(self, bins, max_x, sigma_factor=1.0):
        super().__init__()
        offsets = torch.linspace(0.0, max_x, bins + 1)[1:]
        sigma = ((max_x / bins) * sigma_factor) ** 0.5
        self.register_buffer('offsets', offsets)
        self.register_buffer('sigma_inv2', torch.tensor(1.0 / (2.0 * sigma * sigma)))

    def forward(self, x):
        # x: (E,) or (E,1)
        if x.dim() == 2:
            x = x.squeeze(-1)
        return torch.exp(-((x.unsqueeze(-1) - self.offsets) ** 2) * self.sigma_inv2)


class PaperEdgeEmbed(nn.Module):
    """Edge embedding: distance + ridge_area -> 32+32=64-d -> MLP -> hidden_dim."""
    def __init__(self, hidden_dim=128, bins_d=32, max_d=8.0,
                 bins_a=32, max_a=32.0, use_ridge_area=True,
                 init_uniform=False, input_activation=False):
        super().__init__()
        self.use_ridge_area = use_ridge_area
        self.gauss_d = GaussExpand(bins_d, max_d)
        in_dim = bins_d
        if use_ridge_area:
            self.gauss_a = GaussExpand(bins_a, max_a)
            in_dim += bins_a
        layers = [nn.Linear(in_dim, hidden_dim)]
        if input_activation:
            layers.append(nn.SiLU())
        self.proj = nn.Sequential(*layers)
        _init_keras_dense(self.proj, init_uniform=init_uniform)

    def forward(self, edge_attr):
        # edge_attr: (E, 2) = [distance, ridge_area] OR (E, 1) = [distance only]
        if edge_attr.dim() == 1:
            edge_attr = edge_attr.unsqueeze(-1)
        d = edge_attr[:, 0]
        emb = [self.gauss_d(d)]
        if self.use_ridge_area:
            if edge_attr.shape[1] >= 2:
                a = edge_attr[:, 1]
            else:
                a = torch.zeros_like(d)
            emb.append(self.gauss_a(a))
        return self.proj(torch.cat(emb, dim=-1))


# ---------------------------------------------------------------------------
# GINELITE conv (paper)
# ---------------------------------------------------------------------------

class GINELite(nn.Module):
    """GINELITE per paper _gin_conv.py:
       ed = MLP(cat[node[target], node[source], edge])  # 3F -> F
       node = scatter(ed, target, reduce=pool)          # 'max' for paper
       returns (new_node, new_edge); NO node identity preserved!
    """
    def __init__(self, hidden_dim=128, pool='max', edge_mlp_layers=1):
        super().__init__()
        self.edge_mlp = _swish_mlp([3 * hidden_dim] + [hidden_dim] * edge_mlp_layers)
        self.pool = pool

    def forward(self, n, e, edge_index):
        # KG-CNN edge tuple is (i, j): i=receiving/target, j=sending/source.
        target, source = edge_index[0], edge_index[1]
        n_target = n[target]
        n_source = n[source]
        e_in = torch.cat([n_target, n_source, e], dim=-1)
        e_new = self.edge_mlp(e_in)
        n_new = scatter(e_new, target, dim=0, dim_size=n.size(0), reduce=self.pool)
        return n_new, e_new


# ---------------------------------------------------------------------------
# DenseGNNLite — paper's `make_model` source path
# ---------------------------------------------------------------------------

class DenseGNNLite(nn.Module):
    """Paper config used for matbench_phonons:
        depth=3, hidden=128, GINELITE with pool='max',
        Output: PoolingGlobalEdges(max) → MLP[128, 64, 1]
        Uses VoronoiUnitCell + voronoi_ridge_area edge feature.
    """
    def __init__(
        self,
        hidden_dim: int = 128,
        depth: int = 3,
        site_feat_dim: int = 50,
        bins_d: int = 32, max_d: float = 8.0,
        bins_a: int = 25, max_a: float = 32.0,
        use_ridge_area: bool = True,
        pool: str = 'max',                # GINELITE edges→nodes
        graph_pool: str = 'max',           # output edge→graph
        head_type: str = 'l1',
        site_feat_slice=None,             # (start, end) to slice site_feat
        init_uniform: bool = False,        # RandomUniform init like paper
        use_site_feat: bool = True,
        edge_mlp_layers: int = 1,
        use_mp_density: bool = True,
        atom_props=None,
    ):
        super().__init__()
        self.depth = depth
        self.head_type = head_type
        self.graph_pool = graph_pool

        self.atom_embed = PaperAtomEmbed(hidden_dim, site_feat_dim, embed_dim=128,
                                          site_feat_slice=site_feat_slice,
                                          init_uniform=init_uniform,
                                          use_site_feat=use_site_feat,
                                          use_mp_density=use_mp_density,
                                          atom_props=atom_props)
        self.edge_embed = PaperEdgeEmbed(hidden_dim, bins_d, max_d,
                                          bins_a, max_a, use_ridge_area)
        self.gins = nn.ModuleList([
            GINELite(hidden_dim, pool=pool, edge_mlp_layers=edge_mlp_layers)
            for _ in range(depth)
        ])
        # Dense connectivity: GraphMLP transitions for layers 1..depth-1
        self.node_trans = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden_dim * (i + 1), hidden_dim), nn.SiLU())
            for i in range(1, depth)
        ])
        self.edge_trans = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden_dim * (i + 1), hidden_dim), nn.SiLU())
            for i in range(1, depth)
        ])

        # Output: MLP[128, 64, 1] (paper)
        if head_type == 'l1':
            self.head = nn.Sequential(
                nn.Linear(hidden_dim, 128), nn.SiLU(),
                nn.Linear(128, 64), nn.SiLU(),
                nn.Linear(64, 1, bias=False),
            )
        elif head_type == 'evi':
            self.head = nn.Sequential(
                nn.Linear(hidden_dim, 128), nn.SiLU(),
                nn.Linear(128, 64), nn.SiLU(),
            )
            self.evi_head = EvidentialHead(64, hidden=32)
        else:
            raise ValueError(f'unknown head_type={head_type}')
        _init_keras_dense(self, init_uniform=init_uniform)

    def forward(self, data):
        z = data.z
        site_feat = data.site_feat
        edge_index = data.edge_index
        edge_attr = data.edge_attr
        batch = data.batch
        n_graphs = int(batch.max().item()) + 1
        batch_e = batch[edge_index[0]]

        n0 = self.atom_embed(z, site_feat)
        e0 = self.edge_embed(edge_attr)

        list_n, list_e = [n0], [e0]
        n, e = n0, e0
        for i, conv in enumerate(self.gins):
            if i > 0:
                n = self.node_trans[i - 1](torch.cat(list_n, dim=-1))
                e = self.edge_trans[i - 1](torch.cat(list_e, dim=-1))
            n, e = conv(n, e, edge_index)
            list_n.append(n); list_e.append(e)

        # Output: edge max-pool → MLP
        e_pool = scatter(e, batch_e, dim=0, dim_size=n_graphs, reduce=self.graph_pool)
        if self.head_type == 'l1':
            return self.head(e_pool).squeeze(-1)
        else:
            h = self.head(e_pool)
            gamma, nu, alpha, beta = self.evi_head(h)
            var_ale = beta / (alpha - 1.0).clamp(min=1e-3)
            var_epi = beta / (nu.clamp(min=1e-6) * (alpha - 1.0).clamp(min=1e-3))
            aux = {
                'gamma': gamma, 'nu': nu, 'alpha': alpha, 'beta': beta,
                'var_ale': var_ale, 'var_epi': var_epi,
            }
            return gamma.squeeze(-1), (var_epi + var_ale).squeeze(-1), aux


class DenseGNNAsuConv(nn.Module):
    """ASU DenseGNN block: edge, node and graph states are updated jointly."""
    def __init__(self, hidden_dim=128, edge_pool='sum', graph_pool='mean'):
        super().__init__()
        self.edge_pool = edge_pool
        self.graph_pool = graph_pool
        self.edge_mlp = _swish_mlp([4 * hidden_dim, hidden_dim, hidden_dim, hidden_dim])
        self.node_mlp = _swish_mlp([3 * hidden_dim, hidden_dim])
        self.graph_mlp = _swish_mlp([3 * hidden_dim, hidden_dim])

    def forward(self, n, e, u, edge_index, batch, batch_e, n_graphs):
        # KG-CNN GatherNodesIngoing=edge_index[:,0], Outgoing=edge_index[:,1].
        target, source = edge_index[0], edge_index[1]
        e_msg = torch.cat([n[target], n[source], e, u[batch_e]], dim=-1)
        e_new = F.silu(self.edge_mlp(e_msg) + e)

        agg_e = scatter(e_new, target, dim=0, dim_size=n.size(0), reduce=self.edge_pool)
        n_msg = torch.cat([n, agg_e, u[batch]], dim=-1)
        n_new = F.silu(self.node_mlp(n_msg) + n)

        e_pool = scatter(e_new, batch_e, dim=0, dim_size=n_graphs, reduce=self.graph_pool)
        n_pool = scatter(n_new, batch, dim=0, dim_size=n_graphs, reduce=self.graph_pool)
        u_msg = torch.cat([e_pool, n_pool, u], dim=-1)
        u_new = F.silu(self.graph_mlp(u_msg) + u)
        return n_new, e_new, u_new


class AsuNodeGlobalReadout(nn.Module):
    """DenseGNN ASU paper output block.

    The released hyper config sets edge_mlp=None, node_mlp=None,
    global_mlp=[1], return_updated_globals=True, and
    update_global_input=[False, True, False]. Therefore the prediction is a
    graph-level linear map of the aggregated final node state, not a
    side concatenation of edge/node/global features.
    """
    def __init__(self, hidden_dim=128, head_type='l1'):
        super().__init__()
        self.head_type = head_type
        if head_type == 'l1':
            self.head = nn.Linear(hidden_dim, 1)
        elif head_type == 'evi':
            self.head = EvidentialHead(hidden_dim, hidden=hidden_dim // 2)
        else:
            raise ValueError(f'unknown head_type={head_type}')

    def forward(self, n, e, u, batch, batch_e, n_graphs):
        g = scatter(n, batch, dim=0, dim_size=n_graphs, reduce='mean')
        if self.head_type == 'l1':
            return self.head(g).squeeze(-1)
        gamma, nu, alpha, beta = self.head(g)
        var_ale = beta / (alpha - 1.0).clamp(min=1e-3)
        var_epi = beta / (nu.clamp(min=1e-6) * (alpha - 1.0).clamp(min=1e-3))
        aux = {
            'gamma': gamma, 'nu': nu, 'alpha': alpha, 'beta': beta,
            'var_ale': var_ale, 'var_epi': var_epi,
        }
        return gamma.squeeze(-1), (var_epi + var_ale).squeeze(-1), aux


class AsuSourceReadout(nn.Module):
    """Readout used by the released DenseGNN `run_matbench.py`.

    output_block_cfg has edge_mlp=None, node_mlp=None, global_mlp=[1],
    aggregate_edges_global=mean, aggregate_nodes=mean, and
    update_global_input=[True, True, True]. Therefore prediction is a linear
    map of [mean(final_edges), mean(final_nodes), final_global_state].
    """
    def __init__(self, hidden_dim=128, head_type='l1'):
        super().__init__()
        self.head_type = head_type
        if head_type == 'l1':
            self.head = nn.Linear(3 * hidden_dim, 1)
        elif head_type == 'evi':
            self.head = EvidentialHead(3 * hidden_dim, hidden=hidden_dim)
        else:
            raise ValueError(f'unknown head_type={head_type}')

    def forward(self, n, e, u, batch, batch_e, n_graphs):
        e_pool = scatter(e, batch_e, dim=0, dim_size=n_graphs, reduce='mean')
        n_pool = scatter(n, batch, dim=0, dim_size=n_graphs, reduce='mean')
        g = torch.cat([e_pool, n_pool, u], dim=-1)
        if self.head_type == 'l1':
            return self.head(g).squeeze(-1)
        gamma, nu, alpha, beta = self.head(g)
        var_ale = beta / (alpha - 1.0).clamp(min=1e-3)
        var_epi = beta / (nu.clamp(min=1e-6) * (alpha - 1.0).clamp(min=1e-3))
        aux = {
            'gamma': gamma, 'nu': nu, 'alpha': alpha, 'beta': beta,
            'var_ale': var_ale, 'var_epi': var_epi,
        }
        return gamma.squeeze(-1), (var_epi + var_ale).squeeze(-1), aux


class DenseGNNAsu(nn.Module):
    """PyTorch ASU variant matching the KG-CNN DenseGNN main crystal model."""
    def __init__(
        self,
        hidden_dim: int = 128,
        depth: int = 5,
        site_feat_dim: int = 50,
        bins_d: int = 32, max_d: float = 8.0,
        bins_a: int = 25, max_a: float = 32.0,
        use_ridge_area: bool = True,
        edge_pool: str = 'sum',
        graph_pool: str = 'mean',
        head_type: str = 'l1',
        site_feat_slice=None,
        init_uniform: bool = False,
        use_site_feat: bool = True,
        readout: str = 'source',
        use_mp_density: bool = True,
        atom_props=None,
    ):
        super().__init__()
        self.depth = depth
        self.head_type = head_type
        self.atom_embed = PaperAtomEmbed(
            hidden_dim, site_feat_dim, embed_dim=128,
            site_feat_slice=site_feat_slice,
            init_uniform=init_uniform,
            use_site_feat=use_site_feat,
            use_mp_density=use_mp_density,
            atom_props=atom_props,
        )
        self.edge_embed = PaperEdgeEmbed(
            hidden_dim, bins_d, max_d, bins_a, max_a, use_ridge_area
        )
        self.global_embed = nn.Sequential(nn.Linear(1, hidden_dim), nn.ReLU())
        self.convs = nn.ModuleList([
            DenseGNNAsuConv(hidden_dim, edge_pool=edge_pool, graph_pool=graph_pool)
            for _ in range(depth)
        ])
        self.node_trans = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden_dim * (i + 1), hidden_dim), nn.SiLU())
            for i in range(1, depth)
        ])
        self.edge_trans = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden_dim * (i + 1), hidden_dim), nn.SiLU())
            for i in range(1, depth)
        ])
        self.global_trans = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden_dim * (i + 1), hidden_dim), nn.SiLU())
            for i in range(1, depth)
        ])
        if readout == 'source':
            self.readout = AsuSourceReadout(hidden_dim, head_type=head_type)
        elif readout == 'node':
            self.readout = AsuNodeGlobalReadout(hidden_dim, head_type=head_type)
        else:
            raise ValueError(f'unknown asu readout={readout}')
        _init_keras_dense(self, init_uniform=init_uniform)

    def forward(self, data):
        z = data.z
        site_feat = data.site_feat
        edge_index = data.edge_index
        edge_attr = data.edge_attr
        batch = data.batch
        n_graphs = int(batch.max().item()) + 1
        batch_e = batch[edge_index[0]]

        n0 = self.atom_embed(z, site_feat)
        e0 = self.edge_embed(edge_attr)
        charge = torch.zeros(n_graphs, 1, device=z.device)
        u0 = self.global_embed(charge)

        list_n, list_e, list_u = [n0], [e0], [u0]
        n, e, u = n0, e0, u0
        for i, conv in enumerate(self.convs):
            if i > 0:
                n = self.node_trans[i - 1](torch.cat(list_n, dim=-1))
                e = self.edge_trans[i - 1](torch.cat(list_e, dim=-1))
                u = self.global_trans[i - 1](torch.cat(list_u, dim=-1))
            n, e, u = conv(n, e, u, edge_index, batch, batch_e, n_graphs)
            list_n.append(n); list_e.append(e); list_u.append(u)

        return self.readout(n, e, u, batch, batch_e, n_graphs)
