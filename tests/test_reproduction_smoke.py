import torch
from torch_geometric.data import Batch, Data

from densegnn_torch.models.densegnn_paper import DenseGNNAsu
from densegnn_torch.preprocessing.crystal_graph import add_edge_information, add_knn_bonds


def test_densegnn_asu_forward_on_synthetic_graph():
    data = Data(
        z=torch.tensor([14, 14], dtype=torch.long),
        pos=torch.tensor([[0.0, 0.0, 0.0], [1.8, 1.8, 1.8]], dtype=torch.float32),
        edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
        edge_attr=torch.tensor([[3.1], [3.1]], dtype=torch.float32),
        site_feat=torch.zeros(2, 24, dtype=torch.float32),
        num_nodes=2,
    )
    batch = Batch.from_data_list([data])
    model = DenseGNNAsu(
        hidden_dim=16,
        depth=1,
        site_feat_dim=24,
        use_ridge_area=False,
        graph_pool="max",
        readout="source",
        atom_props={
            "mass": True,
            "radius": True,
            "en": True,
            "ie": True,
            "ox": True,
            "mp": True,
            "density": True,
        },
    )
    out = model(batch)
    assert out.shape == torch.Size([1])
    assert torch.isfinite(out).all()


def test_minimal_knn_unit_cell_builder():
    from networkx import MultiDiGraph

    graph = MultiDiGraph()
    graph.add_node(0, atomic_number=14, frac_coords=[0.0, 0.0, 0.0], coords=[0.0, 0.0, 0.0])
    graph.add_node(1, atomic_number=14, frac_coords=[0.5, 0.5, 0.5], coords=[2.0, 2.0, 2.0])
    graph.lattice_matrix = torch.eye(3).numpy() * 4.0

    graph = add_knn_bonds(graph, k=1, tolerance=1e-9, inplace=True)
    graph = add_edge_information(graph, inplace=True)
    assert graph.number_of_edges() >= 2
    first_edge = next(iter(graph.edges(data=True)))[2]
    assert "distance" in first_edge
    assert "offset" in first_edge


def test_agni24_ops61_featurizer_initializes():
    from densegnn_torch.preprocessing.site_features import _featurizer

    featurizer, dim = _featurizer("agni24_ops61")
    assert featurizer is not None
    assert dim == 85
