import pytest
import torch

pytest.importorskip("rdkit")

from densegnn_torch.data.polymer import (  # noqa: E402
    PolymerCsvDataset,
    PolymerSmilesError,
    polymer_smiles_to_data,
)


def test_periodic_psmiles_builds_trimer_without_dummy_atoms():
    graph = polymer_smiles_to_data("[*]CCO[*]")

    assert graph.num_nodes == 9
    assert graph.num_edges == 18
    assert graph.z.tolist().count(0) == 0
    assert graph.site_feat.shape == (9, 50)
    assert graph.edge_attr.shape == (18, 2)
    assert graph.pos.shape == (9, 3)
    assert torch.all(graph.edge_attr[:, 0] == 1.0)
    assert int(graph.periodic_edge_mask.sum()) == 2
    assert int(graph.inter_unit_edge_mask.sum()) == 6
    unit_features = graph.site_feat.reshape(3, 3, 50)
    assert torch.equal(unit_features[0], unit_features[1])
    assert torch.equal(unit_features[1], unit_features[2])
    # The virtual closure must not make an acyclic polymer look like a ring.
    assert torch.all(graph.site_feat[:, 9] == 0)
    assert torch.all(graph.site_feat[:, 22:28] == 0)


def test_real_chemical_rings_remain_ring_features():
    graph = polymer_smiles_to_data("[*]c1ccc(cc1)[*]")

    assert torch.all(graph.site_feat[:, 9] == 1)
    assert torch.all(graph.site_feat[:, 25] == 1)  # six-membered ring slot


def test_mapped_endpoints_and_2d_geometry():
    graph = polymer_smiles_to_data("[*:2]CCO[*:1]", geometry="2d")

    assert graph.num_nodes == 9
    assert graph.pos.abs().sum() > 0
    assert torch.all(graph.edge_attr[:, 0] > 0)
    assert int(graph.periodic_edge_mask.sum()) == 2


def test_explicit_hydrogen_end_caps_are_supported():
    graph = polymer_smiles_to_data(
        "[*]CC[*]", repeat_count=1, representation="capped", cap_atom="H"
    )

    assert graph.num_nodes == 4
    assert graph.z.tolist().count(1) == 2
    assert int(graph.periodic_edge_mask.sum()) == 0
    assert graph.num_edges == 6


@pytest.mark.parametrize("psmiles", ["CC", "[*]CC", "[*]C([*])[*]"])
def test_invalid_attachment_count_has_actionable_error(psmiles):
    with pytest.raises(PolymerSmilesError, match="exactly two"):
        polymer_smiles_to_data(psmiles)


def test_one_repeat_periodic_closure_rejects_duplicate_bond():
    with pytest.raises(PolymerSmilesError, match="Increase repeat_count"):
        polymer_smiles_to_data("[*]CC[*]", repeat_count=1)


def test_only_one_mapped_endpoint_is_rejected():
    with pytest.raises(PolymerSmilesError, match="map both"):
        polymer_smiles_to_data("[*:1]CC[*]")


def test_3d_capped_graph_preserves_explicit_hydrogen_nodes():
    graph = polymer_smiles_to_data(
        "[*]CC[*]",
        repeat_count=1,
        representation="capped",
        cap_atom="H",
        geometry="3d",
    )

    assert graph.pos.shape == (4, 3)
    assert torch.isfinite(graph.pos).all()


def test_csv_dataset_and_densegnn_forward(tmp_path):
    csv_path = tmp_path / "polymers.csv"
    csv_path.write_text("smiles,target\n[*]CC[*],1.0\n[*]CO[*],2.0\n", encoding="utf-8")
    dataset = PolymerCsvDataset(csv_path, target_columns="target")

    assert len(dataset) == 2
    assert dataset[0].y.shape == (1,)

    from torch_geometric.data import Batch

    from densegnn_torch.models.polymer import DenseGNNPolymer

    batch = Batch.from_data_list([dataset[0], dataset[1]])
    model = DenseGNNPolymer(hidden_dim=16, depth=1)
    output = model(batch)
    assert output.shape == (2,)
    assert torch.isfinite(output).all()
