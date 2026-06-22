from importlib import resources


def test_core_imports():
    from densegnn_torch.data.periodic import range_neighbour_lattice
    from densegnn_torch.models.densegnn_paper import DenseGNNAsu, DenseGNNLite
    from densegnn_torch.preprocessing.densegnn_knn12 import build_densegnn_knn12_cache

    assert range_neighbour_lattice is not None
    assert DenseGNNAsu is not None
    assert DenseGNNLite is not None
    assert build_densegnn_knn12_cache is not None


def test_periodic_table_resource_exists():
    path = resources.files("densegnn_torch.resources").joinpath("periodic_table.csv")
    assert path.is_file()
