"""DenseGNN configuration for topology-only or 2D polymer graphs."""
from __future__ import annotations

from densegnn_torch.models.densegnn_paper import DenseGNNLite


class DenseGNNPolymer(DenseGNNLite):
    """DenseGNNLite configured for polymer bond distances and bond orders.

    The first edge channel is a topological/2D/3D bond distance and the second
    is bond order. Periodicity is represented by connectivity, so the periodic
    edge is embedded exactly like the corresponding chemical bond.
    """

    def __init__(self, **kwargs):
        defaults = {
            "bins_d": 16,
            "max_d": 4.0,
            "bins_a": 16,
            "max_a": 4.0,
            "use_ridge_area": True,
            "site_feat_dim": 50,
        }
        defaults.update(kwargs)
        super().__init__(**defaults)
