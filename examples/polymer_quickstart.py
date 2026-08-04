"""Build a PSMILES periodic graph and run one DenseGNN forward pass."""
from __future__ import annotations

import argparse

import torch
from torch_geometric.data import Batch

from densegnn_torch.data.polymer import polymer_smiles_to_data
from densegnn_torch.models.polymer import DenseGNNPolymer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smiles", default="[*]CCO[*]")
    parser.add_argument("--repeat-count", type=int, default=3)
    parser.add_argument(
        "--representation", choices=("periodic", "oligomer", "capped"), default="periodic"
    )
    parser.add_argument("--geometry", choices=("topological", "2d", "3d"), default="topological")
    parser.add_argument("--cap-atom", default="H")
    args = parser.parse_args()

    graph = polymer_smiles_to_data(
        args.smiles,
        repeat_count=args.repeat_count,
        representation=args.representation,
        geometry=args.geometry,
        cap_atom=args.cap_atom,
    )
    batch = Batch.from_data_list([graph])
    model = DenseGNNPolymer(hidden_dim=32, depth=2).eval()
    with torch.no_grad():
        prediction = model(batch)

    print(f"PSMILES: {args.smiles}")
    print(f"representation: {args.representation}, geometry: {args.geometry}")
    print(f"atoms: {graph.num_nodes}, directed edges: {graph.num_edges}")
    print(f"periodic directed edges: {int(graph.periodic_edge_mask.sum())}")
    print(f"DenseGNN output shape: {tuple(prediction.shape)}")


if __name__ == "__main__":
    main()
