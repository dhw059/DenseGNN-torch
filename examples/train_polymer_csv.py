"""Minimal single-target training example for a polymer PSMILES CSV file."""
from __future__ import annotations

import argparse
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader

from densegnn_torch.data import PolymerCsvDataset
from densegnn_torch.models import DenseGNNPolymer


def evaluate(model, loader, target_mean, target_std, device):
    model.eval()
    errors = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            prediction = model(batch) * target_std + target_mean
            errors.append((prediction - batch.y.reshape(-1)).abs().cpu())
    return float(torch.cat(errors).mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path")
    parser.add_argument("--smiles-column", default="smiles")
    parser.add_argument("--target-column", default="target")
    parser.add_argument("--repeat-count", type=int, default=3)
    parser.add_argument(
        "--representation", choices=("periodic", "oligomer", "capped"), default="periodic"
    )
    parser.add_argument("--geometry", choices=("topological", "2d", "3d"), default="topological")
    parser.add_argument("--cap-atom", default="H")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dataset = PolymerCsvDataset(
        args.csv_path,
        smiles_column=args.smiles_column,
        target_columns=args.target_column,
        repeat_count=args.repeat_count,
        representation=args.representation,
        geometry=args.geometry,
        cap_atom=args.cap_atom,
    )
    if len(dataset) < 2:
        raise ValueError("Training requires at least two valid polymer rows.")

    generator = torch.Generator().manual_seed(args.seed)
    order = torch.randperm(len(dataset), generator=generator).tolist()
    validation_size = max(1, round(len(dataset) * args.val_fraction))
    validation_size = min(validation_size, len(dataset) - 1)
    validation_indices = order[:validation_size]
    training_indices = order[validation_size:]
    training_set = Subset(dataset, training_indices)
    validation_set = Subset(dataset, validation_indices)
    training_loader = DataLoader(training_set, batch_size=args.batch_size, shuffle=True)
    validation_loader = DataLoader(validation_set, batch_size=args.batch_size)

    training_targets = torch.tensor(
        [float(dataset[index].y.item()) for index in training_indices], dtype=torch.float32
    )
    target_mean = training_targets.mean()
    target_std = training_targets.std(unbiased=False).clamp(min=1e-8)
    device = torch.device(args.device)
    target_mean = target_mean.to(device)
    target_std = target_std.to(device)

    model = DenseGNNPolymer().to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch in training_loader:
            batch = batch.to(device)
            normalised_target = (batch.y.reshape(-1) - target_mean) / target_std
            optimiser.zero_grad()
            loss = F.mse_loss(model(batch), normalised_target)
            loss.backward()
            optimiser.step()
            losses.append(float(loss.detach()))
        validation_mae = evaluate(
            model, validation_loader, target_mean, target_std, device
        )
        print(
            f"epoch={epoch:03d} train_mse={np.mean(losses):.6f} "
            f"validation_mae={validation_mae:.6f}"
        )


if __name__ == "__main__":
    main()
