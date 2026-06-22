#!/usr/bin/env python3
"""Executable reproduction cases for DenseGNN-torch.

Examples:
  python tests/reproduce_densegnn_refpaper.py download --tasks jdft2d
  python tests/reproduce_densegnn_refpaper.py smoke --task jdft2d
  python tests/reproduce_densegnn_refpaper.py train-fold --task jdft2d --fold 0 --epochs 1
  python tests/reproduce_densegnn_refpaper.py full --gpus 0,1
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import torch
from torch_geometric.data import Batch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
os.environ.setdefault("PYTHONPATH", str(SRC_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from densegnn_torch.data.download import ensure_matbench_tasks
from densegnn_torch.data.matbench import load_matbench_dataframe, structure_to_data
from densegnn_torch.models.densegnn_paper import DenseGNNAsu
from densegnn_torch.preprocessing.crystal_graph import add_edge_information, add_knn_bonds
from densegnn_torch.preprocessing.densegnn_knn12 import _graph_to_data_fast, _source_empty_unit_graph_fast

TASKS = ("jdft2d", "phonons", "dielectric", "log_gvrh", "log_kvrh", "perovskites")


def parse_tasks(value: str) -> list[str]:
    tasks = [x.strip() for x in value.split(",") if x.strip()]
    unknown = sorted(set(tasks) - set(TASKS))
    if unknown:
        raise ValueError(f"unknown tasks: {unknown}; choices={TASKS}")
    return tasks


def case_download(args) -> None:
    paths = ensure_matbench_tasks(parse_tasks(args.tasks), data_dir=args.data_dir, overwrite=args.overwrite)
    for task, path in paths.items():
        print(f"{task}: {path}")


def case_smoke(args) -> None:
    os.environ["DENSEGNN_MATBENCH_SOURCE"] = "local"
    if args.data_dir:
        os.environ["DENSEGNN_DATA_DIR"] = str(Path(args.data_dir).resolve())
    ensure_matbench_tasks([args.task], data_dir=args.data_dir, overwrite=False)
    df, target_col = load_matbench_dataframe(args.task)
    row = df.iloc[0]

    graph = _source_empty_unit_graph_fast(row["structure"])
    graph = add_knn_bonds(graph, k=1, tolerance=1e-9, inplace=True)
    graph = add_edge_information(graph, inplace=True)
    data = _graph_to_data_fast(graph, row, target_col)
    data.site_feat = torch.zeros(data.num_nodes, 24, dtype=torch.float32)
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
    model.eval()
    with torch.no_grad():
        pred = model(batch)
    assert pred.shape == torch.Size([1])
    assert torch.isfinite(pred).all()
    pyg_data = structure_to_data(row["structure"], row[target_col])
    print(
        f"smoke_ok task={args.task} samples={len(df)} "
        f"nodes={data.num_nodes} edges={data.edge_index.shape[1]} "
        f"target={float(pyg_data.y.item()):.6g} pred={float(pred.item()):.6g}"
    )


def accepted_train_command(task: str, fold: int, epochs: int, output: Path) -> list[str]:
    common = [
        sys.executable,
        "-u",
        "-m",
        "densegnn_torch.train",
        "--task",
        task,
        "--fold",
        str(fold),
        "--node_dim",
        "128",
        "--lr",
        "0.001",
        "--scheduler",
        "exp_decay",
        "--adam_eps",
        "1e-7",
        "--no_time_limit",
        "--strict_matbench",
        "--strict_refit_only",
        "--strict_refit_strategy",
        "reference",
        "--max_epochs_override",
        str(epochs),
        "--save_preds",
        str(output),
    ]
    if task in {"jdft2d", "dielectric"}:
        return common + [
            "--arch",
            "densegnn_asu",
            "--depth",
            "5",
            "--batch_size",
            "64",
            "--densegnn_knn12",
            "--densegnn_site_kind",
            "agni24",
            "--densegnn_raw_site_feat",
            "--densegnn_atom_props",
            "mass,radius,en,ie,ox,mp,density",
            "--asu_graph_pool",
            "max",
            "--asu_readout",
            "source",
        ]
    if task == "phonons":
        return common + [
            "--arch",
            "densegnn_phonons_source",
            "--depth",
            "3",
            "--batch_size",
            "128",
            "--voronoi_paper",
            "--voronoi_min_ridge_area",
            "0.01",
            "--densegnn_site_kind",
            "agni24_ops61",
            "--densegnn_raw_site_feat",
            "--lite_pool",
            "max",
            "--lite_graph_pool",
            "max",
            "--lite_edge_mlp_layers",
            "1",
        ]
    if task in {"log_gvrh", "log_kvrh"}:
        graph_pool = "mean" if task == "log_gvrh" else "max"
        return common + [
            "--arch",
            "densegnn_asu",
            "--depth",
            "5",
            "--batch_size",
            "128",
            "--voronoi_paper",
            "--voronoi_min_ridge_area",
            "0.1",
            "--densegnn_site_kind",
            "agni24",
            "--densegnn_atom_props",
            "mass,radius,ie,ox,mp,density",
            "--asu_graph_pool",
            graph_pool,
            "--asu_readout",
            "source",
        ]
    if task == "perovskites":
        return common + [
            "--arch",
            "densegnn_asu",
            "--depth",
            "5",
            "--batch_size",
            "128",
            "--voronoi_paper",
            "--voronoi_min_ridge_area",
            "0.1",
            "--densegnn_no_site_feat",
            "--densegnn_atom_props",
            "mass,radius,ie,ox,mp,density",
            "--asu_graph_pool",
            "mean",
            "--asu_readout",
            "source",
        ]
    raise ValueError(f"unsupported task: {task}")


def case_train_fold(args) -> None:
    output_dir = Path(args.output_dir)
    output = output_dir / f"{args.task}_fold{args.fold}_epochs{args.epochs}.npz"
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{SRC_ROOT}{os.pathsep}{env.get('PYTHONPATH', '')}"
    env.setdefault("DENSEGNN_MATBENCH_SOURCE", "local")
    cmd = accepted_train_command(args.task, args.fold, args.epochs, output)
    print(" ".join(cmd))
    if args.dry_run:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(cmd, cwd=REPO_ROOT, env=env, check=True)
    if not output.exists():
        raise RuntimeError(f"expected prediction file was not written: {output}")
    print(f"train_fold_ok output={output}")


def case_full(args) -> None:
    script = REPO_ROOT / "scripts" / "run_all_refpaper_5folds.sh"
    cmd = ["bash", str(script), args.gpus]
    print(" ".join(cmd))
    if args.dry_run:
        return
    subprocess.run(cmd, cwd=REPO_ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="DenseGNN reproduction cases")
    sub = parser.add_subparsers(dest="case", required=True)

    p = sub.add_parser("download", help="Download public Matbench JSON datasets")
    p.add_argument("--tasks", default="jdft2d,phonons,dielectric,log_gvrh,log_kvrh,perovskites")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--overwrite", action="store_true", default=False)
    p.set_defaults(func=case_download)

    p = sub.add_parser("smoke", help="Download one task and run one-sample graph/model smoke test")
    p.add_argument("--task", default="jdft2d", choices=TASKS)
    p.add_argument("--data-dir", default=None)
    p.set_defaults(func=case_smoke)

    p = sub.add_parser("train-fold", help="Run one accepted-config fold; use --epochs 1 for pipeline testing")
    p.add_argument("--task", default="jdft2d", choices=TASKS)
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--output-dir", default=str(REPO_ROOT / "runs" / "reproduction_tests"))
    p.add_argument("--dry-run", action="store_true", default=False)
    p.set_defaults(func=case_train_fold)

    p = sub.add_parser("full", help="Run all accepted 5-fold reproduction scripts")
    p.add_argument("--gpus", default="0,1")
    p.add_argument("--dry-run", action="store_true", default=False)
    p.set_defaults(func=case_full)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
