"""Public Matbench dataset download utilities.

This is the minimal dataset download layer needed by the DenseGNN
reproduction. It mirrors the public Matbench URLs used by kgcnn-torch, but keeps
the implementation inside this repository so users do not need a sibling
kgcnn-torch checkout.
"""
from __future__ import annotations

import argparse
import gzip
import json
import logging
import os
import shutil
import urllib.request
from pathlib import Path

import pandas as pd
from pymatgen.core import Structure

LOGGER = logging.getLogger(__name__)

MATBENCH_DATASETS = {
    "jdft2d": {
        "matbench_name": "matbench_jdft2d",
        "download_file_name": "matbench_jdft2d.json.gz",
        "extract_file_name": "matbench_jdft2d.json",
        "structure_column": "structure",
        "target_column": "exfoliation_en",
    },
    "phonons": {
        "matbench_name": "matbench_phonons",
        "download_file_name": "matbench_phonons.json.gz",
        "extract_file_name": "matbench_phonons.json",
        "structure_column": "structure",
        "target_column": "last phdos peak",
    },
    "dielectric": {
        "matbench_name": "matbench_dielectric",
        "download_file_name": "matbench_dielectric.json.gz",
        "extract_file_name": "matbench_dielectric.json",
        "structure_column": "structure",
        "target_column": "n",
    },
    "log_gvrh": {
        "matbench_name": "matbench_log_gvrh",
        "download_file_name": "matbench_log_gvrh.json.gz",
        "extract_file_name": "matbench_log_gvrh.json",
        "structure_column": "structure",
        "target_column": "log10(G_VRH)",
    },
    "log_kvrh": {
        "matbench_name": "matbench_log_kvrh",
        "download_file_name": "matbench_log_kvrh.json.gz",
        "extract_file_name": "matbench_log_kvrh.json",
        "structure_column": "structure",
        "target_column": "log10(K_VRH)",
    },
    "perovskites": {
        "matbench_name": "matbench_perovskites",
        "download_file_name": "matbench_perovskites.json.gz",
        "extract_file_name": "matbench_perovskites.json",
        "structure_column": "structure",
        "target_column": "e_form",
    },
}


def project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def default_data_dir() -> Path:
    return Path(os.environ.get("DENSEGNN_DATA_DIR", project_root() / ".cache" / "datasets"))


def matbench_url(download_file_name: str) -> str:
    return f"https://ml.materialsproject.org/projects/{download_file_name}"


def dataset_dir(task: str, data_dir: str | os.PathLike | None = None) -> Path:
    info = MATBENCH_DATASETS[task]
    return Path(data_dir or default_data_dir()) / info["matbench_name"]


def download_file(url: str, output_path: str | os.PathLike, overwrite: bool = False) -> Path:
    """Download `url` to `output_path`, reusing existing files by default."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and not overwrite:
        LOGGER.info("Dataset file exists: %s", output_path)
        return output_path
    LOGGER.info("Downloading %s -> %s", url, output_path)
    request = urllib.request.Request(url, headers={"User-Agent": "DenseGNN-torch/0.1"})
    with urllib.request.urlopen(request) as response, output_path.open("wb") as handle:
        shutil.copyfileobj(response, handle)
    return output_path


def extract_gz_file(
    gz_path: str | os.PathLike,
    output_path: str | os.PathLike,
    overwrite: bool = False,
) -> Path:
    """Extract a `.gz` file."""
    gz_path = Path(gz_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and not overwrite:
        LOGGER.info("Extracted dataset file exists: %s", output_path)
        return output_path
    LOGGER.info("Extracting %s -> %s", gz_path, output_path)
    with gzip.open(gz_path, "rb") as source, output_path.open("wb") as target:
        shutil.copyfileobj(source, target)
    return output_path


def ensure_matbench_json(
    task: str,
    data_dir: str | os.PathLike | None = None,
    overwrite: bool = False,
) -> Path:
    """Ensure the public Matbench JSON file for `task` exists locally."""
    if task not in MATBENCH_DATASETS:
        raise ValueError(f"Unsupported task={task}; choices={sorted(MATBENCH_DATASETS)}")
    info = MATBENCH_DATASETS[task]
    root = dataset_dir(task, data_dir)
    gz_path = root / info["download_file_name"]
    json_path = root / info["extract_file_name"]
    download_file(matbench_url(info["download_file_name"]), gz_path, overwrite=overwrite)
    extract_gz_file(gz_path, json_path, overwrite=overwrite)
    return json_path


def load_matbench_json(
    task: str,
    data_dir: str | os.PathLike | None = None,
    overwrite: bool = False,
) -> dict:
    path = ensure_matbench_json(task, data_dir=data_dir, overwrite=overwrite)
    with path.open("r") as handle:
        return json.load(handle)


def load_matbench_dataframe_from_json(
    task: str,
    data_dir: str | os.PathLike | None = None,
    overwrite: bool = False,
) -> tuple[pd.DataFrame, str]:
    """Load a Matbench task as `(df, target_column)` from public JSON."""
    info = MATBENCH_DATASETS[task]
    raw = load_matbench_json(task, data_dir=data_dir, overwrite=overwrite)
    columns = list(raw["columns"])
    rows = list(raw["data"])
    structure_idx = columns.index(info["structure_column"])
    target_col = info["target_column"]

    out = {"structure": [], target_col: []}
    for row in rows:
        structure_obj = row[structure_idx]
        structure = (
            structure_obj
            if isinstance(structure_obj, Structure)
            else Structure.from_dict(structure_obj)
        )
        out["structure"].append(structure)
        out[target_col].append(row[columns.index(target_col)])
    index = raw.get("index")
    return pd.DataFrame(out, index=index), target_col


def ensure_matbench_tasks(
    tasks: list[str] | tuple[str, ...],
    data_dir: str | os.PathLike | None = None,
    overwrite: bool = False,
) -> dict[str, Path]:
    return {
        task: ensure_matbench_json(task, data_dir=data_dir, overwrite=overwrite)
        for task in tasks
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Download public Matbench JSON datasets.")
    parser.add_argument(
        "--tasks",
        default="jdft2d,phonons,dielectric,log_gvrh,log_kvrh,perovskites",
        help="Comma-separated task names.",
    )
    parser.add_argument("--data-dir", default=None, help="Dataset cache directory.")
    parser.add_argument("--overwrite", action="store_true", default=False)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    tasks = [x.strip() for x in args.tasks.split(",") if x.strip()]
    paths = ensure_matbench_tasks(tasks, data_dir=args.data_dir, overwrite=args.overwrite)
    for task, path in paths.items():
        print(f"{task}: {path}")


if __name__ == "__main__":
    main()
