#!/usr/bin/env python3
"""Run the lightweight repository checks without requiring pytest."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
TEST_ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(SRC_ROOT))


def load_module(name: str):
    path = TEST_ROOT / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    smoke = load_module("test_smoke_imports")
    smoke.test_core_imports()
    smoke.test_periodic_table_resource_exists()

    data_download = load_module("test_data_download")
    with tempfile.TemporaryDirectory() as tmp:
        data_download.test_local_matbench_json_loader(Path(tmp))

    reproduction = load_module("test_reproduction_smoke")
    reproduction.test_densegnn_asu_forward_on_synthetic_graph()
    reproduction.test_minimal_knn_unit_cell_builder()
    reproduction.test_agni24_ops61_featurizer_initializes()

    print("smoke_tests_ok")


if __name__ == "__main__":
    main()
