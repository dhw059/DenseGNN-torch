import gzip
import json

import torch
from pymatgen.core import Lattice, Structure

from densegnn_torch.data.download import (
    dataset_dir,
    load_matbench_dataframe_from_json,
)
from densegnn_torch.data.matbench import structure_to_data


def test_local_matbench_json_loader(tmp_path):
    task = "jdft2d"
    root = dataset_dir(task, tmp_path)
    root.mkdir(parents=True)
    json_path = root / "matbench_jdft2d.json"
    gz_path = root / "matbench_jdft2d.json.gz"

    structure = Structure(Lattice.cubic(3.5), ["Si"], [[0, 0, 0]])
    payload = {
        "columns": ["structure", "exfoliation_en"],
        "index": [0],
        "data": [[structure.as_dict(), 1.25]],
    }
    raw = json.dumps(payload).encode("utf-8")
    json_path.write_bytes(raw)
    with gzip.open(gz_path, "wb") as handle:
        handle.write(raw)

    df, target_col = load_matbench_dataframe_from_json(task, data_dir=tmp_path)
    assert target_col == "exfoliation_en"
    assert len(df) == 1
    assert df.iloc[0]["structure"].formula == "Si1"

    data = structure_to_data(df.iloc[0]["structure"], df.iloc[0][target_col])
    assert data.z.tolist() == [14]
    assert data.y.shape == torch.Size([1])
    assert data.lattice.shape == torch.Size([3, 3])
