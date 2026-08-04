"""Polymer-SMILES input for DenseGNN.

The two dummy atoms in a PSMILES repeat unit (``[*]`` or ``*``) describe
polymerisation sites; they are not chemical atoms.  This module removes those
dummy atoms, expands the repeat unit, and restores the missing connectivity.
The default ``periodic`` representation joins a trimer and closes its two ends
with one periodic bond.  It therefore contains no atomic-number-zero nodes and
can be consumed directly by the DenseGNN PyTorch models.

RDKit is imported lazily so the original crystal workflows do not require the
optional polymer dependency.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data


class PolymerSmilesError(ValueError):
    """Raised when a repeat-unit PSMILES cannot define a linear polymer."""


def _require_rdkit():
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
    except ImportError as exc:  # pragma: no cover - exercised without extra
        raise ImportError(
            "Polymer input requires RDKit. Install it with "
            "`pip install -e '.[polymer]'`."
        ) from exc
    return Chem, AllChem


def _attachment_bond_type(left_type, right_type, Chem):
    unspecified = Chem.BondType.UNSPECIFIED
    if left_type == unspecified:
        return right_type
    if right_type == unspecified:
        return left_type
    if left_type != right_type:
        raise PolymerSmilesError(
            "The two attachment bonds have different bond types. Encode the "
            "polymerisation bond consistently at both `*` atoms."
        )
    return left_type


def _parse_repeat_unit(psmiles: str):
    Chem, _ = _require_rdkit()
    if not isinstance(psmiles, str) or not psmiles.strip():
        raise PolymerSmilesError("PSMILES must be a non-empty string.")

    mol = Chem.MolFromSmiles(psmiles)
    if mol is None:
        raise PolymerSmilesError(f"RDKit could not parse PSMILES: {psmiles!r}")

    dummy_atoms = [atom for atom in mol.GetAtoms() if atom.GetAtomicNum() == 0]
    if len(dummy_atoms) != 2:
        raise PolymerSmilesError(
            "A linear homopolymer repeat unit must contain exactly two `*` "
            f"attachment atoms; found {len(dummy_atoms)} in {psmiles!r}."
        )

    attachment_records = []
    for atom in dummy_atoms:
        if atom.GetDegree() != 1:
            raise PolymerSmilesError(
                "Each `*` attachment atom must have exactly one neighbour; "
                f"dummy atom {atom.GetIdx()} has degree {atom.GetDegree()}."
            )
        neighbour = atom.GetNeighbors()[0]
        if neighbour.GetAtomicNum() == 0:
            raise PolymerSmilesError("An attachment atom cannot connect to another `*`.")
        bond = mol.GetBondBetweenAtoms(atom.GetIdx(), neighbour.GetIdx())
        attachment_records.append(
            (atom.GetAtomMapNum(), atom.GetIdx(), neighbour.GetIdx(), bond.GetBondType())
        )

    # Mapped endpoints are ordered by map number. Unmapped PSMILES retain the
    # input atom order, which is sufficient because reversing a homopolymer
    # repeat unit produces the same periodic graph.
    mapped = [record[0] > 0 for record in attachment_records]
    if any(mapped) and not all(mapped):
        raise PolymerSmilesError(
            "Either map both `*` atoms (for example `[*:1]...[*:2]`) or map neither."
        )
    if all(mapped):
        if attachment_records[0][0] == attachment_records[1][0]:
            raise PolymerSmilesError("The two mapped `*` atoms need distinct map numbers.")
        attachment_records.sort(key=lambda record: record[0])
    else:
        attachment_records.sort(key=lambda record: record[1])

    bond_type = _attachment_bond_type(
        attachment_records[0][3], attachment_records[1][3], Chem
    )
    dummy_indices = sorted(record[1] for record in attachment_records)

    def new_index(old_index: int) -> int:
        return old_index - sum(dummy_index < old_index for dummy_index in dummy_indices)

    left_index = new_index(attachment_records[0][2])
    right_index = new_index(attachment_records[1][2])

    editable = Chem.RWMol(mol)
    for dummy_index in sorted(dummy_indices, reverse=True):
        editable.RemoveAtom(dummy_index)
    core = editable.GetMol()
    if core.GetNumAtoms() == 0:
        raise PolymerSmilesError("The repeat unit contains no chemical atoms.")
    try:
        Chem.SanitizeMol(core)
    except Exception as exc:
        raise PolymerSmilesError(
            "The repeat unit has invalid valence after removing `*`. Check the "
            "attachment atoms and adjacent bond symbols."
        ) from exc
    return core, left_index, right_index, bond_type


def _set_bond_flags(bond, *, inter_unit: bool, periodic: bool) -> None:
    bond.SetBoolProp("_densegnn_inter_unit", inter_unit)
    bond.SetBoolProp("_densegnn_periodic", periodic)


def _build_polymer_mol(
    psmiles: str,
    repeat_count: int,
    representation: str,
    cap_atom: str,
):
    Chem, _ = _require_rdkit()
    if repeat_count < 1:
        raise PolymerSmilesError("repeat_count must be at least 1.")
    if representation not in {"periodic", "oligomer", "capped"}:
        raise PolymerSmilesError(
            "representation must be one of: periodic, oligomer, capped."
        )

    core, left_core, right_core, join_type = _parse_repeat_unit(psmiles)
    atoms_per_unit = core.GetNumAtoms()
    combined = Chem.Mol(core)
    for _ in range(1, repeat_count):
        combined = Chem.CombineMols(combined, core)
    editable = Chem.RWMol(combined)

    for unit in range(repeat_count - 1):
        right = unit * atoms_per_unit + right_core
        left = (unit + 1) * atoms_per_unit + left_core
        editable.AddBond(right, left, join_type)
        _set_bond_flags(
            editable.GetBondBetweenAtoms(right, left), inter_unit=True, periodic=False
        )

    if representation == "periodic":
        right = (repeat_count - 1) * atoms_per_unit + right_core
        left = left_core
        if right == left or editable.GetBondBetweenAtoms(right, left) is not None:
            raise PolymerSmilesError(
                "Periodic closure would duplicate an existing bond. Increase "
                "repeat_count (the recommended value is 3)."
            )
        editable.AddBond(right, left, join_type)
        _set_bond_flags(
            editable.GetBondBetweenAtoms(right, left), inter_unit=True, periodic=True
        )
    elif representation == "capped":
        periodic_table = Chem.GetPeriodicTable()
        try:
            cap_atomic_number = int(periodic_table.GetAtomicNumber(cap_atom))
        except (RuntimeError, TypeError, ValueError) as exc:
            raise PolymerSmilesError(f"Unknown cap atom: {cap_atom!r}") from exc
        if cap_atomic_number <= 0:
            raise PolymerSmilesError(f"cap_atom must be a real element, got {cap_atom!r}.")
        terminal_indices = [left_core, (repeat_count - 1) * atoms_per_unit + right_core]
        for terminal_index in terminal_indices:
            cap_index = editable.AddAtom(Chem.Atom(cap_atomic_number))
            editable.AddBond(terminal_index, cap_index, join_type)
            _set_bond_flags(
                editable.GetBondBetweenAtoms(terminal_index, cap_index),
                inter_unit=False,
                periodic=False,
            )

    mol = editable.GetMol()
    try:
        Chem.SanitizeMol(mol)
    except Exception as exc:
        raise PolymerSmilesError(
            "The expanded polymer has invalid valence. Check the attachment "
            "locations and the bond symbols next to `*`."
        ) from exc

    unit_index = [
        unit for unit in range(repeat_count) for _ in range(atoms_per_unit)
    ]
    if representation == "capped":
        unit_index.extend([-1, -1])
    attachment_indices = {
        unit * atoms_per_unit + endpoint
        for unit in range(repeat_count)
        for endpoint in (left_core, right_core)
    }
    return mol, unit_index, attachment_indices


def _coordinates(mol, geometry: str, random_seed: int):
    Chem, AllChem = _require_rdkit()
    if geometry == "topological":
        return np.zeros((mol.GetNumAtoms(), 3), dtype=np.float32)
    if geometry == "2d":
        work = Chem.Mol(mol)
        AllChem.Compute2DCoords(work, canonOrient=True, clearConfs=True)
        conformer = work.GetConformer()
        return np.asarray(conformer.GetPositions(), dtype=np.float32)
    if geometry == "3d":
        work = Chem.AddHs(Chem.Mol(mol))
        status = AllChem.EmbedMolecule(work, randomSeed=int(random_seed))
        if status != 0:
            raise PolymerSmilesError("RDKit could not generate a 3D conformer.")
        # Force-field optimisation is deliberately optional and used only on
        # the explicit 3D path. The default topological path never calls it.
        try:
            AllChem.UFFOptimizeMolecule(work, maxIters=200)
        except Exception:
            pass
        # AddHs appends atoms and preserves the original atom order, including
        # an explicit H cap. Taking the leading positions therefore avoids
        # accidentally deleting an H node from a capped graph.
        positions = work.GetConformer().GetPositions()[: mol.GetNumAtoms()]
        return np.asarray(positions, dtype=np.float32)
    raise PolymerSmilesError("geometry must be one of: topological, 2d, 3d.")


def _one_hot(value, choices: Sequence) -> list[float]:
    out = [0.0] * (len(choices) + 1)
    try:
        out[choices.index(value)] = 1.0
    except ValueError:
        out[-1] = 1.0
    return out


def _chemical_ring_sizes(mol) -> list[set[int]]:
    """Find chemical rings while ignoring the virtual periodic closure bond."""
    Chem, _ = _require_rdkit()
    editable = Chem.RWMol(mol)
    periodic_bonds = [
        (bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
        for bond in mol.GetBonds()
        if bond.HasProp("_densegnn_periodic")
        and bond.GetBoolProp("_densegnn_periodic")
    ]
    for begin, end in periodic_bonds:
        editable.RemoveBond(begin, end)
    chemical_mol = editable.GetMol()
    Chem.GetSymmSSSR(chemical_mol)
    sizes = [set() for _ in range(chemical_mol.GetNumAtoms())]
    for ring in chemical_mol.GetRingInfo().AtomRings():
        for atom_index in ring:
            sizes[atom_index].add(len(ring))
    return sizes


def _atom_features(
    atom, *, is_attachment: bool, is_cap: bool, chemical_ring_sizes: set[int]
):
    Chem, _ = _require_rdkit()
    if hasattr(atom, "GetValence") and hasattr(Chem, "ValenceType"):
        explicit_valence = atom.GetValence(Chem.ValenceType.EXPLICIT)
        implicit_valence = atom.GetValence(Chem.ValenceType.IMPLICIT)
    else:  # RDKit versions before the GetValence API
        explicit_valence = atom.GetExplicitValence()
        implicit_valence = atom.GetImplicitValence()
    features = [
        atom.GetDegree() / 6.0,
        atom.GetTotalDegree() / 6.0,
        explicit_valence / 8.0,
        implicit_valence / 8.0,
        atom.GetFormalCharge() / 4.0,
        atom.GetTotalNumHs() / 4.0,
        atom.GetNumRadicalElectrons() / 2.0,
        atom.GetMass() / 250.0,
        float(atom.GetIsAromatic()),
        float(bool(chemical_ring_sizes)),
    ]
    features += _one_hot(
        atom.GetHybridization(),
        [
            Chem.HybridizationType.S,
            Chem.HybridizationType.SP,
            Chem.HybridizationType.SP2,
            Chem.HybridizationType.SP3,
            Chem.HybridizationType.SP3D,
            Chem.HybridizationType.SP3D2,
            Chem.HybridizationType.UNSPECIFIED,
        ],
    )
    features += _one_hot(
        atom.GetChiralTag(),
        [
            Chem.ChiralType.CHI_UNSPECIFIED,
            Chem.ChiralType.CHI_TETRAHEDRAL_CW,
            Chem.ChiralType.CHI_TETRAHEDRAL_CCW,
        ],
    )
    features += [float(size in chemical_ring_sizes) for size in range(3, 9)]
    features += _one_hot(min(atom.GetDegree(), 6), [0, 1, 2, 3, 4, 5])
    features += _one_hot(atom.GetFormalCharge(), [-2, -1, 0, 1, 2])
    features += _one_hot(min(atom.GetTotalNumHs(), 5), [0, 1, 2, 3, 4])
    features += [
        float(is_attachment),
        float(is_cap),
        1.0,
    ]
    if len(features) != 50:
        raise RuntimeError(f"Internal atom-feature size error: {len(features)} != 50")
    return features


def polymer_smiles_to_data(
    psmiles: str,
    *,
    target: float | Sequence[float] | None = None,
    repeat_count: int = 3,
    representation: str = "periodic",
    geometry: str = "topological",
    cap_atom: str = "H",
    random_seed: int = 42,
) -> Data:
    """Convert a linear PSMILES repeat unit to a DenseGNN/PyG graph.

    Args:
        psmiles: Repeat-unit PSMILES containing exactly two ``*`` atoms.
        target: Optional scalar or vector regression target stored as ``data.y``.
        repeat_count: Number of repeat-unit copies. Three is recommended for a
            periodic graph and avoids degenerate one-unit closures.
        representation: ``periodic`` (default), open ``oligomer``, or explicitly
            end-``capped``.
        geometry: ``topological`` uses no conformer/force field, ``2d`` uses an
            RDKit depiction, and ``3d`` uses ETKDG plus a best-effort UFF step.
        cap_atom: Element used at both ends for ``representation='capped'``.

    Returns:
        A :class:`torch_geometric.data.Data` with DenseGNN fields ``z``,
        ``site_feat``, ``edge_index`` and ``edge_attr``. The two edge channels
        are bond distance (or 1 for topological input) and bond order.
    """
    mol, unit_index, attachment_indices = _build_polymer_mol(
        psmiles, repeat_count, representation, cap_atom
    )
    positions = _coordinates(mol, geometry, random_seed)

    edge_pairs = []
    edge_attrs = []
    periodic_flags = []
    inter_unit_flags = []
    for bond in mol.GetBonds():
        begin, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if geometry == "topological":
            distance = 1.0
        else:
            distance = float(np.linalg.norm(positions[begin] - positions[end]))
        bond_order = float(bond.GetBondTypeAsDouble())
        periodic = bond.HasProp("_densegnn_periodic") and bond.GetBoolProp(
            "_densegnn_periodic"
        )
        inter_unit = bond.HasProp("_densegnn_inter_unit") and bond.GetBoolProp(
            "_densegnn_inter_unit"
        )
        for source, target_index in ((begin, end), (end, begin)):
            edge_pairs.append([source, target_index])
            edge_attrs.append([distance, bond_order])
            periodic_flags.append(periodic)
            inter_unit_flags.append(inter_unit)

    if not edge_pairs:
        raise PolymerSmilesError("The expanded polymer graph contains no bonds.")

    z = torch.tensor([atom.GetAtomicNum() for atom in mol.GetAtoms()], dtype=torch.long)
    if torch.any(z == 0):
        raise RuntimeError("Dummy atoms leaked into the DenseGNN graph.")
    unit_index_tensor = torch.tensor(unit_index, dtype=torch.long)
    attachment_mask = torch.tensor(
        [index in attachment_indices for index in range(mol.GetNumAtoms())],
        dtype=torch.bool,
    )
    ring_sizes = _chemical_ring_sizes(mol)
    site_feat = torch.tensor(
        [
            _atom_features(
                atom,
                is_attachment=atom.GetIdx() in attachment_indices,
                is_cap=unit_index[atom.GetIdx()] < 0,
                chemical_ring_sizes=ring_sizes[atom.GetIdx()],
            )
            for atom in mol.GetAtoms()
        ],
        dtype=torch.float32,
    )

    data = Data(
        z=z,
        site_feat=site_feat,
        edge_index=torch.tensor(edge_pairs, dtype=torch.long).t().contiguous(),
        edge_attr=torch.tensor(edge_attrs, dtype=torch.float32),
        pos=torch.tensor(positions, dtype=torch.float32),
        bond_order=torch.tensor([row[1] for row in edge_attrs], dtype=torch.float32),
        periodic_edge_mask=torch.tensor(periodic_flags, dtype=torch.bool),
        inter_unit_edge_mask=torch.tensor(inter_unit_flags, dtype=torch.bool),
        attachment_atom_mask=attachment_mask,
        unit_index=unit_index_tensor,
        repeat_count=torch.tensor([repeat_count], dtype=torch.long),
        psmiles=psmiles,
        representation=representation,
        geometry=geometry,
    )
    if target is not None:
        data.y = torch.as_tensor(target, dtype=torch.float32).reshape(-1)
    return data


class PolymerCsvDataset(Dataset):
    """In-memory CSV dataset for repeat-unit PSMILES and regression targets."""

    def __init__(
        self,
        csv_path: str | Path,
        *,
        smiles_column: str = "smiles",
        target_columns: str | Iterable[str] | None = None,
        strict: bool = True,
        **graph_kwargs,
    ):
        import pandas as pd

        self.csv_path = Path(csv_path)
        frame = pd.read_csv(self.csv_path)
        if smiles_column not in frame.columns:
            raise KeyError(f"Missing PSMILES column {smiles_column!r} in {self.csv_path}.")
        if isinstance(target_columns, str):
            target_columns = [target_columns]
        target_columns = list(target_columns or [])
        missing_targets = [column for column in target_columns if column not in frame.columns]
        if missing_targets:
            raise KeyError(f"Missing target column(s): {missing_targets}")

        self.graphs: list[Data] = []
        self.failures: list[tuple[int, str]] = []
        for row_index, row in frame.iterrows():
            try:
                target = (
                    row[target_columns].to_numpy(dtype=np.float32)
                    if target_columns
                    else None
                )
                if target is not None and not np.isfinite(target).all():
                    raise PolymerSmilesError("target contains a missing or non-finite value")
                graph = polymer_smiles_to_data(
                    str(row[smiles_column]), target=target, **graph_kwargs
                )
            except (PolymerSmilesError, TypeError, ValueError) as exc:
                message = f"CSV row {row_index}: {exc}"
                if strict:
                    raise PolymerSmilesError(message) from exc
                self.failures.append((int(row_index), str(exc)))
                continue
            graph.row_index = torch.tensor([int(row_index)], dtype=torch.long)
            self.graphs.append(graph)

    def __len__(self) -> int:
        return len(self.graphs)

    def __getitem__(self, index: int) -> Data:
        return self.graphs[index]
