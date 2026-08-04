# Polymer input design

## Why `*` must not enter the atom embedding

In repeat-unit PSMILES, the two `[*]`/`*` tokens mark the endpoints that connect
to neighbouring repeat units. They are not chemical atoms. RDKit can parse
dummy atoms, but their atomic number is zero; treating zero as an element would
either fail an element lookup or, in this DenseGNN implementation, be clamped to
the embedding used by atomic number 1. Dropping them without restoring the
missing bond also gives the endpoint atoms an incorrect neighbourhood.

The implemented default is therefore:

1. Parse the PSMILES with RDKit and require exactly two degree-one dummy atoms.
2. Record each dummy's chemical neighbour and attachment-bond type.
3. Remove both dummy atoms.
4. Make three copies of the remaining repeat-unit graph.
5. Join adjacent copies at the recorded endpoints.
6. Add one final endpoint-to-endpoint edge and mark it with
   `periodic_edge_mask`.

This is a quotient graph of the repeating chain. The added edge restores message
passing across the repeat boundary; it is not a claim that a polymer molecule is
cyclic. Three copies are the default because a one-unit closure can become a
self-edge or duplicate an existing bond, while the published periodic polymer
graph construction uses a trimer before closing its ends.

## DenseGNN tensor contract

`polymer_smiles_to_data` returns a normal PyG `Data` object:

| field | shape | meaning |
| --- | --- | --- |
| `z` | `(N,)` | real atomic numbers; zero is forbidden |
| `site_feat` | `(N, 50)` | fixed molecular atom/local-topology features |
| `edge_index` | `(2, E)` | directed chemical bonds, including repeat joins |
| `edge_attr[:, 0]` | `(E,)` | topological hop (=1), 2D length, or 3D length |
| `edge_attr[:, 1]` | `(E,)` | RDKit bond order |
| `periodic_edge_mask` | `(E,)` | the two directions of the closure bond |
| `inter_unit_edge_mask` | `(E,)` | all bonds crossing repeat-unit boundaries |
| `attachment_atom_mask` | `(N,)` | atoms adjacent to the original `*` sites |
| `unit_index` | `(N,)` | repeat copy index; caps use `-1` |

`DenseGNNPolymer` consumes the first four fields. The masks remain available for
analysis or future edge encoders. Periodicity is already visible to message
passing through the closure edge, which is featurized like the corresponding
chemical bond.

## 2D/topological mode versus terminal capping

The recommended `geometry="topological"` path calls neither conformer generation
nor a force field. It is appropriate when the dataset contains repeat-unit
strings but no reliable conformations. `geometry="2d"` adds depiction
coordinates, while the optional `3d` mode is mainly useful with finite oligomer
or capped representations. Polymer bulk properties can depend on chain length,
molecular-weight distribution, tacticity, morphology, temperature, and other
metadata that a repeat-unit graph alone does not encode; those quantities should
be supplied as additional graph-level features in a task-specific model.

End capping is supported as an explicit baseline:

```python
graph = polymer_smiles_to_data(
    "[*]CC[*]", representation="capped", repeat_count=1, cap_atom="H"
)
```

It changes the represented chemistry and should only be the primary strategy if
the experimental polymer really has known, property-relevant terminal groups.
For high-degree chains, end-group effects often diminish, but that is a dataset
and target assumption rather than a parsing rule.

## Scope and validation

Supported inputs are linear homopolymer repeat units with two attachment sites,
including mapped endpoints such as `[*:1]CCO[*:2]`. The converter validates
attachment count, degree, atom maps, bond-type agreement, valence after joining,
and absence of dummy nodes. It deliberately rejects multi-attachment networks
and BigSMILES stochastic objects rather than guessing their topology.

Raw PSMILES are not necessarily unique: the same polymer may be written using a
longer or reversed repeat unit. Canonicalise/deduplicate strings before dataset
splitting (for example with the referenced `canonicalize_psmiles` tool) to avoid
train/test leakage. Canonicalisation is not performed implicitly here because it
is a separate data-curation decision and the referenced tool has its own licence.

Tests cover periodic topological graphs, 2D graphs, mapped endpoints, explicit
end caps, malformed PSMILES, CSV loading, PyG batching, and a complete
`DenseGNNPolymer` forward pass.

## Primary references and implementations

- Antoniuk et al., [Representing Polymers as Periodic Graphs with Learned
  Descriptors for Accurate Polymer Property
  Predictions](https://doi.org/10.1021/acs.jcim.2c00875): periodic bond,
  trimer construction, and MPNN evaluation.
- Ramprasad Group,
  [`canonicalize_psmiles`](https://github.com/Ramprasad-Group/canonicalize_psmiles):
  two-star PSMILES convention and cyclic canonicalisation strategy.
- Kuenneth et al., [polyBERT](https://doi.org/10.1038/s41467-023-39868-6):
  polymer SMILES endpoint convention and polymer-informatics use.
- Lin et al., [BigSMILES](https://doi.org/10.1021/acscentsci.9b00476) and the
  [official line-notation documentation](https://olsenlabmit.github.io/BigSMILES/docs/line_notation.html):
  representations for stochastic, branched, and copolymer systems beyond this
  linear-homopolymer input contract.
- [RDKit Book](https://www.rdkit.org/docs/RDKit_Book.html): dummy-atom and
  aromaticity behaviour in the parser used here.
