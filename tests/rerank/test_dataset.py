from collections import Counter

import pytest
from rdkit import Chem

from bench.gnn.build_dataset import exclusions, partition, structures
from bench.gnn.dataset import aggregate, aligned, experimental, labels


def test_experimental_filters_both_prediction_tags():
    tags = {f"Spectrum 13C {n}": "42;0;0|" for n in range(3)}
    tags.update(Program="1:calculated", NMRProgram="2:ACD", Solvent="0:Chloroform-D1 (CDCl3)")
    assert list(experimental(tags)) == [(0, "CDCl3", "42;0;0|")]


def test_only_finite_carbon_assignments():
    c = Counter()
    assert labels("4;0;-1|1;0;1|nan;0;0|bad|241;0;0|30;0;0|32;0;0|", Chem.MolFromSmiles("CO"), c) == {0: 31}
    assert c == {"invalid_carbon_index": 2, "out_of_range": 2, "malformed_signal": 1}


def test_permutation_symmetry_and_missing_labels():
    ref = Chem.MolFromSmiles("CCO")
    assert aligned(Chem.MolFromSmiles("OCC"), ref, {1: 59, 2: 20}) == {0: 20, 1: 59}
    with pytest.raises(ValueError):
        aligned(Chem.MolFromSmiles("COC"), ref, {})
    assert aggregate("CCO", [("unknown", {0: 18})])["ppm"] == [18, None, None]
    result = aggregate("CCC", [("D2O", {0: 10, 2: 14}), ("CDCl3", {2: 16})])
    assert result == dict(smiles="CCC", solvent="unknown", ppm=[14, None, 14])


def test_nested_wrong_candidates_and_memory_are_excluded():
    data = {
        "truth": "C",
        "trace": {"repaired": {"candidates": [{"smiles": "CC"}]}},
        "agent_outcome": {"proposed_smiles": ["CCC"]},
    }
    assert set(structures(data)) == {"C", "CC", "CCC"}


def test_exclusions_fail_closed(tmp_path):
    with pytest.raises(ValueError, match="exclusion files"):
        exclusions(tmp_path)


def test_acyclic_exact_filter_and_scaffold_groups():
    rows = {str(i): {"smiles": "C" * i} for i in range(1, 35)}
    rows.update(a={"smiles": "Cc1ccccc1"}, b={"smiles": "C1CC1"}, c={"smiles": "CC1CC1"})
    parts, meta = partition(rows, {"1"}, {"c1ccccc1", ""})
    assert meta["excluded"] == {"exact": 1, "scaffold_only": 1}
    which = {r["key"]: s for s, part in parts.items() for r in part}
    assert which["b"] == which["c"]
    assert "a" not in which and "1" not in which and "2" in which
    assert partition(rows, {"1"}, {"c1ccccc1", ""})[0] == parts


def test_sd_explicit_hydrogens_and_reordered_duplicate(tmp_path):
    from bench.gnn.dataset import collect

    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    original = Chem.RenumberAtoms(mol, [3, 0, 1, 2, 4, 5, 6, 7, 8])
    records = []
    for m, shifts in [(original, "18;0;1|58;0;2|"), (Chem.MolFromSmiles("OCC"), "60;0;1|22;0;2|")]:
        records.append(Chem.MolToMolBlock(m) + f"> <Spectrum 13C 0>\n{shifts}\n\n$$$$\n")
    p = tmp_path / "pairs.sd"
    p.write_text("".join(records))
    rows, audit = collect(p)
    assert audit["counts"]["labelled_records"] == 2
    assert list(rows.values()) == [dict(smiles="CCO", solvent="unknown", ppm=[20, 59, None])]
