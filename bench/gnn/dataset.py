"""Convert zero-based SD assignments to aligned, symmetry-normalized carbon labels."""

from collections import Counter, defaultdict
from statistics import median

from rdkit import Chem

from bench.nmrshiftdb2_census import TAG, indexed, records

ELEMENTS = set("CHNOSFPI") | {"Cl", "Br"}
SOLVENT_NAMES = {
    "Chloroform-D1 (CDCl3)": "CDCl3",
    "Deuteriumoxide (D2O)": "D2O",
    "Dimethylsulphoxide-D6 (DMSO-D6, C2D6SO)": "DMSO-d6",
    "Methanol-D4 (CD3OD)": "CD3OD",
    "Acetone-D6 ((CD3)2CO)": "acetone-d6",
    "Benzene-D6 (C6D6)": "C6D6",
    "Acetonitrile-D3 (CD3CN)": "CD3CN",
}


def experimental(tags):
    predicted = {i for k in ("Program", "NMRProgram") for i, v in indexed(tags.get(k, "")).items() if v}
    solvents = indexed(tags.get("Solvent", ""))
    for k, value in tags.items():
        if k.startswith("Spectrum 13C ") and k[13:].isdigit():
            i = int(k[13:])
            if i not in predicted:
                yield i, SOLVENT_NAMES.get(solvents.get(i), "unknown"), value


def labels(value, mol, counts):
    assigned = defaultdict(list)
    for signal in value.split("|"):
        if not signal.strip():
            continue
        try:
            ppm, _, idx = signal.split(";")
            i, shift = int(idx), float(ppm)
        except ValueError:
            counts["malformed_signal"] += 1
            continue
        if not 0 <= i < mol.GetNumAtoms() or mol.GetAtomWithIdx(i).GetAtomicNum() != 6:
            counts["invalid_carbon_index"] += 1
        elif not -10 <= shift <= 240:
            counts["out_of_range"] += 1
        else:
            assigned[i].append(shift)
    return {i: median(v) for i, v in assigned.items()}


def carbon_groups(mol):
    ranks = Chem.CanonicalRankAtoms(mol, breakTies=False)
    groups = defaultdict(list)
    for a in mol.GetAtoms():
        if a.GetAtomicNum() == 6:
            groups[ranks[a.GetIdx()]].append(a.GetIdx())
    return list(groups.values())


def aligned(mol, reference, shifts):
    """Match the full graph, ignoring stereo across records with the same connectivity."""
    match = mol.GetSubstructMatch(reference, useChirality=False)
    if len(match) != mol.GetNumAtoms() or mol.GetNumBonds() != reference.GetNumBonds():
        raise ValueError("incompatible graphs sharing an InChIKey block")
    return {j: shifts[i] for j, i in enumerate(match) if i in shifts}


def aggregate(smiles, spectra):
    """Each spectrum contributes one median per symmetry class. Missing labels stay masked."""
    mol = Chem.MolFromSmiles(smiles)
    y = [None] * mol.GetNumAtoms()
    for group in carbon_groups(mol):
        values = [[s[i] for i in group if i in s] for _, s in spectra]
        observed = [median(v) for v in values if v]
        if observed:
            for i in group:
                y[i] = median(observed)
    solvents = {solvent for solvent, _ in spectra}
    return {"smiles": smiles, "solvent": next(iter(solvents)) if len(solvents) == 1 else "unknown", "ppm": y}


def collect(path):
    counts, symmetry = Counter(), Counter()
    examples, groups, incompatible = {}, {}, set()
    for rec in records(path):
        counts["records"] += 1
        end = rec.find("M  END")
        tags = dict(TAG.findall(rec[end:]))
        spectra = list(experimental(tags))
        if not spectra:
            continue
        counts["experimental_13c"] += 1
        mol = Chem.MolFromMolBlock(rec[: end + 6], removeHs=False)
        if mol is None:
            counts["parse_failure"] += 1
            continue
        if Chem.GetFormalCharge(mol) or len(Chem.GetMolFrags(mol)) != 1:
            counts["charged_or_fragmented"] += 1
            continue
        if mol.GetNumHeavyAtoms() > 64 or any(a.GetSymbol() not in ELEMENTS for a in mol.GetAtoms()):
            counts["size_or_elements"] += 1
            continue
        # Keep original indices until after reading shifts, even for interleaved explicit H atoms.
        for atom in mol.GetAtoms():
            atom.SetIntProp("_source", atom.GetIdx())
            atom.SetAtomMapNum(0)
        heavy = Chem.RemoveAllHs(mol)
        source = [a.GetIntProp("_source") for a in heavy.GetAtoms()]
        key = Chem.MolToInchiKey(heavy)[:14]
        if not key:
            counts["missing_key"] += 1
            continue
        classes = carbon_groups(heavy)
        used = False
        for spec, solvent, value in spectra:
            raw = labels(value, mol, counts)
            if not raw:
                continue
            shifts = {i: raw[j] for i, j in enumerate(source) if j in raw}
            for group in classes:
                if len(group) < 2:
                    continue
                hits = [i for i in group if i in shifts]
                kind = (
                    "none"
                    if not hits
                    else "one"
                    if len(hits) == 1
                    else "partial"
                    if len(hits) < len(group)
                    else "all_equal"
                    if len({shifts[i] for i in hits}) == 1
                    else "all_different_or_mixed"
                )
                symmetry[kind] += 1
                examples.setdefault(
                    kind,
                    {
                        "record": tags.get("nmrshiftdb2 ID", "").strip(),
                        "spectrum": spec,
                        "atoms": [source[i] for i in group],
                        "ppm": [shifts.get(i) for i in group],
                    },
                )
            if key not in groups:
                smiles = Chem.MolToSmiles(heavy)
                groups[key] = (smiles, Chem.MolFromSmiles(smiles), [])
            _, ref, bucket = groups[key]
            try:
                bucket.append((solvent, aligned(heavy, ref, shifts)))
            except ValueError:
                incompatible.add(key)
            used = True
        counts["labelled_records"] += used
    counts["incompatible_keys"] = len(incompatible)
    rows = {k: aggregate(s, ss) for k, (s, _, ss) in groups.items() if k not in incompatible}
    counts["unique"] = len(rows)
    return rows, {"counts": dict(counts), "symmetry": dict(symmetry), "examples": examples}
