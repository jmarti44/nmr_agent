"""Build the local v2 dataset. Read only structure fields from evaluation artifacts."""

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from rdkit import Chem, rdBase
from rdkit.Chem.Scaffolds import MurckoScaffold

from bench.gnn.dataset import collect
from bench.nmrshiftdb2_census import DEFAULT

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "bench/data/gnn"
SPLITS = ("train", "val", "test")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def scaffold(mol):
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)


def structures(obj):
    if isinstance(obj, list):
        for v in obj:
            yield from structures(v)
    elif isinstance(obj, dict):
        for field, v in obj.items():
            if field == "proposed_smiles":
                yield from v or []
            elif field in ("smiles", "truth", "canonical_smiles", "starting_material_smiles") and v:
                yield v
            elif isinstance(v, (dict, list)):
                yield from structures(v)


def exclusions(root=ROOT):
    inputs = {
        "bench/results_main": 50,
        "bench/results": 20,
        "bench/results_unreported": 20,
        **{f"bench/memory/eval/{a}": 50 for a in ("M0-a", "M0-b", "M200L", "R200L")},
        "memory/cases": 200,
        "memory/rejected": 2,
    }
    smiles = set()
    for folder, n in inputs.items():
        files = sorted((root / folder).glob("*.json"))
        if len([p for p in files if p.name != "selection.json"]) != n:
            raise ValueError(f"missing or unexpected exclusion files in {folder}")
        selected = {}
        if folder.startswith("bench/results"):
            selection = json.loads((root / folder / "selection.json").read_text())
            selected = {str(r["id"]): r["smiles"] for r in selection["records"]}
            if set(selected) != {p.stem[4:] for p in files if p.name != "selection.json"}:
                raise ValueError(f"incomplete selection in {folder}")
        for path in files:
            obj = json.loads(path.read_text())
            values = set(structures(obj))
            if "error" in obj and str(obj["id"]) in selected:
                values.add(selected[str(obj["id"])])
            if not values:
                raise ValueError(f"no structures in {path}")
            smiles.update(values)
    keys, scaffolds, invalid = set(), set(), []
    for s in sorted(smiles):
        m = Chem.MolFromSmiles(s)
        if m is None:
            invalid.append(s)
            continue
        key = Chem.MolToInchiKey(m)[:14]
        if not key:
            raise ValueError(f"no InChIKey for {s}")
        keys.add(key)
        if sc := scaffold(m):
            scaffolds.add(sc)
    return keys, scaffolds, invalid


def partition(rows, keys, scaffolds, seed=42):
    groups = defaultdict(list)
    removed = Counter()
    for k, row in sorted(rows.items()):
        mol = Chem.MolFromSmiles(row["smiles"])
        sc = scaffold(mol)
        if k in keys:
            removed["exact"] += 1
        elif sc and sc in scaffolds:
            removed["scaffold_only"] += 1
        else:
            groups[sc or ("acyclic", k)].append(dict(row, key=k, scaffold=sc, heavy=mol.GetNumHeavyAtoms()))
    buckets = list(groups.values())
    random.Random(seed).shuffle(buckets)
    buckets.sort(key=len, reverse=True)
    n = sum(map(len, buckets))
    parts = {s: [] for s in SPLITS}
    targets = dict(zip(SPLITS, (n * 0.8, n * 0.1, n * 0.1), strict=True))
    for bucket in buckets:
        name = max(parts, key=lambda s: targets[s] - len(parts[s]))
        parts[name].extend(bucket)
    seen_keys, seen_scaffolds = set(), set()
    counts = {}
    for name, part in parts.items():
        ids = {r["key"] for r in part}
        rings = {r["scaffold"] for r in part if r["scaffold"]}
        if not part or ids & (keys | seen_keys) or rings & (scaffolds | seen_scaffolds):
            raise ValueError(f"empty or contaminated {name} split")
        seen_keys.update(ids)
        seen_scaffolds.update(rings)
        counts[name] = dict(
            total=len(part),
            small=sum(r["heavy"] <= 10 for r in part),
            medium=sum(10 < r["heavy"] <= 20 for r in part),
            large=sum(r["heavy"] > 20 for r in part),
        )
    return parts, dict(excluded=dict(removed), splits=counts, exact_intersection=0, scaffold_intersection=0)


def build(source=DEFAULT, out=DATA):
    keys, scaffolds, invalid = exclusions()
    rows, audit = collect(source)
    if not rows:
        raise ValueError("no usable records")
    parts, split = partition(rows, keys, scaffolds)
    out.mkdir(exist_ok=True, parents=True)
    hashes = {}
    for name, part in parts.items():
        path = out / f"{name}.jsonl"
        path.write_text("".join(json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in part))
        hashes[name] = digest(path)
    meta = dict(
        **audit,
        **split,
        rdkit=rdBase.rdkitVersion,
        seed=42,
        source_sha256=digest(source),
        hashes=hashes,
        dataset_sha256=hashlib.sha256("".join(hashes.values()).encode()).hexdigest(),
        exclusion_keys=len(keys),
        exclusion_scaffolds=len(scaffolds),
        unparseable_smiles=invalid,
    )
    (out / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT)
    parser.add_argument("--out", type=Path, default=DATA)
    build(**vars(parser.parse_args()))
