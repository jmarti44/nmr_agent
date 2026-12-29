"""Freeze validation choices first, then compute atom-weighted scaffold test errors."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import product
from math import isclose
from pathlib import Path
from statistics import mean, stdev

import torch
from rdkit import Chem
from torch_geometric.loader import DataLoader

from bench.gnn.build_dataset import DATA, digest
from src.rerank.featurize import graph
from src.rerank.inference import ShiftPredictor
from src.rerank.match import WINDOWS, Penalties, assignment, carbon_type, groups, resonances

HERE = Path(__file__).parent
LOCK = HERE / "freeze.json"
RESULT = HERE / "assessment.json"
FULL = DATA / "full"
RUNS = [f"{loss}-{seed}" for loss in ("huber", "l1") for seed in (42, 43, 44)]


def write(path, obj):
    with path.open("x") as f:
        f.write(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def rows(split):
    manifest = json.loads((DATA / "manifest.json").read_text())
    path = DATA / f"{split}.jsonl"
    if digest(path) != manifest["hashes"][split]:
        raise ValueError(f"changed {split} data")
    return [json.loads(line) for line in path.read_text().splitlines()]


def observations(split):
    data = rows(split)
    graphs = [graph(r["smiles"], r["solvent"], r["ppm"]) for r in data]
    return data, graphs


@torch.inference_mode()
def predictions(name, graphs):
    predictor = ShiftPredictor(FULL / name)
    values = torch.cat([predictor.model(batch) for batch in DataLoader(graphs, batch_size=64)])
    if not values.isfinite().all():
        raise ValueError("non-finite predictions")
    chunks = values.split([g.carbon_index.numel() for g in graphs])
    return [
        dict(zip(g.carbon_index.tolist(), x.tolist(), strict=True))
        for g, x in zip(graphs, chunks, strict=True)
    ]


def errors(data, preds):
    totals = defaultdict(list)
    for r, ppm in zip(data, preds, strict=True):
        mol = Chem.MolFromSmiles(r["smiles"])
        size = "small" if r["heavy"] <= 10 else "medium" if r["heavy"] <= 20 else "large"
        for i, v in ppm.items():
            if r["ppm"][i] is not None:
                err = abs(v - r["ppm"][i])
                for label in ("all", size, carbon_type(mol.GetAtomWithIdx(i))):
                    totals[label].append(err)
    return {k: dict(n=len(v), mae=mean(v)) for k, v in totals.items()}


def coverage():
    counts = Counter()
    hits = Counter()
    for r in rows("train"):
        for ids, k in groups(Chem.MolFromSmiles(r["smiles"])):
            lo, hi = WINDOWS[k]
            for i in ids:
                v = r["ppm"][i]
                if v is not None:
                    counts[k] += 1
                    hits[k] += int(lo <= v <= hi)
    return {k: [hits[k], counts[k]] for k in WINDOWS}


def calibrate(data, preds):
    # Recover known shift assignments from validation molecules. Collapse identical ppm
    # observations; score only labelled classes on feasible two-slot problems.
    samples = []
    for r, ppm in zip(data, preds, strict=True):
        g = [(ids, k) for ids, k in groups(Chem.MolFromSmiles(r["smiles"])) if r["ppm"][ids[0]] is not None]
        actual = [r["ppm"][ids[0]] for ids, _ in g]
        if max(Counter(actual).values()) <= 2:
            samples.append((resonances(g, ppm), sorted(set(actual)), actual))
    trials = []
    for margin, t, d, m in product((0, 5), (100, 50, 150), (4, 2, 6), (100, 50, 150)):
        w = {k: [lo - margin, hi + margin] for k, (lo, hi) in WINDOWS.items()}
        p = Penalties(t, d, m)
        hits = 0
        for pred, obs, actual in samples:
            idx, _ = assignment(pred, obs, p, w)
            hits += sum(obs[j] == v for j, v in zip(idx, actual, strict=True))
        trials.append((hits, w, p))
    hits, w, p = max(trials, key=lambda x: x[0])
    return dict(
        windows=w,
        penalties=asdict(p),
        correct=hits,
        total=sum(len(a) for _, _, a in samples),
        molecules=len(samples),
        trials=len(trials),
        default_correct=trials[0][0],
    )


def freeze():
    data, graphs = observations("val")
    hashes = {}
    validation = {}
    manifest = json.loads((DATA / "manifest.json").read_text())
    for name in RUNS:
        path = FULL / name / "run.json"
        r = json.loads(path.read_text())
        cfg = r["settings"]
        if (
            cfg["mode"] != "train"
            or f"{cfg['loss']}-{cfg['seed']}" != name
            or r["dataset_sha256"] != manifest["dataset_sha256"]
        ):
            raise ValueError(name)
        val = errors(data, predictions(name, graphs))["all"]["mae"]
        if not isclose(val, r["best_mae"], abs_tol=1e-5):
            raise ValueError("validation replay mismatch")
        validation[name] = val
        hashes[name] = dict(run=digest(path), checkpoint=r["checkpoint_sha256"])
    loss = min(("huber", "l1"), key=lambda k: mean(v for n, v in validation.items() if n.startswith(k)))
    chosen = min((n for n in RUNS if n.startswith(loss)), key=validation.get)
    write(
        LOCK,
        dict(
            chosen=chosen,
            hashes=hashes,
            validation=validation,
            manifest=digest(DATA / "manifest.json"),
            train_window_hits=coverage(),
            matching=calibrate(data, predictions(chosen, graphs)),
        ),
    )


def verify():
    lock = json.loads(LOCK.read_text())
    if digest(DATA / "manifest.json") != lock["manifest"]:
        raise ValueError("manifest changed")
    for name in RUNS:
        h = lock["hashes"][name]
        if digest(FULL / name / "run.json") != h["run"] or digest(FULL / name / "best.pt") != h["checkpoint"]:
            raise ValueError(f"{name} changed")
    return lock


def passes(metrics):
    return all(metrics[k]["mae"] <= 3 and metrics[k]["n"] > 0 for k in ("C=X", "sp2_quaternary"))


def assess():
    lock = verify()
    data, graphs = observations("test")
    results = {n: errors(data, predictions(n, graphs)) for n in RUNS}
    summary = {}
    for loss in ("huber", "l1"):
        summary[loss] = {}
        for k in results[lock["chosen"]]:
            values = [v[k]["mae"] for n, v in results.items() if n.startswith(loss)]
            summary[loss][k] = dict(mean=mean(values), sd=stdev(values))
    write(
        RESULT, dict(freeze=digest(LOCK), runs=results, summary=summary, gate=passes(results[lock["chosen"]]))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "assess"])
    {"freeze": freeze, "assess": assess}[parser.parse_args().stage]()
