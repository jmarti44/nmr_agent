"""One-shot fixed-pool experiment. Save the ranks so reporting never requires another run."""

import json
import logging
from dataclasses import dataclass, fields, replace
from math import isfinite
from statistics import mean, median
from time import perf_counter

from rdkit import Chem
from scipy.stats import binomtest

from bench.gnn.assess import FULL, HERE, LOCK, RESULT, passes, verify, write
from bench.gnn.build_dataset import ROOT, digest
from src.analysis import reverify
from src.rerank.inference import ShiftPredictor
from src.rerank.match import INVALID, Penalties, assignment, groups, resonances, sorted_score
from src.schemas import LLMHypothesis, Nucleus, PeakTable, SampleContext

ARMS = ("M0-a", "M0-b", "M200L", "R200L")
TIERS = {"accepted": 0, "flagged": 1, "rejected": 2}
OUTPUT = HERE / "rankings.json"


@dataclass
class Entry:
    key: str
    smiles: str
    status: str
    verifier: float
    confidence: float

    def rules(self):
        return TIERS[self.status], -self.verifier, self.smiles


def merge(pool, item):
    prior = pool.get(item.key)
    if prior:
        confidence = max(item.confidence, prior.confidence)
        item = replace(min(item, prior, key=Entry.rules), confidence=confidence)
    pool[item.key] = item


def pool_for(records):
    pool = {}
    observations = None
    excluded = 0
    for r in records:
        if r.get("first_attempt_error") or not r.get("trace"):
            continue
        t = r["trace"]
        table = PeakTable.model_validate(t["table"])
        spectrum = ([p.shift_ppm for p in table.analyte_peaks(Nucleus.C13)], table.solvent)
        if observations is not None and observations != spectrum:
            raise ValueError(f"different spectra for {r['id']}")
        observations = spectrum
        verified = reverify(
            table,
            SampleContext.model_validate(t["context"]),
            LLMHypothesis.model_validate(t["first"]),
            LLMHypothesis.model_validate(t["repaired"]) if t["repaired"] else None,
        )
        for v in verified:
            if not v.inchikey:
                excluded += 1
                continue
            merge(
                pool,
                Entry(
                    v.inchikey[:14], v.canonical_smiles, v.status, v.verifier_score, v.candidate.confidence
                ),
            )
    return list(pool.values()), observations or ([], None), excluded


def variants(p):
    for field in fields(p):
        for delta in (-0.5, 0.5):
            yield (
                f"{field.name} {delta:+.0%}",
                replace(p, **{field.name: getattr(p, field.name) * (1 + delta)}),
            )


def rank(pool, score, filtered):
    eligible = [e for e in pool if e.status != "rejected"] if filtered else pool
    return [e.key for e in sorted(eligible or pool, key=lambda e: (*score[e.key], e.smiles))]


def compare(b, c):
    if len(b) != len(c) or not b:
        raise ValueError("expected paired outcomes")
    wins = sum(y and not x for x, y in zip(b, c, strict=True))
    losses = sum(x and not y for x, y in zip(b, c, strict=True))
    p = binomtest(wins, wins + losses, 0.5, alternative="two-sided").pvalue if wins + losses else 1.0
    net = wins - losses
    verdict = "Falsified" if net <= 0 else "Supports" if net >= 5 and p < 0.05 else "Inconclusive"
    return dict(wins=wins, losses=losses, ties=len(b) - wins - losses, net=net, p=p, verdict=verdict)


def evaluate_pool(identifier, pool, spectrum, model, params, windows):
    obs, solvent = spectrum
    fallback = bool(pool) and all(e.status == "rejected" for e in pool)
    if fallback:
        logging.warning("All rejected for %s, using the full pool", identifier)
    ranks = {
        "a": [e.key for e in sorted(pool, key=lambda e: (-e.confidence, e.smiles))],
        "b": [e.key for e in sorted(pool, key=Entry.rules)],
    }
    scores, raw, cache = {}, {}, {}
    gaps = 0
    start = perf_counter()
    for e in pool:
        classes = groups(Chem.MolFromSmiles(e.smiles))
        gaps += len(classes) - len(obs) >= 2
        try:
            ppm = model.predict(e.smiles, solvent)
        except ValueError as err:
            if str(err) not in ("expected a single supported molecule", "no carbon atoms"):
                raise
            logging.warning("%s: %s", identifier, err)
            scores[e.key] = raw[e.key] = INVALID
            continue
        pred = resonances(classes, ppm)
        cache[e.key] = pred, ppm
        scores[e.key] = assignment(pred, obs, params, windows)[1]
    ranks["c"] = rank(pool, scores, True)
    ms = (perf_counter() - start) * 1000
    ranks["d"] = rank(pool, scores, False)
    for key, (_, ppm) in cache.items():
        raw[key] = sorted_score(ppm, obs)
    ranks["sorted"] = rank(pool, raw, True)
    for name, p in variants(params):
        varied = {k: assignment(v[0], obs, p, windows)[1] for k, v in cache.items()}
        ranks[name] = rank(pool, {**scores, **varied}, True)
    return dict(
        id=identifier,
        ranks=ranks,
        ms=ms,
        fallback=fallback,
        gaps=gaps,
        invalid=sum(not isfinite(s[0]) for s in scores.values()),
        sorted_invalid=sum(not isfinite(s[0]) for s in raw.values()),
    )


def inputs(main):
    if main:
        folder = ROOT / "bench/results_main"
        selection = json.loads((folder / "selection.json").read_text())["records"]
        for r in selection:
            i = str(r["id"])
            yield i, r["inchikey"][:14], [json.loads((folder / f"mol_{i}.json").read_text())]
    else:
        folder = ROOT / "bench/memory/eval"
        paths = [{p.name for p in (folder / a).glob("*.json")} for a in ARMS]
        if any(files != paths[0] for files in paths):
            raise ValueError("mismatched arm IDs")
        for filename in sorted(paths[0]):
            records = [json.loads((folder / a / filename).read_text()) for a in ARMS]
            truth = records[0]["truth_inchikey"][:14]
            if any(r["truth_inchikey"][:14] != truth or r["id"] + ".json" != filename for r in records):
                raise ValueError("unpaired truth")
            yield records[0]["id"], truth, records


def summarize(rows):
    sizes = [len(r["ranks"]["a"]) for r in rows]
    hits = {arm: [r["truth"] in r["ranks"][arm][:1] for r in rows] for arm in rows[0]["ranks"]}
    scores = {
        arm: [sum(correct), sum(r["truth"] in r["ranks"][arm][:3] for r in rows)]
        for arm, correct in hits.items()
    }
    times = [r["ms"] for r in rows if r["ranks"]["a"]]
    return dict(
        n=len(rows),
        oracle=sum(r["truth"] in r["ranks"]["a"] for r in rows),
        mean_size=mean(sizes),
        empty=sizes.count(0),
        candidates=sum(sizes),
        scores=scores,
        paired=compare(hits["b"], hits["c"]),
        mean_ms=mean(times),
        median_ms=median(times),
        **{k: sum(r[k] for r in rows) for k in ("fallback", "gaps", "invalid", "sorted_invalid", "excluded")},
    )


def run():
    if OUTPUT.exists():
        raise FileExistsError("one-shot result already recorded")
    lock = verify()
    assessment = json.loads(RESULT.read_text())
    if assessment["freeze"] != digest(LOCK) or not passes(assessment["runs"][lock["chosen"]]):
        raise ValueError("freeze or carbon-type gate failed")
    model = ShiftPredictor(FULL / lock["chosen"])
    params = Penalties(**lock["matching"]["penalties"])
    results = {"freeze": digest(LOCK), "assessment": digest(RESULT)}
    for label in ("H-large", "Main"):
        rows = []
        for identifier, truth, records in inputs(label == "Main"):
            pool, spectrum, excluded = pool_for(records)
            row = evaluate_pool(identifier, pool, spectrum, model, params, lock["matching"]["windows"])
            rows.append(dict(**row, truth=truth, excluded=excluded))
        if len({r["id"] for r in rows}) != 50 or len(rows) != 50:
            raise ValueError("expected 50 distinct records")
        results[label] = dict(rows=rows, summary=summarize(rows))
    write(OUTPUT, results)
    for label in ("H-large", "Main"):
        print(label, results[label]["summary"])


if __name__ == "__main__":
    run()
