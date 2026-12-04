# ruff: noqa: E402, E501
"""V05 and solvent-/water-/reference-tagged peaks: before/after measurement (offline; no model call).

Re-verifies, with the verifier as it is now, (a) the TRUE structure of every experience-memory case, (b) every wrong
candidate the service has returned (memory collect, memory eval arms, the three benchmark result sets), and (d) the
five named cases, each against the peak table the service built for that molecule. The request is built exactly
as ``bench/memory.py collect`` builds it (``build_request``); the benchmark sets use ``bench.benchmark.request_for``.
Candidates are verified WITHOUT the model's functional-group claims and without model confidence, so scores are the
verifier's alone and identical before and after.

    PYTHONPATH=. .venv/bin/python -m bench.solvent_accounting run OUT.json      # prints the report, writes the data
    PYTHONPATH=. .venv/bin/python -m bench.solvent_accounting compare BEFORE.json AFTER.json

The "before" output is produced by running this same file against the code of the ``experience-memory`` branch.
It makes no network call and never imports the model client.
"""

from __future__ import annotations

import collections
import glob
import json
import sys
from pathlib import Path

from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")
from bench import benchmark as b
from bench import memory as m
from src.prompting import prepare_request
from src.schemas import Candidate
from src.verify.verifier import verify_candidate

ROOT = Path(__file__).resolve().parent.parent
NAMED = ("mem-000008", "mem-000078", "mem-000084", "mem-000190", "mem-000197")
BENCH_SETS = ("results", "results_main", "results_unreported")


def verify(table, context, smiles: str) -> dict:
    v = verify_candidate(
        table,
        Candidate(rank=1, smiles=smiles, rationale="re-verification", assignments=[], confidence=0.5),
        context,
        use_model_confidence=False,
    )
    v05 = next((r for r in v.rules if r.rule_id.startswith("V05")), None)
    return {
        "status": v.status,
        "score": v.verifier_score,
        "v05": v05.status.value if v05 else None,
        "v05_msg": v05.message if v05 else None,
        "v05_tagged": (v05.evidence or {}).get("tagged_peaks_needed") if v05 else None,
        "not_pass": [
            f"{r.rule_id.split('_')[0]}:{r.status.value}:{r.severity}"
            for r in v.rules
            if r.status.value in ("fail", "warn")
        ],
    }


def tagged_peaks(table) -> list[dict]:
    """1H peaks tagged solvent / water / reference with an integral (what V05 may need)."""
    return [
        {"id": p.id, "ppm": p.shift_ppm, "role": p.role.value, "integral": p.integral}
        for p in table.peaks
        if p.nucleus.value == "1H"
        and p.role.value in ("solvent", "water", "reference")
        and p.integral is not None
    ]


def build_memory_requests() -> tuple[dict, dict, dict]:
    """id -> (row, table, context) for every collect row and every MEM-EVAL row; plus failures and request hashes."""
    large = m.load_large()
    collect_ids = sorted(Path(f).stem for f in glob.glob(str(m.COLLECT_DIR / "*.json")))
    rows = {r["id"]: r for r in m.resolve_rows(large, collect_ids)}
    rows.update({r["id"]: r for r in m.eval_rows() if r["id"] not in rows})
    recs = m.read_sd_records({i: r["pool"] for i, r in rows.items()})
    out, failed, hashes = {}, {}, {}
    for i, row in rows.items():
        try:
            _, _, table, prompt, context = m.build_request(row, recs.get(i))
        except Exception as e:  # noqa: BLE001 - reported
            failed[i] = f"{type(e).__name__}: {e}"
            continue
        out[i] = (row, table, context)
        hashes[i] = m.request_hash(prompt)
    return out, failed, hashes


def build_bench_requests() -> dict:
    out = {}
    for d in BENCH_SETS:
        for r in json.loads((ROOT / "bench" / d / "selection.json").read_text())["records"]:
            try:
                req, _ = b.request_for(r)
                table, _, context = prepare_request(req)
            except Exception as e:  # noqa: BLE001 - reported
                out[(d, r["id"])] = ("failed", f"{type(e).__name__}: {e}")
                continue
            out[(d, r["id"])] = (r, table, context)
    return out


def main_run(out_path: str) -> None:
    mem, failed, hashes = build_memory_requests()
    bench = build_bench_requests()
    data: dict = {"a": {}, "b": [], "d": {}, "failed": dict(failed)}

    # ---- (a) the true structure of every collected memory molecule (the store's 200 cases and the replaced ones)
    cases = {}
    for f in sorted(glob.glob(str(ROOT / "memory" / "cases" / "*.json"))):
        c = json.loads(Path(f).read_text())
        cases[c["provenance"]["source_record_id"]] = c
    stale = 0
    for cpath in sorted(m.COLLECT_DIR.glob("*.json")):
        rid = cpath.stem
        case_id = cases[rid]["case_id"] if rid in cases else None
        if rid not in mem:
            data["a"][rid] = {"case_id": case_id, "error": failed.get(rid, "no request")}
            continue
        row, table, context = mem[rid]
        cf = json.loads(cpath.read_text())
        stale += cf.get("request_sha256") != hashes[rid]
        data["a"][rid] = {
            "case_id": case_id,
            "has_h_table": any(p.nucleus.value == "1H" for p in table.peaks),
            "has_integrals": any(p.nucleus.value == "1H" and p.integral is not None for p in table.peaks),
            "request_matches_collect": cf.get("request_sha256") == hashes[rid],
            "collect_status": cf.get("status"),
            "tagged": tagged_peaks(table),
            "truth": row["smiles"],
            **verify(table, context, row["smiles"]),
        }
    data["a_request_hash_mismatches"] = stale

    # ---- (b) wrong candidates, wherever they were produced
    def add(source: str, rid: str, truth_key: str, cands: list[dict], table, context) -> None:
        for cnd in cands:
            if b.key(cnd["smiles"]) != truth_key:
                data["b"].append(
                    {
                        "source": source,
                        "id": rid,
                        "smiles": cnd["smiles"],
                        "recorded": cnd.get("status"),
                        **verify(table, context, cnd["smiles"]),
                    }
                )

    for f in sorted(glob.glob(str(m.COLLECT_DIR / "*.json"))):
        d = json.loads(Path(f).read_text())
        if d["id"] in mem:
            add("memory/collect", d["id"], m.key_of(d["truth_inchikey"]), d["candidates"], *mem[d["id"]][1:])
    for f in sorted(glob.glob(str(ROOT / "bench" / "memory" / "eval" / "*" / "*.json"))):
        d = json.loads(Path(f).read_text())
        if d["id"] in mem:
            add(
                f"memory/eval/{d['arm']}",
                d["id"],
                m.key_of(d["truth_inchikey"]),
                d["candidates"],
                *mem[d["id"]][1:],
            )
    for s in BENCH_SETS:
        for f in sorted(glob.glob(str(ROOT / "bench" / s / "mol_*.json"))):
            d = json.loads(Path(f).read_text())
            got = bench.get((s, d["id"]))
            if got is None or got[0] == "failed":
                data["failed"][f"{s}/{d['id']}"] = str(got)
                continue
            r, table, context = got
            add(f"bench/{s}", d["id"], m.key_of(r["inchikey"]), d.get("candidates", []), table, context)

    # ---- (d) the five named cases: truth and the wrong proposals, score only
    for cid in NAMED:
        case = next(c for c in cases.values() if c["case_id"] == cid)
        rid = case["provenance"]["source_record_id"]
        row, table, context = mem[rid]
        cf = json.loads((m.COLLECT_DIR / f"{rid}.json").read_text())
        wrong = [
            verify(table, context, c["smiles"])
            | {
                "smiles": c["smiles"],
                "recorded_score": c["score"],
                "recorded_status": c["status"],
                "model_rank": c["model_rank"],
            }
            for c in cf["candidates"]
            if b.key(c["smiles"]) != m.key_of(row["inchikey"])
        ]
        data["d"][cid] = {
            "id": rid,
            "truth": data["a"][rid],
            "wrong": wrong,
            "recorded_all": cf["candidates"],
        }
    Path(out_path).write_text(json.dumps(data, indent=1))
    report(data)


def report(data: dict) -> None:
    a = data["a"]
    built = {k: v for k, v in a.items() if "error" not in v}
    have = {k: v for k, v in built.items() if v["has_integrals"]}
    store = {k: v for k, v in have.items() if v["case_id"]}
    print(
        f"collected molecules: {len(a)}; request built: {len(built)}; 1H peaks listed: "
        f"{sum(v['has_h_table'] for v in built.values())}; with 1H integrals (V05 applies): {len(have)} "
        f"({len(store)} of them store cases); request differs from the collected one: {data['a_request_hash_mismatches']}"
    )
    print(
        "\n(a) TRUE structure, V05 status (molecules with integrals):",
        dict(collections.Counter(v["v05"] for v in have.values())),
    )
    print("    overall status:", dict(collections.Counter(v["status"] for v in have.values())))
    print(
        "    truths hard-rejected by V05:",
        sorted((v["case_id"] or k) for k, v in have.items() if v["v05"] == "fail"),
    )
    print(
        "    truths with V05 WARN naming a tagged peak:",
        sorted((v["case_id"] or k) for k, v in have.items() if v.get("v05_tagged")),
    )
    print(
        "    truths not accepted:",
        {(v["case_id"] or k): v["not_pass"] for k, v in sorted(have.items()) if v["status"] != "accepted"},
    )
    print("\n    per molecule with a tagged 1H peak of >= 0.5 H (V05, overall status, score):")
    for k, v in sorted(have.items()):
        big = [(t["ppm"], t["role"], t["integral"]) for t in v["tagged"] if t["integral"] >= 0.5]
        if big:
            print(
                f"    {v['case_id'] or '(replaced)'} {k} V05={v['v05']} {v['status']} score={v['score']} tagged={big}"
            )
    bb = data["b"]
    print(
        f"\n(b) wrong candidates: {len(bb)} instances; V05 {dict(collections.Counter(x['v05'] for x in bb))}; "
        f"overall {dict(collections.Counter(x['status'] for x in bb))}"
    )
    print(f"    unique (record, SMILES): {len({(x['id'], x['smiles']) for x in bb})}")
    print("\n(c) see bench/verifier_nonbench_solvent_{before,after}_output.txt")
    print("\n(d) named cases (verifier re-verification, no claims; 'recorded' is what the service stored):")
    for cid, d in data["d"].items():
        t = d["truth"]
        print(
            f"  {cid} ({d['id']}): TRUTH V05={t['v05']} status={t['status']} score={t['score']} not_pass={t['not_pass']}"
        )
        for w in d["wrong"]:
            print(
                f"      wrong, model rank {w['model_rank']}: V05={w['v05']} status={w['status']} score={w['score']} "
                f"(recorded {w['recorded_status']} {w['recorded_score']}) {w['smiles']}"
            )


def main_compare(before_path: str, after_path: str) -> None:
    bf, af = json.loads(Path(before_path).read_text()), json.loads(Path(after_path).read_text())
    print("(a) true structures whose result changed (case, record: V05 / overall / score, before -> after):")
    n = 0
    for k, x in sorted(bf["a"].items()):
        y = af["a"][k]
        if x.get("has_integrals") and (x["v05"], x["status"], x["score"]) != (
            y["v05"],
            y["status"],
            y["score"],
        ):
            n += 1
            print(
                f"  {x['case_id'] or '(replaced)'} {k}: V05 {x['v05']} -> {y['v05']}; {x['status']} -> {y['status']}; "
                f"score {x['score']} -> {y['score']}; tagged peaks needed {y.get('v05_tagged')}"
            )
    print(f"  {n} changed")
    pairs = list(zip(bf["b"], af["b"], strict=True))
    assert all((x["source"], x["id"], x["smiles"]) == (y["source"], y["id"], y["smiles"]) for x, y in pairs)
    chg = [
        (x, y) for x, y in pairs if (x["v05"], x["status"], x["score"]) != (y["v05"], y["status"], y["score"])
    ]
    v05 = [(x, y) for x, y in chg if x["v05"] == "fail" and y["v05"] == "warn"]
    acc = [(x, y) for x, y in pairs if x["status"] != "accepted" and y["status"] == "accepted"]

    def uniq(lst):
        return {(x["id"], x["smiles"]): (x, y) for x, y in lst}

    print("\n(b) wrong candidates:")
    print(
        f"  instances {len(pairs)}; changed {len(chg)}; V05 fail -> warn {len(v05)}; "
        f"not accepted -> accepted {len(acc)}"
    )
    print(
        f"  unique (record, SMILES): V05 fail -> warn {len(uniq(v05))}; not accepted -> accepted {len(uniq(acc))}"
    )
    for label, lst in (("V05 fail -> warn", v05), ("not accepted -> accepted", acc)):
        print(f"\n  {label} (unique):")
        for (rid, smi), (x, y) in sorted(uniq(lst).items()):
            srcs = sorted({p["source"] for p, _ in lst if p["id"] == rid and p["smiles"] == smi})
            print(
                f"    {rid} {smi}: V05 {x['v05']} -> {y['v05']}; {x['status']} ({x['score']}) -> "
                f"{y['status']} ({y['score']}); {', '.join(srcs)}; {y['v05_msg'][:120]}"
            )
    other = [(x["id"], x["v05"], y["v05"], x["status"], y["status"]) for x, y in chg if (x, y) not in v05]
    print("\n  other changes:", other)


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "run":
        main_run(sys.argv[2])
    elif len(sys.argv) >= 4 and sys.argv[1] == "compare":
        main_compare(sys.argv[2], sys.argv[3])
    else:
        sys.exit(__doc__)
