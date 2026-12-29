import json
from importlib.util import find_spec

import pytest

if find_spec("torch") is None:
    pytest.skip("requires the ml extra", allow_module_level=True)
else:
    import torch

    from bench.gnn import train
    from bench.gnn.build_dataset import digest
    from src.processing.normalize import normalize_peaklist
    from src.rerank.featurize import graph
    from src.rerank.inference import ShiftPredictor
    from src.schemas import Candidate
    from src.verify.verifier import verify_candidates
    from tests.prompting.helpers import aspirin_request


def tiny_dataset(root):
    rows = [
        {"smiles": "CCO", "ppm": [20, None, None], "solvent": "D2O"},
        {"smiles": "CCC", "ppm": [12, 22, 12], "solvent": "unknown"},
    ]
    meta = {"hashes": {}, "splits": {}, "dataset_sha256": "fixture"}
    for split, row in zip(["train", "val"], rows, strict=True):
        p = root / f"{split}.jsonl"
        p.write_text(json.dumps(row) + "\n")
        meta["hashes"][split] = digest(p)
        meta["splits"][split] = {"total": 1}
    (root / "manifest.json").write_text(json.dumps(meta))
    return meta


def test_no_test_split_and_verify_hash(tmp_path):
    meta = tiny_dataset(tmp_path)
    with pytest.raises(ValueError, match="only permits"):
        train.load_split(tmp_path, "test", meta)
    (tmp_path / "train.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        train.load_split(tmp_path, "train", meta)


@pytest.mark.parametrize("loss", ["l1", "huber"])
def test_fit_and_verify_candidate(tmp_path, loss):
    meta = tiny_dataset(tmp_path)
    run = tmp_path / "run"
    args = train.arguments(
        ["smoke", "--data", str(tmp_path), "--out", str(run), "--loss", loss, "--epochs", "3"]
    )
    result = train.fit(args)
    assert result["best_mae"] == min(r["val_mae"] for r in result["history"])
    assert result["history"][-1]["lr"] < args.lr
    predictor = ShiftPredictor(run)
    assert predictor.mode == "smoke"
    val = train.load_split(tmp_path, "val", meta)
    assert train.evaluate(predictor.model, train.DataLoader(val), "cpu") == pytest.approx(result["best_mae"])
    req = aspirin_request()
    table = normalize_peaklist(req.peaks, req.context)
    cand = Candidate(
        rank=1, smiles="CC(=O)Oc1ccccc1C(=O)O", rationale="fixture", assignments=[], confidence=0.9
    )
    verified = verify_candidates(table, [cand], req.context)[0]
    before = verified.model_dump()
    shifts = predictor.predict_candidate(verified, table)
    assert verified.model_dump() == before
    assert len(shifts) == 9 and shifts == predictor.predict(cand.smiles, "DMSO-d6")
    with pytest.raises(FileExistsError):
        train.fit(args)
    (run / "best.pt").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="hash mismatch"):
        ShiftPredictor(run)


def test_stopping_preserves_best_epoch(tmp_path, monkeypatch):
    tiny_dataset(tmp_path)
    args = train.arguments(
        [
            "smoke",
            "--data",
            str(tmp_path),
            "--out",
            str(tmp_path / "stop"),
            "--epochs",
            "6",
            "--patience",
            "2",
        ]
    )
    scores = iter([9.0, 5.0, 6.0, 7.0])
    monkeypatch.setattr(train, "evaluate", lambda *_: next(scores))
    result = train.fit(args)
    assert result["best_epoch"] == 1 and len(result["history"]) == 3


def test_masked_mae_weights_atoms():
    class Zero(torch.nn.Module):
        def forward(self, g):
            return torch.zeros_like(g.y)

    loader = train.DataLoader([graph("CC", ppm=[3, None]), graph("CC", ppm=[6, 9])], batch_size=1)
    assert train.evaluate(Zero(), loader, "cpu") == 6
