"""Offline inference only. Never modifies the verifier's status, scores or ordering."""

import hashlib
import json
from pathlib import Path

import torch

from src.rerank.featurize import graph
from src.rerank.model import ShiftGNN
from src.schemas import PeakTable, VerifiedCandidate


class ShiftPredictor:
    def __init__(self, run: Path, device: str = "cpu"):
        meta = json.loads((run / "run.json").read_text())
        with (run / "best.pt").open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != meta["checkpoint_sha256"]:
                raise ValueError("checkpoint hash mismatch")
            f.seek(0)
            saved = torch.load(f, map_location="cpu", weights_only=True)
        if saved["dataset_sha256"] != meta["dataset_sha256"] or saved["mode"] != meta["settings"]["mode"]:
            raise ValueError("checkpoint provenance mismatch")
        self.mode = saved["mode"]
        self.device = device
        self.model = ShiftGNN(**saved["config"])
        self.model.load_state_dict(saved["model"])
        self.model.to(device).eval()

    @torch.inference_mode()
    def predict(self, smiles: str, solvent: str | None = None) -> dict[int, float]:
        """Keys are zero-based heavy-atom indices for the supplied SMILES."""
        g = graph(smiles, solvent).to(self.device)
        ppm = self.model(g)
        if not ppm.isfinite().all():
            raise ValueError("non-finite prediction")
        return dict(zip(g.carbon_index.tolist(), ppm.tolist(), strict=True))

    def predict_candidate(self, candidate: VerifiedCandidate, table: PeakTable) -> dict[int, float]:
        return self.predict(candidate.candidate.smiles, table.solvent)
