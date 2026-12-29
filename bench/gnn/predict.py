"""Inspect one saved model on a candidate without calling Claude or changing API behavior."""

import argparse
import json
from pathlib import Path

from src.rerank.inference import ShiftPredictor

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("smiles")
    parser.add_argument("--solvent")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    args = parser.parse_args()
    predictor = ShiftPredictor(args.run, args.device)
    print(
        json.dumps(
            dict(
                mode=predictor.mode,
                warning="Research output only. No accuracy claim.",
                smiles=args.smiles,
                carbon_ppm=predictor.predict(args.smiles, args.solvent),
            ),
            indent=2,
        )
    )
