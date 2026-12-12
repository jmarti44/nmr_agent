"""Bounded CPU/MPS/CUDA benchmark. Run each device in a fresh process."""

import argparse
import json
import math
import platform
import resource
import time
from statistics import median

import torch
from torch_geometric.loader import DataLoader

from bench.gnn.build_dataset import DATA
from bench.gnn.train import evaluate, load_split, step, versions
from src.rerank.model import ShiftGNN


def benchmark(device, batch_size=64):
    torch.manual_seed(42)
    manifest = json.loads((DATA / "manifest.json").read_text())
    start = time.perf_counter()
    train = load_split(DATA, "train", manifest)
    val = load_split(DATA, "val", manifest)
    prep = time.perf_counter() - start
    model = ShiftGNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005)
    criterion = torch.nn.SmoothL1Loss(reduction="none")
    # Different batches per trial. Fewer than one epoch of training in total.
    batches = iter(DataLoader(train, batch_size=batch_size, shuffle=True))
    validation = DataLoader(val[: 8 * batch_size], batch_size=batch_size)

    def timed(n):
        model.train()
        start = time.perf_counter()
        losses = [step(model, next(batches).to(device), criterion, optimizer) for _ in range(n)]
        loss = torch.stack(losses).mean().item()  # device synchronization
        elapsed = time.perf_counter() - start
        if not math.isfinite(loss):
            raise ValueError("non-finite training loss")
        start = time.perf_counter()
        mae = evaluate(model, validation, device)
        seconds = time.perf_counter() - start
        return dict(
            train_s=elapsed,
            val_s=seconds,
            loss=loss,
            subset_mae=mae,
            graphs_s=n * batch_size / elapsed,
            estimated_epoch_s=elapsed * math.ceil(len(train) / batch_size) / n
            + seconds * math.ceil(len(val) / batch_size) / len(validation),
        )

    timed(6)
    trials = [timed(48) for _ in range(3)]
    epoch = median(t["estimated_epoch_s"] for t in trials)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(
        device=device,
        platform=platform.platform(),
        versions=versions(),
        threads=torch.get_num_threads(),
        batch_size=batch_size,
        dataset_sha256=manifest["dataset_sha256"],
        trials=trials,
        prep_s=prep,
        median_epoch_s=epoch,
        peak_rss_mib=rss / (1024**2 if platform.system() == "Darwin" else 1024),
        mps_driver_end_mib=torch.mps.driver_allocated_memory() / 2**20 if device == "mps" else None,
        six_runs_minutes={n: 6 * (epoch * n + prep) / 60 for n in (30, 60, 100)},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=["cpu", "mps", "cuda"])
    print(json.dumps(benchmark(**vars(parser.parse_args())), indent=2))
