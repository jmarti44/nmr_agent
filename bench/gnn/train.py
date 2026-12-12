"""Train one run, or use a bounded diagnostic. No code here reads test labels."""

import argparse
import json
import math
import platform
import random
import sys
import time
from pathlib import Path

import scipy
import torch
import torch_geometric
from rdkit import rdBase
from torch import nn
from torch_geometric.loader import DataLoader

from bench.gnn.build_dataset import DATA, digest
from src.rerank.featurize import graph
from src.rerank.model import ShiftGNN


def load_split(directory, split, manifest, limit=None, seed=42):
    if split not in ("train", "val"):
        raise ValueError("training only permits train and val")
    path = directory / f"{split}.jsonl"
    if digest(path) != manifest["hashes"][split]:
        raise ValueError(f"{split} hash mismatch")
    rows = path.read_text().splitlines()
    if len(rows) != manifest["splits"][split]["total"]:
        raise ValueError(f"{split} size mismatch")
    if limit is not None:
        rows = random.Random(seed).sample(rows, min(limit, len(rows)))
    return [graph(row["smiles"], row["solvent"], row["ppm"]) for row in map(json.loads, rows)]


def step(model, batch, criterion, optimizer):
    optimizer.zero_grad(set_to_none=True)
    pred = model(batch)
    target = batch.y
    valid = target.isfinite()
    # Keep tensor shapes static on MPS. A masked entry must have a finite backward path.
    errors = criterion(pred, target.nan_to_num())
    loss = (errors * valid).sum() / valid.sum()
    loss.backward()
    optimizer.step()
    return loss.detach()


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    error = torch.zeros((), device=device)
    total = torch.zeros((), device=device, dtype=torch.long)
    for batch in loader:
        batch = batch.to(device)
        valid = batch.y.isfinite()
        error += ((model(batch) - batch.y.nan_to_num()).abs() * valid).sum()
        total += valid.sum()
    mae = (error / total).item()
    if not math.isfinite(mae):
        raise ValueError("non-finite MAE")
    return mae


def versions():
    return dict(
        python=platform.python_version(),
        torch=str(torch.__version__),
        torch_geometric=torch_geometric.__version__,
        rdkit=rdBase.rdkitVersion,
        scipy=scipy.__version__,
    )


def fit(args):
    torch.manual_seed(args.seed)
    manifest = json.loads((args.data / "manifest.json").read_text())
    overfit = args.mode == "overfit"
    limit = {"overfit": 32, "smoke": 256, "train": None}[args.mode]
    train = load_split(args.data, "train", manifest, limit, args.seed)
    val = train if overfit else load_split(args.data, "val", manifest, 64 if limit else None, args.seed)
    loader = DataLoader(train, batch_size=args.batch_size, shuffle=True)
    validation = DataLoader(val, batch_size=args.batch_size)
    config = dict(hidden=320, dropout=0.0 if overfit else 0.1, solvent_dropout=0.0 if overfit else 0.1)
    model = ShiftGNN(**config).to(args.device)
    criterion = (
        nn.L1Loss(reduction="none") if args.loss == "l1" else nn.SmoothL1Loss(beta=1.0, reduction="none")
    )
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.out / "best.pt"
    metric = "train_mae" if overfit else "val_mae"
    history = []
    meta = dict(
        versions=versions(),
        settings={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        dataset_sha256=manifest["dataset_sha256"],
        config=config,
        train_count=len(train),
        monitor=metric,
        initial_mae=evaluate(model, validation, args.device),
        history=history,
    )
    best = math.inf
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        model.train()
        losses = []
        for batch in loader:
            losses.append(step(model, batch.to(args.device), criterion, opt))
        loss = torch.stack(losses).mean().item()
        if not math.isfinite(loss):
            raise ValueError("non-finite training loss")
        mae = evaluate(model, validation, args.device)
        history.append(
            dict(
                epoch=epoch,
                loss=loss,
                lr=sched.get_last_lr()[0],
                seconds=time.perf_counter() - start,
                **{metric: mae},
            )
        )
        sched.step()
        if mae < best:
            best = mae
            meta.update(best_epoch=epoch, best_mae=best)
            # Overfit is a bounded diagnostic. Keep its best state in RAM to avoid repeated writes.
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if not overfit:
                save_checkpoint(path, state, meta)
        if not overfit or epoch % 100 == 0:
            print(history[-1], flush=True)
        if not overfit and epoch - meta["best_epoch"] >= args.patience:
            break
    save_checkpoint(path, state, meta)
    print(f"{metric}: {meta['initial_mae']:.4f} -> {best:.4f} ppm (epoch {meta['best_epoch']})")
    return meta


def save_checkpoint(path, state, meta):
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "model": state,
            "config": meta["config"],
            "mode": meta["settings"]["mode"],
            "dataset_sha256": meta["dataset_sha256"],
        },
        tmp,
    )
    tmp.replace(path)
    meta["checkpoint_sha256"] = digest(path)
    tmp.write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    tmp.replace(path.parent / "run.json")


def arguments(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("overfit", "smoke", "train"))
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    p.add_argument("--loss", choices=("huber", "l1"), default="huber")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--lr", type=float, default=0.0005)
    args = p.parse_args(argv)
    if args.epochs is None:
        args.epochs = {"overfit": 800, "smoke": 3, "train": 100}[args.mode]
    if min(args.epochs, args.batch_size, args.patience, args.lr) <= 0:
        p.error("positive hyperparameters required")
    return args


if __name__ == "__main__":
    fit(arguments(sys.argv[1:]))
