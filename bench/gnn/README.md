# Offline ¹³C predictor · training handoff

As of 2026-12-12 the model can learn from atom-level shifts and infer from a verified candidate.
Only diagnostic weights exist. No full experiment, test accuracy measurement, ranking or API integration
has occurred. Commands below run from the repository root on Python 3.12.

## Reproduce setup and data

```bash
uv sync --locked --extra ml --group notebook
.venv/bin/python -m pytest -q
.venv/bin/python -m bench.gnn.build_dataset
```

The notebook group is optional. Use the project interpreter directly after syncing so a plain
`uv run` does not remove the extra. The Docker install needs neither optional group.
The gitignored source is `bench/data/nmrshiftdb2/nmrshiftdb2withsignals.sd`.
See [data attribution and license](../NMRSHIFTDB2-NOTICE.md). Keep derived files in
`bench/data/gnn/`. Building rewrites the three JSONL splits and manifest in the chosen output
directory. Use `--out` for a separate rebuild.

**Audit.** Of 58,187 records, 32,875 have experimental carbon spectra. The filters retain 31,056
labelled records. The builder ignores 56 invalid carbon indices and 30 out-of-range shifts.
For each connectivity block the first usable SMILES defines atom order and stereochemistry.
Align later graphs ignoring stereo. Exclude all 27 blocks with incompatible graphs, such as
different bond arrangements that cannot be aligned. Pool symmetric labels within each spectrum
by median, then take the median across spectra. Leave wholly unlabelled classes masked. Mixed
or unsupported solvents become unknown. This loses some local stereo and solvent information.

| SD record / spectrum | Zero-based indices | Recorded ppm | Interpretation |
|---|---|---|---|
| 2189 / 0 | 5, 6 | 23.5, 23.5 | Repeated assignment |
| 2231 / 1 | 4, 7 | missing, 153.9 | One member labelled |
| 19745 / 0 | 16, 22, 28, 34 | 31.6, 31.6, 31.8, missing | Partial |
| 234 / 0 | 12, 14 | 22.6, 33.5 | A topological class can have conflicting observations |

Of 30,245 unique graphs, exact exclusions remove 421 and nonempty Murcko scaffold exclusions
remove a further 9,359. The 986 valid forbidden keys cover stored truths and proposals including
repairs and memory. Two invalid proposal strings have no RDKit graph and are listed in the manifest.
The three structureless benchmark timeouts are covered through selection records. Acyclic graphs
use distinct keys for partitioning. The seed-42 split contains 16,372 train, 2,047 validation and
2,046 test molecules, including 3,140 / 524 / 498 above 20 heavy atoms. A second build reproduced
all files byte for byte. Independent reconstruction of keys and nonempty scaffolds found zero
intersections between splits or with the exclusions.

Dataset SHA-256 (concatenated train, validation, test SHA-256 hex strings in that order)
`387ea0dad8cb176626379c2caeba4410b0e1a430782a4c6e37d800cf16fdc81d`.

## Bounded diagnostics

Choose fresh output paths on repeat runs. Each run writes the best model weights and a JSON
history with versions, configuration, seed, dataset and checkpoint hashes. These weights are
for inference, not optimizer resumption.

```bash
.venv/bin/python -m bench.gnn.train smoke --device mps --loss l1 --out bench/data/gnn/new-smoke
.venv/bin/python -m bench.gnn.train overfit --epochs 3200 --lr 0.00025 --device mps --out bench/data/gnn/new-overfit
.venv/bin/python -m bench.gnn.predict bench/data/gnn/new-smoke 'CC(=O)Oc1ccccc1C(=O)O' --solvent DMSO-d6
.venv/bin/python -m bench.gnn.benchmark cpu
.venv/bin/python -m bench.gnn.benchmark mps
```

The L1 smoke run used 256 train and 64 validation molecules for three epochs. Subset validation
MAE went from 48.60 to 21.75 ppm. The Huber overfit diagnostic disabled both dropouts and
memorized a fixed batch of 32 molecules. Training MAE fell from 52.54 to 0.710 ppm at the
best of 800 steps and to 0.0931 ppm with the longer schedule above. The latter checkpoint
reloaded on CPU gave 397 labelled carbons and a worst error of 2.04 ppm. This tests fit and
portability only. For existing objects, use `ShiftPredictor(run_dir).predict_candidate(verified, table)`
from `src.rerank.inference`. Output keys refer to heavy-atom indices in the input SMILES order.
The function leaves verifier scores, status and ranks unchanged.

## Hardware decision

Use the Mac mini CPU first. No hosted GPU is necessary at this measured workload. Colab was
not benchmarked. The two-thread CPU was faster and used less process memory than MPS.
Measured on Apple M6, 16 GiB, Python 3.12.16, torch 2.15.0, PyG 2.8.1, RDKit 2026.03.6,
SciPy 1.18.1. Batch 64, seed 42, 1,316,801 parameters. Each fresh process loaded the full
train and validation graphs, warmed up six training steps, then timed three trials each with
48 distinct training batches and eight validation batches. Reading the scalar synchronizes
the device. The estimated epoch scales those times to 256 train and 32 validation batches.

| Device | Median train graphs/s | Peak process RSS | Estimated epoch | Six × 30 epochs | Six × 60 | Six × 100 |
|---|---:|---:|---:|---:|---:|---:|
| CPU | 4,006 | 734 MiB | 4.26 s | 13 min | 26 min | 43 min |
| MPS | 2,118 | 1,796 MiB | 7.97 s | 24 min | 48 min | 80 min |

Projections include graph preparation (~4.7 s/run), exclude checkpoint I/O, and assume steady
throughput. Early stopping and sustained thermal load can change elapsed time. MPS driver
allocation at the end was 578 MiB. Do not add it to process RSS. Raw diagnostics on the mini
are `bench/data/gnn/{cpu,mps}.json`.

## After approval only

For the planned six runs, fix the seeds before starting (suggested 42, 43, 44) and use
both `l1` and `huber` for each seed. Example of **one** future command:

```bash
.venv/bin/python -m bench.gnn.train train --device cpu --seed 42 --loss huber --out bench/data/gnn/full/huber-42
```

Defaults are 100 epochs maximum, patience 12, AdamW at 0.0005 with cosine decay. Huber uses
SmoothL1 beta 1 ppm. Select on validation only. For a later Colab comparison, transfer a pinned
checkout, the manifest and the train and validation files, install the locked ML extra with uv
and run the same module with `--device cuda`, `--data` and a persistent `--out`. No test split
is required by training. Do not start H-large evaluation before the separate error analysis,
validation-only freeze and carbon-type gate defined in SPEC-v2.
