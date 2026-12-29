# NMR-Agent

[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![RDKit](https://img.shields.io/badge/RDKit-Chemistry_Verifier-1f6feb)](https://www.rdkit.org/)
[![Tests](https://img.shields.io/badge/tests-591_core_passing-2ea44f)](#testing)
[![License: MITNC-1.1](https://img.shields.io/badge/license-MITNC--1.1-red.svg)](LICENSE)

**NMR-Agent** is a containerized FastAPI microservice for **1D ¹H/¹³C NMR molecular structure elucidation** of small organic molecules. It pairs bounded structured-output LLM hypothesis generation with deterministic **RDKit** chemistry verification — turning raw spectra or peak lists into ranked, auditable candidate structures.

The service checks proposed structures against 11 chemistry rules, then ranks them using verifier scores and model confidence. If no candidate is accepted and the call budget permits, it requests one repair round.

**[Offline ¹³C shift prediction](#4-offline-isomer-reranking)** uses a PyTorch graph neural network trained from scratch. It achieved **1.885 ppm** mean absolute error on held-out molecular scaffolds. On 50 large molecules, the GNN improved top-1 accuracy over rules alone, while model confidence gave the strongest ranking. The FastAPI service runs without PyTorch.

---

## Evaluation

NMR-Agent separates **online runtime verification** (11 deterministic RDKit rules `V01–V11` inside the request path with no answer key) from **offline evaluation** (a `bench/` harness grading outputs against held-out NMRShiftDB2 ground truth across four studies).

### 1. Ground-Truth Benchmarks (`NMRShiftDB2`, 90 Frozen-Seed Molecules)
Evaluated with **Claude Opus 5.5** (`effort="high"`) given experimental ¹H/¹³C shifts, molecular formula, and solvent across 3 non-overlapping frozen-seed sets ([full report](bench/report.md)):

| Benchmark Set | Service Top-1 (as run) | Service Top-3 | Model-Only Top-1 (Round 1) | Post-Fix Rescore | Notes |
|---|---:|---:|---:|---:|---|
| **Main (50)** | **34 / 50 (68%)** | **37 / 50 (74%)** | 35 / 50 (70%) | 35 / 50 (70%) | 95% Wilson CI: `54–79%` · Post-hoc Morgan Tanimoto: **`0.774`** |
| **Unreported-Solvent (20)** | 18 / 20 (90%) | 19 / 20 (95%) | 19 / 20 (95%) | 19 / 20 (95%) | Easier sample (no molecule >15 heavy atoms); solvent withheld |
| **Pilot (20)** | 13 / 20 (65%) | 15 / 20 (75%) | 15 / 20 (75%) | 14 / 20 (70%) | Predates the `≥2` missing-¹³C exclusion filter |

- **Accuracy by Molecule Size (Main 50, Top-1):** **`12/12`** (≤10 heavy atoms) · **`19/24`** (11–20) · **`3/14`** (>20). The accuracy cliff occurs on large, ring-rich natural-product-like scaffolds.
- **Cost & Latency:** **`~$0.09 / molecule`** (`$7.48` across all 90) · **`42 s` mean** on Main 50 (static ~5.3k-token prompt prefix cached across calls).

### 2. Verifier Ablation & Error-Driven Calibration
- **Component Ablation (Full Pipeline vs. Model-Only):** Scoring saved Round-1 outputs without verifier re-ranking or Round-2 repair yields **`35/50` (70%)** Top-1 (`37/50` Top-3) vs. **`34/50`** as run (**`35/50`** post-fix). Of the **`7`** repair rounds triggered on Main 50, **`0`** flipped a miss into a Top-1 hit. Deterministic verification guarantees formula/spectral consistency and an auditable rule ledger, not Top-1 accuracy lift.
- **Miss Audit (Main 50, 16 misses):** `9` never proposed by the model · `4` timeouts at the 120 s limit (`3` no answer, `1` answered only on rerun) · `3` proposed but not ranked #1. Mean post-hoc Tanimoto across all 16 misses is `0.292`.
- **Isomer-Tie Bottleneck & Leak-Free Rule Fixes:** Across all Main-50 candidates, **`31` correct and `71` wrong structures** passed all 11 rules — broad textbook shift ranges (`V08`/`V09`) cannot separate constitutional isomers without predicted-vs-observed shift scoring. Re-deriving shift tables excluding all benchmark molecules (validated on **`756`** held-out NMRShiftDB2 records) and fixing a `V05` solvent-window mismatch (`restorable_tagged_peaks`, merged to `main`) cut ground-truth false hard-rejections from **`23 → 0`**.

### 3. Preregistered Controlled Experiment — Episodic Memory (`H-large`, Falsified)
> **Branch note:** The retrieval code and experiment harness live on [`experience-memory`](https://github.com/jmarti44/nmr_agent/tree/experience-memory). This checkout includes the saved traces and memory cases for offline evaluation and training exclusions.

To test whether retrieving similar past molecules improves accuracy past the >20 heavy-atom cliff, we ran a **preregistered 4-arm controlled experiment** on 50 unseen large molecules using a leakage-checked 200-case episodic memory store ([full report](https://github.com/jmarti44/nmr_agent/blob/experience-memory/bench/memory-report.md)):

| Arm | Strategy | Mean Tanimoto (`S`) | Top-1 | Top-3 | Verdict |
|---|---|---:|---:|---:|---|
| `M0-a` / `M0-b` | No memory (duplicate noise runs) | `0.652` / `0.684` (`N = 0.032`) | 25/50 · 28/50 | 30/50 · 32/50 | Baseline |
| **`M200L`** | Top-3 retrieved by spectral similarity | **`0.663`** (`Δ = −0.006`) | 28/50 | 32/50 | **Falsified** (`p = 0.87`, bar `+0.05`) |
| `R200L` | 3 random cases from same store | `0.657` | 27/50 | 33/50 | Control |

The change in similarity was smaller than the difference between two no-memory runs. The API does not retrieve past cases.

### 4. Offline isomer reranking

**Can predicted carbon shifts distinguish isomers that pass the same chemistry checks?** We pooled four saved runs per H-large molecule, removed duplicate structures by InChIKey connectivity and replayed the corrected verifier. All methods ranked candidates from the same 50 pools. This measures reranking separately from the single-run service benchmark.

| Ranking method | Top-1 | Top-3 |
|---|---:|---:|
| Highest model confidence per structure | **31/50 (62%)** | **33/50 (66%)** |
| RDKit status, then verifier score | 12/50 (24%) | 26/50 (52%) |
| RDKit rejection filter, then GNN | 24/50 (48%) | 30/50 (60%) |
| GNN alone | 23/50 (46%) | 31/50 (62%) |

The filtered GNN gained 13 correct first answers and lost one against rules alone (**+24 percentage points**, exact two-sided McNemar *p* = 0.00183). The rules left the leading candidates tied in 36 pools, so canonical SMILES often decided first place. Against model confidence, the filtered GNN gained one and lost eight. **Production ranking remains unchanged.**

Only **33/50** pools contained the correct structure. Seven were empty and ten contained only incorrect proposals. Even a perfect reranker would miss those 17 molecules.

[Full experiment report](bench/gnn-rerank-report.md) · [Saved per-molecule rankings](bench/gnn/rankings.json) · [Training and reproduction guide](bench/gnn/README.md)

---

## Architecture & Data Flow

### FastAPI request path

```mermaid
flowchart TB
  IN[1. Ingest: JSON peaklist / JCAMP-DX / Bruker zip] --> SAFE[Pre-parse Safety & Upload Limits]
  SAFE -->|raw spectrum| PROC[2. Signal Processing: nmrglue + NumPy/SciPy]
  SAFE -->|JSON peaklist skips Step 2| NORM[3. Peak Normalization -> Immutable PeakTable]
  PROC -->|raw peaks| NORM
  NORM --> PROMPT[4. Plaintext Render + Hash-Locked Cached Prefix]
  PROMPT --> LLM[5. Claude Opus 5.5 -> Strict JSON LLMHypothesis]
  LLM --> SAN[6. Sanitize IDs, Ranges & Formulas]
  SAN --> VER[7. Deterministic RDKit Verifier V01-V11]
  NORM --> VER
  VER -.->|0 candidates accepted: 1x bounded repair| LLM
  VER --> RESP[8. Rank 0.85 Verifier + 0.15 Model -> AnalysisResponse]

  classDef own fill:#d9f2ee,stroke:#0f766e,color:#222
  classDef ext fill:#eceff1,stroke:#607d8b,color:#222
  class IN,SAFE,PROC,NORM,PROMPT,SAN,VER,RESP own
  class LLM ext
```

### Key Design Invariants
- **Single Shared Contract (`PeakTable`):** Normalization tags solvent/water/TMS *non-destructively* (so overlapping analyte signals can be rescued via formula fit), scales ¹H integrals to proton counts, and assigns canonical `1..N` IDs. The exact same `PeakTable` object in memory feeds both the prompt renderer and RDKit.
- **Prompt/Verifier Single Source of Truth:** The ~5.3k-token cached static prefix imports the 25 functional-group SMARTS and ¹H/¹³C shift tables directly from `src/verify/` and is **SHA-256 hash-locked in CI** so prompt instructions and verifier rules cannot drift.
- **Fail-Fast Verification (`V01–V11`):** Rules short-circuit on the first hard failure so the repair prompt receives clean, root-cause diagnostics instead of noisy downstream warnings:

| Bucket | Rules | What It Checks |
|---|---|---|
| **1. Legal Molecule & Formula** | `V01–V04` | Valid neutral SMILES, exact formula match, degree of unsaturation (DoU), monoisotopic exact mass (`±0.003 Da`) |
| **2. Atom & Symmetry Counts** | `V05–V07` | ¹H integral proton accounting (with solvent-overlap rescue), ¹³C symmetry signal count, ¹H environment count |
| **3. Bidirectional Shift Match** | `V08–V09` | Every functional group in the candidate has supporting shift peaks, and every analyte ¹H peak is explained |
| **4. Audit & Dedup** | `V10–V11` | Informational check of rank-1 functional-group claims (never penalizes rank-1), plus 2D InChIKey duplicate merging |

### Offline GNN pipeline

```mermaid
flowchart LR
  A[Candidate SMILES] --> B[RDKit heavy-atom graph]
  B --> C[Six GINEConv layers]
  S[Solvent] --> C
  C --> D[Per-carbon shifts]
  D --> E[Group equivalent carbons]
  E --> F[Peak assignment]
  P[Observed analyte ¹³C peaks] --> F
  F --> R[Rank by penalized RMSE]
```

The [PyTorch Geometric model](src/rerank/model.py) passes messages along bonds between heavy atoms. A solvent embedding conditions the predictions, and a carbon-only readout produces shifts in ppm. The [matcher](src/rerank/match.py) allows two carbon environments to share an observed peak and penalizes overlap, unused peaks and chemically unlikely assignments.

**Training and validation.** We excluded benchmark structures, proposed candidates, memory cases and their nonempty Bemis–Murcko scaffolds before splitting NMRShiftDB2 into 16,372 training, 2,047 validation and 2,046 test molecules. We compared L1 and Huber loss across three seeds each. Huber had the lowest mean validation error. Its best checkpoint was seed 44, epoch 60.

| Held-out test slice | Carbon labels | Mean absolute error |
|---|---:|---:|
| All molecules | 23,460 | 1.885 ppm |
| Molecules with >20 heavy atoms | 10,390 | 1.937 ppm |
| Carbonyl and other C=X carbons | 1,795 | 2.631 ppm |
| Quaternary sp² carbons | 4,128 | 2.547 ppm |

Both required carbon types met the 3 ppm threshold for running the ranking experiment. These errors measure shifts for known atom assignments. Ranking also requires matching predictions to unassigned peaks. The [frozen configuration](bench/gnn/freeze.json) and [per-seed test results](bench/gnn/assessment.json) are tracked. The raw SD export and trained weights are stored separately.

---

## API Endpoints

| Route | Input | Output | Model Call? |
|---|---|---|:-:|
| `POST /v1/analyze` | JSON `peaklist`, or multipart `file` (`.zip` Bruker / `.jdx`) + `metadata` | Ranked verified candidates, `V01–V11` rule ledger, `PeakTable`, warnings, usage & cost | Yes (4-call default budget including retries) |
| `POST /v1/process` | Same as `/v1/analyze` | Normalized `PeakTable` only (inspect peaks & `k_sigma` before spending tokens) | No (`$0`) |
| `POST /v1/verify` | `PeakTable` + candidate SMILES | Deterministic `V01–V11` rule ledger and scores | No (`$0`) |
| `GET /v1/reference/shifts` | — | Chemical-shift, SMARTS, and solvent reference tables with literature sources | No (`$0`) |
| `GET /healthz` | — | Liveness check (lazy-loads RDKit/Anthropic so startup stays light) | No (`$0`) |

### Example Request (`POST /v1/process` — Free, No API Key Required)

```bash
curl -s http://127.0.0.1:8000/v1/process \
  -H "Content-Type: application/json" \
  -d '{
    "input_format": "peaklist",
    "context": { "molecular_formula": "C9H8O4", "solvent": "DMSO-d6", "spectrometer_mhz": 400.13 },
    "peaks": {
      "peaks": [
        { "id": 1, "nucleus": "1H", "shift_ppm": 12.95, "multiplicity": "br", "integral": 1.0 },
        { "id": 2, "nucleus": "1H", "shift_ppm": 7.93, "multiplicity": "dd", "coupling_hz": [7.8, 1.7], "integral": 1.0 },
        { "id": 3, "nucleus": "1H", "shift_ppm": 2.50, "multiplicity": "quint", "integral": 0.4 },
        { "id": 4, "nucleus": "1H", "shift_ppm": 2.26, "multiplicity": "s", "integral": 3.0 }
      ]
    }
  }' | jq .
```

---

## Quick Start

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12 (`uv` will fetch it automatically).

```bash
uv sync
uv run pytest -q                              # Unit & integration tests (no API key needed)
uv run uvicorn src.api.main:app --reload      # Swagger UI at http://127.0.0.1:8000/docs
```

### Docker

```bash
docker build -t nmr-agent .
docker run --rm -e PORT=8080 -e ANTHROPIC_API_KEY="$ANTHROPIC_API_KEY" -p 8080:8080 nmr-agent
curl http://localhost:8080/healthz
```

The container image is ~800 MB uncompressed and runs as a non-root user.

---

## Safety, Cost Controls & Limitations

- **Abuse & Budget Guards (`src/api/guards.py`):** Optional `NMR_AGENT_API_KEY` (`X-API-Key` header), per-IP rate limit (`NMR_AGENT_PER_IP_PER_HOUR`, default `10`), and daily call budget (`NMR_AGENT_DAILY_LLM_BUDGET`, default `100`, reserved before reading the body and settled in `finally`). Counters are in-memory per process.
- **Pre-Parse Upload Hardening (`src/api/limits.py`, `src/ingest/safety.py`):** Streaming body caps (`1 MB` JSON / `25 MB` multipart), zip-bomb & path-traversal limits (≤200 entries, ≤32 MB unpacked, no symlinks/`..`, rejects 2D `ser`), FID point cap (`2^18` complex points), and JCAMP `DUP` expansion pre-scans.
- **Known Limitations:**
  - `accepted` means **consistent with the supplied data**, not proven correct — same-formula isomers can also pass all rules.
  - The ¹³C path from a raw binary FID has not yet been validated on real experimental data.
  - Not yet built: demo mode, async job endpoint, trusted-proxy IP extraction, rate limiting on `/v1/process`, and hosted deployment.

---

## Repository Layout

```text
src/
  api/         FastAPI routes, guards, upload parsing, streaming body limits
  core/        Settings and version/hash constants
  ingest/      Bruker zip & JCAMP-DX parsers + pre-parse safety checks
  processing/  FID/spectrum -> peak table (nmrglue + NumPy/SciPy + pure-Python normalize)
  prompting/   Cached prompt templates and deterministic peak-table rendering
  llm/         Anthropic client, structured-output orchestrator, response sanitizer
  verify/      RDKit chemistry rules (V01-V11), SMARTS, shift/solvent tables, scoring
  rerank/      Optional graph featurizer, GNN, checkpoint inference and peak matching
  schemas.py   All Pydantic request, pipeline, LLMHypothesis, verifier, and response models
tests/         Service and offline research tests, plus 3 opt-in live tests
bench/         Frozen benchmark records, reports and saved H-large traces
  gnn/         Dataset builder, training, scaffold assessment and reranking experiment
memory/        Saved cases for leakage exclusion
```

---

## Testing

The offline suites run without API credentials, training data or model checkpoints. Both exclude three live API tests by default.

| Environment | Command | Offline results |
|---|---|---|
| Core | `uv run --locked pytest -q` | 591 passed, 3 ML-only modules skipped |
| Core + PyTorch and PyG | `uv run --locked --extra ml pytest -q` | 614 passed |

The core suite covers the service, data preparation and peak matching. The ML extra adds graph, gradient, checkpoint, training and ranking tests. The [live tests](tests/llm/test_live.py) require an Anthropic API key and incur charges.

---

## Data Attribution & License

- **Real-data test fixture:** Experiment 10 of *"Wadpressine"* (Ben Bakrim et al., Zenodo [10.5281/zenodo.1233301](https://doi.org/10.5281/zenodo.1233301)), released under **CC-BY 4.0** ([details](tests/fixtures/bruker/wadpressine_1h/README.md)).
- **Benchmark data:** Contains information from **NMRShiftDB2** ([www.nmrshiftdb.org](https://nmrshiftdb.nmr.uni-koeln.de)), made available under the [nmrshiftdb2 Database License](https://nmrshiftdb.nmr.uni-koeln.de/nmrshiftdbhtml/nmrshiftdb2datalicense.txt) ([details](bench/NMRSHIFTDB2-NOTICE.md)).
- **Code license:** [MIT + No Capture (MITNC-1.1)](LICENSE) is a source-available license. It permits commercial use except by excluded parties as defined in Section 2. Third-party datasets retain the licenses listed above.
