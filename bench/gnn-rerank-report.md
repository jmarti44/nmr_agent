# NMR-Agent v2 · offline isomer reranking

**2026-12-12 · Supports the preregistered comparison. Keep model confidence as the stronger baseline.**
On 50 large molecules, adding the ¹³C predictor to the verifier improved top-1 from 12 to 24.
Ranking the same proposals by their highest model confidence identified 31. The experiment provides
evidence for the GNN over rules alone. It gives no reason to replace the existing production ranking.

## Primary result

All arms used the same 207 distinct molecule–candidate pairs pooled from four saved runs. Each
molecule contributes once, including all timeouts and generation misses. Correctness uses the first
14 InChIKey characters. Top-3 means any correct result among up to three returned structures.

| Ranking | Top-1 | Top-3 |
|---|---:|---:|
| a · Model confidence | 31/50 (62%) | 33/50 (66%) |
| b · Rules only | 12/50 (24%) | 26/50 (52%) |
| c · Rules filter then GNN | 24/50 (48%) | 30/50 (60%) |
| d · GNN alone | 23/50 (46%) | 31/50 (62%) |
| c with plain sorted raw shifts | 16/50 (32%) | 28/50 (56%) |

**Paired c versus b.** 13 wins, 1 loss, 11 both correct, 25 both wrong. Net +12/50
(+24 percentage points). Exact two-sided McNemar p = 0.0018310546875 on 14 discordant
pairs. Both required conditions hold (net ≥ 5 and p < 0.05). The single loss was record
20000382. In 36 of 50 pools the top two rules candidates tied on status and verifier score,
leaving canonical SMILES to decide first place. This makes rules alone a weak comparator.
Against model confidence, c gained one correct first answer and lost eight, a descriptive
comparison outside the primary hypothesis.

**Ceiling.** The truth appeared in 33/50 pools. Seven were empty and ten contained only
wrong proposals. Mean size was 4.14 across all 50. Among the 33 recoverable cases, c got
24 first and a got 31. Pooled performance depends on four proposal runs per sample.
The [original single-run comparison](memory/eval/compare.txt) reports own-order top-1
28/50 and 29/50 for M0-a and M0-b (mean 57% on the returned candidate lists). Their historical
service top-1 was 25/50 and 28/50. These single-run figures use different pools and scoring.

## Predictor and guardrails

All six CPU runs trained on 16,372 structures, validated on 2,047, and stopped after 12 epochs
without improvement. [Training setup](gnn/README.md) gives the dataset and diagnostic provenance.
The selected loss minimized mean validation MAE across three seeds. Huber averaged 1.938 ppm
and L1 1.954 ppm. Within Huber the lowest validation MAE was seed 44, epoch 60 (1.865 ppm).
L1 seed 43 had the best individual validation MAE (1.827 ppm). The loss-first selection policy
was set before scaffold testing. No test score informed the choice.

Held-out scaffold test on 2,046 molecules. Units are ppm per labelled carbon. Columns for the
two losses show mean ± sample SD across seeds 42, 43 and 44. C=X means a double bond to a
heteroatom. The quaternary bucket covers remaining sp² carbons without attached H.

| Slice | Labels | Huber 44 | L1 | Huber |
|---|---:|---:|---:|---:|
| Overall | 23,460 | 1.885 | 1.985 ± 0.191 | 1.961 ± 0.128 |
| ≤10 heavy atoms | 3,325 | 1.693 | 1.715 ± 0.258 | 1.761 ± 0.136 |
| 11–20 | 9,745 | 1.894 | 1.988 ± 0.172 | 1.959 ± 0.119 |
| >20 | 10,390 | 1.937 | 2.069 ± 0.187 | 2.026 ± 0.134 |
| C=X | 1,795 | **2.631** | 2.780 ± 0.050 | 2.742 ± 0.150 |
| Quaternary sp² | 4,128 | **2.547** | 2.859 ± 0.329 | 2.641 ± 0.149 |
| Other sp² | 5,656 | 1.500 | 1.648 ± 0.185 | 1.627 ± 0.193 |
| sp³ bonded to heteroatom | 4,274 | 1.831 | 1.924 ± 0.217 | 1.914 ± 0.165 |
| Other sp³ | 7,219 | 1.620 | 1.552 ± 0.138 | 1.630 ± 0.036 |
| sp | 388 | 2.504 | 2.651 ± 0.464 | 2.637 ± 0.178 |

Both required buckets passed the ≤3 ppm gate. The atom-weighted MAE measures assigned shift
prediction. Reranking adds the harder problem of inferring assignments from unassigned peaks.

## Pooling, matching and sensitivity

Replayed all saved first and repair rounds with the corrected V05 verifier. Of 200 H-large
attempts, 167 had traces. Relative to archived statuses and scores, 68 candidate occurrences
changed after prior V05 failures. Every pool used a consistent analyte spectrum. Merge each
connectivity by best status, highest verifier score then canonical SMILES, independently keeping
maximum candidate confidence. Arm b ranks by those rule fields. Arm c excludes rejected candidates,
with full-pool fallback if all rejected (zero occurrences). One proposal without a key was excluded.
One disconnected rejected structure was unscorable and ranked last for d. Both were in 30080339.
The GNN ran locally. No paid calls or additional proposals.

The validation search compared 54 settings on known assignments from 2,022 molecules. It
collapsed equal shifts and excluded 25 cases exceeding two-slot capacity. Correct assignments
increased from 14,451 to 14,483 of 19,603 labelled classes. Ties used the first grid setting.
The frozen windows in ppm are C=X 145–235, sp² 85–175, sp 55–105, sp³ −15–105. Default
training coverage was weakest for sp (1,254/2,359). The matcher averages equivalent carbon
predictions and optimizes total squared error with charges for incompatible type, duplicate use
and missed observations. Divide by predicted class count and take the square root. Break ties
by largest absolute error then canonical SMILES. Ten of 207 candidates had at least two more
predicted classes than observations.

| Arm c, one constant varied | Frozen ppm² | −50% top-1 / top-3 | +50% top-1 / top-3 |
|---|---:|---:|---:|
| Type | 50 | 24 / 30 | 24 / 30 |
| Duplicate | 4 | 24 / 30 | 24 / 30 |
| Missing | 150 | 24 / 30 | 23 / 30 |

Each sensitivity entry uses 50 molecules. No retuning followed. Plain sorted RMSE requires
equal raw lengths. 135/207 candidates had no finite sorted score, with canonical tie-breaking
among invalid scores. Its deficit mixes coverage and assignment effects. Mean/median CPU
latency was 5.43/4.87 ms per nonempty pool, including featurization, prediction for all
candidates, matching and c ranking, excluding trace replay, model load and sensitivity runs.

## Main 50 sanity check

The separate Main set used first-attempt failure accounting (four empty pools). Oracle 37/50.
Top-1 and top-3 counts out of 50 were a 35 and 37, b 15 and 37, c 30 and 37, d 30 and 37,
sorted 19 and 37. The original [service benchmark](report.md) returned 34/50 top-1.
Main is descriptive only. The formal verdict comes exclusively from H-large.

## Evidence

- [Validation freeze](gnn/freeze.json) at commit a7b4de5 includes every run and weight hash.
- [Scaffold assessment](gnn/assessment.json) and [evaluation code](gnn/eval_rerank.py) at 3b337a4 preceded the one-shot ranking run.
- [Saved ranks](gnn/rankings.json) contain per-molecule ordering, timings, sensitivity runs and paired counts. Inspect these for future analysis without rerunning the experiment.
- [NMRShiftDB2 data attribution](NMRSHIFTDB2-NOTICE.md). Model weights and raw derived datasets remain local.
