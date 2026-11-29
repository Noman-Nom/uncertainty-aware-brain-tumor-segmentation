# 0003. Tracer bullet: rationale

## Context

Step 4 left a tested data layer (`common/data.py`, `metrics.py`, `model.py`, `seed.py`, `runlog.py`, `stats.py`, `cache.py`), our own audit (1,251 cases, 1,133 patients, one 240 x 240 x 155 grid at 1 mm) and a committed patient split. Nothing yet trains a model, predicts, measures uncertainty or writes a table. Spec 0002 deferred `common/training.py` to this step on purpose.

The thesis question (RQ2 to RQ4) depends on a chain of steps where one silent mistake would invalidate everything later. Examples: TTA without the flip back, a threshold applied before averaging, a test case read during development, an AUROC dominated by easy background voxels. Each mistake is cheap to catch on 5 cases and expensive to catch after a full Kaggle run.

Two constraints shape the work. The laptop GPU has 4 GB (ADR 0002), and the AI never runs long jobs: it runs fast gates and prints the slow commands for you. So the run has to finish in minutes, and the fast tests must cover the logic with no data and no GPU.

The kickoff prompt (Step 5) asks for: a tiny U-Net trained for a few iterations, single pass and flip TTA (T = 8, flip back before averaging, with a toy volume test), Dice, an uncertainty map, one AUROC, one table in `writing/tables/`, a tracer PDF, a `check_*.py` and a determinism test.

## Options considered

### Option 1: thin full thread S0 to S9, reusable pieces in `common/` (chosen)

One `run_tracer.py` calls new small functions in `common/` (`training.py`, `uncertainty.py`, error detection in `metrics.py`) plus the Step 4 layer. Every stage runs once at the smallest useful size.

**Pros**:
- Every stage is wired before it carries weight; Steps 6 and 7 thicken the same functions.
- Honours the rule that experiments share code only through `common/`.

**Cons**:
- More code in this step than the bare minimum, and some functions (`confidence_gap`, variance) are built before anything reports them.

### Option 2: stop the tracer at S5 (Dice only), add uncertainty in Step 7

Train, predict single pass, compute Dice, make the table. TTA, entropy and AUROC come later.

**Pros**:
- Smallest change; the run is even faster.

**Cons**:
- The riskiest logic (flip back, averaging before threshold, the neighbourhood) would first run during the real experiment. That defeats the reason for a tracer bullet.
- The kickoff explicitly asks for TTA, an uncertainty map and an AUROC.

### Option 3: one self contained tracer script, no new `common/` modules

All logic lives in `experiments/0002-tracer-bullet/run_tracer.py`.

**Pros**:
- One file to read; no shared API to design yet.

**Cons**:
- Steps 6 and 7 would have to copy it, because experiments may not import each other. Copies drift, and a fixed bug stays in the other copy.

## Rationale

Option 1 fits the forces in Context. The chain of silent mistakes is the main risk, so the tracer runs the parts most likely to be wrong (flip back, averaging order, neighbourhood, AUROC with undefined cases), each with a known answer test that needs no data. The import rule makes Option 3 a source of drift. Option 2 leaves exactly the risky parts unexercised.

The sizes are chosen for the 10 minute budget, not taken from anywhere. These are a tiny network (channels 8 to 64), 64^3 patches, 150 steps, 3 + 2 cases and `num_workers=0`. Two val patients are the smallest number that still gives a paired difference, which exercises the S9 path. One would leave the paired line empty. Timepoint 0 only keeps one case per patient, so the patient averaging rule (decided in Step 1) has nothing to do yet. Step 7 builds and tests it.

### AI defaults (you may override any of them)

Recorded under the rule that the AI takes the recommended option and lists it (`AGENTS.md`, 2026-11-29).

| # | Choice | Why | Runner up |
|---|---|---|---|
| 1 | `common/training.py` ported stripped from qarar-research 62caa5e now (not written fresh) | spec 0002 decision 1 (accepted) says Step 5 ports it stripped with a CPU toy test; Step 6 reuses it | write it fresh, or keep the loop inside `run_tracer.py` |
| 2 | 3 train + 2 val, timepoint 0 | scope says about 5 cases; 2 val gives a paired line | 4 + 1 |
| 3 | channels (8, 16, 32, 64), 64^3, 150 steps, AMP | minutes on 4 GB; the model size is Step 6's decision | 96^3, 300 steps |
| 4 | augmentation on (the existing recipe) | the same code path Step 6 trains with | none |
| 5 | cosine lr over the run | proposal names cosine; costs nothing | constant |
| 6 | no validation during training, `last.pt` only | no model selection in a tracer | val every 50 steps |
| 7 | entropy in nats, eps 1e-6 | proposal formula; natural log is the SciPy default | log base 2 |
| 8 | Euclidean ball, radius 5 voxels | a ball means "within 5 voxels" literally; radius fixed in Step 1 | cube (`binary_dilation`) |
| 9 | one WT neighbourhood per mode, from that mode's prediction | the proposal's wording; provisional, Step 7 decides | shared neighbourhood |
| 10 | own rank based AUROC | scikit learn is not installed and would need an ADR | add scikit learn |
| 11 | streamed TTA mean and variance | holds 2 maps, not 8 | store 8 maps |
| 12 | GPU compare gates loss (1e-4), Dice and AUROC (1e-3), prints all differences; CPU test exact | some CUDA kernels have no deterministic version, and one boundary voxel moves HD95 by 1 mm or more | exact on GPU, or 1e-6 on everything |
| 13 | map saved for one case, float16, `results/` only | storage budget and the medical data rule | no map file |
| 14 | tracer PDF in `writing/tracer/`, not committed | the table is generated, the data rule applies | add it to the proposal |
| 15 | `/scope` skipped | scope row 2 already exists with "Done when" | run `/scope` first |
| 16 | `/develop` on `feat/tracer-bullet` with a PR | Step 5 is a milestone in `AGENTS.md` | on `main` |
| 17 | cost: one warm up pass, CUDA synchronised timing, TTA never reuses the single pass | first call includes CUDA start up; reuse would understate TTA cost | no warm up |
| 18 | p and CI printed as `n/a` below n = 6 | at n = 2 the exact p cannot go below 0.5, so a printed small p would mislead | print them anyway |
| 19 | memory limit 3500 MiB, checked by `check_tracer.py` only | 4096 could never fail before an out of memory error | 4096 MiB |
| 20 | cross check run on another model (Sonnet), all its fixes applied | the skill recommends it for a Beta feature | skip it |

### Evidence used

- `experiments/common/data.py`: `select_cases`, `Preprocess` keys (`image`, `label`, `wt`, `pixdim`), `_train_recipe` parameters.
- `experiments/common/model.py`: `predict_probs` returns float32 sigmoid probabilities (3, X, Y, Z), with fp16 only inside the model call.
- `experiments/common/metrics.py`: `region_metrics` and `HD95_EMPTY_MM` = 373.13 mm from our audit.
- `experiments/common/stats.py`: `paired_wilcoxon`, `bootstrap_indices`, `bootstrap_ci`.
- `uv.lock`: no scikit learn.
- `.gitignore`: `results/*` and `writing/tables/` are ignored; `writing/figures/` is **not**, so the spec writes no image there.
- Proposal section "Uncertainty estimation" and Table 2: entropy formula, `1 - max(p, 1 - p)` baseline, neighbourhood as the dilated union of predicted and reference WT.

The sibling repo's tracer spec was read for format and rigour only. None of its numbers, sizes or results are used here.
