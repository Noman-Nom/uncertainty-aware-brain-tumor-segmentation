# Scope: Uncertainty-Aware Brain Tumor Segmentation from Multimodal MRI

Train a compact 3D U-Net on BraTS 2023 GLI and test whether TTA uncertainty finds errors better than single-pass confidence, then show it in a research demo.

**Build approach:** Tracer Bullet.
**Workflow:** Beta (after `/develop`, run `/check verify`, then `/test`). GA for features 7 and 9.

## At a glance

| #  | Feature                               | Phase      | Status      |
| -- | ------------------------------------- | ---------- | ----------- |
| A  | Repo, environment, AI setup           | Foundation | done        |
| B  | Proposal and supervisor-approved RQs  | Foundation | in-progress |
| 1  | Literature map and verified citations | Slice 1    | planned     |
| 2  | Tracer bullet: tiny end to end        | Slice 1    | in-progress |
| 3  | Dataset audit and download notes      | Slice 2    | planned     |
| 4  | Patient-level split and leakage test  | Slice 2    | planned     |
| 5  | Preprocessing and exploration         | Slice 2    | planned     |
| 6  | Compact 3D U-Net baseline (GPU memory test, training) | Slice 3 | in-progress |
| 7  | TTA uncertainty and confidence baseline (GA) | Slice 3 | planned |
| 8  | Error-detection evaluation and statistics (GA) | Slice 3 | planned |

Pipeline stage and experiment folder for each feature: 3 = S0 `0000-data-audit`, 4 = S1 `0001-splits`, 5 = S2 `common/data.py`, 6 = S3 `0003-baseline`, 7 = S4, S5, S8 `0004-uncertainty`, 8 = S6, S7, S9 `0005-error-detection`, 9 = S10 `app/`. Design: `docs/architecture/system-overview.md`.
| 9  | Web demo                              | Slice 4    | planned     |
| 10 | Thesis chapters                       | Slice 5    | planned     |
| 11 | Consistency pass                      | Slice 5    | planned     |
| 12 | Reproducibility package, final build, defence | Slice 5 | planned |

## Slice 1: Literature and the thin thread
Proves the question is worth asking and that one tiny pipeline runs end to end.

### 1. Literature map and verified citations · Beta · planned
**Done when:** every entry in `writing/refs.bib` has a note in `docs/literature/` and is marked verified or removed; the gap paragraph is confirmed with the supervisor.

- [ ] Design it (spec): `/architect literature scope`
- [ ] Build it: `/develop literature map`
- [ ] Review it (fresh model): `/check review`
- [ ] Document it: `/document`

### 2. Tracer bullet: tiny end to end · Beta · in-progress
**Done when:** one script loads about 5 BraTS cases, trains a tiny 3D U-Net for a few steps, runs TTA, and writes one Dice and one AUROC to `results/`, with the same numbers on a second run with the same seed (exact on CPU; within the spec 0003 AC-12 tolerances on GPU).
**Spec:** [0003](../../specs/thesis/0003-tracer-bullet/index.md) · code in `experiments/0002-tracer-bullet/`, `experiments/common/` (training, uncertainty, metrics)

- [x] Design it (spec): `/architect tracer bullet`
- [x] Build it: `/develop tracer bullet`
  - [x] Shared pieces in `common/`: flip TTA and entropy, AUROC and neighbourhood, training loop (AC-2 to AC-5, AC-7)
  - [x] `run_tracer.py` with its synthetic end to end and determinism tests (AC-1 to AC-8, AC-11, AC-12)
  - [x] `make_table.py`, tracer PDF and `check_tracer.py` (AC-9, AC-10, AC-13)
  - [x] Your two GPU runs, compare, table and PDF (AC-2, AC-8, AC-10, AC-12, AC-14)
- [x] Verify it: `/check verify tracer bullet`
- [x] Test it: `/test tracer bullet`
- [x] Review it (fresh model): `/check review`
- [ ] Document it: `/document tracer bullet`

## Slice 3: Baseline and uncertainty
Answers RQ1, then gives Step 7 the one checkpoint that single pass and TTA share.

### 6. Compact 3D U-Net baseline (GPU memory test, training) · Beta · in-progress
**Done when:** a full run on the train split passes `check_baseline.py`, its patch, precision, clip and length come from the rules fixed in spec 0004 (laptop memory test, then a Kaggle pilot), and the validation table for WT, TC and ET (Dice, HD95, patient bootstrap CI) is built by `make_table.py`. The test split is never read.
**Spec:** [0004](../../specs/thesis/0004-baseline/index.md) · code in `experiments/0003-baseline/`, `experiments/common/` (training, model)

- [x] Design it (spec): `/architect baseline`
- [ ] Build it: `/develop baseline`
  - [x] Milestone 1: `Trainer` with no tracer drift, inference precision key, cache script, memory test and its rule; your laptop memory test run (AC-1 to AC-7)
  - [x] Milestone 2: `train.py` with validation, selection, resume and failure handling; evaluate, table, check; your quick GPU run (AC-8 to AC-19)
  - [ ] Milestone 2b (spec update 2026-11-29, task 11a): write `last.pt` before `best.pt`, rebuild `best.pt` from `last.pt` on resume, orphan and best score checks (AC-11, AC-12, AC-18)
  - [ ] Milestone 3: `KAGGLE.md` from measured numbers, Kaggle pilot, length rule, full run, once the three gates are open (AC-10, AC-20, AC-21)
- [ ] Verify it: `/check verify baseline`
- [ ] Test it: `/test baseline`

Later slices are filled in by `/scope` when they start.

## Deferred (decide in the Step 7 analysis spec, before the protocol is frozen)
- S6 neighbourhood: per mode (from each mode's own predicted WT, as the tracer does) or shared between `single` and `tta`. It changes the voxel sets behind the H2 paired AUROC test. `from spec 0003`
- `confidence_gap` (1 - max(p, 1 - p)) and single pass entropy give the same AUROC for a sigmoid output: keep them as one score for AUROC, or drop one. `from spec 0003`
