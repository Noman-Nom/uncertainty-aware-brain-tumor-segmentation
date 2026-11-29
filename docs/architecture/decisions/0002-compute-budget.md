# 0002. Compute budget: laptop for development and RQ5 cost, Kaggle for full runs

**Date**: 2026-11-25 (proposed), revised and accepted 2026-11-29
**Status**: Accepted 2026-11-29 by the human, in revised form (kickoff Step 1: "Kaggle for full runs now"). The 2026-11-25 draft said "laptop first, Kaggle only by a later decision"; the human chose to name Kaggle now instead.

## Summary

Code, tests, the tracer bullet, the GPU memory test, pilot timing and every RQ5 cost number run on the laptop (4 GB VRAM). Full training (about 70 % of the 1,251 case folders; the exact count comes from our audit) and full TTA inference with 8 passes run on a Kaggle GPU, with the same code, seed, config and `run.json`.

## Context

- Hardware rule in `AGENTS.md`: everything must fit the laptop unless an ADR says otherwise. This ADR is that exception, for full runs only.
- RQ5 measures the cost of TTA on a 4 GB GPU. So **cost numbers for RQ5 must come from the laptop** even though training runs on Kaggle. Otherwise RQ5 answers a different question.
- The Kaggle account and its free weekly GPU quota are **shared** with the sibling thesis `qarar-research`. The sibling reported using about 30 h a week. That is the sibling's own report, not measured here.
- Not measured yet: epoch time on the laptop and on Kaggle, peak memory at each patch size, TTA time per case.

## Decision

1. Laptop for: code, fast tests, tracer bullet, GPU memory test, pilot timing, and every RQ5 cost measurement.
2. Kaggle for: full training and full TTA inference (validation and the single test run).
3. Pilot timing (laptop and Kaggle) is written into this ADR once measured, so the GPU-hour plan rests on our own numbers.
4. Before each Kaggle run, the AI states the expected GPU hours, and the human checks them against the shared quota.
5. Each Kaggle run has a `KAGGLE.md` runbook that pins the git commit, and `run.json` records the GPU name and driver.
6. A checkpoint is trained in one place per run. A run is never split across machines without a resume test.

## Gate

**No BraTS data goes to Kaggle until the data-use terms are confirmed in `data/DATA.md`.** On 2026-11-29 those terms are "to confirm" (Step 1, decision 6). A private Kaggle copy made for the sibling already exists on the shared account. Whether this thesis may use it is part of the same question.

## Consequences
- Every `run.json` records the GPU name and driver.
- The thesis states where training ran and where cost was measured.
- The Kaggle dataset stays private.
- Kaggle runs compete with the sibling's runs for one weekly quota, so the two plans must be coordinated.

## Pilot timing

### Laptop (measured 2026-11-29 by the human, spec 0004 AC-5 to AC-7)
- Run `results/0003-baseline/memory_test/20261129-183230-113b0698/` (committed copy `experiments/0003-baseline/memory_test.laptop.json`), commit 2f4e638, Quadro T2000 with Max-Q Design, driver 580.178.04, the baseline model (4,810,074 parameters), 16 cached train cases, 200 steps per combination. About 15 minutes in all.
- Rule AC-6 picked **patch 128, amp** (fallback patches 96, 64), `grad_clip` 2 (ceil of 2 x the p95 unscaled norm 0.768). All 6 combinations fit and were stable: 0 non finite losses, 0 skipped steps in steps 51 to 200.
- Peak reserved memory, training: 158 / 168 MiB (64 amp / fp32), 298 / 396 MiB (96), 534 / 648 MiB (128). Float32 inference on the full 240 x 240 x 155 grid: 432, 488 and 634 MiB. All far below the 3,500 MiB limit.
- Seconds per training iteration (steps 51 to 200): 0.118 / 0.136 (64 amp / fp32), 0.232 / 0.277 (96), 0.417 / 0.610 (128). Cache: 1.202 s per case.
- Projected laptop hours for a 30,000 iteration planning run with 10 validation points (AC-7, planning only): 3.9 (64 amp), 4.1 (96 amp), **5.2 (128 amp)**, 6.8 (128 fp32).
- Inference cost per full grid case at patch 128 (inputs for Step 7, RQ5; not a result yet): single pass 3.78 s fp32 and 1.76 s fp16; 8 flip TTA 32.5 s fp32 and 16.4 s fp16.

### Kaggle
Not measured yet. The `memory_test.py --timing-only --patch 128 --precision amp` pilot sets the training length (AC-10). Runbook: `experiments/0003-baseline/KAGGLE.md` (written 2026-11-30): Session A (pilot) on a T4, then an AI commit with `timing.kaggle.json` and the rule's `iterations`, then Session B (full run, at most 11 projected hours). The pilot's numbers and the session projection go here after Session A.

