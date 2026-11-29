# 0002. Compute budget: laptop first, cloud GPU only by a later decision

**Date**: 2026-11-25
**Status**: Proposed (the human decides; nothing is set up)

## Summary

All development, tests, the tracer bullet and the GPU memory test run on the laptop (4 GB VRAM). Full training on about 875 training cases (70 % of 1,251) and TTA inference with 8 passes on about 190 test cases may be too slow there. If the memory test or a timed pilot shows that, we may move full runs to a free cloud GPU (Kaggle) by **accepting this ADR or a revision of it**, not by hand.

## Context

- Hardware rule in `AGENTS.md`: everything must fit the laptop unless an ADR says otherwise.
- RQ5 measures the cost of TTA on a 4 GB GPU. So **cost numbers for RQ5 must come from the laptop** even if training runs elsewhere. Otherwise RQ5 answers a different question.
- A sibling thesis in the same lab already trains on Kaggle. Both theses may use one Kaggle account, and then the free weekly GPU quota is **shared**. Confirm which account each thesis uses before planning runs, so one thesis does not starve the other.
- Not measured yet: epoch time on the laptop, peak memory at each patch size, TTA time per case.

## Decision (proposed)

1. Laptop for: code, fast tests, tracer bullet, GPU memory test, pilot timing, and every RQ5 cost measurement.
2. After the pilot timing, write the measured numbers here and decide:
   - laptop is enough, or
   - full training and test inference move to Kaggle, with the same code, seed, config and `run.json`, and with the GPU type recorded per run.
3. Checkpoints are trained in one place per run. A run is never split across machines without a resume test.

## Consequences
- Every `run.json` records the GPU name and driver.
- The thesis states where training ran and where cost was measured.
- If Kaggle is used: data terms for uploading BraTS to Kaggle must be checked first (`data/DATA.md`), and the Kaggle dataset stays private.
