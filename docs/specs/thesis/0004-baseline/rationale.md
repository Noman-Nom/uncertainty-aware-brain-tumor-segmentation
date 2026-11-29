# 0004. Baseline: rationale

## Context

RQ1 asks how well a compact 3D U-Net segments WT, TC and ET on held out patients, reported with confidence intervals and no target fixed in advance. Step 7 then compares single pass and TTA from **one** checkpoint, so this model is the base of every later number. Its errors are the thing RQ2 to RQ4 try to detect.

Forces:
- **Hardware**: a Quadro T2000 Max-Q with 4 GB. `AGENTS.md` says everything must fit it unless an ADR says otherwise. ADR 0002 moves full training to Kaggle but keeps every RQ5 cost number on the laptop. So the model and its inference must fit 4 GB even though training may not run there.
- **Proposal**: residual 3D U-Net, base width 16 to 24, instance norm, patches "initially 64^3 to 96^3, final size set by a GPU memory test", batch 1, mixed precision "(tested for stability)", AdamW with a cosine schedule, Dice plus cross entropy, checkpoints chosen by validation Dice, at least three seeds if compute allows.
- **Protocol**: thresholds and model selection use validation only; the test split is never read before the prereg tag (Step 7).
- **Compute**: one Kaggle session lasts at most 12 hours, and the weekly GPU quota is shared with the sibling thesis. No BraTS upload until the data terms are confirmed.
- **Unknowns**: the patch size that fits, whether fp16 is stable for this model, the seconds per iteration on either GPU, and the cache size. None of them has been measured for this model. The tracer (spec 0003) used a tiny 8 to 64 channel model at 64^3 and says nothing about them.
- **Our own data**: 886 train cases (797 patients), 184 val cases (168 patients, all with timepoint 000), 33 cases with an empty ET in the audit.

## Options considered

### Option 1: thin experiment folder on a resumable `Trainer` in `common/`, a disk cache, and rules fixed before measurement (chosen)

The loop, resume and failure handling live in `common/training.py`. `experiments/0003-baseline/` holds only the scripts. Patch, precision, clip and length come from rules written in the spec, filled from a laptop memory test.

- Pro: Step 7 reuses the same loop and cache. The rules can be defended as fixed in advance. Resume protects Kaggle hours.
- Pro: it thickens what the tracer built (`train_loop`, `_train_recipe`, `predict_probs`, `common/cache.py`) instead of starting again.
- Con: more code and three milestones before the first full run.
- Con: the refactor of `train_loop` could change the tracer; a drift test is needed (AC-2).

### Option 2: train straight from raw NIfTI with an in memory cache

Reuse the tracer's `CacheDataset` over the raw files; no disk cache script.

- Pro: less code; no cache folder, hash or verify step.
- Con: 886 cases held in RAM as float32 need far more memory than a Kaggle session has, and without the cache, every step decodes 5 gzip NIfTI files, which starves the GPU on Kaggle's few CPU cores.
- Con: the preprocessing is redone on every run, so a cache hash cannot prove two runs saw the same inputs.

### Option 3: adopt nnU-Net as the baseline

Use the self configuring nnU-Net pipeline for planning, training and inference.

- Pro: a strong, well known baseline; it picks patch and batch itself.
- Con: a new framework needs an ADR (`AGENTS.md`), and its default 3D model is far from "compact, a few million parameters" and not planned for 4 GB.
- Con: TTA and single pass would run inside nnU-Net's own inference, which makes the matched, same checkpoint comparison in Step 7 harder to control and to time for RQ5.

## Rationale

Option 1 fits the forces. The unknowns are hardware facts, and the only honest way to set them is to measure them under a rule written beforehand. That rule then becomes a sentence in the methods chapter. A shared `Trainer` follows the experiments convention (share code only through `common/`) and lets Step 7 load `best.pt` with no new training code. Resume is required by ADR 0002 decision 6 and by the 12 hour session limit. Option 2 is cheaper in code but fails on Kaggle memory and input speed. Option 3 is a stronger model but a different study: it removes the control over inference that RQ2 to RQ5 depend on.

### AI defaults (you may override any of them)

1. **Spec only in this chat.** The full build is three milestones. Following the Step 5 pattern, the spec goes on `main` first and the build follows in later chats. Reason: one milestone per chat (`AGENTS.md`).
2. **No questions asked.** The recommended pick was taken at every design point (rule set by you 2026-11-29).
3. **Width 16, not 24.** 4,810,074 parameters against 10,816,514 at width 24 (both counted with MONAI 1.6.2). The proposal says "a few million". A narrower model leaves memory for a larger patch on 4 GB and makes each of the 8 TTA passes cheaper (RQ5).
4. **Patch candidates 64, 96, 128.** 64 and 96 are the proposal's range. 128 is the upper candidate, kept in case it fits, because larger patches give more context per step. All are multiples of 16, as 4 stride 2 levels need.
5. **Memory limit 3,500 MiB**, the same as spec 0003, so about 500 MiB of the 4 GB stays free for the display and the CUDA context.
6. **Inference probe on a full 240 x 240 x 155 grid**, not the largest real crop. It needs no full val cache on the laptop and is an upper bound for every crop.
7. **Precision rule: fp16 first if it fits and is stable, else float32.** The proposal names mixed precision and asks for a stability test, so the memory test is that test. "Stable" means 0 non finite losses and at most 5 GradScaler skipped steps in steps 51 to 200. Steps 1 to 50 are not counted, because GradScaler starts at scale 2^16 and backs off a few times before it settles, which says nothing about the model. The rule prefers fp16 at a smaller patch over float32 at a larger one: fp16 runs each step faster and in less memory, so it buys more iterations inside the AC-10 budget, and the proposal names mixed precision. A 200 step test cannot rule out a late overflow; AC-13 makes such a failure loud and resumable, and the next step is a float32 run.
8. **Inference in float32 for RQ1** (`[infer] amp = false`). The reported Dice and HD95 then do not depend on fp16 rounding. RQ5 precision is left to Step 7, with both measured here.
9. **Gradient clip from our own measurement**: `ceil(2 x the 95th percentile unscaled norm)` over steps 51 to 200. It clips only spikes, not normal steps, and it comes from training data, never validation. Known limit: 200 early steps on 16 cases may not show later norms; since the clip only guards against spikes, a value that is a little off costs little. Runner up: a fixed value with no measurement (simpler, but it would be a number with no source of our own).
10. **Warm up over `iterations / 50` (2 %)**, then cosine. AdamW's second moment estimate is noisy in the first steps, and with fp16 those are the steps where overflow is likeliest. 2 % is short enough to cost almost no training.
11. **lr 1e-3, weight decay 1e-5**: the values our tracer config already uses (spec 0003). There is no evidence yet to change them, and changing them on validation results would be tuning.
12. **All 886 train cases, both timepoints.** Each timepoint is a separate scan with its own mask, and the split already keeps both timepoints of a patient on one side. Runner up: timepoint 000 only (797), which weights each patient once.
13. **Selection on the 168 timepoint 000 val cases**, one per patient, so no patient counts twice in the score. The table still scores all 184 and averages per patient (the Step 1 S9 rule).
14. **Training length rule: largest multiple of 5,000 between 20,000 and 50,000 whose whole session fits 11 hours.** The session sum counts the measured cache build, training, 10 val points and 30 minutes of setup and evaluation, which leaves 1 hour of the 12 hour limit as margin. If even 20,000 does not fit, the rule steps down a patch before the design goes back to `/architect`, because a slow GPU is a predictable case, not a design failure. The 20,000 floor is about 22 passes over the 886 cases, which is the least we accept as a trained baseline. The 50,000 cap stops the quota going to one run.
15. **10 validation points**, a fixed count, so the selection grain is the same whatever length the rule picks.
16. **Sanity floor `best_score > 0.50`**: a pipeline check (a broken loader or label map gives a score far below it), not a target. It is written before any number is seen.
17. **Orphan `best.pt` kept, not deleted** on resume. A crash between the `best.pt` and `last.pt` writes would otherwise lose the best weights. `last.pt` is also written every 1,000 iterations, so an early crash (before the first val point) can resume too.
17a. **Keep `best.pt` selection, not the final checkpoint.** The proposal says checkpoints are chosen by validation Dice. With a cosine schedule to 0 the final one is often best anyway; `final_score` in `run.json` shows the gap. Selection and the RQ1 table use the same val data, so the table is a development number (its caption says so) and the test number comes only in Step 7.
17b. **A non finite loss fails the run, never skipped.** Skipping would hide a numeric fault in the very model whose errors RQ2 to RQ4 study. With `checkpoint_every`, the cost is at most 1,000 iterations.
18. **Seed 2026**, the project seed (split and tracer). More seeds only after the first run's hours are known.
19. **Child process per memory test combination**, so an OOM leaves no fragmented memory behind and each peak is clean.
20. **References level none.** No `(basis: ...)` tags; the reasons are in this file.
21. **No new tool, no ADR.** Everything uses the installed stack (ADR 0001).

22. **Cross check applied.** The design was cross checked by another model (Sonnet, read only, 2026-11-29). It raised 27 items: 26 were applied as written above and in `index.md` (the main ones: NaN sensitivity and precision allowed, the gradient norm is always unscaled, inference is gated in float32 with training state freed, the train cases must be `train` and the val cases `val` with disjoint patients, the loss terms come from `make_loss(terms=True)`, the budget counts the whole session, the laptop file is the one authority, `last.pt` every 1,000 iterations, SIGTERM, determinism flags in the memory test, quick run values pinned). One item was wrong and needed no change: `tests/test_common_model.py` does exist.

#### Spec update 2026-11-29 (`/architect baseline: quick run invariants and the orphan best reset`)

23. **The invariants are checked on the config file, before `--quick`.** The first draft said `val_every x 10 = iterations` held "for the quick values alike", but AC-14 pins quick at 200 and 100, which is 2 val points. The milestone 2 build found it. Two quick val points are enough for a plumbing check, and 10 would cost 5 more val passes on the laptop for nothing. So the 10 point rule is a rule on the full run's file, checked before the override. Runner up: quick `val_every = 20` (10 points), rejected because it makes every quick run slower with no gain.
24. **`--quick` also skips the length rule.** A quick run has no Kaggle pilot, so `timing.kaggle.json` does not exist when you need the laptop check. It still refuses a zero clip and a broken invariant, so a placeholder config can never train.
25. **Write `last.pt` before `best.pt`, and rebuild `best.pt` from `last.pt` on resume.** The first draft wrote `best.pt` before `last.pt`. A crash between the two left a `best.pt` newer than `last.pt` (an orphan), and the earlier best weights were already overwritten. The milestone 2 build then reset the best score, so the chosen checkpoint could score below an earlier val point, against AC-11. With `last.pt` first, `last.pt` at a best point holds exactly the best weights, so the one crash window (after `last.pt`, before `best.pt`) is repaired by copying them, and an orphan cannot arise. AC-11 then holds exactly, with no file kept only for recovery. A found orphan (a hand edit, or a run of the first build) is kept, recorded and fails `check_baseline.py`, so it can never pass silently. Found by the cross check (Sonnet, read only, 2026-11-29). Runner up: keep the old order and save the previous best as `best_prev.pt`, restoring it after an orphan (one more file of about 20 MB, more resume branches, and a two crash case still open). Second runner up: one file per val point (10 files, about 200 MB).
26. **Three build defaults written into the spec** so the spec matches the code: the `--quick-iterations` test hook (AC-14), what a quick `evaluate.py` scores (AC-15), and the exact `--structure-only` list (AC-18).

### Evidence used

- MONAI 1.6.2 `UNet` signature: `norm` default `INSTANCE`; parameter counts above (run 2026-11-29 in `$HOME/.venvs/anit-thesis`).
- `data/splits/splits.csv`: train 797 cases at timepoint 000 + 89 at 001; val 168 + 16; test 168 + 13; all 168 val patients have timepoint 000.
- `data/audit-summary.md`: one grid 240 x 240 x 155 at 1 mm; ET empty in 33 cases.
- Sibling `qarar-research` spec 0003 and `KAGGLE.md` at 62caa5e, read for format and tool lessons only (fp16 can overflow in long U-Net runs, a resume path is needed, the tar.bin upload, a private clone needs care). None of its values, numbers or decisions is used here.
