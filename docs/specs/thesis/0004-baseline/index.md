# 0004. Baseline: a compact 3D U-Net on the full train split, sized by a laptop memory test and chosen on validation

**Date**: 2026-11-29
**Status**: In Progress
**Scope feature**: row 6, "Compact 3D U-Net baseline (GPU memory test, training)" (`docs/scope/thesis/scope.md`)
**Code folder**: `experiments/0003-baseline/` (pipeline stage S3, answers RQ1)
**Kickoff step**: Step 6
**Numbering**: spec numbers and folder numbers differ on purpose. Spec 0003 is the tracer (folder `0002-tracer-bullet`); this spec 0004 builds folder `0003-baseline`. An `AC-n` here always means this spec unless it says spec 0003.

## Summary

You train the one model that every later number rests on. RQ1 reports its validation Dice and HD95, and Step 7 runs single pass and TTA from its checkpoint. Three things are not known yet: the patch size, the precision (fp16 mixed precision or plain float32) and the training length. So this spec does not guess them. It fixes the rule for each one now, before any measurement, and a memory test on the laptop supplies the numbers. The build comes in three milestones: (1) the cache and the memory test, which you run on the laptop; (2) training with validation, checkpoints and resume, then evaluation and the table; (3) the Kaggle runbook, written only after the timing is measured. The test split is never read.

## Requirements

**User stories**:
- As the researcher, I want one baseline checkpoint trained on all train patients and chosen on validation only, so that RQ1 has an honest answer and Step 7 compares single pass and TTA on the same weights.
- As the researcher, I want the patch size, precision and training length set by a rule written before I measure, so that nobody can say I tuned them to a result.
- As the researcher, I want a long run to survive a crash or a Kaggle session limit, so that GPU hours are not lost.
- As the researcher, I want the memory test to report inference memory and time on the 4 GB laptop too, because RQ5 measures cost on that GPU with this model.

**Acceptance criteria**:

*Milestone 1: cache, training core, memory test*

- **AC-1 (cache)**: `preprocess.py` writes one float16 `<case_id>.npz` per case to `data/processed/0003-baseline/` through `common/cache.py` (`write_case`, `write_manifest`), plus `manifest.csv` and `cache.json`. By default it caches every `train` and `val` case of `data/splits/splits.csv` (886 + 184 = 1,070 cases). `--limit N` caches only the first N sorted case IDs of each named split (for the laptop memory test), and `--splits train` (or `val`, or `train,val`) picks the splits. It **refuses** `test` with exit 2 (the frozen protocol). Files with a matching `preprocess_hash` and sha256 are skipped, so a rerun adds only missing cases. After the first 5 written cases it measures their mean file size, and if `mean * cases still to write * 1.1` is more than the free disk space it stops with exit 2 and prints both numbers. `--verify` rechecks every manifest sha256 and recomputes the first 3 sorted cached cases (any split) in float32 against the cache within `rtol = 1e-3, atol = 2e-3` (float16 rounding); any mismatch gives exit 1. A `cache.json` with a different hash in the folder gives exit 2. Nothing is deleted automatically. `--cache-dir <path>` overrides `[data] cache_dir` (Kaggle puts the cache under `/tmp`), and every other script takes the same flag; the cache hash, not the path, is what runs record and compare. `preprocess.py` prints and writes to `cache.json` the mean seconds per case (`seconds_per_case`), which AC-10 uses.
- **AC-2 (training core)**: `common/training.py` gains a `Trainer` that owns the model, AdamW, the lr schedule, the GradScaler and the iteration count, with `step(batch)`, `state_dict()` and `load_state_dict()`. New behaviour, all off by default: linear warm up (`warmup`, default 0), gradient norm (`track_norm`, default false) and gradient clipping (`grad_clip`, default absent; absent, None or `<= 0` all mean **no clipping**, so the config placeholder 0.0 can never scale every gradient to zero). When `track_norm` is true or `grad_clip > 0`, `step()` calls `scaler.unscale_(opt)` (only when the scaler is enabled) and then `clip_grad_norm_(params, max_norm)`, with `max_norm = grad_clip`, or `inf` when only the norm is wanted, so the returned norm is always the **unscaled** pre clip norm. With both off, `step()` does exactly what `train_loop` does today (no unscale). `step(batch)` returns a dict: `loss`, `dice_loss`, `bce_loss` (from `make_loss(terms=True)`, a new keyword that also returns the two float32 terms; `make_loss()` alone is unchanged), `grad_norm` (or None), `lr` (the one applied at this step) and `skipped` (GradScaler lowered its scale). On a non finite loss `step()` raises `NonFiniteLoss` with a `.failure` dict (AC-13) built inside `step()`. With `warmup = 0` the schedule is exactly today's `CosineAnnealingLR(T_max = iterations)`. With `warmup > 0` iteration i (from 1) uses `lr * i / warmup` for i up to `warmup`, then `lr * 0.5 * (1 + cos(pi * (i - warmup) / (iterations - warmup)))`, so the last step runs at lr 0 (one wasted step, accepted for a clean formula). `train_loop` keeps its signature, output and its 3 column log, and is rebuilt on `Trainer`; the baseline's `train.py` writes its own longer log from the `step()` dict. **No drift for the tracer**: the test keeps a frozen copy of today's `train_loop` inside the test file and runs it and the new one for 3 CPU steps with the tracer config on the same machine; `loss` and `lr` must be equal exactly (`==`), and `train_log.csv` keeps exactly the columns `iteration, loss, lr`. All `tests/test_tracer.py` tests still pass.
- **AC-3 (inference precision is its own setting)**: `common/model.py` `predict_probs` reads `cfg["infer"]["amp"]` when that key exists, else `cfg["train"]["amp"]` as today, so training precision no longer silently sets inference precision. The baseline config sets `[infer] amp = false`: validation, evaluation and the RQ1 table run in float32. Step 7 decides the precision used for RQ5 cost, with both measured here (AC-5).
- **AC-4 (model)**: MONAI `UNet`, 3D, 4 inputs in `MODALITIES` order, 3 sigmoid outputs in `REGIONS` order, channels (16, 32, 64, 128, 256), strides (2, 2, 2, 2), `num_res_units = 2`, MONAI's default norm (instance norm, checked in MONAI 1.6.2). That is 4,810,074 trainable parameters (counted 2026-11-29), which `run.json` and `memory_test.json` record as `n_params`. No new config key for the norm.
- **AC-5 (memory test)**: `memory_test.py` measures every combination of patch size in `PATCH_CANDIDATES = (64, 96, 128)` (cubes, each a multiple of 16 as 4 stride 2 levels need) and precision in (`amp`, `fp32`), 6 combinations, smallest patch first. Each combination runs in **its own child process**, so the peaks are clean and an out of memory error (OOM) in one cannot spoil the next. Each child calls `set_seed(seed)` first, so it runs with the same determinism flags as training (deterministic cuDNN, no benchmark), and its timing matches a real run. Each child sets `[train] patch` and `[infer] roi` to its patch and `[train] amp` to its precision. Per combination: **training phase**, 200 steps with the baseline config, the real `Trainer` and a `monai.data.DataLoader` (4 workers) over the cached `train` cases in the manifest (`iterations = 200`, so the cosine horizon is 200; `warmup = 4`; `track_norm` on and `grad_clip` off, so the raw unscaled norms are seen). Then the optimiser, gradients and loader are freed, `torch.cuda.empty_cache()` and `reset_peak_memory_stats()` run, and the **inference phase** starts. It runs one full volume sliding window prediction (`predict_probs`, `sw_batch_size = 1`, overlap 0.5) and one 8 flip TTA (`tta_probs`) on a full audit grid input of shape (4, 240, 240, 155) (`AUDIT_SHAPE`), random normal values from `numpy.random.default_rng(seed)`, **in float32** (`[infer] amp = false`, the setting the RQ1 numbers use). The same two calls then run again in fp16 and are recorded separately for Step 7. The grid is the largest any crop can be, so the inference numbers are an upper bound. Recorded per combination (field names of `memory_test.csv` and of each combination in `memory_test.json`): `patch`, `precision`, `train_peak_reserved_mib`, `train_peak_allocated_mib`, `s_per_iter` (mean over steps 51 to 200), `data_wait_s` (mean per step), `n_nonfinite`, `n_skipped_51_200`, `grad_norm_median`, `grad_norm_p95`, `grad_norm_max` (over the finite norms of steps 51 to 200; skipped steps with an inf or NaN norm are left out), `infer_fp32_peak_reserved_mib`, `infer_fp32_single_s`, `infer_fp32_tta_s`, `infer_fp16_peak_reserved_mib`, `infer_fp16_single_s`, `infer_fp16_tta_s`, `smi_used_mib` (from `nvidia-smi`, the whole GPU, sampled at the end of each phase, so the CUDA context and display are visible), `gpu_temp_c`, `sm_clock_mhz` (also at the end of each phase, so throttling on the Max-Q shows), `oom` (true or false), `oom_phase` (`train`, `infer_fp32`, `infer_fp16` or null), `fits`, `stable`. One row per combination goes to `memory_test.csv` and the whole result to `memory_test.json` in `results/0003-baseline/memory_test/<run_id>/`, with `n_params`, the GPU name, driver, git commit, config hash and `seconds_per_case` from `cache.json`. A non finite loss in one combination is recorded, not raised, so the test always finishes. `--timing-only --patch <p> --precision <amp|fp32>` runs a single combination and writes `timing.json` instead (the Kaggle pilot, AC-10); it never changes patch, precision or clip.
- **AC-6 (the selection rule, fixed now, before the test runs)**: A combination **fits** when it had no OOM, `train_peak_reserved_mib` is below 3,500 and `infer_fp32_peak_reserved_mib` is below 3,500. A combination is **stable** when `n_nonfinite = 0` and `n_skipped_51_200 <= 5` (skips in steps 1 to 50 are GradScaler finding its scale and are not counted; an fp32 run skips nothing, so for fp32 only `n_nonfinite = 0` matters). The rule picks the **largest patch** that fits and is stable in `amp`, with `amp`. If no patch qualifies in `amp`, it picks the largest patch that fits and is stable in `fp32`, with `fp32`. So the rule prefers amp at a smaller patch over fp32 at a larger one, on purpose (rationale, default 7). The rule also writes `fallback_patches`: the smaller qualifying patches with the same precision, largest first, which AC-10 may step down to. If nothing fits, the result is `FAIL: no candidate fits 4 GB`, and the design goes back to `/architect` (no silent change of width or patch). `memory_test.json` holds `chosen_patch`, `chosen_precision`, the reason for the pick in one line, and `grad_clip_suggested`. That value is `ceil(2 * grad_norm_p95)` at the chosen combination. It is meant to catch spikes only, never the normal step; norms from 200 early steps may not match later training, which the rationale accepts (default 9). The laptop `memory_test.json` is the **only** authority for patch, precision and clip; after your run the AI commits a copy as `experiments/0003-baseline/memory_test.laptop.json` (no patient data, a few KB), so Kaggle reads the same file from the clone. The script prints `PASS: patch <p>, <precision>` or the FAIL line, and exits 0 or 1.
- **AC-7 (laptop projection)**: `memory_test.json` also holds `projected_laptop_hours` for each fitting combination: `(s_per_iter * 30000 + 10 * val_s) / 3600`, where 30,000 is a planning value only and `val_s = 168 * infer_fp32_single_s`. `val_s` is the **one** source of validation time in this spec, here and in AC-10. It is conservative: it uses the full grid, which is larger than any crop, and it leaves out loading. This number is for planning and for ADR 0002's pilot timing. It sets nothing by itself (AC-10 does that).

*Milestone 2: training, validation, resume, evaluation, table*

- **AC-8 (cases)**: training uses every `train` case of the split, both timepoints (886 cases, 797 patients). Validation during training and for selection uses the `val` cases at timepoint 000, one per patient (168 cases). `evaluate.py` scores every `val` case (184). The case lists come from `split_cases(splits_csv, "train", timepoints=[0, 1])` and `split_cases(splits_csv, "val", timepoints=[0])` (the `[data] train_timepoints` and `select_timepoints` keys). Before loading, `train.py` asserts every training case has split `train` (`check_cache(cfg, train, allowed_splits=("train",))`), every selection case has split `val` (`allowed_splits=("val",)`), and the two patient sets (`patient_of`) are disjoint; any failure exits 2. `run.json` lists the train and val case IDs used.
- **AC-9 (training recipe)**: batch size 1; the existing training transform recipe (`_train_recipe`: pad, `RandCropByPosNegLabeld` on the WT mask with pos 1 and neg 1, a flip per axis with p 0.5, brain only intensity scale and shift of 0.1); AdamW with lr 1e-3 and weight decay 1e-5; Dice plus BCE loss in float32 (`make_loss`); `warmup = iterations / 50`; `grad_clip` from AC-6; precision and patch from AC-6; `monai.data.Dataset` over the cache with a `monai.data.DataLoader`, 4 workers, `shuffle = True` and the generator from `set_seed`. The config is written with the AC-6 values after the memory test (a commit), and `train.py` refuses to start (exit 2) when the config's `patch`, `amp` or `grad_clip` differ from the `memory_test.json` given with `--memory-test <path>` (default `experiments/0003-baseline/memory_test.laptop.json`), when `grad_clip` is 0, or when `warmup != iterations // 50` or `val_every * 10 != iterations`. These checks run on the config file as written, before `--quick` replaces any value (AC-14). `--quick` skips the memory test match and the length rule of AC-10 (no Kaggle pilot exists for a quick run); it still refuses a zero `grad_clip`, `roi != patch` and a broken invariant in the file.
- **AC-10 (training length rule, fixed now)**: a pure function `iterations_rule(timing, cache_cases)` in `train.py` gives the full run's `iterations`: the largest multiple of 5,000, from 20,000 to 50,000, whose projected **session** time on the GPU that will train it is at most **11 hours** of the 12 hour Kaggle limit: `cache_cases * seconds_per_case + s_per_iter * iterations + 10 * val_s + 1800` (the 1,800 s covers clone, environment, unpack, verify and evaluation). `s_per_iter` and `val_s` come from `timing.json` of a `--timing-only` pilot on that GPU, at the chosen patch and precision; `seconds_per_case` from the pilot's `cache.json`. The AI commits the pilot's `timing.json` as `experiments/0003-baseline/timing.kaggle.json` (a few KB, no patient data), the default of `--timing`, so the full run in a later session with a fresh clone reads the same file, as with `memory_test.laptop.json`. If 20,000 does not fit, the rule steps down to the next patch in `fallback_patches` (that patch needs its own pilot) and tries again; only when none fits does the plan go back to `/architect`. `val_every = iterations / 10`, so there are always 10 validation points. `train.py --timing <timing.json>` refuses (exit 2) a config whose `iterations` differ from the rule, and `check_baseline.py` checks it again. The chosen number and the projection go into the config comment and ADR 0002 before the run.
- **AC-11 (validation and selection)**: at every `val_every` iterations, `validate()` predicts the 168 selection cases with `predict_probs` and the `[infer]` settings (threshold 0.5, no postprocessing) and computes Dice per case and region with `common/metrics.py` `region_metrics` and its empty mask rules (both empty gives Dice 1, one empty gives Dice 0; the audit found 33 cases with an empty ET, so this rule moves the score). The **selection score** is the mean over WT, TC and ET of the mean Dice over the 168 cases. `best.pt` is written only when the score is strictly higher than every earlier one (a tie keeps the earlier). `run.json` also keeps the last val point's score (`final_score`), so the thesis can say how far the chosen checkpoint is from the last one. `torch.cuda.empty_cache()` runs before and after each val phase. One row per (iteration, case, region) goes to `val_log.csv`. At each val point the writes happen in this order, each through a temp file and rename: `val_log.csv`, then `last.pt`, then `best.pt` (if improved), then `run.json`. So `last.pt` always holds the weights of the newest val point, and `best.pt` can never be newer than `last.pt` (AC-12). `evaluate.py` and Step 7 read only `best.pt`. HD95 is not computed during training (cost); `evaluate.py` computes it.
- **AC-12 (resume)**: `last.pt` is written at each val point and also every `checkpoint_every = 1000` iterations, so a crash costs at most 1,000 iterations. A `checkpoint_every` point that is also a val point is written once, after the val writes. `last.pt` holds the full state: model, optimiser, scheduler, scaler, iteration, best score and its iteration, skipped step count, and the torch, CUDA, NumPy and Python random states. `train.py --resume <run_dir>` restores it, cuts `train_log.csv` and `val_log.csv` back to the restored iteration, rebuilds `val_history` from the kept `val_log.csv` rows (so a crash between the `last.pt` and `run.json` writes loses nothing), rebuilds the loader with its generator seeded from `seed * 100003 + iteration`, and continues. `best.pt` is never deleted by a resume. A crash between the `last.pt` and `best.pt` writes leaves `last.pt` with `best_iteration` equal to its own iteration while `best.pt` is missing or older; the resume then rewrites `best.pt` from `last.pt`'s model (`model`, `iteration`, `config_hash`, `score = best_score`) and records `{"kind": "best_from_last", "iteration": <it>}` in `orphans`, so the selection stays exactly AC-11's. A crash before `last.pt` leaves `best.pt` untouched and needs nothing. A `best.pt` newer than `last.pt` cannot happen with this order; if one is found (a hand edit, or a run from the first milestone 2 build), the resume renames it to `best_orphan_<iteration>.pt`, records `{"kind": "orphan", "file": ..., "iteration": <it>}`, keeps the best score and iteration from `last.pt`, and `check_baseline.py` fails the run (AC-18). `orphans` entries are carried forward across every later resume. The resume deletes stale `*.tmp` files in `checkpoints/`. While training, `train.pid` in the run folder holds the process id and host name; it is removed at exit. Resume is refused (exit 2) when status is `ok`, when `train.pid` names a live process on this host, when the config hash or cache hash differs from `run.json`, or when `last.pt` is missing. A different git commit prints a warning and is recorded. Each resume adds an entry to `run.json` `resumes`. A resumed run is not claimed to be bit identical to an unbroken one.
- **AC-13 (failure handling)**: a non finite loss (checked every step before backward) or a CUDA OOM sets status `failed` with the reason and the iteration and exits 1; Ctrl+C or SIGTERM (Kaggle stops a session with SIGTERM) sets `interrupted` and exits 130. `last.pt` stays usable for `--resume` in each case. A non finite loss is never skipped: a skipped bad step would hide a numeric fault inside the very model whose errors RQ2 to RQ4 study, and with `checkpoint_every` the loss is at most 1,000 iterations. On a non finite loss `run.json` `failure` records (from `step()`'s `.failure` dict) the case IDs, the counts of non finite values in the input and the logits, whether all parameters are finite, the two loss terms (a nan or inf stored as the string `"nan"`, `"inf"` or `"-inf"`), and the grad scale (null with the scaler off). A failed fp16 run is **not** retried in fp16: the documented next step is a new run with `amp = false` (a new config hash), recorded in this spec's Follow-up. GradScaler skipped steps are counted, not failures.
- **AC-14 (run record)**: every run writes `run.json` at once (before setup, as the tracer does after its review) with the common `RUN_KEYS` plus the keys in *run.json keys* below, copies the effective config as `config.toml`, and prints the run folder, config hash, seed and git commit. `--seed N` overrides the seed before hashing. `--quick` sets `iterations = 200`, `val_every = 100`, `warmup = 4`, `checkpoint_every = 100`, uses the cached `train` cases in the manifest (up to 16) and the first 4 cached `val` timepoint 000 cases instead of the full lists, and is always marked `quick: true`. `warmup = iterations // 50` holds for these values; the 10 point rule does not (2 val points), on purpose, which is why AC-9 checks the file before the override. A hidden test hook `--quick-iterations N` (even, at least 50, so the warm up stays above 0 and the scheduler is the real one) scales the quick values for the fast tests only: `val_every = checkpoint_every = N / 2`, `warmup = N // 50`; a real run never sets it.
- **AC-15 (evaluation)**: `evaluate.py --run <dir>` scores `best.pt` on all 184 val cases (a `--quick` run: the val cases of `splits.csv` that the cache holds, both timepoints) and writes `metrics_val.csv` with exactly 184 x 3 = 552 rows for a full run: Dice, HD95 in mm, sensitivity, precision, `gt_empty`, `pred_empty`, with the empty mask rules of `common/metrics.py` (one empty mask gives HD95 = 373.13 mm). No `dice` or `hd95_mm` is NaN. `sensitivity` is NaN when the reference is empty and `precision` when the prediction is empty, as `region_metrics` defines; that is expected. It refuses (exit 1) a run whose status is not `ok` or that has no `best.pt`.
- **AC-16 (table)**: `make_table.py --run <dir>` writes `writing/tables/0003-baseline-val.tex` (ignored by git). It averages a patient's two timepoints first (the Step 1 S9 rule), then reports per region WT, TC, ET over the 168 val patients: Dice mean, median and a 95 % patient bootstrap CI (`common/stats.py` `bootstrap_indices` and `bootstrap_ci`, `[stats] bootstrap_resamples = 1000`, `[stats] bootstrap_seed = 2026`); HD95 mean and median over all patients (penalties included), plus HD95 median over the cases where both masks are non empty, so the 373.13 mm penalty cannot hide the boundary error; sensitivity and precision means with NaN left out (`nanmean`, a patient with NaN at both timepoints counts as NaN), and the number of patients each mean uses; and the counts of `both empty` and `one empty` at **case** level (out of 184). Caption: `Baseline, validation split (development), n = 168 patients, seed <seed>, checkpoint at iteration <best_iteration>. Not a test result.`
- **AC-17 (sanity floor, set now)**: a pipeline check, not a target (RQ1 sets no target Dice). The mean loss over the last 50 iterations must be below the mean over the first 50, and `best_score` must be above 0.50. If either fails, the run is investigated, never retuned on validation until it passes.
- **AC-18 (check script)**: `check_baseline.py <run_dir>` prints `PASS` or `FAIL: <reason>` and exits 0 or 1. It checks: status `ok`; not quick; `iterations` equal to the config; 10 val points; `best_iteration` among them; AC-17; `metrics_val.csv` has 552 rows and no NaN in `dice` or `hd95_mm`; 886 train cases all `train`, 168 selection cases all `val`, disjoint patients; cache hash matches; the run's `patch`, `amp` and `grad_clip` match the `memory_test.json` named in `run.json`; and `iterations` equals `iterations_rule` on the `timing.json` named in `run.json`; and `best_score` equals the highest score in `val_history` (exact equality: both are the same float), `best_iteration` is the first val point with that score (the tie rule of AC-11), `best.pt` holds `best_iteration`, and no `orphans` entry has kind `orphan` (AC-12). `--structure-only` (for quick runs and synthetic runs in tests) keeps the checks on status, iterations against the run's config, the val points, `best_iteration`, the best score check, the checkpoints, the metrics file (3 rows per case, no NaN Dice or HD95, val cases only), the case lists against `splits.csv` and the cache hash; it skips: not quick, 10 val points, AC-17, the full counts (886, 168, 552), the memory test match and the length rule.
- **AC-19 (determinism, CPU)**: two `--quick` runs with the same seed on CPU on a synthetic cache give `loss` and `lr` in `train_log.csv` equal within 1e-6 at every iteration, also with 2 loader workers. A `--seed 2027` quick run records seed 2027 and a different config hash.

*Milestone 3: Kaggle plan*

- **AC-20 (runbook, after the measurement)**: `experiments/0003-baseline/KAGGLE.md` is written only after AC-5 has run on the laptop. It pins the git commit, the data upload as one uncompressed `*.tar.bin` (lesson in `experiments/AGENTS.md`), the cell order (environment, unpack, cache, verify, pilot memory test on the Kaggle GPU, training gated on that pilot, evaluate, table, check), the expected GPU hours from AC-10, the resume steps after a dead session, and exactly which last lines you paste back. It states the three gates in *Blockers* below. No Kaggle run happens while any gate is open.
- **AC-21 (records)**: `experiments/AGENTS.md` maps Step 6 to `0003-baseline` and lists its commands; `docs/whats-built.md`, `context/progress-tracker.md` and ADR 0002's pilot timing are updated in the same change as each milestone.

## Decision

**Chosen option**: Option 1 in [rationale.md](rationale.md): a thin experiment folder on a resumable `Trainer` in `common/`, a float16 disk cache, and every hardware dependent value set by a rule fixed before the memory test.

**Implementation skills**: `pytorch-patterns` (`.claude/skills/pytorch-patterns/`, training loop, AMP, reproducibility, checkpoint state) · `python-testing-patterns` (`.claude/skills/python-testing-patterns/`, CPU fixtures with a synthetic cache).

**Settled choices** (AI defaults, you may override; reasons in [rationale.md](rationale.md)):

| Area | Choice |
|---|---|
| What Step 6 scores | validation only (168 patients). Test untouched |
| Train cases | all 886 `train` cases, both timepoints |
| Selection cases | 168 `val` cases at timepoint 000, one per patient |
| Reported cases | all 184 `val` cases, averaged per patient to 168 in the table |
| Seed | 2026 (`--seed` override); seeds 2027 and 2028 only if the GPU hours allow, decided after the first run |
| Model | MONAI `UNet`, channels (16, 32, 64, 128, 256), strides (2, 2, 2, 2), 2 residual units, instance norm, 4,810,074 parameters |
| Patch | rule AC-6 over 64, 96, 128 |
| Precision (training) | rule AC-6: fp16 mixed precision if it fits and is stable, else float32 |
| Precision (inference) | float32 for validation, evaluation and the RQ1 table (`[infer] amp = false`); Step 7 decides the RQ5 cost precision |
| Loss | Dice plus BCE on logits, equal weight, float32 (unchanged from the tracer) |
| Optimiser | AdamW, lr 1e-3, weight decay 1e-5 |
| Schedule | linear warm up over `iterations / 50`, then cosine to 0 |
| Gradient clip | rule AC-6: `ceil(2 x the 95th percentile unscaled norm)` from the laptop memory test |
| Budget | rule AC-10: largest multiple of 5,000 in 20,000 to 50,000 whose whole session (cache, training, 10 val points, 30 min setup) fits 11 of Kaggle's 12 hours; step down a patch before giving up |
| Val cadence | 10 points, `val_every = iterations / 10`, Dice only |
| Selection | best mean of WT, TC, ET Dice; a tie keeps the earlier |
| Postprocessing | none, threshold 0.5 |
| Inference | sliding window, roi = patch, overlap 0.5, gaussian, `sw_batch_size = 1` |
| Cache | float16 `.npz` in `data/processed/0003-baseline/` (ignored by git) |
| Resume | from `last.pt`, written every 1,000 iterations and at each val point, guarded (AC-12) |
| Where it trains | Kaggle (ADR 0002), once the gates are open; laptop fallback only by a change to ADR 0002 |

## Feature design

**Data model sketch** (every file is ignored by git):

| Artifact | Key | Holds | Relationship |
|---|---|---|---|
| `data/processed/0003-baseline/<case_id>.npz` | case | `image` float16 (4, D, H, W), `label` uint8 raw 0 to 3, `spacing` float32 (3,), `crop_box` int (3, 2) | 1:1 with a `splits.csv` train or val case, 1:1 with a manifest row |
| `data/processed/0003-baseline/manifest.csv` | `case_id` (unique) | `MANIFEST_COLUMNS` of `common/cache.py` | N:1 to `cache.json` |
| `data/processed/0003-baseline/cache.json` | one per folder | `preprocess_hash`, `preprocess_version`, `preprocess`, `git_commit`, `splits`, `n_cases`, `splits_sha256`, `created_utc`, `updated_utc` | read by every script (guard) |
| `results/0003-baseline/memory_test/<run_id>/memory_test.json` | run_id | `combinations` (the AC-5 fields each), `chosen_patch`, `chosen_precision`, `fallback_patches`, `reason`, `grad_clip_suggested`, `projected_laptop_hours`, `n_params`, `gpu`, `driver`, `git_commit`, `config_hash`, `seconds_per_case`, `pass` | 1 per test run |
| `experiments/0003-baseline/memory_test.laptop.json` | one, committed | an exact copy of the laptop `memory_test.json` (no patient data) | the authority for patch, amp, clip (AC-6) |
| `results/0003-baseline/memory_test/<run_id>/timing.json` (committed copy `experiments/0003-baseline/timing.kaggle.json`) | run_id | one combination's AC-5 fields, `gpu`, `driver`, `seconds_per_case`, `git_commit`, `config_hash` | the input of `iterations_rule` (AC-10) |
| `.../memory_test.csv` | (run_id, patch, precision) | one row per combination, the AC-5 fields | N:1 to the json |
| `results/0003-baseline/<run_id>/run.json` | run_id | `RUN_KEYS` plus the keys below | 1 run : 1 seed : 1 cache : 1 memory test |
| `.../config.toml` | run_id | effective config after `--quick` and `--seed` | 1:1 run |
| `.../train_log.csv` | (run, iteration) | `iteration, loss, dice_loss, bce_loss, lr, grad_norm, seconds` | N:1 run |
| `.../val_log.csv` | (run, iteration, case_id, region) | `iteration, case_id, region, dice, gt_empty, pred_empty` | N:1 run |
| `.../train.pid` | run | process id and host name while training; removed at exit | 1:1 run |
| `.../checkpoints/best.pt` | run | model state, `iteration`, `config_hash`, `score` | 1:1 run |
| `.../checkpoints/best_orphan_<iteration>.pt` | run | the `best.pt` fields; only if a resume finds a `best.pt` newer than `last.pt` | 0 or more per run, never deleted, fails `check_baseline.py` (AC-12) |
| `.../checkpoints/last.pt` | run | `best.pt` fields plus optimiser, scheduler, scaler, best score and iteration, skipped steps, the four random states | 1:1 run, overwritten |
| `.../metrics_val.csv` | (run, case_id, region) | `case_id, patient_id, timepoint, region, dice, hd95_mm, sensitivity, precision, gt_empty, pred_empty` | N:1 run, 552 rows |
| `writing/tables/0003-baseline-val.tex` | run | the AC-16 table | 1:1 run |

`run_id = YYYYMMDD-HHMMSS-<first 8 of config hash>` in UTC; a clash gets a `-2` suffix.

**run.json keys** (on top of `RUN_KEYS`, null until known): `quick`, `n_params`, `cache_dir`, `cache_hash`, `memory_test` and `timing` (path and config hash of each), `checkpoint_every`, `train_cases`, `val_cases`, `iterations`, `val_every`, `patch`, `amp`, `grad_clip`, `peak_reserved_mib`, `peak_allocated_mib`, `seconds_per_iteration`, `skipped_steps`, `loss_first_mean`, `loss_last_mean`, `val_history` (per point: `iteration`, `wt`, `tc`, `et`, `score`, `seconds`), `best_iteration`, `best_score`, `final_score`, `failed_iteration`, `failure`, `resumes`, `orphans`.

**State transitions** (`run.json` status): `running` to `ok`, `failed` or `interrupted`. `failed`, `interrupted`, or `running` with no live process can go back to `running` through `--resume`. `ok` is final.

**Interface surface** (command line scripts; all exit 2 on a guard failure before any GPU work):

| Script | Key inputs | Key outputs | Key errors |
|---|---|---|---|
| `preprocess.py` | `--splits train,val`, `--limit N`, `--verify` | cache files | exit 2: `test` asked, disk too small, other hash; exit 1: verify mismatch |
| `memory_test.py` | `--config`, `--out`, `--cache-dir`, `--timing-only --patch <p> --precision <amp\|fp32>`, internal `--one <patch> <precision>` for the child | `memory_test.json` and `.csv`, or `timing.json`; PASS or FAIL | exit 1: nothing fits; exit 2: cache missing |
| `train.py` | `--config`, `--memory-test`, `--timing`, `--cache-dir`, `--seed`, `--quick`, `--resume <dir>`, `--out`, `--device` | run folder | exit 1: failed; 130: interrupted; 2: guard or resume refused |
| `evaluate.py` | `--run <dir>` | `metrics_val.csv` | exit 1: status not ok, no `best.pt` |
| `make_table.py` | `--run <dir>`, `--out` | `.tex` table | exit 1: no `metrics_val.csv` |
| `check_baseline.py` | `<run_dir>`, `--structure-only` | PASS or FAIL | exit 1: any check fails |

**Value sourcing**:

| Action | Value | Source |
|---|---|---|
| memory test | patch candidates | constant `PATCH_CANDIDATES` in `memory_test.py` (this spec) |
| memory test | memory limit 3,500 MiB | this spec (same limit as spec 0003), constant `VRAM_LIMIT_MIB` |
| memory test | inference input shape | `common/metrics.py` `AUDIT_SHAPE` (240, 240, 155), our audit |
| memory test | train cases for the 200 steps | the cached `train` cases in the manifest: the first 16 sorted `train` case IDs (`preprocess.py --splits train --limit 16`) |
| memory test | random inference input | `numpy.random.default_rng(seed)`, standard normal, shape (4, *`AUDIT_SHAPE`) |
| memory test | stability skip limit 5 in steps 51 to 200 | this spec, constant `MAX_SKIPPED` |
| train | patch, amp, grad_clip | the config, which must equal `memory_test.json` (AC-9) |
| train | iterations, val_every | the config, equal to `iterations_rule(timing.json, cache cases)` (AC-10) |
| train | val time `val_s` | `168 * infer_fp32_single_s` from the memory test or pilot (AC-7), the one source |
| train | cache time | `seconds_per_case` in `cache.json` (AC-1) |
| train | cache folder | `--cache-dir`, else `[data] cache_dir` |
| train | warmup | derived: `iterations // 50` |
| train | seed | config `seed`, or `--seed` |
| validate | selection cases | `split_cases(splits_csv, "val", timepoints=[0])` |
| validate | Dice empty rules | `common/metrics.py` `region_metrics` |
| evaluate | HD95 one empty penalty | `common/metrics.py` `HD95_EMPTY_MM` = 373.13 mm (our audit) |
| table | patient of a case | `common/data.py` `patient_of` |
| table | bootstrap resamples and seed | config `[stats]` (1,000, 2026) |
| runbook | GPU hours | AC-10 session projection from the Kaggle pilot's `timing.json` |

**Config** (`experiments/0003-baseline/config.toml`; the values marked *measured* are placeholders the memory test replaces, and `train.py` refuses them until it does):

```toml
seed = 2026

[data]
splits_csv = "data/splits/splits.csv"
cache_dir = "data/processed/0003-baseline"
train_timepoints = [0, 1]
select_timepoints = [0]

[preprocess]
clip_low_pct = 0.0
clip_high_pct = 100.0

[model]
channels = [16, 32, 64, 128, 256]
strides = [2, 2, 2, 2]
num_res_units = 2

[train]
iterations = 30000      # measured: rule AC-10
val_every = 3000        # iterations / 10
warmup = 600            # iterations // 50
patch = [96, 96, 96]    # measured: rule AC-6
amp = true              # measured: rule AC-6
grad_clip = 0.0         # measured: rule AC-6 (0.0 = not set yet; train.py refuses it)
checkpoint_every = 1000
pos = 1
neg = 1
flip_p = 0.5
intensity_scale = 0.1
intensity_shift = 0.1
lr = 1e-3
weight_decay = 1e-5
num_workers = 4

[infer]
roi = [96, 96, 96]      # equal to patch
sw_batch_size = 1
overlap = 0.5
threshold = 0.5
amp = false

[stats]
bootstrap_resamples = 1000
bootstrap_seed = 2026
```

**Key invariants**:
- No `test` case is ever cached, loaded or scored in this experiment.
- `[infer] roi == [train] patch`.
- `val_every * 10 == iterations` and `warmup == iterations // 50` in the config file (the full run). The quick values are fixed by AC-14 instead (2 val points).
- Training cases are all `train`, selection cases all `val`, and their patients disjoint.
- The tracer's `train_log.csv` columns and its lr and loss values do not change.
- Every number in the table comes from `metrics_val.csv` of a run that passed `check_baseline.py`.

**Security model**: no users or services. Medical data rules from `AGENTS.md`: no MRI, mask, cache file or checkpoint in git (`.gitignore` covers `data/processed/*` and `results/*`; CI `repo-safety` blocks `.npz` and `.pt`; the local hook blocks only MRI files); the cache never lives under `BRATS_DATA_DIR` (`assert_writable_output`). No BraTS data goes to Kaggle while the data terms are unconfirmed.

**Configuration required**: none new for milestones 1 and 2 (`BRATS_DATA_DIR` exists). Milestone 3 may need a read only GitHub token stored as a Kaggle Secret, because the repo is private (see *Blockers*).

**Critical test scenarios**:
- Happy path: on a synthetic cache of 6 tiny cases, `train.py --quick --device cpu` finishes `ok`, writes `best.pt` and `last.pt`, then `evaluate.py`, `make_table.py` and `check_baseline.py --structure-only` pass, verifies AC-11, AC-14, AC-15, AC-16, AC-18.
- Resume: a quick run interrupted after its first val point and resumed finishes `ok` with the right iteration count, cut logs, one `resumes` entry, and an orphan `best.pt` renamed, not deleted, verifies AC-12.
- Failure: an injected NaN loss gives `failed`, exit 1, a `failure` object, and a resumable `last.pt`, verifies AC-13.
- Tracer drift: the recorded 3 step tracer losses and lrs match exactly after the change, verifies AC-2.
- Leakage: a `test` case asked of `preprocess.py`, or placed in the train list, gives exit 2, verifies AC-1, AC-8.
- Selection rule: a hand written `memory_test` result table picks the expected patch and precision in each branch (amp wins, amp unstable so fp32, nothing fits), verifies AC-6.
- Determinism: two CPU quick runs with the same seed match within 1e-6, verifies AC-19.

## Blockers (to confirm, work continues around them)

1. **BraTS data terms** (ADR 0002 gate): may this thesis upload BraTS to Kaggle, and may it use the sibling's private tar `brats-gli-train.tar.bin`? To confirm by the human in `data/DATA.md`. Blocks milestone 3 runs only.
2. **Private repo on Kaggle**: an anonymous `git clone` fails on a private repo. Either a fine grained read only GitHub token stored as a Kaggle Secret (recommended, the repo stays private) or making the repo public. Your choice, recorded in `KAGGLE.md`.
3. **Shared Kaggle quota**: the sibling reports about 30 GPU hours a week on the same account. The AC-10 hours go to you before any run, and you check them against the quota.

## Build plan

Tracer Bullet: each milestone thickens the working tracer path and ends in something you can run.

*Milestone 1 (branch `feat/baseline`, PR 1)*
1. [x] Record the tracer's 3 step CPU `loss` and `lr` values in a new test, before touching `training.py`, satisfies **AC-2**
2. [x] Add `Trainer` (warm up, clip, `grad_norm`, state dict) and rebuild `train_loop` on it; the drift test and all tracer tests pass, satisfies **AC-2**
3. [x] `predict_probs` reads `[infer] amp` when present, with a test for both branches, satisfies **AC-3**
4. [x] `config.toml` and `preprocess.py` (`--splits`, `--limit`, `--verify`, disk check, test refusal) with tests on a synthetic raw folder, satisfies **AC-1**, **AC-4**
5. [x] `memory_test.py` with the child process per combination, the selection rule as a pure function with its branch tests, and a CPU smoke test of one tiny combination, satisfies **AC-5**, **AC-6**, **AC-7**
6. [x] You run on the laptop: `preprocess.py --splits train --limit 16`, then `memory_test.py`; paste the last two lines. The AI then commits `memory_test.laptop.json`, fills the config (patch, amp, grad_clip, roi), ADR 0002's laptop pilot timing and the tracker, satisfies **AC-6**, **AC-7**, **AC-21**

*Milestone 2 (branch `feat/baseline-train`, PR 2, stacked on PR 1)*
7. [x] `train.py`: cases and leakage guards, config invariants, `iterations_rule`, run record, validation and selection, the write order, `--quick`, `--seed`, `--cache-dir`, satisfies **AC-8**, **AC-9**, **AC-10**, **AC-11**, **AC-14**
8. [x] Resume (`checkpoint_every`, `train.pid`, `val_history` rebuilt from `val_log.csv`, orphan rule) and failure handling (SIGTERM, `.failure`), satisfies **AC-12**, **AC-13**
9. [x] `evaluate.py`, `make_table.py`, `check_baseline.py`, satisfies **AC-15**, **AC-16**, **AC-17**, **AC-18**
10. [x] Synthetic cache tests: happy path, resume, NaN, leakage, determinism, satisfies **AC-19** and the scenarios above
11. [x] You run one `train.py --quick` on the laptop GPU on the 16 cached cases plus 4 cached val cases, then `check_baseline.py --structure-only`, satisfies **AC-14**

*Spec update 2026-11-29 (`/architect baseline: quick run invariants and the orphan best reset`), small branch and PR*
11a. [x] Write order `val_log.csv`, `last.pt`, `best.pt`, `run.json`; the resume rewrites `best.pt` from `last.pt` when `last.pt` is the best point and `best.pt` is missing or older (`kind: best_from_last`); a found orphan is renamed, recorded (`kind: orphan`) with the best kept from `last.pt`, and fails the check; stale `*.tmp` deleted at resume; `check_baseline.py` checks the best score, the tie rule, the `best.pt` iteration and orphans; tests for a crash between `last.pt` and `best.pt`, a crash before `last.pt`, a found orphan, a resume of a resume, and the check failures. The AC-9 and AC-14 wording changes need no code (milestone 2 already checks the file before `--quick`; `test_quick_still_refuses_a_zero_clip` covers it), satisfies **AC-11**, **AC-12**, **AC-18**

*Milestone 3 (after milestone 2, on `main` or with PR 2)*
12. [ ] `KAGGLE.md` from the measured numbers, with the three gates: cache to `/tmp` with `--cache-dir`, then a `memory_test.py --timing-only` pilot on the Kaggle GPU, then `iterations_rule` fills `iterations` (a commit), then the full run, satisfies **AC-10**, **AC-20**
13. [ ] Records: `experiments/AGENTS.md`, `docs/whats-built.md`, tracker, ADR 0002, satisfies **AC-21**

## Consequences

**Positive**:
- Patch, precision, clip and length are set by rules written before any measurement, so they can be defended in the thesis as not tuned.
- The memory test measures inference memory and TTA time on the laptop for the real model, which Step 7 needs for RQ5.
- A Kaggle session limit or a crash costs at most one validation interval.
- Step 7 reuses `Trainer`, the cache and `best.pt` without new training code.

**Negative / tradeoffs**:
- More code before the first real training: three milestones, three of your runs (memory test, quick run, then the full run).
- Validation on 168 cases at 10 points adds measured time to every run, inside the 11 hour session budget.
- The float16 cache for 1,070 cases is large (likely tens of GB; `preprocess.py` measures it), so it is rebuilt in every Kaggle session.
- fp16 may still overflow late in a long run even after a stable 200 step test; then up to 1,000 iterations are lost (since the last `last.pt`) and a float32 rerun costs more hours.
- A resumed run is not bit identical to an unbroken one; the thesis must say so.

**Neutral**:
- `common/training.py` changes shape (a class plus the old function on top of it).
- The inference precision setting is new and Step 7 must choose it for RQ5.

## Follow-up

- [ ] You: confirm the BraTS terms and the sibling tar question in `data/DATA.md` (blocks milestone 3 runs).
- [ ] You: choose a Kaggle Secret token or a public repo (milestone 3).
- [ ] If Kaggle stays blocked: decide whether to change ADR 0002 and train on the laptop. The memory test's `projected_laptop_hours` gives you the number for that decision.
- [ ] If the full fp16 run fails with a non finite loss: rerun with `amp = false` and record it here.
- [ ] Step 7: choose inference precision for RQ5 cost, using the AC-5 numbers for both.
- [ ] After the first full run: decide on seeds 2027 and 2028 from the measured hours.

## Rationale

See [rationale.md](rationale.md).
