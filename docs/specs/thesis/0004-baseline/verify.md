# 0004. Baseline: verify

You can run these after each `/develop` milestone. The fast checks need no data and no GPU. The slow ones are yours to run; paste the last two lines of each.

Before any `uv` command: `export UV_PROJECT_ENVIRONMENT=$HOME/.venvs/anit-thesis UV_LINK_MODE=copy`

## Fast (AI or CI)

| Check | Command or evidence | Pass when | AC |
|---|---|---|---|
| Lint | `uv run ruff check .` | all passed | all |
| Fast tests | `uv run pytest -q` | 0 failed; all tracer tests still pass | all |
| Tracer drift | `uv run pytest -q tests/test_common_training.py` | a frozen copy of the old `train_loop` and the new one give equal losses and lrs (`==`) over 3 CPU steps; columns `iteration, loss, lr` | AC-2 |
| Unscaled norm | same file | with a stand in scaler at scale 1024, the returned norm equals the norm without the scaler; `make_loss(terms=True)` terms sum to the loss | AC-2 |
| Warm up and cosine | same file | with `warmup > 0`, lr at i = 1, warmup, warmup + 1 and the last step as the AC-2 formula, last lr 0; with `warmup = 0`, equal to `CosineAnnealingLR` | AC-2 |
| Clip | same file | with `grad_clip` the returned norm is the pre clip unscaled norm; with `grad_clip` absent and `track_norm` false no unscale happens | AC-2 |
| Clip placeholder | same file | with `grad_clip = 0.0` (and with `track_norm` on), parameters change after one step | AC-2 |
| Inference precision | `uv run pytest -q tests/test_common_model.py` | `[infer] amp` wins when present; falls back to `[train] amp` | AC-3 |
| Cache | `uv run pytest -q tests/test_baseline_preprocess.py` | synthetic cases cached; rerun skips; `test` refused with exit 2; `--verify` catches a changed file; disk check exits 2 with a fake free space | AC-1 |
| Selection rule | `uv run pytest -q tests/test_baseline_memory.py` | the three branches (amp, fp32 fallback, nothing fits), skips in steps 1 to 50 ignored, `fallback_patches`, and the clip value | AC-6 |
| Length rule | same file or `tests/test_baseline.py` | `iterations_rule` on hand written timings: a fit, the 50,000 cap, the step down to a smaller patch, and no fit | AC-10 |
| Memory test smoke | same file | one tiny CPU combination writes a row with every AC-5 field | AC-5 |
| Train, evaluate, table, check | `uv run pytest -q tests/test_baseline.py` | quick CPU run `ok`; 4 val cases x 3 rows, NaN only in sensitivity or precision; table built; `check_baseline.py --structure-only` PASS | AC-11, AC-14 to AC-18 |
| Resume | same file | interrupted then resumed run `ok`, logs cut, one `resumes` entry, orphan kept | AC-12 |
| Failure | same file | NaN loss gives `failed`, exit 1, `failure` set | AC-13 |
| Leakage | same file | a test case in any list, a val case in the train list, or a shared patient gives exit 2 | AC-1, AC-8 |
| Early crash and SIGTERM | same file | a crash before the first val point resumes from the `checkpoint_every` `last.pt`; SIGTERM gives `interrupted`, exit 130 | AC-12, AC-13 |
| Determinism | same file | two same seed CPU quick runs within 1e-6, also with 2 workers; `--seed 2027` changes the hash | AC-19 |
| Nothing medical in git | `git ls-files | grep -E '\.(nii|nii\.gz|npz|npy|pt|pth)$'` | nothing | security model |

## Slow (you run these on the laptop)

Milestone 1:
1. `uv run python experiments/0003-baseline/preprocess.py --splits train --limit 16`
2. `uv run python experiments/0003-baseline/preprocess.py --verify`
3. `uv run python experiments/0003-baseline/memory_test.py` (about half an hour; prints `PASS: patch <p>, <precision>` or a FAIL line)

Milestone 2:
4. `uv run python experiments/0003-baseline/preprocess.py --splits val --limit 4`
5. `uv run python experiments/0003-baseline/train.py --quick --memory-test <path to memory_test.json>`
6. `uv run python experiments/0003-baseline/check_baseline.py <run_dir> --structure-only`

Milestone 3 runs on Kaggle by `KAGGLE.md`, only after the three gates in `index.md` *Blockers* are open.

## What a pass does not prove

- A stable 200 step fp16 test does not prove a 30,000 step fp16 run stays finite.
- The laptop timing does not give the Kaggle timing; the Kaggle pilot does.
- A quick run's Dice means nothing; only the full run answers RQ1, and only on validation.

## Milestone 1 build notes (2026-11-29, /develop)
- The tracer drift check lives in `tests/test_training_drift.py` (a frozen copy of `train_loop` and `make_loss` at 26f4fda), not in `tests/test_common_training.py`. The unscaled norm, warm up, clip and placeholder checks are in `tests/test_trainer.py`; the step 1 to 50 skip rule is `window_stats` in `tests/test_baseline_memory.py`.
- The memory test smoke uses a 32 cube patch: with the real model a 16 cube leaves 1 voxel at the bottom level and instance norm refuses it.
- Fast gates at the end of milestone 1 code: ruff all passed; pytest 213 passed, 3 deselected.
- Slow, yours (task 6): `uv run python experiments/0003-baseline/preprocess.py --splits train --limit 16` (last line `OK: 16 cases ... seconds_per_case ...`), then `uv run python experiments/0003-baseline/memory_test.py` (last two lines `wrote .../memory_test.json` and `PASS: patch <p>, <precision>` or `FAIL: no candidate fits 4 GB`) → AC-1, AC-5 to AC-7
- Task 6 done 2026-11-29 (the human): `preprocess.py --splits train --limit 16` gave `OK: 16 cases ... seconds_per_case 1.202`; `memory_test.py` gave `PASS: patch 128, amp` (run 20261129-183230-113b0698, commit 2f4e638). Committed as `experiments/0003-baseline/memory_test.laptop.json`; config filled; `test_config_matches_the_committed_laptop_memory_test` locks the match → AC-1, AC-5 to AC-7

## Milestone 2 build notes (2026-11-29, /develop)
- The checks the table names `tests/test_baseline.py` live in `tests/test_baseline_train.py` (36 tests, CPU, synthetic cache: 4 train cases, 4 val cases, patients 00001 and 00010 with two timepoints). The quick runs there use the hidden `--quick-iterations 50` (val and `last.pt` every 25, warm up 1).
- Early crash: `test_resume_from_a_checkpoint_only_last` stops at 35 with `checkpoint_every = 10`; `last.pt` is from 30 with score None, and the resume cuts 4 train rows and keeps only the iteration 25 val rows → AC-12.
- Leakage: a val case listed as train plus a shared patient (`test_a_val_case_in_the_train_list_is_refused`), and a manifest row marked `test` (`test_a_test_case_in_the_cache_is_refused`), each exit 2 → AC-1, AC-8.
- Length rule: `iterations_rule` returns None when 20,000 does not fit; the step down to a fallback patch is then yours (a new pilot), and `train.py` prints that and exits 2 → AC-10.
- Fast gates at the end of milestone 2 code: ruff all passed; pytest 250 passed, 3 deselected.

### Value sourcing checks (milestone 2)
- [ ] Length rule reads the pilot, not the laptop: `test_check_config_memory_test_and_timing_matches` uses `seconds_per_case`, `s_per_iter` and `val_s` from the timing dict, and `cache_cases` = train + val count of `splits.csv` (1,070 for ours, `n_cache_cases`) → AC-10
- [ ] A timing file for another patch or precision is refused → AC-10
- [ ] `warmup` is derived: a config with `warmup != iterations // 50` gives exit 2 (`test_check_config_refuses`) → AC-9
- [ ] Selection cases come from `[data] select_timepoints`: the quick run's `val_cases` are timepoint 000 only, train cases both timepoints (`test_quick_run_finishes_ok`) → AC-8, AC-11
- [ ] `--cache-dir` changes the cache path but not the config hash (`test_cache_dir_flag_does_not_change_the_hash`) → AC-1, AC-14
- [ ] The table averages a patient's timepoints first, on a known answer (0.8, not 0.767) → AC-16

### Slow, yours (task 11, laptop GPU, a few minutes)
- [ ] `uv run python experiments/0003-baseline/preprocess.py --splits val --limit 8` (8 rather than 4, so at least 4 timepoint 000 cases are cached; last line `OK: ...`) → AC-1
- [ ] `uv run python experiments/0003-baseline/train.py --quick` (the default `--memory-test` is the committed laptop file; last line `OK: results/0003-baseline/<run_id>`) → AC-14
- [ ] `uv run python experiments/0003-baseline/evaluate.py --run R` (last line `wrote R/metrics_val.csv (24 rows, 8 cases)` or similar) → AC-15
- [ ] `uv run python experiments/0003-baseline/make_table.py --run R` (`wrote writing/tables/0003-baseline-val.tex ...`) → AC-16
- [ ] `uv run python experiments/0003-baseline/check_baseline.py R --structure-only` (`PASS: R (structure only)`) → AC-18
- Task 11 done 2026-11-29 (the human): quick run `20261129-200519-5531618c` (commit b1b72f0, laptop T2000): `OK`; 16 train and 4 selection cases, 0 skipped steps, peak reserved 588 MiB, 0.422 s per iteration, loss first 50 mean 1.513 vs last 50 mean 1.003, best score 0.387 at iteration 200, about 100 s. `evaluate.py`: 24 rows, 8 cached val cases (patients 00009 and 00016 with two timepoints); `make_table.py`: 6 patients, 8 cases; `check_baseline.py --structure-only`: PASS. Plumbing numbers, not results → AC-14 to AC-16, AC-18

## Spec update checks (2026-11-29, `/architect`, build task 11a)
- [ ] Crash after `last.pt`, before `best.pt`, at a new best: the resume rewrites `best.pt` from `last.pt` (iteration and score equal), records `kind: best_from_last`, and the run ends with `best_score` the highest score in `val_history` → AC-11, AC-12
- [ ] Crash before `last.pt` at a val point: `best.pt` unchanged, logs cut, nothing recorded in `orphans` → AC-12
- [ ] A `best.pt` newer than `last.pt` (planted): renamed `best_orphan_<it>.pt`, recorded `kind: orphan`, best kept from `last.pt`, `check_baseline.py` (also `--structure-only`) prints FAIL → AC-12, AC-18
- [ ] Resume of a resume keeps every `orphans` entry; stale `checkpoints/*.tmp` are gone after a resume → AC-12
- [ ] `check_baseline.py` fails a run whose `best_iteration` is not the first val point with the top score → AC-18
- [ ] A quick run still refuses `grad_clip = 0` and a config file with `val_every x 10 != iterations` → AC-9

### Build notes for task 11a (2026-11-30, `/develop baseline`, branch `feat/baseline-best-order`)
Each spec update check above now has a fast CPU test in `tests/test_baseline_train.py`:
- Write order `val_log.csv`, `last.pt`, `best.pt`, `run.json` at a val point: `test_write_order_at_a_val_point` → AC-11
- Crash after `last.pt`, before `best.pt`: `test_resume_rebuilds_best_from_last` (weights, iteration, score and config hash equal to `last.pt`; stale `best.pt.tmp` deleted), `test_resume_after_the_rebuild_finishes_and_passes` → AC-12
- `best.pt` older than a best `last.pt`: `test_resume_rebuilds_an_older_best` → AC-12
- Crash before `last.pt`: `test_a_crash_before_last_leaves_best_alone` (`best.pt` byte for byte unchanged, no `orphans`) → AC-12
- Planted orphan: `test_resume_keeps_an_orphan_best` (renamed, `kind: orphan` then `kind: best_from_last`, the check fails with the orphan reason) → AC-12, AC-18
- Resume of a resume: `test_a_resume_of_a_resume_carries_the_orphans` → AC-12
- Check failures: `test_check_best_finds_a_score_that_is_not_the_highest`, `..._a_broken_tie`, `..._a_best_pt_of_another_iteration`, `test_check_best_fails_an_orphan` (also an old entry without a `kind`); `test_check_best_passes_the_happy_run` → AC-18
- Gates: ruff passed; pytest 263 passed, 3 deselected. No GPU step is needed for 11a: the change is file order and bookkeeping, fully covered on CPU.

### Build notes for milestone 3, task 12 part 1 (2026-11-30, `/develop baseline`, on `main`)
`experiments/0003-baseline/KAGGLE.md` written. What is checked so far, and what waits on you:
- [x] Every Python cell parses (`ast.parse` over the runbook's code blocks).
- [x] The cell 2 data check, run on the local copy: 1,251 folders, equal to `splits.csv`, 0 of the 5 `.nii.gz` files missing.
- [x] Session A pin `a22f353` holds all baseline code (no code change in the runbook commit).
- [ ] You: create `GITHUB_READ_TOKEN` and run Session A; paste the lines it lists and download `timing.json` → AC-10
- [ ] AI: commit `timing.kaggle.json`, the rule's `iterations`, `val_every`, `warmup`, the ADR 0002 projection, and the Session B pin → AC-10, AC-21
- [ ] You: run Session B; `check_baseline.py` PASS → AC-17, AC-18, AC-20
Task 12 stays unticked until Session B has run.
