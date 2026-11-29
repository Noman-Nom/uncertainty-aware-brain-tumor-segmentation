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
