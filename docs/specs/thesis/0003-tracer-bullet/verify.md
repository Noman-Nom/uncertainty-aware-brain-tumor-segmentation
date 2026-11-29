# 0003. Tracer bullet: verify

You can run these after `/develop` finishes. Fast checks need no data and no GPU. The slow ones are yours to run; paste the last two lines of each.

Before any `uv` command: `export UV_PROJECT_ENVIRONMENT=$HOME/.venvs/anit-thesis UV_LINK_MODE=copy`

## Fast (AI or CI)

| Check | Command or evidence | Pass when | AC |
|---|---|---|---|
| Lint | `uv run ruff check .` | all passed | AC-14 |
| Fast tests | `uv run pytest -q` | 0 failed; new files `test_common_uncertainty.py`, `test_common_training.py`, `test_tracer.py` present, new tests in `test_common_metrics.py` | AC-14 |
| Flip back | `uv run pytest -q tests/test_common_uncertainty.py` | the pointwise net gives TTA equal to single within 1e-6; the no flip back average differs | AC-4 |
| Entropy | same file | H(0.5) = ln 2; clipped ends close to 0 | AC-5 |
| AUROC and neighbourhood | `uv run pytest -q tests/test_common_metrics.py` | 1.0, 0.0, 0.5, NaN cases; radius 1 ball holds 7 voxels | AC-7 |
| Training guard | `uv run pytest -q tests/test_common_training.py` | 3 CPU steps run; a NaN loss raises `NonFiniteLoss` | AC-2, AC-11 |
| Synthetic end to end | `uv run pytest -q tests/test_tracer.py` | two same seed runs give equal `metrics.csv` and loss; NaN loss gives `failed` and exit 1; an existing folder is refused | AC-11, AC-12 |
| Check script | same file | good run exits 0 with `--structure-only`; a test split case or a missing map exits 1 | AC-1, AC-13 |
| No patient images in git | `git ls-files | grep -E '\.(nii|nii\.gz|npz|npy|pt|png|jpg)$'` | nothing new | AC-5 |
| Nothing under figures | `git status --short writing/figures` | empty | AC-5 |

## Slow (you run these on the laptop)

1. `uv run python experiments/0002-tracer-bullet/run_tracer.py --run-name gpu-a`
2. `uv run python experiments/0002-tracer-bullet/run_tracer.py --run-name gpu-b`
3. `uv run python experiments/0002-tracer-bullet/check_tracer.py results/0002-tracer-bullet/gpu-a`
4. `uv run python experiments/0002-tracer-bullet/check_tracer.py results/0002-tracer-bullet/gpu-a --compare results/0002-tracer-bullet/gpu-b`
5. `uv run python experiments/0002-tracer-bullet/make_table.py results/0002-tracer-bullet/gpu-a`
6. `cd writing/tracer && latexmk -xelatex tracer.tex`

| Step | Pass when | AC |
|---|---|---|
| 1, 2 | exit 0; `run.json` status `ok`; `wall_time_s` under 600 | AC-2, AC-11, AC-14 |
| 3 | prints PASS: 12 metric rows, 4 cost rows, loss signal holds, peak reserved under 3500 MiB, cases in train and val only, map present | AC-1, AC-2, AC-6, AC-7, AC-8, AC-13 |
| 4 | prints PASS: same config hash, loss within 1e-4, Dice and AUROC within 1e-3, and the largest difference per column (if it fails, record those differences and the determinism warnings; do not loosen the tolerance silently) | AC-12 |
| 5 | writes `writing/tables/0002-tracer-bullet.tex`; the caption gives n and says "plumbing check only"; p and CI print `n/a (n < 6)` | AC-9 |
| 6 | the PDF builds with no errors and shows the table; `git status` does not list the PDF | AC-10 |

## What a pass does not prove

The Dice and AUROC values say nothing about RQ1 to RQ4. They come from 150 steps, 3 training cases and 2 validation patients. A pass shows only that the wiring is right and repeatable.

## Value sourcing coverage (added by /develop, 2026-11-29)

Each row of the spec's Value sourcing table and the check that exercises its source.

| Value | Source in the spec | Checked by |
|---|---|---|
| train and val case IDs | `select_cases` with `[run]` | `test_run_writes_every_output` (exact lists), `check_tracer.py` against `splits.csv`, `test_check_tracer_fails_on_a_test_case_or_a_missing_map` |
| image, label regions, spacing | `Preprocess` keys | the synthetic run (HD95 in mm from `pixdim`), `test_common_data.py` |
| loss, lr | `make_loss`, cosine from `[train]` | `test_three_cpu_steps_log_every_iteration` (lr at step 1, cosine decreasing), `test_make_loss_is_float32_and_positive` |
| single and TTA probabilities | `predict_probs`, `tta_probs` with `FLIP_AXES` | the flip back tests in `test_common_uncertainty.py` |
| predicted masks | probability `> [infer] threshold` | `metrics.csv` Dice in the synthetic run; slow step 3 |
| Dice, HD95, empty flags | `region_metrics`, `HD95_EMPTY_MM` | `test_common_metrics.py`, `check_tracer.py` (no NaN) |
| neighbourhood, error set, score | `neighbourhood` on that mode's predicted WT, `pred != gt`, `binary_entropy` | `test_neighbourhood_*`, `test_error_detection_toy_case`, `test_auroc_*` |
| wall time, peak memory | `timed` with CUDA synchronise | `cost.csv` structure on CPU in the tests; **CUDA path only in your slow runs** (steps 1 to 3) |
| per patient d, CI, p | `metrics.csv` by `patient_id`, `[stats]` | `test_make_table_writes_a_plumbing_table` (n/a path), `test_make_table_paired_line_with_enough_patients` (n = 6 path) |
| run.json provenance | `runlog`, `determinism_state`, caught warnings | `test_run_writes_every_output` |
| map case | first sorted val case | `test_run_writes_every_output` |
| caption n | patients with defined WT AUROC in both modes | `test_make_table_writes_a_plumbing_table` |

Not covered by any fast test: GradScaler with AMP enabled, the skipped step count, CUDA timing and memory. Your GPU runs are the first to exercise them.

## Verify run (/check verify, 2026-11-29, on the human's GPU runs gpu-a and gpu-b, commit 24fec22)

Fast
- [x] Lint: `ruff check .` all passed → AC-14
- [x] Fast tests: `pytest -q` 133 passed, 3 deselected → AC-14
- [x] Flip back: the pointwise, identity and no flip back tests, 5 passed → AC-4
- [x] Entropy, AUROC, neighbourhood, training guard, synthetic end to end, check script: inside the 133 → AC-5, AC-7, AC-2, AC-11, AC-12, AC-13
- [x] No patient images in git: 0 tracked `.nii/.npz/.npy/.pt/.png/.jpg` files; `writing/figures` unchanged → AC-5

Slow (artifacts read from `results/0002-tracer-bullet/`)
- [x] 1, 2: both runs `ok` on cuda (Quadro T2000), 66 s and 60 s → AC-2, AC-11, AC-14
- [x] 3: `check_tracer.py` PASS on gpu-a and gpu-b. Train cases 00000, 00002, 00005 (all `train`), val 00009, 00016 (both `val`); 150 log rows, lr 1e-3 to 1.1e-7; loss 1.552 to 0.947; peak reserved 54 MiB; 12 metric rows, no NaN Dice or HD95; AUROC 0.668 to 0.922, 0 undefined; 4 cost rows, n_passes 1 and 8; map `BraTS-GLI-00009-000.npz` float16 (3, 135, 167, 132) → AC-1, AC-2, AC-5 to AC-8, AC-13
- [x] 4: `--compare` PASS, every difference 0 → AC-12
- [x] 5: table written, caption "n = 2 of 2 validation patients. A plumbing check only, not a result.", p and CI `n/a (n < 6)` → AC-9
- [x] 6: `tracer.pdf` built (1 page, 0 errors in the log), ignored by git (`.gitignore:73`) → AC-10
- [x] run.json keys exactly `RUN_KEYS` plus the 12 extra keys → AC-11

Fragile, for review: the S6 neighbourhood held about 1.63 million voxels (single) and 1.28 million (TTA) of about 3 million in the cropped volume, because the tiny model's WT is far too large (Dice WT about 0.19). The AUROC is then dominated by easy voxels, the threat already listed in `system-overview.md`. TTA took about 14 times the single pass time (Step 7 timing note).
