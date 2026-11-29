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
