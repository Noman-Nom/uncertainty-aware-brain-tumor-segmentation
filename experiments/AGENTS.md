# experiments/

## Overview
Code for all thesis experiments: data audit, splits, training, uncertainty, evaluation. Built so far: `common/` (spec 0002, ported from qarar-research 62caa5e; `training.py` ported stripped and `uncertainty.py` new in spec 0003), `0000-data-audit`, `0001-splits`, `0002-tracer-bullet` (spec 0003), `0003-baseline` milestones 1 and 2 (spec 0004: `preprocess.py`, `memory_test.py`, `train.py`, `evaluate.py`, `make_table.py`, `check_baseline.py`; `KAGGLE.md` in milestone 3) and `0006-literature`. The pipeline these folders implement is in `docs/architecture/system-overview.md` (stages S0 to S10).

## Stack
Python 3.12, PyTorch, MONAI, NiBabel, NumPy, SciPy, pandas (ADR 0001, installed; versions in `uv.lock`). 4 GB GPU: patch training, batch size 1, mixed precision.

## Planned folders

Folder numbers are build order. Each folder holds its scripts, one config, and a `check_*.py`.

| Folder | Pipeline stage | Answers | Main scripts (planned) |
|---|---|---|---|
| `0000-data-audit` | S0 | prerequisite | `audit.py`, `check_audit.py` |
| `0001-splits` | S1 | prerequisite, leakage | `make_splits.py`, `check_splits.py` |
| `0002-tracer-bullet` | S0 to S9, tiny | pipeline works end to end | `run_tracer.py`, `check_tracer.py` |
| `0003-baseline` | S2, S3 (+ GPU memory test), Step 6, spec 0004 | RQ1 | `preprocess.py`, `memory_test.py`, `train.py`, `evaluate.py`, `make_table.py`, `check_baseline.py` (built); `KAGGLE.md` (milestone 3) |
| `0004-uncertainty` | S4, S5, S8 | RQ1, RQ5, inputs for RQ2 to RQ4 | `infer.py`, `make_table.py` |
| `0005-error-detection` | S6, S7, S9 | RQ2, RQ3, RQ4 | `evaluate.py`, `stats.py`, `make_table.py` |
| `0006-literature` | review tooling (ADR 0003) | literature map, not an RQ | `fetch_papers.py` (ported from qarar-research 62caa5e) |
| later | MC dropout (only if time allows) | extension | new folder when built |

## Planned shared code (`common/`)
- `data.py` loaders, transforms, and the **one** label and channel mapping (from the S0 audit, checked by a test)
- `seed.py` one function that sets all seeds
- `model.py` the compact 3D U-Net, sliding-window `predict_probs` (probabilities, for TTA) and `predict` (threshold)
- `cache.py` the float16 preprocessed cache; `check_cache` refuses the test split
- `training.py` the shared loop: `Trainer` (spec 0004: AdamW, warm up then cosine, AMP on CUDA, unscaled `grad_norm`, optional clip, loss terms, `NonFiniteLoss.failure`, `state_dict`), `train_loop` rebuilt on it with no drift for the tracer (`tests/test_training_drift.py`), `make_loss(terms=)`, `cycle`, `loss_window`, `save_checkpoint`; ported stripped from qarar-research 62caa5e (spec 0003); resume comes with `train.py` (spec 0004 milestone 2)
- `model.py` `infer_amp`: inference precision reads `[infer] amp` first, else `[train] amp` (spec 0004 AC-3)
- `cache.py` `with_cache_dir(cfg, path)`: a `--cache-dir` copy for the cache guard only, never for `config_hash`
- `uncertainty.py` flip TTA (`FLIP_AXES`, T = 8, streamed mean and variance), `binary_entropy` (nats), `confidence_gap`
- `metrics.py` Dice, sensitivity, HD95, `neighbourhood` (Euclidean ball), rank based `auroc`, `error_detection`; empty-mask rules defined once here. AUPRC, filtered Dice, ECE planned for Step 7
- `stats.py` bootstrap CI, paired Wilcoxon (statistic and p only), Holm, Friedman with Kendall W; effect size and Spearman with CI are planned for Step 7
- `runlog.py` load config, config hash, git commit, library versions, write `run.json`

## Commands
Each experiment documents run, check and (later) regenerate table in its script docstring and here.
- S0 audit (slow, human): `uv run python experiments/0000-data-audit/audit.py` then `.../summarize.py`. Check (fast): `uv run python experiments/0000-data-audit/check_audit.py [<data dir>]`
- S1 split (human, after the audit): `uv run python experiments/0001-splits/make_splits.py`. Check: `uv run python experiments/0001-splits/check_splits.py`; reproduce with `--out /tmp/splits.csv` then `check_splits.py --compare /tmp/splits.csv`
- Tracer (spec 0003; slow, human, twice with the same seed): `uv run python experiments/0002-tracer-bullet/run_tracer.py --run-name gpu-a` (and `gpu-b`). Check: `.../check_tracer.py results/0002-tracer-bullet/gpu-a [--compare results/0002-tracer-bullet/gpu-b]`. Table: `.../make_table.py results/0002-tracer-bullet/gpu-a`, then `cd writing/tracer && latexmk -xelatex tracer.tex` (PDF not committed)
- Baseline milestone 1 (spec 0004; slow, human, laptop): `uv run python experiments/0003-baseline/preprocess.py --splits train --limit 16`, then `uv run python experiments/0003-baseline/memory_test.py` (6 child processes, prints `PASS: patch <p>, <precision>` or `FAIL: ...`). Cache check: `preprocess.py --verify`. Kaggle pilot later: `memory_test.py --timing-only --patch <p> --precision <amp|fp32> --cache-dir /tmp/...`. Never `--splits test` (exit 2)
- Baseline milestone 2 (spec 0004; slow, human): quick check on the laptop `uv run python experiments/0003-baseline/train.py --quick` (after `preprocess.py --splits val --limit 8`), then `.../evaluate.py --run R`, `.../make_table.py --run R`, `.../check_baseline.py R --structure-only`. Full run (Kaggle, milestone 3): `train.py` with no flags, refused (exit 2) until `timing.kaggle.json` exists and `iterations` equals `iterations_rule`. Resume: `train.py --resume R [--cache-dir /tmp/...]`. Exit codes: 0 ok, 1 failed, 130 interrupted, 2 guard
- Baseline milestone 3 (spec 0004; human, Kaggle): follow `experiments/0003-baseline/KAGGLE.md`. Session A (pilot): data check, `preprocess.py --splits train --limit 16 --cache-dir /tmp/cache-0003`, `memory_test.py --timing-only --patch 128 --precision amp`; the AI commits `timing.kaggle.json` and `iterations`; Session B (full run): full cache, `--verify`, GPU name gate, `train.py`, `evaluate.py`, `make_table.py`, `check_baseline.py`. Secret `GITHUB_READ_TOKEN`; every cell command runs through `run()`, which stops the notebook on a nonzero exit
- Every writer calls `common.data.assert_writable_output` first, so nothing is ever written under `BRATS_DATA_DIR`.
- `common/metrics.py` `HD95_EMPTY_MM` is set from our audit: 373.13 mm, the diagonal of the 240 x 240 x 155 grid at 1 mm (`data/audit-summary.md`). A new grid needs a new audit.

## Conventions
- One config file per experiment; seeds set in one function. Proposed format: TOML (`config.toml`, read with the standard library `tomllib`, so no extra package) instead of the earlier `config.yaml` idea. Settled by ADR 0001 (status Proposed).
- Outputs go only to `results/<experiment>/<run>/`. Generated LaTeX tables go to `writing/tables/` (ignored by git, rebuilt by `make_table.py`).
- Each run writes `run.json` with the config hash, git commit and library versions.
- Scripts run nothing on import: work goes in `main()` under `if __name__ == "__main__":`.
- Notebooks may explore, but results come from scripts.
- Metric conventions (empty reference, empty prediction) are defined once in `common/metrics.py` and match proposal Table 2.
- TTA and single-pass results always come from the same checkpoint and the same patients.
- Full probability maps are saved only for named demo or figure cases (storage budget in `system-overview.md`).

## Import direction
Experiments import from `common/`, never from each other. A later experiment uses an earlier one's output files (checkpoint, CSV), never its code.

## Naming
`NNNN-short-name`, snake_case modules. Region names exactly WT, TC, ET. Modality names exactly T1n, T1c, T2w, T2f. Mode names exactly `single` and `tta`.

## Gotchas
- BraTS 2023 label values must come from the audit, not from memory of other BraTS years.
- A case is not a patient: `BraTS-GLI-00008-000` and `BraTS-GLI-00008-001` are one patient. Split and run statistics by patient.
- GPU nondeterminism: record settings used for determinism checks.
- Flip TTA must flip the prediction back before averaging; a test checks this on a toy volume.

### Lessons from the sibling thesis (`qarar-research`, same data and laptop)
These are lessons about tools and process, not results. Any number about the data must come from this repo's own audit.
- Define the case ID regex and the allowed label set once in `common/data.py` and import them everywhere. Never redefine them.
- Never regenerate over `data/splits/splits.csv`. Reproduce into a temp file and compare with `check_splits.py --compare`.
- Put `experiments/` on the pytest path in `pyproject.toml` so tests can `import common`.
- Training: flush the `train_log.csv` row before writing `last.pt` at each val point, so every `last.pt` can be resumed.
- Kaggle: never upload BraTS as `.zip` or loose `.nii.gz`. Kaggle unpacks them into `.nii` files and stray folders, and a `*.nii.gz` loader finds nothing. Upload one uncompressed tar named `*.tar.bin` and unpack it with `tar -xf` in the notebook.
- Kaggle: each run has a `KAGGLE.md` runbook that pins the git commit to clone, so a resumed session matches the run record.
- Before the test set is opened: a git tag freezes the protocol (the sibling used `prereg-v1`) and a written literature gate (`docs/literature/test-gate.md`, written by the human) confirms no newer work changes the plan.
- Keep one table mapping thesis labels (E numbers) to folder numbers here, once experiments exist.

## Agent skills / related specs
See `docs/specs/thesis/` and `.claude/skills/`.
