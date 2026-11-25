# experiments/

## Overview
Code for all thesis experiments: data audit, splits, training, uncertainty, evaluation. Nothing is built yet (milestone 2 starts it). The pipeline these folders implement is in `docs/architecture/system-overview.md` (stages S0 to S10).

## Stack
Python 3.12, PyTorch, MONAI, NiBabel, NumPy, SciPy, pandas (proposed in ADR 0001, not installed). 4 GB GPU: patch training, batch size 1, mixed precision. Versions get pinned in `uv.lock` at the repo root once ADR 0001 is accepted.

## Planned folders

Folder numbers are build order. Each folder holds its scripts, one config, and a `check_*.py`.

| Folder | Pipeline stage | Answers | Main scripts (planned) |
|---|---|---|---|
| `0000-data-audit` | S0 | prerequisite | `audit.py`, `check_audit.py` |
| `0001-splits` | S1 | prerequisite, leakage | `make_splits.py`, `check_splits.py` |
| `0002-tracer-bullet` | S0 to S9, tiny | pipeline works end to end | `run_tracer.py`, `check_tracer.py` |
| `0003-baseline` | S2, S3 (+ GPU memory test) | RQ1 | `memory_test.py`, `train.py` |
| `0004-uncertainty` | S4, S5, S8 | RQ1, RQ5, inputs for RQ2 to RQ4 | `infer.py`, `make_table.py` |
| `0005-error-detection` | S6, S7, S9 | RQ2, RQ3, RQ4 | `evaluate.py`, `stats.py`, `make_table.py` |
| later | MC dropout (only if time allows) | extension | new folder when built |

## Planned shared code (`common/`)
- `data.py` loaders, transforms, and the **one** label and channel mapping (from the S0 audit, checked by a test)
- `seed.py` one function that sets all seeds
- `model.py` the compact 3D U-Net and sliding-window prediction
- `uncertainty.py` flip TTA (T = 8), entropy, variance, single-pass confidence
- `metrics.py` Dice, sensitivity, HD95, AUROC/AUPRC, filtered Dice, ECE; empty-mask rules defined once here
- `stats.py` bootstrap CI, paired Wilcoxon with effect size, Spearman with CI
- `runlog.py` load config, config hash, git commit, library versions, write `run.json`

## Commands
Not created yet. Each experiment documents three lines in its script docstring and here: run, check, regenerate table.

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

## Agent skills / related specs
See `docs/specs/thesis/` and `.claude/skills/`.
