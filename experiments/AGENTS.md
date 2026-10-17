# experiments/

## Overview
Code for all thesis experiments: data audit, splits, training, evaluation, uncertainty. Nothing here yet (milestone 2 starts it).

## Stack
Python 3, PyTorch, MONAI, NiBabel, NumPy, SciPy. 4 GB GPU: patch training, batch size 1, mixed precision. Versions are pinned in the lockfile once it exists.

## Key files (planned)
- `common/data.py` loaders and transforms
- `common/metrics.py` Dice, sensitivity, HD95, AUROC/AUPRC, filtered Dice, ECE
- `common/seed.py` one function that sets all seeds
- `NNNN-name/config.yaml` one config per experiment

## Commands
Not created yet. Each experiment will document: run, check, regenerate table.

## Conventions
- One config file per experiment; seeds set in one function.
- Outputs go only to `results/<experiment>/`.
- Each run prints the config hash and the git commit.
- Notebooks may explore, but results come from scripts.
- Metric conventions (empty reference, empty prediction) are defined once in `common/metrics.py` and match the proposal.

## Import direction
Experiments import from `common/`, never from each other.

## Naming
`NNNN-short-name`, snake_case modules, metric names exactly as in the thesis (WT, TC, ET).

## Gotchas
- BraTS 2023 label values must come from the audit, not from memory of other BraTS years.
- GPU nondeterminism: record settings used for determinism checks.

## Agent skills / related specs
See `docs/specs/thesis/` and `.claude/skills/`.
