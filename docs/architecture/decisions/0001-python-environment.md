# 0001. Python environment: uv with a lockfile, Python 3.12, PyTorch, MONAI, NiBabel

**Date**: 2026-11-25
**Status**: Accepted 2026-11-29 by the human, as written (kickoff Step 1). Installed 2026-11-29 (Step 2); resolved versions in `docs/whats-built.md` section C.

## Summary

Build the Python environment with uv and commit `pyproject.toml` and `uv.lock`, so every run uses the same package versions. Use Python 3.12, PyTorch, MONAI and NiBabel from PyPI. Keep the virtual environment outside the repo, because the repo is on an NTFS drive. Use TOML for experiment configs.

## Context

Milestone 2 (tracer bullet) needs one environment that trains a compact 3D U-Net, reads NIfTI files and computes metrics, on a Quadro T2000 Max-Q (4 GB VRAM, compute capability 7.5). The repo sits on an NTFS drive (`/media/noman/E0948A169489EF7A/`), where symlinks, hardlinks and the executable bit are unreliable, so a `.venv/` inside the repo may break.

A sibling thesis on the same machine already runs this setup (accepted there on 2026-10-21). That is evidence the approach works on this laptop. It is not a reason to share code or results between the two theses.

**To check at install time, not assumed here:** the exact torch, MONAI and NiBabel versions, the CUDA build of the torch wheel, and that the laptop driver supports it.

## Decision

- `uv` with `pyproject.toml` and a committed `uv.lock`; `requires-python = ">=3.12,<3.13"`.
- Runtime packages: `torch`, `monai`, `nibabel`, `numpy`, `scipy`, `pandas`. Dev group: `pytest`, `ruff`, `hypothesis` (already listed in `test-preferences.json`).
- Environment outside the repo. Before any `uv` command:
  `export UV_PROJECT_ENVIRONMENT=$HOME/.venvs/anit-thesis UV_LINK_MODE=copy`
- Experiment configs are TOML (`config.toml`), read with the standard library `tomllib`. This avoids a YAML dependency.
- `pytest` runs with `experiments/` on the path, and slow or GPU tests are marked `slow`.

## Acceptance criteria
- **AC-1**: `pyproject.toml` and `uv.lock` are committed; `uv sync --frozen` rebuilds the environment on a clean checkout (the CI `python` job does this).
- **AC-2**: `torch.cuda.is_available()` is true on the laptop and the arch list contains `sm_75`.
- **AC-3**: A tiny forward and backward pass of a MONAI 3D U-Net with mixed precision runs on the GPU and peak memory is printed (under 4 GB).
- **AC-4**: NiBabel loads one BraTS 2023 case.
- **AC-5**: Resolved versions are recorded in `docs/whats-built.md`.

## Options considered
1. **uv + lockfile, venv outside the repo** (proposed). Simple, reproducible, proven on this machine.
2. **conda or mamba.** Handles CUDA itself, but slower, and the lock story is weaker.
3. **pip + requirements.txt.** No real lockfile for transitive versions.

## Consequences
- Every `uv` command in docs carries the two environment variables.
- The CI `python` job starts automatically once `pyproject.toml` and `uv.lock` exist.
