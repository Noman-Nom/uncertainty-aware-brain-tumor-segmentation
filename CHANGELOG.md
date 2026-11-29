# Changelog

Format: Keep a Changelog. One entry per milestone.

## [Unreleased]

### Added
- Repository bootstrap: AGENTS.md system, workflow skills, docs structure, pre-commit hook, CI for the proposal PDF.
- Research proposal (7 pages, LaTeX, MISIS cover page) in `writing/proposal/`.
- `writing/refs.bib` with 19 entries, all unverified.
- Research pipeline design (S0 to S10) and planned experiment folders.
- ADR 0001 (Python environment) and ADR 0002 (compute budget), both proposed.
- CI `repo-safety` job; `data/splits/` folder.
- Python environment (ADR 0001): `pyproject.toml`, `uv.lock`, ruff and pytest config, `tests/test_env_smoke.py`.

### Changed
- `.gitignore` covers more data and weight formats, raw BraTS folders and `writing/tables/`.
- CI `python` job waits for both `pyproject.toml` and `uv.lock`.
- `AGENTS.md` adds rules for label mapping, fair comparison, separate theses and small changes.
