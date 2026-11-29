# What's built

**Last updated:** 2026-11-29, Step 2 Python environment built
**Last full check:** the proposal builds with `latexmk -xelatex` to 7 pages. Fast gates pass: `ruff check .`, `pytest -q` (2 passed, 3 slow deselected); slow env tests 3 passed (human). Not run: CI, any experiment (none exist), citation verification.

| # | Feature | Status | What it gives you |
|---|---|---|---|
| A | Repo and AI setup | done | Rules, skills, docs layout, pre-commit hook, CI with repo-safety job |
| A2 | Pipeline design | design only | Stages S0 to S10 in `docs/architecture/system-overview.md`; ADR 0001 and 0002 accepted; radius, empty-mask and timepoint rules fixed in advance |
| A3 | Workflow port | done (docs only) | Four tool skills, ADR 0003 accepted, method guide, kickoff prompt `docs/setup/kickoff-prompt.md`, sibling lessons in `experiments/AGENTS.md` |
| C | Python environment | done, all tests pass | uv env from `uv.lock`, ruff and pytest config, `tests/test_env_smoke.py` |
| B | Proposal | built, not supervisor-reviewed | `writing/proposal/proposal.pdf`, 7 pages |

## A. Repo and AI setup
Any AI chat reads `AGENTS.md` and starts with the same rules. Enable the hook with `git config core.hooksPath .githooks`.

## B. Proposal
Build: `cd writing/proposal && latexmk -xelatex proposal.tex`. Citations are unverified.

## C. Python environment (ADR 0001)
Build: `export UV_PROJECT_ENVIRONMENT=$HOME/.venvs/anit-thesis UV_LINK_MODE=copy && uv sync --frozen`.
Resolved versions (AC-5, from `uv.lock`, 2026-11-29): Python 3.12, torch 2.15.0 (+cu132, CUDA runtime 13.2.86, cuDNN 9.26.0.51), MONAI 1.6.2, NiBabel 5.5.0, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.1; dev: pytest 9.2.0, ruff 0.17.6, hypothesis 6.170.24.
Checked: CUDA available and `sm_75` in the arch list on the Quadro T2000 (driver 580.178). Slow tests (human, 2026-11-29): 3 passed; AC-3 peak GPU memory 0.10 GB for the test U-Net on one 96^3 patch with AMP (not the thesis model); AC-4 NiBabel loaded one case.
