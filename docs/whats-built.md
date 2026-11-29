# What's built

**Last updated:** 2026-11-29, Step 5 tracer bullet built (branch `feat/tracer-bullet`); ruff passed, pytest 152 passed, 3 deselected (after the review fixes)
**Last full check:** the proposal builds with `latexmk -xelatex` to 7 pages. Fast gates pass: `ruff check .`, `pytest -q` (2 passed, 3 slow deselected); slow env tests 3 passed (human). pytest 11 passed after the Step 3 port. Citations verified (Step 3, `docs/literature/index.md`). Not run: CI, any experiment.

| # | Feature | Status | What it gives you |
|---|---|---|---|
| A | Repo and AI setup | done | Rules, skills, docs layout, pre-commit hook, CI with repo-safety job |
| A2 | Pipeline design | design only | Stages S0 to S10 in `docs/architecture/system-overview.md`; ADR 0001 and 0002 accepted; radius, empty-mask and timepoint rules fixed in advance |
| A3 | Workflow port | done (docs only) | Four tool skills, ADR 0003 accepted, method guide, kickoff prompt `docs/setup/kickoff-prompt.md`, sibling lessons in `experiments/AGENTS.md` |
| C | Python environment | done, all tests pass | uv env from `uv.lock`, ruff and pytest config, `tests/test_env_smoke.py` |
| D | Literature map | done | `experiments/0006-literature/fetch_papers.py` (OpenAlex, logged), 19 refs checked, 4 added, notes in `docs/literature/review-notes.md`, revised gap |
| E | Data layer (S0, S1, S2 code) | done: audit run, split committed, 99 tests pass | `experiments/common/` (data, metrics, model, seed, runlog, stats, cache), `0000-data-audit`, `0001-splits`, no-write guard; spec 0002 |
| F | Tracer bullet (S0 to S9, tiny) | built, verified, tested, reviewed; GPU rerun after fixes passed, exactly equal | `experiments/0002-tracer-bullet/` (run, check, table), `common/` training, uncertainty, error detection; spec 0003 (In Progress) |
| G | Baseline (S3, RQ1) | designed: spec 0004 Proposed, no code yet | spec `docs/specs/thesis/0004-baseline/` (21 ACs, 3 milestones); code folder `experiments/0003-baseline/` planned |
| B | Proposal | built, not supervisor-reviewed | `writing/proposal/proposal.pdf`, 7 pages |

## A. Repo and AI setup
Any AI chat reads `AGENTS.md` and starts with the same rules. Enable the hook with `git config core.hooksPath .githooks`.

## B. Proposal
Build: `cd writing/proposal && latexmk -xelatex proposal.tex`. Citations checked in Step 3; one `[CITE?]` remains (official BraTS 2023 reference).

## C. Python environment (ADR 0001)
Build: `export UV_PROJECT_ENVIRONMENT=$HOME/.venvs/anit-thesis UV_LINK_MODE=copy && uv sync --frozen`.
Resolved versions (AC-5, from `uv.lock`, 2026-11-29): Python 3.12, torch 2.15.0 (+cu132, CUDA runtime 13.2.86, cuDNN 9.26.0.51), MONAI 1.6.2, NiBabel 5.5.0, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.1; dev: pytest 9.2.0, ruff 0.17.6, hypothesis 6.170.24.
Checked: CUDA available and `sm_75` in the arch list on the Quadro T2000 (driver 580.178). Slow tests (human, 2026-11-29): 3 passed; AC-3 peak GPU memory 0.10 GB for the test U-Net on one 96^3 patch with AMP (not the thesis model); AC-4 NiBabel loaded one case.

## D. Literature map (spec 0001, ADR 0003)
Search: `uv run python experiments/0006-literature/fetch_papers.py search "<query>" --limit 25`. Download: `... download --ids W...`. Each search appends to `docs/literature/search-log.csv` and `candidates.csv`; PDFs go to `~/literature-pdfs` (never git). Test: `tests/test_fetch_papers.py` (9 tests, no network).

## E. Data layer (spec 0002, ported from qarar-research 62caa5e)
Audit (human, slow): `uv run python experiments/0000-data-audit/audit.py && uv run python experiments/0000-data-audit/summarize.py`. Split (human, after the audit): `uv run python experiments/0001-splits/make_splits.py && uv run python experiments/0001-splits/check_splits.py`.
Fast gates 2026-11-29: ruff all passed; pytest 98 passed, 1 skipped (`test_committed_split_has_no_leakage`, waits for `splits.csv`), 3 slow deselected; `check_audit.py` OK on the toy case and 3 real cases.
Part B 2026-11-29: audit 1,251 cases / 1,133 patients, one grid 240x240x155 at 1 mm; `HD95_EMPTY_MM` 373.13 mm; `data/splits/splits.csv` 797 / 168 / 168 patients; pytest 99 passed, 0 skipped. Not yet: `data/manifest.csv` with sha256. (`training.py` and `uncertainty.py` landed in Step 5, section F.)

## F. Tracer bullet (spec 0003)
Run (slow, the human, laptop GPU, twice): `uv run python experiments/0002-tracer-bullet/run_tracer.py --run-name gpu-a` and `--run-name gpu-b`. Check: `uv run python experiments/0002-tracer-bullet/check_tracer.py results/0002-tracer-bullet/gpu-a --compare results/0002-tracer-bullet/gpu-b`. Table: `uv run python experiments/0002-tracer-bullet/make_table.py results/0002-tracer-bullet/gpu-a`, then `cd writing/tracer && latexmk -xelatex tracer.tex`.
Outputs in `results/0002-tracer-bullet/<run>/`: `run.json`, `config.toml`, `train_log.csv`, `last.pt`, `metrics.csv` (case x mode x region: Dice, HD95, AUROC), `cost.csv`, `maps/<case>.npz`. Fast tests: `test_common_uncertainty.py`, `test_common_training.py`, `test_tracer.py`, plus error detection tests in `test_common_metrics.py`. GPU runs 2026-11-29 (human): gpu-a and gpu-b OK in 66 s and 60 s, exactly equal, peak reserved 54 MiB, 0 skipped steps, PDF built.

## G. Baseline (spec 0004)
Designed 2026-11-29, not built. Spec `docs/specs/thesis/0004-baseline/` (`index.md`, `rationale.md`, `verify.md`). Model: MONAI UNet 16 to 256 channels, 2 residual units, instance norm, 4,810,074 parameters. Patch (64, 96, 128), precision (fp16 or float32) and gradient clip come from a laptop memory test by a rule fixed in the spec; training length from a Kaggle pilot by a second rule (whole session in 11 hours). Planned scripts: `preprocess.py`, `memory_test.py`, `train.py`, `evaluate.py`, `make_table.py`, `check_baseline.py`, `KAGGLE.md`. Kaggle runs wait on three gates: BraTS terms, private repo clone, shared quota.
