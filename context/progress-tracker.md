# Progress Tracker
**Update this file in the same change that moves the work, not afterwards.**
**Current phase:** Python environment built (Step 2 done); next is the literature map (Step 3)
**Last updated:** 2026-11-29

## Done
### Step 2: Python environment (2026-11-29, on `main`)
- `pyproject.toml`, `.python-version` (3.12), `uv.lock` (46 packages), venv in `$HOME/.venvs/anit-thesis`.
- Resolved: torch 2.15.0+cu132, MONAI 1.6.2, NiBabel 5.5.0, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.1; dev: pytest 9.2.0, ruff 0.17.6, hypothesis 6.170.24.
- `tests/test_env_smoke.py`: 2 fast tests (imports, CPU U-Net shape) and 3 slow ones (AC-2 CUDA + sm_75, AC-3 AMP pass under 4 GB, AC-4 NiBabel loads one case).
- Fast gates run by the AI: `uv lock --check` ok, `ruff check .` all passed, `pytest -q` 2 passed, 3 deselected. Quick check: `torch.cuda.is_available()` True and `sm_75` in the arch list (CUDA runtime 13.2, driver 580.178 / CUDA 13.0). No GPU kernel has run yet; the slow AC-3 test is the first real proof.
- Not run by the AI: the slow tests (AC-3 peak memory, AC-4 data load). The human runs `uv run pytest -q -m slow -s`.
- AI defaults, human may override: (1) committed on `main`, not the `chore/python-env` branch the kickoff prompt names, because AGENTS.md (newer) puts Steps 1 to 3 on `main`; (2) no separate spec, ADR 0001 acceptance criteria are the spec; (3) latest versions resolved (torch 2.15.0, the sibling has 2.14.1); (4) the AC-4 test reads `BRATS_DATA_DIR` from `.env` with a few stdlib lines, no python-dotenv; (5) ruff excludes `.claude/` (vendored skills) and selects E, F, W, I, B, UP; (6) the /architect, /develop, /check, /test, /sync skills and the modern-python and python-testing-patterns skills were not loaded, the ADR was specific enough.
- CI note: the `python` job now starts on push and downloads the CUDA torch wheels (several GB); if that is too slow, an ADR could switch CI to the CPU wheel.

### Working rules updated (2026-11-29, on `main`)
- `AGENTS.md`, `CONTRIBUTING.md`, kickoff Part A: the AI takes the recommended option without asking and lists it for override; commit straight on `main` by default; PRs only for Steps 4 to 8 milestones; save tracker, whats-built and memory before each chat ends.
- PR #2 (Step 1 decisions) merged as `72026de`.

### Step 1: human decisions (2026-11-29, branch `docs/step1-decisions`)
1. ADR 0001 (uv, Python 3.12, PyTorch, MONAI, TOML configs): **Accepted** as written.
2. ADR 0002 (compute): **Accepted, revised**. Laptop for development and every RQ5 cost number; Kaggle for full training and full TTA. Kaggle quota is shared with the sibling. No BraTS upload until the terms are confirmed.
3. ADR 0003 (paper search script on OpenAlex): **Accepted** as written. Port in Step 3.
4. Data: `BRATS_DATA_DIR` points at the sibling's copy (local `.env`, not committed). Read only, enforced by a no-write test to build in Step 4.
5. Split: **our own** 70/15/15 by patient, as in the proposal. Seed and stratification are fixed in the Step 4 spec, not copied from the sibling (theirs is 70/10/20).
6. BraTS data-use terms: **to confirm** (see Blocked).
7. Protocol, fixed before any result (`docs/architecture/system-overview.md`):
   - S6 neighbourhood radius: 5 voxels primary, with 2 and 10 as sensitivity only. Not tuned on validation.
   - Empty masks: both empty gives HD95 = 0 and Dice = 1. One empty gives HD95 = the image diagonal in mm (from our audit) and Dice = 0. Counts are reported.
   - S9: a patient with two test timepoints is averaged first, giving one pair per patient. The bootstrap resamples patients.
- Also fixed: `data/DATA.md` said 1,251 "patient" folders; they are case folders.

### Step 0: structure branch merged (2026-11-29, PR #1, merge `9028633`)
- `chore/structure-and-pipelines` (the two sections below) merged into `main`. This push was CI's first run.

### Workflow port from qarar-research (2026-11-29, branch `chore/structure-and-pipelines`)
- Tool skills pytorch-patterns, python-testing-patterns, modern-python, scipy-best-practices and `skills-lock.json`, copied as is.
- ADR 0003 (paper search script) as **Proposed**; empty `docs/literature/search-log.csv` and `candidates.csv` with headers.
- `docs/ai-research-workflow.md` (method guide, examples are the sibling's) and `docs/setup/kickoff-prompt.md` (step-by-step prompts for new chats).
- Sibling lessons (Kaggle tar.bin upload, split reproduce check, resumable checkpoints, test gate) in `experiments/AGENTS.md`.
- Committed the two bootstrap docs `docs/project-bootstrap-playbook.md` and `docs/proposal-generation-prompt.md`.
- Not ported on purpose: code and tests (step 4 of the kickoff prompt, with an ADR and attribution), any sibling number or result.

### Structure and pipeline design (2026-11-25, branch `chore/structure-and-pipelines`)
- Research pipeline designed as stages S0 to S10 in `docs/architecture/system-overview.md`, matched to proposal Table 2.
- Planned experiment folders and `common/` modules in `experiments/AGENTS.md`.
- CI now has three jobs: repo safety, proposal PDF, Python (waits for `uv.lock`).
- Stricter `.gitignore`, `data/splits/` folder, ADR 0001 (environment) and 0002 (compute) as **Proposed**.
- Rules added to `AGENTS.md`: label mapping test, fair paired comparison, separate theses, no PR for small changes.
- Not run: CI (needs a push). Nothing installed.

### A. Repo and AI setup (2026-10-17)
- Repo, folder tree, AGENTS.md system, nine workflow skills, hook, CI file, docs skeleton.
- Not run: CI (needs a push), `/audit`, `/scope` skills (files were written by hand from the guide).

### Proposal draft (teal medical-journal template) (2026-10-17)
- `writing/proposal/proposal.tex`, 7 pages, builds with XeLaTeX.
- `writing/refs.bib` 19 entries, **all unverified**.

## In progress
- Nothing.

## Next
- Human: run the slow env tests (`uv run pytest -q -m slow -s`) and paste the last two lines; record the AC-3 peak memory.
- Step 3: literature map.
- Step 4 must add: the no-write test for `BRATS_DATA_DIR`, the image diagonal in mm from our audit (HD95 penalty), our split seed and the stratification rule.
- Step 3 must check: whether BraTS uses a fixed HD95 penalty for empty masks (unverified).
- Supervisor reads the proposal.
- Milestone 1: literature map (verify citations, confirm the gap).
- Milestone 2: tracer bullet (environment, tiny end to end run).

## Blocked / waiting on supervisor
- Thesis template, page limit, deadlines, language, spelling.
- Ethics approval.
- BraTS data-use terms: does Anit need their own Synapse registration? The human checks. This blocks the first Kaggle upload and any public demo.
- Roll number for the cover page.
