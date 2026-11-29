# Uncertainty-Aware Brain Tumor Segmentation from Multimodal MRI

Master's thesis (NUST MISIS, 09.04.01 Data Science; student Anit Hussain, supervisor Kalitin Denis Vladimirovich). We train a compact 3D U-Net on BraTS 2023 GLI and test whether test-time-augmentation (TTA) uncertainty identifies unreliable predictions better than single-pass softmax confidence (RQ1 to RQ5 in `writing/proposal/proposal.tex`, Table 1). Contribution: a controlled, reproducible, patient-level empirical study plus a research web demo. Not a clinical tool.

## Stack------------------

- **Language / runtime**: Python 3.12 with PyTorch and MONAI (ADR 0001, accepted; exact versions in `uv.lock` and `docs/whats-built.md`)
- **Environment**: uv with a committed `uv.lock` (created 2026-11-29). The repo is on NTFS, so the venv lives outside it: set `UV_PROJECT_ENVIRONMENT=$HOME/.venvs/anit-thesis` and `UV_LINK_MODE=copy` before any `uv` command (ADR 0001)
- **Writing**: LaTeX, XeLaTeX with Times New Roman, biblatex + biber, citations in `writing/refs.bib`
- **Web demo (later)**: FastAPI backend and React frontend in `app/`, with its own nested AGENTS.md once it exists
- **Hardware**: Dell Precision 5550, Quadro T2000 Max-Q, 4 GB VRAM, Linux. Everything must fit this unless an ADR says otherwise.

## Build approach

Tracer Bullet: one thin thread through every layer, working end to end, then thicken it (see `docs/scope/thesis/scope.md`).

## Pipeline

The research pipeline has stages S0 to S10: audit, split, preprocess, train, single-pass and TTA inference, segmentation metrics, error detection, calibration, cost, statistics and tables, demo export. Each stage's input, output path, folder and research question are in `docs/architecture/system-overview.md`. The planned experiment folders are in `experiments/AGENTS.md`.

## Commands

    cd writing/proposal && latexmk -xelatex proposal.tex   # build the proposal PDF
    latexmk -C                                             # clean build files (same folder)
    export UV_PROJECT_ENVIRONMENT=$HOME/.venvs/anit-thesis UV_LINK_MODE=copy   # before every uv command
    uv sync --frozen                                       # build the environment from uv.lock
    uv run ruff check .                                    # lint (fast gate)
    uv run pytest -q                                       # fast tests (slow ones skipped)
    uv run pytest -q -m slow -s                            # GPU and data tests: the human runs these

## Specs and decisions

Specs live in `docs/specs/thesis/NNNN-title/` (`index.md` is the build spec, `verify.md` its checks, `rationale.md` the reasoning). Read the relevant ADR in `docs/architecture/decisions/` before choosing a dataset, method, metric, split or tool. Anything that must outlive one run (a long training job, a download) is a documented step with its own script, never something done by hand in a notebook.

## Rules

- **Reproducibility.** Every number, table and figure in the thesis is produced by a script in `experiments/` with a fixed seed and a logged config. No manual copy of results.
- **Raw data is read only.** `data/raw/` is never edited. Cleaning and splitting are code.
- **Medical data.** No MRI volumes, masks, or derived patient images in git. No public demo of BraTS images until the data-use terms are confirmed in `data/DATA.md`.
- **Never invent citations.** Cite a source only if a note exists in `docs/literature/` and the entry is in `writing/refs.bib`. If unsure write `[CITE?]`. All current `refs.bib` entries are **unverified** until marked verified in `docs/literature/index.md`.
- **Never fabricate or round up results.** If a run did not happen or failed, say so.
- **No data leakage.** Splits are fixed by code and checked by a test. Group cases by patient ID from the audit (`BraTS-GLI-<patient>-<timepoint>`; some patients have several timepoints). Never split by case, slice or patch.
- **Labels and channel order come from the audit.** One explicit mapping in `experiments/common/data.py`, checked by a test. Never assume BraTS 2023 IDs or modality order match other BraTS years.
- **The evaluation protocol is fixed before test results are seen** (proposal Table 2). Thresholds and model selection use validation data only. The neighbourhood radius is fixed in advance, not tuned: 5 voxels primary, 2 and 10 as sensitivity only (decided 2026-11-29). The frozen protocol is tagged in git before the test set is run.
- **Fair comparison.** TTA and the single-pass baseline use the same checkpoint, patients, metrics and seeds. Claim a benefit only if a paired test supports it.
- **Separate theses.** A sibling thesis in the same lab shares the supervisor, dataset and hardware. No code, results or checkpoints move between the two repos without an ADR and an acknowledgement in the thesis.
- **No new infrastructure, framework, dataset or paid service without an ADR first.** Propose, do not install.
- **A new experiment is a new folder** under `experiments/`. Experiments share code only through `experiments/common/`.
- **Every experiment ships a check** (shapes, determinism with the same seed, no leakage, a metric on a toy case with a known answer).
- **Each claim in a chapter maps to a research question.** Flag text that answers none.
- Never commit secrets, API keys, personal data or large raw datasets.

## Working rules for the AI

- **Start of every chat.** Read `context/progress-tracker.md` and `docs/setup/kickoff-prompt.md`, run `git status` and `git log --oneline -3`, and report the branch, the last commit and the next step. If the human names a step ("Step 2"), do that step from the kickoff prompt.
- **Worked examples.** The sibling repo `/media/noman/E0948A169489EF7A/qarar-research` shows the full workflow done end to end: specs in `docs/specs/thesis/0001-tracer-bullet/` to `0006-multi-seed-confirmation/` (each with `index.md`, `verify.md`, `rationale.md`), reviews in `docs/reviews/`, runbooks `experiments/*/KAGGLE.md`, the literature record `docs/literature/review-notes.md` and `test-gate.md`. Read them for format and rigour only. Never copy their numbers, decisions or results here, and never edit that repo.
- **Never poll a long command.** Do not run a full training or long test suite and wait. Run fast gates only. For anything slow, print the command and ask the human to run it and paste the last two lines.
- **Read narrowly.** Prefer `grep`, `sed -n` and `tail`. Never print a log longer than about 20 lines.
- **One milestone per chat.** Finish, report, stop. Do not start a second milestone in the same chat, even if there is time.
- **Take the recommended option. Do not ask.** When a choice comes up, pick the option you would recommend, do it, and record it in the right file (ADR, spec, tracker) as "AI default, human may override" with the reason. List these choices in the end-of-chat report so the human can overrule. The human-only rules stay human-only: GPU, Kaggle and long runs, opening the test set, writing `docs/literature/test-gate.md`, merging pull requests. A fact only the human knows (supervisor answers, data terms) is recorded as "to confirm" and work continues around it. (Rule set by the human 2026-11-29.)
- **Save every piece of work before the chat ends.** Update `context/progress-tracker.md`, `docs/whats-built.md` and the AI memory project-state note in the same change, so the next chat loses nothing.
- **Announce before building.** Name every file or chapter you will create before you create it.
- **Explain with examples.** State the rule, then show it on real names, files and numbers.
- **Functionality first.** Right logic and result first, polish later.
- **Keep `docs/whats-built.md` and `context/progress-tracker.md` current** in the same change as the work.
- **Parallel chats share one checkout.** Always `git add` explicit paths, never `git add .`.
- When a fact, number or source is uncertain, say so and ask. Never guess.
- Plain language: short sentences, no jargon without a one line explanation.

## Git

- integration: on
- branch prefix: `feat/` (also `exp/`, `write/`, `fix/`, `docs/`, `chore/`)
- commit: per milestone, Conventional Commits (see CONTRIBUTING.md)
- The AI commits, pushes, and opens pull requests with `gh pr create`, with the full PR description (from `/document pr`) as the body. The human only reviews and merges. The AI never merges. After a merge, the AI checks that every branch commit reached `main` (one commit was missed on 2026-11-29). (Rule set by the human 2026-11-29.)
- **Default: commit straight on `main`** and push it. This covers docs, ADRs, specs, decisions, tracker and scope ticks, literature notes, and the Python environment (kickoff Steps 1 to 3).
- **Branch and PR only for an important milestone:** new experiment code with its tests and results (kickoff Steps 4 to 7: data layer port, tracer bullet, baseline, uncertainty and error detection), the frozen protocol before the test set, and each thesis chapter (Step 8). (Rule set by the human 2026-11-29.)

## Tooling

- **Installed**: XeLaTeX, latexmk, biber. A pre-commit hook in `.githooks/` blocks secrets, MRI data and large files (enable with `git config core.hooksPath .githooks`; already set in this clone).
- **Installed (2026-11-29, ADR 0001)**: uv, ruff, pytest, hypothesis, in `$HOME/.venvs/anit-thesis`. Config in `pyproject.toml`.
- **CI** (`.github/workflows/ci.yml`), three jobs: `repo-safety` (blocks MRI, weights, secrets, files over 5 MB), `writing-pdf` (builds the proposal), `python` (`uv sync --frozen`, ruff, fast tests; starts once `pyproject.toml` and `uv.lock` are committed).
- Testing convention: pytest, fast tests in `tests/`, slow tests marked and run by the human.

## Agent skills

Workflow skills live in `.claude/skills/` (nine: scope, audit, architect, develop, check, test, document, sync, debug). They are vendored from the school project; do not hand edit them. See `.claude/README.md`.

Tool skills (copied on 2026-11-29 from the sibling repo `qarar-research`, which installed them with `npx skills add`; sources and hashes in `skills-lock.json`; do not hand edit):
- [pytorch-patterns](.claude/skills/pytorch-patterns/): `affaan-m/ecc`, PyTorch training loops, models, data loading, reproducibility
- [python-testing-patterns](.claude/skills/python-testing-patterns/): `wshobson/agents`, pytest fixtures, mocking, test structure
- [modern-python](.claude/skills/modern-python/): `trailofbits/skills`, uv and ruff project tooling
- [scipy-best-practices](.claude/skills/scipy-best-practices/): `mindrally/skills`, SciPy numerics and statistics
- MCP servers: none (no official server for PyTorch, MONAI, nibabel, scipy, pytest or ruff)

Method guide: [docs/ai-research-workflow.md](docs/ai-research-workflow.md) (from the sibling repo; its examples are that thesis's numbers). Start-up prompt for new chats: [docs/setup/kickoff-prompt.md](docs/setup/kickoff-prompt.md).

## Context files

- [writing/AGENTS.md](writing/AGENTS.md) (thesis writing conventions)
- [experiments/AGENTS.md](experiments/AGENTS.md) (experiment code conventions)
- [context/project-overview.md](context/project-overview.md) (problem, RQs, roadmap, setup answers)
- [context/progress-tracker.md](context/progress-tracker.md) (done, in progress, next)
- [context/project-draft.md](context/project-draft.md) (the original long draft proposal, kept for reference)
- [data/DATA.md](data/DATA.md) (datasets: source, licence, hash)
- [docs/architecture/system-overview.md](docs/architecture/system-overview.md) (research pipeline S0 to S10, threats to validity)
- [docs/architecture/decisions/](docs/architecture/decisions/) (ADRs: 0001 environment, 0002 compute; both proposed)
