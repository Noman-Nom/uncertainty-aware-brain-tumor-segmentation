# Progress Tracker
**Update this file in the same change that moves the work, not afterwards.**
**Current phase:** Foundation done, waiting on supervisor feedback on the proposal
**Last updated:** 2026-11-29

## Done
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
- Push this branch and open its PR (kickoff prompt step 0).
- Human accepts or changes ADR 0001, 0002 and 0003 (step 1).
- Fix before test (S6 spec): neighbourhood dilation radius, HD95 rule for empty masks.
- Fix in the S9 spec: how a patient with two test timepoints counts in paired statistics.
- Supervisor reads the proposal.
- Milestone 1: literature map (verify citations, confirm the gap).
- Milestone 2: tracer bullet (environment, tiny end to end run).

## Blocked / waiting on supervisor
- Thesis template, page limit, deadlines, language, spelling.
- Ethics approval and BraTS data-use terms.
- Roll number for the cover page.
