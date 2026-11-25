# Progress Tracker
**Update this file in the same change that moves the work, not afterwards.**
**Current phase:** Foundation done, waiting on supervisor feedback on the proposal
**Last updated:** 2026-11-25

## Done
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
- Human accepts or changes ADR 0001 and 0002.
- Fix before test (S6 spec): neighbourhood dilation radius, HD95 rule for empty masks.
- Fix in the S9 spec: how a patient with two test timepoints counts in paired statistics.
- Supervisor reads the proposal.
- Milestone 1: literature map (verify citations, confirm the gap).
- Milestone 2: tracer bullet (environment, tiny end to end run).

## Blocked / waiting on supervisor
- Thesis template, page limit, deadlines, language, spelling.
- Ethics approval and BraTS data-use terms.
- Roll number for the cover page.
