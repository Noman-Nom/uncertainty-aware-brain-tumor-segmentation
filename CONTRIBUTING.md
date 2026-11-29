# Contributing

## Before you start
Read `context/project-overview.md`, `AGENTS.md` and `context/progress-tracker.md`.

## Setup
    git config core.hooksPath .githooks     # enable the pre-commit hook
    # Python environment: created in milestone 2 (ADR 0001, proposed). Then, before any uv command:
    # export UV_PROJECT_ENVIRONMENT=$HOME/.venvs/anit-thesis UV_LINK_MODE=copy

## Branches
`main` is the last good state. By default work is committed straight on `main` (docs, ADRs, specs, tracker, literature notes, the Python environment). Only important milestones go on a branch and a pull request: new experiment code with tests and results, the frozen protocol before the test set, and thesis chapters (see `AGENTS.md`, Git). Names: `feat/<scope>-<desc>`, `exp/<name>`, `write/<chapter>`, `fix/...`, `chore/...`, `docs/...`. One branch per unit of work.

## Commits
Conventional Commits: `<type>(<scope>): <imperative summary>`.
- Types: `feat fix refactor docs test chore perf build ci`
- Scopes: `exp`, `data`, `model`, `eval`, `proposal`, `writing`, `lit`, `app`, `ci`, `arch`
- Lower case, imperative, under 72 characters, no trailing full stop. The body explains why.
- Examples: `feat(exp): add single-pass entropy baseline`, `docs(lit): add note on QU-BraTS`, `fix(data): stop test cases leaking into train`.

## Pull request checklist
- [ ] Spec exists and is linked; `verify.md` ticked
- [ ] Tests pass
- [ ] `docs/whats-built.md` and `context/progress-tracker.md` updated
- [ ] No secrets, no MRI or raw data committed
- [ ] Every new citation has a literature note and is marked verified or listed "to verify"

## Secrets
`.env` is ignored. `.env.example` lists names only.
