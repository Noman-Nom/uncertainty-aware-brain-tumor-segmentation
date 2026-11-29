# What's built

**Last updated:** 2026-11-29, workflow ported from qarar-research
**Last full check:** the proposal builds with `latexmk -xelatex` to 7 pages. Not run: CI, any experiment (none exist), citation verification.

| # | Feature | Status | What it gives you |
|---|---|---|---|
| A | Repo and AI setup | done | Rules, skills, docs layout, pre-commit hook, CI with repo-safety job |
| A2 | Pipeline design | design only | Stages S0 to S10 in `docs/architecture/system-overview.md`; ADR 0001 and 0002 proposed |
| A3 | Workflow port | done (docs only) | Four tool skills, ADR 0003 proposed, method guide, kickoff prompt `docs/setup/kickoff-prompt.md`, sibling lessons in `experiments/AGENTS.md` |
| B | Proposal | built, not supervisor-reviewed | `writing/proposal/proposal.pdf`, 7 pages |

## A. Repo and AI setup
Any AI chat reads `AGENTS.md` and starts with the same rules. Enable the hook with `git config core.hooksPath .githooks`.

## B. Proposal
Build: `cd writing/proposal && latexmk -xelatex proposal.tex`. Citations are unverified.
