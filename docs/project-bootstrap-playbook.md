# Project Bootstrap Playbook

**Audience:** an AI coding agent (Claude Code or similar) setting up a NEW research or thesis project.
**Purpose:** recreate the repo structure, rules and workflow used in the "Uncertainty-Aware Brain Tumor Segmentation" thesis repo.
**How to use:** the human fills in Section 0, then gives this whole file to the agent. The agent follows Sections 1 to 9 in order and stops at Section 10.

---

## 0. Project facts (human fills these in)

| Item | Value |
|---|---|
| Project title | `<TITLE>` |
| Type | `<master's thesis / research paper / software project>` |
| University, program, student, supervisor | `<...>` |
| One-sentence goal | `<...>` |
| Research questions (RQ1..RQn) | `<...>` |
| Main language and stack | `<e.g. Python, PyTorch>` |
| Writing format | `<LaTeX XeLaTeX + biblatex / Word / Markdown>` |
| Hardware limits | `<GPU, RAM, OS>` |
| Datasets | `<name, source, licence if known>` |
| Sensitive data? | `<yes/no, what kind>` |
| Web demo or app planned? | `<yes/no, stack>` |
| Deadlines, template, page limit | `<known / unknown, ask supervisor>` |

If any value is unknown, write "unknown, ask". Never guess.

---

## 1. Approach in one paragraph

Tracer Bullet: build one thin thread through every layer (data, model, evaluation, writing, demo), working end to end, then thicken it. Work happens in small milestones, one milestone per chat. Specs and decisions are written down before building. Rules for the AI live in one file (`AGENTS.md`) that every tool reads. Every number in the final text must come from a seeded script.

---

## 2. Directory layout to create

```
<project>/
  AGENTS.md                  # single source of AI context (Section 3)
  CLAUDE.md                  # 5 lines: points to AGENTS.md with "@AGENTS.md"
  README.md                  # human intro: goal, how to set up, how to build
  CONTRIBUTING.md            # branches, commits, PR checklist (Section 6)
  CHANGELOG.md
  .editorconfig
  .env.example               # variable NAMES only, never values
  .gitignore                 # secrets, data, weights, results, venv, node_modules
  test-preferences.json      # test framework choice, read by the /test skill
  .githooks/pre-commit       # blocks secrets, data files, files > 5 MB (Section 7)
  .github/workflows/ci.yml   # builds writing, runs lint+tests when they exist
  .claude/
    README.md                # provenance of vendored skills
    SKILLS-LICENSE
    skills/                  # nine workflow skills (Section 5), copied, not hand-edited
    agents/scout.md          # cheap read-only repo scanner
    agents/researcher.md     # read-only web lookup, verifies citations
  context/
    project-overview.md      # problem, RQs, contribution, setup answers table
    progress-tracker.md      # Done / In progress / Next (update with every change)
    project-draft.md         # original long draft, kept for reference
  docs/
    whats-built.md           # plain list of what exists now
    scope/index.md           # list of scopes
    scope/<name>/scope.md    # living coarse plan (milestones)
    specs/<name>/NNNN-title/ # index.md (build spec), verify.md (checks), rationale.md (why)
    architecture/system-overview.md
    architecture/decisions/  # ADRs: one per load-bearing choice
    literature/index.md      # one note per source + verified/unverified status
    features/  reviews/  setup/
  data/
    DATA.md                  # each dataset: source, licence, hash, terms
    raw/.gitkeep             # READ ONLY, git-ignored
    processed/.gitkeep       # git-ignored
  experiments/
    AGENTS.md                # experiment code conventions
    common/                  # shared code (data, metrics, seed)
    NNNN-name/               # one folder per experiment, with config.yaml + check
  results/.gitkeep           # outputs, git-ignored
  tests/.gitkeep
  writing/
    AGENTS.md                # writing conventions (voice, citations, terminology)
    refs.bib                 # all bibliography entries
    figures/                 # generated figures only
    proposal/  (and later chapters)
  app/.gitkeep               # web demo, gets its own nested AGENTS.md when it exists
```

Rules for the layout:
- Create empty folders with `.gitkeep`.
- Nested `AGENTS.md` files are short (Overview, Stack, Key files, Commands, Conventions, Import direction). Root `AGENTS.md` links to them.
- Do not create files for things not needed yet. The tree above is the target, fill it as milestones need it.

---

## 3. Root AGENTS.md: required sections

Write it in this order. Keep it under about 100 lines. Plain language.

1. **Title and one-paragraph project summary** (who, what, RQs, "not a clinical/production tool" if relevant).
2. **Stack**: language, environment tool (uv with committed lockfile), writing tool, demo stack, hardware limits.
3. **Build approach**: Tracer Bullet, link to `docs/scope/<name>/scope.md`.
4. **Commands**: exact commands to build the writing; lines saying "not created yet" for the rest.
5. **Specs and decisions**: where specs and ADRs live; "read the relevant ADR before choosing a dataset, method, metric, split or tool"; long jobs are documented steps with their own script, never done by hand in a notebook.
6. **Rules** (copy and adapt):
   - Reproducibility: every number, table and figure comes from a script in `experiments/` with fixed seed and logged config. No manual copy of results.
   - Raw data is read only. Cleaning and splitting are code.
   - Sensitive data never in git. No public demo of data until terms are confirmed in `data/DATA.md`.
   - Never invent citations. Cite only if a note exists in `docs/literature/` AND the entry is in `refs.bib`. If unsure write `[CITE?]`. All entries are unverified until marked verified in `docs/literature/index.md`.
   - Never fabricate or round up results. If a run failed or did not happen, say so.
   - No data leakage. Splits fixed by code (group/patient level) and checked by a test.
   - Evaluation protocol is fixed before test results are seen. Thresholds chosen on validation data only.
   - No new infrastructure, framework, dataset or paid service without an ADR first. Propose, do not install.
   - A new experiment is a new folder. Share code only through `experiments/common/`.
   - Every experiment ships a check (shapes, determinism with same seed, no leakage, metric on a toy case with a known answer).
   - Each claim in a chapter maps to a research question. Flag text that answers none.
   - Never commit secrets, keys, personal data, large raw datasets.
7. **Working rules for the AI** (these shape how the agent behaves):
   - Never poll a long command. Run fast gates only. For slow jobs, print the command and ask the human to run it and paste the last two lines.
   - Read narrowly: `grep`, `sed -n`, `tail`. Never print a log longer than about 20 lines.
   - One milestone per chat. Finish, report, stop.
   - Announce before building: name every file or chapter before creating it.
   - Explain with examples: state the rule, then show it on real names and numbers.
   - Functionality first, polish later.
   - Keep `docs/whats-built.md` and `context/progress-tracker.md` current in the same change as the work.
   - Parallel chats share one checkout: always `git add` explicit paths, never `git add .`.
   - When a fact, number or source is uncertain, say so and ask. Never guess.
   - Plain language: short sentences, no jargon without a one-line explanation.
8. **Git**: integration on; branch prefixes `feat/ exp/ write/ fix/ docs/ chore/`; Conventional Commits per milestone; the human pushes and opens PRs, the AI prints the commands and a paste-ready PR summary and does not run them.
9. **Tooling**: what is installed, what is planned, testing convention (pytest, fast tests in `tests/`, slow tests marked and run by the human).
10. **Agent skills**: the nine skills live in `.claude/skills/`, vendored, never hand-edited.
11. **Context files**: links to nested AGENTS.md, `context/*`, `data/DATA.md`.

`CLAUDE.md` content:

```
# CLAUDE.md
This project's context for all AI tools lives in [AGENTS.md](./AGENTS.md).
Claude Code loads it via the import below:

@AGENTS.md
```

---

## 4. Context files to seed

- `context/project-overview.md`: Problem, RQs (with hypotheses), Contribution, then a "Setup answers" table (the Section 0 table).
- `context/progress-tracker.md`: header with Current phase and Last updated date, then `## Done`, `## In progress`, `## Next`. First entry: "Repo and AI setup".
- `docs/whats-built.md`: short list of what exists, updated each milestone.
- `data/DATA.md`: table per dataset: name, source URL, licence/terms, version, hash, status. Leave "to confirm" where unknown.
- `docs/literature/index.md`: table of sources with columns: key, note file, status (`unverified` / `verified`).

---

## 5. Workflow skills (the technique)

Nine skills in `.claude/skills/`. Copy them from the existing repo: `/media/noman/E0948A169489EF7A/Anit research/thesis/.claude/` (itself copied from `/media/noman/E0948A169489EF7A/school-saas/.claude/`, upstream `jsmastery-pro/skills`, MIT, commit `43b69e4`). Copy `SKILLS-LICENSE` and both `agents/*.md` too. Write `.claude/README.md` recording provenance and date. Never hand-edit the skills.

Order of use:

| Step | Skill | What it does |
|---|---|---|
| 1 | `/audit` | Bootstraps the AGENTS.md files and context (greenfield mode for a new project) |
| 2 | `/scope` | Turns the idea into a living coarse plan in `docs/scope/` (Tracer Bullet) |
| 3 | `/architect` | Asks design questions, writes a build spec to `docs/specs/` and ADRs |
| 4 | `/develop` | Builds from the spec; stops and routes to `/architect` if a decision is unmade |
| 5 | `/test` | Writes tests for what was just built |
| 6 | `/check verify` and `/check review` | Verify against the spec; senior review by a fresh model |
| 7 | `/debug` | Root-cause bug fixing, minimal fix, regression test |
| 8 | `/document` | PR text, changelog, release note, postmortem from real commits |
| 9 | `/sync` | Last step after merge: keeps AGENTS.md, scope and specs current |

Loop per milestone: scope, architect, develop, test, check, document, sync. One milestone per chat.

Agents: `scout` reads many files and returns a compact map; `researcher` does read-only web lookups and verifies citations.

---

## 6. Git conventions (write into CONTRIBUTING.md)

- `main` is the last good state and is never committed to directly.
- Branches: `feat/<scope>-<desc>`, `exp/<name>`, `write/<chapter>`, `fix/...`, `chore/...`, `docs/...`. One branch per unit of work.
- Conventional Commits: `<type>(<scope>): <imperative summary>`, lower case, under 72 characters, no full stop; body explains why.
  - Types: `feat fix refactor docs test chore perf build ci`
  - Scopes: choose per project (here: `exp data proposal ch3 lit app ci`).
- PR checklist: spec exists and linked and `verify.md` ticked; tests pass; `docs/whats-built.md` and `context/progress-tracker.md` updated; no secrets or sensitive data; every new citation has a literature note.
- Enable hook: `git config core.hooksPath .githooks`.

---

## 7. Safety files

`.gitignore` must ignore: `.env`, `*.pem`, `data/raw/*`, `data/processed/*` (keep `.gitkeep`), sensitive file types (`*.nii`, `*.nii.gz`, `*.dcm` here; adapt), model weights (`*.pt *.pth *.ckpt`), `results/*` (keep `.gitkeep`), `__pycache__/`, `.venv/`, `.pytest_cache/`, `.ruff_cache/`, `.ipynb_checkpoints/`, `node_modules/`, LaTeX build files.

`.githooks/pre-commit` (bash): read staged files; fail on `.env`/`*.pem`, data-file extensions, anything under `data/raw` or `data/processed` except `.gitkeep`, any file over 5 MB; run `ruff check` on staged `.py` if ruff is installed. Copy it from the existing repo and adapt the extensions.

`.github/workflows/ci.yml`: on push and pull_request. Job 1 builds the LaTeX PDF (install TeX Live packages, substitute a free font if the real one is proprietary, upload PDF as artifact). Job 2 runs only if `pyproject.toml` exists: `uv sync --frozen` then `ruff check` and `pytest`.

---

## 8. Writing setup (skip if not a thesis or paper)

- `writing/AGENTS.md`: chapter map (each chapter states the RQs it answers), voice and style, citation rules, figure/table rules (generated from `results/`, each with caption, label and a sentence in the text), terminology list (fixed meanings), "Do not" list (pad, repeat abstract, overclaim, leave `TODO` or `[CITE?]` in submitted text, promise a metric value).
- `writing/refs.bib` shared by all documents. Entries start unverified. The `researcher` agent verifies DOI/arXiv, authors, year, and that the claim is in the paper, then the entry is marked verified in `docs/literature/index.md`.
- First deliverable: a proposal that builds with `latexmk -xelatex` and contains the RQs and the evaluation protocol table.

---

## 9. Order of work for the agent

1. Read this file and Section 0. If any Section 0 item matters and is missing, ask before building.
2. **Announce** every file and folder you will create (list them).
3. Create the tree from Section 2 (empty folders with `.gitkeep`).
4. Write root `AGENTS.md`, `CLAUDE.md`, nested `AGENTS.md` files, `README.md`, `CONTRIBUTING.md`, `.gitignore`, `.editorconfig`, `.env.example`, `test-preferences.json`.
5. Write the context files and docs skeleton (Section 4).
6. Copy the skills and agents (Section 5) and write `.claude/README.md`.
7. Write the hook and CI file (Section 7). Run `git init` if needed, then `git config core.hooksPath .githooks`.
8. Make the first commit: `chore: bootstrap <project> repo`. (The very first commit may go on `main`; every later change goes on a branch.) Add explicit paths only. Add the Co-Authored-By trailer.
9. Update `docs/whats-built.md` and `context/progress-tracker.md`.
10. Verify with fast checks only: `git status`, `ls`, hook runs on a dummy staged `.env` and is blocked.

## 10. Stop and report

Report: what was created, what was not run (CI needs a push, skills untested), and what is unknown (Section 0 gaps). Then **stop**. Do not start milestone 1. Print the push and PR commands for the human; do not run them.
