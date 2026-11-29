# Kickoff prompt for new chats in this repo

How to use: open this folder (`/media/noman/E0948A169489EF7A/Anit research/thesis`) in VS Code, start a new Claude Code chat, and paste **Part A** once at the start of every chat. Then paste the **one step** from Part B that you are on. One step per chat. When a step is done, the AI updates `context/progress-tracker.md`, prints the git commands, and stops.

Written 2026-11-29 in the sibling repo session, when the workflow was ported from `qarar-research`.

---

## Part A: paste at the start of every chat

```text
You are working on Anit Hussain's master's thesis repo at
/media/noman/E0948A169489EF7A/Anit research/thesis
("Uncertainty-Aware Brain Tumor Segmentation from Multimodal MRI", NUST MISIS 09.04.01,
supervisor Kalitin D.V.). Work only in this folder.

Before doing anything:
1. Read AGENTS.md, experiments/AGENTS.md, writing/AGENTS.md, context/progress-tracker.md,
   docs/whats-built.md, docs/architecture/system-overview.md and the ADRs in
   docs/architecture/decisions/. Follow AGENTS.md exactly. It overrides your defaults.
2. Read docs/ai-research-workflow.md for the method (skills order, two tiers of rigour,
   preregistration, fresh-model review). Its examples and numbers belong to the sibling thesis
   qarar-research, not to this one.
3. Run `git status` and `git log --oneline -5` and tell me the branch and the last commit.

How we work (same as qarar-research):
- One milestone per chat. Finish, report, stop.
- Take the recommended option without asking me. Record it as "AI default, human may override"
  and list those choices in the final report. Human-only: GPU and long runs, the test set, merging PRs (the AI pushes and opens them).
- Before the chat ends, save the work in the tracker, whats-built and the AI memory.
- Use the skills in .claude/skills/ in this order for a milestone:
  /scope (what is next) -> /architect (decisions, writes the spec in docs/specs/thesis/NNNN-*/)
  -> /develop (build from the spec) -> /check verify -> /test -> /check review
  (a fresh model, in a new session) -> /document pr -> /sync.
- Announce every file you will create before you create it.
- Never run training or long jobs and wait. Print the command, and I run it and paste the
  last two lines. GPU and Kaggle runs are mine.
- Never invent a citation, a number or a result. If unsure, say so and ask.
- Read narrowly (grep, sed -n, tail). Never print more than about 20 lines of a log.
- `git add` explicit paths only (the path has a space, so quote it). Never push, never open a
  PR. Print the commands.
- Default: commit straight on main and print `git push`. A branch and a PR (with a paste-ready
  summary) only for important milestones: experiment code with tests and results (Steps 4 to 7),
  the frozen protocol, thesis chapters.
- Plain language, short sentences, examples with real file names and numbers.

Sibling thesis rules (qarar-research, same supervisor, same BraTS 2023 GLI data, same laptop):
- It asks a different question (missing MRI sequences). We ask whether TTA uncertainty finds
  unreliable predictions. Do not copy its results, numbers, checkpoints or test outcomes.
- Code may be ported from it only with an ADR or spec here that names the source commit
  (qarar-research 62caa5e) and the modules taken, and an acknowledgement in the thesis.
- Every number about the data (case counts, label sets, intensity outliers) must come from
  this repo's own audit script, even if the sibling already measured it.
- The Kaggle GPU account is shared with the sibling, so the weekly GPU quota is shared too.
  Plan runs with that in mind and tell me the expected GPU hours before a run.
```

---

## Part B: the steps, in order (one per chat)

### Step 0. Clean up and push the structure branch (small, no skill needed)

```text
Step 0. The branch chore/structure-and-pipelines has commit 74880b2 (pipeline S0-S10, ADR 0001
and 0002 proposed) and a second commit that ports the workflow from qarar-research (tool
skills, skills-lock.json, ADR 0003 proposed, docs/ai-research-workflow.md, this kickoff prompt,
lessons in experiments/AGENTS.md). Check that the working tree is clean and that the hook is
on (git config core.hooksPath should print .githooks). Then print for me: the git push command
for this branch and a paste-ready PR summary (title plus body) from the real commits. Do not
push. Stop after that.
```

### Step 1. My decisions (no code; I answer, the AI records)

```text
Step 1. Help me take the open decisions, one question at a time, with your recommendation first
and the reason. Record each answer in the right file (ADR status line, data/DATA.md, tracker).
Do not decide for me. The questions:
1. ADR 0001 (Python 3.12, uv, PyTorch, MONAI, TOML configs): accept, or change what?
2. ADR 0002 (compute): accept Kaggle for full training and TTA? The Kaggle account and its GPU
   quota are shared with the sibling thesis.
3. ADR 0003 (paper search script on OpenAlex): accept?
4. Data folder: point BRATS_DATA_DIR (in .env, never committed) at the existing read-only copy
   /media/noman/E0948A169489EF7A/qarar-research/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData/
   instead of downloading 13 GB again? Our code must never write there.
5. Splits: reuse the sibling's patient-level split (with an ADR and attribution, so numbers are
   comparable) or make our own with our own seed (fully independent)? This changes the
   proposal's split ratio, so check proposal Table 2 first.
6. BraTS 2023 terms: does each student need their own Synapse registration? I will check and
   tell you. Until confirmed, DATA.md says "to confirm" and no public demo of BraTS images.
7. Open protocol questions that must be fixed before any test result: the tumour neighbourhood
   dilation radius (S6), the HD95 rule for empty masks, and how a patient with two test
   timepoints counts in paired statistics (S9). Propose options with reasons; I choose.
Commit the records as a small change if only docs moved, or on a branch if an ADR status moved.
```

### Step 2. Python environment (milestone: /architect then /develop)

```text
Step 2. Only if ADR 0001 is accepted. Run /architect for "Python environment" if a spec is
needed, then /develop. Create pyproject.toml, .python-version and uv.lock with uv, using
UV_PROJECT_ENVIRONMENT=$HOME/.venvs/anit-thesis and UV_LINK_MODE=copy (the repo is on NTFS).
Pin torch with the CUDA build that matches this laptop's driver (check `nvidia-smi`; the sibling
uses the cu130 build, re-check here). Add ruff and pytest config, put experiments/ on the
pytest path, add tests/test_env_smoke.py (imports torch, monai, nibabel; CUDA check marked
slow). Use the modern-python and python-testing-patterns skills. Fast gates you may run:
`uv run ruff check .` and `uv run pytest -q`. Print the slow test command for me.
Update AGENTS.md Commands, the tracker and whats-built. Branch: chore/python-env.
```

### Step 3. Literature map (milestone: /scope then the literature workflow)

```text
Step 3. Literature milestone. Goal: verify the 19 refs.bib entries and confirm or reject the
research gap (TTA uncertainty vs single-pass confidence with a compact 3D U-Net on BraTS 2023,
on a 4 GB GPU). If ADR 0003 is accepted, port experiments/0006-literature/fetch_papers.py and
its test from qarar-research commit 62caa5e into a new folder here, record the port in the spec,
and log every search in docs/literature/search-log.csv and candidates.csv. PDFs go in
~/literature-pdfs (shared folder, never git). Use the researcher agent to check each entry: DOI
or arXiv, authors, year, venue, and that the claim we cite is in the paper. Mark each row
verified or not in docs/literature/index.md. Write one note per paper read. Search terms to
start: "test-time augmentation uncertainty brain tumor segmentation", "uncertainty
quantification BraTS", "QU-BraTS", "aleatoric uncertainty TTA medical segmentation",
"uncertainty error detection segmentation AUROC", "calibration brain tumor segmentation". Tell
me the closest prior work and whether our gap still holds. Never invent a reference.
```

### Step 4. Port the data layer from the sibling (milestone, with attribution)

```text
Step 4. Run /architect for "port shared code from qarar-research". The spec must name the source
commit (qarar-research 62caa5e) and list exactly what is ported:
experiments/0000-data-audit, experiments/0001-splits, and from experiments/common: seed.py,
runlog.py, data.py, metrics.py (keep the empty-region rule, but check it against our proposal
Table 2), model.py, training.py, cache.py, stats.py, and their tests in tests/.
NOT ported: missing.py, strategies.py, evaluation.py, 0004 to 0007 (sibling-only questions).
Adapt names to our conventions (modalities T1n, T1c, T2w, T2f; mode names single and tta).
Then /develop. Then I run the audit on our data copy and paste the summary. Only then fill
data/DATA.md with numbers from OUR audit output, and fix our split (step 1 decision) with a
leakage test grouped by patient. Branch: feat/port-data-layer.
```

### Step 5. Tracer bullet (milestone)

```text
Step 5. /scope, then /architect for the tracer bullet: one thin run through S0 to S9 on a few
cases. Train a tiny U-Net for a few iterations, predict single-pass and flip TTA (T = 8, flip
back before averaging, with a toy-volume test), compute Dice, an uncertainty map, one AUROC,
one table into writing/tables/ and a tracer PDF that builds. It must run on this laptop in
minutes. Every script has a check_*.py and a determinism test with the same seed. I run the
slow parts.
```

### Step 6. Baseline model (RQ1, milestone)

```text
Step 6. Baseline for RQ1. First the GPU memory test on the laptop (patch size, batch 1, AMP).
Then the full training plan on Kaggle (if ADR 0002 accepted): write KAGGLE.md with the pinned
commit, the tar.bin data upload (see experiments/AGENTS.md lessons), the expected GPU hours, and
the check script I run after copying results into results/. Model selection on validation only.
Report WT, TC, ET Dice and HD95 on validation. Do not touch the test set.
```

### Step 7. Uncertainty and error detection (RQ2 to RQ5, milestones)

```text
Step 7. Before any test number: write the analysis spec (hypotheses H1 to H3, metrics, paired
tests, effect sizes, multiple-testing rule, the S6 and S9 decisions from step 1) and have it
reviewed by a fresh model. I tag the frozen protocol in git (for example prereg-v1) and I write
docs/literature/test-gate.md. Then build S4 to S9: TTA vs single-pass from the same checkpoint
and the same patients, voxel AUROC/AUPRC in the tumour neighbourhood, filtered Dice, ECE,
patient-level Spearman vs Dice, cost on the 4 GB GPU. Validation first; the test set is opened
once, by me.
```

### Step 8. Writing (milestones per chapter)

```text
Step 8. Thesis chapters in writing/. Ask me for the university template, page limit, language
and spelling first. Each chapter states which RQ it answers. Every number comes from a
make_table.py output, never typed by hand. Flag any claim that answers no RQ.
```

---

## Facts to keep in mind (true on 2026-11-29)

- Data: the BraTS 2023 GLI training set already exists at `/media/noman/E0948A169489EF7A/qarar-research/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData/`. A private tar copy is on the shared Kaggle account. Treat both as read only.
- The official BraTS validation set has no public reference masks, so neither thesis uses it to score models.
- Case IDs are `BraTS-GLI-<patient>-<timepoint>`. Some patients have two timepoints, so always group by patient.
- The proposal's 19 references are unverified.
- Planned web demo (FastAPI + React) comes last, after an ADR, and shows no BraTS images publicly until the terms are confirmed.
