# Project overview

## Problem
Deep networks segment glioma regions in MRI well on average, but a mask alone does not show which parts to trust. Large models and ensembles give good uncertainty but need big GPUs. We ask whether cheap uncertainty from a compact model still works.

## Research questions
- **RQ1** How accurately does a compact 3D U-Net segment WT, TC, ET on held-out patients?
- **RQ2** Is voxel-level TTA uncertainty associated with segmentation errors? (H1: AUROC > 0.5 in the tumour neighbourhood)
- **RQ3** Does TTA uncertainty beat single-pass confidence? (H2, paired across patients)
- **RQ4** Does patient-level uncertainty predict patient-level failure? (H3: Spearman rho < 0 vs Dice)
- **RQ5** What does uncertainty cost on a 4 GB GPU?

Full text: `writing/proposal/proposal.tex`. The research gap is a working claim until the literature review (milestone 1) confirms it.

## Contribution
Empirical study (controlled, patient-level, with costs) plus a system (research web demo).

## Setup answers (Step 0)

| Item | Answer |
|---|---|
| Field | Medical image analysis, deep learning |
| University | NUST MISIS, College of IT & Computer Science, Dept. of Computer-aided Design and Engineering Design |
| Program | Data Science, direction 09.04.01 |
| Student / roll no. | Anit Hussain / not given yet |
| Supervisor | Kalitin Denis Vladimirovich |
| Template, length, deadlines | Not given. Proposal is 6 to 8 pages (7 built). Thesis template, page limit, language, defence date: **unknown, ask supervisor** |
| Contribution type | Empirical study plus system |
| Code | Python, PyTorch, MONAI; FastAPI + React for the demo |
| Machine | Dell Precision 5550, Quadro T2000 Max-Q 4 GB, Linux |
| Data | BraTS 2023 GLI, local copy (path: not recorded yet), licence to be checked |
| Writing | LaTeX (XeLaTeX), biblatex |
| Git | AI pushes and opens PRs with the description; human merges (changed 2026-11-29) |
| AI tools | Claude Code |
| Language style | Plain, short sentences |
| Spelling | Undecided (proposal uses British) |
| Ethics approval | Unknown, ask supervisor |

## Roadmap
See `docs/scope/thesis/scope.md`. 16-week plan in the proposal, Table 5.

## Definition of done
Submitted thesis PDF, working demo, reproducibility README, and every result regenerates with one command per experiment.
