# Uncertainty-Aware Brain Tumor Segmentation from Multimodal MRI

Master's thesis project (NUST MISIS, Data Science, 09.04.01). Student: Anit Hussain. Supervisor: Kalitin Denis Vladimirovich.

We train a compact 3D U-Net on BraTS 2023 GLI under a 4 GB GPU budget and test whether test-time-augmentation uncertainty finds unreliable predictions better than single-pass softmax confidence. A research web demo is planned. This is not a clinical tool.

## Status
Proposal written. Experiments, data audit and the web app are not started. See `context/progress-tracker.md`.

## Build the proposal PDF
Needs XeLaTeX, latexmk, biber and the Times New Roman font.

    cd writing/proposal
    latexmk -xelatex proposal.tex

Output: `writing/proposal/proposal.pdf`.

## Reproduce results
Not available yet. When experiments exist, one command per experiment will be listed here and in `experiments/AGENTS.md`.

## Repo map
- `writing/` proposal, thesis chapters, `refs.bib`
- `experiments/` experiment code (not started)
- `data/` dataset notes only; MRI is never committed
- `docs/` scope, specs, ADRs, literature notes, reviews
- `context/` overview and progress tracker
- `app/` web demo (not started)
- `AGENTS.md` rules for AI tools; `.claude/` workflow skills
