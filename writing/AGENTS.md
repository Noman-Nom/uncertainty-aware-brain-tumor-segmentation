# writing/

## Chapter map
- `proposal/proposal.tex` is the 7 page research proposal (all RQs). Build: `cd writing/proposal && latexmk -xelatex proposal.tex`.
- Thesis chapters (`00-abstract` to `07-conclusion`) are not created yet. Each will state which RQs it answers.
- `refs.bib` is shared. `figures/` holds generated figures only. `tables/` holds LaTeX tables written by each experiment's `make_table.py`; it is ignored by git and rebuilt from `results/`.

## Voice and style
Short plain sentences. First person plural ("we") for method, passive allowed in results. American spelling is not enforced yet; the proposal uses British spelling (tumour, oedema). Keep one choice per document. This is pending the supervisor's preference.

## Citations
Use keys from `refs.bib` only, `\cite{key}`. No citation without a note in `docs/literature/`. Entries stay marked unverified until the `researcher` agent checks DOI/arXiv, authors, year, and that the claim is in the paper.

## Figures and tables
Generated from `results/`. Each has a caption, a label, and a sentence in the text referring to it.

## Terminology
Regions: WT (whole tumour), TC (tumour core), ET (enhancing tumour). Modalities: T1n, T1c, T2w, T2f. "Uncertainty" means the TTA entropy map unless stated. "Baseline" means single-pass confidence. Keep these meanings everywhere.

## Do not
Pad, repeat the abstract verbatim in the conclusion, claim more than the evidence shows, leave `TODO` or `[CITE?]` in a submitted chapter, promise a Dice score.
