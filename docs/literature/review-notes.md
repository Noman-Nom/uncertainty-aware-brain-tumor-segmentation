# Literature review notes

One section per paper **opened in this repo's chats**. "Opened" means: the PDF text, the arXiv abstract, or the registry record (Crossref, PMLR, NeurIPS, PMC) was read in a chat and the source is named. A paper known only from its title is not here. PDFs and text copies are in `~/literature-pdfs` (never git); the file name is the OpenAlex id (`W...`) or `arxiv-<id>`.

Started 2026-11-29 (Step 3, spec `docs/specs/thesis/0001-literature-map/`). Searches: `search-log.csv`.

Levels used below:
- **full text**: the PDF text was opened and the claim was searched in it
- **abstract**: only the abstract (arXiv API, PMC or proceedings page) was opened
- **record**: only bibliographic metadata (Crossref, proceedings page) was opened

---

## A. Closest prior work (for the gap)

### wang2019tta: TTA aleatoric uncertainty (Neurocomputing 2019)
- Source: arXiv 1807.07356 full text (`arxiv-1807.07356.pdf`); Crossref 10.1016/j.neucom.2019.01.103 gives volume 338, pages 34-45, April 2019. The OpenAlex open link failed.
- What they did: they formulate TTA as Monte Carlo sampling over an image acquisition model (flip, rotation, scale, noise). They compare TTA, test-time dropout (TTD) and TTA + TTD with one trained 3D U-Net on BraTS 2017 training data (285 studies), using N = 40 samples, plus 2D fetal brain data.
- Finding (abstract): "our test-time augmentation outperforms a single-prediction baseline and dropout-based multiple predictions"; TTA uncertainty "helps to reduce overconfident incorrect predictions".
- Meaning for us: **TTA against a single prediction on brain tumour MRI is not new.** It is the method we use. Their evaluation is voxel and structure level, on BraTS 2017, with no compute cost on a small GPU and no patient-level paired test.

### wang2019brats: TTA for BraTS 2018 (BrainLes 2018, LNCS)
- Source: full text of the King's Research Portal accepted version (`W2969913432.pdf`); DOI 10.1007/978-3-030-11726-9_6 (from candidates.csv). Authors: Wang, Li, Ourselin, Vercauteren.
- Finding (abstract): rotation, flip, scale and noise at test time "can achieve higher segmentation accuracy and obtain uncertainty estimation" on the BraTS 2018 training and validation sets.
- Meaning for us: TTA uncertainty on BraTS already exists. The paper does not evaluate whether the uncertainty finds errors (the word "error" does not occur in the text copy).

### jungo2020: uncertainty quality for brain tumour segmentation (Frontiers in Neuroscience 2020)
- Source: full text (`W3015910149.pdf`); DOI 10.3389/fnins.2020.00282. Authors: Jungo, Balsiger, Reyes.
- What they did: U-Net-like models on BraTS 2018 (285 subjects). They compare softmax/sigmoid uncertainty (the single-pass baseline), MC dropout, ensembles, aleatoric and auxiliary methods. Evaluation covers calibration, segmentation error localisation and segmentation failure detection, at the dataset level and the **subject** level.
- Finding (abstract): methods are "typically well-calibrated when evaluated at the dataset level. Evaluated at the subject level, we found notable miscalibrations and limited segmentation error localization".
- **No TTA.** The text says "we did not perform any data augmentation".
- Meaning for us: this is the **closest design**: a single-pass softmax baseline against sampling methods on BraTS, at subject level, with error localisation. Our study adds TTA, which they did not test, plus BraTS 2023 data, a paired patient-level test and compute cost.

### jungo2019: reliability of uncertainty estimates (MICCAI 2019)
- Source: arXiv 1907.03338 full text (`arxiv-1907.03338.pdf`); Crossref 10.1007/978-3-030-32245-8_6, pages 48-56.
- Finding (abstract): "current uncertainty methods perform similarly and although they are well-calibrated at the dataset level, they tend to be miscalibrated at subject-level". Auxiliary networks are a valid alternative.
- Meaning for us: this supports the claim that per-patient behaviour can differ from pooled numbers. It does **not** say "moderately aligned with errors" or "depend on architecture and loss". The proposal sentence is rewritten to match.

### mehta2022: QU-BraTS (MELBA 2022)
- Source: full text (`W4362458848.pdf`); DOI 10.59275/j.melba.2022-354b (candidates.csv; researcher agent confirmed it on Crossref). arXiv 2112.10074.
- What it is: BraTS 2020 uncertainty challenge. Its score filters voxels above uncertainty thresholds and computes Dice on the voxels that remain, plus the ratio of filtered true positives and true negatives.
- The phrase "test-time augmentation" does not occur in the text copy (0 hits). The participant methods were not read one by one.
- Meaning for us: this is the source of the filtered-Dice idea in proposal Table 2. It is a challenge ranking, not a matched TTA-vs-softmax comparison.

### kahl2024values: ValUES (ICLR 2024)
- Source: full text (`W4390963095.pdf`); arXiv 2401.08501. Authors: Kahl, Lüth, Zenk, Maier-Hein, Jaeger.
- Finding (abstract): "while ensembles are performing most robustly across the different downstream tasks and settings, test-time augmentation often constitutes a light-weight alternative". It covers failure detection among other tasks.
- No BraTS (0 hits in the text copy).
- Meaning for us: this supports the proposal claim "ensembles usually strongest, TTA cheaper", which had no citation. It is a framework study on other datasets.

### shet2026goat: deep-ensemble reliability on BraTS-GoAT (arXiv 2608.13223, 2026)
- Source: full text (`W7203451509.pdf`). Authors: Shet, Liang, Zhang. Preprint, not peer reviewed.
- What they did: nnU-Net, 5-fold, plus a 3-seed deep ensemble. They evaluate calibration and error detection per region and per case, with synthetic corruptions as a stand-in for scanner shift.
- Finding (abstract): "single model's confidence stays flat while its accuracy and calibration degrade"; ensemble disagreement is "a more sensitive case-level indicator of acquisition shift than single-model confidence".
- Meaning for us: this is recent and close in spirit (uncertainty vs single-model confidence, per case, on BraTS data). It uses ensembles, not TTA, and a large model. **Recheck before the test gate.**

### mcdropout-degradation 2026 (arXiv 2607.22727)
- Source: abstract in full text (`W7171532268.pdf`). Preprint.
- What they did: U-Net and Attention U-Net with MC dropout on a **synthetic** BraTS-protocol phantom, under 8 corruption types. Failure-flagging AUROC 0.843.
- Meaning for us: not real patients and not TTA. Context only. Not added to refs.bib.

### devries2018: uncertainty to predict segmentation quality (arXiv 1807.00502)
- Source: PDF downloaded (`W2810337461.pdf`); only the title and authors were read (DeVries, Taylor). **Not read further.** It is listed for a later pass.

### rethinking-decision 2026 (arXiv 2604.13262)
- Source: full text, two passages. MC dropout and TTA with deferral rules on retinal vessels. Not brain. Context only.

---

## B. Method and background references (verification pass)

Checked by researcher agents against Crossref, arXiv, PMLR, NeurIPS and PMC on 2026-11-29. The AI re-opened the arXiv abstracts of myronenko2019, isensee2021 (arXiv 1904.08128) and ronneberger2015, and the Crossref record of wang2019tta.

- **ronneberger2015**: Crossref DOI, authors, title, pages 234-241 match. The arXiv 1505.04597 abstract shows 2D images (512x512, EM stacks), so "2D U-Net" holds. The LNCS volume 9351 is not confirmed (Springer login page).
- **cicek2016**: Crossref DOI, authors, title, pages 424-432 match. The title supports "3D variants". Volume 9901 is not confirmed.
- **isensee2021**: Crossref: Nature Methods 18(2) 203-211, online 2020-12-07. The arXiv abstract supports "systematic adaptation" ("Without manual tuning, nnU-Net surpasses most specialised deep learning pipelines in 19 public international competitions"). It does **not** literally say "matters more than architectural novelty". The proposal sentence is softened.
- **myronenko2019**: Crossref DOI, pages 311-320. The arXiv 1810.11654 abstract says "won 1st place in the BraTS 2018 challenge". The proposal now says "the BraTS 2018 winner" (singular). Volume 11384 is not confirmed.
- **cardoso2022**: arXiv 2211.02701 matches. This is the MONAI framework paper.
- **paszke2019**: NeurIPS 32 proceedings page and arXiv 1912.01703 match. Pages 8024-8035 are not shown on either page.
- **gal2016**: PMLR v48 1050-1059 matches. This is the MC dropout paper.
- **lakshminarayanan2017**: NeurIPS 30 page matches. Deep ensembles.
- **kendall2017**: arXiv 1703.04977 abstract: "epistemic uncertainty accounts for uncertainty in the model"; "Aleatoric uncertainty captures noise inherent in the observations." It is NIPS 2017 per the arXiv comment; the proceedings page was not opened.
- **nair2020**: Crossref: Medical Image Analysis 59, 101557, 2020. The arXiv 1808.01200 abstract is about MC dropout uncertainty measures for MS lesion detection and choosing operating points. It does **not** support "uncertainty maps only moderately aligned with errors". It is removed from that sentence and kept as an example of uncertainty-based lesion detection.
- **abdar2021**: Crossref: Information Fusion 76, 243-297. It is not cited anywhere in the writing. The entry is kept, unused.
- **guo2017**: PMLR v70 1321-1330 matches. The abstract states that modern networks are poorly calibrated. The ECE definition was not checked in the full text.
- **menze2015, bakas2017, baid2021, bakas2018** and the official BraTS 2023 citation list: see section C.

## C. BraTS dataset references, citation list, HD95 rule

Source: a researcher agent's report (2026-11-29). It opened Crossref for menze2015 and bakas2017, arXiv for baid2021 and bakas2018, the BraTS 2021 full text and the TCIA BraTS 2021 page. The AI ran one arXiv title search itself.
- **menze2015**: IEEE TMI 34(10) 1993-2024, DOI 10.1109/TMI.2014.2377694. All fields match.
- **bakas2017**: Scientific Data 4, 170117, DOI 10.1038/sdata.2017.117. All fields match.
- **baid2021**: arXiv 2107.02314 (BraTS 2021). Match.
- **bakas2018**: arXiv 1811.02629 (BraTS results review). Match. Only the arXiv version was checked.
- None of the four describes the BraTS 2023 GLI set itself. They are cited for the benchmark series. The official 2023 reference is still to be found (`[CITE?]` in the proposal).
- **TCIA 2021 required citations** (agent, not re-opened): Baid 2021 (flagship), Menze 2015, Bakas 2017, plus a TCIA paper (Clark et al. 2013, not opened).
- **BraTS 2023 list**: not found. The Synapse page did not load. On arXiv, only BraTS-Africa (2305.19369) and team papers turned up.
- **Empty-mask HD95**: no official rule. The BraTS 2021 paper and the BraTS 2019 evaluation page name the metrics only. The 373.13 mm value is found only in third-party papers (snippets).
