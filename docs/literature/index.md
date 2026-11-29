# Literature index

**Status (2026-11-29, Step 3, spec `docs/specs/thesis/0001-literature-map/`):** the 19 original `refs.bib` entries have been checked against primary records. 4 new entries were added from papers read. Notes: [review-notes.md](review-notes.md). Searches: [search-log.csv](search-log.csv) (6 queries), [candidates.csv](candidates.csv) (137 papers).

Who checked: three researcher agents first. Then the AI re-queried Crossref (menze2015, bakas2017, nair2020, abdar2021, isensee2021, wang2019tta) and the arXiv API (all arXiv-backed keys) itself on 2026-11-29; titles, years, venues, pages and first authors matched the bib. Claims were checked by the AI on abstracts or full text (see notes).

Rule (spec 0001): a key is verified only if its record matches a source opened in a chat **and** the sentence that cites it is supported. "Minor field open" names a field behind a login page.

## Original 19 entries

| Key | Used for | Record checked | Claim in proposal | Verified |
|---|---|---|---|---|
| menze2015 | BraTS benchmark | Crossref: all fields match | Supports "BraTS benchmark series"; does not describe the 2023 GLI set. Sentence reworded, `[CITE?]` for the 2023 reference | yes (series) |
| bakas2017 | BraTS TCGA labels | Crossref: all match | as menze2015 | yes (series) |
| baid2021 | BraTS 2021 | arXiv 2107.02314: match | as menze2015; nearest to our data | yes (series) |
| bakas2018 | BraTS review | arXiv 1811.02629: match (journal version not checked) | as menze2015. Not on the TCIA required list for 2021 | yes (series) |
| ronneberger2015 | U-Net | Crossref: DOI, pages match | "2D U-Net": the arXiv abstract shows 2D images | yes, minor field open (LNCS vol 9351) |
| cicek2016 | 3D U-Net | Crossref: DOI, pages match | "3D variants": title and arXiv 1606.06650 abstract (volumetric segmentation) | yes, minor field open (vol 9901) |
| isensee2021 | nnU-Net | Crossref: Nature Methods 18(2) 203-211, online 2020-12. Claim checked on the arXiv preprint 1904.08128 (different title, same work) | The old wording "matter more than architectural novelty" was not in the abstract; reworded to the abstract's claim | partial (sentence rewritten) |
| myronenko2019 | BraTS winner | Crossref: DOI, pages 311-320 | arXiv abstract: "won 1st place in the BraTS 2018 challenge"; "BraTS winners" changed to "the BraTS 2018 winner" | yes, minor field open (vol 11384) |
| gal2016 | MC dropout | PMLR v48 1050-1059 | yes | yes |
| lakshminarayanan2017 | Deep ensembles | NeurIPS 30 page | yes (title and arXiv 1612.01474 abstract) | yes |
| kendall2017 | Epistemic/aleatoric | arXiv 1703.04977 | yes, abstract quoted in notes | yes, minor field open (NeurIPS page) |
| wang2019tta | TTA uncertainty | Crossref: Neurocomputing 338, 34-45 (PMC says 335; Crossref kept); arXiv full text read | yes | yes |
| mehta2022 | QU-BraTS | Crossref: venue name fixed to "Machine Learning for Biomedical Imaging (MELBA)", number 2022:026 and DOI added | filtered Dice: yes (full text) | yes (bib fixed) |
| jungo2019 | Uncertainty reliability | Crossref: DOI, pages 48-56; arXiv full text read | old wording ("moderately aligned... depend on architecture, loss") not supported; rewritten to "miscalibrated at subject level" | partial (sentence rewritten) |
| nair2020 | MS lesion uncertainty | Crossref: all match. Claim checked on the MICCAI 2018 preprint arXiv 1808.01200, not the MedIA text | old claim **not supported** (arXiv abstract is about operating points for lesion detection); now cited only for that | partial (sentence rewritten) |
| abdar2021 | UQ review | Crossref: all match | not cited anywhere | yes (unused) |
| guo2017 | Calibration | PMLR v70 1321-1330 | calibration yes; ECE defined in the full text (arXiv 1706.04599, section "Expected Calibration Error (ECE)") | yes |
| cardoso2022 | MONAI | arXiv 2211.02701 | yes | yes |
| paszke2019 | PyTorch | NeurIPS 32 page, arXiv 1912.01703 | yes | yes, minor field open (pages 8024-8035) |

Paywalled and not read in full: none needed for the claims above. The minor open fields need the Springer or NeurIPS pages, which the human can check through the university.

## Added entries (each has a note)

| Key | Why | Source |
|---|---|---|
| jungo2020 | Closest design: softmax vs sampling uncertainty on BraTS 2018, at subject level | full text, Frontiers in Neuroscience 14:282 |
| wang2019brats | TTA uncertainty on BraTS 2018 | full text (accepted version) |
| kahl2024values | Ensembles most robust, TTA a light-weight alternative | full text, ICLR 2024 |
| shet2026goat | Recent: ensemble uncertainty vs single-model confidence on BraTS-GoAT (preprint) | full text, arXiv 2608.13223 |

## BraTS 2023 citation list
**Not found. To confirm by the human.** The Synapse BraTS 2023 page did not load for the agent (it showed only a loading message), and no adult-glioma (GLI) overview paper was found on arXiv (search of 2026-11-29 found BraTS-Africa 2305.19369 and team papers only). For BraTS 2021, the TCIA page asks users to cite Baid 2021, Menze 2015 and Bakas 2017 (agent report, not re-opened by the AI). The proposal carries a `[CITE?]` until the human copies the official list from the Synapse "Data Conditions" page. That same page should answer the data-use question that is blocked in the tracker.

## Empty-mask HD95
**Not found in the sources opened.** The BraTS 2021 paper (full text) and the BraTS 2019 evaluation page name Dice and HD95 only, with no rule for empty masks. The official BraTS 2023 evaluation code was **not opened**, so a rule may exist there. A BraTS-PEDs 2023 paper (snippet only) uses a penalty of 374 for failed detection. The value 373.13 mm appears in third-party papers (snippets only, not opened). The protocol fixed in Step 1 (one empty mask gives HD95 = the image diagonal in mm from our audit) stays as it is. The thesis should state it as **our** rule, not as BraTS policy.

## Gap
**Closest prior work:**
- Jungo et al. 2020 (jungo2020): softmax baseline vs MC dropout, ensembles and others on BraTS 2018, at subject level, for error localisation and failure detection. No TTA.
- Wang et al. 2019 (wang2019tta, wang2019brats): TTA beats a single prediction on BraTS 2017/2018. Voxel and structure level only. No error-detection AUROC against softmax confidence, no cost.
- Also related: QU-BraTS (challenge ranking of uncertainty with filtered Dice), ValUES (TTA as a cheap alternative, on non-brain data), and Shet et al. 2026 (ensembles, BraTS-GoAT, preprint).

**What is already known (so not our claim):** TTA as an uncertainty estimate, TTA beating a single prediction on BraTS, and subject-level miscalibration of uncertainty.

**Revised gap (AI default, human may override):** no paper we read puts all of the following in one matched protocol:
1. flip TTA uncertainty against the **same checkpoint's** single-pass softmax confidence;
2. on BraTS 2023 GLI;
3. judged by voxel-level error detection (AUROC/AUPRC) and calibration, with a **paired patient-level** test;
4. with the extra compute cost of TTA measured on a 4 GB commodity GPU.

Each element exists on its own. The contribution is the controlled combination, not a new method. This matches the proposal callout, items (i) to (iii). The search covered 6 OpenAlex queries and about 10 papers read, so this is a working claim. It must be rechecked at the test gate (`test-gate.md`, written by the human), especially against new 2026 preprints.
