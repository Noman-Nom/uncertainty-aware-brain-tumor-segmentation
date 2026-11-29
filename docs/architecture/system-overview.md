# System overview

**Status:** design only. No stage below is built yet. Each stage gets a spec in `docs/specs/thesis/` before any code is written.
**Source of truth for metrics:** proposal Table 2 (`writing/proposal/proposal.tex`, label `tab:eval`). This file maps that protocol onto code and folders. It never redefines a metric. If the two disagree, the proposal wins and this file is corrected.

## Pipeline in one line

BraTS case (T1n, T1c, T2w, T2f + labels) -> audit -> fixed patient split -> normalise and crop -> train compact 3D U-Net on patches -> sliding-window inference, single pass and 8-flip TTA -> probability and entropy maps -> segmentation, error-detection, calibration and cost metrics -> paired statistics -> thesis tables and figures -> demo export.

The baseline is single-pass uncertainty from the **same checkpoint**. TTA and the baseline see the same patients, the same checkpoint and the same seed. Only the number of passes differs. This is what makes RQ3 a fair, paired comparison.

## Diagram

```
 data/raw/  (read only; path in BRATS_DATA_DIR)
      |
 S0 audit ----------> data/manifest.csv          committed: case_id, patient_id, timepoint, shapes, spacing, label values, hashes
      |
 S1 split ----------> data/splits/splits.csv     committed: case_id, patient_id, split   (70/15/15 by patient, fixed seed)
      |
 S2 preprocess        MONAI transforms in common/data.py, on the fly (optional cache in data/processed/, ignored)
      |
 S3 train ----------> results/0003-baseline/<run>/   best.pt (by val Dice), train_log.csv, run.json
      |
 S4 infer             one checkpoint, two modes, same sliding window
      |-- single pass:  p(x)          -> entropy H_1(x), and 1 - max(p, 1-p)
      |-- TTA, T = 8:   p_bar(x)      -> entropy H_T(x), variance across passes
      |   (+ wall time and peak GPU memory per case, for S8)
      v
 S5 segmentation      S6 error detection        S7 calibration     S8 cost
   Dice, sens, HD95     AUROC, AUPRC in the        ECE per region     extra time and peak
   per patient          tumour neighbourhood,      single vs TTA      memory per case
                        filtered Dice, patient rho
   (RQ1)                (RQ2 H1, RQ3 H2, RQ4 H3)   (secondary)        (RQ5)
      \___________________________|__________________________|______________/
                                  |
 S9 statistics + tables   results/<exp>/<run>/*.csv -> writing/tables/*.tex, writing/figures/*.pdf
                                  |
 S10 demo export          precomputed outputs for a few permitted cases -> app/   (blocked on data terms)
```

## Stages

| Stage | What it does | Input | Output | Planned folder | Answers |
|---|---|---|---|---|---|
| S0 audit | Count cases and patients; parse `BraTS-GLI-<patient>-<timepoint>`; check each case has 4 modalities and a label; shapes, spacing, orientation; which label values occur | `data/raw/` | `data/manifest.csv`, `results/0000-data-audit/report.md` | `0000-data-audit` | prerequisite |
| S1 split | 70/15/15 **by patient**, fixed seed: all timepoints of one patient go to the same split. Pilot subset (50 to 100 cases) is drawn from train only | manifest | `data/splits/splits.csv` | `0001-splits` | prerequisite; leakage test |
| S2 preprocess | z-score per modality over non-zero voxels; crop to brain box; labels to WT/TC/ET channels (mapping from S0, tested); augmentation on train only | raw + split | tensors in memory | `common/data.py` | prerequisite |
| S3 train | Compact residual 3D U-Net, 4 in, 3 sigmoid out; Dice + cross-entropy; AdamW, cosine; mixed precision; batch 1; patch size from a GPU memory test | train + val | checkpoint, log, `run.json` | `0003-baseline` | RQ1 |
| S4 infer | Sliding window with overlap. Single pass, then T = 8 flip combinations (every subset of the 3 axes), flipped back and averaged | checkpoint + val or test | per-case rows; full maps only for demo and figure cases | `0004-uncertainty` | inputs for RQ1 to RQ5 |
| S5 segmentation | Dice, sensitivity, HD95 per region per patient; empty-mask rules defined once in `common/metrics.py` | S4 | `seg_metrics.csv` | `0004-uncertainty` | RQ1 |
| S6 error detection | Error = prediction differs from reference, inside the tumour neighbourhood (dilated union of predicted and reference WT). AUROC and AUPRC per patient. Filtered Dice curve and its area. Patient mean uncertainty in the predicted tumour vs 1 - Dice | S4 | `error_detection.csv`, `patient_level.csv` | `0005-error-detection` | RQ2 (H1), RQ3 (H2), RQ4 (H3) |
| S7 calibration | Expected calibration error of region probabilities, single pass vs TTA | S4 | `calibration.csv` | `0005-error-detection` | secondary |
| S8 cost | Extra wall time and peak GPU memory of TTA over single pass, per case | S4 timings | `cost.csv` | `0004-uncertainty` | RQ5 |
| S9 stats + tables | Bootstrap 95 % CI; paired Wilcoxon signed-rank over test patients with effect size; Spearman rho with CI; LaTeX tables | S5 to S8 CSVs | `writing/tables/`, `writing/figures/` | `make_table.py` in each experiment | all RQs |
| S10 demo export | Precomputed outputs for a few cases the data terms allow | S4 maps | files read by `app/` | later | demo |

Example: for case `BraTS-GLI-00005-000` in the test split, S4 writes one row per mode (`single`, `tta`). S6 reads both rows and adds an AUROC per mode. S9 pairs the two AUROCs across all test patients for the Wilcoxon test of H2.

## Case vs patient

A case ID is `BraTS-GLI-<patient>-<timepoint>`. Some patients have more than one timepoint (for example `BraTS-GLI-00008-000` and `BraTS-GLI-00008-001`). Splitting by case would put two scans of one patient in train and test, which is leakage. So:
- S1 groups by `patient_id`; the split test fails if one patient appears in two splits.
- Statistics are over **patients**. A patient with two test timepoints counts once: each metric is averaged over the patient's cases first, so each patient is one TTA-vs-single pair in the Wilcoxon test, and the bootstrap resamples patients (decided 2026-11-29; the S9 spec carries it).

## Validation and test discipline

- **Validation data choose:** the checkpoint (best val Dice), the patch size, and the threshold grid for filtered Dice. The neighbourhood radius is **not** chosen on validation data (see below).
- **Test data are run once,** after the S4 to S6 spec is frozen and tagged (for example `git tag prereg-v1`). Any later protocol change is reported as a deviation.
- **Fixed in advance (decided 2026-11-29, Step 1; the S5 and S6 specs carry these):**
  - Neighbourhood dilation radius: 5 voxels for the primary analysis. 2 and 10 voxels are reported as secondary sensitivity results, stated as such before any result. 5 voxels is about 5 mm only if our audit confirms 1 mm spacing. The value is a judgment, not taken from a paper.
  - HD95 and Dice with empty masks, per region per patient: both empty gives HD95 = 0 and Dice = 1. Exactly one empty gives HD95 = the image diagonal in mm (computed from our audit's shape and spacing) and Dice = 0. Every table reports how many cases hit each rule. Whether BraTS uses a similar fixed penalty is unverified until the literature milestone.

## Storage budget

A full float16 probability map is about 240 x 240 x 155 x 3 x 2 bytes, roughly 53 MB per case per mode. Maps for all ~190 test cases in both modes would be about 20 GB. So S4 computes metrics on the fly and stores only per-case CSV rows. Full maps are kept only for the few demo and figure cases.

## Threats to validity (running list)
- One dataset (BraTS 2023 GLI), no external validation.
- One architecture and one uncertainty family; MC dropout only if time permits.
- Small network on small patches may segment poorly, which limits error analysis.
- TTA flips may be correlated with the model's own symmetry, so uncertainty may be low even when wrong.
- Local BraTS label mapping must be verified; a wrong mapping would invalidate all results.
- Multiple seeds depend on compute budget.
- Hyperparameters tuned only on validation data; test set used once.
- The neighbourhood definition changes AUROC: a wide neighbourhood adds easy background voxels and inflates it.
