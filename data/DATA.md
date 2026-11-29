# Datasets

| Field | BraTS 2023 GLI (training) |
|---|---|
| Source | Official BraTS 2023 challenge distribution (exact URL: to record) |
| Licence / terms | **Use confirmed by the human (2026-11-30): Anit is fully allowed to use this dataset**, including on Kaggle. Still to do: copy the official terms text and citation list from the Synapse "Data Conditions" page here. A public demo that shows BraTS images stays off until that text is here and allows it |
| Version / date downloaded | Not recorded |
| Local path | The sibling's copy `/media/noman/E0948A169489EF7A/qarar-research/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData/`, set as `BRATS_DATA_DIR` in `.env` (decided 2026-11-29). **Read only, enforced by code**: the NTFS folder is writable by everyone, so every writer calls `assert_writable_output` (`experiments/common/data.py`), which refuses any path under `BRATS_DATA_DIR`; `tests/test_no_write.py` checks it (spec 0002, built 2026-11-29) |
| Hash (sha256) | Not computed. The sha256 manifest is deferred (spec 0002, decision 8) to before the first Kaggle upload |
| Size | Size on disk not recorded. **Our audit (run by the human 2026-11-29, `results/0000-data-audit/summary.md`, committed text copy `data/audit-summary.md`, `cases.csv` sha256 `205a9a1b...65ea0f`):** 1,251 labelled cases from **1,133 patients**; 1,015 patients with one case and 118 with two (timepoints 000 and 001). Every case is 240 x 240 x 155 voxels at 1 x 1 x 1 mm, orientation LPS, all four sequences present |
| Download | Already downloaded manually; command not recorded |
| Kaggle copy | Already on Kaggle (the human, 2026-11-30): the private dataset with `brats-gli-train.tar.bin` on Anit's Kaggle account, uploaded for and used by the sibling thesis qarar-research. No new upload is planned. Same raw files as `BRATS_DATA_DIR`, so the same terms question above applies to using it here. Exact Kaggle dataset slug: to record in `experiments/0003-baseline/KAGGLE.md` (milestone 3). `KAGGLE.md` (cell 2) checks that the unpacked copy matches our split before any cache or training: 1,251 case folders equal to the `case_id` list of `data/splits/splits.csv`, each with its 5 `.nii.gz` files (AI default 2026-11-30, human may override: this replaces the planned `cases.csv` sha256 comparison, which would rerun the audit inside GPU time and could false alarm on float rounding on another CPU; `preprocess.py --verify` then recomputes cases from the raw files). GPU quota is shared with the sibling (about 30 h per week reported there; to confirm) |
| Ethics approval | Unknown, ask supervisor |
| Known issues | Separate BraTS validation set appears to have no reference masks, so it is not used for supervised metrics |
| Labels (code) | `common/data.py`: 1 NCR, 2 ED, 3 ET; WT = {1,2,3}, TC = {1,3}, ET = {3}; channels T1n, T1c, T2w, T2f. **Confirmed by our audit**: no value outside {0,1,2,3}. Label sets: {0,1,2,3} 1,180 cases, {0,2,3} 37, {0,1,2} 27, {0,2} 6, {0,1,3} 1 |
| Empty regions (audit) | ET empty in 33 cases (2.6 %), TC empty in 6, WT empty in 0. These cases hit the empty-mask rule (HD95 penalty 373.13 mm = diagonal of the 240 x 240 x 155 grid at 1 mm, set in `common/metrics.py`) |
| Tumour volume (audit) | WT median 89.3 mL (range 2.8 to 361.8), TC median 28.3 mL, ET median 17.3 mL. WT tertile edges 63.4 and 118.4 mL (used for split strata) |
| Intensity issues (audit) | 10 cases have negative voxel values in one or more sequences (00024-001, 00048-001, 00446-000, 00479-000, 00540-000, 00584-000, 00602-001, 00630-001, 01021-000, 01332-000). Kept: normalisation counts every non-zero voxel as brain. Stored as int16 in about 1,060 cases and float32 in about 190 per sequence. p99 intensity varies widely across cases (for example T2w 129 to 3,508,389), which per-case z-scoring absorbs. Lowest brain-mask Dice T1n vs T2f is 0.664 (T1c 0.935, T2w 0.975): recorded, no case dropped (AI default) |

Raw data is never committed. Only two derived files are committed, and neither holds image data:
- `data/manifest.csv` (planned, not built yet; spec 0002 decision 8): case ID, patient ID, timepoint, shape, spacing, label values, sha256. Until then the audit table is `results/0000-data-audit/cases.csv` (not committed)
- `data/splits/splits.csv`, written by `experiments/0001-splits/make_splits.py` (`case_id, patient_id, timepoint, split, stratum`; 70/15/15 by patient, seed 2026, strata = WT volume tertile x any empty ET). Made 2026-11-29: **797 / 168 / 168 patients** (886 / 184 / 181 cases) for train / val / test; the 118 second-timepoint cases split 89 / 16 / 13. `check_splits.py` passed and a regenerated copy matches

Case IDs are `BraTS-GLI-<patient>-<timepoint>`. Some patients have more than one timepoint, so the split groups by patient.

`data/processed/` is an optional local cache and is ignored by git.
