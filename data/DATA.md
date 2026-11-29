# Datasets

| Field | BraTS 2023 GLI (training) |
|---|---|
| Source | Official BraTS 2023 challenge distribution (exact URL: to record) |
| Licence / terms | **To confirm**: does each student need their own Synapse registration, or does the lab's access cover Anit? Must be confirmed before the first Kaggle upload, any publication or any public demo |
| Version / date downloaded | Not recorded |
| Local path | The sibling's copy `/media/noman/E0948A169489EF7A/qarar-research/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData/`, set as `BRATS_DATA_DIR` in `.env` (decided 2026-11-29). **Read only, enforced by code**: the NTFS folder is writable by everyone, so every writer calls `assert_writable_output` (`experiments/common/data.py`), which refuses any path under `BRATS_DATA_DIR`; `tests/test_no_write.py` checks it (spec 0002, built 2026-11-29) |
| Hash (sha256) | Not computed. The sha256 manifest is deferred (spec 0002, decision 8) to before the first Kaggle upload |
| Size | Not recorded. 1,251 case folders (`BraTS-GLI-<patient>-<timepoint>`) seen by `ls` on 2026-11-29. Patient count, timepoints, grid, label sets and empty-ET count: **to fill from our audit** (`results/0000-data-audit/summary.md`, spec 0002 part B). A 3-case smoke check (2026-11-29) read 3 cases without problems; that is not a dataset fact |
| Download | Already downloaded manually; command not recorded |
| Ethics approval | Unknown, ask supervisor |
| Known issues | Separate BraTS validation set appears to have no reference masks, so it is not used for supervised metrics |
| Labels (code) | `common/data.py`: 1 NCR, 2 ED, 3 ET; WT = {1,2,3}, TC = {1,3}, ET = {3}; channels T1n, T1c, T2w, T2f. The label set is **to confirm** against our audit's `seg_labels` |

Raw data is never committed. Only two derived files are committed, and neither holds image data:
- `data/manifest.csv` (planned, not built yet; spec 0002 decision 8): case ID, patient ID, timepoint, shape, spacing, label values, sha256. Until then the audit table is `results/0000-data-audit/cases.csv` (not committed)
- `data/splits/splits.csv`, written by `experiments/0001-splits/make_splits.py` (`case_id, patient_id, timepoint, split, stratum`; 70/15/15 by patient, seed 2026, strata = WT volume tertile x any empty ET). Not made yet: the human runs it after the audit

Case IDs are `BraTS-GLI-<patient>-<timepoint>`. Some patients have more than one timepoint, so the split groups by patient.

`data/processed/` is an optional local cache and is ignored by git.
