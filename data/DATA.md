# Datasets

| Field | BraTS 2023 GLI (training) |
|---|---|
| Source | Official BraTS 2023 challenge distribution (exact URL: to record) |
| Licence / terms | **To confirm**: does each student need their own Synapse registration, or does the lab's access cover Anit? Must be confirmed before the first Kaggle upload, any publication or any public demo |
| Version / date downloaded | Not recorded |
| Local path | The sibling's copy `/media/noman/E0948A169489EF7A/qarar-research/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData/`, set as `BRATS_DATA_DIR` in `.env` (decided 2026-11-29). **Read only, enforced by code**: the NTFS folder is writable by everyone, so a no-write test (planned in Step 4, not built yet) fails if any output path is under `BRATS_DATA_DIR` |
| Hash (sha256) | Not computed; the audit script will produce a manifest |
| Size | Not recorded. 1,251 case folders (`BraTS-GLI-<patient>-<timepoint>`) seen by `ls` on 2026-11-29. Patient count not known until our audit runs |
| Download | Already downloaded manually; command not recorded |
| Ethics approval | Unknown, ask supervisor |
| Known issues | Separate BraTS validation set appears to have no reference masks, so it is not used for supervised metrics |

Raw data is never committed. Only two derived files are committed, and neither holds image data:
- `data/manifest.csv`, written by `experiments/0000-data-audit/` (case ID, patient ID, timepoint, files present, shape, spacing, label values, sha256)
- `data/splits/splits.csv`, written by `experiments/0001-splits/` (case ID, patient ID, split; split by patient)

Case IDs are `BraTS-GLI-<patient>-<timepoint>`. Some patients have more than one timepoint, so the split groups by patient.

`data/processed/` is an optional local cache and is ignored by git.
