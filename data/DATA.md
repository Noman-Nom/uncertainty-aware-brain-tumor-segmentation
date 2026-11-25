# Datasets

| Field | BraTS 2023 GLI (training) |
|---|---|
| Source | Official BraTS 2023 challenge distribution (exact URL: to record) |
| Licence / terms | **Not yet checked.** Check before any publication or public demo |
| Version / date downloaded | Not recorded |
| Local path | Not recorded (set `BRATS_DATA_DIR` in `.env`) |
| Hash (sha256) | Not computed; the audit script will produce a manifest |
| Size | Not recorded. About 1,251 patient folders were observed earlier |
| Download | Already downloaded manually; command not recorded |
| Ethics approval | Unknown, ask supervisor |
| Known issues | Separate BraTS validation set appears to have no reference masks, so it is not used for supervised metrics |

Raw data is never committed. Only two derived files are committed, and neither holds image data:
- `data/manifest.csv`, written by `experiments/0000-data-audit/` (case ID, patient ID, timepoint, files present, shape, spacing, label values, sha256)
- `data/splits/splits.csv`, written by `experiments/0001-splits/` (case ID, patient ID, split; split by patient)

Case IDs are `BraTS-GLI-<patient>-<timepoint>`. Some patients have more than one timepoint, so the split groups by patient.

`data/processed/` is an optional local cache and is ignored by git.
