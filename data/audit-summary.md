<!-- Text copy of results/0000-data-audit/summary.md (git ignored), written by experiments/0000-data-audit/summarize.py from the audit the human ran on 2026-11-29. No image data. cases.csv sha256: 205a9a1ba6e127c739a59a9156b955a1e919138d3329c14e04cda706f765ea0f -->

# S0 data audit summary

## train: 1251 cases, 1133 patients
- timepoints: {'000': 1133, '001': 118}
- cases per patient: {1: 1015, 2: 118}
- shapes: {'240x240x155': 1251}
- spacing: {'1x1x1': 1251}
- orientation: {'LPS': 1251}
- t1n dtype: {'int16': 1060, 'float32': 191}
- t1c dtype: {'int16': 1059, 'float32': 192}
- t2w dtype: {'int16': 1062, 'float32': 189}
- t2f dtype: {'int16': 1059, 'float32': 192}
- cases with problems: 10
  - BraTS-GLI-00024-001: negative values t2w; negative values t2f
  - BraTS-GLI-00048-001: negative values t1n; negative values t1c; negative values t2w; negative values t2f
  - BraTS-GLI-00446-000: negative values t1n; negative values t2f
  - BraTS-GLI-00479-000: negative values t2w
  - BraTS-GLI-00540-000: negative values t2w
  - BraTS-GLI-00584-000: negative values t2w; negative values t2f
  - BraTS-GLI-00602-001: negative values t2w
  - BraTS-GLI-00630-001: negative values t1n; negative values t2w
  - BraTS-GLI-01021-000: negative values t1c; negative values t2w
  - BraTS-GLI-01332-000: negative values t1n
- brain voxels (nonzero) median: t1n=1469184; t1c=1469215; t2w=1469169; t2f=1468375
- brain mask Dice t1n vs others (min): t1c=0.935, t2w=0.975, t2f=0.664
- t1n intensity: p99 median=571, p99 range=[65, 89128], negative-value cases=4
- t1c intensity: p99 median=1030, p99 range=[89, 1101666], negative-value cases=2
- t2w intensity: p99 median=1472, p99 range=[129, 3508389], negative-value cases=8
- t2f intensity: p99 median=594, p99 range=[65, 177313], negative-value cases=4
- seg label sets: {'0,1,2,3': 1180, '0,2,3': 37, '0,1,2': 27, '0,2': 6, '0,1,3': 1}
- tumour volume WT (mL): n=1251 mean=95.97 sd=57.32 min/5/25/50/75/95/max=[2.81, 17.51, 48.26, 89.34, 136.7, 196.48, 361.78]
- tumour volume TC (mL): n=1251 mean=35.75 sd=30.00 min/5/25/50/75/95/max=[0.0, 2.14, 12.14, 28.27, 51.71, 94.56, 190.19]
- tumour volume ET (mL): n=1251 mean=21.45 sd=18.06 min/5/25/50/75/95/max=[0.0, 0.67, 7.35, 17.34, 31.42, 57.68, 111.25]
- empty ET: 33 (2.6%), empty TC: 6, empty WT: 0
- WT volume tertile edges (mL): [63.4, 118.4]
- patients with more than one case: 118 (they stay in one split)
- HD95 empty penalty: 373.13 mm (grid 240x240x155 at 1x1x1 mm)
