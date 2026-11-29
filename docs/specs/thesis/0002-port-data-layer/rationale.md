# 0002. Port the data layer: rationale

**Why port instead of write.** The sibling's data code has already been through its own reviews on the same BraTS 2023 GLI files and the same laptop. It covers the traps we would hit too: stray `*.nii` folders next to the files, float-typed label files, cases with several timepoints, and a crop that could cut tumour voxels. Writing it again would cost a milestone and could bring back bugs it already fixed. The cost of porting is attribution and an exact list of changes, both recorded in `index.md`.

**Why code, but not numbers.** The two theses must stay independent (AGENTS.md, "Separate theses"). So every constant that describes the data was removed:
- the HD95 penalty of 373.13 mm
- the case count of 1251
- the FLAIR mask flag threshold of 0.9

Our audit sets them again or they are dropped. Example: `common/metrics.py` raises an error rather than score an empty mask with an unset penalty. A forgotten step then fails loudly instead of putting the sibling's number into our tables.

**Why our own split.** Step 1 chose an independent split. The proposal fixes 70/15/15 by patient; the sibling uses 70/10/20 with seed 42. A different seed (2026) and different fractions mean no patient assignment is shared by design. The stratification rule (WT volume tertile × any empty ET) is reused because it is a method, not a result. It balances tumour size, which drives Dice, and empty-ET cases, which drive the empty-mask rule. That matters for the paired test of TTA against single pass.

**Why no clipping.** Our S2 protocol says z-score over non-zero voxels. Clipping at 0.5/99.5 is a reasonable choice, but nobody here decided it. Copying it silently would change the protocol without a record. The option stays, off by default.

**Why `predict_probs`.** Flip TTA averages the 8 flipped-back probability maps and then thresholds them. A `predict` that thresholds inside would make TTA average binary masks, which is a different method. The single-pass mode uses the same function with T = 1, so both modes share one code path. That is the fair-comparison rule.

**Why `training.py` waits.** It is 563 lines and mixes the sibling's missing-modality strategies into the loop. Its tests exercise the sibling's 0003 scripts. In Step 5 we know our tracer config, so the port can be cut to what we use and tested on CPU in the same change.

**Why the no-write guard in code.** The data folder is on NTFS and writable by everyone (`DATA.md`), so file permissions do not protect it. A guard that every writer calls, plus a test on a read-only toy folder, turns the rule "raw data is read only" into something a test checks.
