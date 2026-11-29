# Review, feat/port-data-layer, 2026-11-29

**Reviewed by**: Sonnet 5.5 review subagent (author on the same family, fresh context)
**Scope**: 33 files, branch vs main (merge base 9bd9ce1)
**Verdict**: Approve with nits

## Summary
This branch ports the data layer from the sibling repo into this thesis. It adds the shared code (labels, channel order, preprocessing, metrics, model, cache, stats, run log), the S0 audit, the S1 patient split, the committed split file, and 99 fast tests. I ran `pytest -q` (99 passed, 3 slow deselected) and `ruff check .` (clean). I also checked the committed `splits.csv` myself: 1251 unique cases, 1133 patients, no patient in two splits, 797 / 168 / 168 patients, every second timepoint sits with its first. I found no sibling leftovers in the code (no stroke names, no other BraTS year labels, no copied 373.13 constant). There are no blockers and no majors. The headline issues are a stale line in `experiments/AGENTS.md` and evidence that lives only in an ignored folder.

## Minor
### 🟡 Stale lines in experiments/AGENTS.md contradict the code, `experiments/AGENTS.md` (Commands section, last bullet; Stack section)
**Problem**: The Commands section says `HD95_EMPTY_MM` "stays `None` until set from our audit". But `experiments/common/metrics.py:356` already sets it to 373.13 mm. The Stack section still says versions get pinned "once ADR 0001 is accepted", while the same line now says installed.
**Why it matters**: Every AI chat reads this file first. A later chat may "fix" a constant that is already correct, or think the penalty is unset.
**Suggested fix**: Change the bullet to say the value is set from the audit (373.13 mm, grid 240 x 240 x 155 at 1 mm), and drop the "once accepted" sentence.

### 🟡 The audit evidence is not in git, `experiments/common/metrics.py:342`, `data/DATA.md`
**Problem**: The grid constants and the many numbers in DATA.md (label sets, 33 empty ET, the 10 negative value cases, T1n vs T2f Dice 0.664) cite `results/0000-data-audit/summary.md`. `results/*` is git ignored, so the repo has no copy of that evidence.
**Why it matters**: Reproducibility rule: a reader (or the supervisor) cannot check these numbers from a clean clone without rerunning a 10 to 25 minute audit.
**Suggested fix**: Commit a small copy of `summary.md` (text only, no image data) under `docs/` or `data/`, or record the sha256 of `cases.csv` in DATA.md. Both are safe under the no MRI rule.

### 🟡 Two training transform paths can drift, `experiments/common/data.py:292` and `:319`
**Problem**: `cached_train_transforms` has flips and brain intensity augmentation. `train_transforms` (raw path) has neither. The label dtype also differs: `Preprocess` gives uint8 regions (line 228), `CachedCase` gives float32 (line 245).
**Why it matters**: If a Step 5 run uses the raw path, it trains without augmentation and with an integer label, silently. The fair comparison rule needs one training recipe.
**Suggested fix**: Build both from one shared list of augmentations, or remove the raw `train_transforms` until something needs it. Add a test that the two paths give the same keys and dtypes.

### 🟡 Stats helpers lack what the folder guide promises, `experiments/common/stats.py:228`
**Problem**: `experiments/AGENTS.md` lists "paired Wilcoxon with effect size, Spearman with CI". `paired_wilcoxon` returns only (statistic, p). There is no Spearman.
**Why it matters**: Low. The docstring says the protocol is fixed in Step 7. But the guide reads as if it exists.
**Suggested fix**: Say "planned for Step 7" in the guide, or add them with toy tests when Step 7 starts.

### 🟡 audit does not guard NaN or inf values before statistics, `experiments/0000-data-audit/audit.py:142`
**Problem**: A "nan/inf" problem is recorded, but the code then runs `np.percentile`, min, max on the same values, which give NaN or inf for that case. A float seg with NaN is also not handled by `astype(int)` at line 122.
**Why it matters**: The audit reported no such case on the real data, so this is a robustness gap only. A bad file would still be recorded as a problem, but could produce noisy summary lines.
**Suggested fix**: After recording the problem, use only finite voxels for the statistics.

## Nits
- ⚪ `experiments/common/data.py:101` and `:116`, input checks use `assert`, which Python removes under `-O`. Use `raise ValueError` for split names and counts.
- ⚪ `experiments/common/data.py:310` and `:288`, `cached_eval_transforms(cfg)` ignores `cfg`. Fine, but name it `_cfg` or drop the argument.
- ⚪ `experiments/0000-data-audit/audit.py:136`, the generator uses `a` and `b`, shadowing the volume `a` in the enclosing function. Python scopes it safely, but it reads like a bug. Rename to `lo_i, hi_i`.
- ⚪ `experiments/0001-splits/check_splits.py:91` and `:140`, paths are relative to the current folder, and `a, b = make(...)` overwrites the argparse result `a`. Works, but run from another folder it fails.
- ⚪ `experiments/0001-splits/make_splits.py:50`, Python `round` uses round half to even. In the three small ET empty strata (9, 10, 18 patients) that gives 1 to 3 test patients each. Deterministic and within tolerance, just worth a line in the spec so nobody is surprised.
- ⚪ `experiments/common/runlog.py:317`, `_toml_value` would write `nan` or `inf` as `repr`, which is not valid TOML. The round trip assert would catch it, but a clearer error is better.
- ⚪ `experiments/common/model.py:164`, the whole volume goes to the GPU before the sliding window. About 140 MB for a 240 x 240 x 155 case, fine on 4 GB, but the Step 5 memory test should confirm it.

## Strengths
- The one label and channel mapping is in `common/data.py:28-35` and pinned by a test written out in full (`test_the_one_mapping`). Files are matched by suffix, not by position, with a test that writes them out of order.
- Leakage is handled well: patient ID parsed by one regex, split by patient, checked by `check()` and by a test on the committed file. I confirmed the committed file independently.
- The HD95 penalty is computed from the audited grid, not copied from the sibling, and `region_metrics` raises instead of inventing a number.
- `assert_writable_output` is called by every writer and tested on a read only folder, which is a real proof for raw data safety on NTFS.
- Seeds, config hash and run record are in one place, and the spec records every default choice for the human to overrule.

## Test coverage
Good for a data layer. Covered: mapping, label to regions, normalisation, crop keeps tumour voxels, metrics toy cases including both empty rules, model shapes, seed determinism, run record, stats toy answers, cache round trip and test split refusal, no write guard, split leakage and determinism. Gaps: no test that `train_transforms` and `cached_train_transforms` agree (see Minor), no test for the NaN audit path, and the slow tests (real data) were not run by me by design.
