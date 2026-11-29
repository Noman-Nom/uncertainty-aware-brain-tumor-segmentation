# 0002. Port the data layer from qarar-research: build spec

**Status**: built 2026-11-29 (kickoff Step 4, branch `feat/port-data-layer`). Code and fast tests are done. Part B is done too (same day): the human ran the audit, then the AI set the HD95 penalty, filled `data/DATA.md`, and made and checked the split.
**Answers**: prerequisites for every RQ. These are the pipeline stages S0 (audit), S1 (split) and S2 (preprocess) in `docs/architecture/system-overview.md`, plus the shared metric, statistics and run-record code used by S5 to S9.

## Goal
Reuse the sibling's tested data code instead of writing it again. Adapt it to our names and our protocol, and keep none of its numbers.

## Source and attribution
- Source: `/media/noman/E0948A169489EF7A/qarar-research`, commit **`62caa5e`**. Read with `git archive`; the sibling repo was not edited.
- Each ported file names the source in its docstring.
- **Owed in Step 8:** one acknowledgement sentence in the thesis, naming the sibling thesis and this commit.

## What is ported

| Our file | From (62caa5e) | What changed |
|---|---|---|
| `experiments/common/data.py` | `common/data.py` | Modality names `T1n, T1c, T2w, T2f`. Columns `case_id`, `patient_id`, `split` (were `case`, `subject`, `fold`). `subject_of` becomes `patient_of` plus `parse_case_id`; `fold_cases` becomes `split_cases`; `select_subjects` becomes `select_cases`, without the FLAIR flag. Normalisation defaults to plain z-score with no clipping (our S2). New: `env_value`, `brats_data_dir`, `assert_writable_output` (the no-write guard), `SPLITS`, `DEV_SPLITS` |
| `experiments/common/metrics.py` | `common/metrics.py` | The sibling constant 373.13 mm is removed. `HD95_EMPTY_MM = None` until our audit sets it. New `image_diagonal_mm(shape, spacing)`. A region with exactly one empty mask and no penalty set **raises** instead of using a number. "BraTS convention" is no longer claimed; this is our rule from Step 1 |
| `experiments/common/model.py` | `common/model.py` | `PresenceUNet` and the `strategies` import are removed. New `predict_probs` returns probabilities, so TTA can average them before the threshold; `predict` thresholds them |
| `experiments/common/seed.py` | `common/seed.py` | Docstring only |
| `experiments/common/runlog.py` | `common/runlog.py` | The sibling's 25 tracer `RUN_KEYS` become 13 common keys. Each experiment adds its own through `extra_keys`. `pandas` is added to `versions()` |
| `experiments/common/stats.py` | `common/stats.py` | Docstring only. It says these are helpers, not yet our frozen protocol (Step 7) |
| `experiments/common/cache.py` | `common/cache.py` | Our column names (`case_id`, `patient_id`, `split`). Writers call the no-write guard. Clipping is off by default |
| `experiments/0000-data-audit/audit.py` | same path | Columns `source`, `case_id`, `patient_id`. `--train` defaults to `BRATS_DATA_DIR`; `--val` is optional (our folder holds training data only). The output path is guarded. Uses the shared `ALLOWED_LABELS`. A folder that is not a case ID is flagged |
| `experiments/0000-data-audit/check_audit.py` | same path | The hard-coded `240x240x155` assert is removed; shapes are printed, not assumed |
| `experiments/0000-data-audit/summarize.py` | same path | Our columns. New `hd95_penalty()` prints the HD95 penalty from the audit's single grid, and refuses when there is more than one grid |
| `experiments/0001-splits/make_splits.py` | same path | Our fractions 70/15/15 (sibling 70/10/20), our seed, our columns, guarded output, no FLAIR or negative-value flag columns |
| `experiments/0001-splits/check_splits.py` | same path | The case count comes from our `cases.csv` (the sibling's 1251 is removed). The checks live in a testable `check()`, which also checks the fraction per stratum |
| `tests/conftest.py`, `tests/test_common_{data,metrics,model,seed,runlog,stats}.py`, `tests/test_splits.py` | same names | Adapted to the above. The tests that need the sibling's committed `splits.csv` or tracer config are removed |
| New, not ported | none | `tests/test_common_cache.py`, `tests/test_audit.py`, `tests/test_no_write.py` |

**Not ported**:
- `missing.py`, `strategies.py`, `evaluation.py` and experiments 0002 to 0007. These answer the sibling's questions.
- `test_experiment_scripts.py` (it lists the sibling's folders).
- **`training.py`**, deferred to the Step 5 tracer spec (see Decisions).

## Decisions (AI default, human may override)
1. **`training.py` is deferred to Step 5.** It has 13 references to `missing` and `strategies`, and its only tests are the sibling's `test_baseline_*` files, which depend on their 0003 scripts. Porting it now would ship untested code. Step 5 ports it stripped, with a CPU toy test. Note for Step 5: our `RunRecord` takes `extra_keys=` (and `defaults=`) where the sibling's took `keys=`, so the ported `training.py` calls change.
2. **Split seed `2026`**, not the sibling's 42, so the split is independent. Fractions are 70/15/15 by patient, as in the proposal.
3. **Stratification**: tertile of the patient's mean WT volume × "any case of the patient has an empty ET". That gives 6 strata, with rounding done per stratum. This is the sibling's rule, kept because it balances tumour size and empty-ET cases, which drive Dice and the empty-mask rule.
4. **No clipping** in normalisation. Our S2 says plain z-score over non-zero voxels. The sibling clipped at 0.5/99.5. The option stays in the code but is off unless a later spec turns it on.
5. **HD95 penalty** = the diagonal of the full uncropped grid, `sqrt(sum((n_i * s_i)^2))`. It uses the voxel count times spacing (the physical extent), not `(n - 1)`. The value is set only from our audit output.
6. **`splits.csv` columns**: `case_id, patient_id, timepoint, split, stratum`. These are IDs only; no tumour volumes are committed.
7. **Audit column `source`** (train or val folder) instead of the sibling's `split`, so that "split" always means our train, val and test.
8. **`data/manifest.csv`**, the committed IDs, shape and sha256 table planned in `DATA.md`, is not built here. The audit table `results/0000-data-audit/cases.csv` is enough for S1. The sha256 manifest is a small later item before the first Kaggle upload.
9. **No /scope run, and /architect was not loaded as a skill.** The kickoff step listed the modules exactly.

## Part B: after the human's audit run
1. The human runs the audit and the summary, then pastes the `train` section of `summary.md`.
2. The AI fills `data/DATA.md` from that output: case count, patient count, timepoints, grid, label sets, empty ET count and problems.
3. The AI sets `HD95_EMPTY_MM` in `common/metrics.py` to the printed value and changes `test_penalty_is_unset_until_the_audit` to check that value against `image_diagonal_mm`.
4. The human runs `make_splits.py`, then `check_splits.py`. The AI commits `data/splits/splits.csv`. Then `test_committed_split_has_no_leakage` stops skipping.
   Done differently (AI default, human may override): the AI ran `make_splits.py` and `check_splits.py` itself, because they are fast (they read only `cases.csv`) and touch no test result.
5. Data note (AI default, human may override): **the 0.664 T1n vs T2f brain-mask Dice minimum** and the 10 cases with negative values are recorded in `DATA.md`. No case is dropped or flagged in the split, and there is no FLAIR flag column.

## Acceptance criteria
- **AC-1 Audit**: `check_audit.py` passes on the toy case and on 3 real cases. The audit runs on the full folder and writes `cases.csv` (human).
- **AC-2 Mapping**: the channel order, suffixes, regions and label set are defined once in `common/data.py` and pinned by a test.
- **AC-3 Preprocess**: z-score over non-zero voxels with background 0. Cropping keeps every tumour voxel.
- **AC-4 Metrics**: Dice, sensitivity, precision and HD95 are right on toy volumes. The empty-mask rule follows Step 1. There is no penalty without the audit.
- **AC-5 Model**: 4 channels in, 3 out. `predict_probs` returns values in (0, 1) and is repeatable on CPU.
- **AC-6 Shared helpers**: seed determinism, run record, statistics toy answers, cache round trip, and the cache refuses the test split.
- **AC-7 Split**: patients are never in two splits. Same seed gives the same split. Fractions are within 0.02 of 70/15/15. The committed split equals the regenerated one.
- **AC-8 No write**: every reader works on a read-only toy folder and changes nothing. Every writer refuses a path inside `BRATS_DATA_DIR`.
