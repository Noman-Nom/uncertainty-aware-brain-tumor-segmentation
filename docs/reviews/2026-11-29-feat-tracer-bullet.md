# Review, feat/tracer-bullet, 2026-11-29

**Reviewed by**: Claude Sonnet 5.5 (fresh review pass; author model not stated)
**Scope**: 19 files, branch feat/tracer-bullet vs main (merge base 83db062)
**Verdict**: Approve with nits

## Summary
Adds the tracer bullet: shared TTA, uncertainty, AUROC, neighbourhood and training code in `experiments/common/`, the run, check and table scripts, a synthetic CPU end to end test, and a tiny PDF. The maths I traced is correct (flip back on the same axes, mean before threshold, Welford population variance, rank based AUROC with ties, EDT ball). `ruff` is clean and `pytest` gives 145 passed, 3 deselected. No blockers or majors. The findings are about fairness details Step 7 must settle and a few robustness gaps.

## Minor
### 🟡 `single` and `tta` are scored on different voxel sets, `run_tracer.py:153`
**Problem**: `neighbourhood(pred[WT], ...)` is built from each mode's own prediction, so the AUROC of `single` and `tta` is computed over different voxels. The paired difference mixes "better uncertainty" with "different test set".
**Why it matters**: This can bias RQ1 and RQ2 later. It is the spec's stated provisional choice (spec 0003 Consequences, `index.md:190`) and is already queued for the Step 7 spec, so it is not a defect here.
**Suggested fix**: Keep as is, but Step 7 must decide before any test number (for example one neighbourhood from the `single` mask, or the union of both modes). Consider also storing `n_neigh` per mode in the paired table so the difference is visible.

### 🟡 Peak GPU memory in `cost.csv` includes the training optimiser state, `run_tracer.py:126-147`
**Problem**: `out` (AdamW state and GradScaler) stays alive on the GPU while inference is timed, and `torch.cuda.reset_peak_memory_stats` resets the peak, not the baseline. `peak_alloc_mib` for both modes therefore contains the Adam moments.
**Why it matters**: The cost RQ compares TTA with single pass memory. The absolute numbers are inflated and not what a deployed model needs. The difference between modes is still fair, so this is not a bias between modes.
**Suggested fix**: After `save_checkpoint`, delete `out`, the optimiser and the scaler and call `torch.cuda.empty_cache()` before the inference loop, or document that the peak includes the optimiser state.

### 🟡 Early failures leave no `run.json` and block the run name, `run_tracer.py:186-200`
**Problem**: Between `run_dir.mkdir` and `RunRecord(...)`, `dump_config` (it has a round trip assert), `git_info`, `versions` and `torch.cuda.get_device_name` run outside the `try`. An error there gives a traceback, an empty or partial folder, no `run.json`, and a rerun with the same name exits "exists". In the `finally` block, `determinism_state()` could also raise and replace the real reason.
**Why it matters**: Violates the AC-11 idea that every started run ends as ok, failed or interrupted.
**Suggested fix**: Create the `RunRecord` first (right after `mkdir`) and put the setup inside the guarded block, or wrap the `finally` body so it cannot raise.

### 🟡 `--compare` does not check the two runs share seed, commit and case lists, `check_tracer.py:129-155`
**Problem**: Only `config_hash`, loss and the metrics rows are compared. Different `seed`, `git_commit`, `git_dirty`, `train_cases` or `val_cases` are not flagged (the rows join only on the val `case_id`).
**Why it matters**: The determinism claim (AC-12) rests on "same seed, same code, same data". A comparison of runs from two commits could pass or fail for the wrong reason.
**Suggested fix**: Add equality checks on `seed`, `train_cases`, `val_cases`, and report (or require) the same `git_commit` and a clean tree.

### 🟡 AMP skipped step counting and checkpoint contents are untested, `training.py:97-100`
**Problem**: `skipped_steps` (AC-11) is only exercised on CPU, where `amp` is off, so the branch `amp and scaler.get_scale() < scale` never runs in a fast test. The GPU runs covered it by hand only.
**Why it matters**: This is branching logic the human cannot see failing in CI.
**Suggested fix**: Test it with a stub scaler (or monkeypatched `GradScaler`) whose `get_scale` drops on one step. Low urgency.

### 🟡 Table peak memory prints `--`, spec says `n/a`, `make_table.py:211-212`, `test_tracer.py:287`
**Problem**: AC-9 says "`n/a` when all NaN"; the code and the test use `--` (which is also used for undefined AUROC).
**Why it matters**: Spec and code disagree, and a test pins the code behaviour.
**Suggested fix**: Change the spec line (cheaper) or the formatter; keep the two in line.

## Nits
- ⚪ `uncertainty.py:26`, the TTA variance is computed and discarded (`_var` in `run_tracer.py:147`). Fine for the tracer (spec says so), but Step 7 needs a variance score as the RQ1 TTA uncertainty, not only the entropy of the mean.
- ⚪ `metrics.py:73`, `neighbourhood` radius is in voxels and ignores `pixdim`; correct for the 1 mm isotropic BraTS grid, worth one line in the docstring.
- ⚪ `training.py:92-95`, `sched.step()` after a skipped `scaler.step` can raise the PyTorch "scheduler before optimiser" `UserWarning`, which then lands in `determinism_warnings` as noise.
- ⚪ `check_tracer.py:78`, no range check on Dice (0 to 1) and HD95 (>= 0).
- ⚪ `run_tracer.py:210`, `except Exception` does not catch `SystemExit`; fine for now.

## Strengths
- Flip TTA is correct and well tested: pointwise toy net equals single pass within 1e-6, the identity pass is bit exact on CPU, the no flip back case is shown to differ, and the Welford mean and variance have a known answer test (3.5 and 5.25).
- `auroc` is checked against a brute force pairwise count with heavy ties, plus perfect, reversed, tied and one class cases; the radius 1 ball holding 7 voxels is a neat known answer.
- Fairness is built in: one in memory model, same cases, same window settings, TTA never reuses the single pass, CUDA synchronised timing with an untimed warm up.
- No test split reads: `select_cases` asserts it and `check_tracer.py` re-checks against `splits.csv`, with a test that plants a test case on disk.
- `run.json` lifecycle (running, ok, failed, interrupted, exit codes 0, 1, 130) is covered by tests, and the two real GPU runs were exactly equal.

## Test coverage
Strong for a tracer: 145 fast tests pass, and the synthetic end to end run twice on CPU covers AC-1, AC-3, AC-6 to AC-9, AC-11 to AC-13 and the failure exits. Untested: the AMP skipped step branch, the early setup failure path, a `--compare` of runs that differ in seed, commit or cases, and a real spatial (non pointwise) network (the sliding window tiling effect on TTA variance is a documented limit, `index.md:192`). AC-10 (the PDF build) is outside the fast tests by design.
