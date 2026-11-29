# Review, feat/baseline-best-order (PR #8, task 11a), 2026-11-30

**Reviewed by**: Claude Sonnet 5.5 (fresh review pass; the author may be the same family, so read the findings with that in mind)
**Scope**: 8 files (3 code, 5 docs), branch vs main (merge base 2913938, head 3e6549c). The PR is already merged, so findings are follow ups.
**Verdict**: Approve with nits

## Summary
The change moves the best checkpoint write after the last checkpoint write, makes the resume rebuild a missing or older best.pt from last.pt, and adds check_best to the check script. I traced the crash points, the resume of a resume, the checkpoint_every only last.pt and the float round trip, and found no blocker and no major bug. The fast test file passes here (49 passed in 71 s). The open points are one lost weights case and some tests that prove less than their names say.

## Minor
### 🟡 An orphan found when last.pt is not the best point leaves no best.pt, `experiments/0003-baseline/train.py:529-536`
**Problem**: If best.pt is newer than last.pt (iteration b_it above k) and last.pt's best_iteration is an earlier point j, best.pt is renamed to best_orphan_<b_it>.pt and nothing is rebuilt. The weights of point j were overwritten by the orphan, so best_iteration stays j but no file holds it. The spec (AC-12) says the best score and iteration from last.pt are kept, which is now a score with no weights behind it.
**Why it matters**: The run can finish with best_score and best_iteration pointing at weights that do not exist. check_baseline fails it (orphan and missing best.pt), so no wrong number reaches the thesis, but the resumed run trains on for hours with a best that cannot be evaluated. This branch has no test (the planted orphan test only uses the case where last.pt is the best point).
**Suggested fix**: Add a test for this branch. Then pick one rule and write it in the spec: either reset best to None (the old behaviour, so the next val point writes a fresh best.pt) or refuse the resume loudly. Today the code does neither.

### 🟡 The "older best.pt" test fakes age by editing the iteration field, `tests/test_baseline_train.py:~488`
**Problem**: test_resume_rebuilds_an_older_best rewrites best.pt with iteration=10 but the same weights, so it cannot tell a rebuild from last.pt apart from a rewrite of the same tensors. No test crashes at a later val point (for example 50 improving on 25) where a real older best.pt sits on disk with different weights.
**Why it matters**: The claim "weights equal last.pt" is proven only for the first val point, where best.pt did not exist.
**Suggested fix**: Add a crash at the second val point with a real older best.pt, and assert the weights now differ from the old file and equal last.pt.

### 🟡 No test for a resume from a checkpoint_every only last.pt, `tests/test_baseline_train.py` (missing)
**Problem**: When last.pt comes from a non val point k, best_iteration is below k and best.pt must be left alone. The code handles it (the rebuild test is best_iteration == k), but nothing asserts that no rebuild and no orphan entry appear there. The task brief names this case.
**Why it matters**: A later change to the rebuild condition could rebuild or orphan wrongly and pass all tests.
**Suggested fix**: One test with checkpoint_every different from val_every, crash between two val points, resume, assert best.pt bytes unchanged and orphans empty.

### 🟡 check_best does not compare best.pt's own score or catch a missing best.pt on its own, `experiments/0003-baseline/check_baseline.py:41-46`
**Problem**: It checks best.pt's iteration only. The score stored in best.pt is never compared with best_score, and a missing best.pt is reported only by the older loop at line 75, not by check_best itself.
**Why it matters**: Low risk, since the iteration match already ties the file to the point. But check_best alone (it is called directly in the tests) can pass with no best.pt.
**Suggested fix**: Also compare best.pt["score"] with rec best_score, and report a missing file inside check_best (keep one message, not two).

## Nits
- ⚪ `experiments/0003-baseline/check_baseline.py:35`, exact float equality is correct today (same function builds the point in training and in the resume rebuild, val_log stores repr of each Dice, JSON round trips floats exactly). It would false fail on a NaN score or if val_history were ever rounded. A one line comment naming that dependency would protect it.
- ⚪ `experiments/0003-baseline/train.py:525`, only checkpoints/*.tmp are deleted. A stale val_log.csv.tmp or run.json.tmp in the run folder is harmless (the next write replaces it) but is not covered by the spec sentence either way.
- ⚪ `experiments/0003-baseline/train.py:538`, the rebuilt best.pt takes config_hash from run.json (old) while last.pt also carries state["config_hash"]. They are equal because resume refuses a mismatch, so either is fine; using state is more local.
- ⚪ `context/progress-tracker.md`, `docs/scope/thesis/scope.md`, the tracker still says "PR open, waiting for merge" and the scope box was ticked before the merge. Update on the next sync.
- ⚪ `docs/specs/thesis/0004-baseline/verify.md`, the gate line "pytest 263 passed, 3 deselected" is a whole suite number I did not re run (I ran only the baseline file: 49 passed).

## Strengths
- The write order is simple and correct: val_log.csv, last.pt, best.pt, run.json. I found no crash point that leaves best.pt newer than last.pt, and a crash before last.pt correctly needs nothing.
- The rebuild is idempotent: a crash during or right after the rebuild, and a second resume, do not duplicate the best_from_last entry (the second resume sees b_it equal to k). Orphans are carried across resumes.
- Selection stays strict (tie keeps the earlier) in train and in check_best, and the check recomputes the first maximum from val_history instead of trusting best_iteration.
- val_history after a resume comes from val_log.csv through the same function and with repr floats, so best_score equals the rebuilt maximum exactly; I found no false fail from float round trip.
- test_write_order_at_a_val_point asserts the real call order by spying on the saves, and the crash tests inject the failure at the exact save.

## Test coverage
Covered: write order, crash after last.pt before best.pt (weights, score, config hash, stale tmp), a planted newer best.pt where last.pt is best, resume of a resume, a crash before last.pt, and four check_best failures plus the happy pass. Not covered: orphan with last.pt not the best point; a real older best.pt with different weights at a later val point; resume from a checkpoint_every only last.pt; check_best through a real resumed run with a rebuilt best at a later point.
