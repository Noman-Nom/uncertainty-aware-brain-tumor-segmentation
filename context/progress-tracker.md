# Progress Tracker
**Update this file in the same change that moves the work, not afterwards.**
**Current phase:** Step 6 milestone 3 part 1: `KAGGLE.md` written (on `main`); next: you create the `GITHUB_READ_TOKEN` secret and run Kaggle Session A (the pilot)
**Last updated:** 2026-11-30

## Done
### Step 6 milestone 3 part 1: Kaggle runbook (2026-11-30, `/develop baseline`, on `main`)
- `experiments/0003-baseline/KAGGLE.md`: two Kaggle sessions with one AI commit between them. Session A (pilot, pin a22f353): data check, 16 case cache, `memory_test.py --timing-only --patch 128 --precision amp`, cache size projection. AI commit: `timing.kaggle.json`, the rule's `iterations` (with `val_every`, `warmup`), ADR 0002 projection, Session B pin. Session B (full run): full cache, `--verify`, GPU name gate (must equal the pilot's GPU), `train.py`, `evaluate.py`, `make_table.py`, `check_baseline.py`; resume steps after a dead session.
- Safety: the token comes from the Kaggle secret `GITHUB_READ_TOKEN`, is never printed and is removed from the remote after the fetch; every command runs through `run()`, which stops the notebook on a nonzero exit (a bare `!cmd` does not).
- Checked: all Python cells parse; the data check run on the local copy passes (1,251 folders equal to `splits.csv`, no file missing). Not run: no Kaggle session yet. Spec task 12 and scope milestone 3 stay open.
- Planning only (laptop speed, not Kaggle): 128 amp would project about 8.4 h for 50,000 iterations, so the rule will likely pick its maximum; the real number comes from Session A.
- AI defaults, human may override: (1) two sessions, since `train.py` needs the pilot's file in the clone; (2) the data check compares folder names with `splits.csv` instead of rerunning the audit for the `cases.csv` sha256 (DATA.md updated, reason there); (3) pin by full SHA, fetched with `git fetch --depth 1 origin <SHA>`; (4) secret name `GITHUB_READ_TOKEN`; (5) cache at `/tmp/cache-0003`, output in `/kaggle/working/results/0003-baseline`; (6) GPU T4, not P100 (CUDA 13 libraries in `uv.lock`); (7) committed on `main`, since the change is docs only (spec allows it); (8) the Kaggle 12 h limit is taken from the spec; web sources agree but none is Kaggle's own page, so you check it in the session panel.
### Step 6 task 11a review fixes (2026-11-30, branch `fix/baseline-review-minors`): all 4 minors fixed
- PR #9 merged as 0b03827; every branch commit is on `main` (checked).
1. Orphan when `last.pt` is not the best point: spec AC-12 behaviour kept (best kept from `last.pt`, check fails the run); the resume now also prints that no file holds the best weights and a fresh run is needed; new test `test_an_orphan_when_last_is_not_the_best_point`.
2. The older `best.pt` test now plants different (zero) weights and proves the rebuilt weights equal `last.pt`.
3. New test `test_a_checkpoint_only_last_leaves_best_alone` (fixture `checkpoint_only`, last.pt at 30, best at 25): `best.pt` byte for byte unchanged, no `orphans`.
4. `check_best` also compares the score stored in `best.pt` with `best_score` and reports a missing `best.pt` itself (one message; `check_run` no longer repeats it).
- Nits: float equality comment added; the rebuild takes `config_hash` from `last.pt`. Left: only `checkpoints/*.tmp` are cleaned (as the spec says); tracker nit already fixed; 263 gate number superseded by this run.
- Gates: ruff passed; pytest 267 passed, 3 deselected (53 in `tests/test_baseline_train.py`).
- AI defaults, human may override: (1) minor 1 keeps the spec rule instead of the reviewer's reset or refuse options (changing it is `/architect`'s call); (2) milestone 3 left for a new chat (your one milestone per chat rule), although you said "do all".
### Step 6 milestone 2b review (2026-11-30, `/check review` on Sonnet, range 2913938..3e6549c): Approve with nits
- 0 blockers, 0 major, 4 minor, 5 nits (`docs/reviews/2026-11-30-feat-baseline-best-order.md`). Minors: an orphan found when `last.pt` is not the best point leaves no `best.pt` (the check fails the run, so no wrong number escapes; untested); the older `best.pt` test keeps the same weights; no test that a resume from a `checkpoint_every` only `last.pt` leaves `best.pt` alone; `check_best` does not compare `best.pt`'s stored score or report a missing `best.pt` itself. Not fixed yet. The reviewer reran the 49 baseline tests: passed.
- PR #8 merged as 6f51419; every branch commit is on `main` (checked). The scope row has no `Review it` box, so nothing ticked.
- AI defaults, human may override: (1) skipped the "which model wrote this" question (your rule), author Opus, reviewer Sonnet; (2) reviewed the merged PR range, since the branch was already merged.
### Step 6 milestone 2b, task 11a: write order and best rebuild (2026-11-30, `/develop baseline`, branch `feat/baseline-best-order`)
- `train.py`: at a val point the writes are `val_log.csv`, `last.pt`, `best.pt` (if improved), `run.json`, so `best.pt` is never newer than `last.pt`. `--resume` deletes stale `checkpoints/*.tmp`; rebuilds `best.pt` from `last.pt` when `last.pt` is the best point and `best.pt` is missing or older (`orphans` entry `{"kind": "best_from_last", "iteration": k}`); renames a `best.pt` newer than `last.pt` to `best_orphan_<it>.pt` (`{"kind": "orphan", "file", "iteration"}`) and keeps the best from `last.pt`. The old best score reset (`best_reset_from`) is gone. `orphans` are carried across resumes.
- `check_baseline.py` `check_best`, in full and `--structure-only` mode: `best_score` equals the highest val score (exact), `best_iteration` is the first val point with it, `best.pt` holds `best_iteration`, no orphan entry (an entry without a `kind`, from the first milestone 2 build, counts as an orphan).
- Tests: 13 new in `tests/test_baseline_train.py` (49 there): write order, crash between `last.pt` and `best.pt`, older `best.pt`, crash before `last.pt`, planted orphan, resume of a resume, four check failures. Gates: ruff passed; pytest 263 passed, 3 deselected. Spec task 11a and scope milestone 2b ticked; verify notes appended.
- Not run: no GPU step is needed (file order and bookkeeping only, covered on CPU).
- AI defaults, human may override: (1) the orphan and the rebuild warnings are printed to the console as well as recorded; (2) a planted orphan whose `last.pt` is the best point records both kinds in one resume (orphan first, then the rebuild), so `best.pt` exists again; (3) an `orphans` entry with no `kind` counts as an orphan in the check; (4) the orphan entry drops the old `resumed_from` field, to match the spec shape exactly.
### Step 6 spec update (2026-11-29, `/architect baseline: quick run invariants and the orphan best reset`, on `main`)
- Spec 0004 updated in place (status stays In Progress). AC-9 and the Key invariants: the invariants are checked on the config file before `--quick`; quick keeps 2 val points; `--quick` also skips the length rule. AC-14 names the `--quick-iterations` test hook, AC-15 what a quick evaluate scores, AC-18 the exact `--structure-only` list. No code change needed for these (milestone 2 already does it).
- Orphan fix, changes code: the write order at a val point becomes `val_log.csv`, `last.pt`, `best.pt`, `run.json`, so `best.pt` can never be newer than `last.pt`. A resume after a crash between `last.pt` and `best.pt` rebuilds `best.pt` from `last.pt` (`orphans` kind `best_from_last`). A found orphan is kept, recorded (kind `orphan`) and fails `check_baseline.py`. The check also tests the best score against `val_history`, the tie rule and the `best.pt` iteration. New build task 11a; scope milestone 2b box added.
- Cross check by another model (Sonnet, read only): 11 gaps and 1 simpler design. My first fix (keep the previous best as `best_prev.pt`) was replaced by its simpler reorder, which closes most gaps by design; the rest (stale `.tmp` deleted at resume, the `orphans` entry shape, exact float equality, the tie rule check, `evaluate.py` reads only `best.pt`, orphans carried across resumes) were written into AC-11, AC-12 and AC-18. Rationale defaults 23 to 26, verify checks added.
- AI defaults, human may override: (1) took the cross check's reorder over `best_prev.pt` (runner up recorded); (2) a found orphan fails the check rather than refusing the resume; (3) accepted the spec without a question round (your rule).
### Step 6 milestones 1 and 2 merged (2026-11-29)
- PR #6 merged as 3429c23 and PR #7 as 8abb048. `git log origin/main..feat/baseline` and `..feat/baseline-train` are both empty, so every commit reached `main`. Gates on `main`: ruff passed; pytest 251 passed, 3 deselected.
### Step 6 milestone 2, task 11: quick GPU check (2026-11-29, the human ran it)
- `preprocess.py --splits val --limit 8`: 8 val cases added (24 cached), 0.896 s per case. quick run `20261129-200519-5531618c` (commit b1b72f0, laptop T2000): `OK`; 16 train and 4 selection cases, 0 skipped steps, peak reserved 588 MiB, 0.422 s per iteration, loss first 50 mean 1.513 vs last 50 mean 1.003, best score 0.387 at iteration 200, about 100 s. `evaluate.py`: 24 rows, 8 cached val cases (patients 00009 and 00016 with two timepoints); `make_table.py`: 6 patients, 8 cases; `check_baseline.py --structure-only`: PASS. Plumbing numbers, not results.
- First attempt passed the letter `R` instead of the folder; fixed the instructions, and `evaluate.py` and `check_baseline.py` now print a clean FAIL for a folder with no `run.json` (commit c009f12, test added).
- Spec task 11 and scope milestone 2 ticked. PR #7 moved from draft to ready.
### Step 6 milestone 2 build: train, resume, evaluate, table, check (2026-11-29, branch `feat/baseline-train`, spec 0004 build plan tasks 7 to 10)
- `experiments/0003-baseline/train.py`: config guards on the base config (roi = patch, clip set, `warmup = iterations // 50`, 10 val points), memory test match, `iterations_rule` (AC-10, pure), cache and leakage guards (all train cases `train`, all selection cases `val`, disjoint patients), `run.json` at once, validation every `val_every` with the AC-11 write order (`val_log.csv`, `best.pt`, `last.pt`, `run.json`), `last.pt` every `checkpoint_every`, `--quick`, `--seed`, `--cache-dir`, `--resume` (guards, logs cut back, `val_history` rebuilt from `val_log.csv`, orphan `best.pt` renamed), `train.pid`, SIGTERM as interrupted (exit 130), non finite loss as failed with the `failure` record (exit 1).
- `evaluate.py` (AC-15, `metrics_val.csv`), `make_table.py` (AC-16, timepoints averaged per patient first), `check_baseline.py` (AC-17, AC-18, `--structure-only`).
- Tests: `tests/test_baseline_train.py` (36, CPU, synthetic cache with two patients that have two timepoints): rules and guards, happy path through evaluate, table and check, NaN failure, other error, interrupt and resume (at a val point and at a `checkpoint_every` only point), orphan, resume refusals, determinism with 0 and 2 workers, seed override, table averaging on a known answer.
- Gates: ruff passed; pytest 250 passed, 3 deselected. Verify steps appended to spec `verify.md` (milestone 2 build notes).
- Not run: no real data, no GPU. Task 11 (your quick GPU run) is open, so the scope milestone 2 box stays open.
- **Spec inconsistency, for `/architect`:** AC-14 pins quick at `iterations = 200, val_every = 100` (2 val points), but AC-9 and the Key invariants say `val_every x 10 = iterations` holds "for the quick values alike". The build checks the invariants on the base config before the quick override and keeps the literal quick values. Fix the spec wording with `/architect baseline: quick run invariants`.
- **Spec divergence, for `/architect`:** after a resume renames an orphan `best.pt`, the best score resets (default 8 below), so the next val point writes `best.pt` whatever its score. In that rare case the RQ1 checkpoint can score below an earlier val point, against AC-11's "strictly higher than every earlier one". Settle it in the same `/architect` run.
- AI defaults, human may override: (1) milestone 2 is on a new branch stacked on `feat/baseline` (PR #6 is still open), with a draft PR to `main` that says "merge #6 first"; (2) the invariants are checked on the base config, before `--quick` (the inconsistency above); (3) `--quick` also skips the length rule, not only the memory test match (no Kaggle pilot exists yet); (4) the rule's `cache_cases` is the train plus val count of `splits.csv` (1,070, the AC-1 default cache), and `seconds_per_case` and `val_s` come from `timing.json` (the pilot's GPU), not the local `cache.json`; (5) a full run without `timing.kaggle.json` exits 2, and a timing file for another patch or precision is refused; (6) a hidden test hook `--quick-iterations` (even, at least 50, so the warm up stays above 0 and the scheduler is the real one); real runs never set it; (7) a quick `evaluate.py` scores every cached val case (both timepoints), a full one all 184; (8) when a resume renames an orphan `best.pt`, the earlier best weights were already overwritten, so the best score is reset and the next val point writes a new `best.pt` (`best_reset_from` in `orphans`); (9) `--structure-only` skips: not quick, 10 val points, AC-17, the full counts (886, 168, 552), the memory test match and the length rule; (10) "HD95 median, both masks non empty": case rows with both non empty, averaged per patient, then the median; (11) `--resume` uses the run's own `config.toml`, refuses `--quick` and `--seed`, accepts `--cache-dir` (Kaggle `/tmp`), and does not refuse a `train.pid` from another host; (12) `failed_iteration` is the iteration in progress, kept only for status `failed`; (13) the `seconds` log column is data wait plus step, without validation; (14) loader workers ignore SIGTERM, only the main process stops; (15) the test file loads the baseline scripts by file path, because the tracer also has a `make_table.py`.
### Step 6 milestone 1, task 6: laptop memory test (2026-11-29, the human ran it; the AI recorded it on `feat/baseline`)
- `preprocess.py --splits train --limit 16`: 16 cases cached, 1.202 s per case. `memory_test.py`: **PASS: patch 128, amp** (run `20261129-183230-113b0698`, commit 2f4e638, about 15 minutes).
- All 6 combinations fit and were stable (0 non finite, 0 skips in steps 51 to 200). Peak reserved: training 534 MiB and fp32 inference 634 MiB at 128 amp, far below 3,500. Fallback patches 96, 64. `grad_clip` 2 (p95 norm 0.768). 0.417 s per iteration at 128 amp; 5.2 projected laptop hours for 30,000 iterations (planning only).
- Committed `experiments/0003-baseline/memory_test.laptop.json` (exact copy, no case IDs); config filled (patch and roi 128, amp true, grad_clip 2.0); ADR 0002 has a new "Pilot timing" section (laptop part; Kaggle not measured). New test locks config = laptop json. Spec task 6 and scope milestone 1 ticked.
- Gates: ruff passed; pytest 214 passed, 3 deselected.
- Observations, not results: the smallest patch was the slowest at inference (6.2 s at 64 vs 3.8 s at 128 per fp32 full grid case, more windows); at 128, 8 flip TTA took 32.5 s fp32 and 16.4 s fp16 vs 3.78 and 1.76 s single (Step 7 RQ5 input). Memory headroom is large, so the 3,500 MiB rule never bound; 128 is simply the largest candidate.
- AI defaults, human may override: (1) PR #6 moved from draft to ready now that task 6 is in; (2) `grad_clip = 2.0` written as a float, equal to the integer 2 in the json.
### Step 6 milestone 1 build: Trainer, cache script, memory test (2026-11-29, branch `feat/baseline`, spec 0004 build plan tasks 1 to 5)
- `common/training.py`: `Trainer` (AdamW, `CosineAnnealingLR` when `warmup = 0`, else warm up then cosine to exactly 0; unscaled `grad_norm` via `clip_grad_norm_`; clip off when absent, None or `<= 0`; `make_loss(terms=True)`; `NonFiniteLoss.failure`; `state_dict`). `train_loop` rebuilt on it. `common/model.py` `infer_amp` (AC-3). `common/cache.py` `with_cache_dir`.
- `experiments/0003-baseline/`: `config.toml` (spec values, measured placeholders kept), `preprocess.py` (AC-1), `memory_test.py` (AC-5 to AC-7: one child process per combination, the AC-6 rule as the pure function `select`).
- Tests: `test_training_drift.py` (frozen copy of `train_loop` at 26f4fda; loss and lr equal with `==`), `test_trainer.py` (18), `test_baseline_preprocess.py` (12), `test_baseline_memory.py` (25, incl. `window_stats` for the step 51 rule and the error paths), parameter count and `infer_amp` branches in `test_common_model.py`.
- Gates: ruff passed; pytest 213 passed, 3 deselected. Spec 0004 status Proposed to In Progress.
- Found while building: a 16 cube patch fails with the real model (instance norm needs more than 1 voxel at the bottom level); 64 is the smallest real candidate, so this only changed the tests (they use 32).
- Not run: no real data, no GPU. Build plan task 6 is yours (commands in Next). Scope milestone 1 box stays open until then.
- AI defaults, human may override: (1) PR 1 opened now as a **draft** (do not merge until task 6 is committed); your task 6 results (`memory_test.laptop.json`, the filled config, ADR 0002 timing) land on the same branch before merge; (2) `smi_used_mib`, `gpu_temp_c`, `sm_clock_mhz` are stored per phase (`train`, `infer_fp32`, `infer_fp16`) as a small dict, written as compact JSON in the CSV; (3) one untimed warm up prediction before the fp32 timing, peaks reset after it; (4) `fits` needs no OOM in any phase, fp16 inference included; (5) a non finite loss in the memory test is counted and that batch skipped (no update), the run goes on; (6) extra fields: `error`, `gpu`, `driver` per combination, `cache_dir`, `cache_hash`, `n_train_cases`, `created_utc` in the json, `val_s` in `timing.json`; (7) hidden test flags (`--patches`, `--steps`, `--window-start`, `--infer-shape`, `--workers`) that the real run never sets; (8) the parent process never touches CUDA, the GPU name comes from the children; (9) `preprocess.py --verify` only checks, writes nothing, and also fails on a non dev split in the manifest; (10) `seconds_per_case` is the mean over the cases written by the latest run that wrote any; (11) the manifest is rewritten after each case so progress survives a crash; (12) `Trainer.state_dict` holds no random states yet, `train.py` adds them in milestone 2; (13) a combination that crashes with anything but an out of memory makes the whole test print `FAIL: <patch>-<precision> errored: <reason>` and exit 1, so a crash can never quietly become "does not fit" (advisor review); out of memory is also recognised when CUDA raises it as a plain `RuntimeError` (`is_oom`).
### Step 6 design: baseline spec (2026-11-29, on `main`, spec `docs/specs/thesis/0004-baseline/`)
- `/architect baseline` wrote `index.md` (21 ACs in 3 milestones, build plan, data model, value sourcing), `rationale.md` (3 options, 22 AI defaults) and `verify.md`. Status Proposed; scope row 6 now in-progress with the spec link and 3 milestones.
- Design: MONAI UNet (16, 32, 64, 128, 256), 2 residual units, instance norm (MONAI default, checked), 4,810,074 parameters (width 24 would be 10,816,514). 886 train cases (both timepoints); selection on 168 val patients (timepoint 000); table over all 184 val cases averaged per patient. AdamW 1e-3, warm up `iterations // 50`, cosine to 0, Dice + BCE, 10 val points, `best.pt` by mean WT/TC/ET Dice, `last.pt` every 1,000 iterations, resume, fail loud on a non finite loss.
- Rules fixed before measurement: patch and precision (AC-6: the largest of 64, 96, 128 that fits 3,500 MiB for training and fp32 inference and is stable in fp16, else fp32); clip `ceil(2 x p95 norm)`; length (AC-10: the largest multiple of 5,000 in 20,000 to 50,000 whose whole Kaggle session fits 11 hours, from a Kaggle `--timing-only` pilot). The laptop memory test also measures single pass and 8 flip TTA memory and time in fp32 and fp16 for Step 7 (RQ5).
- Cross check by another model (Sonnet): 27 items, 26 applied, 1 wrong (`tests/test_common_model.py` exists). Main fixes: NaN sensitivity and precision allowed; the gradient norm is always unscaled; inference is gated in fp32 after the training state is freed; train cases must all be `train` and selection cases `val`, with disjoint patients; the budget counts the whole session; `memory_test.laptop.json` committed as the one authority; SIGTERM; quick run values pinned.
- Not run: no code, no tests (spec only). ADR 0002 pilot timing still empty (milestone 1).
- AI defaults, human may override: all 22 rows in `rationale.md` "AI defaults", including (1) spec only in this chat, with the build in later chats (one milestone per chat; advisor agreed); (2) no questions asked; (3) width 16; (4) fp16 preferred at a smaller patch over fp32 at a larger one; (5) RQ1 inference in fp32; (6) spec accepted on your behalf (status stays Proposed).
- Blockers recorded in the spec (to confirm by you): BraTS terms and the sibling tar; private repo on Kaggle (a read only token in Kaggle Secrets, or a public repo); the shared weekly quota.
### Step 5 GPU rerun after the review fixes (2026-11-29, the human, commit e3d8271, clean tree)
- gpu-c and gpu-d: both OK (59 s); `--compare` PASS, exactly equal on every column including the new shared zone ones; peak reserved 54 MiB, 0 skipped steps, no warnings.
- Inference peak memory 115.3 and 123.4 MiB per case (was 116.5 and 124.6 before the optimiser was freed; the tiny model's optimiser state is small). TTA 10.3 and 9.3 s vs single 0.92 and 0.99 s.
- Methods note for Step 7 (tracer, n = 2, not a result): with the per mode zone, mean WT AUROC was 0.709 single vs 0.689 TTA; with the shared zone, 0.710 single vs 0.735 TTA. The zone choice flipped which mode looked better, so it must be fixed in the Step 7 analysis spec before any validation comparison is looked at again.
### Step 5 review fixes (2026-11-29, branch `feat/tracer-bullet`): all 6 minors fixed
1. Per mode zone: kept (spec, provisional), plus a shared zone per case (union of both predicted WTs and the reference WT): new `metrics.csv` columns `auroc_shared`, `n_neigh_shared`, `n_err_shared`, `auroc_shared_undefined`; a table row; `check_tracer.py` checks the shared zone is one voxel set per case. Step 7 still decides which is primary.
2. Optimiser and scaler state freed and CUDA cache emptied before inference, so `peak_alloc_mib` is inference only.
3. `run.json` is written right after the run folder is made; config copy, device, git, versions and GPU name moved inside the protected block; `determinism_state()` in `finally` can no longer hide the reason.
4. `--compare` also requires the same seed, git commit, case counts and case lists; gates `auroc_shared` at 1e-3.
5. Skipped steps are counted whenever the scaler is enabled; a fast test with a stand in scaler checks the count (2 of 4).
6. The table prints `n/a` for memory that was not measured (AC-9).
- Spec 0003 ACs 7, 8, 9, 11, 12 and the data model amended, each marked "Review fix 2026-11-29". The 5 nits stay open (TTA variance unused, `neighbourhood` in voxels, scheduler warning, no Dice or HD95 range check, `SystemExit`).
- Gates: ruff passed; pytest 152 passed, 3 deselected.
- The old GPU runs gpu-a and gpu-b predate the new columns, so `check_tracer.py` would now fail on them. The human reruns two GPU runs (for example gpu-c and gpu-d).
- AI defaults, human may override: (1) fix 1 adds the shared zone next to the per mode zone, instead of replacing it, so the Step 7 choice stays open; (2) a commit difference fails `--compare` (two determinism runs must be from one commit).
### Step 5 review (2026-11-29, `/check review` on Sonnet): Approve with nits
- 0 blockers, 0 major, 6 minor, 5 nits (`docs/reviews/2026-11-29-feat-tracer-bullet.md`). Minors: per mode neighbourhood (already deferred to Step 7); inference peak memory includes optimiser state; setup errors before the `try` leave no run.json; `--compare` does not check seed, commit or case lists; AMP skipped step branch untested; table prints `--` where AC-9 says `n/a` for missing memory. Not fixed yet. Ticked scope `Review it`.
### Step 5 test (2026-11-29, `/test tracer bullet`): 145 passed
- Scope was the branch diff (nothing uncommitted; AI default). Extended `tests/test_tracer.py` with 12 gap tests tagged by AC: interrupted (exit 130) and generic failure exits, missing data folder and missing input file (no folder written), failed status, loss signal and the CUDA only memory limit in the full check, NaN handling and config hash in `--compare`, `make_table.py` refusing a failed run, the two empty rule counts, dashes for undefined AUROC and CPU memory, CPU timing.
- Gates: ruff passed; pytest 145 passed, 3 deselected. Ticked scope `Test it`.
- Not automated: the CUDA path (GradScaler with AMP, skipped steps, CUDA timing and memory) and the PDF build; both were checked by your GPU runs and `/check verify`.
### Step 5 verify (2026-11-29, `/check verify tracer bullet`): PASS
- All 14 ACs met with evidence from the GPU run artifacts and the fast gates (ruff passed, pytest 133 passed). Ticked scope `Verify it` and the steps in `verify.md`.
- Fragile, for review: the S6 neighbourhood covered about 1.6 million of about 3 million voxels (single) because the tiny model's WT is far too large; TTA timing about 14x.
### Step 5 GPU runs (2026-11-29, the human, laptop, commit 24fec22, clean tree)
- `run_tracer.py` gpu-a and gpu-b: both `OK`, Quadro T2000 with Max-Q Design, wall time 66 s and 60 s (limit 600 s).
- `check_tracer.py gpu-a --compare gpu-b`: PASS, **exactly equal** (every max abs difference 0: loss, Dice, HD95, sensitivity, precision, AUROC, n_neigh, n_err). 0 skipped steps, no determinism warnings, same config hash.
- Loss signal: first 25 step mean 1.552, last 25 step mean 0.947. Peak reserved GPU memory in training 54 MiB (limit 3500).
- `make_table.py` wrote `writing/tables/0002-tracer-bullet.tex`; `latexmk -xelatex tracer.tex` built a 1 page PDF (warnings only: no author, rerun for labels). PDF and table are ignored by git.
- Tracer table (plumbing, not a result, n = 2): Dice WT 0.182 single vs 0.193 TTA; WT error AUROC 0.709 vs 0.689; time per case 0.945 s single vs 13.136 s TTA; peak inference memory 120.5 MiB both.
- Note for Step 7 (RQ5): TTA took about 14 times the single pass time for 8 passes. The timed call includes CPU flips and the float64 Welford update in `tta_probs`; move these to the GPU (or time only the passes) before any RQ5 number is reported. ADR 0002 pilot timing is NOT filled from this run (tiny model, not the thesis model).
- Spec 0003 build plan task 9 ticked; scope row 2 `Build it` and all 4 milestones ticked. Feature stays in-progress (Beta: verify, test, review boxes open).
### Step 5 build: tracer bullet code (2026-11-29, branch `feat/tracer-bullet`, spec 0003)
- New: `common/uncertainty.py` (8 flip TTA, streamed mean and variance, entropy, confidence gap), `common/training.py` (ported stripped from qarar-research 62caa5e: loop, loss, cycle, loss window, checkpoint, NaN guard; no resume), `common/metrics.py` gained `neighbourhood`, `auroc`, `error_detection`.
- `experiments/0002-tracer-bullet/`: `config.toml`, `run_tracer.py`, `check_tracer.py` (`--compare`, `--structure-only`), `make_table.py`; `writing/tracer/tracer.tex`; `.gitignore` rule `writing/tracer/*.pdf`.
- Tests: `test_common_uncertainty.py` (flip back toy test, Welford, entropy), `test_common_training.py`, `test_tracer.py` (synthetic end to end twice on CPU, exact equality; NaN loss, refused folder, test case, missing map, data folder guard); new tests in `test_common_metrics.py`.
- Gates (AI): `ruff check .` all passed; `pytest -q` 133 passed, 3 deselected. Tracer PDF built once with a synthetic table: 0 LaTeX errors (table and PDF then removed).
- Observation on a synthetic run (not a result): the S6 neighbourhood of `single` held about 18,500 voxels and that of `tta` about 10,000, because each mode uses its own predicted WT. This makes the Deferred Step 7 question (per mode or shared neighbourhood) concrete.
- Not run: no real data, no GPU. Build plan task 9 is yours: two GPU runs, check, compare, table, PDF.
- AI defaults, human may override: (1) built in the same chat as the spec, because you asked; (2) the PR body written with `/document pr` and set through the GitHub REST API (`gh pr edit` failed on a Projects classic deprecation error); (3) warnings recorded in `determinism_warnings` are every distinct `UserWarning`, not only determinism ones; (4) the table shows the counts of undefined AUROC rows next to each mean; (5) all numbers are printed at 3 decimals, memory included.
### Step 5 design: tracer bullet spec (2026-11-29, on `main`, spec `docs/specs/thesis/0003-tracer-bullet/`)
- `/architect tracer bullet` wrote `index.md` (14 ACs, build plan, pinned build details), `rationale.md` (3 options, 20 AI defaults) and `verify.md` (fast and slow checks). Status Proposed; scope row 2 now in-progress with the spec link and 4 build milestones.
- Design: 3 train + 2 val patients (timepoint 0) via `select_cases`; tiny UNet (8 to 64 channels), 64^3 patches, 150 steps, AMP; single pass and 8 flip TTA from the same weights; entropy map; AUROC per region inside a radius 5 Euclidean neighbourhood; cost per mode; table in `writing/tables/0002-tracer-bullet.tex` and a tracer PDF in `writing/tracer/`. Code folder `experiments/0002-tracer-bullet/`.
- `common/training.py` is ported stripped from qarar-research 62caa5e (spec 0002 decision 1), resume path dropped until Step 6.
- Cross check by another model (Sonnet): 33 items (gaps, soundness, nits), all applied except 2 that needed no change. Main fixes: no small p or CI below n = 6, GPU compare gates loss (1e-4), Dice and AUROC (1e-3), memory limit 3500 MiB, `check_tracer.py --structure-only`, run order with `set_seed` first, non `itertools` cycle, contiguous flips.
- Not run: no code, no tests (spec only).
- AI defaults, human may override: all 20 rows in `rationale.md` "AI defaults", including (1) `/scope` skipped, row 2 existed; (2) no questions asked, recommended pick taken at every turn; (3) References level none; (4) cross check on Sonnet; (5) spec accepted on your behalf (status stays Proposed until built).
### Step 4 review and fixes (2026-11-29, branch `feat/port-data-layer`)
- `/check review` on Sonnet: Approve with nits, 0 blockers, 0 major, 5 minor, 7 nits (`docs/reviews/2026-11-29-feat-port-data-layer.md`).
- All 5 minors fixed: one shared training recipe `_train_recipe` for the raw and cached paths (flip and intensity on both, label float32 on both, test `test_raw_and_cached_train_paths_match`); audit stats use finite voxels only (test `test_audit_logs_nan_and_keeps_stats_finite`); audit text copy committed as `data/audit-summary.md` with the `cases.csv` sha256; stale lines in `experiments/AGENTS.md` fixed; effect size and Spearman marked planned for Step 7.
- Gates: ruff all passed; pytest 101 passed, 3 deselected.
- AI defaults, human may override: (1) Opus taken as the author model, review on Sonnet, no confirm question; (2) the 7 nits left for later; (3) no scope box ticked (no scope row for the data layer port).
### Step 4 part B: audit and split (2026-11-29, branch `feat/port-data-layer`)
- Audit run by the human: 1,251 cases, 1,133 patients (118 with two timepoints), one grid 240x240x155 at 1 mm, LPS, labels only {0,1,2,3}, ET empty 33, TC empty 6, WT empty 0, 10 cases with negative intensities (kept). Numbers in `data/DATA.md`.
- `HD95_EMPTY_MM` = 373.13 mm, the diagonal of our audit grid (`common/metrics.py`, constants `AUDIT_SHAPE`, `AUDIT_SPACING_MM`).
- Split made and checked by the AI (fast script): 797 / 168 / 168 patients, 886 / 184 / 181 cases; regenerated copy matches. `data/splits/splits.csv` committed.
- Gates: ruff all passed; pytest 99 passed, 0 skipped, 3 deselected.
- AI defaults, human may override: (1) the AI ran make_splits/check_splits itself (fast, no test result); (2) no case dropped for negative values or the low T1n vs T2f mask Dice (min 0.664).

### Step 4: data layer port, code part (2026-11-29, branch `feat/port-data-layer`, spec `docs/specs/thesis/0002-port-data-layer/`)
- Ported from qarar-research 62caa5e: `common/` data, metrics, model, seed, runlog, stats, cache; `0000-data-audit` (audit, check_audit, summarize); `0001-splits` (make_splits, check_splits); tests adapted. Exact change table in the spec. Acknowledgement owed in Step 8.
- Our names: T1n, T1c, T2w, T2f; `case_id`, `patient_id`, `split`. Sibling numbers removed (373.13 mm, 1251 cases, FLAIR flag 0.9).
- New: no-write guard `assert_writable_output` used by every writer, `tests/test_no_write.py` (read-only toy folder + guard), `test_common_cache.py`, `test_audit.py`, `predict_probs` for TTA, `image_diagonal_mm`, `hd95_penalty` in summarize.
- Gates (AI): `ruff check .` all passed; `pytest -q` 98 passed, 1 skipped (no splits.csv yet), 3 deselected; `check_audit.py` OK on the toy case and on 3 real cases (smoke only, not dataset facts). An end-to-end test (audit main -> summarize main on synthetic cases) found and fixed a pandas 4 dtype issue in summarize.py.
- AI defaults, human may override: (1) `training.py` deferred to Step 5 (tied to sibling strategies, only tested through sibling 0003 scripts); (2) split seed 2026, 70/15/15 by patient; (3) strata = WT volume tertile x any empty ET (sibling's method, not its result); (4) normalisation without clipping (our S2; sibling clipped 0.5/99.5); (5) HD95 penalty = diagonal of the uncropped grid with n x spacing, set only from our audit, and the code raises while it is unset; (6) splits.csv holds IDs, split and stratum only; (7) audit column `source` instead of `split`; (8) `data/manifest.csv` with sha256 deferred to before the first Kaggle upload; (9) no /scope or /architect skill run, the kickoff listed the modules.

### Step 3: literature map (2026-11-29, on `main`, spec `docs/specs/thesis/0001-literature-map/`)
- Ported `experiments/0006-literature/fetch_papers.py` and `tests/test_fetch_papers.py` from qarar-research 62caa5e (ADR 0003). Edits: header line, generic User-Agent, docstring example, three lines wrapped for ruff. Gates: ruff passed, `pytest -q` 11 passed, 3 deselected.
- 6 OpenAlex searches (25 each, from 2016) gave 137 candidates. 10 PDFs were fetched (8 through the script, 3 arXiv copies by hand-run curl; 1 failed and 1 was not a PDF) into `~/literature-pdfs`.
- All 19 refs checked (`docs/literature/index.md`). The bib fields were right except mehta2022 (venue name fixed, DOI added). Sentences rewritten because the source did not support them: jungo2019 and nair2020 (uncertainty-error sentence), isensee2021 (wording), myronenko2019 ("BraTS 2018 winner"), and the dataset sentence (now `[CITE?]` for the official 2023 reference). 4 entries added with notes: jungo2020, wang2019brats, kahl2024values, shet2026goat. The proposal builds with 7 pages and 0 undefined citations.
- Closest prior work: Jungo et al. 2020 (softmax vs sampling uncertainty on BraTS, subject level, no TTA) and Wang et al. 2019 (TTA beats a single prediction on BraTS). The gap is narrowed to the matched combination: flip TTA vs the same checkpoint's softmax, on BraTS 2023, with error detection and calibration, a paired patient-level test, and cost on 4 GB.
- Owed answers: the official BraTS 2023 citation list was **not found** (to confirm, human). No empty-mask HD95 rule was found in the sources opened. The official BraTS 2023 evaluation code was not opened. The Step 1 protocol is unchanged and stated as our own rule. The AI then re-checked all agent-only records itself on Crossref and arXiv, and guo2017 ECE was confirmed in the full text. Biber gave 0 warnings.
- AI defaults, human may override: (1) folder 0006 (next free number); (2) 25 results per query to save the shared OpenAlex budget; (3) the proposal's sentences were edited in place on `main`, but the "Gap addressed" callout was left unchanged because it still matches the revised gap; (4) entries with a minor field behind a login page count as verified, with that field named; (5) shet2026goat (a preprint) was added to refs.bib for the test-gate recheck; (6) no /scope run; the kickoff's literature steps were specific enough.

### Step 2: Python environment (2026-11-29, on `main`)
- `pyproject.toml`, `.python-version` (3.12), `uv.lock` (46 packages), venv in `$HOME/.venvs/anit-thesis`.
- Resolved: torch 2.15.0+cu132, MONAI 1.6.2, NiBabel 5.5.0, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.1; dev: pytest 9.2.0, ruff 0.17.6, hypothesis 6.170.24.
- `tests/test_env_smoke.py`: 2 fast tests (imports, CPU U-Net shape) and 3 slow ones (AC-2 CUDA + sm_75, AC-3 AMP pass under 4 GB, AC-4 NiBabel loads one case).
- Fast gates run by the AI: `uv lock --check` ok, `ruff check .` all passed, `pytest -q` 2 passed, 3 deselected. Quick check: `torch.cuda.is_available()` True and `sm_75` in the arch list (CUDA runtime 13.2, driver 580.178 / CUDA 13.0). No GPU kernel has run yet; the slow AC-3 test is the first real proof.
- Slow tests run by the human 2026-11-29: `3 passed, 2 deselected in 7.72s`; AC-3 peak GPU memory 0.10 GB (test U-Net, channels 16 to 128, one 96^3 patch, AMP; not the thesis model, Step 6 measures that). AC-1 to AC-5 all met.
- AI defaults, human may override: (1) committed on `main`, not the `chore/python-env` branch the kickoff prompt names, because AGENTS.md (newer) puts Steps 1 to 3 on `main`; (2) no separate spec, ADR 0001 acceptance criteria are the spec; (3) latest versions resolved (torch 2.15.0, the sibling has 2.14.1); (4) the AC-4 test reads `BRATS_DATA_DIR` from `.env` with a few stdlib lines, no python-dotenv; (5) ruff excludes `.claude/` (vendored skills) and selects E, F, W, I, B, UP; (6) the /architect, /develop, /check, /test, /sync skills and the modern-python and python-testing-patterns skills were not loaded, the ADR was specific enough.
- CI note: the `python` job now starts on push and downloads the CUDA torch wheels (several GB); if that is too slow, an ADR could switch CI to the CPU wheel.

### Working rules updated (2026-11-29, on `main`)
- `AGENTS.md`, `CONTRIBUTING.md`, kickoff Part A: the AI takes the recommended option without asking and lists it for override; commit straight on `main` by default; PRs only for Steps 4 to 8 milestones; save tracker, whats-built and memory before each chat ends.
- PR #2 (Step 1 decisions) merged as `72026de`.

### Step 1: human decisions (2026-11-29, branch `docs/step1-decisions`)
1. ADR 0001 (uv, Python 3.12, PyTorch, MONAI, TOML configs): **Accepted** as written.
2. ADR 0002 (compute): **Accepted, revised**. Laptop for development and every RQ5 cost number; Kaggle for full training and full TTA. Kaggle quota is shared with the sibling. No BraTS upload until the terms are confirmed.
3. ADR 0003 (paper search script on OpenAlex): **Accepted** as written. Port in Step 3.
4. Data: `BRATS_DATA_DIR` points at the sibling's copy (local `.env`, not committed). Read only, enforced by a no-write test to build in Step 4.
5. Split: **our own** 70/15/15 by patient, as in the proposal. Seed and stratification are fixed in the Step 4 spec, not copied from the sibling (theirs is 70/10/20).
6. BraTS data-use terms: **use confirmed by the human 2026-11-30** (Anit is fully allowed to use the dataset, Kaggle included); the official terms text is still to copy into `data/DATA.md`.
7. Protocol, fixed before any result (`docs/architecture/system-overview.md`):
   - S6 neighbourhood radius: 5 voxels primary, with 2 and 10 as sensitivity only. Not tuned on validation.
   - Empty masks: both empty gives HD95 = 0 and Dice = 1. One empty gives HD95 = the image diagonal in mm (from our audit) and Dice = 0. Counts are reported.
   - S9: a patient with two test timepoints is averaged first, giving one pair per patient. The bootstrap resamples patients.
- Also fixed: `data/DATA.md` said 1,251 "patient" folders; they are case folders.

### Step 0: structure branch merged (2026-11-29, PR #1, merge `9028633`)
- `chore/structure-and-pipelines` (the two sections below) merged into `main`. This push was CI's first run.

### Workflow port from qarar-research (2026-11-29, branch `chore/structure-and-pipelines`)
- Tool skills pytorch-patterns, python-testing-patterns, modern-python, scipy-best-practices and `skills-lock.json`, copied as is.
- ADR 0003 (paper search script) as **Proposed**; empty `docs/literature/search-log.csv` and `candidates.csv` with headers.
- `docs/ai-research-workflow.md` (method guide, examples are the sibling's) and `docs/setup/kickoff-prompt.md` (step-by-step prompts for new chats).
- Sibling lessons (Kaggle tar.bin upload, split reproduce check, resumable checkpoints, test gate) in `experiments/AGENTS.md`.
- Committed the two bootstrap docs `docs/project-bootstrap-playbook.md` and `docs/proposal-generation-prompt.md`.
- Not ported on purpose: code and tests (step 4 of the kickoff prompt, with an ADR and attribution), any sibling number or result.

### Structure and pipeline design (2026-11-25, branch `chore/structure-and-pipelines`)
- Research pipeline designed as stages S0 to S10 in `docs/architecture/system-overview.md`, matched to proposal Table 2.
- Planned experiment folders and `common/` modules in `experiments/AGENTS.md`.
- CI now has three jobs: repo safety, proposal PDF, Python (waits for `uv.lock`).
- Stricter `.gitignore`, `data/splits/` folder, ADR 0001 (environment) and 0002 (compute) as **Proposed**.
- Rules added to `AGENTS.md`: label mapping test, fair paired comparison, separate theses, no PR for small changes.
- Not run: CI (needs a push). Nothing installed.

### A. Repo and AI setup (2026-10-17)
- Repo, folder tree, AGENTS.md system, nine workflow skills, hook, CI file, docs skeleton.
- Not run: CI (needs a push), `/audit`, `/scope` skills (files were written by hand from the guide).

### Proposal draft (teal medical-journal template) (2026-10-17)
- `writing/proposal/proposal.tex`, 7 pages, builds with XeLaTeX.
- `writing/refs.bib` 19 entries, **all unverified**.

## In progress
- None.

## Next
- Later: the 7 review nits (asserts to ValueError, check_splits relative paths, runlog nan in TOML, GPU memory check in Step 5).
- Step 7 analysis spec: settle the two Deferred items in `docs/scope/thesis/scope.md` (S6 neighbourhood per mode or shared; confidence gap vs entropy) before the prereg tag.
- Human: create the fine grained read only token (this repo only, Contents: read), store it in Kaggle Secrets as `GITHUB_READ_TOKEN`, confirm the dataset slug, check the quota, then run Session A of `experiments/0003-baseline/KAGGLE.md` and paste back the listed lines plus `timing.json`.
- AI (next chat, after Session A): commit `timing.kaggle.json`, the rule's `iterations`, ADR 0002 projection, and the Session B pin in `KAGGLE.md`.
- Step 7 spec: TTA timing scope (move flips and averaging to the GPU, or time passes only) before RQ5.
- Human: copy the official BraTS 2023 GLI citation list and data terms from the Synapse "Data Conditions" page into `docs/literature/index.md` and `data/DATA.md`; replace the `[CITE?]` in the proposal.
- Human (optional): check the minor bib fields behind login pages (LNCS volumes 9351, 9901, 11384; NeurIPS pages 8024-8035).
- Human or a later chat: open the official BraTS 2023 evaluation code and look for an empty-mask HD95 rule (record only; the protocol stays frozen).
- Supervisor reads the proposal.

## Blocked / waiting on supervisor
- Thesis template, page limit, deadlines, language, spelling.
- Ethics approval.
- BraTS terms text: use is confirmed (2026-11-30); only a public demo of BraTS images waits on the official terms text in `data/DATA.md`.
- Roll number for the cover page.
