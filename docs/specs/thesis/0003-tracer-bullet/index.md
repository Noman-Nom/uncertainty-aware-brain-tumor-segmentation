# 0003. Tracer bullet: one thin run from BraTS files to a table in a PDF

**Date**: 2026-11-29
**Status**: In Progress
**Scope feature**: row 2, "Tracer bullet: tiny end to end" (`docs/scope/thesis/scope.md`)
**Code folder**: `experiments/0002-tracer-bullet/` (folder numbers are build order, spec numbers are spec order; the two differ on purpose)

## Summary

You build one small run that touches every stage of the pipeline once. It picks 5 cases by code (3 train, 2 val), trains a tiny 3D U-Net for 150 steps, predicts the 2 val cases twice (one plain pass, and flip TTA with 8 passes), and computes Dice, an entropy uncertainty map and one AUROC per region (how well uncertainty picks out wrong voxels). It also records cost and turns the numbers into a LaTeX table inside a small PDF. The numbers mean nothing scientifically. What matters is that every later step only thickens a pipeline that already works and gives the same numbers twice with the same seed.

## Requirements

**User stories**:
- As the student, I want one command chain from raw BraTS files to a table in a PDF, so that Steps 6 and 7 only make each stage bigger instead of wiring it for the first time.
- As the supervisor or examiner, I want every number in that table to trace back to a script, a config hash, a git commit and a seed, so that I can trust it and rerun it.

**Acceptance criteria**:
- **AC-1 (cases)**: Cases come from `common.data.select_cases(splits.csv, n_train=3, n_val=2, timepoint=0)`: the first 3 train and first 2 val patients by sorted patient ID, one timepoint 0 case each. No case comes from the `test` split, and no patient appears in both lists (both asserted by `select_cases`, and checked again by `check_tracer.py` against `splits.csv`). The case lists go into `run.json`.
- **AC-2 (training)**: Training runs 150 iterations (batch 1, one 64^3 patch per step, fp16 autocast with `GradScaler` on CUDA) to completion. `train_log.csv` has one row per iteration (`iteration`, `loss`, `lr`), flushed every row. Learning signal: mean `loss` over the last W iterations is below the mean over the first W, with W = min(25, iterations // 2). On CUDA, peak stats are reset before training, and peak reserved memory is logged and must stay below 3500 MiB (a headroom margin on the 4 GB card; an out of memory error is the hard failure). The loss signal and the memory limit are checked by `check_tracer.py`, not by `run_tracer.py`, so a weak loss window never turns the run itself into `failed`.
- **AC-3 (single pass and TTA, same model)**: After training, the same in memory model (also saved as `last.pt`) predicts every val case in two modes with the same sliding window settings. `single` is one pass of `common.model.predict_probs`. `tta` is T = 8 passes, one per subset of the three spatial axes; each pass flips the input, predicts, flips the probabilities back on the same axes, and the 8 maps are averaged **before** any threshold. Both modes threshold at 0.5 for their masks. TTA also gives the variance across the 8 passes (population variance, ddof 0).
- **AC-4 (flip back test)**: A fast test with a pointwise toy network (a 1x1x1 convolution, so flipping commutes with it) shows the TTA mean equals the single pass within 1e-6, and, on CPU, the TTA identity pass equals the single pass exactly. The same test shows that averaging without the flip back gives a different map on a non symmetric toy input, so the test would catch a missing flip back.
- **AC-5 (uncertainty map)**: Per mode and region, the uncertainty map is the binary entropy in nats, H(p) = -p ln p - (1 - p) ln(1 - p), with p clipped to [1e-6, 1 - 1e-6]. `single` uses the pass probability; `tta` uses the TTA mean. `common.uncertainty` also has `confidence_gap(p) = 1 - max(p, 1 - p)` and the TTA variance, with fast tests on known values (H(0.5) = ln 2, H(1e-6 clip) close to 0). For the first val case (sorted ID), the 2 x 3 entropy maps are saved as float16 in `results/0002-tracer-bullet/<run>/maps/<case_id>.npz`, and nowhere else. No image of any kind is written under `writing/`.
- **AC-6 (segmentation metrics, S5)**: `metrics.csv` has exactly n_val x 2 x 3 rows (case x mode x region, 12 for this run), with `dice`, `hd95_mm`, `sensitivity`, `precision`, `gt_empty`, `pred_empty` from `common.metrics.region_metrics` (the one empty mask rule, `HD95_EMPTY_MM` = 373.13 mm, spacing from the case `pixdim`). No `dice` or `hd95_mm` is NaN.
- **AC-7 (error detection, S6 tiny)**: Per case, mode and region: the neighbourhood is every voxel within Euclidean distance 5 voxels of the union of **that mode's** predicted WT and the reference WT (`scipy.ndimage.distance_transform_edt` on the complement of the union, `<= 5`). Error = that region's predicted mask differs from the reference mask, inside the neighbourhood. AUROC of the entropy map as the score for error, rank based with ties averaged (`scipy.stats.rankdata`, the Mann Whitney form). The row stores `auroc`, `n_neigh`, `n_err`, `auroc_undefined`. When the neighbourhood is empty or holds only errors or only correct voxels, `auroc` is NaN and `auroc_undefined` is True (ET can be empty: 33 cases in our audit). Fast known answer tests: perfect ranking gives 1.0, reversed gives 0.0, all tied gives 0.5, one class gives NaN; a toy neighbourhood of radius 1 around one voxel holds exactly 7 voxels. *Review fix 2026-11-29:* each row also holds `auroc_shared`, `n_neigh_shared`, `n_err_shared`, `auroc_shared_undefined`, scored the same way in one zone shared by both modes (within 5 voxels of the union of the single WT, the TTA WT and the reference WT), so both readings exist for Step 7 to choose from. `n_neigh_shared` is the same for both modes of a case.
- **AC-8 (cost, S8 tiny)**: `cost.csv` has one row per val case and mode: `wall_s` (CUDA synchronised before and after, timing covers all passes of that mode, after one untimed warm up pass on the first case) and `peak_alloc_mib` (`torch.cuda.reset_peak_memory_stats` before each mode; NaN on CPU). TTA runs its own 8 passes; it never reuses the single pass. *Review fix 2026-11-29:* the optimiser and scaler state are freed (and the CUDA cache emptied) before inference, so `peak_alloc_mib` measures inference only.
- **AC-9 (statistics and table, S9 tiny)**: `make_table.py <run dir>` reads only that run's `metrics.csv`, `cost.csv` and `run.json` and writes `writing/tables/0002-tracer-bullet.tex`. The file is a `table` float with `\caption` and `\label{tab:tracer}`, a `booktabs` tabular, numbers at 3 decimals, and `_` and `%` escaped. Per mode: mean Dice for WT, TC, ET; mean AUROC for WT, TC, ET (undefined rows left out, with their count shown; `--` when no row is defined); mean `wall_s` and NaN aware mean `peak_alloc_mib` (`n/a` when all NaN); the count of rows hit by the one empty penalty (`gt_empty` XOR `pred_empty`) and, separately, the count of both empty rows. Plus one paired line for WT: per patient d = AUROC(tta) - AUROC(single) (cases averaged per patient first, patients with an undefined AUROC in either mode dropped), giving n and mean d. The bootstrap 95 % CI (`common.stats.bootstrap_indices` with 1000 resamples and seed 2026, then `bootstrap_ci`) and the Wilcoxon p (`common.stats.paired_wilcoxon`) are computed only when n >= 6; below that both print `n/a (n < 6)`, because with n = 2 the exact two sided p can never go below 0.5 and the asymptotic p would mislead. Neither function is ever called with n = 0. The caption prints the computed n: "Tracer bullet on n of 2 validation patients. A plumbing check only, not a result." *Review fix 2026-11-29:* one more row, the mean shared zone WT AUROC per mode; memory that was not measured prints `n/a`.
- **AC-10 (tracer PDF)**: `writing/tracer/tracer.tex` (XeLaTeX, Times New Roman, as in `writing/AGENTS.md`) inputs `../tables/0002-tracer-bullet.tex`. `cd writing/tracer && latexmk -xelatex tracer.tex` builds with no errors. The PDF and build files are ignored by git (a `.gitignore` rule is added if none covers them). CI cannot build this PDF because the table comes from `results/`, which is not in git.
- **AC-11 (run record and failures)**: `run_tracer.py --run-name <name>` writes to `results/0002-tracer-bullet/<name>/` and refuses to start if that folder exists. It calls `common.data.assert_writable_output` before writing anything. `run.json` holds `RUN_KEYS` plus the extra keys listed under *Feature design*; it is written as `running` at start and `ok`, `failed` or `interrupted` at exit. A non finite loss (`torch.isfinite(loss)` before backward) or a CUDA out of memory error gives status `failed` with the reason and exit code 1. Steps skipped by `GradScaler` are counted in `skipped_steps`, not treated as failures. *Review fix 2026-11-29:* `run.json` is written right after the run folder is made; the config copy, device and provenance (git, versions, GPU name) are filled inside the protected block, so an error there is also recorded as `failed`.
- **AC-12 (determinism)**: A fast CPU test runs the whole tracer twice on synthetic cases with the same seed and finds `metrics.csv` and the `loss` column of `train_log.csv` exactly equal. On the laptop GPU, you run it twice with the same seed, and `check_tracer.py <run a> --compare <run b>` passes when both runs have the same `config_hash`, the `loss` column agrees within an absolute 1e-4, and `dice` and `auroc` agree within an absolute 1e-3. Rows are joined on (`case_id`, `mode`, `region`); NaN equals NaN; non numeric columns must match exactly. The largest difference of every numeric column (HD95 included) is printed but only those three are gated, because one boundary voxel moves HD95 by a millimetre or more. `cost.csv` and wall time are never compared. A fully deterministic GPU run shows all differences as 0; the printout says which it was. `run.json` records `determinism_state()` and every determinism warning caught. *Review fix 2026-11-29:* `--compare` also requires the same `seed`, `git_commit`, `n_train`, `n_val`, `train_cases` and `val_cases`, and gates `auroc_shared` at 1e-3.
- **AC-13 (check script)**: `check_tracer.py <run dir> [--structure-only]` exits 0 on pass and 1 with the reason on failure. `--structure-only` (used by the synthetic tests) skips the loss signal and memory checks. It checks status `ok`, row counts and columns of `metrics.csv` and `cost.csv`, the modes `single` and `tta` and regions WT, TC, ET, no NaN Dice or HD95, AUROC in [0, 1] or NaN with `auroc_undefined`, the AC-2 loss signal and memory limit, AC-1 case rules against `splits.csv`, and that the map file exists under the run folder.
- **AC-14 (gates and budget)**: `uv run ruff check .` and `uv run pytest -q` pass with no data and no GPU. A full `run_tracer.py` on the laptop takes under 10 minutes (`wall_time_s` in `run.json`). `docs/whats-built.md`, `context/progress-tracker.md` and the `experiments/AGENTS.md` commands are updated in the same change.

## Decision

**Chosen option**: Option 1: a thin full thread from S0 to S9, built from small pieces in `experiments/common/` (`training.py` ported stripped from qarar-research 62caa5e per spec 0002, plus new `uncertainty.py` and error detection added to `metrics.py`), with one tracer script that calls them.

The tracer reuses the Step 4 data layer as it is, adds only the smallest form of each later stage, and puts every reusable part in `common/`, so Step 6 and Step 7 import the same code.

**Implementation skills**: `pytorch-patterns` (`affaan-m/ecc`, `.claude/skills/pytorch-patterns/`) · `python-testing-patterns` (`wshobson/agents`, `.claude/skills/python-testing-patterns/`) · `scipy-best-practices` (`mindrally/skills`, `.claude/skills/scipy-best-practices/`)

Choices fixed by this spec. Each is an **AI default, you may override**; the runner up is beside it and the reasons are in [rationale.md](rationale.md).

| Area | Choice | Runner up |
|---|---|---|
| Cases | 3 train + 2 val patients, timepoint 0, via `select_cases` | 4 + 1 (one val case gives no paired line) |
| Model | MONAI `UNet` via `common.model.build_model`, channels (8, 16, 32, 64), strides (2, 2, 2), `num_res_units` 1, MONAI default instance norm | the Step 6 model size (that is Step 6's memory test to decide) |
| Patch and window | train patch 64^3; inference roi 64^3, `sw_batch_size` 1, overlap 0.5, gaussian | 96^3 (slower, gains nothing here) |
| Loading | `monai.data.CacheDataset` over `common.data.items` with `train_transforms(cfg)` (the deterministic `Preprocess` is cached, the random recipe runs per step); `DataLoader` with `num_workers=0`, `shuffle=True` and the generator from `set_seed`, cycled endlessly | `common.cache` npz path (needs a cache build step first) |
| Augmentation | the existing `_train_recipe`: pos 1, neg 1, `flip_p` 0.5, `intensity_scale` 0.1, `intensity_shift` 0.1 | none |
| Loss | MONAI `DiceLoss(sigmoid=True)` + `torch.nn.BCEWithLogitsLoss`, equal weight, computed in float32 | `DiceFocalLoss` |
| Optimiser | AdamW, lr 1e-3, weight decay 1e-5, cosine decay over the 150 iterations (`CosineAnnealingLR`, `T_max` 150), `GradScaler` on CUDA | constant lr |
| Validation in training | none; the final weights are used | val every N steps (no model selection happens in a tracer) |
| Checkpoint | `last.pt` only (model, optimiser, scaler, iteration) | also `best.pt` |
| TTA | 8 flips, every subset of the 3 spatial axes, flip back, mean of probabilities; streamed mean and variance (Welford), so 8 maps are never held at once | store all 8 maps |
| Uncertainty score for AUROC | binary entropy, nats, eps 1e-6 | `confidence_gap` (gives the same AUROC, see Consequences) |
| Neighbourhood | Euclidean ball, radius 5 voxels, around the union of the mode's predicted WT and reference WT; one WT neighbourhood shared by all three regions of that mode | cube of side 11 (`binary_dilation` with a full structuring element) |
| AUROC | own rank based function in `common/metrics.py` (scikit learn is not in `uv.lock`) | add scikit learn (needs an ADR) |
| Metrics grid | cropped grid from `Preprocess`; HD95 penalty from the full grid (`HD95_EMPTY_MM`) | uncrop to 240 x 240 x 155 first |
| Determinism | `set_seed(2026)`; GPU compare gates loss (1e-4), Dice and AUROC (1e-3); CPU test exact | exact on GPU too (may fail on a CUDA kernel with no deterministic version) |
| Device | `--device auto` (CUDA if present), `--device cpu` allowed | CUDA only |
| Failures | fail loud, no resume | resume from `last.pt` |
| Outputs | `results/0002-tracer-bullet/<run>/`: `run.json`, `config.toml` copy, `train_log.csv`, `last.pt`, `metrics.csv`, `cost.csv`, `maps/<case>.npz` | one combined CSV |
| Branch | `/develop` builds on `feat/tracer-bullet` and opens a PR (a Step 5 milestone, per `AGENTS.md`) | straight on `main` |

## Feature design

**Data model sketch** (files, not a database):

`experiments/0002-tracer-bullet/config.toml`:

| Table | Keys and values |
|---|---|
| `[run]` | `seed = 2026`, `n_train = 3`, `n_val = 2`, `timepoint = 0` |
| `[model]` | `channels = [8, 16, 32, 64]`, `strides = [2, 2, 2]`, `num_res_units = 1` |
| `[train]` | `iterations = 150`, `patch = [64, 64, 64]`, `pos = 1`, `neg = 1`, `flip_p = 0.5`, `intensity_scale = 0.1`, `intensity_shift = 0.1`, `lr = 1e-3`, `weight_decay = 1e-5`, `amp = true`, `num_workers = 0` |
| `[infer]` | `roi = [64, 64, 64]`, `sw_batch_size = 1`, `overlap = 0.5`, `threshold = 0.5` |
| `[uncertainty]` | `eps = 1e-6` (the 8 flips are fixed by `FLIP_AXES`, not configured) |
| `[error]` | `radius_vox = 5` |
| `[stats]` | `bootstrap_resamples = 1000`, `bootstrap_seed = 2026` |

`metrics.csv` (12 rows): `case_id` str, `patient_id` str, `mode` (`single` or `tta`), `region` (`WT`, `TC`, `ET`), `dice` float, `hd95_mm` float, `sensitivity` float or NaN, `precision` float or NaN, `gt_empty` bool, `pred_empty` bool, `auroc` float or NaN, `n_neigh` int, `n_err` int, `auroc_undefined` bool, then `auroc_shared` float or NaN, `n_neigh_shared` int, `n_err_shared` int, `auroc_shared_undefined` bool (review fix). Unique key: (`case_id`, `mode`, `region`).

`cost.csv` (4 rows): `case_id`, `mode`, `n_passes` (1 or 8), `wall_s` float, `peak_alloc_mib` float or NaN. Unique key: (`case_id`, `mode`).

`train_log.csv` (150 rows): `iteration` int from 1, `loss` float, `lr` float.

`run.json`: `RUN_KEYS` from `common.runlog`, plus `n_train`, `n_val`, `train_cases`, `val_cases`, `iterations`, `loss_first_mean`, `loss_last_mean`, `loss_window`, `skipped_steps`, `peak_reserved_train_mib`, `determinism_warnings` (list of str), `map_case`.

`maps/<case_id>.npz`: arrays `entropy_single` and `entropy_tta`, each float16 (3, X, Y, Z) on the cropped grid, in `REGIONS` order.

**State transitions**: `run.json` status: `running` -> `ok` | `failed` | `interrupted` (from `common.runlog.STATUSES`). Nothing else has state.

**API surface** (functions and commands):

| Function or command | Inputs | Outputs | Key errors |
|---|---|---|---|
| `common.training.make_loss()` | none | callable `(logits, target) -> float32 loss` | none |
| `common.training.train_loop(model, batches, cfg, device, log_path, loss_fn=None)` | model, an endless batch iterator from `cycle(loader)`, cfg, device, path of `train_log.csv`, optional loss (default `make_loss()`; tests pass a NaN loss here) | dict: `losses`, `skipped_steps`, `peak_reserved_mib` | `NonFiniteLoss` (new exception) on a non finite loss |
| `common.training.save_checkpoint(path, model, optimiser, scaler, iteration)` | as named | `last.pt` | none |
| `common.uncertainty.FLIP_AXES` | constant | the 8 tuples of spatial axes of a (C, X, Y, Z) array: `()`, `(1,)`, `(2,)`, `(3,)`, `(1, 2)`, `(1, 3)`, `(2, 3)`, `(1, 2, 3)` | none |
| `common.uncertainty.tta_probs(model, image, cfg, device)` | normalised image (4, X, Y, Z) | `(mean, var)`, each (3, X, Y, Z) float32 | none |
| `common.uncertainty.binary_entropy(p, eps)` / `confidence_gap(p)` | array of probabilities | array, same shape | none |
| `common.metrics.neighbourhood(pred_wt, gt_wt, radius_vox)` | two bool (X, Y, Z) | bool (X, Y, Z) | none |
| `common.metrics.auroc(scores, is_error)` | 1D float, 1D bool | float or NaN | none |
| `common.metrics.error_detection(pred, gt, score, neigh)` | bool, bool, float, bool, all (X, Y, Z) | dict: `auroc`, `n_neigh`, `n_err`, `auroc_undefined` | none |
| `run_tracer.py` | `--run-name` (required), `--config` (default the folder's `config.toml`), `--data-dir` (default `BRATS_DATA_DIR`), `--splits` (default `data/splits/splits.csv`), `--out` (default `results/0002-tracer-bullet`), `--device` (`auto` or `cpu`) | the run folder | exit 1 with `failed`; refuses an existing run folder |
| `make_table.py <run dir>` | run folder, `--out` (default `writing/tables/0002-tracer-bullet.tex`) | the `.tex` table | exit 1 if the run status is not `ok` |
| `check_tracer.py <run dir> [--compare <run dir>] [--structure-only]` | one or two run folders, `--splits` | exit 0 or 1 with the reason | exit 1 on any failed check |

**Value sourcing**:

| Action | Value | Source |
|---|---|---|
| select cases | train and val case IDs | `select_cases(splits.csv, n_train, n_val, timepoint)` with `[run]` config |
| load | image, label regions, WT mask, spacing | `common.data.Preprocess` (`image`, `label`, `wt`, `pixdim`) |
| train | patch, loss, lr | `[train]` config, `make_loss`, cosine from `lr` and `iterations` |
| predict | single probabilities | `common.model.predict_probs` with `[infer]` |
| predict | TTA mean and variance | `common.uncertainty.tta_probs` with `FLIP_AXES` |
| masks | predicted region masks per mode | probability `> [infer] threshold` |
| S5 | Dice, HD95, sensitivity, precision, empty flags | `region_metrics(pred, gt, pixdim)`, penalty `HD95_EMPTY_MM` |
| S6 | neighbourhood | `neighbourhood(pred[WT], label[WT], [error] radius_vox)` for that mode |
| S6 | error set | `pred[r] != label[r]` inside the neighbourhood |
| S6 | score | `binary_entropy` of the mode's probability for region r, `[uncertainty] eps` |
| S8 | wall time, peak memory | `time.perf_counter` around the mode with `torch.cuda.synchronize`; `torch.cuda.max_memory_allocated` |
| S9 | per patient d, CI, p | `metrics.csv` rows grouped by `patient_id`; `bootstrap_indices` with `[stats]`; `paired_wilcoxon` |
| run.json | config hash, git, versions, determinism | `common.runlog` (`config_hash`, `git_info`, `versions`), `common.seed.determinism_state`, warnings caught with `warnings.catch_warnings(record=True)` and `simplefilter("always")` |
| map | which case is saved | first of the sorted val case IDs |
| table caption | n | number of val patients with a defined WT AUROC in both modes |

**Key invariants**:
- No test split case is ever read by the tracer (asserted at selection, checked again by `check_tracer.py`).
- `single` and `tta` use the same weights, the same cases and the same window settings. Only the number of passes differs.
- Probabilities are averaged before thresholding, and always after the flip back.
- Nothing is written under `BRATS_DATA_DIR`; full maps live only in `results/`, which git ignores.
- Every number in the table comes from the run folder by `make_table.py`. Nothing is typed by hand.

**Security model**: no users or secrets. The data rule is what matters: BraTS volumes, masks and derived maps stay out of git (`results/*` and `writing/tables/` are already ignored; no image is written under `writing/figures/`). The table holds only summary numbers from 2 patients, and its PDF is not committed.

**Configuration required**: none new. `BRATS_DATA_DIR` already lives in the local `.env`.

**Critical test scenarios**:
- Happy path: synthetic end to end run on CPU in a temp folder (5 tiny synthetic NIfTI cases, a temp `splits.csv`, a test config with 3 iterations, 16^3 patch and roi, channels (4, 8), strides (2,)), then `check_tracer.py --structure-only` passes and `make_table.py` writes a table. Verifies **AC-1**, **AC-3**, **AC-6**, **AC-8**, **AC-9**, **AC-11**, **AC-13**.
- Determinism: the same synthetic run twice, the same seed, gives equal `metrics.csv` and loss. Verifies **AC-12**.
- Flip back: the pointwise toy network test. Verifies **AC-4**.
- Known answers: entropy values, AUROC cases, radius 1 neighbourhood. Verifies **AC-5**, **AC-7**.
- Failure: a loss forced to NaN gives `run.json` status `failed`, exit 1; an existing run folder is refused. Verifies **AC-11**.
- Data safety: a test split case in the case list makes `check_tracer.py` fail; writing under the data folder is refused. Verifies **AC-1**, **AC-11**.

## Build details (pinned after the cross check, AI defaults, you may override)

These settle what the builder would otherwise have to invent.

- **Order in `run_tracer.py`**: parse args; resolve `--data-dir` (missing `BRATS_DATA_DIR` exits 1 with a reason); `select_cases`; `check_inputs(data_dir, cases)` (missing files exit 1); `assert_writable_output(run_dir)`; `run_dir.mkdir(parents=True, exist_ok=False)` (an existing folder exits 1 **before** any `run.json` is written); write `config.toml` into the run folder with `dump_config` of the effective config; `RunRecord`; then `set_seed(seed)` **before** `build_model`, the transforms, `CacheDataset` and `DataLoader` are built (MONAI transforms take their random state at construction). `set_seed` runs at the start of every run, so two runs in one process (the AC-12 test) match.
- **run.json sources**: `run_id` = `--run-name`; `seed` = `cfg["run"]["seed"]`; `data_dir` = the resolved data folder; `device` = `str(device)`; `gpu` = `torch.cuda.get_device_name(0)` or null on CPU; `config_hash` = `config_hash` of the effective config (the file, no CLI override changes it); `git_commit`, `git_dirty` from `git_info`; `versions` from `versions()`; `determinism` from `determinism_state()`; `wall_time_s` from start to exit.
- **Failures**: the whole run is wrapped so the status is always written in a `finally`. `NonFiniteLoss` and CUDA out of memory are `failed` with that reason; any other exception is `failed` with the exception type and message as `reason`; all exit 1. `KeyboardInterrupt` is `interrupted`, exit 130.
- **Warnings**: one `warnings.catch_warnings(record=True)` with `simplefilter("always")` wraps the whole run; the messages of determinism related warnings (and every `UserWarning` from torch) go to `determinism_warnings`.
- **Loading**: `monai.data.CacheDataset(items, train_transforms(cfg), cache_rate=1.0, num_workers=0)` (it caches `Preprocess` and the deterministic pad); `monai.data.DataLoader(batch_size=1, shuffle=True, num_workers=0, generator=g)`, whose `list_data_collate` turns the one sample list from `RandCropByPosNegLabeld` into a batch dict; the loop reads `batch["image"]` and `batch["label"]`.
- **Endless loader**: `cycle(loader)` is `while True: yield from loader`, never `itertools.cycle` (that caches the first epoch and freezes the random crops).
- **Training step**: `model.train()` for the loop, `model.eval()` before inference. Each step: zero grad, forward under autocast (CUDA only), loss in float32, `torch.isfinite(loss)` check, backward through `GradScaler` (enabled only on CUDA with `amp`), `scaler.step`, `scaler.update`, then `scheduler.step()` every iteration. The logged `lr` is the one applied at that step (read before `scheduler.step()`); the logged `loss` is the unscaled float32 value. A step counts as skipped when `scaler.get_scale()` drops after `update`.
- **TTA arrays**: each flip is `np.ascontiguousarray(np.flip(image, axis=f))` (a plain `np.flip` view has negative strides, which `torch.as_tensor` rejects), and the probabilities are flipped back the same way before the Welford update. The variance is unit tested only; nothing reports it yet.
- **Neighbourhood**: an empty union returns all False (so `n_neigh` = 0 and `auroc_undefined` = True). Distances are in voxels (default sampling), as the radius was fixed in voxels.
- **Cost timing**: the stopwatch covers only the call to `predict_probs` (single) or `tta_probs` (tta), with `torch.cuda.synchronize()` before and after; flips and the Welford update inside `tta_probs` count as TTA cost, entropy and metrics do not. The warm up is one untimed `predict_probs` on the first val case. `n_passes` is 1 or 8. `reset_peak_memory_stats` and `synchronize` run only when `device.type == "cuda"`.
- **Map file**: `np.savez_compressed`.
- **Synthetic fixture** (tests): 5 cases named `BraTS-GLI-0000N-000` with files `<case>-t1n.nii.gz`, `-t1c`, `-t2w`, `-t2f`, `-seg` (the suffixes `case_paths` matches); a brain block of nonzero values in every channel, a small tumour inside it with labels from {0, 1, 2, 3}; a temp `splits.csv` with columns `case_id,patient_id,timepoint,split,stratum` (3 train, 2 val); 1 mm spacing. `HD95_EMPTY_MM` stays the audit value. Load the hyphenated folder's scripts as `tests/test_audit.py` already does (`importlib.util.spec_from_file_location` plus `sys.path`).

## Build plan

Tracer Bullet order: the thinnest piece of each stage first, wired end to end on synthetic data, then the real run. `/develop` works on branch `feat/tracer-bullet`.

1. [x] `common/uncertainty.py`: `FLIP_AXES`, `tta_probs` (streamed mean and variance), `binary_entropy`, `confidence_gap`, with `tests/test_common_uncertainty.py` (flip back toy test, known entropy values). Satisfies **AC-3**, **AC-4**, **AC-5**.
2. [x] `common/metrics.py`: add `neighbourhood`, `auroc`, `error_detection`, with known answer tests in `tests/test_common_metrics.py`. Satisfies **AC-7**.
3. [x] `common/training.py`: **ported stripped** from qarar-research 62caa5e `experiments/common/training.py`, as spec 0002 decision 1 requires (header line names the source; the Step 8 acknowledgement already covers it). Keep and adapt only what this spec uses: `NonFiniteLoss`, `cycle`, `loss_window`, `failed_reason`, `save_checkpoint`, and the AMP step with its non finite check and skipped step count. Drop everything about missing modality patterns and strategies, `validate` and `selection_score`, and the resume path (`full_state`, `rng_state`, `keep_rows`, `_resume_record`); Step 6 ports resume with its own test. Calls change to our `RunRecord(extra_keys=..., defaults=...)`. Expose the API in the table above (`make_loss`, `train_loop`, `save_checkpoint`, `NonFiniteLoss`); cosine lr with no warm up. No sibling number (iterations, lr, sizes) is carried over. Add `tests/test_common_training.py` (3 CPU steps, NaN guard). Update the "deferred to Step 5" lines in `experiments/AGENTS.md` and `docs/whats-built.md`. Satisfies **AC-2**, **AC-11**.
4. [x] `experiments/0002-tracer-bullet/config.toml` and `run_tracer.py` (select, load, train, save `last.pt`, warm up, single and TTA per val case with timing, S5 and S6 rows, map for the first val case, `run.json` lifecycle and failure handling). Satisfies **AC-1**, **AC-2**, **AC-3**, **AC-5**, **AC-6**, **AC-7**, **AC-8**, **AC-11**.
5. [x] `tests/test_tracer.py`: the synthetic end to end run twice on CPU (happy path, determinism, NaN loss, existing folder). Satisfies **AC-12**, **AC-14**.
6. [x] `make_table.py` and `writing/tracer/tracer.tex`, plus a `.gitignore` rule for the tracer PDF and build files if none covers them. Satisfies **AC-9**, **AC-10**.
7. [x] `check_tracer.py` with `--compare` and `--atol`, and its tests (a good synthetic run passes, a broken one fails, a test split case fails). Satisfies **AC-1**, **AC-12**, **AC-13**.
8. [x] Docs: commands in `experiments/AGENTS.md` and the script docstrings, `docs/whats-built.md`, `context/progress-tracker.md`. Run the fast gates. Satisfies **AC-14**.
9. [x] You run the slow part (the AI prints the commands and waits for your last lines): two GPU runs with the same seed, `check_tracer.py` on each and `--compare`, then `make_table.py` and the tracer PDF build. Satisfies **AC-2**, **AC-8**, **AC-10**, **AC-12**, **AC-14**.

## Consequences

**Positive**:
- Every stage S0 to S9 runs once before any real experiment, so wiring bugs (a missing flip back, a wrong label mapping, a leak into test) show up on 5 cases in minutes, not after hours on Kaggle.
- `training.py`, `uncertainty.py` and the error detection functions are reused by Steps 6 and 7, so the tracer is not throwaway code.

**Negative / tradeoffs**:
- The numbers are meaningless: 150 steps on 3 cases give a poor model, and n = 2 makes the paired line a plumbing check only. A reader could mistake the table for a result, so the caption must say so.
- For a single sigmoid probability, `confidence_gap` is a monotone function of binary entropy, so the two give the **same** AUROC. The proposal lists both as baselines; Step 7 should keep them as one score for AUROC and say why. They can still differ in other uses, such as the filtered Dice thresholds.
- Each mode builds its neighbourhood from its own predicted WT, as the proposal defines it. So `single` and `tta` are scored on slightly different voxel sets. This is the tracer's provisional reading, **not** the frozen protocol. The Step 7 analysis spec must decide it before any test number.
- GPU determinism may fail if a CUDA kernel has no deterministic version. The stated tolerances, the printed differences and the recorded warnings make that visible; it is not hidden.
- The sliding window grid starts at the image origin, so a flipped input is tiled differently. The 8 TTA passes therefore differ by window placement as well as by flip, and the TTA variance includes that tiling variation. The pointwise toy test cannot see this; the thesis text should say so.
- CI cannot build the tracer PDF (its table needs `results/`).

**Neutral**:
- Deferred to Step 7 on purpose: AUPRC, filtered Dice, patient level Spearman, ECE (S7), secondary scores in the AUROC, the 2 and 10 voxel sensitivity radii, and averaging two timepoint patients (the tracer uses timepoint 0 only, so each patient has one case).
- The cache path (`common.cache`) is not used by the tracer.

## Follow-up

- [ ] Step 7 analysis spec: decide whether the S6 neighbourhood is per mode (as here) or shared between modes, before the protocol is frozen.
- [ ] Step 7 analysis spec: treat `confidence_gap` and single pass entropy as one score for AUROC, or drop one.
- [ ] After your GPU runs: record in the tracker whether the GPU compare passed exactly, within the tolerances, or failed, and which determinism warnings appeared.
- [ ] Kickoff said "/scope, then /architect". Scope row 2 already existed with a "Done when" line, so `/scope` was skipped (AI default, you may override).

## Rationale

See [rationale.md](rationale.md). Checks are in [verify.md](verify.md).
