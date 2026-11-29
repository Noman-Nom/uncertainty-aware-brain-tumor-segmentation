"""Tracer bullet: one thin run through S0 to S9 on 3 train and 2 val patients (spec 0003).

Selects cases by code, trains a tiny 3D U-Net, predicts each val case in two modes from the same
weights (`single`, and `tta` with 8 flips), and writes per case metrics, error detection AUROC,
cost and one entropy map. The numbers are a plumbing check, not a result.

Run (slow, the human, laptop GPU), twice with the same seed:
    uv run python experiments/0002-tracer-bullet/run_tracer.py --run-name gpu-a
    uv run python experiments/0002-tracer-bullet/run_tracer.py --run-name gpu-b
Then, with R=results/0002-tracer-bullet and E=experiments/0002-tracer-bullet:
    uv run python $E/check_tracer.py $R/gpu-a
    uv run python $E/check_tracer.py $R/gpu-a --compare $R/gpu-b
    uv run python $E/make_table.py $R/gpu-a
"""
import argparse
import csv
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.data import (  # noqa: E402
    REGIONS,
    REPO,
    assert_writable_output,
    brats_data_dir,
    check_inputs,
    eval_transforms,
    items,
    patient_of,
    select_cases,
    train_transforms,
)
from common.metrics import error_detection, neighbourhood, region_metrics  # noqa: E402
from common.model import build_model, predict_probs  # noqa: E402
from common.runlog import (  # noqa: E402
    RunRecord,
    config_hash,
    dump_config,
    git_info,
    load_config,
    versions,
)
from common.seed import determinism_state, set_seed  # noqa: E402
from common.training import (  # noqa: E402
    cycle,
    failed_reason,
    loss_window,
    save_checkpoint,
    train_loop,
)
from common.uncertainty import FLIP_AXES, binary_entropy, tta_probs  # noqa: E402

EXTRA_KEYS = (
    "n_train", "n_val", "train_cases", "val_cases", "iterations", "loss_window",
    "loss_first_mean", "loss_last_mean", "skipped_steps", "peak_reserved_train_mib",
    "determinism_warnings", "map_case",
)
METRIC_COLUMNS = (
    "case_id", "patient_id", "mode", "region", "dice", "hd95_mm", "sensitivity", "precision",
    "gt_empty", "pred_empty", "auroc", "n_neigh", "n_err", "auroc_undefined",
    "auroc_shared", "n_neigh_shared", "n_err_shared", "auroc_shared_undefined",
)
SHARED_KEYS = {"auroc": "auroc_shared", "n_neigh": "n_neigh_shared", "n_err": "n_err_shared",
               "auroc_undefined": "auroc_shared_undefined"}
COST_COLUMNS = ("case_id", "mode", "n_passes", "wall_s", "peak_alloc_mib")
MODES = ("single", "tta")
WT = REGIONS.index("WT")


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--config", default=str(HERE / "config.toml"))
    ap.add_argument("--data-dir", default=None, help="default: BRATS_DATA_DIR")
    ap.add_argument("--splits", default=str(REPO / "data" / "splits" / "splits.csv"))
    ap.add_argument("--out", default=str(REPO / "results" / "0002-tracer-bullet"))
    ap.add_argument("--device", choices=("auto", "cpu"), default="auto")
    return ap.parse_args(argv)


def pick_device(name):
    if name == "auto" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def timed(fn, device):
    """(fn(), seconds, peak allocated MiB or NaN on CPU); CUDA synchronised around fn."""
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    out = fn()
    if cuda:
        torch.cuda.synchronize(device)
    sec = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated(device) / 2**20 if cuda else math.nan
    return out, sec, peak


def write_csv(path, columns, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


def pipeline(cfg, rec, run_dir, data_dir, train_cases, val_cases, device):
    """Train, then score each val case in both modes. Writes every output file."""
    from monai.data import CacheDataset, DataLoader, Dataset

    t, inf = cfg["train"], cfg["infer"]
    eps, radius = cfg["uncertainty"]["eps"], cfg["error"]["radius_vox"]
    # seed first: MONAI transforms take their random state when they are built (spec 0003)
    g = set_seed(cfg["run"]["seed"])
    model = build_model(cfg).to(device)
    ds = CacheDataset(items(data_dir, train_cases), train_transforms(cfg), cache_rate=1.0,
                      num_workers=0, progress=False)
    loader = DataLoader(ds, batch_size=1, shuffle=True, num_workers=t["num_workers"],
                        generator=g)
    out = train_loop(model, cycle(loader), cfg, device, run_dir / "train_log.csv")
    save_checkpoint(run_dir / "last.pt", model, out["optimiser"], out["scaler"],
                    t["iterations"])
    # free the optimiser and scaler state, so inference memory measures inference only
    # (review 2026-11-29)
    del out["optimiser"], out["scaler"]
    if device.type == "cuda":
        torch.cuda.empty_cache()
    w, first, last = loss_window(out["losses"])
    rec.update(loss_window=w, loss_first_mean=first, loss_last_mean=last,
               skipped_steps=out["skipped_steps"],
               peak_reserved_train_mib=out["peak_reserved_mib"])
    rec.write()

    model.eval()
    cases = sorted(val_cases)
    evals = Dataset(items(data_dir, cases), eval_transforms(cfg))
    (run_dir / "maps").mkdir()
    rows, cost = [], []
    for i in range(len(cases)):
        d = evals[i]
        case, image = d["case_id"], d["image"]
        label, pixdim = d["label"] > 0.5, d["pixdim"]
        if i == 0:
            predict_probs(model, image, cfg, device)  # untimed warm up
        p1, s1, m1 = timed(lambda im=image: predict_probs(model, im, cfg, device), device)
        (pt, _var), st, mt = timed(lambda im=image: tta_probs(model, im, cfg, device), device)
        probs = {"single": p1, "tta": pt}
        preds = {mode: probs[mode] > inf["threshold"] for mode in MODES}
        # one zone for both modes: the union of both predicted WTs and the reference WT, so
        # single and tta are also scored on the same voxels (review 2026-11-29; Step 7 decides)
        shared = neighbourhood(preds["single"][WT] | preds["tta"][WT], label[WT], radius)
        ent = {}
        for mode, sec, peak, n in (("single", s1, m1, 1), ("tta", st, mt, len(FLIP_AXES))):
            pred = preds[mode]
            ent[mode] = binary_entropy(probs[mode], eps)
            neigh = neighbourhood(pred[WT], label[WT], radius)
            for ri, region in enumerate(REGIONS):
                m = region_metrics(pred[ri], label[ri], pixdim)
                e = error_detection(pred[ri], label[ri], ent[mode][ri], neigh)
                es = error_detection(pred[ri], label[ri], ent[mode][ri], shared)
                rows.append({"case_id": case, "patient_id": patient_of(case), "mode": mode,
                             "region": region, **{k: m[k] for k in METRIC_COLUMNS[4:10]}, **e,
                             **{SHARED_KEYS[k]: v for k, v in es.items()}})
            cost.append({"case_id": case, "mode": mode, "n_passes": n, "wall_s": sec,
                         "peak_alloc_mib": peak})
        if i == 0:
            np.savez_compressed(run_dir / "maps" / f"{case}.npz",
                                entropy_single=ent["single"].astype(np.float16),
                                entropy_tta=ent["tta"].astype(np.float16))
            rec.update(map_case=case)
    write_csv(run_dir / "metrics.csv", METRIC_COLUMNS, rows)
    write_csv(run_dir / "cost.csv", COST_COLUMNS, cost)


def setup(cfg, rec, run_dir, device_name):
    """Config copy, device and provenance into run.json. Returns the device."""
    dump_config(cfg, run_dir / "config.toml")
    device = pick_device(device_name)
    commit, dirty = git_info()
    rec.update(config_hash=config_hash(cfg), git_commit=commit, git_dirty=dirty,
               device=str(device),
               gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else None,
               versions=versions())
    rec.write()
    return device


def main(argv=None):
    args = parse(argv)
    cfg = load_config(args.config)
    data_dir = Path(args.data_dir) if args.data_dir else brats_data_dir()
    if data_dir is None:
        print("FAIL: BRATS_DATA_DIR is not set (environment or .env) and no --data-dir given")
        return 1
    r = cfg["run"]
    train_cases, val_cases = select_cases(args.splits, r["n_train"], r["n_val"], r["timepoint"])
    missing = check_inputs(data_dir, train_cases + val_cases)
    if missing:
        print("FAIL: missing input files:\n  " + "\n  ".join(missing))
        return 1
    run_dir = Path(args.out) / args.run_name
    assert_writable_output(run_dir, data_dir)
    try:
        run_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        print(f"FAIL: {run_dir} exists; pick a new --run-name")
        return 1
    # run.json exists from here on, so any later error is recorded (review 2026-11-29)
    rec = RunRecord(
        run_dir, extra_keys=EXTRA_KEYS, run_id=args.run_name, seed=r["seed"],
        data_dir=str(data_dir), n_train=len(train_cases), n_val=len(val_cases),
        train_cases=train_cases, val_cases=val_cases,
        iterations=cfg["train"]["iterations"])
    t0 = time.perf_counter()
    status, reason, code = "failed", None, 1
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            device = setup(cfg, rec, run_dir, args.device)
            pipeline(cfg, rec, run_dir, data_dir, train_cases, val_cases, device)
            status, code = "ok", 0
        except KeyboardInterrupt:
            status, reason, code = "interrupted", "KeyboardInterrupt", 130
        except Exception as e:  # NonFiniteLoss, CUDA out of memory, anything else
            reason = failed_reason(e)
        finally:
            seen = []
            for wn in caught:
                msg = f"{wn.category.__name__}: {wn.message}"
                if issubclass(wn.category, UserWarning) and msg not in seen:
                    seen.append(msg)
            try:
                det = determinism_state()
            except Exception:  # never let the record step hide the real reason
                det = None
            rec.update(status=status, reason=reason, determinism=det,
                       determinism_warnings=seen, wall_time_s=time.perf_counter() - t0)
            rec.write()
    print(f"{status.upper()}: {run_dir}" + (f" ({reason})" if reason else ""))
    return code


if __name__ == "__main__":
    sys.exit(main())
