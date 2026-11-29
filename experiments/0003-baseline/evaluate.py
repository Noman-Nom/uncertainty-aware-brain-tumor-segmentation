"""Score a baseline run's best.pt on the validation split (spec 0004, AC-15).

    uv run python experiments/0003-baseline/evaluate.py --run results/0003-baseline/<run_id>

A full run scores all 184 val cases of splits.csv; a --quick run scores the val cases of
splits.csv that the cache holds (a laptop cache holds only a few, both timepoints included).
Writes metrics_val.csv into the run folder: one row per case and region with Dice, HD95 in mm,
sensitivity, precision and the empty flags, with the empty mask rules of common/metrics.py,
float32 [infer] settings, threshold 0.5, no postprocessing.
Exit 0 ok, 1 status not ok or no best.pt, 2 cache guard.
"""
import argparse
import csv
import math
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from common import cache  # noqa: E402
from common.data import (  # noqa: E402
    REGIONS,
    cached_eval_transforms,
    cached_items,
    parse_case_id,
    split_cases,
)
from common.metrics import region_metrics  # noqa: E402
from common.model import build_model, predict  # noqa: E402
from common.runlog import load_config, load_run  # noqa: E402
from train import load_checkpoint, pick_device  # noqa: E402

COLUMNS = ("case_id", "patient_id", "timepoint", "region", "dice", "hd95_mm", "sensitivity",
           "precision", "gt_empty", "pred_empty")


def eval_cases(rec, cfg, cdir):
    """All val cases of splits.csv for a full run; for a quick run, those the cache holds."""
    cases = split_cases(cache.repo_path(cfg["data"]["splits_csv"]), "val")
    if rec.get("quick"):
        manifest = cache.read_manifest(cdir)
        cases = [c for c in cases if c in manifest]
    return cases


@torch.no_grad()
def score(model, cfg, device, cdir, cases):
    from monai.data import Dataset

    ds = Dataset(cached_items(cdir, cases), cached_eval_transforms(cfg))
    rows = []
    for i in range(len(ds)):
        d = ds[i]
        patient, tp = parse_case_id(d["case_id"])
        pred, gt = predict(model, d["image"], cfg, device), d["label"] > 0.5
        for ri, region in enumerate(REGIONS):
            m = region_metrics(pred[ri], gt[ri], d["pixdim"])
            rows.append({"case_id": d["case_id"], "patient_id": patient, "timepoint": tp,
                         "region": region, **{k: m[k] for k in COLUMNS[4:]}})
        print(f"{i + 1}/{len(ds)} {d['case_id']}", flush=True)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--cache-dir", default=None, help="default: the run's cache_dir")
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = ap.parse_args(argv)
    run_dir = Path(args.run)
    if not (run_dir / "run.json").is_file():
        print(f"FAIL: no run.json in {run_dir}; pass the run folder train.py printed")
        return 1
    rec = load_run(run_dir)
    best = run_dir / "checkpoints" / "best.pt"
    if rec.get("status") != "ok" or not best.is_file():
        print(f"FAIL: run status is {rec.get('status')!r}"
              + ("" if best.is_file() else ", and there is no checkpoints/best.pt"))
        return 1
    cfg = load_config(run_dir / "config.toml")
    ccfg = cache.with_cache_dir(cfg, args.cache_dir or rec["cache_dir"])
    cdir = cache.cache_dir(ccfg)
    cases = eval_cases(rec, cfg, cdir)
    errors = cache.check_cache(ccfg, cases, allowed_splits=("val",))
    info = cache.read_cache_json(cdir) or {}
    if not errors and info.get("preprocess_hash") != rec["cache_hash"]:
        errors = [f"the cache in {cdir} is not the one the run trained on"]
    if errors:
        print("FAIL: " + "; ".join(errors[:5]))
        return 2
    device = pick_device(args.device)
    model = build_model(cfg).to(device)
    model.load_state_dict(load_checkpoint(best)["model"])
    model.eval()
    rows = score(model, cfg, device, cdir, cases)
    bad = [r["case_id"] for r in rows if math.isnan(r["dice"]) or math.isnan(r["hd95_mm"])]
    out = run_dir / "metrics_val.csv"
    tmp = out.with_name(out.name + ".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, out)
    print(f"wrote {out} ({len(rows)} rows, {len(cases)} cases)")
    if bad:
        print(f"FAIL: NaN Dice or HD95 in {', '.join(sorted(set(bad))[:5])}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
