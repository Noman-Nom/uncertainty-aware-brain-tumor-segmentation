"""Check one tracer run folder, or compare two runs with the same seed (spec 0003, AC-12, AC-13).

    uv run python experiments/0002-tracer-bullet/check_tracer.py <run dir>
    uv run python experiments/0002-tracer-bullet/check_tracer.py <run a> --compare <run b>

Exit 0 and PASS, or exit 1 and every reason. --structure-only skips the loss signal and the
GPU memory limit (the synthetic tests use it: 3 iterations and no GPU).
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from common.data import REGIONS, REPO, patient_of  # noqa: E402
from common.runlog import load_run  # noqa: E402
from run_tracer import COST_COLUMNS, METRIC_COLUMNS, MODES  # noqa: E402

PEAK_RESERVED_LIMIT_MIB = 3500
KEY = ["case_id", "mode", "region"]
# --compare tolerances on GPU (absolute); every other numeric column is printed, not gated
TOL = {"loss": 1e-4, "dice": 1e-3, "auroc": 1e-3, "auroc_shared": 1e-3}
# run.json keys two same seed runs must share (review 2026-11-29)
SAME_KEYS = ("config_hash", "seed", "git_commit", "n_train", "n_val", "train_cases", "val_cases")


def _bool(s):
    return s.astype(str).str.lower().map({"true": True, "false": False})


def check_run(run_dir, splits_csv, structure_only=False):
    """Every problem with one run folder, as strings (empty list = pass)."""
    run_dir = Path(run_dir)
    p = []
    try:
        rec = load_run(run_dir)
    except (OSError, ValueError) as e:
        return [f"cannot read run.json: {e}"]
    if rec.get("status") != "ok":
        return [f"status is {rec.get('status')!r}, reason {rec.get('reason')!r}"]
    n_train, n_val = rec["n_train"], rec["n_val"]

    # AC-1: cases against splits.csv
    split = pd.read_csv(splits_csv, dtype=str).set_index("case_id")["split"]
    train, val = rec["train_cases"], rec["val_cases"]
    if len(train) != n_train or len(val) != n_val:
        p.append("case counts differ from n_train / n_val")
    for c in train + val:
        if c not in split.index:
            p.append(f"{c} is not in {splits_csv}")
        elif split[c] == "test":
            p.append(f"{c} is a test split case")
    for c in train:
        if c in split.index and split[c] != "train":
            p.append(f"train case {c} is in split {split[c]}")
    for c in val:
        if c in split.index and split[c] != "val":
            p.append(f"val case {c} is in split {split[c]}")
    if {patient_of(c) for c in train} & {patient_of(c) for c in val}:
        p.append("a patient is in both the train and the val cases")

    # AC-6, AC-7: metrics.csv
    m = pd.read_csv(run_dir / "metrics.csv", dtype={"case_id": str, "patient_id": str})
    if tuple(m.columns) != METRIC_COLUMNS:
        p.append(f"metrics.csv columns are {list(m.columns)}")
        return p
    if len(m) != n_val * len(MODES) * len(REGIONS):
        p.append(f"metrics.csv has {len(m)} rows, expected {n_val * len(MODES) * len(REGIONS)}")
    if set(m["mode"]) != set(MODES) or set(m["region"]) != set(REGIONS):
        p.append(f"modes {sorted(set(m['mode']))} or regions {sorted(set(m['region']))} wrong")
    if m.duplicated(KEY).any():
        p.append("metrics.csv has duplicate (case_id, mode, region) rows")
    if set(m["case_id"]) != set(val):
        p.append("metrics.csv cases differ from the val cases")
    if m["dice"].isna().any() or m["hd95_mm"].isna().any():
        p.append("a Dice or HD95 value is NaN")
    for col, flag in (("auroc", "auroc_undefined"), ("auroc_shared", "auroc_shared_undefined")):
        bad = m[col].notna() & ~m[col].between(0, 1)
        if bad.any():
            p.append(f"{int(bad.sum())} {col} values outside [0, 1]")
        if (m[col].isna() != _bool(m[flag])).any():
            p.append(f"{flag} does not match the NaN {col} rows")
    # the shared zone is one voxel set per case, the same for both modes
    if (m.groupby("case_id")["n_neigh_shared"].nunique() > 1).any():
        p.append("n_neigh_shared differs between modes of one case")

    # AC-8: cost.csv
    c = pd.read_csv(run_dir / "cost.csv", dtype={"case_id": str})
    if tuple(c.columns) != COST_COLUMNS or len(c) != n_val * len(MODES):
        p.append(f"cost.csv has columns {list(c.columns)} and {len(c)} rows")
    elif not ((c["mode"] == "single") == (c["n_passes"] == 1)).all() or \
            set(c["n_passes"]) != {1, 8}:
        p.append("cost.csv n_passes is not 1 for single and 8 for tta")

    # AC-5: the one map, under the run folder only
    mp = run_dir / "maps" / f"{rec.get('map_case')}.npz"
    if not mp.is_file():
        p.append(f"map file {mp} is missing")
    else:
        with np.load(mp) as z:
            if set(z.files) != {"entropy_single", "entropy_tta"}:
                p.append(f"map file holds {z.files}")

    if not structure_only:
        # AC-2: learning signal and memory
        first, last = rec.get("loss_first_mean"), rec.get("loss_last_mean")
        if first is None or last is None or not last < first:
            p.append(f"no learning signal: first window mean {first}, last {last}")
        peak = rec.get("peak_reserved_train_mib")
        if str(rec.get("device", "")).startswith("cuda"):
            if peak is None or not peak < PEAK_RESERVED_LIMIT_MIB:
                p.append(f"peak reserved {peak} MiB is not below {PEAK_RESERVED_LIMIT_MIB}")
    return p


def _max_abs_diff(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    both_nan = np.isnan(a) & np.isnan(b)
    if (np.isnan(a) != np.isnan(b)).any():
        return math.inf
    d = np.abs(a - b)[~both_nan]
    return float(d.max()) if d.size else 0.0


def compare_runs(run_a, run_b):
    """(problems, {column: max abs difference}) between two runs (AC-12)."""
    run_a, run_b = Path(run_a), Path(run_b)
    p, diffs = [], {}
    ra, rb = load_run(run_a), load_run(run_b)
    for k in SAME_KEYS:
        if ra.get(k) != rb.get(k):
            p.append(f"{k} differs")
    la, lb = (pd.read_csv(r / "train_log.csv") for r in (run_a, run_b))
    if len(la) != len(lb):
        p.append("train_log.csv lengths differ")
    else:
        diffs["loss"] = _max_abs_diff(la["loss"], lb["loss"])
    ma, mb = (pd.read_csv(r / "metrics.csv", dtype={"case_id": str, "patient_id": str})
              for r in (run_a, run_b))
    j = ma.merge(mb, on=KEY, how="outer", suffixes=("_a", "_b"), indicator=True)
    if (j["_merge"] != "both").any():
        p.append("metrics.csv rows do not match on (case_id, mode, region)")
        return p, diffs
    for col in METRIC_COLUMNS:
        if col in KEY:
            continue
        a, b = j[f"{col}_a"], j[f"{col}_b"]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b) \
                and not pd.api.types.is_bool_dtype(a):
            diffs[col] = _max_abs_diff(a, b)
        elif not (a.astype(str) == b.astype(str)).all():
            p.append(f"column {col} differs")
    for col, tol in TOL.items():
        if col in diffs and not diffs[col] <= tol:
            p.append(f"{col} differs by {diffs[col]:.3g}, above {tol:g}")
    return p, diffs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir")
    ap.add_argument("--compare", default=None)
    ap.add_argument("--splits", default=str(REPO / "data" / "splits" / "splits.csv"))
    ap.add_argument("--structure-only", action="store_true")
    args = ap.parse_args(argv)
    problems = check_run(args.run_dir, args.splits, args.structure_only)
    if args.compare:
        problems += [f"{args.compare}: {x}"
                     for x in check_run(args.compare, args.splits, args.structure_only)]
        cp, diffs = compare_runs(args.run_dir, args.compare)
        problems += cp
        for col, d in diffs.items():
            gate = f" (limit {TOL[col]:g})" if col in TOL else " (reported only)"
            print(f"max abs difference {col}: {d:.3g}{gate}")
        if diffs and all(d == 0 for d in diffs.values()):
            print("the two runs are exactly equal")
    if problems:
        print("FAIL:\n  " + "\n  ".join(problems))
        return 1
    print(f"PASS: {args.run_dir}" + (f" and {args.compare}" if args.compare else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
