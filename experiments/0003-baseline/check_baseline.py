"""Check a finished baseline run (spec 0004, AC-17, AC-18). Prints PASS or FAIL with every reason.

    uv run python experiments/0003-baseline/check_baseline.py results/0003-baseline/<run_id>

--structure-only is for quick and synthetic runs. It keeps the checks on the files and the case
lists, and skips the checks that only a full run can pass: not quick, 10 val points, the sanity
floor (AC-17), the full counts (886 train, 168 selection, 184 x 3 = 552 metric rows), the match
with the memory test, and the training length rule. The best checkpoint checks (best score, tie
rule, best.pt iteration, no orphan) run in both modes.
Exit 0 PASS, 1 FAIL.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from common import cache  # noqa: E402
from common.data import REGIONS, patient_of, split_cases  # noqa: E402
from common.runlog import load_config, load_run  # noqa: E402
from train import N_VAL_POINTS, check_config, load_checkpoint, n_cache_cases  # noqa: E402

N_TRAIN, N_SELECT, N_VAL = 886, 168, 184  # our split (spec 0004, AC-8, AC-15)
SCORE_FLOOR = 0.50  # AC-17, a pipeline check, not a target


def check_best(run_dir, rec):
    """AC-11 and AC-12: the selection is exactly the strict maximum rule, best.pt holds it, and
    no orphan best.pt was found by a resume."""
    p = []
    history = rec.get("val_history") or []
    if history:
        # exact equality is right: training and the resume both take these floats from the
        # same validate() result (val_log.csv keeps repr, JSON round trips a float exactly);
        # it would break if val_history were ever rounded or held a NaN score
        top = max(v["score"] for v in history)
        first = next(v["iteration"] for v in history if v["score"] == top)
        if rec.get("best_score") != top:  # exact: both are the same float
            p.append(f"best_score {rec.get('best_score')} is not the highest val score {top}")
        if rec.get("best_iteration") != first:
            p.append(f"best_iteration {rec.get('best_iteration')} is not {first}, the first "
                     "val point with the highest score (a tie keeps the earlier)")
    best_pt = run_dir / "checkpoints" / "best.pt"
    if not best_pt.is_file():
        p.append("no checkpoints/best.pt")
    else:
        b = load_checkpoint(best_pt)
        if b["iteration"] != rec.get("best_iteration"):
            p.append(f"best.pt holds iteration {b['iteration']}, not best_iteration "
                     f"{rec.get('best_iteration')}")
        if b["score"] != rec.get("best_score"):
            p.append(f"best.pt holds score {b['score']}, not best_score {rec.get('best_score')}")
    for o in rec.get("orphans") or []:
        if o.get("kind", "orphan") == "orphan":  # an entry without a kind predates task 11a
            p.append(f"a resume found an orphan best.pt (iteration {o.get('iteration')}, kept "
                     f"as {o.get('file')})")
    return p


def check_run(run_dir, cache_dir=None, structure_only=False):
    """Every problem found, as strings (empty = PASS)."""
    run_dir = Path(run_dir)
    rec = load_run(run_dir)
    cfg = load_config(run_dir / "config.toml")
    t = cfg["train"]
    p = []
    if rec["status"] != "ok":
        p.append(f"status is {rec['status']!r}")
    if rec["iterations"] != t["iterations"]:
        p.append(f"run iterations {rec['iterations']} differ from its config {t['iterations']}")
    points = [v["iteration"] for v in rec.get("val_history") or []]
    want_points = list(range(t["val_every"], t["iterations"] + 1, t["val_every"]))
    if points != want_points:
        p.append(f"val points {points} are not {want_points}")
    if rec.get("best_iteration") not in points:
        p.append(f"best_iteration {rec.get('best_iteration')} is not a val point")
    if not (run_dir / "checkpoints" / "last.pt").is_file():
        p.append("no checkpoints/last.pt")
    p += check_best(run_dir, rec)  # also reports a missing best.pt

    # case lists against splits.csv (no leakage, AC-8)
    split_of = {}
    for s in ("train", "val", "test"):
        split_of.update(dict.fromkeys(split_cases(cache.repo_path(cfg["data"]["splits_csv"]),
                                                  s), s))
    train, select = rec["train_cases"], rec["val_cases"]
    if any(split_of.get(c) != "train" for c in train):
        p.append("a training case is not in the train split")
    if any(split_of.get(c) != "val" for c in select):
        p.append("a selection case is not in the val split")
    if {patient_of(c) for c in train} & {patient_of(c) for c in select}:
        p.append("a patient is in both train and selection")

    cdir = cache.cache_dir(cache.with_cache_dir(cfg, cache_dir or rec["cache_dir"]))
    info = cache.read_cache_json(cdir) or {}
    if info.get("preprocess_hash") != rec["cache_hash"]:
        p.append(f"the cache in {cdir} is not the one the run trained on")

    mpath = run_dir / "metrics_val.csv"
    if not mpath.is_file():
        p.append("no metrics_val.csv; run evaluate.py")
    else:
        m = pd.read_csv(mpath, dtype={"case_id": str})
        n_cases = m["case_id"].nunique()
        if len(m) != n_cases * len(REGIONS) or (not structure_only
                                                and len(m) != N_VAL * len(REGIONS)):
            p.append(f"metrics_val.csv has {len(m)} rows for {n_cases} cases"
                     + ("" if structure_only else f", not {N_VAL * len(REGIONS)}"))
        if m["dice"].isna().any() or m["hd95_mm"].isna().any():
            p.append("NaN in dice or hd95_mm")
        if any(split_of.get(c) != "val" for c in m["case_id"]):
            p.append("metrics_val.csv scores a case outside the val split")

    if structure_only:
        return p
    if rec.get("quick"):
        p.append("a quick run is a plumbing check, not the baseline")
    if len(points) != N_VAL_POINTS:
        p.append(f"{len(points)} val points, not {N_VAL_POINTS}")
    first, last = rec.get("loss_first_mean"), rec.get("loss_last_mean")
    if first is None or last is None or not last < first:
        p.append(f"loss did not fall: first 50 mean {first}, last 50 mean {last} (AC-17)")
    if not (rec.get("best_score") or -math.inf) > SCORE_FLOOR:
        p.append(f"best_score {rec.get('best_score')} is not above {SCORE_FLOOR} (AC-17)")
    if len(train) != N_TRAIN or len(select) != N_SELECT:
        p.append(f"{len(train)} train and {len(select)} selection cases, not "
                 f"{N_TRAIN} and {N_SELECT}")
    mt, tm = rec.get("memory_test"), rec.get("timing")
    if not mt or not tm or not Path(mt["path"]).is_file() or not Path(tm["path"]).is_file():
        p.append("run.json does not name a memory_test.json and a timing.json that exist")
    else:
        splits_csv = cache.repo_path(cfg["data"]["splits_csv"])
        p += check_config(cfg, json.loads(Path(mt["path"]).read_text()),
                          json.loads(Path(tm["path"]).read_text()), n_cache_cases(splits_csv))
    return p


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir")
    ap.add_argument("--cache-dir", default=None, help="default: the run's cache_dir")
    ap.add_argument("--structure-only", action="store_true")
    args = ap.parse_args(argv)
    if not (Path(args.run_dir) / "run.json").is_file():
        print(f"FAIL: no run.json in {args.run_dir}; pass the run folder train.py printed")
        return 1
    problems = check_run(args.run_dir, args.cache_dir, args.structure_only)
    if problems:
        print("FAIL: " + problems[0] + "".join(f"\n  {q}" for q in problems[1:]))
        return 1
    print(f"PASS: {args.run_dir}" + (" (structure only)" if args.structure_only else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
