"""Turn a baseline run's metrics_val.csv into writing/tables/0003-baseline-val.tex (spec 0004,
AC-16).

    uv run python experiments/0003-baseline/make_table.py --run results/0003-baseline/<run_id>

A patient's two timepoints are averaged first (the Step 1 S9 rule), then each region is reported
over the patients: Dice mean, median and a 95 % patient bootstrap CI; HD95 mean and median over
all patients (penalties included) and the HD95 median where both masks are non empty;
sensitivity and precision means with NaN left out and the number of patients each uses; and the
empty mask counts at case level. Validation only, never a test result.
Exit 0 ok, 1 no metrics_val.csv.
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.data import REGIONS, REPO, assert_writable_output  # noqa: E402
from common.runlog import load_config, load_run  # noqa: E402
from common.stats import bootstrap_ci, bootstrap_indices  # noqa: E402

DEFAULT_OUT = REPO / "writing" / "tables" / "0003-baseline-val.tex"


def _bool(s):
    return s.astype(str).str.lower().eq("true")


def per_patient(metrics, columns):
    """Mean of each column over a patient's cases (NaN left out; all NaN stays NaN)."""
    return metrics.groupby("patient_id")[list(columns)].mean()


def summarise(metrics, resamples, seed):
    """{region: {quantity: value}}. One bootstrap index matrix for every region (paired)."""
    m = metrics.copy()
    m["patient_id"] = m["patient_id"].astype(str)
    patients = sorted(m["patient_id"].unique())
    idx = bootstrap_indices(len(patients), resamples, seed)
    out = {}
    for region in REGIONS:
        mr = m[m["region"] == region]
        pp = per_patient(mr, ("dice", "hd95_mm", "sensitivity", "precision")).reindex(patients)
        ge, pe = _bool(mr["gt_empty"]), _bool(mr["pred_empty"])
        both = mr[~ge & ~pe]
        hd_both = per_patient(both, ("hd95_mm",))["hd95_mm"] if len(both) else pd.Series([])
        lo, hi = bootstrap_ci(pp["dice"].to_numpy(), idx)
        out[region] = {
            "dice_mean": float(pp["dice"].mean()), "dice_median": float(pp["dice"].median()),
            "dice_ci": (lo, hi),
            "hd95_mean": float(pp["hd95_mm"].mean()),
            "hd95_median": float(pp["hd95_mm"].median()),
            "hd95_median_both": float(hd_both.median()) if len(hd_both) else math.nan,
            "n_hd95_both": int(len(hd_both)),
            "sens_mean": float(np.nanmean(pp["sensitivity"])) if pp["sensitivity"].notna().any()
            else math.nan, "n_sens": int(pp["sensitivity"].notna().sum()),
            "prec_mean": float(np.nanmean(pp["precision"])) if pp["precision"].notna().any()
            else math.nan, "n_prec": int(pp["precision"].notna().sum()),
            "both_empty": int((ge & pe).sum()), "one_empty": int((ge ^ pe).sum()),
        }
    return out, len(patients), int(m["case_id"].nunique())


def fmt(x, nd=3):
    return "--" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def render(summary, n_patients, n_cases, seed, best_iteration, quick):
    s = summary
    cols = " & ".join(REGIONS)

    def line(label, cells):
        return f"{label} & " + " & ".join(cells) + r" \\"

    lines = [
        r"\begin{table}[h]",
        r"\centering\small",
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        f"Quantity & {cols}" + r" \\",
        r"\midrule",
        line("Dice, mean", [fmt(s[r]["dice_mean"]) for r in REGIONS]),
        line("Dice, median", [fmt(s[r]["dice_median"]) for r in REGIONS]),
        line(r"Dice, 95\,\% bootstrap CI",
             [f"{fmt(s[r]['dice_ci'][0])} to {fmt(s[r]['dice_ci'][1])}" for r in REGIONS]),
        line("HD95 (mm), mean", [fmt(s[r]["hd95_mean"], 2) for r in REGIONS]),
        line("HD95 (mm), median", [fmt(s[r]["hd95_median"], 2) for r in REGIONS]),
        line("HD95 (mm), median, both masks non empty",
             [f"{fmt(s[r]['hd95_median_both'], 2)} ($n = {s[r]['n_hd95_both']}$)"
              for r in REGIONS]),
        line("Sensitivity, mean", [f"{fmt(s[r]['sens_mean'])} ($n = {s[r]['n_sens']}$)"
                                   for r in REGIONS]),
        line("Precision, mean", [f"{fmt(s[r]['prec_mean'])} ($n = {s[r]['n_prec']}$)"
                                 for r in REGIONS]),
        line(f"Cases with both masks empty (of {n_cases})",
             [str(s[r]["both_empty"]) for r in REGIONS]),
        line(f"Cases with one mask empty (of {n_cases})",
             [str(s[r]["one_empty"]) for r in REGIONS]),
        r"\bottomrule",
        r"\end{tabular}",
        (r"\caption{Baseline, validation split (development), $n = " + str(n_patients)
         + "$ patients, seed " + str(seed) + ", checkpoint at iteration " + str(best_iteration)
         + ". Not a test result." + (" Quick run: a plumbing check only." if quick else "")
         + "}"),
        r"\label{tab:baseline-val}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args(argv)
    run_dir = Path(args.run)
    path = run_dir / "metrics_val.csv"
    if not path.is_file():
        print(f"FAIL: no {path}; run evaluate.py first")
        return 1
    rec = load_run(run_dir)
    st = load_config(run_dir / "config.toml")["stats"]
    metrics = pd.read_csv(path, dtype={"case_id": str, "patient_id": str})
    summary, n_patients, n_cases = summarise(metrics, st["bootstrap_resamples"],
                                             st["bootstrap_seed"])
    tex = render(summary, n_patients, n_cases, rec["seed"], rec["best_iteration"],
                 bool(rec.get("quick")))
    out = Path(args.out)
    assert_writable_output(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(tex)
    print(f"wrote {out} ({n_patients} patients, {n_cases} cases)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
