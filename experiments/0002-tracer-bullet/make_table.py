"""Turn one tracer run into writing/tables/0002-tracer-bullet.tex (spec 0003, AC-9).

    uv run python experiments/0002-tracer-bullet/make_table.py results/0002-tracer-bullet/gpu-a

Reads only the run's metrics.csv, cost.csv and run.json. A plumbing check, not a result: with
fewer than MIN_PAIRED patients the bootstrap CI and the Wilcoxon p are printed as n/a.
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
from common.stats import bootstrap_ci, bootstrap_indices, paired_wilcoxon  # noqa: E402

MIN_PAIRED = 6  # below this the exact two sided Wilcoxon p cannot be small (spec 0003)
NA = "n/a (n < 6)"
MODE_LABEL = {"single": "Single pass", "tta": "TTA ($T = 8$)"}


def fmt(x, missing="--"):
    """3 decimals; `missing` for None or NaN (`--` for an undefined mean, `n/a` for a value
    that was not measured, such as GPU memory on CPU; AC-9)."""
    return missing if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"


def _bool(s):
    return s.astype(str).str.lower().eq("true")


def summarise(metrics, cost):
    """{mode: {quantity: value}} for the table."""
    out = {}
    for mode in ("single", "tta"):
        m = metrics[metrics["mode"] == mode]
        q = {}
        for r in REGIONS:
            mr = m[m["region"] == r]
            q[f"dice_{r}"] = float(mr["dice"].mean())
            defined = mr[~_bool(mr["auroc_undefined"])]
            q[f"auroc_{r}"] = float(defined["auroc"].mean()) if len(defined) else math.nan
            q[f"undef_{r}"] = int(len(mr) - len(defined))
        wt = m[m["region"] == "WT"]
        shared = wt[~_bool(wt["auroc_shared_undefined"])]
        q["auroc_shared_WT"] = float(shared["auroc_shared"].mean()) if len(shared) else math.nan
        q["undef_shared_WT"] = int(len(wt) - len(shared))
        c = cost[cost["mode"] == mode]
        q["wall_s"] = float(c["wall_s"].mean())
        peak = c["peak_alloc_mib"].astype(float)
        q["peak"] = float(np.nanmean(peak)) if peak.notna().any() else math.nan
        ge, pe = _bool(m["gt_empty"]), _bool(m["pred_empty"])
        q["one_empty"] = int((ge ^ pe).sum())
        q["both_empty"] = int((ge & pe).sum())
        out[mode] = q
    return out


def paired_wt(metrics, resamples, seed):
    """Per patient d = AUROC(tta) - AUROC(single) for WT, cases averaged per patient first;
    patients undefined in either mode dropped. Returns (n, mean d, ci or None, p or None)."""
    wt = metrics[(metrics["region"] == "WT") & ~_bool(metrics["auroc_undefined"])]
    per = wt.groupby(["patient_id", "mode"])["auroc"].mean().unstack("mode")
    per = per.dropna(subset=[c for c in ("single", "tta") if c in per.columns])
    if not {"single", "tta"} <= set(per.columns) or per.empty:
        return 0, math.nan, None, None
    d = (per["tta"] - per["single"]).to_numpy()
    n = len(d)
    if n < MIN_PAIRED:
        return n, float(d.mean()), None, None
    ci = bootstrap_ci(d, bootstrap_indices(n, resamples, seed))
    return n, float(d.mean()), ci, paired_wilcoxon(d)[1]


def render(summary, paired, n_val):
    n, mean_d, ci, p = paired
    rows = [(f"Dice {r}", f"dice_{r}") for r in REGIONS]
    lines = [
        r"\begin{table}[h]",
        r"\centering\small",
        r"\begin{tabular}{lrr}",
        r"\toprule",
        "Quantity & " + " & ".join(MODE_LABEL[m] for m in ("single", "tta")) + r" \\",
        r"\midrule",
    ]
    for label, key in rows:
        lines.append(f"{label} & " + " & ".join(fmt(summary[m][key]) for m in summary)
                     + r" \\")
    for r in REGIONS:
        cells = [f"{fmt(summary[m][f'auroc_{r}'])} ({summary[m][f'undef_{r}']} undefined)"
                 for m in summary]
        lines.append(f"Error AUROC {r} & " + " & ".join(cells) + r" \\")
    cells = [f"{fmt(summary[m]['auroc_shared_WT'])} ({summary[m]['undef_shared_WT']} undefined)"
             for m in summary]
    lines.append("Error AUROC WT, shared zone & " + " & ".join(cells) + r" \\")
    lines += [
        "Time per case (s) & " + " & ".join(fmt(summary[m]["wall_s"]) for m in summary)
        + r" \\",
        "Peak GPU memory (MiB) & " + " & ".join(fmt(summary[m]["peak"], "n/a") for m in summary)
        + r" \\",
        "Rows with one empty mask & " + " & ".join(str(summary[m]["one_empty"])
                                                    for m in summary) + r" \\",
        "Rows with both masks empty & " + " & ".join(str(summary[m]["both_empty"])
                                                      for m in summary) + r" \\",
        r"\midrule",
        r"\multicolumn{3}{l}{WT error AUROC, TTA minus single pass: mean " + fmt(mean_d)
        + f", $n = {n}$" + r"} \\",
        r"\multicolumn{3}{l}{Bootstrap 95\,\% CI: "
        + (NA if ci is None else f"{fmt(ci[0])} to {fmt(ci[1])}")
        + "; Wilcoxon $p$: " + (NA if p is None else fmt(p)) + r"} \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Tracer bullet on $n = " + str(n) + "$ of " + str(n_val)
        + r" validation patients. A plumbing check only, not a result.}",
        r"\label{tab:tracer}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir")
    ap.add_argument("--out", default=str(REPO / "writing" / "tables" / "0002-tracer-bullet.tex"))
    args = ap.parse_args(argv)
    run_dir = Path(args.run_dir)
    rec = load_run(run_dir)
    if rec.get("status") != "ok":
        print(f"FAIL: run status is {rec.get('status')!r}")
        return 1
    cfg = load_config(run_dir / "config.toml")
    metrics = pd.read_csv(run_dir / "metrics.csv", dtype={"case_id": str, "patient_id": str})
    cost = pd.read_csv(run_dir / "cost.csv", dtype={"case_id": str})
    s = cfg["stats"]
    tex = render(summarise(metrics, cost),
                 paired_wt(metrics, s["bootstrap_resamples"], s["bootstrap_seed"]),
                 rec["n_val"])
    out = Path(args.out)
    assert_writable_output(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(tex)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
