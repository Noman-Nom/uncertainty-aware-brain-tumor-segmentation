"""Turn results/0000-data-audit/cases.csv into summary.md (spec 0002; from qarar-research 62caa5e).

It also prints the HD95 penalty for one empty mask: the image diagonal in mm of the labelled
cases' grid (common/metrics.py, image_diagonal_mm). Only one grid is accepted; more than one is
reported as a problem to decide on, not averaged.
    uv run python experiments/0000-data-audit/summarize.py [results/0000-data-audit]
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.metrics import image_diagonal_mm  # noqa: E402

MODS = ["t1n", "t1c", "t2w", "t2f"]


def dist(s):
    s = s.dropna()
    q = s.quantile([0, .05, .25, .5, .75, .95, 1]).round(2).tolist()
    return f"n={len(s)} mean={s.mean():.2f} sd={s.std():.2f} min/5/25/50/75/95/max={q}"


def hd95_penalty(g):
    """(penalty mm or None, message) from the shape and spacing columns of the labelled cases."""
    grids = g[["shape", "spacing"]].dropna().drop_duplicates()
    if len(grids) != 1:
        return None, f"{len(grids)} different grids {grids.values.tolist()}: decide before setting"
    shape, spacing = grids.iloc[0]
    mm = image_diagonal_mm([int(v) for v in shape.split("x")],
                           [float(v) for v in spacing.split("x")])
    return mm, f"{mm:.2f} mm (grid {shape} at {spacing} mm)"


def summary_lines(df):
    lines = []
    w = lines.append
    for source, g in df.groupby("source"):
        w(f"\n## {source}: {len(g)} cases, {g.patient_id.nunique()} patients")
        w(f"- timepoints: {g.timepoint.value_counts().sort_index().to_dict()}")
        per_patient = g.groupby("patient_id").size().value_counts().sort_index().to_dict()
        w(f"- cases per patient: {per_patient}")
        w(f"- shapes: {g['shape'].value_counts().to_dict()}")
        w(f"- spacing: {g['spacing'].value_counts().to_dict()}")
        w(f"- orientation: {g['orient'].value_counts().to_dict()}")
        for m in MODS:
            w(f"- {m} dtype: {g[f'{m}_dtype'].value_counts().to_dict()}")
        bad = g[g.problems.fillna("") != ""]
        w(f"- cases with problems: {len(bad)}")
        for _, r in bad.head(30).iterrows():
            w(f"  - {r.case_id}: {r.problems}")
        w("- brain voxels (nonzero) median: " + "; ".join(
            f"{m}={g[f'{m}_brain_vox'].median():.0f}" for m in MODS))
        w("- brain mask Dice t1n vs others (min): " + ", ".join(
            f"{m}={g[f'brain_dice_t1n_vs_{m}'].min():.3f}" for m in MODS[1:]))
        problems = g.problems.fillna("")
        for m in MODS:
            n_neg = int(problems.str.contains(f"negative values {m}").sum())
            w(f"- {m} intensity: p99 median={g[f'{m}_p99'].median():.0f}, "
              f"p99 range=[{g[f'{m}_p99'].min():.0f}, {g[f'{m}_p99'].max():.0f}], "
              f"negative-value cases={n_neg}")
        if source == "train":
            w(f"- seg label sets: {g.seg_labels.value_counts().to_dict()}")
            for k in ["WT", "TC", "ET"]:
                w(f"- tumour volume {k} (mL): {dist(g[f'ml_{k}'])}")
            w(f"- empty ET: {int(g.ET_empty.sum())} ({g.ET_empty.mean() * 100:.1f}%), "
              f"empty TC: {int(g.TC_empty.sum())}, empty WT: {int(g.WT_empty.sum())}")
            edges = g.ml_WT.quantile([1 / 3, 2 / 3]).round(1).tolist()
            w(f"- WT volume tertile edges (mL): {edges}")
            multi = g.groupby("patient_id").size()
            w(f"- patients with more than one case: {(multi > 1).sum()} (they stay in one split)")
            w(f"- HD95 empty penalty: {hd95_penalty(g)[1]}")
    if {"train", "val"} <= set(df.source):
        tr, va = df[df.source == "train"], df[df.source == "val"]
        ov = set(tr.patient_id) & set(va.patient_id)
        w(f"\n## overlap train vs val\n- shared patient IDs: {len(ov)} {sorted(ov)[:10]}")
    return lines


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "results/0000-data-audit")
    df = pd.read_csv(out / "cases.csv",
                     dtype={"patient_id": str, "timepoint": str, "problems": str})
    lines = summary_lines(df)
    (out / "summary.md").write_text("# S0 data audit summary\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
