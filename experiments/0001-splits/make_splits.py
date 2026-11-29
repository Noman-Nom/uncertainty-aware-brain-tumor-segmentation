"""S1: fixed patient-level split of the labelled BraTS 2023 GLI cases (spec 0002).

Adapted from qarar-research 62caa5e (experiments/0001-splits/make_splits.py) with OUR fractions,
seed and column names. Reads results/0000-data-audit/cases.csv (rows with source "train").
Writes data/splits/splits.csv: IDs, split and stratum only, safe to commit.
- Fractions (patients): train 70 %, val 15 %, test 15 % (proposal, Splits).
- Seed 2026 (AI default, human may override; not the sibling's 42, so the split is independent).
- Strata: tertile of the patient's mean WT volume x "any case of the patient has an empty ET".
- All cases of one patient go to the same split (patient = first number of the case ID).
The official validation cases have no reference masks and are not split.
    uv run python experiments/0001-splits/make_splits.py
    uv run python experiments/0001-splits/check_splits.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.data import assert_writable_output  # noqa: E402

SEED = 2026
FRAC = {"train": 0.70, "val": 0.15, "test": 0.15}
COLUMNS = ["case_id", "patient_id", "timepoint", "split", "stratum"]


def read_cases(cases_csv):
    """The labelled rows of the audit table, IDs as zero padded strings."""
    d = pd.read_csv(cases_csv, dtype={"patient_id": str, "timepoint": str})
    d = d[d.source == "train"].copy()
    d["patient_id"] = d.patient_id.str.zfill(5)
    d["timepoint"] = d.timepoint.astype(int)
    return d


def make(cases_csv, seed=SEED):
    d = read_cases(cases_csv)
    g = (d.groupby("patient_id")
         .agg(ml_WT=("ml_WT", "mean"), et_empty=("ET_empty", "any")).reset_index())
    g["tertile"] = pd.qcut(g.ml_WT, 3, labels=False)
    g["stratum"] = "wt" + g.tertile.astype(str) + "_etempty" + g.et_empty.astype(int).astype(str)
    rng = np.random.default_rng(seed)
    assign = {}
    for _, grp in g.groupby("stratum", sort=True):
        patients = np.array(sorted(grp.patient_id))
        rng.shuffle(patients)
        n = len(patients)
        n_val, n_test = round(n * FRAC["val"]), round(n * FRAC["test"])
        for i, p in enumerate(patients):
            assign[p] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    d["split"] = d.patient_id.map(assign)
    d["stratum"] = d.patient_id.map(g.set_index("patient_id").stratum)
    return d[COLUMNS].sort_values("case_id").reset_index(drop=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cases", default="results/0000-data-audit/cases.csv")
    ap.add_argument("--out", default="data/splits/splits.csv")
    a = ap.parse_args(argv)
    assert_writable_output(a.out)
    s = make(a.cases)
    s.to_csv(a.out, index=False)
    print(f"seed={SEED} wrote {a.out}")
    print(s.groupby("split").agg(cases=("case_id", "size"), patients=("patient_id", "nunique")))


if __name__ == "__main__":
    main()
