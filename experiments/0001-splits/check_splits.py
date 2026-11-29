"""Checks for the split (spec 0002; adapted from qarar-research 62caa5e).

No patient in two splits, every labelled audit case exactly once, the same seed gives the same
file, patient fractions near 70/15/15, and every stratum spread over the three splits.
The toy cases with known answers live in tests/test_splits.py.
    uv run python experiments/0001-splits/check_splits.py
    uv run python experiments/0001-splits/check_splits.py --compare <tmp>/splits.csv
--compare checks a regenerated split against the committed one: same cases, same split per case.
It never writes data/splits/splits.csv.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from make_splits import FRAC, make, read_cases  # noqa: E402

CASES = "results/0000-data-audit/cases.csv"
SPLITS = "data/splits/splits.csv"
FRAC_TOL = 0.02  # patient fraction per split, absolute
STRATUM_TOL = 0.10  # patient fraction per split inside each stratum, absolute
MIN_STRATUM = 20  # strata with fewer patients skip the per-stratum fraction check


def read_split(path):
    return (pd.read_csv(path, dtype={"patient_id": str})
            .sort_values("case_id").reset_index(drop=True))


def compare(path):
    """Regenerated split at `path` vs the committed one: identical cases and split per case."""
    new, saved = read_split(path), read_split(SPLITS)
    assert new.case_id.tolist() == saved.case_id.tolist(), \
        f"case lists differ: {len(new)} regenerated vs {len(saved)} committed"
    diff = new[new.split != saved.split]
    assert diff.empty, f"{len(diff)} cases in a different split, first: {diff.case_id.tolist()[:5]}"
    print(f"OK {path} matches {SPLITS}: {len(new)} cases, same split per case")


def check(s, n_cases):
    """All checks on a split table s; n_cases = labelled cases in the audit."""
    assert s.case_id.is_unique and len(s) == n_cases, f"{len(s)} rows, audit has {n_cases}"
    assert (s.groupby("patient_id").split.nunique() == 1).all(), "LEAKAGE: patient in two splits"
    sets = {f: set(s[s.split == f].patient_id) for f in FRAC}
    assert not (sets["train"] & sets["val"] or sets["train"] & sets["test"]
                or sets["val"] & sets["test"]), "LEAKAGE: patient sets overlap"
    n = s.patient_id.nunique()
    for f, frac in FRAC.items():
        assert abs(len(sets[f]) / n - frac) < FRAC_TOL, (f, len(sets[f]) / n)
    per = s.drop_duplicates("patient_id")
    for stratum, grp in per.groupby("stratum"):
        if len(grp) < MIN_STRATUM:  # rounding dominates a tiny stratum
            continue
        share = grp.split.value_counts(normalize=True)
        for f, frac in FRAC.items():
            assert abs(share.get(f, 0.0) - frac) < STRATUM_TOL, (stratum, f, share.to_dict())
    return {f: len(v) for f, v in sets.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--compare", help="regenerated splits CSV to compare with the committed one")
    a = ap.parse_args(argv)
    if a.compare:
        compare(a.compare)
        return
    a, b = make(CASES), make(CASES)
    assert a.equals(b), "not deterministic"
    saved = read_split(SPLITS)
    assert saved.shape == a.shape and (saved.case_id == a.case_id).all() \
        and (saved.split == a.split).all(), "data/splits/splits.csv is stale; rerun make_splits.py"
    counts = check(saved, len(read_cases(CASES)))
    print("OK", counts, "patients;", saved.split.value_counts().to_dict(), "cases")


if __name__ == "__main__":
    main()
