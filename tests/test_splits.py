"""Spec 0002, AC-7: the patient-level split and its leakage checks, with no real data."""
import importlib.util
import sys

import numpy as np
import pandas as pd
import pytest
from conftest import REPO

SPLITS = REPO / "data" / "splits" / "splits.csv"
CASES = REPO / "results" / "0000-data-audit" / "cases.csv"


def load(name):
    folder = REPO / "experiments" / "0001-splits"
    sys.path.insert(0, str(folder))
    spec = importlib.util.spec_from_file_location(name, folder / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


make_splits = load("make_splits")
check_splits = load("check_splits")


def toy_cases(path, n_patients=60, two_timepoints_every=3):
    """Audit-format cases.csv: n patients, every third with timepoints 000 and 001."""
    rows = []
    for i in range(n_patients):
        for t in range(2 if i % two_timepoints_every == 0 else 1):
            rows.append({"source": "train", "case_id": f"BraTS-GLI-{i:05d}-{t:03d}",
                         "patient_id": f"{i:05d}", "timepoint": f"{t:03d}",
                         "ml_WT": float(i * 3 + t + 1), "ET_empty": i % 5 == 0})
    rows.append({"source": "val", "case_id": "BraTS-GLI-99999-000", "patient_id": "99999",
                 "timepoint": "000", "ml_WT": np.nan, "ET_empty": np.nan})
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


# covers: AC-7. Toy case with a known answer: 60 patients, 80 labelled cases.
def test_toy_split_keeps_patients_together_and_is_deterministic(tmp_path):
    cases = toy_cases(tmp_path / "cases.csv")
    a, b = make_splits.make(cases), make_splits.make(cases)
    assert a.equals(b)
    assert list(a.columns) == ["case_id", "patient_id", "timepoint", "split", "stratum"]
    assert len(a) == 80 and "BraTS-GLI-99999-000" not in set(a.case_id)
    assert (a.groupby("patient_id").split.nunique() == 1).all()
    assert a.patient_id.str.len().eq(5).all()
    counts = check_splits.check(a, 80)
    assert sum(counts.values()) == 60


# covers: AC-7. 300 patients, so every stratum has at least 20 and the per-stratum check runs.
def test_per_stratum_check_runs_and_catches_a_skewed_stratum(tmp_path):
    s = make_splits.make(toy_cases(tmp_path / "cases.csv", n_patients=300))
    sizes = s.drop_duplicates("patient_id").stratum.value_counts()
    assert (sizes >= check_splits.MIN_STRATUM).all(), sizes.to_dict()
    check_splits.check(s, len(s))
    # move test patients of one stratum to train and the same number of train patients of
    # other strata to test: totals stay 70/15/15, but that stratum has no test patient left
    stratum = sizes.index[0]
    per = s.drop_duplicates("patient_id").set_index("patient_id")
    moved = per[(per.stratum == stratum) & (per.split == "test")].index
    back = per[(per.stratum != stratum) & (per.split == "train")].index[:len(moved)]
    s.loc[s.patient_id.isin(moved), "split"] = "train"
    s.loc[s.patient_id.isin(back), "split"] = "test"
    with pytest.raises(AssertionError, match=stratum):
        check_splits.check(s, len(s))


def test_another_seed_gives_another_split(tmp_path):
    cases = toy_cases(tmp_path / "cases.csv")
    assert not make_splits.make(cases).split.equals(make_splits.make(cases, seed=1).split)


# covers: AC-7. A patient whose two timepoints land in two splits is caught as leakage.
def test_check_catches_leakage(tmp_path):
    s = make_splits.make(toy_cases(tmp_path / "cases.csv"))
    i = s.index[s.case_id == "BraTS-GLI-00000-001"][0]
    s.loc[i, "split"] = "test" if s.loc[i, "split"] != "test" else "train"
    with pytest.raises(AssertionError, match="LEAKAGE"):
        check_splits.check(s, 80)


def test_check_catches_a_missing_case(tmp_path):
    s = make_splits.make(toy_cases(tmp_path / "cases.csv"))
    with pytest.raises(AssertionError, match="79 rows, audit has 80"):
        check_splits.check(s.iloc[1:], 80)


def test_make_splits_refuses_to_write_into_the_data_folder(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setenv("BRATS_DATA_DIR", str(data))
    with pytest.raises(ValueError, match="read-only data folder"):
        make_splits.main(["--cases", str(toy_cases(tmp_path / "c.csv")),
                          "--out", str(data / "splits.csv")])
    assert list(data.iterdir()) == []


def toy_split():
    return pd.DataFrame({"case_id": [f"BraTS-GLI-0000{i}-000" for i in range(4)],
                         "patient_id": [f"0000{i}" for i in range(4)],
                         "split": ["train", "train", "val", "test"]})


@pytest.fixture
def committed(tmp_path, monkeypatch):
    path = tmp_path / "committed.csv"
    toy_split().to_csv(path, index=False)
    monkeypatch.setattr(check_splits, "SPLITS", str(path))
    return path


def test_compare_accepts_another_row_order(committed, tmp_path, capsys):
    new = tmp_path / "new.csv"
    toy_split().iloc[::-1].to_csv(new, index=False)
    check_splits.main(["--compare", str(new)])
    assert "4 cases, same split per case" in capsys.readouterr().out


def test_compare_rejects_a_case_in_another_split(committed, tmp_path):
    new = tmp_path / "new.csv"
    s = toy_split()
    s.loc[3, "split"] = "val"
    s.to_csv(new, index=False)
    with pytest.raises(AssertionError, match=r"1 cases in a different split"):
        check_splits.compare(new)
    assert check_splits.read_split(committed).split.tolist()[3] == "test"


def test_read_split_keeps_leading_zeros(committed):
    assert check_splits.read_split(committed).patient_id.tolist() == [
        "00000", "00001", "00002", "00003"]


# covers: AC-7 on the real committed split (runs once the human has made it)
@pytest.mark.skipif(not SPLITS.is_file(), reason="data/splits/splits.csv not made yet")
def test_committed_split_has_no_leakage():
    s = check_splits.read_split(SPLITS)
    assert (s.groupby("patient_id").split.nunique() == 1).all(), "a patient is in two splits"
    if CASES.is_file():
        check_splits.check(s, len(make_splits.read_cases(CASES)))
