"""Spec 0002, AC-1: the audit's fast gate and the HD95 penalty from the audit table."""
import importlib.util
import sys

import pandas as pd
import pytest
from common.metrics import image_diagonal_mm
from conftest import REPO

FOLDER = REPO / "experiments" / "0000-data-audit"


def load(name):
    sys.path.insert(0, str(FOLDER))
    spec = importlib.util.spec_from_file_location(name, FOLDER / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


check_audit, summarize = load("check_audit"), load("summarize")
# the module check_audit imported, so multiprocessing can pickle audit_case by name
audit = importlib.import_module("audit")


# covers: AC-1 (reader round trip, orientation, toy case with 10 NCR, 20 ED, 30 ET voxels)
def test_check_audit_toy_gate(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["check_audit.py"])
    check_audit.main()
    assert capsys.readouterr().out.strip() == "OK"


def test_audit_flags_a_folder_that_is_not_a_case_id(tmp_path):
    d = tmp_path / "BraTS-GLI-0001-000"
    d.mkdir()
    r = audit.audit_case(("train", str(d)))
    assert r["patient_id"] is None and "not a BraTS 2023 GLI case ID" in r["problems"]


def test_audit_reads_a_nibabel_written_case(tmp_path, synthetic_cases):
    data, _, train, _ = synthetic_cases
    r = audit.audit_case(("train", str(data / train[0])))
    assert r["problems"] == "" and r["shape"] == "40x40x40" and r["seg_labels"] == "0,1,2,3"


def test_hd95_penalty_from_one_grid():
    g = pd.DataFrame({"shape": ["3x4x12"] * 2, "spacing": ["1x1x1"] * 2})
    mm, msg = summarize.hd95_penalty(g)
    assert mm == pytest.approx(image_diagonal_mm((3, 4, 12), (1, 1, 1))) == pytest.approx(13.0)
    assert msg.startswith("13.00 mm")


def test_hd95_penalty_refuses_two_grids():
    g = pd.DataFrame({"shape": ["3x4x12", "3x4x13"], "spacing": ["1x1x1"] * 2})
    mm, msg = summarize.hd95_penalty(g)
    assert mm is None and "2 different grids" in msg


def test_audit_main_refuses_output_inside_the_data_folder(tmp_path, monkeypatch):
    data = tmp_path / "raw"
    data.mkdir()
    monkeypatch.setattr(sys, "argv", ["audit.py", "--train", str(data), "--out",
                                      str(data / "audit")])
    with pytest.raises(ValueError, match="read-only data folder"):
        audit.main()
    assert list(data.iterdir()) == []


# covers: AC-1 end to end: audit main -> cases.csv -> summarize main, on synthetic cases, and
# the column contract the split script reads.
def test_audit_then_summarize_end_to_end(tmp_path, monkeypatch, synthetic_cases):
    data, _, _, _ = synthetic_cases
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["audit.py", "--train", str(data), "--out", str(out),
                                      "--workers", "1"])
    audit.main()
    cases = pd.read_csv(out / "cases.csv", dtype={"patient_id": str, "timepoint": str})
    assert len(cases) == 4
    assert {"source", "case_id", "patient_id", "timepoint", "ml_WT", "ET_empty"} <= set(cases)
    monkeypatch.setattr(sys, "argv", ["summarize.py", str(out)])
    summarize.main()
    text = (out / "summary.md").read_text()
    assert "## train: 4 cases, 4 patients" in text
    assert "HD95 empty penalty: " in text and "(grid 40x40x40 at 1x1x1 mm)" in text


def test_audit_logs_nan_and_keeps_stats_finite(tmp_path, synthetic_cases):
    """Review 2026-11-29: a NaN voxel is logged as a problem and left out of the statistics."""
    import nibabel as nib
    import numpy as np
    from common.data import SUFFIX
    data, _, train, _ = synthetic_cases
    f = data / train[0] / f"{train[0]}-{SUFFIX['T1n']}.nii.gz"
    img = np.asarray(nib.load(f).dataobj, dtype=np.float32)
    img[20, 20, 20] = np.nan
    nib.save(nib.Nifti1Image(img, np.eye(4)), f)
    r = audit.audit_case(("train", str(data / train[0])))
    assert "nan/inf t1n" in r["problems"]
    assert all(np.isfinite(r[f"t1n_{s}"]) for s in ("min", "max", "mean", "std", "p99"))
