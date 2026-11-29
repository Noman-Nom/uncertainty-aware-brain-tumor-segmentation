"""The tracer bullet end to end on synthetic cases, CPU only (spec 0003, AC-1, AC-3, AC-6 to
AC-9, AC-11 to AC-13). Two runs with the same seed must give equal metrics and losses."""
import importlib
import json
import sys

import pandas as pd
import pytest
from common.runlog import dump_config, load_config
from conftest import REPO, write_case, write_splits

FOLDER = REPO / "experiments" / "0002-tracer-bullet"
sys.path.insert(0, str(FOLDER))
run_tracer = importlib.import_module("run_tracer")
check_tracer = importlib.import_module("check_tracer")
make_table = importlib.import_module("make_table")

TRAIN = [f"BraTS-GLI-0000{i}-000" for i in (1, 2, 3)]
VAL = ["BraTS-GLI-00005-000", "BraTS-GLI-00006-000"]
TEST_CASE = "BraTS-GLI-00009-000"


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """5 synthetic cases (plus one test case on disk), a splits.csv, a tiny test config, and
    two runs with the same seed."""
    tmp = tmp_path_factory.mktemp("tracer")
    data = tmp / "data"
    for i, c in enumerate(TRAIN + VAL + [TEST_CASE]):
        write_case(data, c, seed=i)
    splits = tmp / "splits.csv"
    write_splits(splits, [(c, "train", 0) for c in TRAIN] + [(c, "val", 0) for c in VAL]
                 + [(TEST_CASE, "test", 0)])
    cfg = load_config(FOLDER / "config.toml")
    cfg["train"].update(iterations=3, patch=[16, 16, 16], amp=False)
    cfg["infer"]["roi"] = [16, 16, 16]
    cfg["model"].update(channels=[4, 8], strides=[2])
    config = tmp / "config.toml"
    dump_config(cfg, config)
    out = tmp / "results"

    def run(name, *extra):
        return run_tracer.main(["--run-name", name, "--config", str(config), "--data-dir",
                                str(data), "--splits", str(splits), "--out", str(out),
                                "--device", "cpu", *extra])

    assert run("a") == 0
    assert run("b") == 0
    return {"tmp": tmp, "data": data, "splits": splits, "out": out, "run": run}


def test_run_writes_every_output(world):
    d = world["out"] / "a"
    rec = json.loads((d / "run.json").read_text())
    assert rec["status"] == "ok" and rec["reason"] is None
    assert rec["train_cases"] == TRAIN and rec["val_cases"] == VAL  # AC-1
    assert rec["map_case"] == VAL[0] and rec["device"] == "cpu" and rec["gpu"] is None
    assert rec["determinism"]["deterministic_algorithms"] is True
    assert isinstance(rec["determinism_warnings"], list)
    for f in ("config.toml", "train_log.csv", "last.pt", "metrics.csv", "cost.csv",
              f"maps/{VAL[0]}.npz"):
        assert (d / f).is_file(), f
    m = pd.read_csv(d / "metrics.csv", dtype={"case_id": str, "patient_id": str})
    assert tuple(m.columns) == run_tracer.METRIC_COLUMNS
    assert len(m) == 2 * 2 * 3  # AC-6
    assert set(m["mode"]) == {"single", "tta"} and set(m["region"]) == {"WT", "TC", "ET"}
    assert not m["dice"].isna().any() and not m["hd95_mm"].isna().any()
    assert TEST_CASE not in set(m["case_id"])
    c = pd.read_csv(d / "cost.csv")
    assert sorted(c["n_passes"]) == [1, 1, 8, 8]  # AC-8


def test_same_seed_gives_equal_metrics_and_losses(world):
    """AC-12, CPU: exactly equal."""
    a, b = world["out"] / "a", world["out"] / "b"
    assert (a / "metrics.csv").read_text() == (b / "metrics.csv").read_text()
    la, lb = (pd.read_csv(r / "train_log.csv") for r in (a, b))
    assert la["loss"].tolist() == lb["loss"].tolist()


def test_check_tracer_passes_and_compares(world, capsys):
    a, b, s = str(world["out"] / "a"), str(world["out"] / "b"), str(world["splits"])
    assert check_tracer.main([a, "--structure-only", "--splits", s]) == 0
    assert check_tracer.main([a, "--compare", b, "--structure-only", "--splits", s]) == 0
    assert "exactly equal" in capsys.readouterr().out


def test_check_tracer_fails_on_a_test_case_or_a_missing_map(world, tmp_path):
    import shutil
    bad = tmp_path / "bad"
    shutil.copytree(world["out"] / "a", bad)
    rec = json.loads((bad / "run.json").read_text())
    rec["val_cases"] = [VAL[0], TEST_CASE]
    (bad / "run.json").write_text(json.dumps(rec))
    problems = check_tracer.check_run(bad, world["splits"], structure_only=True)
    assert any("test split case" in p for p in problems)
    rec["val_cases"] = VAL
    (bad / "run.json").write_text(json.dumps(rec))
    (bad / "maps" / f"{VAL[0]}.npz").unlink()
    assert any("map file" in p for p in check_tracer.check_run(bad, world["splits"], True))


def test_compare_fails_on_a_changed_dice(world, tmp_path):
    import shutil
    bad = tmp_path / "bad"
    shutil.copytree(world["out"] / "b", bad)
    m = pd.read_csv(bad / "metrics.csv", dtype={"case_id": str, "patient_id": str})
    m.loc[0, "dice"] += 0.01
    m.to_csv(bad / "metrics.csv", index=False)
    problems, diffs = check_tracer.compare_runs(world["out"] / "a", bad)
    assert diffs["dice"] == pytest.approx(0.01) and any("dice" in p for p in problems)


def test_make_table_writes_a_plumbing_table(world, tmp_path):
    out = tmp_path / "t.tex"
    assert make_table.main([str(world["out"] / "a"), "--out", str(out)]) == 0
    tex = out.read_text()
    assert r"\label{tab:tracer}" in tex and r"\toprule" in tex
    assert "A plumbing check only, not a result." in tex
    assert "n/a (n < 6)" in tex and "of 2 validation patients" in tex
    assert "_" not in tex.replace(r"\_", "")


def test_existing_run_folder_is_refused(world):
    before = (world["out"] / "a" / "run.json").read_text()
    assert world["run"]("a") == 1
    assert (world["out"] / "a" / "run.json").read_text() == before


def test_nan_loss_fails_the_run(world, monkeypatch):
    import common.training as training
    monkeypatch.setattr(training, "make_loss",
                        lambda: (lambda logits, y: logits.sum() * float("nan")))
    assert world["run"]("nan") == 1
    rec = json.loads((world["out"] / "nan" / "run.json").read_text())
    assert rec["status"] == "failed" and rec["reason"].startswith("NonFiniteLoss")


def test_writing_into_the_data_folder_is_refused(world):
    with pytest.raises(ValueError, match="read-only data folder"):
        run_tracer.main(["--run-name", "x", "--config", str(FOLDER / "config.toml"),
                         "--data-dir", str(world["data"]), "--splits", str(world["splits"]),
                         "--out", str(world["data"] / "out"), "--device", "cpu"])


def test_make_table_paired_line_with_enough_patients():
    """With 6 patients the CI and p are computed (the code path the real thesis uses)."""
    rows = []
    for i in range(6):
        for mode, a in (("single", 0.6 + 0.01 * i), ("tta", 0.7 + 0.01 * i)):
            rows.append({"patient_id": f"{i:05d}", "mode": mode, "region": "WT",
                         "auroc": a, "auroc_undefined": False})
    n, mean_d, ci, p = make_table.paired_wt(pd.DataFrame(rows), 200, 2026)
    assert n == 6 and mean_d == pytest.approx(0.1)
    assert ci[0] == pytest.approx(0.1) and ci[1] == pytest.approx(0.1) and 0 < p < 1


# ---- gaps filled by /test (2026-11-29); each test names the AC it covers ----

def _copy_run(world, tmp_path, name="a"):
    import shutil
    d = tmp_path / f"copy-{name}"
    shutil.copytree(world["out"] / name, d)
    return d


def _edit_run_json(d, **fields):
    rec = json.loads((d / "run.json").read_text())
    rec.update(fields)
    (d / "run.json").write_text(json.dumps(rec))


def test_keyboard_interrupt_marks_the_run_interrupted(world, monkeypatch):
    """covers: AC-11"""
    def stop(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(run_tracer, "pipeline", stop)
    assert world["run"]("ctrl-c") == 130
    rec = json.loads((world["out"] / "ctrl-c" / "run.json").read_text())
    assert rec["status"] == "interrupted" and rec["reason"] == "KeyboardInterrupt"
    assert rec["wall_time_s"] is not None


def test_any_other_error_fails_the_run_with_its_reason(world, monkeypatch):
    """covers: AC-11"""
    def boom(*a, **k):
        raise RuntimeError("boom\nsecond line")

    monkeypatch.setattr(run_tracer, "pipeline", boom)
    assert world["run"]("boom") == 1
    rec = json.loads((world["out"] / "boom" / "run.json").read_text())
    assert rec["status"] == "failed" and rec["reason"] == "RuntimeError: boom"


def test_missing_data_folder_setting_exits_before_writing(world, monkeypatch, tmp_path):
    """covers: AC-11"""
    monkeypatch.setattr(run_tracer, "brats_data_dir", lambda: None)
    out = tmp_path / "res"
    code = run_tracer.main(["--run-name", "x", "--splits", str(world["splits"]),
                            "--out", str(out), "--device", "cpu"])
    assert code == 1 and not out.exists()


def test_missing_input_file_exits_before_writing(world, tmp_path):
    """covers: AC-11"""
    import shutil
    data = tmp_path / "data"
    shutil.copytree(world["data"], data)
    (data / VAL[0] / f"{VAL[0]}-t2f.nii.gz").unlink()
    out = tmp_path / "res"
    code = run_tracer.main(["--run-name", "x", "--data-dir", str(data), "--splits",
                            str(world["splits"]), "--out", str(out), "--device", "cpu"])
    assert code == 1 and not out.exists()


def test_check_fails_a_run_that_is_not_ok(world, tmp_path):
    """covers: AC-13"""
    d = _copy_run(world, tmp_path)
    _edit_run_json(d, status="failed", reason="NonFiniteLoss: x")
    assert check_tracer.check_run(d, world["splits"]) == [
        "status is 'failed', reason 'NonFiniteLoss: x'"]
    assert check_tracer.main([str(d), "--splits", str(world["splits"])]) == 1


def test_full_check_needs_a_learning_signal(world, tmp_path):
    """covers: AC-2, AC-13 (skipped by --structure-only)"""
    d = _copy_run(world, tmp_path)
    _edit_run_json(d, loss_first_mean=1.0, loss_last_mean=1.0)
    problems = check_tracer.check_run(d, world["splits"])
    assert any("no learning signal" in p for p in problems)
    assert check_tracer.check_run(d, world["splits"], structure_only=True) == []


def test_full_check_applies_the_memory_limit_on_cuda_only(world, tmp_path):
    """covers: AC-2, AC-13"""
    d = _copy_run(world, tmp_path)
    _edit_run_json(d, loss_first_mean=2.0, loss_last_mean=1.0, device="cuda",
                   peak_reserved_train_mib=3600.0)
    assert any("peak reserved" in p for p in check_tracer.check_run(d, world["splits"]))
    _edit_run_json(d, peak_reserved_train_mib=54.0)
    assert check_tracer.check_run(d, world["splits"]) == []
    _edit_run_json(d, device="cpu", peak_reserved_train_mib=None)
    assert check_tracer.check_run(d, world["splits"]) == []


def test_compare_treats_nan_as_equal_to_nan_only():
    """covers: AC-12"""
    nan = float("nan")
    assert check_tracer._max_abs_diff([nan, 1.0], [nan, 1.0]) == 0.0
    assert check_tracer._max_abs_diff([nan, 1.0], [0.5, 1.0]) == float("inf")
    assert check_tracer._max_abs_diff([0.2, 0.5], [0.2, 0.25]) == pytest.approx(0.25)


def test_compare_fails_on_a_different_config(world, tmp_path):
    """covers: AC-12"""
    d = _copy_run(world, tmp_path, "b")
    _edit_run_json(d, config_hash="0" * 64)
    problems, _ = check_tracer.compare_runs(world["out"] / "a", d)
    assert "config_hash differs" in problems


def test_make_table_refuses_a_run_that_is_not_ok(world, tmp_path):
    """covers: AC-9"""
    d = _copy_run(world, tmp_path)
    _edit_run_json(d, status="failed")
    out = tmp_path / "t.tex"
    assert make_table.main([str(d), "--out", str(out)]) == 1 and not out.exists()


def test_table_counts_the_two_empty_rules_apart_and_dashes_undefined_means():
    """covers: AC-9"""
    rows = []
    for mode in ("single", "tta"):
        for region, ge, pe in (("WT", False, False), ("TC", True, False), ("ET", True, True)):
            rows.append({"case_id": "c", "patient_id": "p", "mode": mode, "region": region,
                         "dice": 0.5, "gt_empty": ge, "pred_empty": pe,
                         "auroc": float("nan"), "auroc_undefined": True,
                         "auroc_shared": float("nan"), "auroc_shared_undefined": True})
    cost = pd.DataFrame([{"mode": m, "wall_s": 1.0, "peak_alloc_mib": float("nan")}
                         for m in ("single", "tta")])
    s = make_table.summarise(pd.DataFrame(rows), cost)
    assert s["single"]["one_empty"] == 1 and s["single"]["both_empty"] == 1
    assert s["tta"]["undef_WT"] == 1
    paired = make_table.paired_wt(pd.DataFrame(rows), 100, 0)
    tex = make_table.render(s, paired, 1)
    assert "-- (1 undefined)" in tex  # every AUROC undefined: a dash, not NaN
    assert "Peak GPU memory (MiB) & n/a & n/a" in tex  # CPU: not measured, AC-9 says n/a
    assert "Error AUROC WT, shared zone & -- (1 undefined)" in tex
    assert "$n = 0$" in tex and "nan" not in tex.lower()


def test_cpu_timing_reports_no_memory():
    """covers: AC-8"""
    import math

    import torch
    out, sec, peak = run_tracer.timed(lambda: 42, torch.device("cpu"))
    assert out == 42 and sec >= 0 and math.isnan(peak)


# ---- review fixes (docs/reviews/2026-11-29-feat-tracer-bullet.md) ----

def test_shared_zone_is_one_voxel_set_for_both_modes(world):
    """covers: AC-7 (review minor 1)"""
    m = pd.read_csv(world["out"] / "a" / "metrics.csv", dtype={"case_id": str})
    per_case = m.groupby("case_id")["n_neigh_shared"].nunique()
    assert (per_case == 1).all()
    # the shared zone contains each mode's own zone
    assert (m["n_neigh_shared"] >= m["n_neigh"]).all()
    assert m["auroc_shared"].between(0, 1).all() or m["auroc_shared_undefined"].any()


def test_check_flags_a_shared_zone_that_differs_between_modes(world, tmp_path):
    """covers: AC-13 (review minor 1)"""
    d = _copy_run(world, tmp_path)
    m = pd.read_csv(d / "metrics.csv", dtype={"case_id": str, "patient_id": str})
    m.loc[0, "n_neigh_shared"] += 1
    m.to_csv(d / "metrics.csv", index=False)
    problems = check_tracer.check_run(d, world["splits"], structure_only=True)
    assert "n_neigh_shared differs between modes of one case" in problems


def test_a_setup_error_still_leaves_a_failed_run_json(world, monkeypatch):
    """covers: AC-11 (review minor 3)"""
    def broken():
        raise OSError("git is gone")

    monkeypatch.setattr(run_tracer, "git_info", broken)
    assert world["run"]("setup-error") == 1
    rec = json.loads((world["out"] / "setup-error" / "run.json").read_text())
    assert rec["status"] == "failed" and rec["reason"] == "OSError: git is gone"
    assert rec["determinism"] is not None


@pytest.mark.parametrize("key, value", [("git_commit", "deadbeef"), ("seed", 1),
                                        ("val_cases", list(reversed(VAL)))])
def test_compare_fails_when_the_runs_differ_in_provenance(world, tmp_path, key, value):
    """covers: AC-12 (review minor 4)"""
    d = _copy_run(world, tmp_path, "b")
    _edit_run_json(d, **{key: value})
    problems, _ = check_tracer.compare_runs(world["out"] / "a", d)
    assert f"{key} differs" in problems
