"""train.py, evaluate.py, make_table.py and check_baseline.py of the baseline (spec 0004,
milestone 2: AC-8 to AC-19). All on CPU on a tiny synthetic cache; no real data, no GPU.

Quick runs use the hidden --quick-iterations 50 (val and checkpoint every 25, warm up 1), so the
scheduler is the LambdaLR of a real run but the suite stays fast.
"""
import csv
import importlib
import importlib.util
import json
import math
import os
import shutil
import socket
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from common.runlog import dump_config, load_config, load_run
from common.training import Trainer
from conftest import REPO, write_case, write_splits

FOLDER = REPO / "experiments" / "0003-baseline"
sys.path.insert(0, str(FOLDER))


def _load(name):
    """By file path under a unique name: the tracer has a make_table.py too."""
    spec = importlib.util.spec_from_file_location(f"baseline_{name}", FOLDER / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


train = importlib.import_module("train")  # check_baseline and evaluate import it by this name
evaluate = _load("evaluate")
make_table = _load("make_table")
check_baseline = _load("check_baseline")
preprocess = importlib.import_module("preprocess")

# patient 00001 and val patient 00010 have two timepoints each
TRAIN = ["BraTS-GLI-00001-000", "BraTS-GLI-00001-001", "BraTS-GLI-00002-000",
         "BraTS-GLI-00003-000"]
VAL = ["BraTS-GLI-00010-000", "BraTS-GLI-00010-001", "BraTS-GLI-00011-000",
       "BraTS-GLI-00012-000"]
TEST = "BraTS-GLI-00020-000"
N = 50  # quick iterations in these tests
QUICK = ["--quick", "--quick-iterations", str(N), "--device", "cpu"]


def _tp(c):
    return int(c[-3:])


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    """Raw cases, splits.csv, a cache of train and val, and a tiny model config."""
    tmp = tmp_path_factory.mktemp("baseline")
    data = tmp / "data"
    for i, c in enumerate(TRAIN + VAL):
        write_case(data, c, seed=i, shape=(24, 24, 24))
    splits = tmp / "splits.csv"
    write_splits(splits, [(c, "train", _tp(c)) for c in TRAIN]
                 + [(c, "val", _tp(c)) for c in VAL] + [(TEST, "test", 0)])
    cdir = tmp / "cache"
    assert preprocess.main(["--cache-dir", str(cdir), "--data-dir", str(data),
                            "--splits-csv", str(splits), "--splits", "train,val"]) == 0
    cfg = load_config(FOLDER / "config.toml")
    cfg["data"].update(splits_csv=str(splits), cache_dir=str(cdir))
    cfg["model"]["channels"] = [4, 8, 16, 32, 64]
    cfg["train"].update(patch=[32] * 3, num_workers=0)
    cfg["infer"]["roi"] = [32] * 3
    path = tmp / "config.toml"
    dump_config(cfg, path)
    return {"tmp": tmp, "splits": splits, "cdir": cdir, "cfg": cfg, "config": path}


def config_with(env, name, **train_keys):
    cfg = json.loads(json.dumps(env["cfg"]))
    cfg["train"].update(train_keys)
    path = env["tmp"] / f"{name}.toml"
    dump_config(cfg, path)
    return path


def run_quick(env, out, *extra, config=None):
    code = train.main(["--config", str(config or env["config"]), "--out", str(out), *QUICK,
                       *extra])
    dirs = sorted(p for p in out.iterdir() if p.is_dir()) if out.is_dir() else []
    return code, (dirs[-1] if dirs else None)


def stop_at(monkeypatch, n, exc):
    """Make Trainer.step raise exc at iteration n."""
    orig = Trainer.step

    def step(self, b):
        if self.iteration + 1 == n:
            raise exc
        return orig(self, b)

    monkeypatch.setattr(Trainer, "step", step)


def log_rows(run_dir, name="train_log.csv"):
    with open(run_dir / name, newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module")
def happy(env):
    out = env["tmp"] / "happy"
    code, run_dir = run_quick(env, out)
    assert code == 0
    return run_dir


# ------------------------------------------------------------------ pure rules (AC-9, AC-10)

def test_iterations_rule_picks_the_largest_fitting_multiple():
    t = {"seconds_per_case": 1.0, "s_per_iter": 0.5, "val_s": 300.0}
    assert train.iterations_rule(t, 1070) == 50_000
    assert train.iterations_rule(dict(t, s_per_iter=1.2), 1070) == 25_000
    assert train.iterations_rule(dict(t, s_per_iter=2.0), 1070) is None


def test_iterations_rule_boundary_is_inclusive():
    # 300 x 1 + 1.5 x 25,000 + 10 x 0 + 1,800 = 39,600 s = exactly 11 hours
    t = {"seconds_per_case": 1.0, "s_per_iter": 1.5, "val_s": 0.0}
    assert train.iterations_rule(t, 300) == 25_000


def test_iterations_rule_needs_its_fields():
    with pytest.raises(ValueError, match="val_s"):
        train.iterations_rule({"seconds_per_case": 1.0, "s_per_iter": 1.0}, 10)


def test_quick_config_values():
    cfg = load_config(FOLDER / "config.toml")
    t = train.quick_config(cfg)["train"]
    assert (t["iterations"], t["val_every"], t["warmup"], t["checkpoint_every"]) == (
        200, 100, 4, 100)
    assert cfg["train"]["iterations"] == 30_000  # the copy changed, not the original
    with pytest.raises(ValueError):
        train.quick_config(cfg, 20)  # warm up would be 0: another scheduler


def test_the_committed_config_passes_its_own_invariants():
    cfg = load_config(FOLDER / "config.toml")
    mt = json.loads((FOLDER / "memory_test.laptop.json").read_text())
    assert train.check_config(cfg, mt) == []


def timing_for(cfg, s_per_iter=0.5):
    return {"patch": cfg["train"]["patch"][0], "precision": "amp" if cfg["train"]["amp"]
            else "fp32", "seconds_per_case": 1.0, "s_per_iter": s_per_iter, "val_s": 300.0}


@pytest.mark.parametrize("change, message", [
    ({"grad_clip": 0.0}, "grad_clip is 0.0"),
    ({"warmup": 7}, "warmup 7"),
    ({"val_every": 7}, "val_every 7"),
    ({"patch": [96] * 3}, "roi"),
])
def test_check_config_refuses(change, message):
    cfg = load_config(FOLDER / "config.toml")
    cfg["train"].update(change)
    assert any(message in e for e in train.check_config(cfg))


def test_check_config_memory_test_and_timing_matches():
    cfg = load_config(FOLDER / "config.toml")
    mt = json.loads((FOLDER / "memory_test.laptop.json").read_text())
    assert any("grad_clip" in e for e in train.check_config(
        cfg, dict(mt, grad_clip_suggested=3)))
    assert any("iterations 30000 differ from the rule's 50000" in e
               for e in train.check_config(cfg, mt, timing_for(cfg), 1070))
    assert any("fallback patch" in e
               for e in train.check_config(cfg, mt, timing_for(cfg, 2.0), 1070))
    assert any("timing is for patch 96" in e
               for e in train.check_config(cfg, mt, dict(timing_for(cfg), patch=96), 1070))
    ok = dict(timing_for(cfg), s_per_iter=1.08)  # 5,870 + 1.08 x 30,000 = 38,270 s; 35k no
    assert train.check_config(cfg, mt, ok, 1070) == []


def test_sigterm_raises_only_in_the_main_process():
    with pytest.raises(KeyboardInterrupt, match="SIGTERM"):
        train._sigterm_handler(os.getpid())(15, None)
    train._sigterm_handler(-1)(15, None)  # a loader worker: ignored


def test_history_from_val_log():
    rows = [{"iteration": "5", "region": g, "dice": str(d)}
            for g, d in (("WT", 1.0), ("TC", 0.5), ("ET", 0.0), ("WT", 0.0), ("TC", 0.5),
                         ("ET", 1.0))]
    (h,) = train.history_from_val_log(rows, {5: 9.0})
    assert (h["iteration"], h["wt"], h["tc"], h["et"], h["score"], h["seconds"]) == (
        5, 0.5, 0.5, 0.5, 0.5, 9.0)


# ------------------------------------------------------------------ happy path

def test_quick_run_finishes_ok(happy):
    rec = load_run(happy)
    assert rec["status"] == "ok" and rec["quick"] is True and rec["reason"] is None
    assert set(train.EXTRA_KEYS) <= set(rec)
    assert rec["train_cases"] == TRAIN  # both timepoints (AC-8)
    assert rec["val_cases"] == ["BraTS-GLI-00010-000", "BraTS-GLI-00011-000",
                                "BraTS-GLI-00012-000"]  # timepoint 000 only
    assert [v["iteration"] for v in rec["val_history"]] == [25, 50]
    assert rec["best_iteration"] in (25, 50) and rec["final_score"] is not None
    assert rec["best_score"] == max(v["score"] for v in rec["val_history"])
    assert rec["iterations"] == N and rec["val_every"] == 25 and rec["checkpoint_every"] == 25
    assert rec["failed_iteration"] is None and rec["resumes"] == [] and rec["orphans"] == []
    assert rec["timing"] is None and rec["memory_test"]["path"].endswith(
        "memory_test.laptop.json")
    assert rec["n_params"] > 0 and rec["seconds_per_iteration"] > 0
    assert math.isfinite(rec["loss_first_mean"]) and math.isfinite(rec["loss_last_mean"])
    assert not (happy / "train.pid").exists()
    assert load_config(happy / "config.toml")["train"]["iterations"] == N


def test_logs_and_checkpoints(happy):
    rows = log_rows(happy)
    assert list(rows[0]) == list(train.TRAIN_LOG_COLUMNS)
    assert [int(r["iteration"]) for r in rows] == list(range(1, N + 1))
    assert all(r["grad_norm"] != "" for r in rows)  # grad_clip set, so the norm is known
    val = log_rows(happy, "val_log.csv")
    assert list(val[0]) == list(train.VAL_LOG_COLUMNS) and len(val) == 2 * 3 * 3
    best = train.load_checkpoint(happy / "checkpoints" / "best.pt")
    last = train.load_checkpoint(happy / "checkpoints" / "last.pt")
    rec = load_run(happy)
    assert best["iteration"] == rec["best_iteration"] and best["score"] == rec["best_score"]
    assert last["iteration"] == N and last["best_iteration"] == rec["best_iteration"]
    assert {"optimiser", "scheduler", "scaler", "rng", "skipped_steps"} <= set(last)
    assert not list((happy / "checkpoints").glob("*.tmp"))


def test_evaluate_table_and_check(happy, env, capsys):
    assert evaluate.main(["--run", str(happy), "--device", "cpu"]) == 0
    m = pd.read_csv(happy / "metrics_val.csv", dtype={"case_id": str, "patient_id": str})
    assert list(m.columns) == list(evaluate.COLUMNS)
    assert sorted(m["case_id"].unique()) == VAL and len(m) == len(VAL) * 3  # cached val cases
    assert not m["dice"].isna().any() and not m["hd95_mm"].isna().any()
    out = env["tmp"] / "table.tex"
    assert make_table.main(["--run", str(happy), "--out", str(out)]) == 0
    tex = out.read_text()
    assert "n = 3$ patients" in tex and "Not a test result." in tex and "Quick run" in tex
    assert "(of 4)" in tex  # empty counts at case level
    assert check_baseline.main([str(happy), "--structure-only"]) == 0
    capsys.readouterr()
    assert check_baseline.main([str(happy)]) == 1
    printed = capsys.readouterr().out
    assert "quick run" in printed and "2 val points, not 10" in printed and "not 552" in printed


def test_check_finds_nan_metrics(happy, env, tmp_path):
    copy = tmp_path / "run"
    shutil.copytree(happy, copy)
    if not (copy / "metrics_val.csv").exists():
        assert evaluate.main(["--run", str(copy), "--device", "cpu"]) == 0
    m = pd.read_csv(copy / "metrics_val.csv")
    m.loc[0, "dice"] = float("nan")
    m.to_csv(copy / "metrics_val.csv", index=False)
    assert any("NaN" in p for p in check_baseline.check_run(copy, structure_only=True))


def test_evaluate_refuses_a_run_that_is_not_ok(env, tmp_path, monkeypatch):
    stop_at(monkeypatch, 10, KeyboardInterrupt())
    code, run_dir = run_quick(env, tmp_path / "out")
    assert code == 130
    assert evaluate.main(["--run", str(run_dir), "--device", "cpu"]) == 1


# ------------------------------------------------------------------ guards (AC-8, AC-9)

def test_full_run_needs_the_pilot_timing(env, tmp_path, capsys):
    code = train.main(["--config", str(env["config"]), "--out", str(tmp_path),
                       "--timing", str(tmp_path / "none.json"), "--device", "cpu"])
    assert code == 2 and "Kaggle pilot" in capsys.readouterr().out
    assert not list(tmp_path.iterdir())  # no run folder for a refused run


def test_quick_still_refuses_a_zero_clip(env, tmp_path):
    code, _ = run_quick(env, tmp_path / "out", config=config_with(env, "noclip", grad_clip=0.0))
    assert code == 2


def test_a_val_case_in_the_train_list_is_refused(env, tmp_path, capsys):
    splits = tmp_path / "splits.csv"
    write_splits(splits, [(c, "train", _tp(c)) for c in [*TRAIN, "BraTS-GLI-00010-001"]]
                 + [(c, "val", _tp(c)) for c in VAL[:1] + VAL[2:]])
    cfg = json.loads(json.dumps(env["cfg"]))
    cfg["data"]["splits_csv"] = str(splits)
    dump_config(cfg, tmp_path / "c.toml")
    code, _ = run_quick(env, tmp_path / "out", config=tmp_path / "c.toml")
    out = capsys.readouterr().out
    assert code == 2 and "not allowed" in out and "patients in both" in out


def test_a_test_case_in_the_cache_is_refused(env, tmp_path, capsys):
    cdir = tmp_path / "cache"
    shutil.copytree(env["cdir"], cdir)
    rows = list(csv.DictReader(open(cdir / "manifest.csv", newline="")))
    rows[0]["split"] = "test"
    with open(cdir / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    code, _ = run_quick(env, tmp_path / "out", "--cache-dir", str(cdir))
    assert code == 2 and "split 'test' not allowed" in capsys.readouterr().out


def test_cache_dir_flag_does_not_change_the_hash(env, happy, tmp_path):
    cdir = tmp_path / "cache"
    shutil.copytree(env["cdir"], cdir)
    stop = tmp_path / "out"
    code = train.main(["--config", str(env["config"]), "--out", str(stop), *QUICK,
                       "--cache-dir", str(cdir)])
    assert code == 0
    (run_dir,) = stop.iterdir()
    assert load_run(run_dir)["config_hash"] == load_run(happy)["config_hash"]
    assert load_run(run_dir)["cache_dir"] == str(cdir)


# ------------------------------------------------------------------ failure (AC-13)

def test_nan_loss_fails_with_a_failure_record(env, tmp_path, monkeypatch, capsys):
    orig = Trainer.step

    def step(self, b):
        if self.iteration + 1 == 30:
            b = dict(b, image=b["image"].clone().fill_(float("nan")))
        return orig(self, b)

    monkeypatch.setattr(Trainer, "step", step)
    code, run_dir = run_quick(env, tmp_path / "out")
    rec = load_run(run_dir)
    assert code == 1 and rec["status"] == "failed" and "NonFiniteLoss" in rec["reason"]
    assert rec["failed_iteration"] == 30
    f = rec["failure"]
    assert f["iteration"] == 30 and f["n_nonfinite_input"] > 0 and f["params_finite"] is True
    assert f["dice_loss"] == "nan" or f["bce_loss"] == "nan"
    assert f["grad_scale"] is None  # no scaler on CPU
    assert train.load_checkpoint(run_dir / "checkpoints" / "last.pt")["iteration"] == 25
    assert not (run_dir / "train.pid").exists()


def test_other_error_fails_and_records_the_iteration(env, tmp_path, monkeypatch):
    stop_at(monkeypatch, 12, RuntimeError("CUDA out of memory (simulated)"))
    code, run_dir = run_quick(env, tmp_path / "out")
    rec = load_run(run_dir)
    assert code == 1 and rec["status"] == "failed" and rec["failed_iteration"] == 12
    assert "out of memory" in rec["reason"]


# ------------------------------------------------------------------ resume (AC-12)

@pytest.fixture
def interrupted(env, tmp_path, monkeypatch):
    stop_at(monkeypatch, 30, KeyboardInterrupt())
    code, run_dir = run_quick(env, tmp_path / "out")
    monkeypatch.undo()
    assert code == 130
    return run_dir


def resume(run_dir, *extra):
    return train.main(["--resume", str(run_dir), "--device", "cpu", *extra])


def test_interrupted_run_is_recorded(interrupted):
    rec = load_run(interrupted)
    assert rec["status"] == "interrupted" and rec["failed_iteration"] is None
    assert len(log_rows(interrupted)) == 29
    assert train.load_checkpoint(interrupted / "checkpoints" / "last.pt")["iteration"] == 25


def test_resume_finishes_and_cuts_the_logs(interrupted):
    before = load_run(interrupted)
    assert resume(interrupted) == 0
    rec = load_run(interrupted)
    assert rec["status"] == "ok" and rec["config_hash"] == before["config_hash"]
    assert [int(r["iteration"]) for r in log_rows(interrupted)] == list(range(1, N + 1))
    assert [v["iteration"] for v in rec["val_history"]] == [25, 50]
    assert rec["val_history"][0] == before["val_history"][0]  # rebuilt, seconds kept
    (entry,) = rec["resumes"]
    assert entry["from_iteration"] == 25 and entry["previous_status"] == "interrupted"
    assert entry["cut_train_rows"] == 4  # 26 to 29
    assert len(log_rows(interrupted, "val_log.csv")) == 2 * 3 * 3
    assert rec["wall_time_s"] > before["wall_time_s"]


@pytest.fixture
def checkpoint_only(env, tmp_path, monkeypatch):
    """The real run's case: last.pt at a checkpoint_every point (30) that is not a val point."""
    orig = train.quick_config

    def every_10(cfg, n=train.QUICK_ITERATIONS):
        out = orig(cfg, n)
        out["train"]["checkpoint_every"] = 10
        return out

    monkeypatch.setattr(train, "quick_config", every_10)
    stop_at(monkeypatch, 35, KeyboardInterrupt())
    code, run_dir = run_quick(env, tmp_path / "out")
    assert code == 130
    last = train.load_checkpoint(run_dir / "checkpoints" / "last.pt")
    assert last["iteration"] == 30 and last["score"] is None
    assert last["best_iteration"] == 25
    assert {r["iteration"] for r in log_rows(run_dir, "val_log.csv")} == {"25"}
    monkeypatch.undo()
    return run_dir


def test_resume_from_a_checkpoint_only_last(checkpoint_only):
    run_dir = checkpoint_only
    assert resume(run_dir) == 0
    rec = load_run(run_dir)
    (entry,) = rec["resumes"]
    assert entry["from_iteration"] == 30 and entry["cut_train_rows"] == 4  # 31 to 34
    assert rec["status"] == "ok" and [v["iteration"] for v in rec["val_history"]] == [25, 50]
    assert len(log_rows(run_dir, "val_log.csv")) == 2 * 3 * 3
    assert [int(r["iteration"]) for r in log_rows(run_dir)] == list(range(1, N + 1))


def test_a_checkpoint_only_last_leaves_best_alone(checkpoint_only):
    """last.pt (30) is not the best point (25): no rebuild, no orphan."""
    best_pt = checkpoint_only / "checkpoints" / "best.pt"
    before = best_pt.read_bytes()
    _, rec, *_ = prepare(checkpoint_only)
    assert best_pt.read_bytes() == before and rec.data["orphans"] == []
    assert rec.data["best_iteration"] == 25


def test_resume_rebuilds_val_history_from_val_log(interrupted):
    rec = json.loads((interrupted / "run.json").read_text())
    rec["val_history"] = []  # a crash between the last.pt and run.json writes
    (interrupted / "run.json").write_text(json.dumps(rec))
    assert resume(interrupted) == 0
    assert [v["iteration"] for v in load_run(interrupted)["val_history"]] == [25, 50]


def save_raises(monkeypatch, name, iteration):
    """Make the save of checkpoints/<name> at <iteration> raise, as a crash just before it."""
    orig = train._atomic_save

    def save(obj, path):
        if os.path.basename(path) == name and obj["iteration"] == iteration:
            raise KeyboardInterrupt("crash")
        return orig(obj, path)

    monkeypatch.setattr(train, "_atomic_save", save)


def prepare(run_dir):
    """Only the resume preparation (AC-12), without training on."""
    out = train.prepare_resume(train.parse(["--resume", str(run_dir), "--device", "cpu"]))
    assert not isinstance(out, int)
    return out


def test_write_order_at_a_val_point(env, tmp_path, monkeypatch):
    """AC-11: val_log.csv, last.pt, best.pt, run.json, so best.pt is never newer than last.pt."""
    order = []
    save, rows, write = train._atomic_save, train.write_rows, train.RunRecord.write
    monkeypatch.setattr(train, "_atomic_save",
                        lambda o, p: (order.append(os.path.basename(p)), save(o, p)))
    monkeypatch.setattr(train, "write_rows",
                        lambda p, c, r: (order.append(os.path.basename(p)), rows(p, c, r)))
    monkeypatch.setattr(train.RunRecord, "write",
                        lambda self: (order.append("run.json"), write(self)))
    code, _ = run_quick(env, tmp_path / "out")
    assert code == 0
    first = order.index("val_log.csv")  # the first val point always improves
    assert order[first:first + 4] == ["val_log.csv", "last.pt", "best.pt", "run.json"]


@pytest.fixture
def crashed_before_best(env, tmp_path, monkeypatch):
    """A crash after last.pt and before best.pt at the first val point (iteration 25)."""
    save_raises(monkeypatch, "best.pt", 25)
    code, run_dir = run_quick(env, tmp_path / "out")
    monkeypatch.undo()
    assert code == 130
    last = train.load_checkpoint(run_dir / "checkpoints" / "last.pt")
    assert last["iteration"] == 25 and last["best_iteration"] == 25
    assert not (run_dir / "checkpoints" / "best.pt").exists()
    return run_dir


def test_resume_rebuilds_best_from_last(crashed_before_best):
    run_dir = crashed_before_best
    stale = run_dir / "checkpoints" / "best.pt.tmp"
    stale.write_bytes(b"half a save")
    _, rec, *_ = prepare(run_dir)
    assert not stale.exists()
    best = train.load_checkpoint(run_dir / "checkpoints" / "best.pt")
    last = train.load_checkpoint(run_dir / "checkpoints" / "last.pt")
    assert best["iteration"] == 25 and best["score"] == last["best_score"]
    assert best["config_hash"] == rec.data["config_hash"]
    assert all(torch.equal(best["model"][k], v) for k, v in last["model"].items())
    assert rec.data["orphans"] == [{"kind": "best_from_last", "iteration": 25}]
    assert rec.data["best_iteration"] == 25


def test_resume_after_the_rebuild_finishes_and_passes(crashed_before_best):
    run_dir = crashed_before_best
    assert resume(run_dir) == 0
    rec = load_run(run_dir)
    assert rec["status"] == "ok"
    assert rec["orphans"] == [{"kind": "best_from_last", "iteration": 25}]
    assert check_baseline.check_best(run_dir, rec) == []  # a rebuilt best.pt is fine


def test_resume_rebuilds_an_older_best(interrupted):
    """last.pt is the best point but best.pt is older: the rebuild also applies."""
    best = interrupted / "checkpoints" / "best.pt"
    old = train.load_checkpoint(best)
    zeros = {k: torch.zeros_like(v) for k, v in old["model"].items()}  # other weights
    torch.save(dict(old, model=zeros, iteration=10, score=0.1), best)
    _, rec, *_ = prepare(interrupted)
    rebuilt = train.load_checkpoint(best)
    last = train.load_checkpoint(interrupted / "checkpoints" / "last.pt")
    assert rebuilt["iteration"] == 25 and rebuilt["score"] == last["best_score"]
    assert all(torch.equal(rebuilt["model"][k], v) for k, v in last["model"].items())
    assert not all(torch.equal(rebuilt["model"][k], v) for k, v in zeros.items())
    assert rec.data["orphans"] == [{"kind": "best_from_last", "iteration": 25}]


def test_a_crash_before_last_leaves_best_alone(env, tmp_path, monkeypatch):
    save_raises(monkeypatch, "last.pt", 50)
    code, run_dir = run_quick(env, tmp_path / "out")
    monkeypatch.undo()
    assert code == 130
    best_pt = run_dir / "checkpoints" / "best.pt"
    before = best_pt.read_bytes()
    assert train.load_checkpoint(best_pt)["iteration"] == 25
    _, rec, *_ = prepare(run_dir)
    assert best_pt.read_bytes() == before and rec.data["orphans"] == []


def test_resume_keeps_an_orphan_best(interrupted, capsys):
    best = interrupted / "checkpoints" / "best.pt"
    torch.save(dict(train.load_checkpoint(best), iteration=40), best)  # newer than last.pt (25)
    assert resume(interrupted) == 0
    assert "newer than last.pt" in capsys.readouterr().out
    rec = load_run(interrupted)
    assert train.load_checkpoint(interrupted / "checkpoints" / "best_orphan_40.pt")[
        "iteration"] == 40
    # last.pt (25) was the best point, so best.pt is rebuilt from it after the rename
    assert rec["orphans"] == [{"kind": "orphan", "file": "best_orphan_40.pt", "iteration": 40},
                              {"kind": "best_from_last", "iteration": 25}]
    assert train.load_checkpoint(best)["iteration"] == rec["best_iteration"]
    problems = check_baseline.check_best(interrupted, rec)
    assert len(problems) == 1 and "orphan best.pt (iteration 40" in problems[0]


def test_an_orphan_when_last_is_not_the_best_point(checkpoint_only, capsys):
    """AC-12 keeps the best from last.pt (25), but the orphan overwrote its weights: no
    best.pt is left, a warning says so, and the check fails the run."""
    best_pt = checkpoint_only / "checkpoints" / "best.pt"
    torch.save(dict(train.load_checkpoint(best_pt), iteration=40), best_pt)  # newer than 30
    _, rec, *_ = prepare(checkpoint_only)
    out = capsys.readouterr().out
    assert "newer than last.pt" in out and "no file holds the best weights" in out
    assert not best_pt.exists()
    assert rec.data["orphans"] == [{"kind": "orphan", "file": "best_orphan_40.pt",
                                    "iteration": 40}]
    assert rec.data["best_iteration"] == 25
    problems = check_baseline.check_best(checkpoint_only, load_run(checkpoint_only))
    assert any("orphan" in q for q in problems)
    assert "no checkpoints/best.pt" in problems


def test_a_resume_of_a_resume_carries_the_orphans(crashed_before_best, monkeypatch):
    stop_at(monkeypatch, 40, KeyboardInterrupt())
    assert resume(crashed_before_best) == 130
    monkeypatch.undo()
    assert resume(crashed_before_best) == 0
    rec = load_run(crashed_before_best)
    assert rec["status"] == "ok"
    assert [e["from_iteration"] for e in rec["resumes"]] == [25, 25]
    assert rec["orphans"] == [{"kind": "best_from_last", "iteration": 25}]  # carried, not redone
    assert check_baseline.check_best(crashed_before_best, rec) == []


def _tampered(happy, tmp_path, **fields):
    copy = tmp_path / "run"
    shutil.copytree(happy, copy)
    rec = json.loads((copy / "run.json").read_text())
    rec.update(fields)
    (copy / "run.json").write_text(json.dumps(rec))
    return copy, load_run(copy)


def test_check_best_passes_the_happy_run(happy):
    assert check_baseline.check_best(happy, load_run(happy)) == []


def test_check_best_finds_a_score_that_is_not_the_highest(happy, tmp_path):
    hist = load_run(happy)["val_history"]
    low = min(hist, key=lambda v: v["score"])
    copy, rec = _tampered(happy, tmp_path, best_score=low["score"] - 0.01)
    assert any("not the highest val score" in q for q in check_baseline.check_best(copy, rec))


def test_check_best_finds_a_broken_tie(happy, tmp_path):
    hist = [dict(v, score=0.5) for v in load_run(happy)["val_history"]]  # a tie at 25 and 50
    copy, rec = _tampered(happy, tmp_path, val_history=hist, best_score=0.5, best_iteration=50)
    best = copy / "checkpoints" / "best.pt"
    torch.save(dict(train.load_checkpoint(best), iteration=50, score=0.5), best)
    problems = check_baseline.check_best(copy, rec)
    assert len(problems) == 1 and "a tie keeps the earlier" in problems[0]


def test_check_best_finds_a_best_pt_of_another_iteration(happy, tmp_path):
    copy, rec = _tampered(happy, tmp_path)
    best = copy / "checkpoints" / "best.pt"
    other = 75 - rec["best_iteration"]  # the other val point (25 or 50)
    torch.save(dict(train.load_checkpoint(best), iteration=other), best)
    assert any(f"holds iteration {other}" in q for q in check_baseline.check_best(copy, rec))


def test_check_best_finds_a_best_pt_of_another_score(happy, tmp_path):
    copy, rec = _tampered(happy, tmp_path)
    best = copy / "checkpoints" / "best.pt"
    torch.save(dict(train.load_checkpoint(best), score=0.123), best)
    problems = check_baseline.check_best(copy, rec)
    assert len(problems) == 1 and "holds score 0.123" in problems[0]


def test_check_best_finds_a_missing_best_pt(happy, tmp_path):
    copy, rec = _tampered(happy, tmp_path)
    (copy / "checkpoints" / "best.pt").unlink()
    assert check_baseline.check_best(copy, rec) == ["no checkpoints/best.pt"]
    assert check_baseline.check_run(copy, structure_only=True).count(
        "no checkpoints/best.pt") == 1  # one message, not two


@pytest.mark.parametrize("entry", [{"kind": "orphan", "file": "best_orphan_40.pt",
                                    "iteration": 40},
                                   {"file": "best_orphan_40.pt", "iteration": 40}])
def test_check_best_fails_an_orphan(happy, tmp_path, entry):
    """An entry without a kind comes from the first milestone 2 build and counts as an orphan."""
    copy, rec = _tampered(happy, tmp_path, orphans=[entry])
    problems = check_baseline.check_best(copy, rec)
    assert len(problems) == 1 and "orphan" in problems[0]
    assert any("orphan" in q for q in check_baseline.check_run(copy, structure_only=True))


def test_resume_refusals(interrupted, happy, env, capsys):
    assert resume(happy) == 2  # status ok is final
    assert "finished ok" in capsys.readouterr().out
    assert resume(interrupted, "--seed", "7") == 2
    pid = interrupted / "train.pid"
    pid.write_text(f"{os.getpid()} {socket.gethostname()}\n")
    assert resume(interrupted) == 2 and "live process" in capsys.readouterr().out
    pid.write_text(f"{os.getpid()} another-host\n")  # another host: not ours to judge
    cfg_path = interrupted / "config.toml"
    good = cfg_path.read_text()
    cfg_path.write_text(good.replace("lr = 0.001", "lr = 0.002"))
    assert resume(interrupted) == 2 and "config hash" in capsys.readouterr().out
    cfg_path.write_text(good)
    last = interrupted / "checkpoints" / "last.pt"
    last.rename(last.with_suffix(".bak"))
    assert resume(interrupted) == 2 and "last.pt" in capsys.readouterr().out


def test_resume_refuses_another_cache(interrupted, env, tmp_path, capsys):
    cdir = tmp_path / "other"
    shutil.copytree(env["cdir"], cdir)
    info = json.loads((cdir / "cache.json").read_text())
    (cdir / "cache.json").write_text(json.dumps(dict(info, preprocess_hash="x" * 64)))
    assert resume(interrupted, "--cache-dir", str(cdir)) == 2
    assert "not the one" in capsys.readouterr().out


# ------------------------------------------------------------------ determinism (AC-19)

def losses_and_lrs(run_dir):
    rows = log_rows(run_dir)
    return (np.array([float(r["loss"]) for r in rows]), np.array([float(r["lr"]) for r in rows]))


@pytest.mark.parametrize("workers", [0, 2])
def test_same_seed_same_losses(env, tmp_path, workers):
    config = config_with(env, f"w{workers}", num_workers=workers)
    runs = []
    for name in ("a", "b"):
        code, run_dir = run_quick(env, tmp_path / name, config=config)
        assert code == 0
        runs.append(losses_and_lrs(run_dir))
    (la, ra), (lb, rb) = runs
    assert np.abs(la - lb).max() <= 1e-6 and np.abs(ra - rb).max() <= 1e-6


def test_seed_override(env, happy, tmp_path):
    code, run_dir = run_quick(env, tmp_path / "s", "--seed", "2027")
    rec = load_run(run_dir)
    assert code == 0 and rec["seed"] == 2027
    assert rec["config_hash"] != load_run(happy)["config_hash"]
    assert load_config(run_dir / "config.toml")["seed"] == 2027


# ------------------------------------------------------------------ the table (AC-16)

def test_table_averages_timepoints_first():
    rows = []
    for case, pid, tp, dice, sens, ge in (
            ("BraTS-GLI-00001-000", "00001", 0, 0.8, 0.9, False),
            ("BraTS-GLI-00001-001", "00001", 1, 0.6, float("nan"), True),
            ("BraTS-GLI-00002-000", "00002", 0, 0.9, float("nan"), True)):
        for region in ("WT", "TC", "ET"):
            rows.append({"case_id": case, "patient_id": pid, "timepoint": tp, "region": region,
                         "dice": dice, "hd95_mm": 2.0 if not ge else 0.0, "sensitivity": sens,
                         "precision": 0.5, "gt_empty": ge, "pred_empty": ge})
    s, n_patients, n_cases = make_table.summarise(pd.DataFrame(rows), 200, 1)
    wt = s["WT"]
    assert (n_patients, n_cases) == (2, 3)
    assert wt["dice_mean"] == pytest.approx(0.8)  # (0.7 + 0.9) / 2, not (0.8+0.6+0.9) / 3
    assert wt["sens_mean"] == pytest.approx(0.9) and wt["n_sens"] == 1  # patient 2 all NaN
    assert wt["both_empty"] == 2 and wt["one_empty"] == 0  # case level
    assert wt["hd95_median_both"] == pytest.approx(2.0) and wt["n_hd95_both"] == 1
    lo, hi = wt["dice_ci"]
    assert 0.7 - 1e-9 <= lo <= hi <= 0.9 + 1e-9


def test_make_table_needs_metrics(tmp_path, capsys):
    assert make_table.main(["--run", str(tmp_path)]) == 1


def test_a_missing_run_folder_fails_cleanly(tmp_path, capsys):
    missing = str(tmp_path / "R")
    assert evaluate.main(["--run", missing]) == 1
    assert check_baseline.main([missing]) == 1
    assert capsys.readouterr().out.count("no run.json") == 2
