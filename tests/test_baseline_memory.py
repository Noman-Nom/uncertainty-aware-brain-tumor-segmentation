"""memory_test.py of the baseline (spec 0004, AC-5 to AC-7). The selection rule on hand
written rows, then a CPU smoke run of tiny combinations on a synthetic cache."""
import csv
import importlib
import json
import subprocess
import sys

import pytest
import torch
from common.runlog import load_config
from conftest import REPO, write_case, write_splits

FOLDER = REPO / "experiments" / "0003-baseline"
sys.path.insert(0, str(FOLDER))
memory_test = importlib.import_module("memory_test")
preprocess = importlib.import_module("preprocess")

TRAIN = [f"BraTS-GLI-0004{i}-000" for i in range(3)]
# 32 is the smallest cube the real model trains on (instance norm needs > 1 voxel at the
# bottom level); the infer shape is not a multiple of it, so windows overlap and pad
HOOKS = ["--patches", "32", "--steps", "3", "--window-start", "2", "--infer-shape",
         "36,36,36", "--workers", "0", "--device", "cpu"]


def row(patch, precision, train=1000.0, infer=1000.0, oom=False, nonfinite=0, skipped=0,
        p95=1.3, s_per_iter=0.5, single_s=2.0):
    r = {"patch": patch, "precision": precision, "train_peak_reserved_mib": train,
         "infer_fp32_peak_reserved_mib": infer, "oom": oom, "n_nonfinite": nonfinite,
         "n_skipped_51_200": skipped, "grad_norm_p95": p95, "s_per_iter": s_per_iter,
         "infer_fp32_single_s": single_s}
    r["fits"], r["stable"] = memory_test.fits(r), memory_test.stable(r)
    return r


# ------------------------------------------------------------------ the rule (AC-6, AC-7)

def test_amp_wins_at_the_largest_fitting_patch():
    rows = [row(64, "amp"), row(64, "fp32"), row(96, "amp", p95=2.2), row(96, "fp32"),
            row(128, "amp", train=3600), row(128, "fp32", train=3400)]
    c = memory_test.select(rows)
    assert (c["pass"], c["chosen_patch"], c["chosen_precision"]) == (True, 96, "amp")
    assert c["fallback_patches"] == [64]
    assert c["grad_clip_suggested"] == 5  # ceil(2 x 2.2)


def test_amp_at_a_smaller_patch_beats_fp32_at_a_larger_one():
    rows = [row(64, "amp"), row(96, "amp", infer=3500), row(96, "fp32")]
    c = memory_test.select(rows)
    assert (c["chosen_patch"], c["chosen_precision"]) == (64, "amp")  # 3500 is not below


def test_amp_unstable_everywhere_falls_back_to_fp32():
    rows = [row(64, "amp", skipped=6), row(64, "fp32", skipped=50, p95=0.4),
            row(96, "amp", nonfinite=1), row(96, "fp32", p95=0.9),
            row(128, "fp32", oom=True)]
    c = memory_test.select(rows)
    assert (c["chosen_patch"], c["chosen_precision"]) == (96, "fp32")
    assert c["fallback_patches"] == [64]
    assert c["grad_clip_suggested"] == 2
    assert "no patch fits and is stable in amp" in c["reason"]


def test_nothing_fits():
    rows = [row(p, prec, train=4000) for p in (64, 96, 128) for prec in ("amp", "fp32")]
    c = memory_test.select(rows)
    assert c["pass"] is False and c["reason"] == "FAIL: no candidate fits 4 GB"
    assert c["chosen_patch"] is None and c["fallback_patches"] == []


def test_fits_and_stable_edges():
    assert row(64, "amp", skipped=5)["stable"] and not row(64, "amp", skipped=6)["stable"]
    assert row(64, "fp32", skipped=99)["stable"]  # fp32 skips nothing; only non finite counts
    assert not row(64, "amp", train=None)["fits"]  # CPU: nothing measured, never fits
    assert not row(64, "amp", oom=True)["fits"] and not row(64, "amp", oom=True)["stable"]


def test_window_stats_ignore_steps_before_51():
    def step(skipped=False, norm=1.0):
        return {"skipped": skipped, "grad_norm": norm}

    log = [(it, step(skipped=True, norm=float("inf"))) for it in range(1, 51)]  # scale search
    log += [(51, step(norm=2.0)), (52, step(skipped=True, norm=float("nan"))), (53, None),
            (54, step(norm=4.0))]
    w = memory_test.window_stats(log)
    assert w["n_skipped_51_200"] == 1 and w["n_nonfinite"] == 1
    assert (w["grad_norm_median"], w["grad_norm_max"]) == (3.0, 4.0)  # inf and nan left out
    assert w["grad_norm_p95"] == pytest.approx(3.9)
    empty = memory_test.window_stats(log[:50])
    assert empty["grad_norm_p95"] is None and empty["n_skipped_51_200"] == 0


def test_projection_formula():
    r = row(96, "amp", s_per_iter=0.5, single_s=2.0)
    assert memory_test.val_seconds(r) == 336.0  # 168 x 2.0
    assert memory_test.projected_laptop_hours(r) == pytest.approx((0.5 * 30000 + 3360) / 3600)
    assert memory_test.projected_laptop_hours(row(96, "amp", train=9000)) is None


def test_combo_cfg_sets_one_combination_and_leaves_the_config_alone():
    cfg = load_config(FOLDER / "config.toml")
    c = memory_test.combo_cfg(cfg, 64, "fp32", 200)
    t = c["train"]
    assert t["patch"] == [64] * 3 and c["infer"]["roi"] == [64] * 3
    assert t["amp"] is False and c["infer"]["amp"] is False
    assert t["iterations"] == 200 and t["warmup"] == 4 and t["track_norm"] is True
    assert "grad_clip" not in t
    assert cfg["train"]["patch"] == load_config(FOLDER / "config.toml")["train"]["patch"]
    assert "grad_clip" in cfg["train"]  # the copy was changed, not the original


# ------------------------------------------------------------------ CPU smoke (AC-5)

@pytest.fixture(scope="module")
def cached(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("mem")
    data = tmp / "data"
    for i, c in enumerate(TRAIN):
        write_case(data, c, seed=i, shape=(24, 24, 24))
    splits = tmp / "splits.csv"
    write_splits(splits, [(c, "train", 0) for c in TRAIN])
    cdir = tmp / "cache"
    assert preprocess.main(["--cache-dir", str(cdir), "--data-dir", str(data),
                            "--splits-csv", str(splits), "--splits", "train"]) == 0
    return cdir


def opts(steps=3):
    return {"steps": steps, "window_start": 2, "infer_shape": (36, 36, 36), "workers": 0}


def test_measure_one_tiny_combination_on_cpu(cached):
    cfg = load_config(FOLDER / "config.toml")
    r = memory_test.measure(cfg, 32, "amp", cached, TRAIN, torch.device("cpu"), opts())
    assert set(memory_test.FIELDS) <= set(r)
    assert r["oom"] is False and r["n_nonfinite"] == 0 and r["n_skipped_51_200"] == 0
    assert r["s_per_iter"] > 0 and r["data_wait_s"] >= 0
    assert 0 < r["grad_norm_median"] <= r["grad_norm_p95"] <= r["grad_norm_max"]
    for k in ("infer_fp32_single_s", "infer_fp32_tta_s", "infer_fp16_single_s",
              "infer_fp16_tta_s"):
        assert r[k] > 0
    assert r["train_peak_reserved_mib"] is None and r["smi_used_mib"]["train"] is None  # CPU
    assert r["fits"] is False and r["stable"] is True


def test_short_run_has_no_window(cached):
    cfg = load_config(FOLDER / "config.toml")
    o = dict(opts(steps=1), window_start=51)
    r = memory_test.measure(cfg, 32, "fp32", cached, TRAIN, torch.device("cpu"), o)
    assert r["s_per_iter"] is None and r["grad_norm_p95"] is None


def test_measure_refuses_no_cases(cached):
    cfg = load_config(FOLDER / "config.toml")
    with pytest.raises(ValueError, match="no cached train cases"):
        memory_test.measure(cfg, 16, "amp", cached, [], torch.device("cpu"), opts())


def test_full_run_writes_json_and_csv(cached, tmp_path, monkeypatch, capsys):
    cfg = load_config(FOLDER / "config.toml")

    measured = []

    def in_process(args, patch, precision, path):  # the child, without a subprocess
        if not measured:  # measure once; this test checks the files and the order
            measured.append(memory_test.measure(cfg, 32, "amp", cached, TRAIN,
                                                torch.device("cpu"), opts()))
        return dict(measured[0], patch=patch, precision=precision)

    monkeypatch.setattr(memory_test, "run_child", in_process)
    out = tmp_path / "out"
    code = memory_test.main(["--cache-dir", str(cached), "--out", str(out), *HOOKS,
                             "--patches", "48,32"])
    assert code == 1  # CPU: no GPU memory measured, so nothing fits
    assert capsys.readouterr().out.strip().endswith("FAIL: no candidate fits 4 GB")
    (run_dir,) = out.iterdir()
    res = json.loads((run_dir / "memory_test.json").read_text())
    assert [(c["patch"], c["precision"]) for c in res["combinations"]] == [
        (32, "amp"), (32, "fp32"), (48, "amp"), (48, "fp32")]  # smallest patch first
    assert res["n_params"] == 4_810_074 and res["seconds_per_case"] > 0
    assert res["config_hash"] and res["cache_hash"] and res["n_train_cases"] == 3
    for k in ("chosen_patch", "chosen_precision", "fallback_patches", "reason",
              "grad_clip_suggested", "projected_laptop_hours", "gpu", "driver", "git_commit",
              "pass"):
        assert k in res
    rows = list(csv.DictReader(open(run_dir / "memory_test.csv")))
    assert len(rows) == 4 and tuple(rows[0]) == memory_test.CSV_COLUMNS


def test_timing_only_runs_one_real_child(cached, tmp_path, capsys):
    out = tmp_path / "out"
    code = memory_test.main(["--cache-dir", str(cached), "--out", str(out), *HOOKS,
                             "--timing-only", "--patch", "32", "--precision", "fp32"])
    assert code == 0, capsys.readouterr().out
    (run_dir,) = out.iterdir()
    t = json.loads((run_dir / "timing.json").read_text())
    assert (t["patch"], t["precision"]) == (32, "fp32") and t["error"] is None
    assert t["s_per_iter"] > 0 and t["val_s"] == pytest.approx(168 * t["infer_fp32_single_s"])
    assert t["seconds_per_case"] > 0 and t["config_hash"]
    assert not (run_dir / "memory_test.json").exists()


def test_timing_only_needs_patch_and_precision(cached, tmp_path):
    assert memory_test.main(["--cache-dir", str(cached), "--out", str(tmp_path),
                             "--timing-only"]) == 2


def test_missing_cache_refused(tmp_path, capsys):
    assert memory_test.main(["--cache-dir", str(tmp_path / "none"), "--out",
                             str(tmp_path / "out")]) == 2
    assert "FAIL" in capsys.readouterr().out
    assert not (tmp_path / "out").exists()


def test_child_error_is_recorded_not_raised(cached, tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("cuDNN error")

    monkeypatch.setattr(memory_test, "measure", boom)
    path = tmp_path / "r.json"
    assert memory_test.main(["--one", "16", "amp", "--result", str(path), "--cache-dir",
                             str(cached), *HOOKS]) == 0
    r = json.loads(path.read_text())
    assert r["error"] == "RuntimeError: cuDNN error" and r["fits"] is False


def test_dead_child_is_recorded(tmp_path, monkeypatch):
    monkeypatch.setattr(memory_test.subprocess, "run",
                        lambda *a, **k: subprocess.CompletedProcess(a, -9))
    args = memory_test.parse(HOOKS)
    r = memory_test.run_child(args, 16, "amp", tmp_path / "none.json")
    assert r["error"] == "child exited -9 without a result"
    assert r["fits"] is False and r["stable"] is False


# ------------------------------------------------------------------ errors are never "no fit"

@pytest.mark.parametrize(("msg", "want"), [
    ("CUDA error: out of memory", True),
    ("CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling cublasCreate(handle)", True),
    ("Unable to find a valid cuDNN algorithm to run convolution", True),
    ("cuDNN error: CUDNN_STATUS_INTERNAL_ERROR", False),
])
def test_is_oom(msg, want):
    assert memory_test.is_oom(RuntimeError(msg)) is want
    assert memory_test.is_oom(ValueError("out of memory")) is False


def test_runtime_oom_in_training_is_an_oom(cached, monkeypatch):
    def oom(self, b):
        raise RuntimeError("CUDA error: out of memory")

    monkeypatch.setattr(memory_test.Trainer, "step", oom)
    cfg = load_config(FOLDER / "config.toml")
    r = memory_test.measure(cfg, 32, "amp", cached, TRAIN, torch.device("cpu"), opts())
    assert (r["oom"], r["oom_phase"], r["fits"], r["stable"]) == (True, "train", False, False)
    assert r["infer_fp32_single_s"] is None  # inference skipped after a training OOM


def test_other_runtime_error_is_raised(cached, monkeypatch):
    def broken(self, b):
        raise RuntimeError("cuDNN error: CUDNN_STATUS_INTERNAL_ERROR")

    monkeypatch.setattr(memory_test.Trainer, "step", broken)
    cfg = load_config(FOLDER / "config.toml")
    with pytest.raises(RuntimeError, match="INTERNAL_ERROR"):
        memory_test.measure(cfg, 32, "amp", cached, TRAIN, torch.device("cpu"), opts())


def test_an_errored_combination_fails_the_whole_test(cached, tmp_path, monkeypatch, capsys):
    good = row(64, "amp", train=1000, infer=1000)

    def fake(args, patch, precision, path):
        if (patch, precision) == (48, "fp32"):
            r = dict.fromkeys(memory_test.FIELDS)
            r.update(patch=patch, precision=precision, fits=False, stable=False,
                     error="RuntimeError: cuDNN error")
            return r
        return dict(good, patch=patch, precision=precision)

    monkeypatch.setattr(memory_test, "run_child", fake)
    out = tmp_path / "out"
    code = memory_test.main(["--cache-dir", str(cached), "--out", str(out), *HOOKS,
                             "--patches", "32,48"])
    assert code == 1  # although 48 amp fits and is stable
    assert capsys.readouterr().out.strip().splitlines()[-1] == (
        "FAIL: 48-fp32 errored: RuntimeError: cuDNN error")
    (run_dir,) = out.iterdir()
    res = json.loads((run_dir / "memory_test.json").read_text())
    assert res["pass"] is False and res["chosen_patch"] == 48  # kept, but not a PASS


def test_smi_fields_parse_one_by_one(monkeypatch):
    out = "1234, [N/A], 1200, 580.178\n"
    monkeypatch.setattr(memory_test.subprocess, "run",
                        lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout=out))
    assert memory_test.smi_sample() == (1234.0, None, 1200.0, "580.178")

    def missing(*a, **k):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(memory_test.subprocess, "run", missing)
    assert memory_test.smi_sample() == (None, None, None, None)


def test_config_matches_the_committed_laptop_memory_test():
    """Spec 0004, AC-6 and AC-9: the config's patch, amp, clip and roi come from the one
    authority, memory_test.laptop.json (train.py checks this again before training)."""
    mt = json.loads((FOLDER / "memory_test.laptop.json").read_text())
    t, inf = (load_config(FOLDER / "config.toml")[k] for k in ("train", "infer"))
    assert mt["pass"] is True
    assert t["patch"] == [mt["chosen_patch"]] * 3 == inf["roi"]
    assert t["amp"] is (mt["chosen_precision"] == "amp")
    assert t["grad_clip"] == mt["grad_clip_suggested"] > 0
