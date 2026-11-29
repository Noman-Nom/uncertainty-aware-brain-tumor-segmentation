"""Spec 0002, AC-6: run.json keys and status rules, config hash, config copy to TOML."""
import json

import pytest
from common.runlog import (
    RUN_KEYS,
    RunRecord,
    config_hash,
    dump_config,
    load_config,
    load_run,
    versions,
)

CFG = {"seed": 2026, "name": "tracer", "data": {"n": 16, "flag": True, "roi": [96, 96, 96]},
       "train": {"lr": 0.0003, "amp": False}}


def test_run_keys():
    assert RUN_KEYS == ("run_id", "status", "reason", "config_hash", "git_commit", "git_dirty",
                        "seed", "data_dir", "device", "gpu", "versions", "determinism",
                        "wall_time_s")


def test_new_record_has_every_key_and_starts_running(tmp_path):
    RunRecord(tmp_path, extra_keys=("iterations",), defaults={"iterations": 0}, run_id="r1",
              seed=2026)
    rec = load_run(tmp_path)
    assert tuple(rec) == RUN_KEYS + ("iterations",)
    assert rec["status"] == "running" and rec["run_id"] == "r1" and rec["seed"] == 2026
    assert rec["reason"] is None and rec["iterations"] == 0


def test_update_then_write_persists_final_status(tmp_path):
    rec = RunRecord(tmp_path, run_id="r1")
    rec.update(status="failed", reason="non finite loss at iteration 3")
    rec.write()
    out = load_run(tmp_path)
    assert out["status"] == "failed" and out["reason"] == "non finite loss at iteration 3"
    assert not (tmp_path / "run.json.tmp").exists()


def test_unknown_key_is_rejected(tmp_path):
    rec = RunRecord(tmp_path)
    with pytest.raises(AssertionError, match="unknown run.json keys"):
        rec.update(val_dice=0.5)
    with pytest.raises(AssertionError):
        RunRecord(tmp_path, colour="red")


@pytest.mark.parametrize("status", ["running", "ok", "failed", "interrupted"])
def test_statuses_are_accepted(tmp_path, status):
    rec = RunRecord(tmp_path)
    rec.update(status=status)
    assert rec.data["status"] == status


def test_other_status_is_rejected(tmp_path):
    with pytest.raises(AssertionError):
        RunRecord(tmp_path).update(status="done")


def test_config_hash_is_sha256_hex_and_ignores_key_order():
    shuffled = {"train": {"amp": False, "lr": 0.0003}, "data": CFG["data"], "name": "tracer",
                "seed": 2026}
    h = config_hash(CFG)
    assert len(h) == 64 and all(c in "0123456789abcdef" for c in h)
    assert config_hash(shuffled) == h


def test_config_hash_changes_when_a_value_changes():
    changed = json.loads(json.dumps(CFG))
    changed["train"]["lr"] = 0.001
    assert config_hash(changed) != config_hash(CFG)


def test_dump_config_round_trips(tmp_path):
    path = tmp_path / "config.toml"
    dump_config(CFG, path)
    assert load_config(path) == CFG


def test_dump_config_refuses_values_toml_cannot_hold(tmp_path):
    with pytest.raises(TypeError):
        dump_config({"seed": None}, tmp_path / "config.toml")


def test_versions_keys():
    assert set(versions()) == {"python", "torch", "cuda", "cudnn", "monai", "nibabel", "numpy",
                               "pandas", "scipy"}
