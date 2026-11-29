"""preprocess.py of the baseline (spec 0004, AC-1) on a synthetic raw folder, CPU only."""
import importlib
import json
import sys
from collections import namedtuple

import numpy as np
import pytest
from common import cache
from common.runlog import load_config
from conftest import REPO, write_case, write_splits

FOLDER = REPO / "experiments" / "0003-baseline"
sys.path.insert(0, str(FOLDER))
preprocess = importlib.import_module("preprocess")

TRAIN = [f"BraTS-GLI-0001{i}-000" for i in range(7)]
VAL = ["BraTS-GLI-00020-000", "BraTS-GLI-00020-001"]
TEST = "BraTS-GLI-00030-000"


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("raw")
    data = tmp / "data"
    for i, c in enumerate(TRAIN + VAL + [TEST]):
        write_case(data, c, seed=i, shape=(24, 24, 24))
    splits = tmp / "splits.csv"
    write_splits(splits, [(c, "train", 0) for c in TRAIN]
                 + [(VAL[0], "val", 0), (VAL[1], "val", 1), (TEST, "test", 0)])
    return data, splits


@pytest.fixture
def run(raw, tmp_path):
    data, splits = raw
    cdir = tmp_path / "cache"

    def go(*extra):
        return preprocess.main(["--cache-dir", str(cdir), "--data-dir", str(data),
                                "--splits-csv", str(splits), *extra])

    go.cdir = cdir
    return go


def test_default_caches_every_train_and_val_case(run):
    assert run() == 0
    m = cache.read_manifest(run.cdir)
    assert sorted(m) == sorted(TRAIN + VAL)
    assert {m[c]["split"] for c in TRAIN} == {"train"} and m[VAL[1]]["timepoint"] == "1"
    info = cache.read_cache_json(run.cdir)
    cfg = load_config(FOLDER / "config.toml")
    assert info["preprocess_hash"] == cache.preprocess_hash(cfg)
    assert info["n_cases"] == 9 and info["splits"] == ["train", "val"]
    assert info["seconds_per_case"] > 0
    for k in ("preprocess_version", "preprocess", "git_commit", "splits_sha256",
              "created_utc", "updated_utc"):
        assert k in info
    with np.load(run.cdir / f"{TRAIN[0]}.npz") as z:
        assert z["image"].dtype == np.float16 and z["label"].dtype == np.uint8
    # the guard every later script runs, through the --cache-dir copy
    ccfg = cache.with_cache_dir(cfg, run.cdir)
    assert cache.check_cache(ccfg, TRAIN, allowed_splits=("train",)) == []
    assert cache.check_cache(ccfg, VAL, allowed_splits=("train",))  # val refused there


def test_with_cache_dir_leaves_the_config_alone(tmp_path):
    cfg = load_config(FOLDER / "config.toml")
    out = cache.with_cache_dir(cfg, tmp_path)
    assert out["data"]["cache_dir"] == str(tmp_path)
    assert cfg["data"]["cache_dir"] == "data/processed/0003-baseline"
    assert cache.with_cache_dir(cfg, None) is cfg


def test_limit_takes_the_first_sorted_cases_of_each_split(run):
    assert run("--splits", "train", "--limit", "3") == 0
    assert sorted(cache.read_manifest(run.cdir)) == sorted(TRAIN)[:3]
    assert run("--splits", "train,val", "--limit", "1") == 0  # adds VAL[0] only
    assert sorted(cache.read_manifest(run.cdir)) == sorted(TRAIN[:3] + VAL[:1])


@pytest.mark.parametrize("splits", ["test", "train,test", "val, test"])
def test_test_split_refused(run, splits, capsys):
    assert run("--splits", splits) == 2
    assert "test split is never cached" in capsys.readouterr().out
    assert not run.cdir.exists()


def test_unknown_split_refused(run):
    assert run("--splits", "training") == 2


def test_rerun_skips_cached_and_rewrites_tampered(run):
    assert run("--splits", "train", "--limit", "2") == 0
    a, b = (run.cdir / f"{c}.npz" for c in sorted(TRAIN)[:2])
    mtime_a = a.stat().st_mtime_ns
    b.write_bytes(b"broken")
    assert run("--splits", "train", "--limit", "2") == 0
    assert a.stat().st_mtime_ns == mtime_a  # skipped
    assert cache.sha256_file(b) == cache.read_manifest(run.cdir)[b.stem]["sha256"]


def test_other_cache_hash_refused(run):
    run.cdir.mkdir()
    (run.cdir / "cache.json").write_text(json.dumps({"preprocess_hash": "0" * 64}))
    assert run() == 2
    assert run("--verify") == 2


def test_disk_space_projection_stops_after_five(run, monkeypatch, capsys):
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(preprocess.shutil, "disk_usage", lambda p: usage(1, 1, 0))
    assert run("--splits", "train") == 2
    out = capsys.readouterr().out
    assert "GiB" in out and "free" in out
    assert len(cache.read_manifest(run.cdir)) == 5  # what was written is kept


def test_verify_passes_then_catches_changes(run):
    assert run("--splits", "train", "--limit", "3") == 0
    assert run("--verify") == 0
    first = sorted(TRAIN)[0]
    path = run.cdir / f"{first}.npz"
    with np.load(path) as z:
        d = dict(z)
    d["image"] = (d["image"].astype(np.float32) + 0.05).astype(np.float16)
    np.savez(path, **d)
    assert run("--verify") == 1  # sha256 differs from the manifest
    m = cache.read_manifest(run.cdir)
    m[first]["sha256"] = cache.sha256_file(path)
    cache.write_manifest(run.cdir, m, cache.read_cache_json(run.cdir))
    assert run("--verify") == 1  # sha256 matches, but the recomputed image does not


def test_missing_data_dir(run, monkeypatch, raw):
    monkeypatch.setattr(preprocess, "brats_data_dir", lambda: None)
    assert preprocess.main(["--cache-dir", str(run.cdir), "--splits-csv", str(raw[1])]) == 2
