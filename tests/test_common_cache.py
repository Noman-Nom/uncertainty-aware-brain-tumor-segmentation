"""Spec 0002, AC-6: the float16 cache round-trips a case; check_cache refuses the test split."""
import numpy as np
import pytest
from common import cache
from common.data import cached_eval_transforms, cached_items, case_paths


@pytest.fixture
def cfg(tmp_path):
    return {"data": {"cache_dir": str(tmp_path / "cache")}, "preprocess": {}}


def fill(cfg, data, cases_by_split):
    cdir = cache.cache_dir(cfg)
    cdir.mkdir()
    manifest = {}
    for split, cases in cases_by_split.items():
        for c in cases:
            image, label, spacing, box = cache.preprocess_case(case_paths(data, c), case_id=c)
            sha = cache.write_case(cdir, c, image, label, spacing, box)
            manifest[c] = {"case_id": c, "patient_id": c.split("-")[2], "split": split,
                           "timepoint": 0, "shape_d": image.shape[1], "shape_h": image.shape[2],
                           "shape_w": image.shape[3], "sha256": sha,
                           "preprocess_hash": cache.preprocess_hash(cfg)}
    cache.write_manifest(cdir, manifest, {"preprocess_hash": cache.preprocess_hash(cfg)})
    return cdir


def test_round_trip_one_case(cfg, synthetic_cases):
    data, _, train, _ = synthetic_cases
    cdir = fill(cfg, data, {"train": train[:1]})
    image, label, spacing, _ = cache.preprocess_case(case_paths(data, train[0]))
    (d,) = [cached_eval_transforms(cfg)(i) for i in cached_items(cdir, train[:1])]
    np.testing.assert_allclose(d["image"], image, atol=1e-2)  # float16 storage
    assert d["label"].shape == (3, *label.shape)
    assert int(d["wt"].sum()) == int((label > 0).sum())
    assert tuple(d["pixdim"]) == tuple(spacing)
    assert cache.read_manifest(cdir)[train[0]]["sha256"] == cache.sha256_file(
        cdir / f"{train[0]}.npz")
    assert cache.read_cache_json(cdir)["n_cases"] == 1


def test_check_cache_refuses_a_test_case(cfg, synthetic_cases):
    data, _, train, val = synthetic_cases
    fill(cfg, data, {"train": train[:1], "test": val})
    assert cache.check_cache(cfg, train[:1]) == []
    (err,) = cache.check_cache(cfg, val)
    assert "split 'test' not allowed" in err
    assert cache.check_cache(cfg, ["BraTS-GLI-00099-000"]) == [
        "BraTS-GLI-00099-000: not in the cache"]


def test_check_cache_refuses_another_preprocess_hash(cfg, synthetic_cases):
    data, _, train, _ = synthetic_cases
    fill(cfg, data, {"train": train[:1]})
    other = dict(cfg, preprocess={"clip_low_pct": 0.5})
    (err,) = cache.check_cache(other, train[:1])
    assert "preprocess hash" in err


def test_no_cache_json(cfg):
    (err,) = cache.check_cache(cfg, [])
    assert "no cache.json" in err


def test_raw_and_cached_train_paths_match(cfg, synthetic_cases):
    """Review 2026-11-29: one training recipe. Same seed gives the same keys, dtypes and shapes
    on the raw path (Preprocess) and the cached path (CachedCase)."""
    from common.data import cached_train_transforms, items, train_transforms
    data, _, train, _ = synthetic_cases
    cdir = fill(cfg, data, {"train": train[:1]})
    cfg["train"] = {"patch": [16, 16, 16], "pos": 1, "neg": 1, "flip_p": 0.5,
                    "intensity_scale": 0.1, "intensity_shift": 0.1}
    raw_t, cached_t = train_transforms(cfg), cached_train_transforms(cfg)
    raw_t.set_random_state(seed=0)
    cached_t.set_random_state(seed=0)
    (raw,) = raw_t(items(data, train[:1])[0])
    (cached,) = cached_t(cached_items(cdir, train[:1])[0])
    assert [t.__class__ for t in raw_t.transforms[1:]] == [
        t.__class__ for t in cached_t.transforms[1:]]
    for k in ("image", "label", "wt"):
        assert raw[k].dtype == cached[k].dtype, k
        assert tuple(raw[k].shape) == tuple(cached[k].shape), k
    assert tuple(raw["image"].shape) == (4, 16, 16, 16)
    np.testing.assert_allclose(np.asarray(raw["image"]), np.asarray(cached["image"]), atol=1e-2)
