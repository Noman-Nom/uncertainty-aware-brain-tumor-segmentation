"""The preprocessed float16 disk cache (spec 0002; from qarar-research 62caa5e, common/cache.py).

One uncompressed <case_id>.npz per case, plus manifest.csv (one row per case) and cache.json (one
per cache dir). Every file is written to a temp name and renamed, so a crash never leaves a half
file. The cache never lives inside BRATS_DATA_DIR (assert_writable_output).
"""
import copy
import csv
import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from common.data import DEV_SPLITS, REPO, assert_writable_output, crop_box, load_case, normalise
from common.runlog import config_hash

# raise by hand whenever the preprocessing code changes its output
PREPROCESS_VERSION = 1
MANIFEST_COLUMNS = ("case_id", "patient_id", "split", "timepoint", "shape_d", "shape_h",
                    "shape_w", "sha256", "preprocess_hash")


def repo_path(p):
    """A config path: relative paths are from the repo root, absolute paths stay as they are."""
    return REPO / p


def cache_dir(cfg):
    return repo_path(cfg["data"]["cache_dir"])


def with_cache_dir(cfg, override):
    """A copy of cfg with [data] cache_dir set to override (a --cache-dir flag), or cfg itself
    when override is None. Use the copy for the cache guard only, never for config_hash: runs
    record the cache hash, not the path (spec 0004, AC-1), so Kaggle and the laptop hash alike."""
    if override is None:
        return cfg
    out = copy.deepcopy(cfg)
    out["data"]["cache_dir"] = str(override)
    return out


def preprocess_hash(cfg):
    """Only [preprocess] and the code version invalidate the cache, never training settings."""
    return config_hash({"preprocess": cfg["preprocess"], "version": PREPROCESS_VERSION})


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def preprocess_case(paths, low_pct=0.0, high_pct=100.0, case_id=""):
    """Raw NIfTI -> (image float32 (4, D, H, W) cropped and normalised, label uint8 (D, H, W) raw
    values cropped, spacing float32 (3,), crop box int (3, 2))."""
    image, label, pixdim = load_case(paths)
    box = crop_box(image)
    n_label = int(np.count_nonzero(label))
    image, label = image[(slice(None), *box)], label[box]
    assert int(np.count_nonzero(label)) == n_label, f"{case_id}: crop cut tumour voxels"
    return (normalise(image, low_pct, high_pct, case_id), label.astype(np.uint8),
            np.array(pixdim, dtype=np.float32), np.array([[s.start, s.stop] for s in box]))


def write_case(cdir, case_id, image, label, spacing, box):
    """Write <case_id>.npz (image as float16) through a temp file. Returns its sha256."""
    path = Path(cdir) / f"{case_id}.npz"
    assert_writable_output(path)
    tmp = path.with_suffix(".npz.tmp")
    with open(tmp, "wb") as f:
        np.savez(f, image=image.astype(np.float16), label=label, spacing=spacing, crop_box=box)
    os.replace(tmp, path)
    return sha256_file(path)


def read_manifest(cdir):
    """{case_id: row} of manifest.csv, empty if there is none."""
    path = Path(cdir) / "manifest.csv"
    if not path.is_file():
        return {}
    with open(path, newline="") as f:
        return {r["case_id"]: r for r in csv.DictReader(f)}


def read_cache_json(cdir):
    path = Path(cdir) / "cache.json"
    return json.loads(path.read_text()) if path.is_file() else None


def _replace_text(path, text):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def write_manifest(cdir, manifest, info):
    """Rewrite manifest.csv, then cache.json (n_cases and splits recomputed from the manifest)."""
    cdir = Path(cdir)
    assert_writable_output(cdir)
    tmp = cdir / "manifest.csv.tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        w.writeheader()
        for case_id in sorted(manifest):
            w.writerow(manifest[case_id])
    os.replace(tmp, cdir / "manifest.csv")
    info = dict(info, n_cases=len(manifest),
                splits=sorted({r["split"] for r in manifest.values()}),
                updated_utc=datetime.now(UTC).isoformat(timespec="seconds"))
    _replace_text(cdir / "cache.json", json.dumps(info, indent=2))
    return info


def check_cache(cfg, case_ids, allowed_splits=DEV_SPLITS):
    """The guard a script runs before any GPU work. Returns error strings (empty = ok).

    cache.json present with this config's preprocess_hash, every case in the manifest with its
    file present, and every case in an allowed split (development: train or val, never test).
    """
    cdir = cache_dir(cfg)
    info = read_cache_json(cdir)
    if info is None:
        return [f"no cache.json in {cdir}; run the preprocessing script first"]
    want = preprocess_hash(cfg)
    if info["preprocess_hash"] != want:
        return [(f"cache {cdir} has preprocess hash {info['preprocess_hash'][:12]}, "
                 f"config needs {want[:12]}")]
    manifest = read_manifest(cdir)
    errors = []
    for c in case_ids:
        row = manifest.get(c)
        if row is None or not (cdir / f"{c}.npz").is_file():
            errors.append(f"{c}: not in the cache")
        elif row["split"] not in allowed_splits:
            errors.append(f"{c}: split {row['split']!r} not allowed here "
                          f"({', '.join(allowed_splits)})")
    return errors
