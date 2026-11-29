"""BraTS 2023 GLI: the one channel order, label to region mapping, case selection, preprocessing.

Spec 0002 (ported from qarar-research 62caa5e, common/data.py, with our names). Channel order and
labels are for BraTS 2023 GLI only. The label set {0, 1, 2, 3} is checked against OUR audit
(seg_labels column of results/0000-data-audit/cases.csv) before data/DATA.md records it.
"""
import csv
import os
import re
import warnings
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from monai.transforms import (
    Compose,
    MapTransform,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandomizableTransform,
    SpatialPadd,
    Transform,
)

REPO = Path(__file__).resolve().parents[2]
# model channel order, fixed; files are matched by suffix name, never by position
MODALITIES = ("T1n", "T1c", "T2w", "T2f")
SUFFIX = {"T1n": "t1n", "T1c": "t1c", "T2w": "t2w", "T2f": "t2f"}
SEG_SUFFIX = "seg"
# BraTS 2023 GLI labels: 1 NCR (necrotic core), 2 ED (oedema), 3 ET (enhancing tumour)
REGIONS = ("WT", "TC", "ET")
REGION_LABELS = {"WT": (1, 2, 3), "TC": (1, 3), "ET": (3,)}
# every value a seg may hold (0 background); anything else raises in load_case
ALLOWED_LABELS = frozenset({0, 1, 2, 3})
# BraTS-GLI-<5 digit patient>-<3 digit timepoint>
BRATS_ID_RE = re.compile(r"^BraTS-GLI-(\d{5})-(\d{3})$")
SPLITS = ("train", "val", "test")
DEV_SPLITS = ("train", "val")
STD_EPS = 1e-8


def env_value(key):
    """One key from the environment, else from the repo's local .env (stdlib only)."""
    if os.environ.get(key):
        return os.environ[key]
    env_file = REPO / ".env"
    if not env_file.is_file():
        return None
    for line in env_file.read_text().splitlines():
        name, sep, value = line.partition("=")
        if sep and name.strip() == key:
            return value.strip().strip('"').strip("'") or None
    return None


def brats_data_dir():
    """BRATS_DATA_DIR as a Path, or None when it is not set."""
    v = env_value("BRATS_DATA_DIR")
    return Path(v) if v else None


def assert_writable_output(path, data_dir=None):
    """Raise ValueError if `path` lies inside the read-only raw data folder.

    data_dir None means BRATS_DATA_DIR. Every script calls this before it writes anything.
    """
    data_dir = brats_data_dir() if data_dir is None else Path(data_dir)
    if data_dir is None:
        return
    p, d = Path(path).resolve(), Path(data_dir).resolve()
    if p == d or d in p.parents:
        raise ValueError(f"refusing to write {p}: it is inside the read-only data folder {d}")


def label_to_regions(label):
    """Integer label (X, Y, Z) to region masks (3, X, Y, Z) in REGIONS order, uint8."""
    return np.stack([np.isin(label, REGION_LABELS[r]) for r in REGIONS]).astype(np.uint8)


def parse_case_id(case_id):
    """BraTS-GLI-00002-001 -> ('00002', 1). Any other string raises ValueError."""
    m = BRATS_ID_RE.match(case_id)
    if not m:
        raise ValueError(f"not a BraTS 2023 GLI case ID: {case_id!r}")
    return m.group(1), int(m.group(2))


def patient_of(case_id):
    """BraTS-GLI-00002-001 -> '00002'. Any other string raises ValueError."""
    return parse_case_id(case_id)[0]


def _read_splits(splits_csv):
    with open(splits_csv, newline="") as f:
        return list(csv.DictReader(f))


def split_cases(splits_csv, split, timepoints=None):
    """Sorted case IDs of one split of splits.csv. timepoints None means all timepoints."""
    assert split in SPLITS, split
    return sorted(r["case_id"] for r in _read_splits(splits_csv) if r["split"] == split
                  and (timepoints is None or int(r["timepoint"]) in timepoints))


def select_cases(splits_csv, n_train, n_val, timepoint=0):
    """First N patients by sorted patient ID per dev split, one case each. Returns (train, val).

    Deterministic, not random: for the tracer and pilot runs only, never the reported experiments.
    """
    rows = _read_splits(splits_csv)
    keep = [r for r in rows if int(r["timepoint"]) == timepoint]

    def first(split, n):
        picked = sorted((r for r in keep if r["split"] == split), key=lambda r: r["patient_id"])[:n]
        assert len(picked) == n, f"split {split}: wanted {n} patients, found {len(picked)}"
        assert len({r["patient_id"] for r in picked}) == n, f"split {split}: a patient twice"
        return [r["case_id"] for r in picked]

    train, val = first("train", n_train), first("val", n_val)
    split_of = {r["case_id"]: r["split"] for r in rows}
    assert all(split_of[c] != "test" for c in train + val), "a test case was selected"
    assert not {patient_of(c) for c in train} & {patient_of(c) for c in val}, "patient overlap"
    return train, val


def case_paths(data_dir, case_id):
    """{modality or 'seg': path}, matched by file suffix. Only *.nii.gz files count."""
    folder = Path(data_dir) / case_id
    by_suffix = {}
    if folder.is_dir():
        for p in folder.iterdir():
            if p.is_file() and p.name.startswith(case_id + "-") and p.name.endswith(".nii.gz"):
                by_suffix[p.name[len(case_id) + 1:-len(".nii.gz")]] = p
    out = {m: by_suffix[SUFFIX[m]] for m in MODALITIES if SUFFIX[m] in by_suffix}
    if SEG_SUFFIX in by_suffix:
        out["seg"] = by_suffix[SEG_SUFFIX]
    return out


def check_inputs(data_dir, case_ids):
    """Every expected file that is missing, as 'case: name' strings (empty list = all present)."""
    missing = []
    for c in case_ids:
        have = case_paths(data_dir, c)
        for key in (*MODALITIES, "seg"):
            if key not in have:
                suffix = SUFFIX.get(key, SEG_SUFFIX)
                missing.append(f"{c}: {c}-{suffix}.nii.gz")
    return missing


def crop_box(image):
    """Bounding box of voxels != 0 in any channel of a raw (C, X, Y, Z) stack, margin 0."""
    nz = np.argwhere(np.any(image != 0, axis=0))
    if len(nz) == 0:
        return tuple(slice(0, s) for s in image.shape[1:])
    lo, hi = nz.min(0), nz.max(0) + 1
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi, strict=True))


def normalise(image, low_pct=0.0, high_pct=100.0, name=""):
    """Per channel: mask = raw != 0, z-score over the mask, outside = 0.

    Our S2 protocol is plain z-score (low 0, high 100 = no clipping). Other percentiles clip the
    masked values first; that option is kept from the sibling but is off unless a spec turns it on.
    An empty channel or one with std below 1e-8 stays all 0 and logs a warning.
    """
    out = np.zeros_like(image, dtype=np.float32)
    for c in range(image.shape[0]):
        x = image[c].astype(np.float32)
        mask = x != 0
        if not mask.any():
            warnings.warn(f"{name} channel {MODALITIES[c]}: no nonzero voxels, left at 0",
                          stacklevel=2)
            continue
        v = x[mask]
        if (low_pct, high_pct) != (0.0, 100.0):
            lo, hi = np.percentile(v, [low_pct, high_pct])
            v = np.clip(v, lo, hi)
        std = v.std()
        if std < STD_EPS:
            warnings.warn(f"{name} channel {MODALITIES[c]}: std {std:.2e} below {STD_EPS}, "
                          "left at 0", stacklevel=2)
            continue
        out[c][mask] = (v - v.mean()) / std
    return out


def load_case(paths):
    """Raw float32 (4, X, Y, Z) stack in MODALITIES order, int16 label, spacing from seg header."""
    image = np.stack([np.asarray(nib.load(paths[m]).dataobj, dtype=np.float32)
                      for m in MODALITIES])
    seg = nib.load(paths["seg"])
    raw = np.asarray(seg.dataobj)
    # by value, not dtype: a scaled NIfTI loads integer labels as float
    values = np.unique(raw)
    bad = values[(values != np.round(values)) | ~np.isin(values, list(ALLOWED_LABELS))]
    if bad.size:
        case = Path(paths["seg"]).parent.name
        raise ValueError(f"{case}: label values outside {sorted(ALLOWED_LABELS)}: "
                         f"{sorted(bad.tolist())}")
    label = raw.astype(np.int16)
    pixdim = tuple(float(z) for z in seg.header.get_zooms()[:3])
    return image, label, pixdim


class Preprocess(Transform):
    """{'case_id', 'paths'} -> cropped, normalised image, 3 region label, 1 channel WT mask, pixdim.

    Deterministic, so a CacheDataset may cache its output.
    """

    def __init__(self, low_pct=0.0, high_pct=100.0):
        self.low_pct, self.high_pct = low_pct, high_pct

    def __call__(self, d):
        image, label, pixdim = load_case(d["paths"])
        box = crop_box(image)
        n_label = int(np.count_nonzero(label))
        image, label = image[(slice(None), *box)], label[box]
        assert int(np.count_nonzero(label)) == n_label, f"{d['case_id']}: crop cut tumour voxels"
        return {
            "case_id": d["case_id"],
            "image": normalise(image, self.low_pct, self.high_pct, d["case_id"]),
            "label": label_to_regions(label),
            "wt": (label > 0)[None].astype(np.uint8),
            "pixdim": np.array(pixdim, dtype=np.float32),
        }


def items(data_dir, case_ids):
    return [{"case_id": c, "paths": case_paths(data_dir, c)} for c in case_ids]


class CachedCase(Transform):
    """{'case_id', 'npz'} -> the keys of Preprocess, read from the float16 cache (cache.py)."""

    def __call__(self, d):
        with np.load(d["npz"]) as z:
            image, label, spacing = z["image"], z["label"], z["spacing"]
        return {
            "case_id": d["case_id"],
            "image": image.astype(np.float32),
            "label": label_to_regions(label).astype(np.float32),
            "wt": (label > 0)[None].astype(np.uint8),
            "pixdim": spacing.astype(np.float32),
        }


class RandBrainIntensityd(RandomizableTransform, MapTransform):
    """Per channel c: x * (1 + s_c) + o_c on voxels where x != 0, with s_c and o_c uniform in
    [-scale, scale] and [-shift, shift]. Training augmentation only, never at test time.

    Background (0, including SpatialPadd padding) stays exactly 0. Draws only from self.R, so the
    MONAI DataLoader seeds it per worker.
    """

    def __init__(self, keys, scale, shift, prob=1.0):
        MapTransform.__init__(self, keys)
        RandomizableTransform.__init__(self, prob)
        self.scale, self.shift = scale, shift

    def randomize(self, n):
        super().randomize(None)
        self.s = self.R.uniform(-self.scale, self.scale, n)
        self.o = self.R.uniform(-self.shift, self.shift, n)

    def __call__(self, data):
        d = dict(data)
        for key in self.key_iterator(d):
            x = d[key]
            self.randomize(x.shape[0])
            if not self._do_transform:
                continue
            out = x.clone() if isinstance(x, torch.Tensor) else x.copy()
            for c in range(x.shape[0]):
                brain = x[c] != 0  # the same per channel mask normalise() builds
                out[c][brain] = x[c][brain] * (1 + float(self.s[c])) + float(self.o[c])
            d[key] = out
        return d


def cached_items(cache_dir, case_ids):
    return [{"case_id": c, "npz": str(Path(cache_dir) / f"{c}.npz")} for c in case_ids]


def cached_eval_transforms(cfg):
    return Compose([CachedCase()])


def cached_train_transforms(cfg):
    t = cfg["train"]
    keys = ["image", "label", "wt"]
    return Compose([
        CachedCase(),
        SpatialPadd(keys=keys, spatial_size=t["patch"], value=0),
        # label_key is the 1 channel WT mask (MONAI treats channel 0 of a multichannel label as
        # background)
        RandCropByPosNegLabeld(keys=keys, label_key="wt", spatial_size=t["patch"],
                               pos=t["pos"], neg=t["neg"], num_samples=1,
                               image_key="image", image_threshold=0),
        # the same flip for image, label and wt, one coin per axis
        *(RandFlipd(keys=keys, prob=t["flip_p"], spatial_axis=a) for a in range(3)),
        RandBrainIntensityd(keys="image", scale=t["intensity_scale"],
                            shift=t["intensity_shift"]),
    ])


def _pct(cfg):
    p = cfg.get("preprocess", {})
    return p.get("clip_low_pct", 0.0), p.get("clip_high_pct", 100.0)


def eval_transforms(cfg):
    return Compose([Preprocess(*_pct(cfg))])


def train_transforms(cfg):
    t = cfg["train"]
    keys = ["image", "label", "wt"]
    return Compose([
        Preprocess(*_pct(cfg)),
        SpatialPadd(keys=keys, spatial_size=t["patch"], value=0),
        RandCropByPosNegLabeld(keys=keys, label_key="wt", spatial_size=t["patch"],
                               pos=t["pos"], neg=t["neg"], num_samples=1,
                               image_key="image", image_threshold=0),
    ])
