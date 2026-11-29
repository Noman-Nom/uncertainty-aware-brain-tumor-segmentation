"""Spec 0002: channel and label mapping, case selection, preprocessing (AC-2, AC-3)."""
import os
import warnings

import nibabel as nib
import numpy as np
import pytest
from common.data import (
    ALLOWED_LABELS,
    MODALITIES,
    REGION_LABELS,
    REGIONS,
    SUFFIX,
    Preprocess,
    case_paths,
    check_inputs,
    crop_box,
    label_to_regions,
    load_case,
    normalise,
    parse_case_id,
    patient_of,
    select_cases,
    split_cases,
)
from conftest import write_case, write_splits


# covers: AC-2. The one mapping, written out so any change to it fails here.
def test_the_one_mapping():
    assert MODALITIES == ("T1n", "T1c", "T2w", "T2f")
    assert SUFFIX == {"T1n": "t1n", "T1c": "t1c", "T2w": "t2w", "T2f": "t2f"}
    assert REGIONS == ("WT", "TC", "ET")
    assert REGION_LABELS == {"WT": (1, 2, 3), "TC": (1, 3), "ET": (3,)}
    assert ALLOWED_LABELS == {0, 1, 2, 3}


# covers: AC-2
def test_label_to_regions():
    wt, tc, et = label_to_regions(np.array([0, 1, 2, 3]))
    assert wt.tolist() == [0, 1, 1, 1]
    assert tc.tolist() == [0, 1, 0, 1]
    assert et.tolist() == [0, 0, 0, 1]


# covers: AC-2. Files written out of order, plus a stray folder named like a file.
def test_channel_order_by_suffix(tmp_path):
    case = "BraTS-GLI-00011-000"
    folder = tmp_path / case
    folder.mkdir()
    (folder / f"{case}-t1n.nii").mkdir()
    value = {"T1n": 1.0, "T1c": 2.0, "T2w": 3.0, "T2f": 4.0}
    for m in ("T2f", "T1c", "T1n", "T2w"):
        nib.save(nib.Nifti1Image(np.full((4, 4, 4), value[m], np.float32), np.eye(4)),
                 folder / f"{case}-{SUFFIX[m]}.nii.gz")
    nib.save(nib.Nifti1Image(np.zeros((4, 4, 4), np.int16), np.eye(4)),
             folder / f"{case}-seg.nii.gz")
    image, _, _ = load_case(case_paths(tmp_path, case))
    assert [float(image[i].mean()) for i in range(4)] == [value[m] for m in MODALITIES]


def test_check_inputs_lists_missing(tmp_path):
    write_case(tmp_path, "BraTS-GLI-00001-000")
    os.remove(tmp_path / "BraTS-GLI-00001-000" / "BraTS-GLI-00001-000-t2w.nii.gz")
    assert check_inputs(tmp_path, ["BraTS-GLI-00001-000"]) == [
        "BraTS-GLI-00001-000: BraTS-GLI-00001-000-t2w.nii.gz"]
    assert len(check_inputs(tmp_path, ["BraTS-GLI-00002-000"])) == 5


# covers: AC-3. S2 protocol: plain z-score over nonzero voxels, background 0.
def test_normalise_zscore_over_nonzero_background_zero():
    rng = np.random.default_rng(0)
    x = np.zeros((4, 10, 10, 10), np.float32)
    x[:, 2:8, 2:8, 2:8] = rng.normal(50, 5, (4, 6, 6, 6))
    x[0, 5, 5, 5] = -3.0  # negatives count as brain
    out = normalise(x)
    mask = x != 0
    assert np.all(out[~mask] == 0)
    for c in range(4):
        assert abs(out[c][mask[c]].mean()) < 1e-5
        assert abs(out[c][mask[c]].std() - 1) < 1e-4


# covers: AC-3. The default does not clip: an outlier keeps its z-score.
def test_normalise_default_does_not_clip():
    x = np.zeros((4, 1, 1, 1001), np.float32)
    x[:, 0, 0, :1000] = np.arange(1, 1001)
    x[:, 0, 0, 1000] = 1e6
    v = x[0, 0, 0]
    np.testing.assert_allclose(normalise(x)[0, 0, 0], (v - v.mean()) / v.std(), rtol=1e-5)


def test_normalise_clips_only_when_asked():
    x = np.zeros((4, 1, 1, 1001), np.float32)
    x[:, 0, 0, :1000] = np.arange(1, 1001)
    x[:, 0, 0, 1000] = 1e6
    v = x[0, 0, 0]
    lo, hi = np.percentile(v, [0.5, 99.5])
    c = np.clip(v, lo, hi)
    np.testing.assert_allclose(normalise(x, 0.5, 99.5)[0, 0, 0], (c - c.mean()) / c.std(),
                               rtol=1e-5, atol=1e-5)


def test_normalise_empty_and_constant_channel_stay_zero():
    x = np.zeros((4, 5, 5, 5), np.float32)
    x[1, 1:4, 1:4, 1:4] = 7.0  # constant
    x[2:, 1:4, 1:4, 1:4] = np.arange(27).reshape(3, 3, 3) + 1
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = normalise(x, name="toy")
    assert np.all(out[0] == 0) and np.all(out[1] == 0)
    assert len(w) == 2 and "no nonzero" in str(w[0].message) and "std" in str(w[1].message)


def test_crop_box_any_channel():
    x = np.zeros((4, 10, 10, 10))
    x[0, 2, 3, 4] = 1
    x[3, 6, 7, 8] = -1
    assert crop_box(x) == (slice(2, 7), slice(3, 8), slice(4, 9))


def test_preprocess_crops_and_keeps_every_tumour_voxel(tmp_path):
    case = "BraTS-GLI-00001-000"
    label = write_case(tmp_path, case)
    d = Preprocess()({"case_id": case, "paths": case_paths(tmp_path, case)})
    assert d["image"].shape == (4, 29, 29, 29)  # the r < 15 ball
    assert d["label"].shape == (3, 29, 29, 29)
    assert int(d["wt"].sum()) == int(d["label"][0].sum()) == int((label > 0).sum())
    assert d["image"].dtype == np.float32
    assert tuple(d["pixdim"]) == (1.0, 1.0, 1.0)


def write_seg(tmp_path, values, dtype):
    case = "BraTS-GLI-00001-000"
    write_case(tmp_path, case)
    seg = np.zeros((40, 40, 40), dtype)
    seg.flat[:len(values)] = values
    nib.save(nib.Nifti1Image(seg, np.eye(4)), tmp_path / case / f"{case}-seg.nii.gz")
    return case, case_paths(tmp_path, case)


@pytest.mark.parametrize(("values", "dtype", "bad"), [
    ([1, 2, 3, 4], np.int16, "[4]"),
    ([1.0, 1.5, 3.0], np.float32, "[1.5]"),
])
def test_load_case_rejects_labels_outside_allowed(tmp_path, values, dtype, bad):
    case, paths = write_seg(tmp_path, values, dtype)
    with pytest.raises(ValueError, match=rf"{case}: label values outside \[0, 1, 2, 3\]: \{bad}"):
        load_case(paths)


def test_load_case_accepts_float_labels_with_integer_values(tmp_path):
    _, paths = write_seg(tmp_path, [1.0, 2.0, 3.0], np.float32)
    _, label, _ = load_case(paths)
    assert label.dtype == np.int16 and set(np.unique(label)) == {0, 1, 2, 3}


def test_case_id_parsing():
    assert parse_case_id("BraTS-GLI-00008-001") == ("00008", 1)
    assert patient_of("BraTS-GLI-00008-000") == patient_of("BraTS-GLI-00008-001") == "00008"


@pytest.mark.parametrize("case", ["BRATS_001", "BraTS-GLI-0002-000", "BraTS-GLI-00002-000.nii.gz",
                                  "BraTS-MEN-00002-000"])
def test_case_id_rejects_other_ids(case):
    with pytest.raises(ValueError, match="not a BraTS 2023 GLI case ID"):
        patient_of(case)


def test_split_cases_and_select_cases(tmp_path):
    p = tmp_path / "splits.csv"
    write_splits(p, [
        ("BraTS-GLI-00002-001", "train", 1),  # timepoint 1
        ("BraTS-GLI-00003-000", "train", 0),
        ("BraTS-GLI-00001-000", "train", 0),
        ("BraTS-GLI-00000-000", "test", 0),  # test, lowest ID
        ("BraTS-GLI-00004-000", "val", 0),
    ])
    assert split_cases(p, "train") == ["BraTS-GLI-00001-000", "BraTS-GLI-00002-001",
                                       "BraTS-GLI-00003-000"]
    assert split_cases(p, "train", timepoints={0}) == ["BraTS-GLI-00001-000",
                                                       "BraTS-GLI-00003-000"]
    assert select_cases(p, 1, 1) == (["BraTS-GLI-00001-000"], ["BraTS-GLI-00004-000"])
    with pytest.raises(AssertionError, match="wanted 3 patients"):
        select_cases(p, 3, 1)
