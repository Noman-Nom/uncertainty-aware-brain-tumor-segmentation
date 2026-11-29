"""Fast gate for the audit: the NIfTI reader round-trips, orientation codes are right, a toy case
with a known answer is counted right, and (given a data folder) 3 real cases read without problems.

Spec 0002 (from qarar-research 62caa5e). Never writes inside the data folder.
    uv run python experiments/0000-data-audit/check_audit.py            # toy checks only
    uv run python experiments/0000-data-audit/check_audit.py <data dir> # plus 3 real cases
"""
import gzip
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from audit import audit_case, axcodes, read_nifti  # noqa: E402


def write_nifti(path, arr, sp=(1, 1, 1)):
    """A minimal little-endian NIfTI-1 float32 file with an sform (LAS-like x flip)."""
    h = bytearray(348)
    struct.pack_into("<i", h, 0, 348)
    struct.pack_into("<8h", h, 40, 3, *arr.shape, 1, 1, 1, 1)
    struct.pack_into("<h", h, 70, 16)
    struct.pack_into("<8f", h, 76, 1, *sp, 0, 0, 0, 0)
    struct.pack_into("<f", h, 108, 352.0)
    struct.pack_into("<f", h, 112, 1.0)
    struct.pack_into("<h", h, 254, 1)
    struct.pack_into("<12f", h, 280, -1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0)
    data = np.asfortranarray(arr.astype(np.float32)).tobytes(order="F")
    with gzip.open(path, "wb") as f:
        f.write(bytes(h) + b"\0\0\0\0" + data)


def toy_case(root):
    """BraTS-GLI-00001-000 with 10 NCR, 20 ED, 30 ET voxels at 1 mm in a 6^3 grid."""
    d = Path(root) / "BraTS-GLI-00001-000"
    d.mkdir()
    img = np.ones((6, 6, 6), np.float32)
    for m in ["t1n", "t1c", "t2w", "t2f"]:
        write_nifti(d / f"{d.name}-{m}.nii.gz", img)
    seg = np.zeros(216, np.float32)
    seg[:10], seg[10:30], seg[30:60] = 1, 2, 3
    write_nifti(d / f"{d.name}-seg.nii.gz", seg.reshape(6, 6, 6))
    return d


def main():
    a = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "x.nii.gz"
        write_nifti(p, a)
        b, _, _, dt, _ = read_nifti(p)
        assert np.array_equal(a, b) and dt == "float32", "round trip"
    assert axcodes(np.diag([1, 1, 1, 1.0])) == "RAS"
    assert axcodes(np.diag([-1, -1, 1, 1.0])) == "LPS"
    with tempfile.TemporaryDirectory() as t:
        r = audit_case(("train", str(toy_case(t))))
        assert (r["vox_NCR"], r["vox_ED"], r["vox_ET"]) == (10, 20, 30), r
        assert abs(r["ml_WT"] - 0.06) < 1e-9 and abs(r["ml_TC"] - 0.04) < 1e-9, r
        assert (r["patient_id"], r["timepoint"], r["shape"]) == ("00001", "000", "6x6x6"), r
        assert r["problems"] == "", r["problems"]
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if root and root.is_dir():
        for d in sorted(p for p in root.iterdir() if p.is_dir())[:3]:
            r = audit_case(("train", str(d)))
            assert r["problems"] == "", (d.name, r["problems"])
            # shape is printed, not asserted: our audit, not memory, says what it is
            print(d.name, r["shape"], r["spacing"], r["orient"], r["seg_labels"],
                  round(r["ml_WT"], 1))
    print("OK")


if __name__ == "__main__":
    main()
