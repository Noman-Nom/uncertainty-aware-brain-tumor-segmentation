"""S0 data audit: read every BraTS 2023 GLI volume once and write a per-case table.

Spec 0002 (from qarar-research 62caa5e, experiments/0000-data-audit/audit.py). The NIfTI reader is
NumPy only. Raw data is read only; the output folder may not lie inside BRATS_DATA_DIR.

Run (slow, about 10 to 25 min, the human runs it; --train defaults to BRATS_DATA_DIR):
    uv run python experiments/0000-data-audit/audit.py
    uv run python experiments/0000-data-audit/summarize.py
Check (fast): uv run python experiments/0000-data-audit/check_audit.py [<data dir>]
"""
import argparse
import gzip
import struct
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.data import ALLOWED_LABELS, BRATS_ID_RE, assert_writable_output, brats_data_dir

MODS = ["t1n", "t1c", "t2w", "t2f"]  # BraTS 2023 file suffixes; order here is only for tables
DTYPES = {2: np.uint8, 4: np.int16, 8: np.int32, 16: np.float32, 64: np.float64,
          256: np.int8, 512: np.uint16, 768: np.uint32}


def read_nifti(path):
    """Return (data float32/ints as stored, spacing, affine, dtype name). Plain .nii.gz only."""
    with gzip.open(path, "rb") as f:
        raw = f.read()
    if struct.unpack("<i", raw[:4])[0] != 348:
        raise ValueError("not little-endian NIfTI-1")
    dim = struct.unpack("<8h", raw[40:56])
    datatype = struct.unpack("<h", raw[70:72])[0]
    pixdim = struct.unpack("<8f", raw[76:108])
    vox_offset = int(struct.unpack("<f", raw[108:112])[0])
    slope, inter = struct.unpack("<2f", raw[112:120])
    sform_code = struct.unpack("<h", raw[254:256])[0]
    qform_code = struct.unpack("<h", raw[252:254])[0]
    if sform_code > 0:
        srow = np.array(struct.unpack("<12f", raw[280:328])).reshape(3, 4)
        affine = np.vstack([srow, [0, 0, 0, 1]])
    else:  # some seg files carry only a qform (sform_code 0)
        b, c, d, qx, qy, qz = struct.unpack("<6f", raw[256:280])
        a_ = np.sqrt(max(0.0, 1.0 - (b * b + c * c + d * d)))
        qfac = -1.0 if pixdim[0] < 0 else 1.0
        R = np.array([[a_*a_+b*b-c*c-d*d, 2*(b*c-a_*d), 2*(b*d+a_*c)],
                      [2*(b*c+a_*d), a_*a_+c*c-b*b-d*d, 2*(c*d-a_*b)],
                      [2*(b*d-a_*c), 2*(c*d+a_*b), a_*a_+d*d-c*c-b*b]])
        zoom = np.array([pixdim[1], pixdim[2], pixdim[3] * qfac])
        affine = np.eye(4)
        affine[:3, :3] = R * zoom
        affine[:3, 3] = [qx, qy, qz]
    shape = tuple(dim[1:1 + dim[0]])
    arr = np.frombuffer(raw, dtype=DTYPES[datatype], count=int(np.prod(shape)), offset=vox_offset)
    arr = arr.reshape(shape, order="F")
    if slope not in (0.0, 1.0) or inter != 0.0:
        arr = arr.astype(np.float32) * (slope or 1.0) + inter
    dtype_name = np.dtype(DTYPES[datatype]).name
    return arr, pixdim[1:1 + dim[0]], affine, dtype_name, max(sform_code, qform_code)


def axcodes(aff):
    """Orientation letters (e.g. RAS) from an affine, no nibabel."""
    labels = [("L", "R"), ("P", "A"), ("I", "S")]
    out = []
    m = aff[:3, :3]
    used = set()
    for i in range(3):
        j = int(np.argmax(np.abs(m[:, i]) * [1 if k not in used else 0 for k in range(3)]))
        used.add(j)
        out.append(labels[j][1] if m[j, i] > 0 else labels[j][0])
    return "".join(out)


def case_id_parts(cid):
    """(patient_id, timepoint) strings, or (None, None) for a folder that is not a case ID."""
    m = BRATS_ID_RE.match(cid)
    return (m.group(1), m.group(2)) if m else (None, None)


def audit_case(args):
    source, case_dir = args  # source: "train" (labelled) or "val" (official, unlabelled)
    case_dir = Path(case_dir)
    cid = case_dir.name
    patient, tp = case_id_parts(cid)
    row = {"source": source, "case_id": cid, "patient_id": patient, "timepoint": tp,
           "problems": []}
    if patient is None:
        row["problems"].append("not a BraTS 2023 GLI case ID")
    prob = row["problems"]
    brains = {}
    ref_shape = ref_aff = None
    for m in MODS + ["seg"]:
        p = case_dir / f"{cid}-{m}.nii.gz"
        if not p.is_file():
            if m != "seg" or source == "train":
                prob.append(f"missing {m}")
            continue
        try:
            a, sp, aff, dt, sf = read_nifti(p)
        # the audit must record any unreadable file and continue, whatever the error type
        except Exception as e:  # noqa: BLE001  corrupt gzip, bad header
            prob.append(f"unreadable {m}: {type(e).__name__}")
            continue
        row[f"{m}_dtype"] = dt
        if ref_shape is None:
            ref_shape, ref_aff = a.shape, aff
            row["shape"] = "x".join(map(str, a.shape))
            row["spacing"] = "x".join(f"{v:.3g}" for v in sp)
            row["orient"] = axcodes(aff)
            row["sform_code"] = sf
        else:
            if a.shape != ref_shape:
                prob.append(f"shape mismatch {m}")
            if not np.allclose(aff, ref_aff, atol=1e-3):
                prob.append(f"affine mismatch {m}")
        if m == "seg":
            vals, cnts = np.unique(a, return_counts=True)
            row["seg_labels"] = ",".join(str(int(v)) for v in vals)
            c = dict(zip(vals.astype(int).tolist(), cnts.tolist(), strict=True))
            vox_ml = float(np.prod(sp[:3])) / 1000.0
            n1, n2, n3 = c.get(1, 0), c.get(2, 0), c.get(3, 0)
            row.update(vox_NCR=n1, vox_ED=n2, vox_ET=n3,
                       ml_WT=(n1 + n2 + n3) * vox_ml, ml_TC=(n1 + n3) * vox_ml, ml_ET=n3 * vox_ml)
            row["ET_empty"] = n3 == 0
            row["TC_empty"] = (n1 + n3) == 0
            row["WT_empty"] = (n1 + n2 + n3) == 0
            if set(c) - ALLOWED_LABELS:
                prob.append("unexpected seg labels")
            tum = a > 0
            if tum.any():
                idx = np.argwhere(tum)
                lo, hi = idx.min(0), idx.max(0)
                sizes = (int(b - a + 1) for a, b in zip(lo, hi, strict=True))
                row["tumor_bbox"] = "x".join(map(str, sizes))
                row["tumor_centroid"] = ";".join(f"{v:.0f}" for v in idx.mean(0))
                # number of connected-ish pieces is skipped on purpose (slow); WT bbox only
            continue
        f = a.astype(np.float32)
        finite = np.isfinite(f)
        if not finite.all():
            prob.append(f"nan/inf {m}")
        nz = (f != 0) & finite  # statistics use finite voxels only; the problem is logged above
        brains[m] = nz
        n = int(nz.sum())
        row[f"{m}_brain_vox"] = n
        if n == 0:
            prob.append(f"all zero {m}")
            continue
        v = f[nz]
        p1, p50, p99 = np.percentile(v, [1, 50, 99])
        row.update({f"{m}_min": float(v.min()), f"{m}_max": float(v.max()),
                    f"{m}_mean": float(v.mean()), f"{m}_std": float(v.std()),
                    f"{m}_p1": float(p1), f"{m}_p50": float(p50), f"{m}_p99": float(p99)})
        if v.min() < 0:
            prob.append(f"negative values {m}")
    if len(brains) == 4:
        base = brains["t1n"]
        for m in MODS[1:]:
            row[f"brain_dice_t1n_vs_{m}"] = float(
                2 * (base & brains[m]).sum() / (base.sum() + brains[m].sum()))
        sums = [int(b.sum()) for b in brains.values()]
        row["brain_vox_min_over_max"] = min(sums) / max(sums)
    row["problems"] = "; ".join(prob)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train", default=None, help="labelled cases (default BRATS_DATA_DIR)")
    ap.add_argument("--val", default=None, help="official unlabelled validation cases (optional)")
    ap.add_argument("--out", default="results/0000-data-audit")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0,
                    help="only first N cases per source (fast gate)")
    a = ap.parse_args()
    import pandas as pd

    train = a.train or brats_data_dir()
    if train is None:
        sys.exit("no data folder: pass --train or set BRATS_DATA_DIR in .env")
    jobs = []
    for source, root in (("train", train), ("val", a.val)):
        if root is None:
            continue
        dirs = sorted(d for d in Path(root).iterdir() if d.is_dir())
        jobs += [(source, str(d)) for d in (dirs[:a.limit] if a.limit else dirs)]
    out = Path(a.out)
    for root in (train, a.val):
        if root is not None:
            assert_writable_output(out, root)
    out.mkdir(parents=True, exist_ok=True)
    with Pool(a.workers) as pool:
        rows = []
        for i, r in enumerate(pool.imap(audit_case, jobs, chunksize=4), 1):
            rows.append(r)
            if i % 100 == 0:
                print(f"{i}/{len(jobs)}", file=sys.stderr, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "cases.csv", index=False)
    print(f"wrote {out/'cases.csv'} ({len(df)} cases); run summarize.py next")


if __name__ == "__main__":
    main()
