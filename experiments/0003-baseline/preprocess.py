"""Build the float16 disk cache of the baseline (spec 0004, AC-1).

One <case_id>.npz per train and val case of splits.csv, plus manifest.csv and cache.json, all
through common/cache.py. The test split is refused (the frozen protocol). A rerun adds only the
missing cases. Nothing is ever deleted.

Run (the human; reads BRATS_DATA_DIR):
    uv run python experiments/0003-baseline/preprocess.py --splits train --limit 16   # laptop
    uv run python experiments/0003-baseline/preprocess.py                             # all 1,070
    uv run python experiments/0003-baseline/preprocess.py --verify
Exit 0 ok, 1 verify mismatch, 2 guard (test asked, disk too small, other cache hash, no data).
"""
import argparse
import shutil
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import cache  # noqa: E402
from common.data import (  # noqa: E402
    DEV_SPLITS,
    assert_writable_output,
    brats_data_dir,
    case_paths,
    check_inputs,
    parse_case_id,
    patient_of,
    split_cases,
)
from common.runlog import git_info, load_config  # noqa: E402

DISK_CHECK_AFTER = 5  # cases written before the disk space projection
DISK_MARGIN = 1.1
VERIFY_CASES = 3
VERIFY_RTOL, VERIFY_ATOL = 1e-3, 2e-3  # float16 rounding


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=str(HERE / "config.toml"))
    ap.add_argument("--splits", default="train,val", help="train, val or train,val")
    ap.add_argument("--limit", type=int, default=None,
                    help="only the first N sorted case IDs of each named split")
    ap.add_argument("--verify", action="store_true",
                    help="recheck every sha256 and recompute the first 3 cached cases")
    ap.add_argument("--cache-dir", default=None, help="default: [data] cache_dir")
    ap.add_argument("--data-dir", default=None, help="default: BRATS_DATA_DIR")
    ap.add_argument("--splits-csv", default=None, help="default: [data] splits_csv")
    return ap.parse_args(argv)


def wanted_cases(splits_csv, names, limit):
    """[(case_id, split)] for each named split, sorted, the first `limit` of each."""
    out = []
    for name in names:
        cases = split_cases(splits_csv, name)
        out += [(c, name) for c in (cases if limit is None else cases[:limit])]
    return out


def is_cached(cdir, row, want_hash):
    path = Path(cdir) / f"{row['case_id']}.npz"
    return (row["preprocess_hash"] == want_hash and path.is_file()
            and cache.sha256_file(path) == row["sha256"])


def guard_hash(cdir, want_hash):
    """An error string when cdir holds a cache.json with another preprocess hash, else None."""
    info = cache.read_cache_json(cdir)
    if info is not None and info.get("preprocess_hash") != want_hash:
        return (f"FAIL: {cdir} holds a cache with preprocess hash "
                f"{str(info.get('preprocess_hash'))[:12]}, this config needs {want_hash[:12]}; "
                "use another --cache-dir (nothing is deleted automatically)")
    return None


def verify(cfg, cdir, data_dir):
    """Exit code: 0 when every manifest sha256 matches and the first 3 sorted cached cases
    recompute within float16 tolerance, else 1."""
    manifest = cache.read_manifest(cdir)
    if not manifest:
        print(f"FAIL: no manifest in {cdir}")
        return 1
    bad = [c for c, r in manifest.items() if r["split"] not in DEV_SPLITS]
    bad += [c for c, r in sorted(manifest.items())
            if not (cdir / f"{c}.npz").is_file()
            or cache.sha256_file(cdir / f"{c}.npz") != r["sha256"]]
    if bad:
        print(f"FAIL: {len(bad)} cached cases do not match the manifest: {', '.join(bad[:5])}")
        return 1
    p = cfg["preprocess"]
    for c in sorted(manifest)[:VERIFY_CASES]:
        image, label, spacing, box = cache.preprocess_case(
            case_paths(data_dir, c), p["clip_low_pct"], p["clip_high_pct"], c)
        with np.load(cdir / f"{c}.npz") as z:
            ok = (z["image"].shape == image.shape
                  and np.allclose(z["image"].astype(np.float32), image, rtol=VERIFY_RTOL,
                                  atol=VERIFY_ATOL)
                  and np.array_equal(z["label"], label)
                  and np.array_equal(z["spacing"], spacing)
                  and np.array_equal(z["crop_box"], box))
        if not ok:
            print(f"FAIL: {c} does not match a fresh preprocessing of the raw files")
            return 1
    print(f"OK: verified {len(manifest)} sha256, recomputed "
          f"{min(VERIFY_CASES, len(manifest))} cases")
    return 0


def main(argv=None):
    args = parse(argv)
    cfg = load_config(args.config)
    names = [s.strip() for s in args.splits.split(",") if s.strip()]
    if "test" in names:
        print("FAIL: the test split is never cached in this experiment (frozen protocol)")
        return 2
    unknown = [n for n in names if n not in DEV_SPLITS]
    if unknown or not names:
        print(f"FAIL: --splits must name train and/or val, got {args.splits!r}")
        return 2
    data_dir = Path(args.data_dir) if args.data_dir else brats_data_dir()
    if data_dir is None:
        print("FAIL: BRATS_DATA_DIR is not set (environment or .env) and no --data-dir given")
        return 2
    ccfg = cache.with_cache_dir(cfg, args.cache_dir)
    cdir = cache.cache_dir(ccfg)
    want_hash = cache.preprocess_hash(cfg)
    msg = guard_hash(cdir, want_hash)
    if msg:
        print(msg)
        return 2
    if args.verify:
        return verify(cfg, cdir, data_dir)

    splits_csv = Path(args.splits_csv) if args.splits_csv else cache.repo_path(
        cfg["data"]["splits_csv"])
    cases = wanted_cases(splits_csv, names, args.limit)
    missing = check_inputs(data_dir, [c for c, _ in cases])
    if missing:
        print("FAIL: missing input files:\n  " + "\n  ".join(missing[:10]))
        return 2
    assert_writable_output(cdir, data_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    manifest = cache.read_manifest(cdir)
    todo = [(c, s) for c, s in cases
            if not (c in manifest and is_cached(cdir, manifest[c], want_hash))]
    old = cache.read_cache_json(cdir) or {}
    now = datetime.now(UTC).isoformat(timespec="seconds")
    info = {"preprocess_hash": want_hash, "preprocess_version": cache.PREPROCESS_VERSION,
            "preprocess": cfg["preprocess"], "git_commit": git_info()[0],
            "splits_sha256": cache.sha256_file(splits_csv),
            "created_utc": old.get("created_utc", now),
            "seconds_per_case": old.get("seconds_per_case")}
    print(f"cache {cdir}: {len(cases)} cases asked, {len(cases) - len(todo)} cached, "
          f"{len(todo)} to write")
    p = cfg["preprocess"]
    seconds, sizes = [], []
    for k, (c, split) in enumerate(todo, 1):
        t0 = time.perf_counter()
        image, label, spacing, box = cache.preprocess_case(
            case_paths(data_dir, c), p["clip_low_pct"], p["clip_high_pct"], c)
        sha = cache.write_case(cdir, c, image, label, spacing, box)
        manifest[c] = {"case_id": c, "patient_id": patient_of(c), "split": split,
                       "timepoint": int(parse_case_id(c)[1]), "shape_d": image.shape[1],
                       "shape_h": image.shape[2], "shape_w": image.shape[3], "sha256": sha,
                       "preprocess_hash": want_hash}
        seconds.append(time.perf_counter() - t0)
        sizes.append((cdir / f"{c}.npz").stat().st_size)
        info["seconds_per_case"] = sum(seconds) / len(seconds)
        info = cache.write_manifest(cdir, manifest, info)  # progress survives a crash
        if k == DISK_CHECK_AFTER:
            need = np.mean(sizes) * (len(todo) - k) * DISK_MARGIN
            free = shutil.disk_usage(cdir).free
            if need > free:
                print(f"FAIL: the rest of the cache needs about {need / 2**30:.1f} GiB "
                      f"(mean {np.mean(sizes) / 2**20:.1f} MiB x {len(todo) - k} cases x "
                      f"{DISK_MARGIN}), only {free / 2**30:.1f} GiB free in {cdir}")
                return 2
    if not todo:
        info = cache.write_manifest(cdir, manifest, info)
    spc = info["seconds_per_case"]
    print(f"OK: {len(manifest)} cases in {cdir}, wrote {len(todo)}, "
          f"seconds_per_case {'n/a' if spc is None else f'{spc:.3f}'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
