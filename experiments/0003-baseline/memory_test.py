"""The laptop GPU memory test of the baseline (spec 0004, AC-5 to AC-7).

Every combination of patch (64, 96, 128) and precision (amp, fp32) runs in its own child
process: 200 training steps with the real Trainer and loader, then one full grid sliding window
prediction and one 8 flip TTA in float32, then the same two in fp16. The rule of AC-6, fixed
before this runs, picks the patch, the precision and the clip value. Nothing here is tuned.

Run (the human, laptop GPU, after `preprocess.py --splits train --limit 16`):
    uv run python experiments/0003-baseline/memory_test.py
Kaggle pilot (AC-10), one combination, writes timing.json:
    uv run python experiments/0003-baseline/memory_test.py --timing-only --patch 96 \
        --precision amp --cache-dir /tmp/cache
Exit 0 PASS, 1 FAIL (nothing fits, or the pilot did not measure), 2 guard (cache missing).
"""
import argparse
import copy
import csv
import gc
import json
import math
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import cache  # noqa: E402
from common.data import REPO, cached_items, cached_train_transforms  # noqa: E402
from common.metrics import AUDIT_SHAPE  # noqa: E402
from common.model import build_model, predict_probs  # noqa: E402
from common.runlog import config_hash, git_info, load_config  # noqa: E402
from common.seed import set_seed  # noqa: E402
from common.training import NonFiniteLoss, Trainer, cycle, failed_reason  # noqa: E402
from common.uncertainty import tta_probs  # noqa: E402

PATCH_CANDIDATES = (64, 96, 128)  # cubes, multiples of 16 (4 stride 2 levels)
PRECISIONS = ("amp", "fp32")
VRAM_LIMIT_MIB = 3500
MAX_SKIPPED = 5  # GradScaler skips allowed in steps 51 to 200
TRAIN_STEPS = 200
WINDOW_START = 51  # steps 1 to 50 are GradScaler finding its scale
WARMUP_STEPS = 4
PLANNING_ITERATIONS = 30_000  # AC-7, a planning value only; AC-10 sets the real length
N_SELECT_CASES = 168  # val patients at timepoint 000
N_VAL_POINTS = 10

FIELDS = (
    "patch", "precision", "train_peak_reserved_mib", "train_peak_allocated_mib", "s_per_iter",
    "data_wait_s", "n_nonfinite", "n_skipped_51_200", "grad_norm_median", "grad_norm_p95",
    "grad_norm_max", "infer_fp32_peak_reserved_mib", "infer_fp32_single_s", "infer_fp32_tta_s",
    "infer_fp16_peak_reserved_mib", "infer_fp16_single_s", "infer_fp16_tta_s", "smi_used_mib",
    "gpu_temp_c", "sm_clock_mhz", "oom", "oom_phase", "fits", "stable",
)
CSV_COLUMNS = (*FIELDS, "projected_laptop_hours", "error")
SMI_FIELDS = ("smi_used_mib", "gpu_temp_c", "sm_clock_mhz")
PHASES = ("train", "infer_fp32", "infer_fp16")


# ---------------------------------------------------------------- the rule (pure, AC-6, AC-7)

def fits(r, limit=VRAM_LIMIT_MIB):
    """No OOM, and training and float32 inference reserved peaks both below the limit."""
    tr, inf = r.get("train_peak_reserved_mib"), r.get("infer_fp32_peak_reserved_mib")
    return (r.get("oom") is False and tr is not None and inf is not None
            and tr < limit and inf < limit)


def stable(r, max_skipped=MAX_SKIPPED):
    """No non finite loss, and (amp only) at most max_skipped skips in steps 51 to 200."""
    if r.get("n_nonfinite") != 0 or r.get("oom") is not False:
        return False
    return r["precision"] == "fp32" or (r.get("n_skipped_51_200") or 0) <= max_skipped


def val_seconds(r):
    """AC-7: the one source of validation time, 168 x the fp32 single pass on the full grid."""
    s = r.get("infer_fp32_single_s")
    return None if s is None else N_SELECT_CASES * s


def projected_laptop_hours(r):
    """(s_per_iter x 30,000 + 10 x val_s) / 3600 for a fitting combination, else None."""
    v = val_seconds(r)
    if not r.get("fits") or r.get("s_per_iter") is None or v is None:
        return None
    return (r["s_per_iter"] * PLANNING_ITERATIONS + N_VAL_POINTS * v) / 3600


def select(rows):
    """AC-6: the largest patch that fits and is stable in amp, with amp; else the largest in
    fp32, with fp32; else FAIL. Also fallback_patches (smaller qualifying patches with the same
    precision, largest first) and grad_clip_suggested = ceil(2 x grad_norm_p95) there."""
    for prec in PRECISIONS:
        ok = sorted((r for r in rows if r["precision"] == prec and r["fits"] and r["stable"]),
                    key=lambda r: r["patch"], reverse=True)
        if ok:
            best = ok[0]
            p95 = best.get("grad_norm_p95")
            others = [] if prec == "amp" else ["no patch fits and is stable in amp"]
            return {
                "pass": True, "chosen_patch": best["patch"], "chosen_precision": prec,
                "fallback_patches": [r["patch"] for r in ok[1:]],
                "grad_clip_suggested": None if p95 is None else math.ceil(2 * p95),
                "reason": "; ".join([f"largest patch that fits {VRAM_LIMIT_MIB} MiB and is "
                                     f"stable in {prec}: {best['patch']}", *others]),
            }
    return {"pass": False, "chosen_patch": None, "chosen_precision": None,
            "fallback_patches": [], "grad_clip_suggested": None,
            "reason": "FAIL: no candidate fits 4 GB"}


# ---------------------------------------------------------------- the child (one combination)

# on a 4 GB card an out of memory often arrives as a plain RuntimeError, not OutOfMemoryError
OOM_PATTERNS = ("out of memory", "CUBLAS_STATUS_ALLOC_FAILED", "CUDNN_STATUS_ALLOC_FAILED",
                "Unable to find a valid cuDNN algorithm")


def is_oom(e):
    """True for a CUDA out of memory, whatever exception type carries it."""
    return isinstance(e, torch.cuda.OutOfMemoryError) or (
        isinstance(e, RuntimeError) and any(m in str(e) for m in OOM_PATTERNS))

def _smi_float(v):
    try:
        return float(v)
    except ValueError:  # "[N/A]" on some laptop GPUs
        return None


def smi_sample():
    """(used MiB, temperature C, SM clock MHz, driver) of GPU 0 from nvidia-smi. Each field is
    parsed on its own, so one "[N/A]" loses only that field; all None without nvidia-smi."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,temperature.gpu,clocks.sm,driver_version",
             "--format=csv,noheader,nounits", "-i", "0"],
            capture_output=True, text=True, timeout=10, check=True).stdout.strip()
        fields = [v.strip() for v in out.splitlines()[0].split(",")]
    except (OSError, subprocess.SubprocessError, IndexError):
        return None, None, None, None
    fields += [""] * (4 - len(fields))
    used, temp, clock = (_smi_float(v) for v in fields[:3])
    driver = fields[3] if fields[3] and fields[3] != "[N/A]" else None
    return used, temp, clock, driver


def combo_cfg(cfg, patch, precision, steps):
    """The baseline config set to one combination (AC-5): patch and roi, train amp, 200 steps
    with warm up 4, the raw norm tracked and no clip, float32 inference."""
    c = copy.deepcopy(cfg)
    t = c["train"]
    t.update(patch=[patch] * 3, amp=precision == "amp", iterations=steps,
             warmup=WARMUP_STEPS if steps > WARMUP_STEPS else 0, track_norm=True)
    t.pop("grad_clip", None)
    c["infer"].update(roi=[patch] * 3, amp=False)
    return c


def _mib(x):
    return x / 2**20


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _free_cuda(device):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def _phase_end(r, phase, device):
    if device.type != "cuda":
        return
    used, temp, clock, driver = smi_sample()
    for k, v in zip(SMI_FIELDS, (used, temp, clock), strict=True):
        r[k][phase] = v
    r["driver"] = driver


def window_stats(log, w0=WINDOW_START):
    """From [(iteration, Trainer.step result, or None for a non finite loss)]: n_nonfinite over
    all steps; skips and the finite norms over steps w0 onwards only (steps 1 to 50 are
    GradScaler finding its scale). Norm statistics are None when the window is empty."""
    window = [s for it, s in log if s is not None and it >= w0]
    norms = [s["grad_norm"] for s in window
             if s["grad_norm"] is not None and math.isfinite(s["grad_norm"])]
    return {"n_nonfinite": sum(s is None for _, s in log),
            "n_skipped_51_200": sum(int(s["skipped"]) for s in window),
            "grad_norm_median": float(np.median(norms)) if norms else None,
            "grad_norm_p95": float(np.percentile(norms, 95)) if norms else None,
            "grad_norm_max": max(norms) if norms else None}


def train_phase(cfg, cdir, cases, device, opts, r):
    """200 steps; fills the training fields of r. Returns the model, or None after an OOM."""
    g = set_seed(cfg["seed"])  # same determinism flags as training, so the timing matches
    from monai.data import DataLoader, Dataset

    model = build_model(cfg).to(device)
    trainer = Trainer(model, cfg, device)
    ds = Dataset(cached_items(cdir, cases), cached_train_transforms(cfg))
    loader = DataLoader(ds, batch_size=1, shuffle=True, num_workers=opts["workers"],
                        generator=g)
    batches = cycle(loader)
    _free_cuda(device)
    model.train()
    steps, w0 = cfg["train"]["iterations"], opts["window_start"]
    log, waits, t_start = [], [], None
    try:
        for it in range(1, steps + 1):
            if it == w0:
                _sync(device)
                t_start = time.perf_counter()
            t0 = time.perf_counter()
            b = next(batches)
            waits.append(time.perf_counter() - t0)
            try:
                log.append((it, trainer.step(b)))
            except NonFiniteLoss:
                log.append((it, None))  # recorded, not raised, so the test always finishes
        _sync(device)
        if t_start is not None:
            r["s_per_iter"] = (time.perf_counter() - t_start) / (steps - w0 + 1)
    except RuntimeError as e:  # OutOfMemoryError is a RuntimeError too
        if not is_oom(e):
            raise  # any other error fails the whole test (child_main records it)
        r.update(oom=True, oom_phase="train")
    finally:
        batches.close()  # stops the loader workers
    if device.type == "cuda":
        r["train_peak_reserved_mib"] = _mib(torch.cuda.max_memory_reserved(device))
        r["train_peak_allocated_mib"] = _mib(torch.cuda.max_memory_allocated(device))
    r["data_wait_s"] = float(np.mean(waits)) if waits else None
    r.update(window_stats(log, w0))
    _phase_end(r, "train", device)
    if r["oom"]:
        del trainer, model
        return None
    model.zero_grad(set_to_none=True)
    del trainer, loader, ds, batches  # optimiser, gradients and loader freed before inference
    _free_cuda(device)
    return model


def timed(fn, device):
    _sync(device)
    t0 = time.perf_counter()
    fn()
    _sync(device)
    return time.perf_counter() - t0


def infer_phase(model, cfg, device, shape, r):
    """One single pass and one 8 flip TTA on a full grid random input, fp32 then fp16."""
    model.eval()
    image = np.random.default_rng(cfg["seed"]).standard_normal(
        (4, *shape), dtype=np.float32)
    for label, amp in (("fp32", False), ("fp16", True)):
        c = copy.deepcopy(cfg)
        c["infer"]["amp"] = amp
        phase = f"infer_{label}"
        try:
            if label == "fp32":
                predict_probs(model, image, c, device)  # untimed warm up (cuDNN, allocator)
            _free_cuda(device)
            r[f"{phase}_single_s"] = timed(lambda c=c: predict_probs(model, image, c, device),
                                           device)
            r[f"{phase}_tta_s"] = timed(lambda c=c: tta_probs(model, image, c, device), device)
        except RuntimeError as e:
            if not is_oom(e):
                raise
            r.update(oom=True, oom_phase=phase)
        if device.type == "cuda":
            r[f"{phase}_peak_reserved_mib"] = _mib(torch.cuda.max_memory_reserved(device))
        _phase_end(r, phase, device)
        if r["oom"]:
            return


def measure(cfg, patch, precision, cdir, cases, device, opts):
    """One combination, all AC-5 fields. Never raises for an OOM or a non finite loss."""
    if not cases:
        raise ValueError("no cached train cases (the loader would never yield)")
    c = combo_cfg(cfg, patch, precision, opts["steps"])
    r = dict.fromkeys(FIELDS)
    r.update(patch=patch, precision=precision, oom=False, n_nonfinite=0, n_skipped_51_200=0,
             **{k: dict.fromkeys(PHASES) for k in SMI_FIELDS}, error=None, driver=None,
             gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None)
    model = train_phase(c, cdir, cases, device, opts, r)
    if model is not None:
        infer_phase(model, c, device, opts["infer_shape"], r)
    r["fits"], r["stable"] = fits(r), stable(r)
    return r


# ---------------------------------------------------------------- the parent

def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=str(HERE / "config.toml"))
    ap.add_argument("--out", default=str(REPO / "results" / "0003-baseline" / "memory_test"))
    ap.add_argument("--cache-dir", default=None, help="default: [data] cache_dir")
    ap.add_argument("--device", choices=("auto", "cpu"), default="auto")
    ap.add_argument("--timing-only", action="store_true",
                    help="one combination (--patch, --precision), writes timing.json")
    ap.add_argument("--patch", type=int, default=None)
    ap.add_argument("--precision", choices=PRECISIONS, default=None)
    hide = argparse.SUPPRESS
    ap.add_argument("--one", nargs=2, metavar=("PATCH", "PRECISION"), help=hide)
    ap.add_argument("--result", help=hide)
    # test hooks (CPU smoke test); the real run never sets them
    ap.add_argument("--patches", default=None, help=hide)
    ap.add_argument("--steps", type=int, default=TRAIN_STEPS, help=hide)
    ap.add_argument("--window-start", type=int, default=WINDOW_START, help=hide)
    ap.add_argument("--infer-shape", default=None, help=hide)
    ap.add_argument("--workers", type=int, default=None, help=hide)
    return ap.parse_args(argv)


def options(args, cfg):
    shape = (tuple(int(v) for v in args.infer_shape.split(",")) if args.infer_shape
             else AUDIT_SHAPE)
    workers = cfg["train"]["num_workers"] if args.workers is None else args.workers
    return {"steps": args.steps, "window_start": args.window_start, "infer_shape": shape,
            "workers": workers}


def hook_flags(args):
    """The flags a child must get to measure what the parent asked."""
    out = ["--config", args.config, "--device", args.device, "--steps", str(args.steps),
           "--window-start", str(args.window_start)]
    for flag, v in (("--cache-dir", args.cache_dir), ("--infer-shape", args.infer_shape),
                    ("--workers", args.workers)):
        if v is not None:
            out += [flag, str(v)]
    return out


def pick_device(name):
    if name == "auto" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def train_cases(cdir):
    """The cached train cases of the manifest, sorted (the 16 of --limit 16 on the laptop)."""
    return sorted(c for c, r in cache.read_manifest(cdir).items() if r["split"] == "train")


def child_main(args):
    cfg = load_config(args.config)
    cdir = cache.cache_dir(cache.with_cache_dir(cfg, args.cache_dir))
    patch, precision = int(args.one[0]), args.one[1]
    try:
        r = measure(cfg, patch, precision, cdir, train_cases(cdir), pick_device(args.device),
                    options(args, cfg))
    except Exception as e:  # anything but an OOM: record it, so the parent never crashes
        r = dict.fromkeys(FIELDS)
        r.update(patch=patch, precision=precision, fits=False, stable=False,
                 error=failed_reason(e))
    Path(args.result).write_text(json.dumps(r, indent=2))
    return 0


def run_child(args, patch, precision, path):
    cmd = [sys.executable, str(Path(__file__).resolve()), "--one", str(patch), precision,
           "--result", str(path), *hook_flags(args)]
    proc = subprocess.run(cmd, check=False)
    if path.is_file():
        return json.loads(path.read_text())
    r = dict.fromkeys(FIELDS)  # the child died without a result (killed, segfault)
    r.update(patch=patch, precision=precision, fits=False, stable=False,
             error=f"child exited {proc.returncode} without a result")
    return r


def new_run_dir(out, chash):
    base = f"{datetime.now(UTC):%Y%m%d-%H%M%S}-{chash[:8]}"
    d, k = Path(out) / base, 2
    while d.exists():
        d, k = Path(out) / f"{base}-{k}", k + 1
    d.mkdir(parents=True)
    return d


def csv_value(v):
    return json.dumps(v, separators=(",", ":")) if isinstance(v, dict | list) else v


def main(argv=None):
    args = parse(argv)
    if args.one:
        return child_main(args)
    cfg = load_config(args.config)
    cdir = cache.cache_dir(cache.with_cache_dir(cfg, args.cache_dir))
    info = cache.read_cache_json(cdir)
    cases = train_cases(cdir) if info else []
    errors = cache.check_cache(cache.with_cache_dir(cfg, args.cache_dir), cases,
                               allowed_splits=("train",))
    if not cases or errors:
        print("FAIL: " + ("; ".join(errors[:3]) if errors else
                          f"no cached train cases in {cdir}; run preprocess.py "
                          "--splits train --limit 16 first"))
        return 2
    if args.timing_only and (args.patch is None or args.precision is None):
        print("FAIL: --timing-only needs --patch and --precision")
        return 2
    chash = config_hash(cfg)
    run_dir = new_run_dir(args.out, chash)
    if args.patches:
        patches = tuple(int(v) for v in args.patches.split(","))
    else:
        patches = PATCH_CANDIDATES
    combos = ([(args.patch, args.precision)] if args.timing_only
              else [(p, prec) for p in sorted(patches) for prec in PRECISIONS])
    rows = []
    for p, prec in combos:
        print(f"measuring patch {p}, {prec} ...", flush=True)
        rows.append(run_child(args, p, prec, run_dir / f"combo-{p}-{prec}.json"))
    for r in rows:
        r["projected_laptop_hours"] = projected_laptop_hours(r)
    gpu = next((r.get("gpu") for r in rows if r.get("gpu")), None)
    driver = next((r.get("driver") for r in rows if r.get("driver")), None)
    common = {"gpu": gpu, "driver": driver, "git_commit": git_info()[0], "config_hash": chash,
              "seconds_per_case": info.get("seconds_per_case"), "cache_dir": str(cdir),
              "cache_hash": info.get("preprocess_hash"), "n_train_cases": len(cases),
              "created_utc": datetime.now(UTC).isoformat(timespec="seconds")}
    if args.timing_only:
        r = rows[0]
        ok = r.get("s_per_iter") is not None and val_seconds(r) is not None and not r["oom"]
        (run_dir / "timing.json").write_text(json.dumps(
            {**{k: r.get(k) for k in FIELDS}, "val_s": val_seconds(r), "error": r.get("error"),
             **common}, indent=2))
        print(f"{'OK' if ok else 'FAIL'}: timing patch {r['patch']}, {r['precision']}, "
              f"s_per_iter {r.get('s_per_iter')}, val_s {val_seconds(r)}"
              + (f" ({r.get('error') or r.get('oom_phase')})" if not ok else ""))
        print(f"wrote {run_dir / 'timing.json'}")
        return 0 if ok else 1
    choice = select(rows)
    errored = [r for r in rows if r.get("error")]
    if errored:  # a crash is never read as "does not fit" (AC-6: no silent change)
        e = errored[0]
        choice = dict(choice, **{"pass": False, "reason": (
            f"FAIL: {e['patch']}-{e['precision']} errored: {e['error']}"
            + (f" (and {len(errored) - 1} more)" if len(errored) > 1 else ""))})
    with open(run_dir / "memory_test.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows({k: csv_value(r.get(k)) for k in CSV_COLUMNS} for r in rows)
    n_params = sum(p.numel() for p in build_model(cfg).parameters() if p.requires_grad)
    result = {**choice, "combinations": rows, "n_params": n_params,
              "projected_laptop_hours": {f"{r['patch']}-{r['precision']}":
                                         r["projected_laptop_hours"]
                                         for r in rows if r["projected_laptop_hours"]
                                         is not None},
              **common}
    (run_dir / "memory_test.json").write_text(json.dumps(result, indent=2))
    line = (f"PASS: patch {choice['chosen_patch']}, {choice['chosen_precision']}"
            if choice["pass"] else choice["reason"])
    print(f"wrote {run_dir / 'memory_test.json'}")
    print(line)
    return 0 if choice["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
