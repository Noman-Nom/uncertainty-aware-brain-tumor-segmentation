"""Train the baseline on the train split, choose the checkpoint on validation (spec 0004, AC-8 to
AC-14).

Guards first (no GPU work, exit 2): the config invariants, the match with the laptop memory test
(patch, amp, clip), the training length rule on the Kaggle pilot's timing.json, the cache, and
the leakage checks. Then one run folder results/0003-baseline/<run_id>/ with run.json at once,
training with 10 validation points, best.pt and last.pt, and resume after a crash or a session
limit. The test split is never read.

Run (the human; full runs only after the Kaggle pilot gave timing.kaggle.json):
    uv run python experiments/0003-baseline/train.py
Laptop plumbing check (16 cached train cases, first 4 cached val cases at timepoint 000):
    uv run python experiments/0003-baseline/train.py --quick
Resume a stopped run:
    uv run python experiments/0003-baseline/train.py --resume results/0003-baseline/<run_id>
Exit 0 ok, 1 failed (non finite loss, out of memory, other error), 130 interrupted (Ctrl+C or
SIGTERM), 2 guard failed or resume refused.
"""
import argparse
import copy
import csv
import json
import os
import random
import signal
import socket
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import cache  # noqa: E402
from common.data import (  # noqa: E402
    REGIONS,
    assert_writable_output,
    cached_eval_transforms,
    cached_items,
    cached_train_transforms,
    patient_of,
    split_cases,
)
from common.metrics import region_metrics  # noqa: E402
from common.model import build_model, predict  # noqa: E402
from common.runlog import (  # noqa: E402
    RunRecord,
    config_hash,
    dump_config,
    git_info,
    load_config,
    load_run,
    versions,
)
from common.seed import determinism_state, set_seed  # noqa: E402
from common.training import NonFiniteLoss, Trainer, cycle, failed_reason  # noqa: E402

DEFAULT_MEMORY_TEST = HERE / "memory_test.laptop.json"
DEFAULT_TIMING = HERE / "timing.kaggle.json"
DEFAULT_OUT = HERE.parents[1] / "results" / "0003-baseline"

# AC-10, the training length rule (fixed before any pilot)
RULE_MIN, RULE_MAX, RULE_STEP = 20_000, 50_000, 5_000
SESSION_BUDGET_S = 11 * 3600  # 11 of Kaggle's 12 hours
SETUP_S = 1800  # clone, environment, unpack, verify, evaluation
N_VAL_POINTS = 10

# AC-14, the quick run
QUICK_ITERATIONS = 200
QUICK_TRAIN_CASES = 16
QUICK_VAL_CASES = 4

LOSS_WINDOW = 50  # AC-17: first 50 and last 50 iterations
RESUME_SEED_FACTOR = 100003  # AC-12: loader generator seed * 100003 + iteration

TRAIN_LOG_COLUMNS = ("iteration", "loss", "dice_loss", "bce_loss", "lr", "grad_norm", "seconds")
VAL_LOG_COLUMNS = ("iteration", "case_id", "region", "dice", "gt_empty", "pred_empty")
EXTRA_KEYS = (
    "quick", "n_params", "cache_dir", "cache_hash", "memory_test", "timing", "checkpoint_every",
    "train_cases", "val_cases", "iterations", "val_every", "patch", "amp", "grad_clip",
    "peak_reserved_mib", "peak_allocated_mib", "seconds_per_iteration", "skipped_steps",
    "loss_first_mean", "loss_last_mean", "val_history", "best_iteration", "best_score",
    "final_score", "failed_iteration", "failure", "resumes", "orphans",
)


# ---------------------------------------------------------------- rules and guards (pure)

def session_seconds(timing, cache_cases, iterations):
    """AC-10: cache + training + 10 val points + 30 min setup, on the pilot's GPU, in seconds."""
    return (cache_cases * timing["seconds_per_case"] + timing["s_per_iter"] * iterations
            + N_VAL_POINTS * timing["val_s"] + SETUP_S)


def iterations_rule(timing, cache_cases):
    """AC-10: the largest multiple of 5,000 from 20,000 to 50,000 whose whole session fits 11
    hours, or None when even 20,000 does not (then step down a fallback patch)."""
    missing = [k for k in ("seconds_per_case", "s_per_iter", "val_s") if timing.get(k) is None]
    if missing:
        raise ValueError(f"timing has no {', '.join(missing)}")
    for n in range(RULE_MAX, RULE_MIN - 1, -RULE_STEP):
        if session_seconds(timing, cache_cases, n) <= SESSION_BUDGET_S:
            return n
    return None


def n_cache_cases(splits_csv):
    """AC-1's default cache: every train and val case of splits.csv (1,070 for our split)."""
    return len(split_cases(splits_csv, "train")) + len(split_cases(splits_csv, "val"))


def _read_json(path):
    return json.loads(Path(path).read_text())


def check_config(cfg, memory_test=None, timing=None, cache_cases=None):
    """AC-9, AC-10 guards on the BASE config (before any --quick override). Returns error
    strings, empty when ok. memory_test and timing are the loaded dicts, or None to skip that
    match (--quick skips both: no Kaggle pilot exists for a quick run)."""
    t, errors = cfg["train"], []
    n = int(t["iterations"])
    if cfg["infer"]["roi"] != t["patch"]:
        errors.append(f"[infer] roi {cfg['infer']['roi']} differs from [train] patch "
                      f"{t['patch']}")
    clip = t.get("grad_clip")
    if clip is None or clip <= 0:
        errors.append(f"grad_clip is {clip}: run the memory test and set it (AC-6)")
    if t["warmup"] != n // 50:
        errors.append(f"warmup {t['warmup']} is not iterations // 50 = {n // 50}")
    if t["val_every"] * N_VAL_POINTS != n:
        errors.append(f"val_every {t['val_every']} x {N_VAL_POINTS} is not iterations {n}")
    if memory_test is not None:
        want = {"patch": [memory_test["chosen_patch"]] * 3,
                "amp": memory_test["chosen_precision"] == "amp",
                "grad_clip": memory_test["grad_clip_suggested"]}
        if not memory_test.get("pass"):
            errors.append("the memory test did not pass")
        for k, v in want.items():
            if t.get(k) != v:
                errors.append(f"[train] {k} is {t.get(k)}, the memory test says {v}")
    if timing is not None:
        prec = "amp" if t["amp"] else "fp32"
        if [timing.get("patch")] * 3 != t["patch"] or timing.get("precision") != prec:
            errors.append(f"timing is for patch {timing.get('patch')}, "
                          f"{timing.get('precision')}; the config trains {t['patch'][0]}, {prec}")
        else:
            rule = iterations_rule(timing, cache_cases)
            if rule is None:
                errors.append("20,000 iterations do not fit 11 hours at this patch: step down "
                              "to the next fallback patch and run its own pilot (AC-10)")
            elif rule != n:
                errors.append(f"iterations {n} differ from the rule's {rule} (AC-10)")
    return errors


def quick_config(cfg, n=QUICK_ITERATIONS):
    """AC-14: a copy with the quick values. n is a test hook (200 for real); n >= 50 keeps the
    warm up above 0, so the scheduler is the LambdaLR of a real run."""
    if n < 50 or n % 2:
        raise ValueError(f"quick iterations must be even and at least 50, got {n}")
    out = copy.deepcopy(cfg)
    out["train"].update(iterations=n, val_every=n // 2, warmup=n // 50, checkpoint_every=n // 2)
    return out


def run_cases(cfg, splits_csv, cdir, quick):
    """AC-8: (train cases, selection cases) from splits.csv; --quick keeps the cached ones only,
    up to 16 train and the first 4 val cases."""
    d = cfg["data"]
    train = split_cases(splits_csv, "train", d["train_timepoints"])
    select = split_cases(splits_csv, "val", d["select_timepoints"])
    if quick:
        manifest = cache.read_manifest(cdir)
        train = [c for c in train if c in manifest][:QUICK_TRAIN_CASES]
        select = [c for c in select if c in manifest][:QUICK_VAL_CASES]
    return train, select


def check_cases(ccfg, train, select):
    """AC-8: every train case cached with split train, every selection case with split val,
    and no patient in both. Returns error strings."""
    if not train or not select:
        return [f"no cases: {len(train)} train, {len(select)} selection"]
    errors = cache.check_cache(ccfg, train, allowed_splits=("train",))
    errors += cache.check_cache(ccfg, select, allowed_splits=("val",))
    both = {patient_of(c) for c in train} & {patient_of(c) for c in select}
    if both:
        errors.append(f"{len(both)} patients in both train and selection: "
                      f"{', '.join(sorted(both)[:5])}")
    return errors


# ---------------------------------------------------------------- files

def _atomic_save(obj, path):
    tmp = Path(path).with_name(Path(path).name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_checkpoint(path):
    # our own file: it holds NumPy and Python random states, which weights_only refuses
    return torch.load(path, map_location="cpu", weights_only=False)


def read_rows(path):
    if not Path(path).is_file():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path, columns, rows):
    """The whole file through a temp file and a rename (AC-11 write order)."""
    tmp = Path(path).with_name(Path(path).name + ".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def cut_rows(path, columns, iteration):
    """Keep the rows up to `iteration`; returns (kept rows, number cut)."""
    rows = read_rows(path)
    kept = [r for r in rows if int(r["iteration"]) <= iteration]
    write_rows(path, columns, kept)
    return kept, len(rows) - len(kept)


def history_from_val_log(rows, seconds=None):
    """val_history rebuilt from val_log.csv rows (AC-12): per iteration the mean Dice per
    region and the selection score. seconds: {iteration: seconds} kept from run.json."""
    seconds = seconds or {}
    by_it = {}
    for r in rows:
        by_it.setdefault(int(r["iteration"]), {g: [] for g in REGIONS})[r["region"]].append(
            float(r["dice"]))
    out = []
    for it in sorted(by_it):
        means = {g.lower(): float(np.mean(v)) for g, v in by_it[it].items()}
        out.append({"iteration": it, **means, "score": float(np.mean(list(means.values()))),
                    "seconds": seconds.get(it)})
    return out


def rng_states():
    return {"torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "numpy": np.random.get_state(), "python": random.getstate()}


def set_rng_states(s):
    torch.set_rng_state(s["torch"])
    if s["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])
    np.random.set_state(s["numpy"])
    random.setstate(s["python"])


def pid_alive(pid_file):
    """True when train.pid names a live process on this host (AC-12)."""
    try:
        pid, host = Path(pid_file).read_text().split()[:2]
        if host != socket.gethostname():
            return False
        os.kill(int(pid), 0)
    except (OSError, ValueError):
        return False
    return True


# ---------------------------------------------------------------- training

def pick_device(name):
    if name == "cuda" or (name == "auto" and torch.cuda.is_available()):
        return torch.device("cuda")
    return torch.device("cpu")


def _empty_cache(device):
    if device.type == "cuda":
        torch.cuda.empty_cache()


@torch.no_grad()
def validate(model, cfg, device, cdir, cases, iteration):
    """AC-11: Dice per case and region on the selection cases, float32 [infer] settings,
    threshold 0.5, no postprocessing. Returns (val_log rows, {wt, tc, et, score})."""
    _empty_cache(device)
    model.eval()
    from monai.data import Dataset

    ds = Dataset(cached_items(cdir, cases), cached_eval_transforms(cfg))
    rows = []
    for i in range(len(ds)):
        d = ds[i]
        pred, gt = predict(model, d["image"], cfg, device), d["label"] > 0.5
        for ri, region in enumerate(REGIONS):
            m = region_metrics(pred[ri], gt[ri], d["pixdim"], with_hd95=False)
            rows.append({"iteration": iteration, "case_id": d["case_id"], "region": region,
                         "dice": repr(m["dice"]), "gt_empty": m["gt_empty"],
                         "pred_empty": m["pred_empty"]})
    model.train()
    _empty_cache(device)
    point = history_from_val_log(rows)[0]
    return rows, point


def make_loader(cfg, cdir, cases, generator):
    from monai.data import DataLoader, Dataset

    ds = Dataset(cached_items(cdir, cases), cached_train_transforms(cfg))
    return DataLoader(ds, batch_size=1, shuffle=True, num_workers=cfg["train"]["num_workers"],
                      generator=generator)


def last_state(trainer, chash, best, score):
    return {**trainer.state_dict(), "config_hash": chash, "score": score,
            "best_score": best["score"], "best_iteration": best["iteration"],
            "rng": rng_states()}


def best_state(model_state, iteration, chash, score):
    return {"model": model_state, "iteration": iteration, "config_hash": chash, "score": score}


def train(cfg, rec, run_dir, cdir, device, state=None):
    """The training loop with validation, checkpoints and the AC-11 write order. state: a
    loaded last.pt to resume from, else None."""
    t = cfg["train"]
    seed, chash = cfg["seed"], rec.data["config_hash"]
    g = set_seed(seed)  # before any transform is built: MONAI takes its random state then
    model = build_model(cfg).to(device)
    trainer = Trainer(model, cfg, device)
    best = {"score": None, "iteration": None}
    if state is not None:
        trainer.load_state_dict(state)
        best = {"score": state["best_score"], "iteration": state["best_iteration"]}
        g = torch.Generator()
        g.manual_seed(seed * RESUME_SEED_FACTOR + trainer.iteration)
    loader = make_loader(cfg, cdir, rec.data["train_cases"], g)
    if state is not None:
        set_rng_states(state["rng"])
    ckpt = run_dir / "checkpoints"
    ckpt.mkdir(exist_ok=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    log_path = run_dir / "train_log.csv"
    new_log = not log_path.is_file()
    batches = cycle(loader)
    model.train()
    try:
        with open(log_path, "a", newline="") as f:
            w = csv.writer(f)
            if new_log:
                w.writerow(TRAIN_LOG_COLUMNS)
            for it in range(trainer.iteration + 1, trainer.iterations + 1):
                t0 = time.perf_counter()
                rec.data["failed_iteration"] = it  # in progress; kept only on a failure
                r = trainer.step(next(batches))
                w.writerow([it, repr(r["loss"]), repr(r["dice_loss"]), repr(r["bce_loss"]),
                            repr(r["lr"]), "" if r["grad_norm"] is None else repr(r["grad_norm"]),
                            repr(time.perf_counter() - t0)])
                f.flush()
                if it % t["val_every"] == 0:
                    v0 = time.perf_counter()
                    rows, point = validate(model, cfg, device, cdir, rec.data["val_cases"], it)
                    point["seconds"] = time.perf_counter() - v0
                    write_rows(run_dir / "val_log.csv", VAL_LOG_COLUMNS,
                               read_rows(run_dir / "val_log.csv") + rows)
                    # AC-11 order: val_log.csv, last.pt, best.pt, run.json, so best.pt is
                    # never newer than last.pt and a resume can rebuild it (AC-12)
                    improved = best["score"] is None or point["score"] > best["score"]
                    if improved:  # a tie keeps the earlier point
                        best = {"score": point["score"], "iteration": it}
                    _atomic_save(last_state(trainer, chash, best, point["score"]),
                                 ckpt / "last.pt")
                    if improved:
                        _atomic_save(best_state(model.state_dict(), it, chash, point["score"]),
                                     ckpt / "best.pt")
                    rec.update(val_history=[*rec.data["val_history"], point],
                               best_iteration=best["iteration"], best_score=best["score"],
                               final_score=point["score"], skipped_steps=trainer.skipped_steps)
                    rec.write()
                    print(f"iteration {it}: score {point['score']:.4f} (WT {point['wt']:.4f}, "
                          f"TC {point['tc']:.4f}, ET {point['et']:.4f})", flush=True)
                elif it % t["checkpoint_every"] == 0:
                    _atomic_save(last_state(trainer, chash, best, None), ckpt / "last.pt")
    finally:
        batches.close()  # stops the loader workers
        rec.update(skipped_steps=trainer.skipped_steps)
        if device.type == "cuda":
            rec.update(peak_reserved_mib=torch.cuda.max_memory_reserved(device) / 2**20,
                       peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20)
    log = read_rows(log_path)
    losses = [float(r["loss"]) for r in log]
    w = min(LOSS_WINDOW, len(losses))
    rec.update(loss_first_mean=float(np.mean(losses[:w])), loss_last_mean=float(np.mean(
        losses[-w:])), seconds_per_iteration=float(np.mean([float(r["seconds"]) for r in log])))


# ---------------------------------------------------------------- command line

def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=str(HERE / "config.toml"))
    ap.add_argument("--memory-test", default=str(DEFAULT_MEMORY_TEST))
    ap.add_argument("--timing", default=str(DEFAULT_TIMING))
    ap.add_argument("--cache-dir", default=None, help="default: [data] cache_dir")
    ap.add_argument("--splits-csv", default=None, help="default: [data] splits_csv")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    # test hook only, never set by a real run: quick run length (>= 50, even)
    ap.add_argument("--quick-iterations", type=int, default=QUICK_ITERATIONS,
                    help=argparse.SUPPRESS)
    return ap.parse_args(argv)


def new_run_dir(out, chash):
    base = f"{datetime.now(UTC):%Y%m%d-%H%M%S}-{chash[:8]}"
    d, k = Path(out) / base, 2
    while d.exists():
        d, k = Path(out) / f"{base}-{k}", k + 1
    assert_writable_output(d)
    d.mkdir(parents=True)
    return d


def _path_record(path, data):
    return None if data is None else {"path": str(path), "config_hash": data.get("config_hash")}


def prepare_new(args):
    """Guards, effective config and a fresh run record. Returns (cfg, rec, run_dir, cdir) or
    an exit code."""
    base = load_config(args.config)
    if args.seed is not None:
        base["seed"] = args.seed
    splits_csv = Path(args.splits_csv) if args.splits_csv else cache.repo_path(
        base["data"]["splits_csv"])
    mt = tm = None
    if not args.quick:
        for p in (args.memory_test, args.timing):
            if not Path(p).is_file():
                print(f"FAIL: {p} not found" + (" (run the Kaggle pilot first, AC-10)"
                                                 if p == args.timing else ""))
                return 2
        tm = _read_json(args.timing)
    if Path(args.memory_test).is_file():  # --quick records it but does not match it
        mt = _read_json(args.memory_test)
    errors = check_config(base, None if args.quick else mt, tm,
                          n_cache_cases(splits_csv) if tm else None)
    cfg = quick_config(base, args.quick_iterations) if args.quick else base
    ccfg = cache.with_cache_dir(cfg, args.cache_dir)
    cdir = cache.cache_dir(ccfg)
    train_cases, select = run_cases(cfg, splits_csv, cdir, args.quick)
    if not errors:
        errors = check_cases(ccfg, train_cases, select)
    if errors:
        print("FAIL: " + "; ".join(errors[:5]))
        return 2
    chash = config_hash(cfg)
    run_dir = new_run_dir(args.out, chash)
    t = cfg["train"]
    rec = RunRecord(
        run_dir, extra_keys=EXTRA_KEYS,
        defaults={"val_history": [], "resumes": [], "orphans": []},
        run_id=run_dir.name, seed=cfg["seed"], config_hash=chash, quick=args.quick,
        cache_dir=str(cdir), cache_hash=cache.read_cache_json(cdir)["preprocess_hash"],
        memory_test=_path_record(args.memory_test, mt),
        timing=_path_record(args.timing, tm), checkpoint_every=t["checkpoint_every"],
        train_cases=train_cases, val_cases=select, iterations=t["iterations"],
        val_every=t["val_every"], patch=t["patch"], amp=t["amp"], grad_clip=t["grad_clip"],
        n_params=sum(p.numel() for p in build_model(cfg).parameters() if p.requires_grad))
    dump_config(cfg, run_dir / "config.toml")
    return cfg, rec, run_dir, cdir, None


def prepare_resume(args):
    """AC-12: the resume guards and the cut back. Returns (cfg, rec, run_dir, cdir, state) or
    an exit code."""
    run_dir = Path(args.resume)
    if args.quick or args.seed is not None:
        print("FAIL: --resume uses the run's own config; do not pass --quick or --seed")
        return 2
    if not (run_dir / "run.json").is_file():
        print(f"FAIL: no run.json in {run_dir}")
        return 2
    old = load_run(run_dir)
    cfg = load_config(run_dir / "config.toml")
    cdir = cache.cache_dir(cache.with_cache_dir(cfg, args.cache_dir))
    info = cache.read_cache_json(cdir) or {}
    last = run_dir / "checkpoints" / "last.pt"
    reason = None
    if old["status"] == "ok":
        reason = "the run finished ok; a finished run is final"
    elif pid_alive(run_dir / "train.pid"):
        reason = f"train.pid names a live process on {socket.gethostname()}"
    elif config_hash(cfg) != old["config_hash"]:
        reason = "the run's config.toml no longer matches its config hash"
    elif info.get("preprocess_hash") != old["cache_hash"]:
        reason = f"the cache in {cdir} is not the one the run trained on"
    elif not last.is_file():
        reason = "no checkpoints/last.pt to resume from"
    if reason:
        print(f"FAIL: resume refused: {reason}")
        return 2
    ckpt = run_dir / "checkpoints"
    for tmp in ckpt.glob("*.tmp"):  # a save cut off before its rename
        tmp.unlink()
    state = load_checkpoint(last)
    k = int(state["iteration"])
    commit = git_info()[0]
    if commit != old["git_commit"]:
        print(f"WARNING: git commit {commit} differs from the run's {old['git_commit']}")
    _, cut_train = cut_rows(run_dir / "train_log.csv", TRAIN_LOG_COLUMNS, k)
    kept_val, cut_val = cut_rows(run_dir / "val_log.csv", VAL_LOG_COLUMNS, k)
    seconds = {p["iteration"]: p.get("seconds") for p in old.get("val_history") or []}
    history = history_from_val_log(kept_val, seconds)
    orphans = list(old.get("orphans") or [])  # carried across every resume
    best_pt = ckpt / "best.pt"
    b_it = int(load_checkpoint(best_pt)["iteration"]) if best_pt.is_file() else None
    if b_it is not None and b_it > k:
        # cannot happen with the AC-11 order; keep the weights, the check fails the run
        name = f"best_orphan_{b_it}.pt"
        os.replace(best_pt, best_pt.with_name(name))
        orphans.append({"kind": "orphan", "file": name, "iteration": b_it})
        print(f"WARNING: best.pt (iteration {b_it}) is newer than last.pt ({k}); kept as {name}")
        if state["best_iteration"] != k:
            # AC-12 keeps the best from last.pt, but the orphan overwrote its weights
            print(f"WARNING: no file holds the best weights (iteration "
                  f"{state['best_iteration']}); check_baseline.py will fail this run, so a "
                  "fresh run is needed for the thesis")
        b_it = None
    if state["best_iteration"] == k and (b_it is None or b_it < k):
        # a crash between the last.pt and best.pt writes: last.pt holds the best weights
        _atomic_save(best_state(state["model"], k, state["config_hash"], state["best_score"]),
                     best_pt)
        orphans.append({"kind": "best_from_last", "iteration": k})
        print(f"rebuilt best.pt from last.pt (iteration {k})")
    entry = {"from_iteration": k, "utc": datetime.now(UTC).isoformat(timespec="seconds"),
             "previous_status": old["status"], "git_commit": commit,
             "commit_changed": commit != old["git_commit"], "cut_train_rows": cut_train,
             "cut_val_rows": cut_val}
    data = {key: v for key, v in old.items() if key != "status"}
    data.update(reason=None, failure=None, failed_iteration=None, val_history=history,
                best_score=state["best_score"], best_iteration=state["best_iteration"],
                final_score=history[-1]["score"] if history else None, orphans=orphans,
                resumes=[*(old.get("resumes") or []), entry], cache_dir=str(cdir))
    rec = RunRecord(run_dir, extra_keys=EXTRA_KEYS, defaults=data)
    print(f"resuming {run_dir} from iteration {k}")
    return cfg, rec, run_dir, cdir, state


def _sigterm_handler(main_pid):
    def handler(signum, frame):
        if os.getpid() == main_pid:  # loader workers inherit the handler and ignore it
            raise KeyboardInterrupt("SIGTERM")
    return handler


def main(argv=None):
    args = parse(argv)
    try:
        prepared = prepare_resume(args) if args.resume else prepare_new(args)
    except ValueError as e:
        print(f"FAIL: {e}")
        return 2
    if isinstance(prepared, int):
        return prepared
    cfg, rec, run_dir, cdir, state = prepared
    pid_file = run_dir / "train.pid"
    pid_file.write_text(f"{os.getpid()} {socket.gethostname()}\n")
    try:
        old_handler = signal.signal(signal.SIGTERM, _sigterm_handler(os.getpid()))
    except ValueError:  # not the main thread
        old_handler = None
    t0 = time.perf_counter()
    status, reason, code = "failed", None, 1
    try:
        device = pick_device(args.device)
        commit, dirty = git_info()
        rec.update(git_commit=commit, git_dirty=dirty, device=str(device),
                   gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                   versions=versions())
        rec.write()
        print(f"run {run_dir}\nconfig hash {rec.data['config_hash']}, seed {cfg['seed']}, "
              f"commit {commit}", flush=True)
        train(cfg, rec, run_dir, cdir, device, state)
        status, code = "ok", 0
    except KeyboardInterrupt as e:
        status, reason, code = "interrupted", str(e) or "KeyboardInterrupt", 130
    except NonFiniteLoss as e:
        reason = failed_reason(e)
        f = e.failure or {}
        rec.update(failure=f, failed_iteration=f.get("iteration"))
    except Exception as e:  # CUDA out of memory, anything else
        reason = failed_reason(e)
    finally:
        if old_handler is not None:
            signal.signal(signal.SIGTERM, old_handler)
        try:
            det = determinism_state()
        except Exception:  # never let the record step hide the real reason
            det = None
        prev = rec.data.get("wall_time_s") or 0.0
        if status != "failed":
            rec.update(failed_iteration=None)
        rec.update(status=status, reason=reason, determinism=det,
                   wall_time_s=prev + time.perf_counter() - t0)
        rec.write()
        pid_file.unlink(missing_ok=True)
    print(f"{status.upper()}: {run_dir}" + (f" ({reason})" if reason else ""))
    return code


if __name__ == "__main__":
    sys.exit(main())
