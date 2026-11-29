# Running the baseline on Kaggle (spec 0004, milestone 3)

You train the RQ1 baseline on a free Kaggle GPU (ADR 0002). This takes **two Kaggle sessions** with one AI commit in between, because `train.py` refuses a full run until the clone holds the Kaggle pilot's timing and the training length that the rule AC-10 picks from it:

1. **Session A, the pilot** (short): data check, a 16 case cache, and `memory_test.py --timing-only` at the laptop's choice (patch 128, amp). It writes `timing.json`.
2. **AI commit**: `timing.json` becomes `experiments/0003-baseline/timing.kaggle.json`; `iterations_rule` sets `iterations`, `val_every = iterations / 10` and `warmup = iterations // 50` in `config.toml`; ADR 0002 gets the Kaggle timing and the session projection. The AI then writes that commit's SHA into the Session B pin below. Before that commit, the AI checks `timing.json`: `gpu` is not null and is the T4 name (`Tesla T4`, as torch reports it), `error` is null, `oom` is false, `patch` is 128, `precision` is `amp`, and `s_per_iter`, `val_s` and `seconds_per_case` are set. Any other value means no commit, and the plan goes back to the main chat.
3. **Session B, the full run** (at most 11 projected hours, by AC-10): full cache, verify, train, evaluate, table, check.

So "training gated on the pilot" (AC-20) holds across the two sessions: Session B trains only from a commit that contains the pilot's file, and `train.py` itself refuses (exit 2) when `iterations` does not match the rule.

## The three gates (spec 0004, Blockers)

No Kaggle run happens while a gate is open.

| Gate | State on 2026-11-30 |
| --- | --- |
| 1. BraTS data terms | **Open for use**: you confirmed that this thesis may use BraTS, also on Kaggle, and the sibling's private tar (`data/DATA.md`). |
| 2. Private repo | **Decided, still to do by you**: a fine grained GitHub token, read only, for this one repo (Repository access: only `uncertainty-aware-brain-tumor-segmentation`; Permissions: Contents, Read only). Store it in Kaggle as the secret **`GITHUB_READ_TOKEN`**. The repo stays private. |
| 3. Shared GPU quota | **Check before each session**: about 30 GPU hours a week on the account you share with the sibling (the sibling's report, to confirm on Kaggle's quota page). The hours are below. |

## GPU hours (check them against the quota)

- **Session A**: short. Unpack, a 16 case cache, and one 200 step combination plus two full grid predictions. Not measured on Kaggle yet; on the laptop the same combination took a few minutes.
- **Session B**: at most **11 hours** by construction. The rule picks the largest length from 20,000 to 50,000 iterations whose projected session (1,070 cached cases, training, 10 validation points, 30 minutes of setup and evaluation) fits 11 hours on the pilot's GPU. The AI writes the exact projection here and in ADR 0002 after Session A. No Kaggle speed is guessed before then.
- Kaggle's session limit is taken as **12 hours** (spec 0004, AC-10). Web sources agree on 12 hours for GPU notebooks, but none of them is Kaggle's own page, so check the limit in the notebook's session panel. If Kaggle now shows less than 12 hours, stop: the 11 hour rule needs `/architect`, not a quiet change.

## Before either session

- Your Kaggle account must be phone verified, or the GPU options stay hidden.
- New notebook, **Settings**: **Accelerator** = **GPU T4 x2** (one GPU is used). Do not pick P100: `uv.lock` pins torch 2.15.0 with CUDA 13 libraries (`nvidia-cudnn-cu13`), which have no kernels for the P100's Pascal GPU. **Internet** = on (the clone and `uv sync` need it).
- **Add Input**, **Your Datasets**: add the private dataset that holds `brats-gli-train.tar.bin` (13,394,974,720 bytes, made for the sibling thesis; the sibling's runbook names it `muhammadnomanned/brats-gli-train`; **slug to confirm by you**). The cell finds the tar wherever Kaggle mounts it, so the slug does not change the code.
- **Add-ons**, **Secrets**: attach `GITHUB_READ_TOKEN` to this notebook.
- Each block below is one cell. Every command runs through `run()`, which stops the notebook on a nonzero exit code, so a failed check can never let the next cell train or score.

## Cell 1 (both sessions): pinned code and environment

Set `PIN` to the session's commit (see each session). The token is read from Kaggle Secrets, never printed, and removed from the clone's remote straight after the fetch.

```python
PIN = "<SHA from the session below>"
REPO_URL = "github.com/Noman-Nom/uncertainty-aware-brain-tumor-segmentation.git"
CACHE = "/tmp/cache-0003"            # one cache path for every command in every session
OUT = "/kaggle/working/results/0003-baseline"

import os, subprocess
os.environ["UV_PROJECT_ENVIRONMENT"] = "/tmp/venv"
os.environ["UV_LINK_MODE"] = "copy"
os.environ["BRATS_DATA_DIR"] = "/tmp/brats/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData"

def run(cmd):
    """Run a shell command, stream its output, stop the notebook on a nonzero exit."""
    print("$", cmd, flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait() != 0:
        raise RuntimeError(f"STOP: exit {p.returncode}: {cmd}")

from kaggle_secrets import UserSecretsClient
tok = UserSecretsClient().get_secret("GITHUB_READ_TOKEN")
subprocess.run(["rm", "-rf", "/tmp/repo"], check=True)   # so the cell can run twice
os.makedirs("/tmp/repo", exist_ok=True)
os.chdir("/tmp/repo")
for args in (["git", "init", "-q"],
             ["git", "remote", "add", "origin", f"https://Noman-Nom:{tok}@{REPO_URL}"],
             ["git", "fetch", "-q", "--depth", "1", "origin", PIN],
             ["git", "checkout", "-q", "FETCH_HEAD"],
             ["git", "remote", "set-url", "origin", f"https://{REPO_URL}"]):
    r = subprocess.run(args, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("STOP: " + " ".join(args[:2]) + ": "
                           + (r.stdout + r.stderr).replace(tok, "***"))
del tok
head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
assert head == PIN, f"STOP: HEAD {head} is not the pin {PIN}"
print("commit", head)
run("pip install -q uv")
run("uv sync --frozen")
run('uv run python -c "import torch; assert torch.cuda.is_available(), torch.version.cuda; '
    'print(torch.cuda.get_device_name(0))"')   # never let the pilot or training fall back to CPU
run("nvidia-smi --query-gpu=name,driver_version --format=csv,noheader")
```

The code, the environment, the data and the cache live in `/tmp`, so they do not fill `/kaggle/working`, the folder Kaggle saves as Output. `uv sync --frozen` installs exactly what `uv.lock` pins.

## Cell 2 (both sessions): unpack and check the data

```python
import csv, glob
TAR = glob.glob("/kaggle/input/**/brats-gli-train.tar.bin", recursive=True)[0]
print(TAR, os.path.getsize(TAR))
run(f"mkdir -p /tmp/brats && tar -xf {TAR} -C /tmp/brats")
root = os.environ["BRATS_DATA_DIR"]
folders = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
ids = sorted(r["case_id"] for r in csv.DictReader(open("data/splits/splits.csv")))
assert len(folders) == 1251, f"STOP: {len(folders)} case folders, expected 1251"
assert folders == ids, "STOP: case folders differ from data/splits/splits.csv"
need = ("t1n", "t1c", "t2w", "t2f", "seg")
missing = [f"{c}-{m}" for c in folders for m in need
           if not os.path.isfile(os.path.join(root, c, f"{c}-{m}.nii.gz"))]
assert not missing, f"STOP: {len(missing)} files missing, first {missing[:3]}"
print("DATA OK: 1251 case folders equal splits.csv, 5 files each")
run("df -h /tmp /kaggle/working")
```

This is the data check `data/DATA.md` asks for. It compares the unpacked copy with our committed split (1,251 case IDs, every one with its 4 modalities and the mask), which is deterministic and takes seconds. Rerunning the audit to compare the `cases.csv` sha256 would spend GPU session time on 1,251 volumes, and float rounding on another CPU could give a false alarm. The cache check in the next cells (`preprocess.py --verify`) then recomputes cases from the raw files.

## Session A: the pilot

**Pin**: `PIN = "a22f353cb660b1364f34b363e31961236f15b479"`, the `main` commit that holds all the baseline code this session runs (the runbook commit after it changes no code). Then cells 1 and 2, then:

**Cell A3: a 16 case cache, the pilot, and the disk projection**

```python
run(f"uv run python experiments/0003-baseline/preprocess.py --splits train --limit 16 --cache-dir {CACHE}")
run(f"uv run python experiments/0003-baseline/preprocess.py --verify --cache-dir {CACHE}")
run(f"uv run python experiments/0003-baseline/memory_test.py --timing-only --patch 128 "
    f"--precision amp --cache-dir {CACHE} --out {OUT}/memory_test")
size = sum(os.path.getsize(p) for p in glob.glob(f"{CACHE}/*.npz"))
n = len(glob.glob(f"{CACHE}/*.npz"))
print(f"cache {n} cases {size / 2**30:.2f} GiB; full 1,070 cases about "
      f"{size / n * 1070 / 2**30:.1f} GiB")
run("df -h /tmp")
```

Patch 128 and amp come from the laptop memory test (`memory_test.laptop.json`, AC-6); the pilot never changes them. The local cache is about 28 MB per case, so the full cache should be about 30 GB, next to about 13 GB of unpacked data in `/tmp` (an estimate; the last line shows Kaggle's free space).

Run it with **Save Version**, **Save & Run All (Commit)**.

**Paste back** (the last 2 lines of each): `uv sync`, the `nvidia-smi` line, `DATA OK`, `preprocess.py`, `preprocess.py --verify`, `memory_test.py --timing-only`, the cache size line and `df -h /tmp`. Also download `timing.json` from the version's **Output** (`results/0003-baseline/memory_test/<run_id>/timing.json`) into the same path in your local repo. The AI then makes the commit in step 2 above. If `memory_test.py` prints `FAIL`, or the projected cache does not fit the free space, stop: the AI takes it to `/architect`.

## Session B: the full run

**Pin**: `PIN = "<SHA written here by the AI after Session A>"`, the commit that adds `timing.kaggle.json` and the rule's `iterations`. The same SHA is used for every resume of this run. Then cells 1 and 2, then:

**Cell B3: full cache and its check**

```python
run(f"uv run python experiments/0003-baseline/preprocess.py --cache-dir {CACHE}")
run(f"uv run python experiments/0003-baseline/preprocess.py --verify --cache-dir {CACHE}")
```

All 886 train and 184 val cases (1,070, the count the rule assumes). `preprocess.py` refuses `test` and stops with exit 2 if the disk is too small.

**Cell B4: the GPU must be the pilot's GPU, then train**

```python
import json
want = json.load(open("experiments/0003-baseline/timing.kaggle.json"))["gpu"]
have = subprocess.run(["uv", "run", "python", "-c",
                       "import torch; print(torch.cuda.get_device_name(0))"],
                      capture_output=True, text=True, check=True).stdout.strip()
assert have == want, f"STOP: GPU {have!r}, but the pilot timed {want!r}"
run(f"uv run python experiments/0003-baseline/train.py --cache-dir {CACHE} --out {OUT}")
```

AC-10 times "the GPU that will train it", so another GPU stops the run. `train.py` checks the config against `memory_test.laptop.json` and `timing.kaggle.json` before any GPU work.

**Cell B5: evaluation, table and check**

```python
RUN = sorted(glob.glob(f"{OUT}/2*/"))[-1]
print(RUN)
run(f"uv run python experiments/0003-baseline/evaluate.py --run {RUN} --cache-dir {CACHE}")
run(f"uv run python experiments/0003-baseline/make_table.py --run {RUN} "
    f"--out /kaggle/working/0003-baseline-val.tex")
run(f"uv run python experiments/0003-baseline/check_baseline.py {RUN} --cache-dir {CACHE}")
```

Run it with **Save Version**, **Save & Run All (Commit)**. You can close the browser; the run keeps going.

**Paste back** (the last 2 lines of each): the `nvidia-smi` line, `DATA OK`, `preprocess.py`, `preprocess.py --verify`, `train.py`, `evaluate.py`, `make_table.py`, `check_baseline.py`. Then download the **Output** run folder `results/0003-baseline/<run_id>/` into `results/0003-baseline/` of your local repo (git ignores it; it holds the checkpoints) and rebuild the table there with `uv run python experiments/0003-baseline/make_table.py --run results/0003-baseline/<run_id>`, so the thesis table comes from the repo copy.

## After a session dies

`train.py` writes `last.pt` every 1,000 iterations and at every validation point, and Kaggle's stop signal (SIGTERM) ends it as `interrupted` (exit 130), so a resume loses at most 1,000 iterations. Kaggle may not save the Output of a version that ran out of time or crashed; if the dead version has no Output with the run folder, the run is lost and starts again in a new Session B.

1. New version with the same settings, inputs and secret, and the **same Session B pin**. **Add Input**: the dead version's Output.
2. Run cells 1, 2 and B3 again. The cache in `/tmp` is gone; rebuilding it gives the same cache hash, which the resume checks.
3. Copy the run folder back and resume, then run cell B5:

```python
import shutil
OLD = sorted(glob.glob("/kaggle/input/**/results/0003-baseline/2*/", recursive=True))[-1]
RUN = f"{OUT}/" + os.path.basename(OLD.rstrip("/"))
shutil.copytree(OLD, RUN)
if os.path.exists(f"{RUN}/train.pid"):
    os.remove(f"{RUN}/train.pid")   # a pid from the dead machine; harmless to remove
run(f"uv run python experiments/0003-baseline/train.py --resume {RUN} --cache-dir {CACHE}")
```

The resume uses the run's own `config.toml`, deletes stale `checkpoints/*.tmp`, and rebuilds `best.pt` from `last.pt` when the crash fell between those two writes. It refuses (exit 2) a run that already finished ok, a changed config or cache hash, or a missing `last.pt`. Paste back its last 2 lines and those of cell B5.
