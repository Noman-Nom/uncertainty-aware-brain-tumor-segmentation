"""Config loading, config hash, git and version info, and the run record run.json.

Spec 0002 (from qarar-research 62caa5e, common/runlog.py). The sibling's tracer keys are replaced
by a small common set; each experiment passes its own extra keys to RunRecord.
"""
import hashlib
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import monai
import nibabel
import numpy
import pandas
import scipy
import torch

# present in every run.json of every experiment (null where not yet known)
RUN_KEYS = (
    "run_id", "status", "reason", "config_hash", "git_commit", "git_dirty", "seed", "data_dir",
    "device", "gpu", "versions", "determinism", "wall_time_s",
)
STATUSES = ("running", "ok", "failed", "interrupted")


def load_config(path):
    with open(path, "rb") as f:
        return tomllib.load(f)


def config_hash(cfg):
    """sha256 of the effective config serialised as sorted key JSON."""
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def _toml_value(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int | float):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v)
    if isinstance(v, list):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    raise TypeError(f"cannot write {type(v).__name__} to TOML")


def dump_config(cfg, path):
    """Write a config of scalars and one level of tables back to TOML (stdlib has no writer)."""
    lines = [f"{k} = {_toml_value(v)}" for k, v in cfg.items() if not isinstance(v, dict)]
    for k, v in cfg.items():
        if isinstance(v, dict):
            lines += ["", f"[{k}]"] + [f"{kk} = {_toml_value(vv)}" for kk, vv in v.items()]
    Path(path).write_text("\n".join(lines) + "\n")
    assert load_config(path) == cfg, "config did not round trip through TOML"


def git_info():
    """(commit, dirty) of the repo this file lives in; (None, None) outside git."""
    repo = Path(__file__).resolve().parents[2]

    def run(*a):
        return subprocess.run(["git", *a], cwd=repo, capture_output=True, text=True,
                              check=True).stdout

    try:
        return run("rev-parse", "HEAD").strip(), bool(run("status", "--porcelain").strip())
    except (OSError, subprocess.CalledProcessError):
        return None, None


def versions():
    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "monai": monai.__version__,
        "nibabel": nibabel.__version__,
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "scipy": scipy.__version__,
    }


class RunRecord:
    """run.json: written as `running` at start, rewritten at exit.

    extra_keys: the experiment's own keys, added after RUN_KEYS. defaults: their start values.
    """

    def __init__(self, run_dir, extra_keys=(), defaults=None, **fields):
        self.path = Path(run_dir) / "run.json"
        self.keys = RUN_KEYS + tuple(k for k in extra_keys if k not in RUN_KEYS)
        self.data = dict.fromkeys(self.keys)
        self.data.update(status="running", **(defaults or {}))
        self.update(**fields)
        self.write()

    def update(self, **fields):
        unknown = set(fields) - set(self.keys)
        assert not unknown, f"unknown run.json keys: {unknown}"
        assert fields.get("status", "running") in STATUSES
        self.data.update(fields)

    def write(self):
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.data, indent=2))
        os.replace(tmp, self.path)


def load_run(run_dir):
    return json.loads((Path(run_dir) / "run.json").read_text())
