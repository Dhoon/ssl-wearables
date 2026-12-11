"""Shared utilities: paths, device selection, seeding, KST logging, git info."""
import datetime as dt
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

KST = dt.timezone(dt.timedelta(hours=9))


def now_kst(fmt="%Y-%m-%d %H:%M:%S"):
    return dt.datetime.now(KST).strftime(fmt)


def resolve_path(p):
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def resolve_device(name="auto"):
    """auto -> cuda if available else cpu. Never forces CUDA."""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name.startswith("cuda") and not torch.cuda.is_available():
        print(f"[warn] {name} requested but CUDA unavailable -> cpu")
        return torch.device("cpu")
    return torch.device(name)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def git_info():
    def run(*a):
        try:
            return subprocess.check_output(["git", *a], cwd=REPO_ROOT,
                                           stderr=subprocess.DEVNULL).decode().strip()
        except Exception:
            return None
    return {"commit": run("rev-parse", "HEAD"),
            "dirty": bool(run("status", "--porcelain")) if run("rev-parse", "HEAD") else None}


class Logger:
    """print() replacement that prefixes each line with KST time and appends to a file."""

    def __init__(self, path=None):
        self.path = Path(path) if path else None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, *args):
        msg = " ".join(str(a) for a in args)
        lines = [f"{now_kst('%m-%d %H:%M:%S')} {l}" for l in msg.splitlines() or [""]]
        out = "\n".join(lines)
        print(out, flush=True)
        if self.path:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(out + "\n")


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=_json_default),
                    encoding="utf-8")


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def env_summary(device):
    return {"python": sys.version.split()[0], "torch": torch.__version__,
            "cuda_build": torch.version.cuda, "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "cpu_count": os.cpu_count(), "numpy": np.__version__}
