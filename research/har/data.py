"""Datasets for HARNET fine-tuning.

RecoFit: windows are sliced on the fly from the pre-computed 30 Hz signal (no repeated preprocessing).
ADL    : the bundled data/adl_30hz_clean windows (smoke test only).

Augmentation reuses the upstream transforms used by downstream_task_evaluation.py
(sslearning.data.datautils.RandomSwitchAxis + RotationAxis).
"""
import json

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from research.har.common import resolve_path

WIN_SEC_TO_MODEL = {5: "harnet5", 10: "harnet10", 30: "harnet30"}
MODEL_TO_SEC = {v: k for k, v in WIN_SEC_TO_MODEL.items()}


def upstream_augment():
    """Return the upstream fine-tuning augmentation (axis switch + random rotation)."""
    from sslearning.data.datautils import RandomSwitchAxis, RotationAxis
    switch, rotate = RandomSwitchAxis(), RotationAxis()

    def f(x):  # x: torch (3, L) float32
        x = rotate(switch(x))
        return torch.as_tensor(np.asarray(x), dtype=torch.float32)
    return f


class WindowDataset(Dataset):
    def __init__(self, signal, starts, y, win_len, transform=None):
        self.signal = signal          # np.float32 (S, 3), shared
        self.starts = np.asarray(starts, dtype=np.int64)
        self.y = np.asarray(y, dtype=np.int64)
        self.L = int(win_len)
        self.transform = transform

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, i):
        s = self.starts[i]
        x = torch.from_numpy(np.ascontiguousarray(self.signal[s:s + self.L].T))  # (3, L)
        if self.transform is not None:
            x = self.transform(x)
        return x, self.y[i]


class RecoFitData:
    """Loads data/recofit/processed/<ver> for one window length."""

    def __init__(self, data_dir, sec):
        d = resolve_path(data_dir)
        self.dir = d
        self.sec = sec
        self.signal = np.load(d / "signal.npy", mmap_mode=None)
        z = np.load(d / f"windows_{sec}.npz")
        self.w = {k: z[k] for k in z.files}
        self.win_len = int(self.w["win_len"])
        meta = json.loads((d / "classes.json").read_text(encoding="utf-8"))
        self.classes = meta["classes"]
        self.split = json.loads((d / "split.json").read_text(encoding="utf-8"))
        self.report = json.loads((d / "prep_report.json").read_text(encoding="utf-8"))

    def index(self, split, stride_sec=None):
        """Indices of windows in `split`, optionally sub-sampled to a coarser centre stride."""
        idx = np.flatnonzero(self.w["split"] == split)
        if stride_sec:
            step = max(1, int(round(stride_sec / 2.5)))
            idx = idx[self.w["grid_k"][idx] % step == 0]
        return idx

    def dataset(self, idx, transform=None):
        return WindowDataset(self.signal, self.w["start"][idx], self.w["y"][idx],
                             self.win_len, transform)

    def meta(self, idx):
        keys = ["start", "visit", "subject", "center_s", "t_start", "t_end", "y", "y_center5",
                "max_frac", "mixed", "occ", "excl_frac", "grid_k"]
        return {k: self.w[k][idx] for k in keys}


class ADLData:
    """Bundled ADL sample (10 s windows, 30 Hz). Smoke test only: last subject = test, previous = val."""

    def __init__(self, data_dir="data/adl_30hz_clean"):
        d = resolve_path(data_dir)
        X = np.load(d / "X.npy").astype(np.float32)          # (N, 300, 3)
        Y = np.load(d / "Y.npy", allow_pickle=True)
        P = np.load(d / "pid.npy", allow_pickle=True)
        self.classes = sorted(set(Y.tolist()))
        self.y = np.array([self.classes.index(v) for v in Y])
        self.signal = X.reshape(-1, 3)                       # windows laid end to end
        self.starts = np.arange(len(X)) * X.shape[1]
        self.win_len = X.shape[1]
        subj = sorted(set(P.tolist()))
        self.groups = {"test": [subj[-1]], "val": [subj[-2]], "train": subj[:-2]}
        self.pid = P

    def index(self, split, stride_sec=None):
        return np.flatnonzero(np.isin(self.pid, self.groups[split]))

    def dataset(self, idx, transform=None):
        return WindowDataset(self.signal, self.starts[idx], self.y[idx], self.win_len, transform)

    def meta(self, idx):
        return {"y": self.y[idx], "subject": self.pid[idx].astype(str)}
