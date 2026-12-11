"""Environment check for local CPU and Brev GPU runs.

Prints and saves:
- Python, torch, CUDA and GPU info, plus key package versions
- harnet5/10/30 loading (backbone weights compared with the checkpoint)
- dummy forward output shapes, parameter counts and latency
- forward on the bundled ADL sample (data/adl_30hz_clean), if present

Usage (from the repository root):
    python research/scripts/check_env.py                 # device auto
    python research/scripts/check_env.py --device cpu
    python research/scripts/check_env.py --out runs/env_check/env.json

The device is chosen automatically (CUDA if available, otherwise CPU).
CUDA is never required.
"""
import argparse
import datetime as dt
import importlib
import json
import os
import platform
import socket
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

KST = dt.timezone(dt.timedelta(hours=9))
MODELS = [
    ("harnet5", 5, "mtl_5_best.mdl"),
    ("harnet10", 10, "mtl_best.mdl"),
    ("harnet30", 30, "mtl_30_best.mdl"),
]
SAMPLE_RATE = 30


def now_kst():
    return dt.datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S KST")


def resolve_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name.startswith("cuda") and not torch.cuda.is_available():
        print(f"[warn] {name} requested but CUDA is unavailable -> using cpu")
        return torch.device("cpu")
    return torch.device(name)


def package_versions():
    out = {}
    for pkg in ["numpy", "scipy", "pandas", "sklearn", "matplotlib", "tqdm",
                "hydra", "omegaconf", "imblearn", "torchvision"]:
        try:
            out[pkg] = getattr(importlib.import_module(pkg), "__version__", "?")
        except Exception:
            out[pkg] = None  # not installed
    return out


def system_info(device):
    info = {
        "time": now_kst(),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "device": str(device),
        "cpu_count": os.cpu_count(),
        "packages": package_versions(),
    }
    if torch.cuda.is_available():
        info["gpus"] = [
            {"name": torch.cuda.get_device_name(i),
             "memory_gb": round(torch.cuda.get_device_properties(i).total_memory / 1e9, 2)}
            for i in range(torch.cuda.device_count())
        ]
    return info


def timed_forward(model, x, device, repeat=5):
    with torch.no_grad():
        model(x)  # warm-up
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(repeat):
            y = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
    return y, (time.perf_counter() - t0) / repeat * 1000


def check_model(hubconf, name, sec, ckpt, device, batch):
    path = REPO_ROOT / "model_check_point" / ckpt
    res = {"model": name, "checkpoint": ckpt, "exists": path.exists()}
    if not path.exists():
        res["error"] = f"checkpoint not found: {path}"
        return res
    # load_weights in hubconf calls torch.load(map_location=my_device), so CPU-only machines work
    model = getattr(hubconf, name)(pretrained=True, class_num=5, my_device="cpu")
    sd = torch.load(path, map_location="cpu")
    stripped = {k.split(".", 1)[1]: v for k, v in sd.items()}
    msd = model.state_dict()
    fe_keys = [k for k in msd if k.startswith("feature_extractor")]
    res["backbone_tensors"] = len(fe_keys)
    res["backbone_equal_to_ckpt"] = sum(
        k in stripped and torch.equal(msd[k], stripped[k]) for k in fe_keys)
    res["params_total"] = sum(p.numel() for p in model.parameters())
    res["params_backbone"] = sum(p.numel() for p in model.feature_extractor.parameters())

    model.to(device).eval()
    T = SAMPLE_RATE * sec
    x = torch.randn(batch, 3, T, device=device)
    with torch.no_grad():
        feat = model.feature_extractor(x)
    y, ms = timed_forward(model, x, device)
    res.update({
        "input_shape": list(x.shape),
        "feature_shape": list(feat.shape),
        "logits_shape": list(y.shape),
        "finite": bool(torch.isfinite(y).all()),
        "forward_ms_per_batch": round(ms, 2),
        "ok": res["backbone_equal_to_ckpt"] == len(fe_keys) and list(y.shape) == [batch, 5],
    })
    return res


def check_adl(hubconf, device):
    d = REPO_ROOT / "data" / "adl_30hz_clean"
    if not (d / "X.npy").exists():
        return {"skipped": f"not found: {d}"}
    X = np.load(d / "X.npy")
    Y = np.load(d / "Y.npy", allow_pickle=True)
    model = hubconf.harnet10(pretrained=True, class_num=5, my_device="cpu").to(device).eval()
    xb = torch.from_numpy(np.transpose(X[:16], (0, 2, 1)).astype("f4")).to(device)
    with torch.no_grad():
        y = model(xb)
    return {"X_shape": list(X.shape), "n_classes": int(len(np.unique(Y))),
            "value_range": [float(X.min()), float(X.max())],
            "harnet10_logits_shape": list(y.shape), "ok": list(y.shape) == [16, 5]}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:N")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", default="runs/env_check/env.json",
                    help="output JSON path (relative to the repository root)")
    args = ap.parse_args()

    torch.manual_seed(0)
    device = resolve_device(args.device)
    import hubconf  # noqa: E402  (repository root on sys.path)

    report = {"system": system_info(device), "models": [], "adl": None}
    print(json.dumps(report["system"], indent=2, ensure_ascii=False))
    for name, sec, ckpt in MODELS:
        r = check_model(hubconf, name, sec, ckpt, device, args.batch)
        report["models"].append(r)
        print(f"[{name}] ok={r.get('ok')} in={r.get('input_shape')} feat={r.get('feature_shape')} "
              f"out={r.get('logits_shape')} params={r.get('params_total'):,} "
              f"{r.get('forward_ms_per_batch')} ms/batch {r.get('error', '')}")
    report["adl"] = check_adl(hubconf, device)
    print("[adl]", report["adl"])

    all_ok = all(m.get("ok") for m in report["models"]) and report["adl"].get("ok", True)
    report["all_ok"] = all_ok
    out = REPO_ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"ALL_OK={all_ok}  saved -> {out}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
