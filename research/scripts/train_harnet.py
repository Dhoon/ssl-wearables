"""Full fine-tuning of one pretrained HARNET (5/10/30 s) on RecoFit (or ADL smoke test).

Same recipe as downstream_task_evaluation.py (flip_net_ft, freeze_weight=false):
  pretrained backbone (hubconf.harnetX, classifier excluded) + EvaClassifier, Adam(lr 1e-4, amsgrad),
  inverse-frequency weighted CrossEntropy, early stopping on val loss (patience 5),
  axis-switch + rotation augmentation on train windows.

Outputs: runs/<RUN>/
  config.json, log/train.log (KST), history.csv
  models/best.pt                 (checkpoint; stays on the server, never copied to the PC)
  result/metrics.json            test/val metrics, pure vs mixed, timing
  result/confusion_test.csv
  result/{test,val}_predictions.npz  probs, entropy, pred, y, timestamps, occupancy, mixed, ...

Examples (repo root):
  python research/scripts/train_harnet.py --dataset adl --model harnet10 --run smoke_adl_h10 --max-epochs 2
  python research/scripts/train_harnet.py --model harnet10 --run recofit_h10_s42
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.har.common import (Logger, resolve_device, resolve_path, set_seed, git_info,  # noqa: E402
                                 save_json, env_summary, now_kst)
from research.har.data import RecoFitData, ADLData, MODEL_TO_SEC, upstream_augment  # noqa: E402
from research.har import train_utils as tu  # noqa: E402
import hubconf  # noqa: E402


def parse():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="recofit", choices=["recofit", "adl"])
    ap.add_argument("--data-dir", default=None, help="default: data/recofit/processed/v1 or data/adl_30hz_clean")
    ap.add_argument("--model", required=True, choices=list(MODEL_TO_SEC))
    ap.add_argument("--run", required=True)
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--train-stride-sec", type=float, default=None, help="default: window/2")
    ap.add_argument("--val-stride-sec", type=float, default=None, help="default: window/2")
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--no-weighted-loss", action="store_true")
    ap.add_argument("--max-steps", type=int, default=None, help="smoke test: limit train/eval batches")
    return ap.parse_args()


def main():
    a = parse()
    run_dir = resolve_path(a.runs_root) / a.run
    for sub in ("log", "models", "result"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
    log = Logger(run_dir / "log" / "train.log")
    device = resolve_device(a.device)
    set_seed(a.seed)
    torch.backends.cudnn.benchmark = False
    sec = MODEL_TO_SEC[a.model]

    # ---------------- data
    if a.dataset == "recofit":
        data = RecoFitData(a.data_dir or "data/recofit/processed/v1", sec)
    else:
        assert sec == 10, "ADL windows are 10 s: use harnet10"
        data = ADLData(a.data_dir or "data/adl_30hz_clean")
    classes, K = data.classes, len(data.classes)
    tr_stride = a.train_stride_sec if a.train_stride_sec is not None else sec / 2
    va_stride = a.val_stride_sec if a.val_stride_sec is not None else sec / 2
    idx = {"train": data.index("train", tr_stride), "val": data.index("val", va_stride),
           "val_full": data.index("val"), "test": data.index("test")}
    aug = None if a.no_augment else upstream_augment()
    pin = device.type == "cuda"
    mk = lambda ix, tf, sh: DataLoader(data.dataset(ix, tf), batch_size=a.batch_size, shuffle=sh,  # noqa
                                       num_workers=a.num_workers, pin_memory=pin)
    dl_train, dl_val = mk(idx["train"], aug, True), mk(idx["val"], None, False)

    y_train = data.dataset(idx["train"]).y
    weights = tu.get_class_weights(y_train, K)
    loss_fn = nn.CrossEntropyLoss(weight=None if a.no_weighted_loss
                                  else torch.tensor(weights, dtype=torch.float, device=device))

    # ---------------- model (upstream hubconf: pretrained backbone, classifier not loaded)
    model = getattr(hubconf, a.model)(pretrained=True, class_num=K, my_device="cpu").to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, amsgrad=True)

    cfg = {"args": vars(a), "created": now_kst(), "git": git_info(), "env": env_summary(device),
           "window_sec": sec, "win_len": data.win_len, "classes": classes, "n_params": n_params,
           "n_windows": {k: int(len(v)) for k, v in idx.items()},
           "train_stride_sec": tr_stride, "val_stride_sec": va_stride, "class_weights": weights,
           "data_prep": getattr(data, "report", {}).get("hash") if a.dataset == "recofit" else None}
    save_json(cfg, run_dir / "config.json")
    log(f"[{a.run}] {a.model} sec={sec} device={device} K={K} params={n_params:,}")
    log(f"windows: { {k: len(v) for k, v in idx.items()} }  train_stride={tr_stride}s val_stride={va_stride}s")

    # ---------------- train
    es = tu.EarlyStopping(a.patience, run_dir / "models" / "best.pt", log)
    hist, t_train0 = [], time.time()
    for ep in range(a.max_epochs):
        t0 = time.time()
        tr = tu.run_epoch(model, dl_train, device, loss_fn, opt, a.max_steps)
        va = tu.run_epoch(model, dl_val, device, loss_fn, None, a.max_steps)
        dt = time.time() - t0
        hist.append({"epoch": ep, **{f"train_{k}": v for k, v in tr.items()},
                     **{f"val_{k}": v for k, v in va.items()}, "sec": dt})
        log(f"ep {ep:3d} train loss {tr['loss']:.4f} acc {tr['acc']:.3f} | val loss {va['loss']:.4f} "
            f"acc {va['acc']:.3f} f1 {va['macro_f1']:.3f} | {dt:.0f}s")
        pd.DataFrame(hist).to_csv(run_dir / "history.csv", index=False)
        es(va["loss"], model, ep)
        if es.early_stop:
            log("Early stopping")
            break
    train_time = time.time() - t_train0

    # ---------------- evaluate best checkpoint on val (full grid) and test (full grid)
    model.load_state_dict(torch.load(run_dir / "models" / "best.pt", map_location=device))
    results = {}
    for split in ("val_full", "test"):
        ix = idx[split]
        dl = mk(ix, None, False)
        t0 = time.time()
        logits, fwd = tu.predict(model, dl, device, a.max_steps)
        wall = time.time() - t0
        ix = ix[:len(logits)]
        probs = torch.softmax(torch.from_numpy(logits), 1).numpy()
        pred, ent = probs.argmax(1), tu.entropy(probs)
        meta = data.meta(ix)
        y = meta["y"].astype(int)
        res = {"all": tu.summarize(y, pred, probs, classes),
               "timing": {"n": int(len(ix)), "forward_s": fwd, "wall_s": wall,
                          "ms_per_window_forward": 1000 * fwd / max(len(ix), 1)}}
        if "mixed" in meta:
            for name, mask in (("pure", ~meta["mixed"]), ("mixed", meta["mixed"])):
                if mask.sum() > 0:
                    res[name] = tu.summarize(y[mask], pred[mask], probs[mask], classes)
        results[split] = res
        name = "test" if split == "test" else "val"
        np.savez_compressed(run_dir / "result" / f"{name}_predictions.npz",
                            probs=probs.astype(np.float32), logits=logits.astype(np.float32),
                            pred=pred.astype(np.int16), entropy=ent.astype(np.float32),
                            index=ix, classes=np.array(classes), model=a.model, window_sec=sec,
                            **{k: v for k, v in meta.items()})
        if split == "test":
            cm = tu.confusion(y, pred, K)
            pd.DataFrame(cm, index=classes, columns=classes).to_csv(run_dir / "result" / "confusion_test.csv")
        log(f"[{name}] acc {res['all']['accuracy']:.4f} macroF1 {res['all']['macro_f1']:.4f} "
            f"kappa {res['all']['kappa']:.4f} ece {res['all']['ece']:.4f} "
            + (f"| pure F1 {res['pure']['macro_f1']:.4f} mixed F1 {res['mixed']['macro_f1']:.4f}"
               if "mixed" in res else "")
            + f" | {res['timing']['ms_per_window_forward']:.3f} ms/window")

    save_json({"run": a.run, "model": a.model, "window_sec": sec, "best_epoch": es.best_epoch,
               "best_val_loss": es.best, "epochs_run": len(hist), "train_time_s": train_time,
               "sec_per_epoch": train_time / max(len(hist), 1), "n_params": n_params,
               "val": results["val_full"], "test": results["test"], "finished": now_kst()},
              run_dir / "result" / "metrics.json")
    log(f"done. train {train_time/60:.1f} min, best epoch {es.best_epoch}")


if __name__ == "__main__":
    main()
