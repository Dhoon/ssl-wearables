"""Training / evaluation helpers.

Mirrors downstream_task_evaluation.py (train_mlp, evaluate_model, get_class_weights, mlp_predict)
but is importable without Hydra and works with NumPy 2:
 - EarlyStopping: same logic as sslearning/pytorchtools.EarlyStopping (upstream uses np.Inf,
   removed in NumPy 2.0, so it cannot be imported unchanged).
 - get_class_weights: same inverse-frequency rule as downstream_task_evaluation.get_class_weights.
"""
import collections
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn import metrics as skm

from sslearning.scores import classification_scores, _ECELoss


class EarlyStopping:
    def __init__(self, patience=5, path="best.pt", log=print):
        self.patience, self.path, self.log = patience, path, log
        self.counter, self.best, self.early_stop = 0, None, False
        self.best_epoch = -1

    def __call__(self, val_loss, model, epoch):
        if self.best is None or val_loss < self.best:
            self.log(f"  val loss improved {self.best if self.best is not None else float('inf'):.5f}"
                     f" -> {val_loss:.5f}; saving {self.path.name}")
            self.best, self.counter, self.best_epoch = val_loss, 0, epoch
            torch.save(model.state_dict(), self.path)
        else:
            self.counter += 1
            self.log(f"  EarlyStopping counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True


def get_class_weights(y, n_classes):
    counter = collections.Counter(np.asarray(y).tolist())
    n = len(y)
    return [n / counter[i] if counter.get(i, 0) > 0 else 1.0 for i in range(n_classes)]


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def run_epoch(model, loader, device, loss_fn, optimizer=None, max_steps=None):
    train = optimizer is not None
    model.train(train)
    tot_loss, n, correct = 0.0, 0, 0
    ys, ps = [], []
    for step, (x, y) in enumerate(loader):
        if max_steps and step >= max_steps:
            break
        x = x.to(device, dtype=torch.float, non_blocking=True)
        y = y.to(device, dtype=torch.long, non_blocking=True)
        with torch.set_grad_enabled(train):
            logits = model(x)
            loss = loss_fn(logits, y)
        if train:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        pred = logits.argmax(1)
        tot_loss += loss.item() * len(y)
        n += len(y)
        correct += (pred == y).sum().item()
        ys.append(y.cpu().numpy())
        ps.append(pred.cpu().numpy())
    ys, ps = np.concatenate(ys), np.concatenate(ps)
    return {"loss": tot_loss / max(n, 1), "acc": correct / max(n, 1),
            "macro_f1": float(skm.f1_score(ys, ps, average="macro", zero_division=0)), "n": n}


@torch.no_grad()
def predict(model, loader, device, max_steps=None):
    """Returns logits (N, K) float32 and pure forward time (s)."""
    model.eval()
    out, fwd = [], 0.0
    for step, (x, _) in enumerate(loader):
        if max_steps and step >= max_steps:
            break
        x = x.to(device, dtype=torch.float, non_blocking=True)
        sync(device)
        t0 = time.perf_counter()
        logits = model(x)
        sync(device)
        fwd += time.perf_counter() - t0
        out.append(logits.float().cpu().numpy())
    return np.concatenate(out), fwd


def entropy(probs):
    p = np.clip(probs, 1e-12, 1.0)
    return -(p * np.log(p)).sum(1)


def summarize(y, pred, probs, class_names):
    kappa, prec, rec, f1 = classification_scores(y, pred)  # upstream: macro P/R/F1 + kappa
    labels = list(range(len(class_names)))
    rep = skm.classification_report(y, pred, labels=labels, target_names=class_names,
                                    output_dict=True, zero_division=0)
    ece = _ECELoss()(torch.from_numpy(np.log(np.clip(probs, 1e-12, 1))), torch.from_numpy(y)).item()
    return {"n": int(len(y)), "accuracy": float(skm.accuracy_score(y, pred)),
            "macro_f1": float(f1), "macro_precision": float(prec), "macro_recall": float(rec),
            "kappa": float(kappa), "ece": float(ece),
            "mean_entropy": float(entropy(probs).mean()),
            "mean_max_prob": float(probs.max(1).mean()),
            "per_class": {c: rep[c] for c in class_names}}


def confusion(y, pred, n_classes):
    return skm.confusion_matrix(y, pred, labels=list(range(n_classes)))
