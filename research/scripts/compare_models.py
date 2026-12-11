"""Compare independently fine-tuned HARNET5/10/30 runs on the same test subjects (analysis only).

Reads runs/<RUN>/result/{metrics.json,test_predictions.npz} for each run and writes:
  <out>/summary.csv           overall metrics, pure/mixed, timing per model
  <out>/same_time.csv         metrics on the common time grid (windows of all models centred at the
                              same instant), scored against (a) each model's own window label and
                              (b) the common target y_center5 (label of the central 5 s)
  <out>/mix_bins.csv          accuracy / max-prob / entropy by window purity (max class share)
  <out>/per_class_f1.csv      per-class F1 per model
  <out>/comparison.json       everything above

Usage: python research/scripts/compare_models.py --runs runs/A runs/B runs/C --out runs/compare_X
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import metrics as skm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.har.common import resolve_path, save_json  # noqa: E402

BINS = [(0.999999, 1.01, "pure (1.0)"), (0.9, 0.999999, "0.9-1.0"), (0.8, 0.9, "0.8-0.9"),
        (0.7, 0.8, "0.7-0.8"), (0.6, 0.7, "0.6-0.7"), (0.5, 0.6, "0.5-0.6"), (0.0, 0.5, "<0.5")]


def scores(y, p):
    if len(y) == 0:
        return {"n": 0}
    return {"n": int(len(y)), "accuracy": float(skm.accuracy_score(y, p)),
            "macro_f1": float(skm.f1_score(y, p, average="macro", zero_division=0))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = resolve_path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    R = {}
    for r in a.runs:
        d = resolve_path(r)
        m = json.loads((d / "result" / "metrics.json").read_text(encoding="utf-8"))
        z = np.load(d / "result" / "test_predictions.npz")
        R[m["model"]] = {"dir": d, "m": m, "z": {k: z[k] for k in z.files}}
    models = sorted(R, key=lambda k: R[k]["m"]["window_sec"])
    classes = list(R[models[0]]["z"]["classes"])

    # overall
    rows = []
    for k in models:
        m, t = R[k]["m"], R[k]["m"]["test"]
        rows.append({"model": k, "window_sec": m["window_sec"], "params": m["n_params"],
                     "test_n": t["all"]["n"], "accuracy": t["all"]["accuracy"],
                     "macro_f1": t["all"]["macro_f1"], "kappa": t["all"]["kappa"], "ece": t["all"]["ece"],
                     "pure_n": t.get("pure", {}).get("n"), "pure_macro_f1": t.get("pure", {}).get("macro_f1"),
                     "pure_acc": t.get("pure", {}).get("accuracy"),
                     "mixed_n": t.get("mixed", {}).get("n"), "mixed_macro_f1": t.get("mixed", {}).get("macro_f1"),
                     "mixed_acc": t.get("mixed", {}).get("accuracy"),
                     "best_epoch": m["best_epoch"], "epochs_run": m["epochs_run"],
                     "train_min": m["train_time_s"] / 60, "sec_per_epoch": m["sec_per_epoch"],
                     "ms_per_window": t["timing"]["ms_per_window_forward"]})
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)

    # same-time comparison on the common (visit, grid_k) set
    keysets = []
    for k in models:
        z = R[k]["z"]
        keysets.append(set(zip(z["visit"].tolist(), z["grid_k"].tolist())))
    common = set.intersection(*keysets)
    st_rows = []
    for k in models:
        z = R[k]["z"]
        keys = list(zip(z["visit"].tolist(), z["grid_k"].tolist()))
        mask = np.array([kk in common for kk in keys])
        y_own, y5, p = z["y"][mask], z["y_center5"][mask], z["pred"][mask]
        ok5 = y5 >= 0
        st_rows.append({"model": k, "n_common": int(mask.sum()),
                        **{f"own_{kk}": v for kk, v in scores(y_own, p).items() if kk != "n"},
                        **{f"center5_{kk}": v for kk, v in scores(y5[ok5], p[ok5]).items()}})
    same_time = pd.DataFrame(st_rows)
    same_time.to_csv(out / "same_time.csv", index=False)

    # purity bins
    mb = []
    for k in models:
        z = R[k]["z"]
        mf = z["max_frac"].astype(float)
        for lo, hi, name in BINS:
            msk = (mf >= lo) & (mf < hi)
            if msk.sum() == 0:
                continue
            mb.append({"model": k, "bin": name, "n": int(msk.sum()),
                       "accuracy": float((z["pred"][msk] == z["y"][msk]).mean()),
                       "mean_max_prob": float(z["probs"][msk].max(1).mean()),
                       "mean_entropy": float(z["entropy"][msk].mean()),
                       "frac_pred_is_2nd_class": float(np.mean(
                           z["pred"][msk] == np.argsort(-z["occ"][msk].astype(float), 1)[:, 1]))})
    mix_bins = pd.DataFrame(mb)
    mix_bins.to_csv(out / "mix_bins.csv", index=False)

    pcf = pd.DataFrame({k: {c: R[k]["m"]["test"]["all"]["per_class"][c]["f1-score"] for c in classes}
                        for k in models})
    pcf["support_" + models[0]] = [R[models[0]]["m"]["test"]["all"]["per_class"][c]["support"] for c in classes]
    pcf.to_csv(out / "per_class_f1.csv")

    save_json({"runs": {k: str(R[k]["dir"]) for k in models}, "summary": summary.to_dict("records"),
               "same_time": same_time.to_dict("records"), "n_common_windows": len(common),
               "mix_bins": mix_bins.to_dict("records"), "per_class_f1": pcf.to_dict()},
              out / "comparison.json")
    pd.set_option("display.width", 220)
    print(summary.round(4).to_string(index=False))
    print(same_time.round(4).to_string(index=False))
    print(mix_bins.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
