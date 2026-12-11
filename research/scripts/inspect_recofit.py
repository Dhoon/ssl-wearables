"""Data inspection of the RecoFit MAT files (read-only analysis; no training or transformation).

Outputs (default runs/recofit_inspect/):
  single_index.csv   : one row per recording in singleonly (subject, exercise, length, reps, sampling stats)
  multi_index.csv    : one row per visit in multionly
  multi_segments.csv : rows of multionly activityStartMatrix (label, start, end, reps)
  summary.json       : aggregate statistics

Usage (from the repository root):
    python research/scripts/inspect_recofit.py --which single
    python research/scripts/inspect_recofit.py --which single multi
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio

REPO_ROOT = Path(__file__).resolve().parents[2]
FILES = {"single": "exercise_data.50.0000_singleonly.mat",
         "multi": "exercise_data.50.0000_multionly.mat"}


def load(path):
    return sio.loadmat(path, squeeze_me=True, struct_as_record=False)


def recordings_in(cell):
    if isinstance(cell, sio.matlab.mat_struct):
        return [cell]
    if isinstance(cell, np.ndarray):
        return [r for r in cell.ravel() if isinstance(r, sio.matlab.mat_struct)]
    return []


def mat_rows(m):
    """MATLAB 2D cell -> list of rows (also handles the squeezed 1-row case)."""
    if not isinstance(m, np.ndarray) or m.size == 0:
        return []
    if m.ndim == 1:
        return [list(m)] if m.dtype == object and m.size in (5,) else [list(r) for r in m]
    return [list(r) for r in m]


def signal_stats(mat):
    """mat: (N, 4) = [t(s), x, y, z]"""
    if not isinstance(mat, np.ndarray) or mat.ndim != 2 or mat.shape[0] < 2:
        return {"n": 0 if not isinstance(mat, np.ndarray) else int(mat.shape[0])}
    t = mat[:, 0]
    xyz = mat[:, 1:4]
    dt = np.diff(t)
    vm = np.linalg.norm(xyz, axis=1)
    return {
        "n": int(mat.shape[0]),
        "t0": float(t[0]), "t1": float(t[-1]), "dur_s": float(t[-1] - t[0]),
        "dt_median": float(np.median(dt)), "dt_min": float(dt.min()), "dt_max": float(dt.max()),
        "n_gap_gt_0p1s": int((dt > 0.1).sum()), "n_nonpos_dt": int((dt <= 0).sum()),
        "n_nan": int(np.isnan(xyz).sum()),
        "min": float(np.nanmin(xyz)), "max": float(np.nanmax(xyz)),
        "vm_median": float(np.nanmedian(vm)),
        "abs_max": float(np.nanmax(np.abs(xyz))),
    }


def inspect_single(m, out):
    acts = list(m["exerciseConstants"].activities)
    groups = {str(r[0]): [str(a) for a in np.atleast_1d(r[1])]
              for r in m["exerciseConstants"].usefulActivityGroupings}
    sd = m["subject_data"]
    rows = []
    for (i, j), cell in np.ndenumerate(sd):
        for k, r in enumerate(recordings_in(cell)):
            d = r.data
            acc = signal_stats(d.accelDataMatrix)
            gyr = signal_stats(d.gyroDataMatrix)
            sacc = signal_stats(getattr(d, "slaveAccelDataMatrix", None))
            row = {
                "row": i, "col": j, "k": k,
                "subjectIndex": int(r.subjectIndex), "subjectID": int(r.subjectID),
                "recordingID": float(r.recordingID), "fileIndex": int(r.fileIndex),
                "activityName": str(r.activityName), "activityIndex": int(r.activityIndex),
                "instanceIndex": int(r.instanceIndex), "masterToken": str(r.masterToken),
                "sampleRate": float(r.sampleRate), "incompleteData": int(r.incompleteData),
                "reps": int(r.activityReps),
                "boundingWindow": json.dumps(np.atleast_1d(r.boundingWindow).tolist()),
                "gyro_n": gyr["n"], "slave_acc_n": sacc["n"],
                "slave_vm_median": sacc.get("vm_median"),
            }
            row.update({f"acc_{k2}": v for k2, v in acc.items()})
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out / "single_index.csv", index=False)

    group_of = {}
    for g, members in groups.items():
        for a in members:
            group_of.setdefault(a, []).append(g)
    per_act = (df.groupby("activityName")
                 .agg(n_rec=("k", "size"), n_subj=("subjectID", "nunique"),
                      dur_median=("acc_dur_s", "median"), dur_total_min=("acc_dur_s", lambda s: s.sum() / 60),
                      reps_labeled=("reps", lambda s: int((s >= 0).sum())),
                      reps_median=("reps", lambda s: float(s[s >= 0].median()) if (s >= 0).any() else None))
                 .reset_index())
    per_act["groups"] = per_act["activityName"].map(lambda a: "|".join(group_of.get(a, [])))
    per_act = per_act.sort_values("n_rec", ascending=False)
    per_act.to_csv(out / "single_per_activity.csv", index=False)

    dur = df["acc_dur_s"]
    summary = {
        "Fs": int(m["Fs"]),
        "subject_data_shape": list(sd.shape),
        "n_activity_columns": len(acts),
        "activities": [str(a) for a in acts],
        "groupings": groups,
        "n_recordings": int(len(df)),
        "n_rows_nonempty": int(df["row"].nunique()),
        "n_unique_subjectID": int(df["subjectID"].nunique()),
        "n_unique_subjectIndex": int(df["subjectIndex"].nunique()),
        "subjectIndex_eq_row+1": bool((df["subjectIndex"] == df["row"] + 1).all()),
        "n_unique_recordingID": int(df["recordingID"].nunique()),
        "visits_per_subject": df.groupby("subjectID")["recordingID"].nunique().describe().to_dict(),
        "masterToken_counts": dict(Counter(df["masterToken"])),
        "sampleRate_counts": {str(k): int(v) for k, v in Counter(df["sampleRate"]).items()},
        "incompleteData_counts": {str(k): int(v) for k, v in Counter(df["incompleteData"]).items()},
        "acc_dt_median_overall": float(df["acc_dt_median"].median()),
        "acc_dt_median_range": [float(df["acc_dt_median"].min()), float(df["acc_dt_median"].max())],
        "recordings_with_gap_gt_0p1s": int((df["acc_n_gap_gt_0p1s"] > 0).sum()),
        "recordings_with_nonpos_dt": int((df["acc_n_nonpos_dt"] > 0).sum()),
        "recordings_with_nan": int((df["acc_n_nan"] > 0).sum()),
        "acc_abs_max_overall": float(df["acc_abs_max"].max()),
        "acc_abs_max_quantiles": df["acc_abs_max"].quantile([.5, .9, .99, 1]).to_dict(),
        "acc_vm_median_quantiles": df["acc_vm_median"].quantile([.05, .25, .5, .75, .95]).to_dict(),
        "gyro_present": int((df["gyro_n"] > 0).sum()),
        "slave_acc_present": int((df["slave_acc_n"] > 0).sum()),
        "duration_s_quantiles": dur.quantile([0, .05, .25, .5, .75, .95, 1]).to_dict(),
        "frac_ge_5s": float((dur >= 5).mean()), "frac_ge_10s": float((dur >= 10).mean()),
        "frac_ge_30s": float((dur >= 30).mean()),
        "reps_labeled_recordings": int((df["reps"] >= 0).sum()),
        "reps_value_counts_top": {str(k): int(v) for k, v in Counter(df["reps"]).most_common(15)},
    }
    return summary, df, per_act


def inspect_multi(m, out):
    sd = m["subject_data"]
    vis, segs = [], []
    for (i, j), cell in np.ndenumerate(sd if sd.ndim == 2 else sd.reshape(-1, 1)):
        for k, r in enumerate(recordings_in(cell)):
            acc = signal_stats(r.data.accelDataMatrix)
            asm = mat_rows(r.activityStartMatrix)
            vis.append({"row": i, "k": k, "subjectID": int(r.subjectID),
                        "recordingID": float(r.recordingID), "masterToken": str(r.masterToken),
                        "n_segments": len(asm),
                        **{f"acc_{kk}": v for kk, v in acc.items()}})
            for s, a in enumerate(asm):
                try:
                    segs.append({"row": i, "k": k, "subjectID": int(r.subjectID),
                                 "recordingID": float(r.recordingID), "seg": s,
                                 "label": str(a[0]), "start": float(a[1]), "end": float(a[2]),
                                 "notes": str(a[3]) if not isinstance(a[3], np.ndarray) else "",
                                 "reps": (float(a[4]) if np.size(a[4]) == 1 else None)})
                except Exception as e:  # record anything unexpected
                    segs.append({"row": i, "k": k, "seg": s, "parse_error": repr(e)[:120]})
    dv, ds = pd.DataFrame(vis), pd.DataFrame(segs)
    dv.to_csv(out / "multi_index.csv", index=False)
    ds.to_csv(out / "multi_segments.csv", index=False)
    ds["dur"] = ds["end"] - ds["start"]
    ex = ds[~ds["label"].str.lower().eq("non-exercise")]
    # gap between consecutive exercises within a visit
    gaps = []
    for _, g in ex.sort_values("start").groupby(["row", "k"]):
        st, en = g["start"].to_numpy(), g["end"].to_numpy()
        gaps.extend((st[1:] - en[:-1]).tolist())
    gaps = np.array(gaps) if gaps else np.array([np.nan])
    summary = {
        "Fs": int(m["Fs"]) if "Fs" in m else None,
        "subject_data_shape": list(np.shape(sd)),
        "n_visits": int(len(dv)), "n_unique_subjectID": int(dv["subjectID"].nunique()),
        "n_unique_recordingID": int(dv["recordingID"].nunique()),
        "masterToken_counts": dict(Counter(dv["masterToken"])),
        "visit_duration_min_quantiles": (dv["acc_dur_s"] / 60).quantile([0, .25, .5, .75, 1]).to_dict(),
        "total_hours": float(dv["acc_dur_s"].sum() / 3600),
        "n_segments": int(len(ds)),
        "segments_per_visit_quantiles": dv["n_segments"].quantile([0, .25, .5, .75, 1]).to_dict(),
        "top_labels": {k: int(v) for k, v in Counter(ds["label"]).most_common(30)},
        "n_distinct_labels": int(ds["label"].nunique()),
        "reps_labeled_segments": int((ds["reps"].fillna(-1) >= 0).sum()),
        "exercise_segment_dur_s_quantiles": ex["dur"].quantile([0, .25, .5, .75, 1]).to_dict(),
        "gap_between_exercises_s_quantiles": pd.Series(gaps).quantile([0, .1, .25, .5, .75, 1]).to_dict(),
        "frac_overlapping_exercises": float((gaps < 0).mean()),
        "exercise_time_fraction": float(ex["dur"].sum() / max(dv["acc_dur_s"].sum(), 1e-9)),
    }
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="data/recofit/raw")
    ap.add_argument("--out", default="runs/recofit_inspect")
    ap.add_argument("--which", nargs="+", default=["single"], choices=list(FILES))
    args = ap.parse_args()
    raw = Path(args.raw) if Path(args.raw).is_absolute() else REPO_ROOT / args.raw
    out = Path(args.out) if Path(args.out).is_absolute() else REPO_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    summary = {}
    sp = out / "summary.json"
    if sp.exists():
        summary = json.loads(sp.read_text(encoding="utf-8"))
    for w in args.which:
        m = load(raw / FILES[w])
        if w == "single":
            s, _, per_act = inspect_single(m, out)
            print(per_act.to_string(index=False))
        else:
            s = inspect_multi(m, out)
        summary[w] = s
        print(json.dumps({k: v for k, v in s.items() if k not in ("activities", "groupings")},
                         indent=1, ensure_ascii=False, default=str))
        del m
    sp.write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print("saved ->", out)


if __name__ == "__main__":
    main()
