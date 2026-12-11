"""Preprocess RecoFit multionly sessions into 30 Hz continuous signals + 5/10/30 s window tables.

Pipeline (deterministic; run once locally and once on Brev):
 1. Load exercise_data.50.0000_multionly.mat (right-arm 3-axis accelerometer, g, 50 Hz, gravity kept).
 2. Per visit: resample 50 -> 30 Hz with scipy.signal.resample_poly(up=3, down=5) (polyphase FIR
    anti-aliasing). No clipping, no normalisation.
 3. Per-sample label from activityStartMatrix; map to research classes (research/har/recofit_classes.py).
    Excluded activities keep their own id (never relabelled as Rest).
 4. Common window-centre grid every 2.5 s per visit. For each model length (5/10/30 s) the window
    [c - L/2, c + L/2) is kept if it lies inside the visit. Label = class with the largest time share
    (plurality over included classes and each excluded activity separately); windows whose plurality
    is an excluded activity are dropped and counted.
 5. Subject-wise train/val/test split (shared by all models), chosen deterministically to maximise
    per-class subject coverage in val/test.

Outputs (default data/recofit/processed/v1/, git-ignored):
  signal.npy            float32 (S, 3)   concatenated 30 Hz accel of all visits
  sample_label.npy      int16   (S,)     research class idx per sample, -1 = excluded/unlabelled
  visits.csv            per-visit offset/length/subject/time origin
  windows_{5,10,30}.npz per-window tables (see WINDOW_FIELDS)
  classes.json          class list + full activity -> class mapping with reasons
  split.json            subject lists per split
  prep_report.json      counts, merge evidence, hashes

Usage (repo root):  python research/scripts/prepare_recofit.py
"""
import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.har.common import resolve_path, save_json, now_kst, git_info  # noqa: E402
from research.har import recofit_classes as rc  # noqa: E402

FS_IN, FS = 50, 30
GRID_STEP = 75            # samples @30 Hz = 2.5 s
WIN_SEC = (5, 10, 30)
WINDOW_FIELDS = "start visit subject center_s t_start t_end y y_center5 max_frac mixed occ excl_frac grid_k"


def recordings_in(cell):
    if isinstance(cell, sio.matlab.mat_struct):
        return [cell]
    if isinstance(cell, np.ndarray):
        return [r for r in cell.ravel() if isinstance(r, sio.matlab.mat_struct)]
    return []


def seg_rows(asm):
    if not isinstance(asm, np.ndarray) or asm.size == 0:
        return []
    if asm.ndim == 1:
        return [list(asm)]
    return [list(r) for r in asm]


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def choose_split(subj_classes, subjects, n_test, n_val, n_trials, seed0):
    """Pick a subject split maximising min #subjects per class in test, then val."""
    classes = sorted({c for cs in subj_classes.values() for c in cs})
    best, best_key = None, None
    for s in range(seed0, seed0 + n_trials):
        perm = np.random.default_rng(s).permutation(subjects)
        te, va, tr = perm[:n_test], perm[n_test:n_test + n_val], perm[n_test + n_val:]

        def cov(group):
            return [sum(c in subj_classes[x] for x in group) for c in classes]
        ct, cv, ctr = cov(te), cov(va), cov(tr)
        key = (min(ct), min(cv), min(ctr), sum(ct) + sum(cv))
        if best_key is None or key > best_key:
            best_key, best = key, (s, tr, va, te, ct, cv, ctr)
    s, tr, va, te, ct, cv, ctr = best
    return {"seed": int(s), "criterion": "max (min test subj/class, min val subj/class, min train)",
            "train": sorted(int(x) for x in tr), "val": sorted(int(x) for x in va),
            "test": sorted(int(x) for x in te),
            "min_subjects_per_class": {"train": int(min(ctr)), "val": int(min(cv)), "test": int(min(ct))},
            "classes": classes,
            "subjects_per_class": {c: {"train": ctr[i], "val": cv[i], "test": ct[i]}
                                   for i, c in enumerate(classes)}}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="data/recofit/raw/exercise_data.50.0000_multionly.mat")
    ap.add_argument("--out", default="data/recofit/processed/v1")
    ap.add_argument("--test-subjects", type=int, default=19)
    ap.add_argument("--val-subjects", type=int, default=9)
    ap.add_argument("--split-trials", type=int, default=2000)
    ap.add_argument("--split-seed0", type=int, default=0)
    args = ap.parse_args()
    out = resolve_path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    m = sio.loadmat(resolve_path(args.raw), squeeze_me=True, struct_as_record=False)
    assert int(m["Fs"]) == FS_IN
    ec = m["exerciseConstants"]
    activities = [str(a) for a in ec.activities]
    groupings = {str(r[0]): [str(x) for x in np.atleast_1d(r[1])] for r in ec.usefulActivityGroupings}
    amap = rc.build_map(activities, groupings)

    # ---- pass 1: collect segments to count subjects per merged class (R5) and merge evidence
    visits = []
    for cell in np.ravel(m["subject_data"]):
        for r in recordings_in(cell):
            visits.append(r)
    seg_records = []
    for vi, r in enumerate(visits):
        for row in seg_rows(r.activityStartMatrix):
            seg_records.append({"visit": vi, "subject": int(r.subjectID), "activity": str(row[0]),
                                "start": float(row[1]), "end": float(row[2])})
    segs = pd.DataFrame(seg_records)
    unknown = sorted(set(segs.activity) - set(amap))
    for a in unknown:
        amap[a] = (None, "not in exerciseConstants")
    segs["cls"] = segs.activity.map(lambda a: amap[a][0])
    subj_per_cls = segs.dropna(subset=["cls"]).groupby("cls").subject.nunique()
    for a, (c, why) in list(amap.items()):
        if c is not None and c != rc.REST and subj_per_cls.get(c, 0) < rc.MIN_SUBJECTS:
            amap[a] = (None, f"R5 <{rc.MIN_SUBJECTS} subjects ({subj_per_cls.get(c, 0)})")
    segs["cls"] = segs.activity.map(lambda a: amap[a][0])

    # merge evidence: same-visit co-occurrence among source names of each merged class
    evidence = {}
    for c, g in segs.dropna(subset=["cls"]).groupby("cls"):
        names = sorted(g.activity.unique())
        if len(names) > 1:
            vis_sets = {n: set(g[g.activity == n].visit) for n in names}
            pairs = {f"{a} & {b}": len(vis_sets[a] & vis_sets[b])
                     for i, a in enumerate(names) for b in names[i + 1:]}
            evidence[c] = {"sources": {n: int(g[g.activity == n].subject.nunique()) for n in names},
                           "same_visit_cooccurrence": pairs}

    classes = sorted(c for c in set(segs.cls.dropna()) if c != rc.REST) + [rc.REST]
    K = len(classes)
    cidx = {c: i for i, c in enumerate(classes)}
    excl_names = sorted(set(a for a, (c, _) in amap.items() if c is None) | {"<unlabelled>"})
    eidx = {a: K + i for i, a in enumerate(excl_names)}   # excluded activities keep their own id
    n_ids = K + len(excl_names)

    def act_id(a):
        c = amap[a][0]
        return cidx[c] if c is not None else eidx[a]

    # ---- pass 2: resample, label, windows
    sig_parts, lab_parts, vrows = [], [], []
    win = {s: [] for s in WIN_SEC}
    offset = 0
    for vi, r in enumerate(visits):
        acc = np.asarray(r.data.accelDataMatrix, dtype=np.float64)
        t_in = acc[:, 0]
        dt_in = np.diff(t_in)
        assert np.all(dt_in > 0) and dt_in.max() < 0.1, f"visit {vi}: irregular timestamps"
        xyz = resample_poly(acc[:, 1:4], up=3, down=5, axis=0).astype(np.float32)
        n = len(xyz)
        t0 = float(t_in[0])
        t30 = t0 + np.arange(n) / FS

        # per-sample activity id
        rows = sorted(seg_rows(r.activityStartMatrix), key=lambda x: float(x[1]))
        ids = np.full(n, eidx["<unlabelled>"], dtype=np.int16)
        for row in rows:
            a, s, e = str(row[0]), float(row[1]), float(row[2])
            i0, i1 = np.searchsorted(t30, [s, e], side="left")
            ids[i0:i1] = act_id(a)
        sample_cls = np.where(ids < K, ids, -1).astype(np.int16)

        # cumulative one-hot occupancy
        onehot = np.zeros((n + 1, n_ids), dtype=np.int32)
        onehot[np.arange(1, n + 1), ids.astype(np.int64)] = 1
        cum = np.cumsum(onehot, axis=0)

        centers = np.arange(0, n + 1, GRID_STEP)
        for sec in WIN_SEC:
            L = FS * sec
            h = L // 2
            c = centers[(centers - h >= 0) & (centers + h <= n)]
            if len(c) == 0:
                continue
            counts = cum[c + h] - cum[c - h]                       # (W, n_ids)
            frac = counts / L
            plural = counts.argmax(1)
            c5 = cum[c + FS * 5 // 2] - cum[c - FS * 5 // 2]
            plural5 = c5.argmax(1)
            win[sec].append(pd.DataFrame({
                "start": offset + c - h, "visit": vi, "subject": int(r.subjectID),
                "center_s": t0 + c / FS, "t_start": t0 + (c - h) / FS, "t_end": t0 + (c + h) / FS,
                "y_all": plural, "y_center5": np.where(plural5 < K, plural5, -1),
                "max_frac": frac.max(1), "excl_frac": frac[:, K:].sum(1), "grid_k": c // GRID_STEP,
            }).assign(occ=list(frac[:, :K].astype(np.float16))))
        sig_parts.append(xyz)
        lab_parts.append(sample_cls)
        vrows.append({"visit": vi, "subject": int(r.subjectID), "recordingID": float(r.recordingID),
                      "offset": offset, "n": n, "t0": t0, "dur_s": n / FS,
                      "n_in": len(acc), "masterToken": str(r.masterToken)})
        offset += n

    signal = np.concatenate(sig_parts)
    sample_label = np.concatenate(lab_parts)
    vdf = pd.DataFrame(vrows)
    np.save(out / "signal.npy", signal)
    np.save(out / "sample_label.npy", sample_label)
    vdf.to_csv(out / "visits.csv", index=False)

    # ---- split (subjects that have at least one kept window in the 10 s table)
    w10 = pd.concat(win[10])
    w10 = w10[w10.y_all < K]
    subj_classes = w10.groupby("subject").y_all.apply(lambda s: {classes[i] for i in set(s)}).to_dict()
    subjects = np.array(sorted(vdf.subject.unique()))
    for s in subjects:
        subj_classes.setdefault(int(s), set())
    split = choose_split(subj_classes, subjects, args.test_subjects, args.val_subjects,
                         args.split_trials, args.split_seed0)
    save_json(split, out / "split.json")
    split_of = {s: k for k in ("train", "val", "test") for s in split[k]}

    # ---- save window tables
    report_win = {}
    for sec in WIN_SEC:
        df = pd.concat(win[sec], ignore_index=True)
        n_all = len(df)
        dropped = df[df.y_all >= K]
        df = df[df.y_all < K].reset_index(drop=True)
        df["split"] = df.subject.map(split_of)
        occ = np.stack(df.occ.values).astype(np.float16)
        np.savez_compressed(
            out / f"windows_{sec}.npz",
            start=df.start.values.astype(np.int64), visit=df.visit.values.astype(np.int32),
            subject=df.subject.values.astype(np.int32), center_s=df.center_s.values,
            t_start=df.t_start.values, t_end=df.t_end.values, y=df.y_all.values.astype(np.int16),
            y_center5=df.y_center5.values.astype(np.int16), max_frac=df.max_frac.values.astype(np.float32),
            mixed=(df.max_frac.values < 1.0 - 1e-6), occ=occ,
            excl_frac=df.excl_frac.values.astype(np.float32), grid_k=df.grid_k.values.astype(np.int32),
            split=df.split.values.astype("U5"), win_len=np.int32(FS * sec))
        per = df.groupby(["split", "y_all"]).size().unstack(0).fillna(0).astype(int)
        report_win[f"{sec}s"] = {
            "candidates": n_all, "kept": len(df), "dropped_excluded_plurality": len(dropped),
            "dropped_by_activity_top": {excl_names[i - K]: int(v) for i, v in
                                        dropped.y_all.value_counts().head(12).items()},
            "mixed_frac": float((df.max_frac < 1 - 1e-6).mean()),
            "with_excluded_part": int((df.excl_frac > 0).sum()),
            "per_split": df.split.value_counts().to_dict(),
            "per_class_split": {classes[i]: row.to_dict() for i, row in per.iterrows()},
            "hash_start_y": sha(np.c_[df.start.values, df.y_all.values]),
        }

    # class table (segments / subjects / time) for the doc
    seg_kept = segs.dropna(subset=["cls"]).assign(dur=lambda d: d.end - d.start)
    ctab = seg_kept.groupby("cls").agg(subjects=("subject", "nunique"), segments=("visit", "size"),
                                       minutes=("dur", lambda s: s.sum() / 60),
                                       sources=("activity", lambda s: " + ".join(sorted(s.unique()))))
    ctab = ctab.reindex(classes)
    ctab.to_csv(out / "class_table.csv")

    save_json({"classes": classes,
               "activity_map": {a: {"class": c, "reason": why} for a, (c, why) in sorted(amap.items())},
               "excluded_ids": excl_names}, out / "classes.json")
    report = {
        "created": now_kst(), "git": git_info(), "raw": str(args.raw),
        "fs_in": FS_IN, "fs": FS, "resample": "scipy.signal.resample_poly(up=3, down=5)",
        "clipping": None, "grid_step_s": GRID_STEP / FS, "n_visits": len(vdf),
        "n_subjects": int(vdf.subject.nunique()), "total_hours": float(vdf.dur_s.sum() / 3600),
        "n_classes": K, "classes": classes, "class_table": ctab.reset_index().to_dict("records"),
        "merge_evidence": evidence, "windows": report_win,
        "split_summary": {k: len(split[k]) for k in ("train", "val", "test")},
        "split_min_subjects_per_class": split["min_subjects_per_class"],
        "hash": {"sample_label": sha(sample_label), "signal_f32": sha(signal)},
        "signal_stats": {"mean": signal.mean(0).tolist(), "std": signal.std(0).tolist(),
                         "abs_max": float(np.abs(signal).max())},
        "elapsed_s": round(time.time() - t_all, 1),
    }
    save_json(report, out / "prep_report.json")
    print(ctab.to_string())
    print({k: {kk: v[kk] for kk in ("candidates", "kept", "dropped_excluded_plurality", "mixed_frac",
                                     "per_split")} for k, v in report_win.items()})
    print("split:", report["split_summary"], "min subj/class:", split["min_subjects_per_class"])
    print("merge evidence:", evidence)
    print(f"saved -> {out}  ({report['elapsed_s']} s)")


if __name__ == "__main__":
    main()
