"""Download the RecoFit (Microsoft Exercise Recognition from Wearable Sensors) dataset.

Source : https://github.com/microsoft/Exercise-Recognition-from-Wearable-Sensors (Git LFS)
License: CDLA-Permissive-2.0 (see the LICENSE file in the source repository)
Cite   : Morris et al., RecoFit, CHI 2014

Usage (from the repository root, same command locally and on Brev):
    python research/scripts/download_recofit.py                    # both files
    python research/scripts/download_recofit.py --files single     # singleonly only
    python research/scripts/download_recofit.py --out data/recofit/raw --verify-only

Existing files whose SHA-256 matches are skipped. On mismatch the file is downloaded again.
data/ is excluded by .gitignore, so these files are never committed.
"""
import argparse
import hashlib
import shutil
import sys
import time
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BASE = ("https://media.githubusercontent.com/media/microsoft/"
        "Exercise-Recognition-from-Wearable-Sensors/main/")
# Values from the Git LFS pointer files (oid sha256, size)
FILES = {
    "single": ("exercise_data.50.0000_singleonly.mat",
               "70eea039362555daccb00065e3775ce37fff421f18d533c60933a9d859f33f8a",
               1562300284),
    "multi": ("exercise_data.50.0000_multionly.mat",
              "d14a8fa3a6ddb6740ff09f7aa4a3039d3ee5524513a8d4b65ac66e00d14ab509",
              1571881721),
}


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def verify(path, digest, size):
    if not path.exists():
        return False, "missing"
    if path.stat().st_size != size:
        return False, f"size {path.stat().st_size} != {size}"
    got = sha256(path)
    return got == digest, ("ok" if got == digest else f"sha256 mismatch {got}")


def download(url, dest, size):
    tmp = dest.with_suffix(dest.suffix + ".part")
    t0 = time.time()
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        done, last = 0, 0
        while True:
            b = r.read(1 << 22)
            if not b:
                break
            f.write(b)
            done += len(b)
            if done - last >= 200 << 20 or done == size:
                el = time.time() - t0
                print(f"  {done/1e6:,.0f}/{size/1e6:,.0f} MB  {done/1e6/max(el,1e-6):.1f} MB/s",
                      flush=True)
                last = done
    shutil.move(str(tmp), str(dest))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/recofit/raw",
                    help="output dir (relative to the repository root, or absolute)")
    ap.add_argument("--files", nargs="+", default=["single", "multi"],
                    choices=list(FILES))
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out = out if out.is_absolute() else REPO_ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    ok_all = True
    for key in args.files:
        name, digest, size = FILES[key]
        dest = out / name
        ok, msg = verify(dest, digest, size)
        if not ok and not args.verify_only:
            print(f"[download] {name} ({size/1e9:.2f} GB) <- {BASE + name}")
            download(BASE + name, dest, size)
            ok, msg = verify(dest, digest, size)
        print(f"[{'OK' if ok else 'FAIL'}] {dest}: {msg}")
        ok_all &= ok
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
