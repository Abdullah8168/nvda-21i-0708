"""Restore data/nvda.csv from the packaged DVC cache (dvc_store/) without needing DVC installed.

Equivalent to `dvc pull` against the packaged remote; verifies the md5 recorded in data/nvda.csv.dvc.
Usage: python scripts/restore_data.py [--dvc-file data/nvda.csv.dvc] [--store dvc_store]
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dvc-file", default="data/nvda.csv.dvc")
    ap.add_argument("--store", default="dvc_store")
    a = ap.parse_args()
    dvc = Path(a.dvc_file)
    md5 = next(l.split("md5:")[1].strip() for l in dvc.read_text().splitlines() if "md5:" in l)
    rel = next(l.split("path:")[1].strip() for l in dvc.read_text().splitlines() if "path:" in l)
    src = Path(a.store) / "files" / "md5" / md5[:2] / md5[2:]
    dst = dvc.parent / rel
    if dst.exists() and hashlib.md5(dst.read_bytes()).hexdigest() == md5:
        print(f"{dst} already up to date (md5 {md5})")
        return 0
    shutil.copyfile(src, dst)
    got = hashlib.md5(dst.read_bytes()).hexdigest()
    if got != md5:
        print(f"md5 mismatch: {got} != {md5}", file=sys.stderr)
        return 1
    print(f"restored {dst} from {src} (md5 {md5})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
