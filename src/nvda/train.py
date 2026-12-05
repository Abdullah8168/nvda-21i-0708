"""`make train`: train a candidate on the currently visible valid data, gate it, promote or reject.

python -m nvda.train [--data PATH] [--trigger NAME] [--models DIR] [--manifest PATH]

Offline it uses DATASET_PATH (the development CSV). During replay the agent calls the same
``train_candidate`` with the merged valid history it has observed (see agent.py).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
from pathlib import Path

from .data import canonical_sha256, frame_to_bars, load_csv
from .model import Registry, train_candidate, write_manifest


def dvc_md5(path: str = "data/nvda.csv.dvc") -> str | None:
    try:
        for line in Path(path).read_text().splitlines():
            if "md5:" in line:
                return line.split("md5:")[1].strip()
    except OSError:
        pass
    return None


def git_rev() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return os.environ.get("GIT_SHA")


def main() -> int:
    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("DATASET_PATH", "data/nvda.csv"))
    ap.add_argument("--trigger", default="manual_offline_train")
    ap.add_argument("--models", default=os.environ.get("MODEL_DIR", "models"))
    ap.add_argument("--manifest", default=os.environ.get("MANIFEST_PATH", "evidence/model_manifest.json"))
    ap.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    ap.add_argument("--data-version", default=None, help="label for the data snapshot (default: DVC md5)")
    a = ap.parse_args()

    df, rep = load_csv(a.data)
    if rep.issues:
        print(json.dumps({"warning": "invalid rows dropped", **rep.as_dict()}, indent=2))
    data_version = a.data_version or (f"dvc-md5:{dvc_md5()}" if dvc_md5() else None)
    reg = Registry(Path(a.models))
    res = train_candidate(df, reg, trigger=a.trigger, data_sha256=canonical_sha256(frame_to_bars(df)),
                          data_version=data_version, tracking_uri=a.tracking_uri, with_walk_forward=True)
    print(json.dumps({"status": res.status, "version": res.version, "reason": res.reason,
                      "gate": res.gate, "serving": reg.read()["serving"],
                      "trained_through": res.meta and res.meta["trained_through"],
                      "mlflow_run_id": res.meta and res.meta["mlflow_run_id"]}, indent=2, default=str))
    write_manifest(reg, Path(a.manifest), dvc_rev=git_rev())
    return 0 if res.status in ("PROMOTED", "REJECTED") else 1


if __name__ == "__main__":
    raise SystemExit(main())
