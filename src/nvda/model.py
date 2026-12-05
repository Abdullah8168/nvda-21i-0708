"""Model training, chronological evaluation, quality gate and model registry."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import policy
from .data import file_sha256
from .features import FEATURES, training_frame

log = logging.getLogger(__name__)


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------- models / metrics
def make_model(kind: str = policy.MODEL_KIND, params: dict | None = None):
    params = dict(policy.MODEL_PARAMS if params is None and kind == policy.MODEL_KIND else params or {})
    if kind == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, **params))
    if kind == "hgb":
        base = {"max_depth": 2, "learning_rate": 0.03, "max_iter": 150, "min_samples_leaf": 40}
        base.update(params)
        return HistGradientBoostingClassifier(random_state=0, **base)
    raise ValueError(kind)


def baseline_probs(y: np.ndarray, start: int, end: int) -> np.ndarray:
    """Instructor baseline for rows start..end-1: UP fraction of up to 60 preceding labels."""
    lo, hi = policy.BASELINE_CLIP
    out = []
    for i in range(start, end):
        past = y[max(0, i - policy.BASELINE_WINDOW):i]
        out.append(np.clip(past.mean() if len(past) else 0.5, lo, hi))
    return np.asarray(out, dtype=float)


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    pred = (p > 0.5).astype(int)
    m = {"brier": float(brier_score_loss(y, p)), "log_loss": float(log_loss(y, p, labels=[0, 1])),
         "accuracy": float((pred == y).mean()), "coverage": 1.0, "n": int(len(y)),
         "up_rate": float(y.mean()), "mean_prob": float(p.mean())}
    m["balanced_accuracy"] = float(balanced_accuracy_score(y, pred)) if len(set(y)) == 2 else None
    return m


def walk_forward(X: pd.DataFrame, y: pd.Series, kind: str, params: dict | None = None,
                 n_folds: int = 5, min_train: int = 500) -> dict:
    """Expanding-window walk-forward: fit on rows < fold start, predict the fold."""
    n = len(X)
    edges = np.linspace(min_train, n, n_folds + 1).astype(int)
    ys, ps, bs = [], [], []
    yv = y.to_numpy()
    for a, b in zip(edges[:-1], edges[1:]):
        m = make_model(kind, params).fit(X.iloc[:a][FEATURES], yv[:a])
        ps.append(m.predict_proba(X.iloc[a:b][FEATURES])[:, 1])
        ys.append(yv[a:b])
        bs.append(baseline_probs(yv, a, b))
    yy, pp, bb = np.concatenate(ys), np.concatenate(ps), np.concatenate(bs)
    out = {"model": metrics(yy, pp), "baseline": metrics(yy, bb), "folds": n_folds,
           "test_rows": int(len(yy)), "first_test_row": int(edges[0])}
    out["brier_skill_vs_baseline"] = 1 - out["model"]["brier"] / out["baseline"]["brier"]
    return out


# ---------------------------------------------------------------- registry
class Registry:
    """File-backed model registry: models/<version>/model.joblib + registry.json."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "registry.json"
        self._lock = threading.RLock()

    def read(self) -> dict:
        with self._lock:
            if self.path.exists():
                return json.loads(self.path.read_text(encoding="utf-8"))
            return {"serving": None, "models": {}, "history": []}

    def write(self, reg: dict) -> None:
        with self._lock:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(reg, indent=2), encoding="utf-8")
            os.replace(tmp, self.path)

    def next_version(self) -> str:
        return f"nvda-v{len(self.read()['models']) + 1}"

    def serving(self) -> dict | None:
        reg = self.read()
        return reg["models"].get(reg["serving"]) if reg["serving"] else None

    def load(self, version: str | None = None):
        meta = self.serving() if version is None else self.read()["models"].get(version)
        if not meta:
            return None, None
        path = self.root / meta["path"]
        if file_sha256(path) != meta["model_sha256"]:
            raise RuntimeError(f"model hash mismatch for {meta['version']}")
        return joblib.load(path), meta


# ---------------------------------------------------------------- training + gate
@dataclass
class TrainResult:
    status: str                 # PROMOTED | REJECTED | BLOCKED | FAILED
    version: str | None
    meta: dict | None
    gate: dict | None
    reason: str


def _mlflow_log(meta: dict, gate: dict, model_path: Path, tracking_uri: str) -> str | None:
    try:
        import mlflow
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment("nvda-direction")
        with mlflow.start_run(run_name=meta["version"]) as run:
            mlflow.log_params({"model_kind": meta["model_kind"], **{f"p_{k}": v for k, v in meta["params"].items()},
                               "features": ",".join(FEATURES), "trained_through": meta["trained_through"],
                               "data_sha256": meta["data_sha256"], "data_version": meta.get("data_version") or "",
                               "train_rows": meta["train_rows"], "trigger": meta["trigger"]})
            flat = {}
            for grp in ("holdout", "walk_forward"):
                for who, mm in (meta.get(grp) or {}).items():
                    if isinstance(mm, dict):
                        flat.update({f"{grp}_{who}_{k}": v for k, v in mm.items() if isinstance(v, (int, float))})
            mlflow.log_metrics(flat)
            mlflow.set_tags({"gate_passed": str(gate["passed"]), "decision": meta["decision"],
                             "model_version": meta["version"], "model_sha256": meta["model_sha256"]})
            mlflow.log_artifact(str(model_path))
            mlflow.log_dict(meta, "model_meta.json")
            return run.info.run_id
    except Exception as exc:  # tracking must never block training/serving
        log.warning("MLflow logging failed: %s", exc)
        return None


def evaluate_gate(cand_brier: float, base_brier: float, inc_brier: float | None, probs: np.ndarray) -> dict:
    lo, hi = policy.GATE_PROB_RANGE
    checks = {
        "probs_finite_in_range": bool(np.all(np.isfinite(probs)) and probs.min() >= lo and probs.max() <= hi),
        "beats_baseline": bool(cand_brier <= base_brier + policy.GATE_MAX_BRIER_VS_BASELINE),
        "not_worse_than_incumbent": True if inc_brier is None
        else bool(cand_brier <= inc_brier + policy.GATE_MAX_BRIER_VS_INCUMBENT),
    }
    return {"passed": all(checks.values()), "checks": checks,
            "criteria": {"max_brier_vs_baseline": policy.GATE_MAX_BRIER_VS_BASELINE,
                         "max_brier_vs_incumbent": policy.GATE_MAX_BRIER_VS_INCUMBENT,
                         "holdout_rows": policy.HOLDOUT_ROWS},
            "candidate_brier": cand_brier, "baseline_brier": base_brier, "incumbent_brier": inc_brier}


def train_candidate(df: pd.DataFrame, registry: Registry, *, trigger: str, data_sha256: str,
                    data_version: str | None = None, tracking_uri: str = "",
                    model_kind: str = policy.MODEL_KIND, params: dict | None = None,
                    with_walk_forward: bool = False, force_reject: bool = False) -> TrainResult:
    """Train a candidate on valid labelled history, gate it, and promote or reject it.

    ``df`` must contain only validated rows visible at decision time; labels come from it, so the
    training cutoff (trained_through) is the date of the last labelled row, always < last visible date.
    ``force_reject`` exists only for tests/demos of the rejection path.
    """
    params = dict(policy.MODEL_PARAMS if params is None else params)
    X, y, dates = training_frame(df)
    if len(X) < policy.MIN_TRAIN_ROWS + policy.HOLDOUT_ROWS:
        return TrainResult("BLOCKED", None, None, None,
                           f"insufficient labelled rows: {len(X)} < {policy.MIN_TRAIN_ROWS + policy.HOLDOUT_ROWS}")
    try:
        yv = y.to_numpy()
        h = policy.HOLDOUT_ROWS
        cut = len(X) - h
        m_hold = make_model(model_kind, params).fit(X.iloc[:cut][FEATURES], yv[:cut])
        p_hold = m_hold.predict_proba(X.iloc[cut:][FEATURES])[:, 1]
        b_hold = baseline_probs(yv, cut, len(X))
        cand_m, base_m = metrics(yv[cut:], p_hold), metrics(yv[cut:], b_hold)

        inc_model, inc_meta = registry.load()
        inc_m = None
        if inc_model is not None:
            inc_m = metrics(yv[cut:], inc_model.predict_proba(X.iloc[cut:][FEATURES])[:, 1])
        gate = evaluate_gate(cand_m["brier"], base_m["brier"], inc_m["brier"] if inc_m else None, p_hold)
        if force_reject:
            gate["passed"] = False
            gate["checks"]["forced_reject_for_test"] = False

        final = make_model(model_kind, params).fit(X[FEATURES], yv)  # refit on all labelled rows
        version = registry.next_version()
        vdir = registry.root / version
        vdir.mkdir(parents=True, exist_ok=True)
        mpath = vdir / "model.joblib"
        joblib.dump(final, mpath)
        meta = {
            "version": version, "path": f"{version}/model.joblib", "model_sha256": file_sha256(mpath),
            "model_kind": model_kind, "params": params, "features": FEATURES,
            "trained_through": str(dates.iloc[-1]), "train_rows": int(len(X)), "trained_at": utcnow(),
            "data_sha256": data_sha256, "data_version": data_version, "trigger": trigger,
            "holdout": {"candidate": cand_m, "baseline": base_m, "incumbent": inc_m},
            "incumbent_version": inc_meta["version"] if inc_meta else None,
            "decision": "PROMOTED" if gate["passed"] else "REJECTED",
        }
        if with_walk_forward:
            wf = walk_forward(X, y, model_kind, params)
            meta["walk_forward"] = {"model": wf["model"], "baseline": wf["baseline"]}
            meta["walk_forward_skill"] = wf["brier_skill_vs_baseline"]
        meta["mlflow_run_id"] = _mlflow_log(meta, gate, mpath, tracking_uri) if tracking_uri else None
        (vdir / "meta.json").write_text(json.dumps({**meta, "gate": gate}, indent=2), encoding="utf-8")

        reg = registry.read()
        reg["models"][version] = meta
        record = {"timestamp_utc": utcnow(), "candidate": version, "decision": meta["decision"],
                  "trigger": trigger, "previous_serving": reg["serving"], "gate": gate}
        if gate["passed"]:
            reg["serving"] = version
        record["serving_after"] = reg["serving"]
        reg["history"].append(record)
        registry.write(reg)
        return TrainResult(meta["decision"], version, meta, gate,
                           "gate passed" if gate["passed"] else "gate failed")
    except Exception as exc:
        log.exception("training failed")
        return TrainResult("FAILED", None, None, None, f"{type(exc).__name__}: {exc}")


def rollback(registry: Registry, to_version: str, reason: str) -> None:
    reg = registry.read()
    if to_version not in reg["models"]:
        raise KeyError(to_version)
    reg["history"].append({"timestamp_utc": utcnow(), "decision": "ROLLBACK", "previous_serving": reg["serving"],
                           "serving_after": to_version, "reason": reason})
    reg["serving"] = to_version
    registry.write(reg)


def write_manifest(registry: Registry, out: Path, dvc_rev: str | None = None) -> dict:
    meta = registry.serving()
    man = {"serving_model": meta, "dvc_file": "data/nvda.csv.dvc", "dvc_revision": dvc_rev,
           "registry_history": registry.read()["history"], "generated_at": utcnow()}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(man, indent=2), encoding="utf-8")
    return man


def export_models(registry: Registry, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for f in registry.root.rglob("*"):
        if f.is_file():
            t = dest / f.relative_to(registry.root)
            t.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, t)
