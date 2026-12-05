"""Data drift (PSI + KS) and performance drift/bias on matured predictions."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from . import policy
from .features import build_features


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = policy.PSI_BINS) -> float:
    ref, cur = ref[np.isfinite(ref)], cur[np.isfinite(cur)]
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def data_drift(history: pd.DataFrame, trained_through: str | None) -> dict:
    """Compare the last DRIFT_CURRENT_ROWS visible sessions with the serving model's last
    DRIFT_REFERENCE_ROWS training sessions."""
    feats = build_features(history)
    feats["date"] = history["date"].values
    cur = feats.tail(policy.DRIFT_CURRENT_ROWS).dropna(subset=policy.DRIFT_FEATURES)
    if trained_through:
        ref = feats[(feats["date"] <= trained_through) & ~feats["date"].isin(set(cur["date"]))]
    else:
        ref = feats.iloc[:0]
    ref = ref.tail(policy.DRIFT_REFERENCE_ROWS).dropna(subset=policy.DRIFT_FEATURES)
    out = {"method": "PSI+KS", "psi_threshold": policy.PSI_THRESHOLD, "ks_pvalue": policy.KS_PVALUE,
           "min_features": policy.DRIFT_MIN_FEATURES, "reference_rows": len(ref), "current_rows": len(cur),
           "min_current_rows": policy.DRIFT_MIN_CURRENT_ROWS, "features": {}, "detected": False,
           "sufficient": len(cur) >= policy.DRIFT_MIN_CURRENT_ROWS and len(ref) >= 100}
    if not out["sufficient"]:
        return out
    breaches = 0
    for f in policy.DRIFT_FEATURES:
        p = psi(ref[f].to_numpy(), cur[f].to_numpy())
        ks = ks_2samp(ref[f], cur[f])
        breach = p > policy.PSI_THRESHOLD and ks.pvalue < policy.KS_PVALUE
        breaches += breach
        out["features"][f] = {"psi": round(p, 4), "ks_stat": round(float(ks.statistic), 4),
                              "ks_pvalue": float(ks.pvalue), "breach": bool(breach)}
    out["breaches"] = int(breaches)
    out["statistic"] = max(v["psi"] for v in out["features"].values())
    out["detected"] = breaches >= policy.DRIFT_MIN_FEATURES
    return out


def performance_drift(matured: list[dict]) -> dict:
    """matured: [{'p': prob_up, 'y': 0/1, 'baseline': p_base}] in chronological order."""
    w = matured[-policy.PERF_WINDOW:]
    out = {"window": policy.PERF_WINDOW, "min_matured": policy.PERF_MIN_MATURED, "n": len(w),
           "brier_margin": policy.PERF_BRIER_MARGIN, "bias_max": policy.PERF_BIAS_MAX,
           "detected": False, "sufficient": len(w) >= policy.PERF_MIN_MATURED}
    if not w:
        return out
    p = np.array([m["p"] for m in w]); y = np.array([m["y"] for m in w]); b = np.array([m["baseline"] for m in w])
    out.update(model_brier=float(np.mean((p - y) ** 2)), baseline_brier=float(np.mean((b - y) ** 2)),
               bias=float(p.mean() - y.mean()))
    if out["sufficient"]:
        out["detected"] = bool(out["model_brier"] > out["baseline_brier"] + policy.PERF_BRIER_MARGIN
                               or abs(out["bias"]) > policy.PERF_BIAS_MAX)
    return out
