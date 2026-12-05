"""Leakage-safe features and labels.

Every feature at row t uses only rows <= t (shift/rolling look backwards only). The label at row t
uses close_{t+1}, so the final visible row never has a label and is never used for fitting.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = ["r1", "r2", "r5", "r10", "gap", "vol5", "vol20", "vol_ratio", "range",
            "ma10", "ma20", "ma50", "vz20", "dv"]
MIN_HISTORY = 51  # rows needed before the first complete feature row (50-day mean + 1 return)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    c, o, h, l = df["close"], df["open"], df["high"], df["low"]
    lv = np.log1p(df["volume"].astype(float))
    lc = np.log(c)
    r1 = lc.diff()
    f = pd.DataFrame(index=df.index)
    f["r1"] = r1
    f["r2"] = lc.diff(2)
    f["r5"] = lc.diff(5)
    f["r10"] = lc.diff(10)
    f["gap"] = np.log(o) - lc.shift(1)
    f["vol5"] = r1.rolling(5).std()
    f["vol20"] = r1.rolling(20).std()
    f["vol_ratio"] = f["vol5"] / f["vol20"]
    f["range"] = (h - l) / c
    for n in (10, 20, 50):
        f[f"ma{n}"] = c / c.rolling(n).mean() - 1.0
    f["vz20"] = (lv - lv.rolling(20).mean()) / lv.rolling(20).std()
    f["dv"] = lv.diff()
    return f.replace([np.inf, -np.inf], np.nan)


def build_labels(df: pd.DataFrame) -> pd.Series:
    nxt = df["close"].shift(-1)
    y = (nxt > df["close"]).astype(float)
    y[nxt.isna()] = np.nan  # last row: next close unknown
    return y


def training_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Rows with complete features AND a known label. Returns (X, y, dates)."""
    X = build_features(df)
    y = build_labels(df)
    ok = X.notna().all(axis=1) & y.notna()
    return X[ok].reset_index(drop=True), y[ok].astype(int).reset_index(drop=True), \
        df.loc[ok, "date"].reset_index(drop=True)


def latest_features(df: pd.DataFrame) -> pd.DataFrame | None:
    """Feature row for the last visible session (the one we forecast from)."""
    if len(df) < MIN_HISTORY:
        return None
    X = build_features(df).iloc[[-1]]
    return None if X.isna().any(axis=None) else X
