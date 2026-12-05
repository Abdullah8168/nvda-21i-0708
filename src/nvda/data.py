"""Ingestion, normalisation, validation and hashing of daily OHLCV bars."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import pandas as pd

COLUMNS = ["date", "open", "high", "low", "close", "volume"]
PRICE_COLS = ["open", "high", "low", "close"]


@dataclass
class ValidationReport:
    n_received: int = 0
    n_valid: int = 0
    issues: list[dict] = field(default_factory=list)

    @property
    def n_invalid_rows(self) -> int:
        return len({(i["index"]) for i in self.issues if i.get("index") is not None})

    def as_dict(self) -> dict:
        return {"n_received": self.n_received, "n_valid": self.n_valid,
                "n_invalid_rows": self.n_invalid_rows, "issues": self.issues[:50]}


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _parse_date(v) -> date | None:
    if not isinstance(v, str) or len(v) != 10:
        return None
    try:
        return date.fromisoformat(v)
    except ValueError:
        return None


def validate_bars(bars: list[dict]) -> tuple[pd.DataFrame, ValidationReport]:
    """Validate raw bar dicts (API or CSV records).

    Returns the valid rows as a date-sorted DataFrame plus a report. Rows are never repaired or
    imputed: an invalid row is dropped and recorded. Every row of a duplicated date is dropped,
    because we cannot know which copy is right.
    """
    rep = ValidationReport(n_received=len(bars) if isinstance(bars, list) else 0)
    if not isinstance(bars, list):
        rep.issues.append({"index": None, "date": None, "rule": "bars_not_a_list"})
        return pd.DataFrame(columns=COLUMNS), rep

    good: list[dict] = []
    for i, b in enumerate(bars):
        def bad(rule: str) -> None:
            rep.issues.append({"index": i, "date": b.get("date") if isinstance(b, dict) else None,
                               "rule": rule})
        if not isinstance(b, dict):
            bad("row_not_object"); continue
        missing = [c for c in COLUMNS if c not in b]
        if missing:
            bad("missing_fields:" + ",".join(missing)); continue
        d = _parse_date(b["date"])
        if d is None:
            bad("invalid_date"); continue
        if not all(_is_number(b[c]) for c in PRICE_COLS):
            bad("non_finite_price"); continue
        o, h, l, c = (float(b[k]) for k in PRICE_COLS)
        if min(o, h, l, c) <= 0:
            bad("non_positive_price"); continue
        if l > min(o, c) or h < max(o, c) or l > h:
            bad("ohlc_inconsistent"); continue
        v = b["volume"]
        if not _is_number(v) or float(v) != int(v) or v < 0:
            bad("invalid_volume"); continue
        good.append({"date": d.isoformat(), "open": o, "high": h, "low": l, "close": c,
                     "volume": int(v), "_i": i})

    df = pd.DataFrame(good, columns=COLUMNS + ["_i"])
    dup = df["date"].duplicated(keep=False)
    for _, r in df[dup].iterrows():
        rep.issues.append({"index": int(r["_i"]), "date": r["date"], "rule": "duplicate_date"})
    df = df[~dup].drop(columns="_i").sort_values("date").reset_index(drop=True)
    rep.n_valid = len(df)
    return df, rep


def load_csv(path: str | Path) -> tuple[pd.DataFrame, ValidationReport]:
    """Load the development CSV (date,open,high,low,close,volume) and validate it."""
    raw = pd.read_csv(path, dtype={"date": str})
    missing = [c for c in COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    records = raw[COLUMNS].astype(object).where(raw[COLUMNS].notna(), None).to_dict("records")
    for r in records:  # pandas gives numpy ints for volume; keep plain python numbers
        for k in ("open", "high", "low", "close", "volume"):
            if r[k] is not None:
                r[k] = r[k].item() if hasattr(r[k], "item") else r[k]
    return validate_bars(records)


def canonical_sha256(bars: list[dict]) -> str | None:
    """Reference hash of the received snapshot (assignment contract). None if not serialisable."""
    try:
        ordered = sorted(bars, key=lambda b: str(b.get("date")) if isinstance(b, dict) else "")
        blob = json.dumps(ordered, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                          allow_nan=False)
    except (TypeError, ValueError):
        return None
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def frame_to_bars(df: pd.DataFrame) -> list[dict]:
    return [{"date": r.date, "open": float(r.open), "high": float(r.high), "low": float(r.low),
             "close": float(r.close), "volume": int(r.volume)} for r in df.itertuples(index=False)]


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def merge_history(base: pd.DataFrame, snapshot: pd.DataFrame) -> pd.DataFrame:
    """Union of stored valid history and a validated snapshot; the snapshot is authoritative for
    the dates it covers (corrections replace older values)."""
    if snapshot.empty:
        return base.copy()
    keep = base[~base["date"].isin(set(snapshot["date"]))]
    return pd.concat([keep, snapshot], ignore_index=True).sort_values("date").reset_index(drop=True)
