"""Durable local state and JSON Lines evidence logs (survive container restarts)."""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import pandas as pd

from .data import COLUMNS


class Store:
    def __init__(self, root: Path):
        self.root = Path(root)
        (self.root / "snapshots").mkdir(parents=True, exist_ok=True)
        (self.root / "state").mkdir(parents=True, exist_ok=True)
        self.state_path = self.root / "state" / "agent_state.json"
        self.history_path = self.root / "state" / "history.csv"
        self._lock = threading.RLock()
        self.state = self._load()

    # ---- state ----
    def _load(self) -> dict:
        if self.state_path.exists():
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        return {"events": {}, "evidence_outbox": [], "evidence_seq": 0, "predictions": [],
                "last_event_id": None, "last_receipt_id": None, "last_payload": None,
                "pending_retrain": None, "last_retrain_event_index": -10**9, "event_index": 0,
                "drift_detected": False, "last_alert_active": False}

    def save(self) -> None:
        with self._lock:
            tmp = self.state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.state, indent=1, default=str), encoding="utf-8")
            os.replace(tmp, self.state_path)

    # ---- logs ----
    def append(self, name: str, obj: dict) -> None:
        with self._lock, open(self.root / name, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False, default=str) + "\n")

    def read_jsonl(self, name: str) -> list[dict]:
        p = self.root / name
        if not p.exists():
            return []
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]

    def save_snapshot(self, event_id: str | None, raw: dict, ts: str) -> str:
        name = f"snapshots/{(event_id or 'warmup')}_{ts.replace(':', '')}.json"
        (self.root / name).write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
        return name

    # ---- valid history ----
    def load_history(self) -> pd.DataFrame | None:
        if self.history_path.exists():
            return pd.read_csv(self.history_path, dtype={"date": str})[COLUMNS]
        return None

    def save_history(self, df: pd.DataFrame) -> None:
        with self._lock:
            tmp = self.history_path.with_suffix(".tmp")
            df[COLUMNS].to_csv(tmp, index=False)
            os.replace(tmp, self.history_path)
