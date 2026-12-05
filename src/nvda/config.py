"""Runtime configuration from environment variables.

Only connection/runtime settings live here. Drift and quality-gate criteria are frozen in
``nvda.policy`` and are deliberately not configurable through the environment.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


class ConfigError(RuntimeError):
    pass


@dataclass(frozen=True)
class Settings:
    roll_no: str
    data_mode: str
    dataset_path: Path
    market_api_url: str
    market_api_token: str
    session_id: str
    poll_seconds: float
    bars_limit: int
    evidence_path: Path
    model_dir: Path
    mlflow_tracking_uri: str

    @property
    def replay(self) -> bool:
        return self.data_mode == "replay"


def load_settings(env: dict | None = None) -> Settings:
    e = os.environ if env is None else env
    mode = e.get("DATA_MODE", "offline").strip().lower()
    if mode not in ("offline", "replay"):
        raise ConfigError(f"DATA_MODE must be offline or replay, got {mode!r}")
    try:
        poll = float(e.get("POLL_SECONDS", "5") or 5)
        limit = int(e.get("BARS_LIMIT", "750") or 750)
    except ValueError as exc:
        raise ConfigError(f"invalid numeric setting: {exc}") from exc
    if poll <= 0:
        raise ConfigError("POLL_SECONDS must be positive")
    if not 1 <= limit <= 1500:
        raise ConfigError("BARS_LIMIT must be in 1..1500")
    s = Settings(
        roll_no=str(e.get("ROLL_NO", "")).strip(),
        data_mode=mode,
        dataset_path=Path(e.get("DATASET_PATH", "data/nvda.csv")),
        market_api_url=str(e.get("MARKET_API_URL", "")).strip().rstrip("/"),
        market_api_token=str(e.get("MARKET_API_TOKEN", "")).strip(),
        session_id=str(e.get("SESSION_ID", "")).strip(),
        poll_seconds=poll,
        bars_limit=limit,
        evidence_path=Path(e.get("EVIDENCE_PATH", "runtime/evidence")),
        model_dir=Path(e.get("MODEL_DIR", "runtime/models")),
        mlflow_tracking_uri=str(e.get("MLFLOW_TRACKING_URI", "")).strip(),
    )
    if not s.roll_no:
        raise ConfigError("ROLL_NO is required")
    if s.replay:
        missing = [k for k, v in (("MARKET_API_URL", s.market_api_url),
                                  ("MARKET_API_TOKEN", s.market_api_token),
                                  ("SESSION_ID", s.session_id)) if not v]
        if missing:
            raise ConfigError(f"replay mode requires: {', '.join(missing)}")
    return s
