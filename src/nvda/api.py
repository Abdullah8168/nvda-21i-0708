"""Student-hosted REST API (port 8000). Starts the agent listener automatically on startup."""
from __future__ import annotations

import logging
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Response
from fastapi.responses import FileResponse, JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from .agent import Agent
from .config import load_settings

STATIC = Path(__file__).resolve().parent / "static"

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("nvda.api")


def create_app(agent: Agent | None = None, start_listener: bool = True) -> FastAPI:
    holder: dict = {"agent": agent, "stop": threading.Event(), "thread": None}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if holder["agent"] is None:
            settings = load_settings()  # raises a clear ConfigError if replay credentials are missing
            log.info("starting in %s mode for roll_no=%s", settings.data_mode, settings.roll_no)
            holder["agent"] = Agent(settings, bundled_models=Path(os.environ.get("BUNDLED_MODELS", "models")))
        ag: Agent = holder["agent"]
        if start_listener:
            def run():
                try:
                    if not ag.ready:
                        ag.bootstrap()
                    ag.run_forever(holder["stop"])
                except Exception:
                    log.exception("agent crashed")
                    ag.state = "ERROR"
            holder["thread"] = threading.Thread(target=run, name="agent", daemon=True)
            holder["thread"].start()
        yield
        holder["stop"].set()

    app = FastAPI(title="NVDA market intelligence", version="1.0.0", lifespan=lifespan)

    @app.get("/health")
    def health():
        ag = holder["agent"]
        return {"status": "ok", "roll_no": ag.s.roll_no if ag else os.environ.get("ROLL_NO")}

    @app.get("/ready")
    def ready():
        ag = holder["agent"]
        ok = bool(ag and ag.ready and ag.model_version)
        return JSONResponse({"ready": ok, "model_version": ag.model_version if ag else None},
                            status_code=200 if ok else 503)

    @app.get("/prediction/latest")
    def latest():
        ag = holder["agent"]
        payload = ag.store.state.get("last_payload") if ag else None
        if not payload:
            return JSONResponse({"error_code": "NOT_FOUND", "message": "no prediction attempted yet"},
                                status_code=404)
        return payload

    @app.get("/agent/status")
    def status():
        ag = holder["agent"]
        if ag is None:
            return {"roll_no": os.environ.get("ROLL_NO"), "last_event_id": None, "state": "STARTING",
                    "last_action": None, "model_version": None, "drift_detected": False, "last_receipt_id": None}
        return ag.status()

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    # ---------------- control-panel UI (read-only; never exposes credentials) ----------------
    @app.get("/", include_in_schema=False)
    @app.get("/ui", include_in_schema=False)
    def ui():
        return FileResponse(STATIC / "index.html", media_type="text/html")

    def _tail(name: str, limit: int) -> list[dict]:
        ag = holder["agent"]
        if ag is None:
            return []
        rows = ag.store.read_jsonl(name)
        return rows[-max(1, min(limit, 1000)):]

    @app.get("/ui/api/events")
    def ui_events(limit: int = 200):
        return _tail("agent_events.jsonl", limit)

    @app.get("/ui/api/predictions")
    def ui_predictions(limit: int = 100):
        return _tail("predictions.jsonl", limit)

    @app.get("/ui/api/registry")
    def ui_registry():
        ag = holder["agent"]
        return ag.registry.read() if ag else {"serving": None, "models": {}, "history": []}

    return app


app = create_app() if os.environ.get("NVDA_AUTOCREATE", "1") == "1" else None
