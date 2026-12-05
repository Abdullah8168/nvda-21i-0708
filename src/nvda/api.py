"""Student-hosted REST API (port 8000). Starts the agent listener automatically on startup."""
from __future__ import annotations

import base64
import json
import logging
import os
import secrets
import threading
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from .agent import Agent
from .client import ApiError, MarketClient
from .config import load_settings

STATIC = Path(__file__).resolve().parent / "static"

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("nvda.api")


def create_app(agent: Agent | None = None, start_listener: bool = True, client_factory=None) -> FastAPI:
    holder: dict = {"agent": agent, "stop": threading.Event(), "thread": None}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if holder["agent"] is None:
            settings = load_settings()  # raises a clear ConfigError if replay credentials are missing
            saved = Path(settings.evidence_path) / "state" / "connection.json"
            if not settings.replay and saved.exists():  # connection set from the control panel survives restarts
                c = json.loads(saved.read_text(encoding="utf-8"))
                settings = replace(settings, data_mode="replay", market_api_url=c["market_api_url"],
                                   market_api_token=c["token"], session_id=c["session_id"],
                                   roll_no=c.get("roll_no") or settings.roll_no)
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

    # ---------------- runtime connection to a market API (password-protected) ----------------
    def _authorized(request: Request) -> bool:
        user, pw = os.environ.get("UI_ADMIN_USER", ""), os.environ.get("UI_ADMIN_PASSWORD", "")
        auth = request.headers.get("authorization", "")
        if not (user and pw and auth.lower().startswith("basic ")):
            return False
        try:
            u, _, p = base64.b64decode(auth[6:]).decode().partition(":")
        except Exception:
            return False
        return secrets.compare_digest(u, user) and secrets.compare_digest(p, pw)

    def _restart_listener(new_agent: Agent) -> None:
        holder["stop"].set()
        if holder["thread"] is not None:
            holder["thread"].join(timeout=15)
        holder["stop"] = threading.Event()
        holder["agent"] = new_agent

        def run(ag=new_agent, stop=holder["stop"]):
            try:
                ag.bootstrap()
                ag.run_forever(stop)
            except Exception:
                log.exception("agent crashed")
                ag.state = "ERROR"
        holder["thread"] = threading.Thread(target=run, name="agent", daemon=True)
        holder["thread"].start()

    def _conn_file() -> Path | None:
        ag = holder["agent"]
        return ag.store.root / "state" / "connection.json" if ag else None

    @app.get("/ui/api/connection")
    def connection():
        ag = holder["agent"]
        s = ag.s if ag else None
        return {"mode": s.data_mode if s else None, "market_api_url": s.market_api_url if s else None,
                "session_id": s.session_id if s else None, "roll_no": s.roll_no if s else None,
                "connect_enabled": bool(os.environ.get("UI_ADMIN_USER") and os.environ.get("UI_ADMIN_PASSWORD"))}

    @app.post("/ui/api/connect")
    async def connect(request: Request):
        if not _authorized(request):
            return JSONResponse({"error_code": "UNAUTHORIZED", "message": "admin login required"}, status_code=401)
        body = await request.json()
        url = str(body.get("market_api_url", "")).strip().rstrip("/")
        token = str(body.get("token", "")).strip()
        session = str(body.get("session_id", "")).strip()
        ag = holder["agent"]
        roll = str(body.get("roll_no") or ag.s.roll_no).strip()
        if url.endswith("/v1"):
            url = url[:-3]
        if not (url.startswith("http://") or url.startswith("https://")) or not token or not session:
            return JSONResponse({"error_code": "INVALID", "message": "URL (http/https), token and session ID are required"},
                                status_code=422)
        try:  # verify before switching: reachable, token accepted, session matches
            sess = (client_factory or MarketClient)(url, token).get_session()
        except ApiError as exc:
            return JSONResponse({"error_code": "CHECK_FAILED", "message": f"market API check failed: {exc}"},
                                status_code=400)
        except Exception as exc:
            return JSONResponse({"error_code": "UNREACHABLE", "message": f"cannot reach {url}: {exc}"}, status_code=400)
        if sess.get("session_id") != session:
            return JSONResponse({"error_code": "SESSION_MISMATCH",
                                 "message": f"server session is {sess.get('session_id')!r}, not {session!r}"},
                                status_code=400)
        new_settings = replace(ag.s, data_mode="replay", market_api_url=url, market_api_token=token,
                               session_id=session, roll_no=roll)
        _conn_file().write_text(json.dumps({"market_api_url": url, "token": token, "session_id": session,
                                            "roll_no": roll}), encoding="utf-8")
        client = (client_factory or MarketClient)(url, token)
        _restart_listener(Agent(new_settings, client=client, bundled_models=ag.bundled_models))
        log.info("connected to market API %s session %s", url, session)
        return {"connected": True, "phase": sess.get("phase"), "market_api_url": url, "session_id": session,
                "roll_no": roll}

    @app.post("/ui/api/disconnect")
    def disconnect(request: Request):
        if not _authorized(request):
            return JSONResponse({"error_code": "UNAUTHORIZED", "message": "admin login required"}, status_code=401)
        ag = holder["agent"]
        f = _conn_file()
        if f and f.exists():
            f.unlink()
        new_settings = replace(ag.s, data_mode="offline", market_api_url="", market_api_token="", session_id="")
        _restart_listener(Agent(new_settings, bundled_models=ag.bundled_models))
        return {"connected": False, "mode": "offline"}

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
