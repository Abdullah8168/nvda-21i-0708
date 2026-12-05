"""Student-built mock of the instructor market API (contract v1/v2) for offline development and tests.

Never used against the real service. Replays rows of a local CSV:
  MOCK_CSV           development CSV (default data/nvda.csv)
  MOCK_WARMUP_ROWS   rows visible during WAITING (default 1100)
  MOCK_EVENTS        number of OPEN events (default 20)
  MOCK_AUTO_SECONDS  >0: advance automatically every N seconds (default 0 = manual POST /mock/advance)
  MOCK_WINDOW        event deadline window in seconds (default 90)
  MOCK_MALFORMED     comma list of event numbers whose as_of bar is served malformed (null close), repaired next
  MOCK_SHIFT_FROM    event number from which a synthetic volatility/volume regime shift is applied (0 = off)
  MOCK_TOKEN / MOCK_SESSION   expected bearer token / session id
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def create_mock_app(csv: str | None = None, warmup: int | None = None, events: int | None = None,
                    token: str | None = None, session: str | None = None, malformed: set[int] | None = None,
                    shift_from: int | None = None, window: float | None = None,
                    auto_seconds: float | None = None) -> FastAPI:
    e = os.environ
    csv = csv or e.get("MOCK_CSV", "data/nvda.csv")
    warmup = int(warmup if warmup is not None else e.get("MOCK_WARMUP_ROWS", 1100))
    n_events = int(events if events is not None else e.get("MOCK_EVENTS", 20))
    token = token if token is not None else e.get("MOCK_TOKEN", "dev-token")
    session = session if session is not None else e.get("MOCK_SESSION", "mock-01")
    malformed = malformed if malformed is not None else {int(x) for x in e.get("MOCK_MALFORMED", "").split(",") if x}
    shift_from = int(shift_from if shift_from is not None else e.get("MOCK_SHIFT_FROM", 0))
    window = float(window if window is not None else e.get("MOCK_WINDOW", 90))
    auto = float(auto_seconds if auto_seconds is not None else e.get("MOCK_AUTO_SECONDS", 0))

    df = pd.read_csv(csv, dtype={"date": str})
    if shift_from:
        # synthetic regime shift: returns x3 and volume x4 from the shift event onwards
        start = warmup + shift_from - 1
        r = np.log(df["close"]).diff().fillna(0).to_numpy()
        close = df["close"].to_numpy().copy()
        for i in range(start, len(df)):
            close[i] = close[i - 1] * np.exp(3.0 * r[i])
        ratio = close / df["close"].to_numpy()
        for c in ("open", "high", "low"):
            df[c] = df[c] * ratio
        df["close"] = close
        df.loc[start:, "volume"] = df.loc[start:, "volume"] * 4
    n_events = min(n_events, len(df) - warmup - 1)
    rows = [{"date": r.date, "open": round(float(r.open), 4), "high": round(float(r.high), 4),
             "low": round(float(r.low), 4), "close": round(float(r.close), 4), "volume": int(r.volume)}
            for r in df.itertuples(index=False)]

    st = {"k": 0, "deadline": None, "receipts": {}, "evidence": {}, "finished": False}
    lock = threading.Lock()
    app = FastAPI(title="mock instructor API")
    app.state.mock = st

    def phase() -> str:
        if st["finished"]:
            return "FINISHED"
        if st["k"] == 0:
            return "WAITING"
        return "OPEN" if _now() <= st["deadline"] else "CLOSED"

    def visible_rows() -> list[dict]:
        k = st["k"]
        n = warmup + (k if not st["finished"] else n_events + 1)
        vis = [dict(r) for r in rows[:n]]
        if k in malformed and not st["finished"]:
            vis[-1]["close"] = None                     # malformed as_of bar; repaired next release
        return vis

    def err(status: int, code: str, msg: str):
        return JSONResponse({"error_code": code, "message": msg}, status_code=status)

    def auth(h: str | None):
        return h == f"Bearer {token}"

    def session_body() -> dict:
        p = phase()
        k = st["k"]
        open_like = p in ("OPEN", "CLOSED")
        return {"session_id": session, "symbol": "NVDA", "mode": "REPLAY", "phase": p,
                "as_of": rows[warmup + k - 1]["date"] if k else (rows[warmup + n_events]["date"] if st["finished"] else None),
                "next_session": rows[warmup + k]["date"] if open_like else None,
                "event_id": f"evt-{k:04d}" if open_like else None,
                "deadline_utc": _iso(st["deadline"]) if open_like else None, "poll_seconds": 1,
                "evidence_deadline_utc": _iso(_now() + timedelta(minutes=10)) if st["finished"] else None}

    @app.get("/v1/session")
    def get_session(authorization: str | None = Header(None)):
        if not auth(authorization):
            return err(401, "UNAUTHORIZED", "bad token")
        return session_body()

    @app.get("/v1/bars")
    def get_bars(limit: int = 750, authorization: str | None = Header(None)):
        if not auth(authorization):
            return err(401, "UNAUTHORIZED", "bad token")
        b = session_body()
        return {"session_id": session, "event_id": b["event_id"], "as_of": b["as_of"],
                "bars": visible_rows()[-max(1, min(limit, 1500)):]}

    @app.post("/v1/predictions")
    async def post_prediction(request: Request, authorization: str | None = Header(None)):
        if not auth(authorization):
            return err(401, "UNAUTHORIZED", "bad token")
        body = await request.json()
        key = (body.get("session_id"), body.get("roll_no"), body.get("event_id"))
        canon = json.dumps(body, sort_keys=True)
        with lock:
            if key in st["receipts"]:
                rec, prev = st["receipts"][key]
                return JSONResponse(rec, 200) if prev == canon else err(409, "CONFLICT", "different payload")
            b = session_body()
            if body.get("session_id") != session:
                return err(403, "IDENTITY_MISMATCH", "session")
            if phase() != "OPEN" or body.get("event_id") != b["event_id"]:
                return err(409, "EVENT_CLOSED", "stale or closed event")
            if body.get("as_of") != b["as_of"] or body.get("target_date") != b["next_session"]:
                return err(422, "INVALID_PAYLOAD", "dates")
            if body.get("status") == "PREDICTED":
                p = body.get("probability_up")
                if not isinstance(p, (int, float)) or not 0 <= p <= 1 or \
                        body.get("direction") != ("UP" if p > 0.5 else "DOWN"):
                    return err(422, "INVALID_PAYLOAD", "probability/direction")
            rec = {"receipt_id": hashlib.md5(canon.encode()).hexdigest(), "accepted_at": _iso(_now()),
                   "status": "ACCEPTED"}
            st["receipts"][key] = (rec, canon)
            return JSONResponse(rec, 201)

    @app.post("/v1/agent-events")
    async def post_evidence(request: Request, authorization: str | None = Header(None)):
        if not auth(authorization):
            return err(401, "UNAUTHORIZED", "bad token")
        raw = await request.body()
        if len(raw) > 64 * 1024:
            return err(413, "TOO_LARGE", "max 64 KiB")
        body = json.loads(raw)
        need = {"schema_version", "roll_no", "session_id", "event_id", "evidence_id", "timestamp_utc", "action",
                "outcome", "model_version", "details"}
        if set(body) != need or not isinstance(body["details"], dict):
            return err(422, "INVALID_PAYLOAD", f"keys {sorted(set(body) ^ need)}")
        key = (body["session_id"], body["roll_no"], body["evidence_id"])
        canon = json.dumps(body, sort_keys=True)
        with lock:
            if key in st["evidence"]:
                rec, prev = st["evidence"][key]
                return JSONResponse(rec, 200) if prev == canon else err(409, "CONFLICT", "evidence id reused")
            rec = {"receipt_id": hashlib.md5(canon.encode()).hexdigest(), "accepted_at": _iso(_now()),
                   "status": "ACCEPTED"}
            st["evidence"][key] = (rec, canon)
            return JSONResponse(rec, 201)

    @app.post("/mock/advance")
    def advance():
        with lock:
            if st["k"] >= n_events:
                st["finished"] = True
            else:
                st["k"] += 1
                st["deadline"] = _now() + timedelta(seconds=window)
        return session_body()

    @app.post("/mock/close")
    def close():
        st["deadline"] = _now() - timedelta(seconds=1)
        return session_body()

    if auto > 0:
        def ticker():
            while not st["finished"]:
                time.sleep(auto)
                advance()
        threading.Thread(target=ticker, daemon=True).start()
    return app


app = create_mock_app() if os.environ.get("MOCK_AUTOCREATE", "1") == "1" and \
    os.path.exists(os.environ.get("MOCK_CSV", "data/nvda.csv")) else None
