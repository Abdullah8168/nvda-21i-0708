"""Authenticated client for the instructor market API (replay mode only)."""
from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Callable

import httpx

TRANSIENT = {429, 500, 502, 503, 504}
PERMANENT = {400, 401, 403, 404, 409, 413, 422}


def parse_ts(s: str | None) -> datetime | None:
    if not s:
        return None
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


class ApiError(RuntimeError):
    def __init__(self, status: int | None, body: object, msg: str = ""):
        super().__init__(f"HTTP {status}: {msg or body}")
        self.status, self.body = status, body


class MarketClient:
    def __init__(self, base_url: str, token: str, *, timeout: float = 10.0,
                 http: httpx.Client | None = None, sleep: Callable[[float], None] = time.sleep):
        self.base = base_url.rstrip("/")
        self._headers = {"Authorization": f"Bearer {token}"}
        self.http = http or httpx.Client(timeout=timeout)
        self.sleep = sleep

    def _get(self, path: str, params: dict | None = None, tries: int = 3) -> dict:
        last: Exception | None = None
        for i in range(tries):
            try:
                r = self.http.get(f"{self.base}{path}", params=params, headers=self._headers)
            except httpx.HTTPError as exc:
                last = exc
                self.sleep(min(2 ** i, 4))
                continue
            if r.status_code == 200:
                return r.json()
            if r.status_code in TRANSIENT and i < tries - 1:
                self.sleep(_retry_after(r, 2 ** i))
                continue
            raise ApiError(r.status_code, _json(r))
        raise ApiError(None, str(last), "transport error")

    def get_session(self) -> dict:
        return self._get("/v1/session")

    def get_bars(self, limit: int) -> dict:
        return self._get("/v1/bars", {"limit": limit})

    def post(self, path: str, payload: dict, *, deadline: datetime | None,
             on_attempt: Callable[[int, int | None, dict | None, str | None], None] | None = None,
             max_attempts: int = 8) -> tuple[int | None, dict | None]:
        """POST the *same* payload until accepted, a permanent error, or the deadline passes."""
        status, body = None, None
        for attempt in range(1, max_attempts + 1):
            err = None
            try:
                r = self.http.post(f"{self.base}{path}", json=payload,
                                   headers={**self._headers, "Content-Type": "application/json"})
                status, body = r.status_code, _json(r)
                if status not in (200, 201):
                    err = (body or {}).get("error_code") if isinstance(body, dict) else str(body)
            except httpx.HTTPError as exc:
                status, body, err, r = None, None, f"transport: {type(exc).__name__}: {exc}", None
            if on_attempt:
                on_attempt(attempt, status, body if status in (200, 201) else None, err)
            if status in (200, 201) or status in PERMANENT:
                return status, body
            wait = _retry_after(r, min(2 ** (attempt - 1), 8)) if r is not None else min(2 ** (attempt - 1), 8)
            if deadline is not None:
                remaining = (deadline - datetime.now(timezone.utc)).total_seconds()
                if remaining <= wait + 0.5:
                    break
            self.sleep(wait)
        return status, body


def _json(r: httpx.Response):
    try:
        return r.json()
    except ValueError:
        return {"raw": r.text[:500]}


def _retry_after(r: httpx.Response | None, default: float) -> float:
    if r is not None and r.headers.get("Retry-After"):
        try:
            return max(0.0, float(r.headers["Retry-After"]))
        except ValueError:
            pass
    return float(default)
