"""Operational agent: observes the market API, chooses and executes tools, persists traces.

Tools: fetch, validate, drift_check, predict, submit, retrain (+ evidence delivery).
States (exposed at /agent/status): STARTING, OFFLINE, WAITING, PROCESSING, SUBMITTED, CLOSED, FINISHED, ERROR.
Actions logged: FETCH, VALIDATE, DRIFT_CHECK, RETRAIN_REQUESTED, TRAIN, QUALITY_CHECK, PROMOTE, REJECT,
PREDICT, SUBMIT, ABSTAIN, ERROR.
"""
from __future__ import annotations

import json
import logging
import shutil
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics as M
from . import policy
from .client import ApiError, MarketClient, parse_ts
from .config import Settings
from .data import canonical_sha256, frame_to_bars, load_csv, merge_history, validate_bars
from .drift import data_drift, performance_drift
from .features import FEATURES, latest_features
from .model import Registry, train_candidate, utcnow
from .store import Store

log = logging.getLogger("nvda.agent")
REASONS = ("INVALID_DATA", "INSUFFICIENT_DATA", "MODEL_UNAVAILABLE", "DRIFT_UNSAFE")


class Agent:
    def __init__(self, settings: Settings, client: MarketClient | None = None,
                 bundled_models: Path | None = None, sync_retrain: bool = False):
        self.s = settings
        self.store = Store(settings.evidence_path)
        self.registry = Registry(settings.model_dir)
        self.client = client
        if settings.replay and client is None:
            self.client = MarketClient(settings.market_api_url, settings.market_api_token)
        self.bundled_models = bundled_models
        self.sync_retrain = sync_retrain          # tests: run retraining inline
        self._model = None
        self._model_meta = None
        self._retrain_thread: threading.Thread | None = None
        self._lock = threading.RLock()
        self.state = "STARTING"
        self.last_action = None
        self.session_id = settings.session_id if settings.replay else None
        self.ready = False

    # ------------------------------------------------------------------ bootstrap
    def bootstrap(self) -> None:
        if self.registry.read()["serving"] is None and self.bundled_models and \
                (self.bundled_models / "registry.json").exists():
            for f in self.bundled_models.rglob("*"):
                if f.is_file():
                    t = self.registry.root / f.relative_to(self.bundled_models)
                    t.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, t)
        hist = self.store.load_history()
        if hist is None:
            hist, rep = load_csv(self.s.dataset_path) if Path(self.s.dataset_path).exists() else (None, None)
            if hist is not None:
                self.store.save_history(hist)
        self.history = hist if hist is not None else pd.DataFrame(columns=["date", "open", "high", "low",
                                                                           "close", "volume"])
        if self.registry.read()["serving"] is None and len(self.history):
            self._retrain(trigger="bootstrap_no_model", event_id=None, as_of=None, sync=True)
        self._refresh_model()
        self.ready = self._model is not None
        reg = self.registry.read()
        M.MODEL_INFO.labels(reg["serving"] or "none").set(1)
        self.log_event("FETCH", "BOOTSTRAP", None, {"history_rows": int(len(self.history)),
                                                   "serving": reg["serving"], "mode": self.s.data_mode},
                       central=False)

    def _refresh_model(self) -> None:
        meta = self.registry.serving()
        if meta and (self._model_meta is None or meta["version"] != self._model_meta["version"]):
            model, meta = self.registry.load()
            with self._lock:
                old = self._model_meta["version"] if self._model_meta else None
                self._model, self._model_meta = model, meta
            if old:
                M.MODEL_INFO.labels(old).set(0)
            M.MODEL_INFO.labels(meta["version"]).set(1)
            log.info("serving model %s loaded", meta["version"])

    @property
    def model_version(self) -> str | None:
        return self._model_meta["version"] if self._model_meta else None

    # ------------------------------------------------------------------ evidence
    def log_event(self, action: str, outcome: str, event_id: str | None, details: dict,
                  central: bool = True) -> str:
        self.last_action = action
        ts = utcnow()
        self.store.append("agent_events.jsonl", {
            "timestamp_utc": ts, "roll_no": self.s.roll_no, "session_id": self.session_id,
            "event_id": event_id, "action": action, "outcome": outcome,
            "model_version": self.model_version, "details": details})
        with self._lock:
            self.store.state["evidence_seq"] += 1
            seq = self.store.state["evidence_seq"]
            evidence_id = f"{event_id or 'session'}-{action.lower()}-{seq:05d}"[:128]
            if central and self.s.replay:
                body = json.dumps(details, default=str)
                if len(body) > 48_000:
                    details = {"truncated": True, "summary": body[:2000]}
                self.store.state["evidence_outbox"].append({
                    "schema_version": "1.0", "roll_no": self.s.roll_no, "session_id": self.session_id,
                    "event_id": event_id, "evidence_id": evidence_id, "timestamp_utc": ts, "action": action,
                    "outcome": outcome, "model_version": self.model_version,
                    "details": json.loads(json.dumps(details, default=str))})
            self.store.save()
        return evidence_id

    def flush_evidence(self, budget_s: float = 3.0, deadline: datetime | None = None) -> None:
        if not self.s.replay or self.client is None:
            return
        t_end = time.monotonic() + budget_s
        while self.store.state["evidence_outbox"] and time.monotonic() < t_end:
            payload = self.store.state["evidence_outbox"][0]
            status, body = self.client.post("/v1/agent-events", payload, deadline=None, max_attempts=1)
            rec = {"timestamp_utc": utcnow(), "payload": payload, "http_status": status,
                   "receipt": body if status in (200, 201) else None,
                   "error": None if status in (200, 201) else json.dumps(body)[:500] if body else "transport"}
            self.store.append("agent_receipts.jsonl", rec)
            if status in (200, 201) or status in (409, 413, 422, 401, 403):
                if status not in (200, 201):
                    M.EVIDENCE_FAILURES.inc()
                with self._lock:
                    self.store.state["evidence_outbox"].pop(0)
                    self.store.save()
            else:
                M.EVIDENCE_FAILURES.inc()
                break  # transient: retry on a later loop iteration

    # ------------------------------------------------------------------ tools
    def tool_fetch(self, sess: dict) -> dict | None:
        snap = self.client.get_bars(self.s.bars_limit)
        ok = (snap.get("session_id") == sess.get("session_id") and snap.get("event_id") == sess.get("event_id")
              and snap.get("as_of") == sess.get("as_of"))
        path = self.store.save_snapshot(sess.get("event_id"), snap, utcnow())
        self.log_event("FETCH", "OK" if ok else "EVENT_MISMATCH", sess.get("event_id"),
                       {"rows": len(snap.get("bars") or []), "as_of": snap.get("as_of"),
                        "snapshot_ref": path, "session_event": sess.get("event_id"),
                        "snapshot_event": snap.get("event_id")}, central=not ok)
        return snap if ok else None

    def tool_validate(self, bars: list, as_of: str, event_id: str | None):
        df, rep = validate_bars(bars)
        as_of_ok = as_of in set(df["date"]) and (df["date"].max() == as_of if len(df) else False)
        after = [b for b in (bars or []) if isinstance(b, dict) and isinstance(b.get("date"), str)
                 and b["date"] > as_of]
        outcome = "PASS"
        if rep.issues or after:
            M.VALIDATION_FAILURES.inc()
            outcome = "ROWS_REJECTED"
        if not as_of_ok or after:
            outcome = "FAIL_AS_OF_BAR"
        self.log_event("VALIDATE", outcome, event_id,
                       {**rep.as_dict(), "as_of": as_of, "as_of_bar_valid": as_of_ok,
                        "rows_after_as_of": len(after)}, central=True)
        return df, rep, (as_of_ok and not after)

    def tool_drift_check(self, hist: pd.DataFrame, event_id: str | None) -> dict:
        tt = self._model_meta["trained_through"] if self._model_meta else None
        dd = data_drift(hist, tt)
        pdft = performance_drift([p for p in self.store.state["predictions"] if p.get("y") is not None])
        detected = bool(dd["detected"] or pdft["detected"])
        for f, v in dd.get("features", {}).items():
            M.DRIFT_PSI.labels(f).set(v["psi"])
        if pdft.get("model_brier") is not None:
            M.PERF_BRIER.labels("model").set(pdft["model_brier"])
            M.PERF_BRIER.labels("baseline").set(pdft["baseline_brier"])
        M.MATURED.set(len([p for p in self.store.state["predictions"] if p.get("y") is not None]))
        M.DRIFT.set(1 if detected else 0)
        details = {"statistic": dd.get("statistic"), "threshold": policy.PSI_THRESHOLD,
                   "window": {"current_rows": dd["current_rows"], "reference_rows": dd["reference_rows"]},
                   "data_drift": dd, "performance_drift": pdft, "detected": detected}
        eid = self.log_event("DRIFT_CHECK", "DETECTED" if detected else
                             ("INSUFFICIENT_SAMPLE" if not dd["sufficient"] else "NOT_DETECTED"), event_id, details)
        return {"detected": detected, "evidence_id": eid, "details": details}

    def _model_for(self, as_of: str):
        """Serving model, or - if it was trained on data after as_of - the newest previously promoted
        model whose training cutoff is before as_of (leakage-safe fallback)."""
        if self._model is not None and self._model_meta["trained_through"] < as_of:
            return self._model, self._model_meta
        reg = self.registry.read()
        promoted = {h["candidate"] for h in reg["history"] if h.get("decision") == "PROMOTED"}
        ok = [m for v, m in reg["models"].items() if v in promoted and m["trained_through"] < as_of]
        if not ok:
            return None, None
        best = max(ok, key=lambda m: m["trained_through"])
        return self.registry.load(best["version"])

    def tool_predict(self, hist: pd.DataFrame, as_of: str) -> tuple[float | None, str, dict | None]:
        model, meta = self._model_for(as_of)
        if model is None:
            return None, "MODEL_UNAVAILABLE", None
        if len(hist) < policy.MIN_VALID_HISTORY:
            return None, "INSUFFICIENT_DATA", meta
        X = latest_features(hist)
        if X is None:
            return None, "INSUFFICIENT_DATA", meta
        p = float(model.predict_proba(X[FEATURES])[:, 1][0])
        if not np.isfinite(p) or not 0.0 <= p <= 1.0:
            return None, "MODEL_UNAVAILABLE", meta
        return round(p, 6), "OK", meta

    def tool_submit(self, ev: dict, deadline: datetime | None) -> None:
        payload = ev["payload"]
        start_attempt = ev.get("attempts", 0)

        def on_attempt(n, status, receipt, err):
            if status not in (200, 201):
                M.SUBMISSION_FAILURES.inc()
            self.store.append("predictions.jsonl", {
                "timestamp_utc": utcnow(), "roll_no": self.s.roll_no, "session_id": payload["session_id"],
                "event_id": payload["event_id"], "attempt_no": start_attempt + n, "payload": payload,
                "http_status": status, "receipt": receipt, "error": err})
            ev["attempts"] = start_attempt + n
            self.store.save()

        status, body = self.client.post("/v1/predictions", payload, deadline=deadline, on_attempt=on_attempt)
        if status in (200, 201) and isinstance(body, dict) and body.get("receipt_id"):
            first = ev.get("receipt") is None
            ev["receipt"], ev["http_status"] = body, status
            self.store.state["last_receipt_id"] = body["receipt_id"]
            if first:
                M.PREDICTIONS.labels(payload["status"]).inc()
            self.state = "SUBMITTED"
            self.log_event("SUBMIT", "ACCEPTED", payload["event_id"],
                           {"http_status": status, "receipt_id": body["receipt_id"], "status": payload["status"]})
        else:
            ev["last_error"] = {"http_status": status, "body": body}
            self.log_event("SUBMIT", f"FAILED_{status}", payload["event_id"], {"http_status": status, "body": body})
            if status in (401, 403):
                self.state = "ERROR"
        self.store.save()

    # ------------------------------------------------------------------ retraining
    def _retrain(self, trigger: str, event_id: str | None, as_of: str | None, sync: bool = False,
                 trigger_evidence: str | None = None) -> None:
        if self._retrain_thread and self._retrain_thread.is_alive():
            self.log_event("RETRAIN_REQUESTED", "SKIPPED_ALREADY_RUNNING", event_id, {"trigger": trigger})
            return
        hist = self.history if as_of is None else self.history[self.history["date"] <= as_of]
        hist = hist.copy()
        data_sha = canonical_sha256(frame_to_bars(hist))
        label_cutoff = hist["date"].iloc[-2] if len(hist) > 1 else None
        data_version = f"visible-history:{hist['date'].iloc[-1] if len(hist) else None}:{(data_sha or '')[:12]}"
        self.log_event("RETRAIN_REQUESTED", "STARTED", event_id,
                       {"trigger": trigger, "trigger_evidence_id": trigger_evidence, "data_version": data_version,
                        "data_sha256": data_sha, "label_cutoff": label_cutoff, "rows": int(len(hist))})

        def job():
            old = self.registry.serving()
            res = train_candidate(hist, self.registry, trigger=trigger, data_sha256=data_sha,
                                  data_version=data_version, tracking_uri=self.s.mlflow_tracking_uri)
            if res.status == "BLOCKED":
                M.RETRAIN_BLOCKED.inc()
                self.store.state["pending_retrain"] = {"trigger": trigger, "trigger_evidence": trigger_evidence,
                                                       "since": utcnow()}
                self.store.save()
                self.log_event("TRAIN", "BLOCKED_INSUFFICIENT_DATA", event_id,
                               {"reason": res.reason, "min_rows": policy.MIN_TRAIN_ROWS + policy.HOLDOUT_ROWS,
                                "data_version": data_version, "label_cutoff": label_cutoff})
                return
            if res.status == "FAILED":
                M.RETRAINS.labels("failed").inc()
                self.log_event("TRAIN", "FAILED", event_id, {"reason": res.reason, "data_version": data_version})
                return
            self.store.state["pending_retrain"] = None
            self.store.save()
            m = res.meta
            self.log_event("TRAIN", "COMPLETED", event_id,
                           {"candidate": res.version, "trained_through": m["trained_through"],
                            "train_rows": m["train_rows"], "data_version": data_version,
                            "label_cutoff": label_cutoff, "mlflow_run_id": m["mlflow_run_id"],
                            "model_sha256": m["model_sha256"]})
            self.log_event("QUALITY_CHECK", "PASS" if res.gate["passed"] else "FAIL", event_id,
                           {"candidate": res.version, **res.gate})
            if res.status == "PROMOTED":
                M.RETRAINS.labels("promoted").inc()
                self._refresh_model()
                self.log_event("PROMOTE", "SERVING", event_id,
                               {"old_version": old and old["version"], "old_sha256": old and old["model_sha256"],
                                "new_version": res.version, "new_sha256": m["model_sha256"],
                                "serving_now": self.model_version,
                                "serving_verified": self.model_version == res.version})
            else:
                M.RETRAINS.labels("rejected").inc()
                self.log_event("REJECT", "INCUMBENT_KEPT", event_id,
                               {"candidate": res.version, "candidate_sha256": m["model_sha256"],
                                "serving_now": self.model_version, "reason": res.reason})

        with self._lock:
            self.store.state["last_retrain_event_index"] = self.store.state["event_index"]
            self.store.save()
        if sync or self.sync_retrain:
            job()
        else:
            self._retrain_thread = threading.Thread(target=job, name="retrain", daemon=True)
            self._retrain_thread.start()

    # ------------------------------------------------------------------ label settlement
    def settle_labels(self) -> int:
        closes = dict(zip(self.history["date"], self.history["close"]))
        n = 0
        for p in self.store.state["predictions"]:
            if p.get("y") is None and p["target_date"] in closes and p["as_of"] in closes:
                p["y"] = int(closes[p["target_date"]] > closes[p["as_of"]])
                p["settled_at"] = utcnow()
                n += 1
        if n:
            self.store.save()
        return n

    def _baseline_now(self, hist: pd.DataFrame) -> float:
        c = hist["close"].to_numpy()
        y = (c[1:] > c[:-1]).astype(float)[-policy.BASELINE_WINDOW:]
        lo, hi = policy.BASELINE_CLIP
        return float(np.clip(y.mean() if len(y) else 0.5, lo, hi))

    # ------------------------------------------------------------------ event processing
    def build_payload(self, sess: dict, p: float | None, reason: str, data_sha: str | None,
                      drift: bool, meta: dict | None = None, use_serving: bool = True) -> dict:
        predicted = p is not None and reason == "OK"
        meta = meta if meta is not None or not use_serving else self._model_meta
        return {
            "schema_version": "1.0", "roll_no": self.s.roll_no, "session_id": sess["session_id"],
            "event_id": sess["event_id"], "symbol": "NVDA", "as_of": sess["as_of"],
            "target_date": sess["next_session"], "status": "PREDICTED" if predicted else "ABSTAINED",
            "direction": ("UP" if p > 0.5 else "DOWN") if predicted else None,
            "probability_up": p if predicted else None,
            "model_version": meta["version"] if meta else None,
            "model_sha256": meta["model_sha256"] if meta else None,
            "trained_through": meta["trained_through"] if meta else None,
            "data_sha256": data_sha, "drift_detected": bool(drift), "reason_code": reason}

    def process_event(self, sess: dict) -> dict | None:
        """One OPEN event: fetch -> verify -> validate -> drift -> predict/abstain -> persist -> submit."""
        t0 = time.perf_counter()
        eid, as_of = sess["event_id"], sess["as_of"]
        self.state = "PROCESSING"
        snap = self.tool_fetch(sess)
        if snap is None:
            return None  # event changed between requests: discard and re-poll
        bars = snap.get("bars")
        data_sha = canonical_sha256(bars) if isinstance(bars, list) else None
        df, rep, as_of_ok = self.tool_validate(bars if isinstance(bars, list) else [], as_of, eid)

        with self._lock:
            self.store.state["event_index"] += 1
        if len(df):
            self.history = merge_history(self.history, df[df["date"] <= as_of])
            self.store.save_history(self.history)
        self.settle_labels()
        hist = self.history[self.history["date"] <= as_of]

        drift = self.tool_drift_check(hist, eid)
        if as_of_ok:
            p, reason, used = self.tool_predict(hist, as_of)
        else:
            # abstaining: still report only a model whose training cutoff is before as_of (contract)
            p, reason, used = None, "INVALID_DATA", self._model_for(as_of)[1]
        payload = self.build_payload(sess, p, reason, data_sha, drift["detected"], meta=used, use_serving=False)
        if payload["status"] == "PREDICTED":
            self.log_event("PREDICT", "OK", eid, {"probability_up": p, "direction": payload["direction"],
                                                  "model_version": payload["model_version"],
                                                  "fallback_model": payload["model_version"] != self.model_version},
                           central=False)
            M.LAST_PROB.set(p)
        else:
            M.ABSTENTIONS.labels(reason).inc()
            self.log_event("ABSTAIN", reason, eid, {"reason_code": reason, "as_of_bar_valid": as_of_ok,
                                                    "valid_rows": int(len(hist))})
        ev = {"payload": payload, "receipt": None, "attempts": 0, "created_at": utcnow()}
        with self._lock:
            self.store.state["events"][eid] = ev       # persist BEFORE sending
            self.store.state["last_event_id"] = eid
            self.store.state["last_payload"] = payload
            self.store.state["drift_detected"] = drift["detected"]
            if payload["status"] == "PREDICTED":
                self.store.state["predictions"].append({
                    "event_id": eid, "as_of": as_of, "target_date": sess["next_session"], "p": p,
                    "baseline": self._baseline_now(hist), "y": None, "model_version": self.model_version})
            self.store.save()
        self.tool_submit(ev, parse_ts(sess.get("deadline_utc")))
        M.LATENCY.observe(time.perf_counter() - t0)
        M.EVENTS_SEEN.inc()
        self._after_event(drift, eid, as_of)
        return payload

    def _after_event(self, drift: dict, eid: str, as_of: str) -> None:
        """Retraining runs after the submission so it never delays an on-time prediction."""
        st = self.store.state
        since = st["event_index"] - st["last_retrain_event_index"]
        actionable = drift["detected"] and (not st.get("last_alert_active") or
                                            since >= policy.RETRAIN_COOLDOWN_EVENTS)
        st["last_alert_active"] = drift["detected"]
        self.store.save()
        if actionable:
            self._retrain(trigger="drift_alert", event_id=eid, as_of=as_of, trigger_evidence=drift["evidence_id"])
        elif st.get("pending_retrain"):
            pr = st["pending_retrain"]
            self._retrain(trigger="resume_blocked:" + pr["trigger"], event_id=eid, as_of=as_of,
                          trigger_evidence=pr.get("trigger_evidence"))

    # ------------------------------------------------------------------ loops
    def run_offline(self) -> dict | None:
        """Offline: forecast from the last CSV row; never contacts the central API."""
        self.state = "OFFLINE"
        if not len(self.history):
            return None
        hist = self.history
        as_of = hist["date"].iloc[-1]
        drift = self.tool_drift_check(hist, None)
        p, reason, used = self.tool_predict(hist, as_of)
        sess = {"session_id": "offline", "event_id": None, "as_of": as_of, "next_session": None}
        payload = self.build_payload(sess, p, reason, canonical_sha256(frame_to_bars(hist)), drift["detected"],
                                     meta=used)
        self.log_event("PREDICT" if p is not None else "ABSTAIN", reason, None,
                       {"probability_up": p, "as_of": as_of, "mode": "offline"}, central=False)
        self.store.state["last_payload"] = payload
        self.store.save()
        self.store.append("predictions.jsonl", {
            "timestamp_utc": utcnow(), "roll_no": self.s.roll_no, "session_id": "offline", "event_id": None,
            "attempt_no": 0, "payload": payload, "http_status": None, "receipt": None,
            "error": "offline mode: not submitted"})
        return payload

    def step(self) -> float:
        """One listener iteration. Returns seconds to sleep before the next poll."""
        try:
            sess = self.client.get_session()
        except ApiError as exc:
            self.state = "ERROR"
            self.log_event("ERROR", f"SESSION_HTTP_{exc.status}", None, {"error": str(exc)}, central=False)
            return self.s.poll_seconds * (6 if exc.status in (401, 403) else 1)
        poll = float(sess.get("poll_seconds") or self.s.poll_seconds)
        if sess.get("session_id") != self.s.session_id:
            self.state = "ERROR"
            self.log_event("ERROR", "SESSION_ID_MISMATCH", None,
                           {"expected": self.s.session_id, "got": sess.get("session_id")}, central=False)
            return poll
        phase = sess.get("phase")
        if phase == "WAITING":
            if self.state != "WAITING":
                self._warmup()
            self.state = "WAITING"
        elif phase == "OPEN":
            eid = sess.get("event_id")
            ev = self.store.state["events"].get(eid)
            if ev and ev.get("receipt"):
                pass                                            # already accepted: no new decision
            elif ev:                                            # restart / retry: SAME payload
                self.tool_submit(ev, parse_ts(sess.get("deadline_utc")))
            else:
                self.process_event(sess)
        elif phase == "CLOSED":
            last = self.store.state["events"].get(sess.get("event_id") or "")
            if last and not last.get("receipt") and not last.get("closed_retry"):
                last["closed_retry"] = True                     # identical retry may recover the receipt
                self.tool_submit(last, None)
            if self.state not in ("ERROR",):
                self.state = "CLOSED"
        elif phase == "FINISHED":
            if self.state != "FINISHED":
                self._finish(sess)
            self.state = "FINISHED"
            ed = parse_ts(sess.get("evidence_deadline_utc"))
            if ed is None or datetime.now(timezone.utc) < ed:
                self.flush_evidence(budget_s=5)
            return max(poll, 10)
        self.flush_evidence(budget_s=min(3.0, poll))
        return poll

    def _warmup(self) -> None:
        try:
            snap = self.client.get_bars(self.s.bars_limit)
        except ApiError as exc:
            self.log_event("ERROR", "WARMUP_FETCH_FAILED", None, {"error": str(exc)}, central=False)
            return
        path = self.store.save_snapshot(None, snap, utcnow())
        df, rep = validate_bars(snap.get("bars") or [])
        if len(df):
            self.history = merge_history(self.history, df)
            self.store.save_history(self.history)
        self.log_event("FETCH", "WARMUP", None, {"rows": len(snap.get("bars") or []), "valid": rep.n_valid,
                                                "snapshot_ref": path}, central=False)

    def _finish(self, sess: dict) -> None:
        try:
            snap = self.client.get_bars(self.s.bars_limit)
            self.store.save_snapshot("final", snap, utcnow())
            df, _ = validate_bars(snap.get("bars") or [])
            if len(df):
                self.history = merge_history(self.history, df)
                self.store.save_history(self.history)
        except ApiError as exc:
            self.log_event("ERROR", "FINAL_FETCH_FAILED", None, {"error": str(exc)}, central=False)
        n = self.settle_labels()
        mat = [p for p in self.store.state["predictions"] if p.get("y") is not None]
        summ = {}
        if mat:
            p = np.array([m["p"] for m in mat]); y = np.array([m["y"] for m in mat])
            summ = {"matured": len(mat), "accuracy": float(((p > 0.5) == y).mean()),
                    "brier": float(np.mean((p - y) ** 2))}
        self.log_event("DRIFT_CHECK", "SESSION_FINISHED", None, {"settled_now": n, "summary": summ,
                                                                 "as_of": sess.get("as_of")})

    def run_forever(self, stop: threading.Event) -> None:
        if not self.s.replay:
            self.run_offline()
            return
        self.state = "WAITING"
        self._warmup()
        while not stop.is_set():
            try:
                delay = self.step()
            except Exception as exc:  # never let the listener die
                log.exception("listener iteration failed")
                self.state = "ERROR"
                self.log_event("ERROR", "UNHANDLED", None, {"error": f"{type(exc).__name__}: {exc}"}, central=False)
                delay = self.s.poll_seconds
            stop.wait(delay)

    def status(self) -> dict:
        st = self.store.state
        return {"roll_no": self.s.roll_no, "last_event_id": st.get("last_event_id"), "state": self.state,
                "last_action": self.last_action, "model_version": self.model_version,
                "drift_detected": bool(st.get("drift_detected")), "last_receipt_id": st.get("last_receipt_id"),
                "mode": self.s.data_mode, "pending_evidence": len(st.get("evidence_outbox", [])),
                "retrain_running": bool(self._retrain_thread and self._retrain_thread.is_alive()),
                "pending_retrain": st.get("pending_retrain")}
