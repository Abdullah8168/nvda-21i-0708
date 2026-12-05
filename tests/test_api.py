"""Student-hosted endpoints."""
from fastapi.testclient import TestClient

from nvda.api import create_app
from tests_helpers import make_agent


def test_endpoints_before_and_after_first_event(tmp_path, v1_csv):
    agent, tc = make_agent(tmp_path, v1_csv)
    with TestClient(create_app(agent, start_listener=False)) as c:
        assert c.get("/health").json() == {"status": "ok", "roll_no": "21i-0708"}
        r = c.get("/ready")
        assert r.status_code == 200 and r.json()["model_version"] == agent.model_version
        assert c.get("/prediction/latest").status_code == 404
        st = c.get("/agent/status").json()
        assert set(st) >= {"roll_no", "last_event_id", "state", "last_action", "model_version",
                           "drift_detected", "last_receipt_id"}
        m = c.get("/metrics").text
        for name in ("nvda_predictions_total", "nvda_data_validation_failures_total", "nvda_drift_detected",
                     "nvda_model_retrains_total", "nvda_prediction_latency_seconds", "nvda_submission_failures_total"):
            assert name in m
        tc.post("/mock/advance")
        agent.step()
        assert c.get("/prediction/latest").json()["event_id"] == "evt-0001"
        assert c.get("/agent/status").json()["last_receipt_id"]


def test_control_panel_ui_and_its_data_endpoints(tmp_path, v1_csv):
    agent, tc = make_agent(tmp_path, v1_csv)
    tc.post("/mock/advance")
    agent.step()
    with TestClient(create_app(agent, start_listener=False)) as c:
        for path in ("/", "/ui"):
            r = c.get(path)
            assert r.status_code == 200 and "NVDA Market Intelligence" in r.text
        ev = c.get("/ui/api/events?limit=5").json()
        assert 0 < len(ev) <= 5 and {"action", "outcome", "timestamp_utc"} <= set(ev[-1])
        pr = c.get("/ui/api/predictions").json()
        assert pr[-1]["event_id"] == "evt-0001"
        reg = c.get("/ui/api/registry").json()
        assert reg["serving"] == agent.model_version
        blob = c.get("/ui/api/events?limit=1000").text + c.get("/ui/api/predictions").text
        assert "secret-token" not in blob


def test_ready_is_503_without_model(tmp_path, v1_csv):
    agent, _ = make_agent(tmp_path, v1_csv, bootstrap=False)
    with TestClient(create_app(agent, start_listener=False)) as c:
        r = c.get("/ready")
        assert r.status_code == 503 and r.json()["ready"] is False


def test_connect_popup_switches_cloud_agent_to_replay(tmp_path, v1_csv, monkeypatch):
    """The control-panel 'Connect to market API' flow: auth required, URL/token/session verified, agent hot-swapped."""
    import base64
    from nvda.client import MarketClient
    from tests_helpers import TOKEN
    monkeypatch.setenv("UI_ADMIN_USER", "instructor")
    monkeypatch.setenv("UI_ADMIN_PASSWORD", "pw")
    agent, tc = make_agent(tmp_path, v1_csv)
    factory = lambda url, token: MarketClient(url, token, http=tc, sleep=lambda _: None)
    auth = {"Authorization": "Basic " + base64.b64encode(b"instructor:pw").decode()}
    body = {"market_api_url": "http://testserver", "token": TOKEN, "session_id": "s-1"}
    with TestClient(create_app(agent, start_listener=False, client_factory=factory)) as c:
        assert c.post("/ui/api/connect", json=body).status_code == 401                       # no login
        bad = {**body, "session_id": "wrong"}
        assert c.post("/ui/api/connect", json=bad, headers=auth).json()["error_code"] == "SESSION_MISMATCH"
        r = c.post("/ui/api/connect", json=body, headers=auth)
        assert r.status_code == 200 and r.json()["connected"] is True
        conn = c.get("/ui/api/connection").json()
        assert conn["mode"] == "replay" and conn["market_api_url"] == "http://testserver" and "token" not in conn
        tc.post("/mock/advance")
        import time
        for _ in range(100):                                                                   # agent polls by itself
            if c.get("/agent/status").json()["last_receipt_id"]:
                break
            time.sleep(0.1)
        assert c.get("/agent/status").json()["last_event_id"] == "evt-0001"
        d = c.post("/ui/api/disconnect", headers=auth)
        assert d.status_code == 200 and c.get("/ui/api/connection").json()["mode"] == "offline"
