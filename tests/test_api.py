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
