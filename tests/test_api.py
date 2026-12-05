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


def test_ready_is_503_without_model(tmp_path, v1_csv):
    agent, _ = make_agent(tmp_path, v1_csv, bootstrap=False)
    with TestClient(create_app(agent, start_listener=False)) as c:
        r = c.get("/ready")
        assert r.status_code == 503 and r.json()["ready"] is False
