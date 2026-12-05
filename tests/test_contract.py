"""Prediction contract: envelope fields, direction rule, abstentions, configuration."""
import re

import pytest

from nvda.config import ConfigError, load_settings
from tests_helpers import make_agent, sess

KEYS = {"schema_version", "roll_no", "session_id", "event_id", "symbol", "as_of", "target_date", "status",
        "direction", "probability_up", "model_version", "model_sha256", "trained_through", "data_sha256",
        "drift_detected", "reason_code"}
HEX64 = re.compile(r"^[0-9a-f]{64}$")


def test_predicted_payload_contract(tmp_path, v1_csv):
    agent, tc = make_agent(tmp_path, v1_csv)
    tc.post("/mock/advance")
    p = agent.process_event(agent.client.get_session())
    assert set(p) == KEYS
    assert p["schema_version"] == "1.0" and p["symbol"] == "NVDA" and p["roll_no"] == "21i-0708"
    assert p["status"] == "PREDICTED" and p["reason_code"] == "OK"
    assert 0.0 <= p["probability_up"] <= 1.0
    assert p["direction"] == ("UP" if p["probability_up"] > 0.5 else "DOWN")
    assert HEX64.match(p["model_sha256"]) and HEX64.match(p["data_sha256"])
    assert p["trained_through"] <= p["as_of"] < p["target_date"]
    assert isinstance(p["drift_detected"], bool)


def test_direction_boundary(tmp_path, v1_csv):
    agent, _ = make_agent(tmp_path, v1_csv)
    s = sess()
    assert agent.build_payload(s, 0.5, "OK", "a" * 64, False)["direction"] == "DOWN"
    assert agent.build_payload(s, 0.500001, "OK", "a" * 64, False)["direction"] == "UP"
    assert agent.build_payload(s, 0.30, "OK", "a" * 64, False)["direction"] == "DOWN"


def test_abstention_envelope(tmp_path, v1_csv):
    agent, _ = make_agent(tmp_path, v1_csv)
    p = agent.build_payload(sess(), None, "INVALID_DATA", None, False)
    assert p["status"] == "ABSTAINED" and p["direction"] is None and p["probability_up"] is None
    assert p["reason_code"] == "INVALID_DATA" and p["drift_detected"] is False and set(p) == KEYS


def test_malformed_as_of_bar_abstains_invalid_data(tmp_path, v1_csv):
    agent, tc = make_agent(tmp_path, v1_csv, malformed={1})
    tc.post("/mock/advance")
    p = agent.process_event(agent.client.get_session())
    assert p["status"] == "ABSTAINED" and p["reason_code"] == "INVALID_DATA"
    assert agent.store.state["events"]["evt-0001"]["receipt"]["status"] == "ACCEPTED"


def test_model_unavailable_abstains(tmp_path, v1_csv):
    agent, tc = make_agent(tmp_path, v1_csv)
    agent._model_for = lambda as_of: (None, None)
    tc.post("/mock/advance")
    p = agent.process_event(agent.client.get_session())
    assert p["reason_code"] == "MODEL_UNAVAILABLE" and p["model_version"] is None


def test_model_trained_after_as_of_falls_back_to_earlier_promoted_model(tmp_path, v1_csv, dev_df):
    from nvda.model import train_candidate
    agent, tc = make_agent(tmp_path, v1_csv)                 # bootstrap model: trained through 2017-02-06
    early = agent.model_version
    train_candidate(dev_df, agent.registry, trigger="t", data_sha256="x")   # through 2018-02-06
    agent._refresh_model()
    assert agent.model_version != early
    tc.post("/mock/advance")
    p = agent.process_event(agent.client.get_session())     # as_of in 2017 < new model's cutoff
    assert p["status"] == "PREDICTED" and p["model_version"] == early
    assert p["trained_through"] < p["as_of"]


def test_abstention_never_reports_model_trained_after_as_of(tmp_path, v1_csv, dev_df):
    """Regression: an INVALID_DATA abstention used to report the serving model even when its
    trained_through was after as_of (found in the Docker replay demo, evt-0002)."""
    from nvda.model import train_candidate
    agent, tc = make_agent(tmp_path, v1_csv, malformed={1})
    train_candidate(dev_df, agent.registry, trigger="t", data_sha256="x")   # serving: through 2018-02-06
    agent._refresh_model()
    tc.post("/mock/advance")
    p = agent.process_event(agent.client.get_session())
    assert p["status"] == "ABSTAINED" and p["reason_code"] == "INVALID_DATA"
    assert p["trained_through"] is None or p["trained_through"] < p["as_of"]


def test_offline_needs_no_credentials_and_replay_requires_them():
    s = load_settings({"ROLL_NO": "0123", "DATA_MODE": "offline"})
    assert s.roll_no == "0123" and not s.replay           # leading zero preserved
    with pytest.raises(ConfigError, match="MARKET_API_TOKEN"):
        load_settings({"ROLL_NO": "1", "DATA_MODE": "replay", "MARKET_API_URL": "http://x", "SESSION_ID": "s"})
    with pytest.raises(ConfigError):
        load_settings({"ROLL_NO": "1", "BARS_LIMIT": "2000"})


def test_secrets_never_logged(tmp_path, v1_csv):
    agent, tc = make_agent(tmp_path, v1_csv)
    tc.post("/mock/advance")
    agent.process_event(agent.client.get_session())
    agent.flush_evidence()
    for f in ("predictions.jsonl", "agent_events.jsonl", "agent_receipts.jsonl"):
        assert "secret-token" not in (agent.store.root / f).read_text(encoding="utf-8")
