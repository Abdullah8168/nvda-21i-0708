"""Exactly one accepted decision per event; retries reuse the exact payload; restarts change nothing."""
import httpx

from nvda.agent import Agent
from nvda.client import MarketClient
from tests_helpers import TOKEN, make_agent


def attempts(agent):
    return agent.store.read_jsonl("predictions.jsonl")


def test_repeated_polls_do_not_create_new_decisions(tmp_path, v1_csv):
    agent, tc = make_agent(tmp_path, v1_csv)
    tc.post("/mock/advance")
    for _ in range(5):
        agent.step()
    rows = attempts(agent)
    assert len(rows) == 1 and rows[0]["http_status"] == 201
    assert sum(1 for e in agent.store.read_jsonl("agent_events.jsonl") if e["action"] == "PREDICT") == 1


def test_restart_reuses_persisted_payload(tmp_path, v1_csv):
    agent, tc = make_agent(tmp_path, v1_csv)
    tc.post("/mock/advance")
    sess = agent.client.get_session()
    agent.state = "PROCESSING"
    # simulate crash after persisting the payload but before the POST succeeded
    agent.client.post = lambda *a, **k: (None, None)
    agent.process_event(sess)
    saved = agent.store.state["events"]["evt-0001"]["payload"]
    assert agent.store.state["events"]["evt-0001"]["receipt"] is None

    agent2 = Agent(agent.s, client=MarketClient("http://testserver", TOKEN, http=tc, sleep=lambda _: None),
                   sync_retrain=True)
    agent2.bootstrap()
    agent2.step()
    ev = agent2.store.state["events"]["evt-0001"]
    assert ev["receipt"]["status"] == "ACCEPTED"
    accepted = [r for r in attempts(agent2) if r["receipt"]]
    assert len(accepted) == 1 and accepted[0]["payload"] == saved


def test_server_rejects_conflicting_second_submission(tmp_path, v1_csv):
    agent, tc = make_agent(tmp_path, v1_csv)
    tc.post("/mock/advance")
    agent.step()
    payload = dict(agent.store.state["events"]["evt-0001"]["payload"])
    h = {"Authorization": f"Bearer {TOKEN}"}
    assert tc.post("/v1/predictions", json=payload, headers=h).status_code == 200      # identical retry
    payload["probability_up"] = 0.01 if payload["probability_up"] != 0.01 else 0.02
    payload["direction"] = "DOWN"
    assert tc.post("/v1/predictions", json=payload, headers=h).status_code == 409      # conflicting


def test_transient_errors_retry_same_payload(tmp_path, v1_csv):
    agent, tc = make_agent(tmp_path, v1_csv)
    tc.post("/mock/advance")
    real_post = tc.post
    calls = {"n": 0, "bodies": []}

    def flaky(url, **kw):
        if url.endswith("/v1/predictions"):
            calls["n"] += 1
            calls["bodies"].append(kw.get("json"))
            if calls["n"] == 1:
                raise httpx.ConnectTimeout("boom")
            if calls["n"] == 2:
                return httpx.Response(503, json={"error_code": "UNAVAILABLE", "message": "x"},
                                      headers={"Retry-After": "0"})
        return real_post(url, **kw)

    agent.client.http.post = flaky
    agent.step()
    rows = attempts(agent)
    assert [r["http_status"] for r in rows] == [None, 503, 201]
    assert calls["bodies"][0] == calls["bodies"][1] == calls["bodies"][2]
    assert agent.store.state["events"]["evt-0001"]["receipt"]


def test_event_mismatch_between_requests_is_discarded(tmp_path, v1_csv):
    agent, tc = make_agent(tmp_path, v1_csv)
    tc.post("/mock/advance")
    sess = agent.client.get_session()
    tc.post("/mock/advance")                    # event changes before /v1/bars
    assert agent.process_event(sess) is None
    assert "evt-0001" not in agent.store.state["events"]
    agent.step()                                # re-poll handles the new event
    assert "evt-0002" in agent.store.state["events"]


def test_closed_event_gets_no_new_submission(tmp_path, v1_csv):
    agent, tc = make_agent(tmp_path, v1_csv)
    tc.post("/mock/advance")
    tc.post("/mock/close")
    agent.step()
    assert attempts(agent) == [] and agent.state == "CLOSED"


def test_auth_error_not_retried(tmp_path, v1_csv):
    agent, tc = make_agent(tmp_path, v1_csv)
    tc.post("/mock/advance")
    sess = agent.client.get_session()
    agent.client._headers = {"Authorization": "Bearer wrong"}
    agent.client.get_bars = lambda limit: tc.get("/v1/bars", params={"limit": limit},
                                                 headers={"Authorization": f"Bearer {TOKEN}"}).json()
    agent.process_event(sess)
    rows = attempts(agent)
    assert [r["http_status"] for r in rows] == [401]
