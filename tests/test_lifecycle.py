"""Model promotion, rejection/fallback, blocked retraining, rollback and drift-triggered retraining."""
import pytest

from nvda import metrics as M
from nvda.drift import data_drift, psi
from nvda.model import Registry, rollback, train_candidate
from tests_helpers import make_agent


def _train(df, reg, **kw):
    return train_candidate(df, reg, trigger="test", data_sha256="x", **kw)


def test_passing_candidate_is_promoted_and_served(dev_df, tmp_path):
    reg = Registry(tmp_path)
    r1 = _train(dev_df.head(1000), reg)
    assert r1.status == "PROMOTED" and reg.read()["serving"] == "nvda-v1"
    r2 = _train(dev_df, reg)
    assert r2.gate["incumbent_brier"] is not None
    if r2.status == "PROMOTED":
        assert reg.read()["serving"] == "nvda-v2"
    model, meta = reg.load()
    assert meta["version"] == reg.read()["serving"] and model is not None


def test_failing_candidate_is_rejected_and_incumbent_kept(dev_df, tmp_path):
    reg = Registry(tmp_path)
    _train(dev_df.head(1000), reg)
    r = _train(dev_df, reg, force_reject=True)
    assert r.status == "REJECTED"
    assert reg.read()["serving"] == "nvda-v1"
    assert reg.read()["history"][-1]["decision"] == "REJECTED"
    assert reg.load()[1]["version"] == "nvda-v1"          # fallback still loadable


def test_gate_rejects_candidate_worse_than_baseline(dev_df, tmp_path):
    reg = Registry(tmp_path)
    # an almost unregularised boosted model overfits and loses to the baseline on the holdout
    r = _train(dev_df, reg, model_kind="hgb", params={"max_depth": 8, "max_iter": 400, "learning_rate": 0.3,
                                                       "min_samples_leaf": 2})
    assert r.status == "REJECTED" and not r.gate["checks"]["beats_baseline"]
    assert reg.read()["serving"] is None


def test_insufficient_data_blocks_training(dev_df, tmp_path):
    r = _train(dev_df.head(200), Registry(tmp_path))
    assert r.status == "BLOCKED" and "insufficient" in r.reason


def test_rollback_and_hash_check(dev_df, tmp_path):
    reg = Registry(tmp_path)
    _train(dev_df.head(1000), reg)
    _train(dev_df, reg)
    rollback(reg, "nvda-v1", "test")
    assert reg.read()["serving"] == "nvda-v1"
    (tmp_path / "nvda-v1" / "model.joblib").write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="hash mismatch"):
        reg.load()


def test_psi_detects_shift_and_ignores_same_distribution():
    import numpy as np
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 500)
    assert psi(a, rng.normal(0, 1, 500)) < 0.1
    assert psi(a, rng.normal(0, 3, 60)) > 0.25


def test_no_drift_on_unchanged_history(dev_df):
    out = data_drift(dev_df, dev_df.date.iloc[-60])
    assert out["sufficient"] and not out["detected"]


def test_drift_alert_triggers_retrain_and_promotion(tmp_path, v1_csv):
    agent, tc = make_agent(tmp_path, v1_csv, shift_from=1, events=12)
    before = agent.model_version
    for _ in range(12):
        tc.post("/mock/advance")
        agent.step()
    ev = agent.store.read_jsonl("agent_events.jsonl")
    acts = [e["action"] for e in ev]
    assert any(e["action"] == "DRIFT_CHECK" and e["outcome"] == "DETECTED" for e in ev)
    assert "RETRAIN_REQUESTED" in acts and "QUALITY_CHECK" in acts
    assert "PROMOTE" in acts or "REJECT" in acts
    req = next(e for e in ev if e["action"] == "RETRAIN_REQUESTED" and e["details"]["trigger"] == "drift_alert")
    assert req["details"]["trigger_evidence_id"] and req["details"]["label_cutoff"]
    if "PROMOTE" in acts:
        pr = next(e for e in ev if e["action"] == "PROMOTE")
        assert pr["details"]["serving_verified"] and agent.model_version != before


def test_rejected_candidate_in_agent_keeps_serving(tmp_path, v1_csv, monkeypatch):
    agent, tc = make_agent(tmp_path, v1_csv)
    before = agent.model_version
    import nvda.agent as A
    real = A.train_candidate
    monkeypatch.setattr(A, "train_candidate", lambda *a, **k: real(*a, **{**k, "force_reject": True}))
    rejected0 = M.RETRAINS.labels("rejected")._value.get()
    agent._retrain("drift_alert", "evt-x", None, sync=True, trigger_evidence="e1")
    assert agent.model_version == before
    assert M.RETRAINS.labels("rejected")._value.get() == rejected0 + 1
    assert agent.store.read_jsonl("agent_events.jsonl")[-1]["action"] == "REJECT"


def test_blocked_retrain_resumes_automatically(tmp_path, v1_csv, monkeypatch):
    agent, tc = make_agent(tmp_path, v1_csv)
    import nvda.agent as A
    from nvda.model import TrainResult
    real = A.train_candidate
    monkeypatch.setattr(A, "train_candidate", lambda *a, **k: TrainResult("BLOCKED", None, None, None, "insufficient"))
    agent._retrain("drift_alert", "evt-1", None, sync=True, trigger_evidence="e1")
    assert agent.store.state["pending_retrain"]["trigger"] == "drift_alert"
    monkeypatch.setattr(A, "train_candidate", real)
    tc.post("/mock/advance")
    agent.step()                                     # next event resumes the blocked retrain
    assert agent.store.state["pending_retrain"] is None
    ev = agent.store.read_jsonl("agent_events.jsonl")
    assert any(e["action"] == "RETRAIN_REQUESTED" and e["details"]["trigger"].startswith("resume_blocked")
               for e in ev)
