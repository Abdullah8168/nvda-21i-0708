"""Prometheus metrics (required names + a few extra operational ones)."""
from prometheus_client import Counter, Gauge, Histogram

PREDICTIONS = Counter("nvda_predictions_total", "Accepted prediction records", ["status"])
VALIDATION_FAILURES = Counter("nvda_data_validation_failures_total", "Snapshots/rows failing validation")
DRIFT = Gauge("nvda_drift_detected", "1 if the latest drift check detected actionable drift")
RETRAINS = Counter("nvda_model_retrains_total", "Retraining outcomes", ["outcome"])
LATENCY = Histogram("nvda_prediction_latency_seconds", "Event processing duration (excl. polling)",
                    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 30, 60, 90))
SUBMISSION_FAILURES = Counter("nvda_submission_failures_total", "Failed prediction submission attempts")

# extra
DRIFT_PSI = Gauge("nvda_drift_psi", "PSI per monitored feature", ["feature"])
PERF_BRIER = Gauge("nvda_rolling_brier", "Rolling Brier of matured predictions", ["who"])
MATURED = Gauge("nvda_matured_predictions", "Number of predictions with a matured label")
MODEL_INFO = Gauge("nvda_model_info", "Serving model (value 1)", ["version"])
LAST_PROB = Gauge("nvda_last_probability_up", "Last submitted probability_up")
EVENTS_SEEN = Counter("nvda_events_processed_total", "OPEN events processed")
EVIDENCE_FAILURES = Counter("nvda_evidence_failures_total", "Failed agent-evidence deliveries")
ABSTENTIONS = Counter("nvda_abstentions_total", "Abstentions by reason", ["reason"])
RETRAIN_BLOCKED = Counter("nvda_retrain_blocked_total", "Retrain attempts blocked for insufficient data")
for s in ("PREDICTED", "ABSTAINED"):
    PREDICTIONS.labels(s)
for o in ("promoted", "rejected", "failed"):
    RETRAINS.labels(o)
DRIFT.set(0)
