"""Generate monitoring/grafana/dashboards/nvda.json (data quality, drift, submissions, latency, model lifecycle)."""
import json
from pathlib import Path

DS = {"type": "prometheus", "uid": "prometheus"}
panels, pid = [], 0


def panel(title, kind, exprs, x, y, w=8, h=7, unit=None, legend=None):
    global pid
    pid += 1
    p = {"id": pid, "title": title, "type": kind, "datasource": DS, "gridPos": {"x": x, "y": y, "w": w, "h": h},
         "targets": [{"refId": chr(65 + i), "expr": e, "legendFormat": (legend or [""] * len(exprs))[i],
                      "datasource": DS} for i, e in enumerate(exprs)],
         "fieldConfig": {"defaults": {"unit": unit} if unit else {}, "overrides": []}, "options": {}}
    if kind == "stat":
        p["options"] = {"reduceOptions": {"calcs": ["lastNotNull"]}, "colorMode": "background", "textMode": "auto"}
    panels.append(p)


def row(title, y):
    global pid
    pid += 1
    panels.append({"id": pid, "type": "row", "title": title, "collapsed": False,
                   "gridPos": {"x": 0, "y": y, "w": 24, "h": 1}, "panels": []})


row("Submissions", 0)
panel("Accepted predictions", "stat", ['sum by (status) (nvda_predictions_total)'], 0, 1, legend=["{{status}}"])
panel("Submission failures (attempts)", "stat", ["nvda_submission_failures_total"], 8, 1)
panel("Events processed / evidence failures", "stat",
      ["nvda_events_processed_total", "nvda_evidence_failures_total"], 16, 1, legend=["events", "evidence failures"])
panel("Abstentions by reason", "timeseries", ["sum by (reason) (nvda_abstentions_total)"], 0, 8, 12,
      legend=["{{reason}}"])
panel("Last probability_up", "timeseries", ["nvda_last_probability_up"], 12, 8, 12, legend=["p_up"])

row("Data quality and drift", 15)
panel("Data validation failures", "timeseries", ["nvda_data_validation_failures_total"], 0, 16, legend=["failures"])
panel("Drift detected (0/1)", "stat", ["nvda_drift_detected"], 8, 16)
panel("PSI per feature (threshold 0.25)", "timeseries", ["nvda_drift_psi"], 16, 16, legend=["{{feature}}"])
panel("Rolling Brier: model vs baseline (matured labels)", "timeseries", ["nvda_rolling_brier"], 0, 23, 12,
      legend=["{{who}}"])
panel("Matured predictions", "stat", ["nvda_matured_predictions"], 12, 23, 12)

row("Latency and model lifecycle", 30)
panel("Event processing latency p50 / p95", "timeseries",
      ["histogram_quantile(0.5, sum by (le) (rate(nvda_prediction_latency_seconds_bucket[10m])))",
       "histogram_quantile(0.95, sum by (le) (rate(nvda_prediction_latency_seconds_bucket[10m])))"],
      0, 31, unit="s", legend=["p50", "p95"])
panel("Retrains by outcome", "stat", ["sum by (outcome) (nvda_model_retrains_total)", "nvda_retrain_blocked_total"],
      8, 31, legend=["{{outcome}}", "blocked"])
panel("Serving model", "stat", ["nvda_model_info == 1"], 16, 31, legend=["{{version}}"])
panel("App up", "stat", ['up{job="nvda-app"}'], 0, 38, 24, 4)

dash = {"uid": "nvda-ops", "title": "NVDA Market Intelligence - Operations", "tags": ["nvda", "mlops"],
        "timezone": "utc", "schemaVersion": 39, "version": 1, "refresh": "10s",
        "time": {"from": "now-3h", "to": "now"}, "panels": panels}
out = Path("monitoring/grafana/dashboards/nvda.json")
out.write_text(json.dumps(dash, indent=2), encoding="utf-8")
print("wrote", out, len(panels), "panels")
