"""Send a synthetic alert straight to Alertmanager to verify Slack delivery end to end.

python scripts/fire_test_alert.py [http://localhost:9093]
Real alerts come from Prometheus rules (monitoring/prometheus/alerts.yml); this only proves the route.
"""
import json
import sys
import urllib.request
from datetime import datetime, timedelta, timezone

am = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:9093").rstrip("/")
now = datetime.now(timezone.utc)
alert = [{
    "labels": {"alertname": "NVDASlackDeliveryTest", "severity": "info", "service": "nvda"},
    "annotations": {"summary": "NVDA Alertmanager -> Slack delivery test",
                    "description": f"Synthetic test alert sent at {now:%Y-%m-%d %H:%M:%S} UTC."},
    "startsAt": now.isoformat(), "endsAt": (now + timedelta(minutes=5)).isoformat(),
}]
req = urllib.request.Request(f"{am}/api/v2/alerts", data=json.dumps(alert).encode(),
                             headers={"Content-Type": "application/json"}, method="POST")
with urllib.request.urlopen(req, timeout=10) as r:
    print("Alertmanager accepted test alert:", r.status)
