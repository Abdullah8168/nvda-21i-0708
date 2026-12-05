"""End-to-end replay demo against the in-process mock (no network, never the central API).

python scripts/smoke_replay.py [out_dir]
Warm-up on DVC v1 data, 15 events, malformed as_of bar at event 3, regime shift from event 4.
"""
from __future__ import annotations

import json
import shutil
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fastapi.testclient import TestClient  # noqa: E402

from nvda.agent import Agent  # noqa: E402
from nvda.client import MarketClient  # noqa: E402
from nvda.config import load_settings  # noqa: E402
from nvda.mock_server import create_mock_app  # noqa: E402


def main(out: str = "runtime/smoke") -> None:
    out = Path(out)
    shutil.rmtree(out, ignore_errors=True)
    v1 = out / "nvda_v1.csv"
    v1.parent.mkdir(parents=True)
    shutil.copyfile("dvc_store/files/md5/41/d3fbba2def36ad6d636518432a9d82", v1)
    mock = create_mock_app(csv="data/nvda.csv", warmup=1100, events=15, token="t", session="mock-01",
                           malformed={3}, shift_from=4, window=60)
    tc = TestClient(mock)
    s = load_settings({"ROLL_NO": "21i-0708", "DATA_MODE": "replay", "DATASET_PATH": str(v1),
                       "MARKET_API_URL": "http://testserver", "MARKET_API_TOKEN": "t", "SESSION_ID": "mock-01",
                       "EVIDENCE_PATH": str(out / "evidence"), "MODEL_DIR": str(out / "models")})
    agent = Agent(s, client=MarketClient("http://testserver", "t", http=tc, sleep=lambda _: None),
                  sync_retrain=True)
    agent.bootstrap()
    agent.step()                                # WAITING warm-up
    for _ in range(16):
        tc.post("/mock/advance")
        agent.step()                            # process OPEN event
        agent.step()                            # repeated poll of the same event -> no new decision
    agent.step()                                # FINISHED
    preds = agent.store.read_jsonl("predictions.jsonl")
    events = agent.store.read_jsonl("agent_events.jsonl")
    summary = {
        "submissions": len({p["event_id"] for p in preds if p["receipt"]}),
        "attempts": len(preds),
        "statuses": [p["payload"]["status"] + ":" + p["payload"]["reason_code"] for p in preds if p["receipt"]],
        "actions": {a: sum(1 for e in events if e["action"] == a) for a in sorted({e["action"] for e in events})},
        "retrain_outcomes": [(e["action"], e["outcome"], e["details"].get("candidate")) for e in events
                             if e["action"] in ("TRAIN", "QUALITY_CHECK", "PROMOTE", "REJECT")],
        "evidence_receipts": len(agent.store.read_jsonl("agent_receipts.jsonl")),
        "pending_evidence": len(agent.store.state["evidence_outbox"]),
        "status": agent.status(),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
