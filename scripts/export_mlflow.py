"""Export MLflow runs (params, metrics, tags) to evidence/mlflow_runs.json for offline inspection."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import mlflow


def main(out: str = "evidence/mlflow_runs.json") -> None:
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    exp = mlflow.get_experiment_by_name("nvda-direction")
    runs = [] if exp is None else mlflow.search_runs([exp.experiment_id], output_format="list",
                                                    order_by=["attributes.start_time ASC"])
    data = [{"run_id": r.info.run_id, "run_name": r.info.run_name, "start_time": r.info.start_time,
             "status": r.info.status, "params": r.data.params, "metrics": r.data.metrics,
             "tags": {k: v for k, v in r.data.tags.items() if not k.startswith("mlflow.")}} for r in runs]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"exported {len(data)} runs -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
