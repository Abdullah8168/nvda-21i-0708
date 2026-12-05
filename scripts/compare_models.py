"""Walk-forward model comparison used to choose the model family (results -> evidence/model_selection.json)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nvda.data import load_csv  # noqa: E402
from nvda.features import training_frame  # noqa: E402
from nvda.model import walk_forward  # noqa: E402

CANDIDATES = [
    ("logreg", {"C": 0.01}), ("logreg", {"C": 0.05}), ("logreg", {"C": 1.0}),
    ("hgb", {}), ("hgb", {"max_depth": 3, "max_iter": 300}),
]


def main(path: str = "data/nvda.csv", out: str = "evidence/model_selection.json") -> None:
    df, _ = load_csv(path)
    X, y, dates = training_frame(df)
    rows = []
    for kind, params in CANDIDATES:
        wf = walk_forward(X, y, kind, params)
        rows.append({"kind": kind, "params": params, "brier": wf["model"]["brier"],
                     "baseline_brier": wf["baseline"]["brier"], "skill": wf["brier_skill_vs_baseline"],
                     "log_loss": wf["model"]["log_loss"], "accuracy": wf["model"]["accuracy"],
                     "balanced_accuracy": wf["model"]["balanced_accuracy"], "test_rows": wf["test_rows"],
                     "test_from": str(dates.iloc[wf["first_test_row"]])})
        print(json.dumps(rows[-1]))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps({"dataset": path, "method": "expanding walk-forward, 5 folds, min_train=500",
                                     "results": rows}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:])
