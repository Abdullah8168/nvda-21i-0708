"""Extract the NVDA development dataset from the multi-ticker all_stocks_5yr.csv.

Usage: python scripts/extract_nvda.py <all_stocks_5yr.csv> [--out data/nvda.csv] [--through YYYY-MM-DD]

``--through`` produces an earlier snapshot (used for the DVC v1 initial training snapshot).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nvda.data import COLUMNS, file_sha256, load_csv  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("--out", default="data/nvda.csv")
    ap.add_argument("--through", default=None)
    a = ap.parse_args()

    raw = pd.read_csv(a.source, dtype={"date": str})
    nv = raw[raw["Name"] == "NVDA"][COLUMNS].sort_values("date")
    if a.through:
        nv = nv[nv["date"] <= a.through]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    nv.to_csv(out, index=False, lineterminator="\n")

    df, rep = load_csv(out)
    if rep.issues:
        print(json.dumps(rep.as_dict(), indent=2))
        return 1
    print(json.dumps({"source_sha256": file_sha256(a.source), "out": str(out),
                      "out_sha256": file_sha256(out), "rows": len(df),
                      "first": df.date.iloc[0], "last": df.date.iloc[-1]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
