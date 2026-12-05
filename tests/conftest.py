import os
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ["NVDA_AUTOCREATE"] = "0"
os.environ["MOCK_AUTOCREATE"] = "0"

DATA = ROOT / "data" / "nvda.csv"
V1 = ROOT / "dvc_store" / "files" / "md5" / "41" / "d3fbba2def36ad6d636518432a9d82"


@pytest.fixture(scope="session")
def dev_df():
    from nvda.data import load_csv
    df, rep = load_csv(DATA)
    assert not rep.issues
    return df


@pytest.fixture
def v1_csv(tmp_path):
    p = tmp_path / "v1.csv"
    shutil.copyfile(V1, p)
    return p


def good_bar(d="2025-03-06", o=120.0, h=124.0, l=119.0, c=123.0, v=210000000):
    return {"date": d, "open": o, "high": h, "low": l, "close": c, "volume": v}
