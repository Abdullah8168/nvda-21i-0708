from fastapi.testclient import TestClient

from conftest import DATA
from nvda.agent import Agent
from nvda.client import MarketClient
from nvda.config import load_settings
from nvda.mock_server import create_mock_app

TOKEN = "secret-token"


def make_agent(tmp_path, dataset, malformed=None, shift_from=0, events=8, warmup=1100, window=60,
               mock=None, bootstrap=True):
    mock = mock or create_mock_app(csv=str(DATA), warmup=warmup, events=events, token=TOKEN, session="s-1",
                                   malformed=malformed or set(), shift_from=shift_from, window=window)
    tc = TestClient(mock)
    s = load_settings({"ROLL_NO": "21i-0708", "DATA_MODE": "replay", "DATASET_PATH": str(dataset),
                       "MARKET_API_URL": "http://testserver", "MARKET_API_TOKEN": TOKEN, "SESSION_ID": "s-1",
                       "EVIDENCE_PATH": str(tmp_path / "evidence"), "MODEL_DIR": str(tmp_path / "models")})
    agent = Agent(s, client=MarketClient("http://testserver", TOKEN, http=tc, sleep=lambda _: None),
                  sync_retrain=True)
    if bootstrap:
        agent.bootstrap()
    return agent, tc


def sess(**kw):
    base = {"session_id": "s-1", "event_id": "evt-0001", "as_of": "2017-06-01", "next_session": "2017-06-02",
            "phase": "OPEN", "deadline_utc": None}
    base.update(kw)
    return base
