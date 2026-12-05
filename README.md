# NVDA Market Intelligence — self-operating MLOps service

**Roll no:** 21i-0708 · **Repository:** https://github.com/Abdullah8168/nvda-21i-0708 ·
**Image:** `ghcr.io/abdullah8168/nvda-21i-0708`

> **Live on AWS:** control panel **http://13.61.137.67:8000/** · API docs http://13.61.137.67:8000/docs ·
> Grafana http://13.61.137.67:3000/d/nvda-ops (details and logins: [section 17](#17-cloud-deployment-aws)).
> Use **Connect to market API** in the control panel to point the deployment at your own market API.

Every trading day this service estimates the probability that NVIDIA (NVDA) closes **higher on the next trading
session** than today. In replay mode it runs completely on its own: it polls the instructor's market API, checks the
data, checks for drift, predicts (or explicitly abstains), submits exactly one decision per event, keeps
auditable evidence, and retrains / quality-gates / promotes a new model automatically when drift is detected.

It is a simulated research service, **not** investment advice and not a trading system.

---

## Contents
1. [Quick start](#1-quick-start)
2. [Configuration (.env)](#2-configuration-env)
3. [Architecture](#3-architecture)
4. [Data pipeline and DVC](#4-data-pipeline-and-dvc)
5. [Model, evaluation and MLflow](#5-model-evaluation-and-mlflow)
6. [Quality gate, promotion and fallback](#6-quality-gate-promotion-and-fallback)
7. [Drift detection and automatic retraining](#7-drift-detection-and-automatic-retraining)
8. [The agent (replay listener)](#8-the-agent-replay-listener)
9. [REST API (port 8000)](#9-rest-api-port-8000)
10. [Monitoring: Prometheus, Grafana, Alertmanager → Slack](#10-monitoring-prometheus-grafana-alertmanager--slack)
11. [Tests](#11-tests)
12. [CI/CD (GitHub Actions → GHCR)](#12-cicd-github-actions--ghcr)
13. [Evidence files](#13-evidence-files)
14. [Instructor verification checklist](#14-instructor-verification-checklist)
15. [Repository layout](#15-repository-layout)
16. [Limitations](#16-limitations)
17. [Cloud deployment (AWS)](#17-cloud-deployment-aws)

---

## 1. Quick start

Requirements: Docker with Compose v2 and Git. Nothing else needs to be installed on the host.

```bash
git clone https://github.com/Abdullah8168/nvda-21i-0708.git
cd nvda-21i-0708
cp .env.example .env          # then edit .env (see section 2)
docker compose up --build -d  # starts app, MLflow, Prometheus, Grafana, Alertmanager
docker compose ps             # all services should be "Up"; app becomes "healthy"
```

| Service | URL on the host | Notes |
|---|---|---|
| **Control panel (UI)** | **http://localhost:8000/** | one page for everything — see [section 9a](#9a-control-panel-ui) |
| App (REST API + agent) | http://localhost:8000 | `/health`, `/ready`, `/prediction/latest`, `/metrics`, `/agent/status`, interactive docs at `/docs` |
| Grafana | http://localhost:3000 | dashboard "NVDA Market Intelligence - Operations"; anonymous viewing on, admin/admin |
| Prometheus | http://localhost:9090 | targets, alert rules |
| Alertmanager | http://localhost:9093 | routes alerts to Slack |
| MLflow | http://localhost:5050 | experiment `nvda-direction` (host port 5050; inside Docker `mlflow:5000`) |

Common commands:

```bash
docker compose exec app make test     # full test suite inside the deployment
docker compose exec app make train    # train + quality-gate + promote/reject on the visible data
docker compose logs -f app            # follow the agent
docker compose down                   # stop (named volumes with evidence/models are kept)
```

Locally without Docker (Python 3.12):

```bash
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt   # Windows path; use .venv/bin on Linux/macOS
python scripts/restore_data.py        # or: dvc pull
make test PYTHON=.venv/Scripts/python
make train PYTHON=.venv/Scripts/python
```

### Switching between offline and replay
The mode is a **configuration-only** switch; the same `docker compose up --build -d` command is used in both.

* **Offline** (`DATA_MODE=offline`, default): uses only the bundled development CSV, never contacts the instructor
  API, needs no credentials. On start it loads the model and makes one offline forecast for the last CSV row.
* **Replay** (`DATA_MODE=replay`): requires `MARKET_API_URL`, `MARKET_API_TOKEN`, `SESSION_ID`. The listener starts
  automatically with the container and keeps polling; no manual commands are ever needed. If any of the three
  values is missing the app stops at start-up with a clear message
  (`replay mode requires: MARKET_API_URL, MARKET_API_TOKEN, SESSION_ID`).

> **Before a live replay:** if the stack was previously used for a mock demo, run `docker compose down -v` once so
> that models trained on synthetic mock data are not carried over. The app re-seeds itself from the bundled,
> versioned models in `models/`.

---

## 2. Configuration (.env)

`.env` is private and git-ignored. `.env.example` lists every key:

| Variable | Offline | Replay | Meaning |
|---|---|---|---|
| `ROLL_NO` | `21i-0708` | same | string; leading zeros preserved |
| `DATA_MODE` | `offline` | `replay` | mode switch |
| `DATASET_PATH` | `/data/nvda.csv` | same | development CSV inside the container (baked into the image) |
| `MARKET_API_URL` | empty | instructor base URL (without `/v1`) | |
| `MARKET_API_TOKEN` | empty | individual bearer token | never logged |
| `SESSION_ID` | empty | instructor session id | |
| `POLL_SECONDS` | `5` | `5` | fallback; the server's `poll_seconds` always wins |
| `BARS_LIMIT` | `750` | `750` | 1–1500 |
| `EVIDENCE_PATH` | `/evidence` | same | persistent volume for logs, receipts, snapshots, state |
| `SLACK_WEBHOOK_URL` | private | private | Slack incoming webhook used by Alertmanager |

Optional: `MLFLOW_HOST_PORT` (default 5050), `GRAFANA_ADMIN_PASSWORD`, `UI_ADMIN_USER` / `UI_ADMIN_PASSWORD` (enable the UI connect pop-up), `LOG_LEVEL`, and `MOCK_*` (mock demo only).

**Frozen policy.** Drift thresholds, quality-gate criteria and the model choice are constants in
[`src/nvda/policy.py`](src/nvda/policy.py). They are deliberately **not** read from the environment, so runtime
settings cannot change them during replay. The reasoning is in [DECISIONS.md](DECISIONS.md).

---

## 3. Architecture

```
                      instructor market API (replay only, HTTPS + bearer token)
                         ▲ GET /v1/session, /v1/bars      │ POST /v1/predictions, /v1/agent-events
                         │                                ▼
┌──────────────────────── app container (port 8000) ─────────────────────────┐
│  FastAPI  ── /health /ready /prediction/latest /agent/status /metrics       │
│     │                                                                       │
│  Agent thread (starts with the app)                                         │
│   fetch → verify event → validate → drift check → predict / abstain         │
│        → persist payload → submit (retry same payload) → persist receipt    │
│        → after submit: settle labels, retrain on drift (background thread)  │
│     │                │                         │                            │
│  /evidence volume  /models volume (registry)  MLflow client ──► mlflow:5000 │
└─────────────────────────────────────────────────────────────────────────────┘
        │ /metrics scraped every 10 s
   Prometheus ──► alert rules ──► Alertmanager ──► Slack #nvda-21i-0708-alerts
        └──► Grafana dashboard
```

Source modules (`src/nvda/`):

| Module | Responsibility |
|---|---|
| `config.py` | reads and validates environment settings |
| `data.py` | ingestion, validation rules, canonical SHA-256, snapshot merging |
| `features.py` | leakage-safe features and labels |
| `model.py` | models, walk-forward evaluation, quality gate, file-based model registry, MLflow logging |
| `policy.py` | frozen thresholds and model choice |
| `drift.py` | PSI + KS data drift, performance drift / bias on matured labels |
| `client.py` | authenticated HTTP client with deadline-bounded retries |
| `store.py` | durable state and JSON Lines evidence logs |
| `agent.py` | the decision-making agent and its tools |
| `api.py` | REST API; starts the agent on start-up |
| `metrics.py` | Prometheus metrics |
| `mock_server.py` | a local mock of the instructor API contract (development and tests only) |
| `train.py` | `make train` entry point |

---

## 4. Data pipeline and DVC

**Source.** `all_stocks_5yr.csv` (505 S&P 500 tickers, 619,040 rows; SHA-256
`6aea253cd19de60b568143991aaf1fa482456565c389205658d236e595e716cf`). Only rows with `Name == "NVDA"` are kept and the
`Name` column is dropped, giving exactly `date,open,high,low,close,volume`: **1,259 sessions, 2013-02-08 →
2018-02-07**. No splits occurred in this window, so prices are used as supplied (no second adjustment).

```bash
make data                                    # = python scripts/extract_nvda.py data/raw/all_stocks_5yr.csv → data/nvda.csv
```

The original multi-ticker file is committed at `data/raw/all_stocks_5yr.csv` (≈30 MB, stored byte-for-byte with
the SHA-256 above), so the extraction can be reproduced straight from a clone.

**Validation rules** (`data.validate_bars`, applied to the CSV and to every API snapshot):

| Rule | Invalid example |
|---|---|
| all six fields present | missing `volume` |
| `date` is a real ISO `YYYY-MM-DD` | `2025-02-30`, `06/03/2025` |
| prices are finite numbers (not booleans, not null/NaN) | `close: null` |
| prices are positive | `low: -1` |
| `low ≤ min(open, close)`, `high ≥ max(open, close)`, `low ≤ high` | `high` below `close` |
| `volume` is a non-negative integer (zero allowed) | `-5`, `10.5` |
| dates are unique | a duplicated date → **all** copies are dropped (we cannot know which is right) |

Invalid rows are **dropped and recorded, never repaired or imputed**. If the `as_of` bar of an event is invalid, the
agent abstains with `INVALID_DATA`. The latest API snapshot is authoritative for the dates it covers (corrections
replace earlier values), while every received snapshot is archived unchanged under `evidence/snapshots/`.

**DVC versions** (remote = `dvc_store/`, packaged in the repository, so no credentials are needed):

| Version | Git commit | Content | DVC md5 |
|---|---|---|---|
| v1 — initial training snapshot | `1d63ff1` | 1,007 sessions through 2017-02-07 | `41d3fbba2def36ad6d636518432a9d82` |
| v2 — changed snapshot | `0c5b628` | all 1,259 sessions through 2018-02-07 | `42b763422347afac23e5491c4f9b03a7` |

Retrieve data with `dvc pull` (uses the packaged remote) or, without DVC, `python scripts/restore_data.py`, which
copies the file out of `dvc_store/` and verifies its md5. The Docker build and CI use the latter.
To check out v1: `git checkout 1d63ff1 -- data/nvda.csv.dvc && dvc checkout`.

---

## 5. Model, evaluation and MLflow

**Prediction task.** At the close of session *t*: `P(close[t+1] > close[t])`. Label `1` = UP, `0` = DOWN, **ties
are DOWN**. `direction = UP` if `probability_up > 0.5`, otherwise DOWN.

**Features** (14, each computed only from rows ≤ *t*): log returns over 1/2/5/10 days, opening gap, 5- and 20-day
volatility and their ratio, daily range / close, close relative to its 10/20/50-day mean, 20-day volume z-score and
day-over-day volume change. The last visible row never has a label and is never used for fitting, so
`trained_through` (the last labelled date) is always **before** `as_of`.

**Evaluation.** Expanding-window walk-forward cross-validation, 5 folds, first 500 rows for training only, never
shuffled. Every model is compared with the instructor's scoring baseline (UP-fraction of the previous 60 labels,
clipped to [0.05, 0.95]). Main metric: **Brier score**; also log loss, accuracy, balanced accuracy, coverage.
`make compare` reproduces the table (`evidence/model_selection.json`, 709 test days from 2015-04-16):

| Model | Brier | Baseline Brier | Skill vs baseline | Accuracy |
|---|---:|---:|---:|---:|
| **Logistic regression, C = 0.01 (chosen)** | **0.2480** | 0.2509 | **+1.2 %** | 54.6 % |
| Logistic regression, C = 0.05 | 0.2508 | 0.2509 | ≈ 0 | 54.2 % |
| Logistic regression, C = 1.0 | 0.2546 | 0.2509 | −1.5 % | 54.0 % |
| Gradient boosting (depth 2) | 0.2541 | 0.2509 | −1.2 % | 53.6 % |
| Gradient boosting (depth 3, 300 trees) | 0.2706 | 0.2509 | −7.8 % | 52.5 % |

Next-day direction is close to a coin flip; the strongly regularised logistic regression is the only candidate that
beats the baseline, and it stays well calibrated. Flexible models over-fit and lose on Brier.

**MLflow.** Every training run logs parameters (model, hyper-parameters, features, `trained_through`, data SHA-256,
DVC/data version, trigger), metrics (holdout candidate/baseline/incumbent and walk-forward), tags (gate result,
decision, model SHA-256) and the model artifact. Runs so far:

| Version | Trigger | Data | Holdout Brier (cand / baseline / incumbent) | Decision |
|---|---|---|---|---|
| `nvda-v1` | initial training | DVC v1 | 0.2496 / 0.2557 / – | PROMOTED |
| `nvda-v2` | changed snapshot | DVC v2 | 0.2426 / 0.2483 / 0.2430 | PROMOTED (serving) |

Exports: `evidence/mlflow_runs.json` (local runs) and `evidence/replay_demo/mlflow_runs_docker.json` (runs logged to
the Compose MLflow server, including drift-triggered retrains). The model manifest is `evidence/model_manifest.json`.

**Model registry.** `models/<version>/model.joblib` + `meta.json`, and `models/registry.json` with the serving
version and the full promotion history. Each model's SHA-256 is checked on every load. The bundled registry seeds
the `/models` volume on first start, so the container is ready immediately.

---

## 6. Quality gate, promotion and fallback

Every candidate (initial, manual `make train`, or drift-triggered) goes through the same frozen gate
(`policy.py`, `model.evaluate_gate`), evaluated on the **most recent 120 labelled sessions**, which the candidate is
not fitted on:

1. all holdout probabilities are finite and within [0, 1];
2. candidate Brier ≤ baseline Brier + 0.005;
3. candidate Brier ≤ incumbent Brier + 0.005 (on the same holdout);
4. at least 250 + 120 labelled rows are available, otherwise the attempt is **BLOCKED** (recorded, retried later).

* **Pass** → the candidate is re-fitted on all labelled rows, registered and **becomes the serving model
  immediately** (the agent reloads it and verifies the serving version).
* **Fail** → the candidate is registered with decision `REJECTED`; the incumbent keeps serving.
* Every decision is appended to `registry.json["history"]` and logged as `QUALITY_CHECK` + `PROMOTE`/`REJECT`.
* **Rollback:** `model.rollback(registry, "<version>", reason)` re-points serving to any earlier version.
* **Leakage-safe fallback:** if the serving model was trained on dates after an event's `as_of`, the agent uses the
  newest previously promoted model trained before `as_of`; if none exists it abstains with `MODEL_UNAVAILABLE`.

Both paths are demonstrated by tests (`tests/test_lifecycle.py`): a passing candidate is promoted; a forced
rejection and an over-fitted gradient-boosting model that loses to the baseline are both rejected while the
incumbent keeps serving.

---

## 7. Drift detection and automatic retraining

Computed on every processed event (`drift.py`), logged as `DRIFT_CHECK` and sent to the central evidence endpoint:

* **Data drift:** PSI (10 quantile bins) **and** two-sample KS test for daily log return, 20-day volatility and
  volume z-score. Current window = last 40 visible sessions (minimum 30); reference = the serving model's last 250
  training sessions before that window. A feature breaches when **PSI > 0.25 and KS p < 0.01**; drift is raised
  when **≥ 2 of 3** features breach.
* **Performance drift / bias:** on matured predictions only (labels are settled when the next bar arrives),
  rolling window 20, minimum 10: rolling Brier > baseline Brier + 0.05, or |mean(p) − UP rate| > 0.25.
* **Malformed data is a validation issue, not drift:** invalid rows are removed before drift statistics are
  computed and lead to `INVALID_DATA`, never to a drift alert.

**Response.** A new actionable alert (drift appears, or persists 5+ events after the last retrain) triggers
`RETRAIN_REQUESTED → TRAIN → QUALITY_CHECK → PROMOTE / REJECT`, using only data visible at that event. Retraining
runs in a background thread **after** the submission, so it never delays an on-time prediction. If labelled data is
insufficient the attempt is recorded as `BLOCKED_INSUFFICIENT_DATA` and resumed automatically on later events.
Drift alone never causes an abstention; the service keeps predicting with the incumbent until a candidate passes.

---

## 8. The agent (replay listener)

The agent is a decision policy with real tool calls: `fetch`, `validate`, `drift_check`, `predict`, `submit`,
`retrain` and evidence delivery. Behaviour per server phase:

| Phase | What the agent does |
|---|---|
| `WAITING` | warm-up `GET /v1/bars`, merges valid history, loads the model; no prediction |
| `OPEN`, new event | fetch bars → verify `session_id`, `event_id`, `as_of` match the session (mismatch → discard and re-poll) → archive raw snapshot → validate → settle matured labels → drift check → predict or abstain → **persist payload** → POST `/v1/predictions` → persist receipt → retrain if needed |
| `OPEN`, already accepted | nothing (exactly one decision per event) |
| `OPEN`, persisted but not accepted (e.g. after a crash) | resend the **identical** persisted payload |
| `CLOSED` | no new submission; one identical retry may recover a lost receipt |
| `FINISHED` | fetch the final bar, settle labels, write a session summary, keep delivering evidence until the evidence cutoff |

**Submission rules** (`client.py`): bearer token on every request; the same payload is retried on timeouts, 429
(respecting `Retry-After`), 500/502/503/504 until the event deadline; 401/403/409/413/422 are logged and not
retried blindly. A prediction is only counted as accepted when a receipt is returned.

**Abstentions** use the same envelope with `status: ABSTAINED`, `direction: null`, `probability_up: null` and a
reason: `INVALID_DATA` (as_of bar invalid or bars beyond as_of), `INSUFFICIENT_DATA` (< 60 valid sessions or
incomplete features), `MODEL_UNAVAILABLE` (no leakage-safe model). Ordinary uncertainty never causes an abstention.

**Hashes.** `model_sha256` = SHA-256 of the served `model.joblib`; `data_sha256` = SHA-256 of the received bars,
canonicalised exactly as the contract specifies
(`json.dumps(bars, sort_keys=True, separators=(',',':'), ensure_ascii=False, allow_nan=False)` after a stable sort by
date; `null` only when that fails).

**Persistence.** `evidence/state/agent_state.json` (events, payloads, receipts, evidence outbox, matured
predictions) and `evidence/state/history.csv` (valid observed history) live on the named volume, so a restart never
changes an accepted decision and the listener resumes by itself.

**Agent states** (`/agent/status.state`): `STARTING`, `OFFLINE`, `WAITING`, `PROCESSING`, `SUBMITTED`, `CLOSED`,
`FINISHED`, `ERROR`. **Actions** (`last_action` and `agent_events.jsonl`): `FETCH`, `VALIDATE`, `DRIFT_CHECK`,
`RETRAIN_REQUESTED`, `TRAIN`, `QUALITY_CHECK`, `PROMOTE`, `REJECT`, `PREDICT`, `SUBMIT`, `ABSTAIN`, `ERROR`.

### Running a full replay locally against the mock
`mock_server.py` implements the documented contract (session phases, bars, idempotent predictions with 200/409,
agent-events, deadlines) and can inject a malformed bar and a synthetic volatility/volume regime shift. It is never
used against the real service.

```bash
docker compose down            # free the ports used by the main stack
DATA_MODE=replay MARKET_API_URL=http://mock:8001 MARKET_API_TOKEN=dev-token SESSION_ID=mock-01 \
MOCK_EVENTS=12 MOCK_AUTO_SECONDS=8 MOCK_WINDOW=6 MOCK_MALFORMED=2 MOCK_SHIFT_FROM=3 \
  docker compose -p nvda-demo --profile mock up --build -d
# watch: http://localhost:8000/agent/status, Grafana, Slack; when finished:
docker compose -p nvda-demo --profile mock down -v
```

`-p nvda-demo` keeps the demo's volumes separate from the real ones. Without Docker: `make smoke`.

---

## 9. REST API (port 8000)

| Endpoint | Response |
|---|---|
| `GET /health` | `200 {"status":"ok","roll_no":"21i-0708"}` while the process is alive |
| `GET /ready` | `200 {"ready":true,"model_version":"nvda-v2"}` when a model is loaded, otherwise `503` |
| `GET /prediction/latest` | last attempted prediction envelope, `404` before the first attempt; never contains secrets |
| `GET /metrics` | Prometheus text format |
| `GET /agent/status` | `{roll_no,last_event_id,state,last_action,model_version,drift_detected,last_receipt_id}` plus `mode`, `pending_evidence`, `retrain_running`, `pending_retrain` |

Prometheus metrics: required `nvda_predictions_total{status}`, `nvda_data_validation_failures_total`,
`nvda_drift_detected`, `nvda_model_retrains_total{outcome}`, `nvda_prediction_latency_seconds` (histogram, event
processing only), `nvda_submission_failures_total`; additional `nvda_drift_psi{feature}`,
`nvda_rolling_brier{who}`, `nvda_matured_predictions`, `nvda_model_info{version}`, `nvda_last_probability_up`,
`nvda_events_processed_total`, `nvda_evidence_failures_total`, `nvda_abstentions_total{reason}`,
`nvda_retrain_blocked_total`. All are exposed from start-up, before the first event.

### 9a. Control panel (UI)

Open **http://localhost:8000/** (also `/ui`). The page is served by the app itself, so nothing extra has to run; it
refreshes every 5 seconds and only reads data (it never shows the token or the Slack webhook).

| Tab | What it shows |
|---|---|
| **Overview** | mode / health / readiness badges; agent state and last action; serving model and its training cutoff; drift flag with PSI per feature; last event and receipt; accepted predictions vs abstentions; validation and submission failures; retrains by outcome; average event latency; the latest prediction (direction, probability bar, reason, model, hashes); the 10 most recent decisions |
| **Agent activity** | the full agent trace (fetch, validate, drift check, predict, submit, retrain, quality check, promote/reject) with key details and an action filter, and every submission attempt with HTTP status and receipt |
| **Models** | every registered model (decision, trigger, training cutoff, rows, holdout Brier candidate/baseline/incumbent, MLflow run, SHA-256) and the promotion history with each gate check |
| **Monitoring & tools** | the Grafana operations dashboard embedded, plus one-click links to API docs, Grafana, MLflow, Prometheus, Alertmanager, Slack, raw metrics and agent status |

Direct links to a tab: `http://localhost:8000/#activity`, `#models`, `#monitoring`. The page uses three read-only
helper endpoints: `/ui/api/events`, `/ui/api/predictions` and `/ui/api/registry`.

#### Connect to market API (pop-up)

The **Connect to market API** button in the header opens a pop-up that points the running deployment (local or
cloud) at any market API, for example the instructor's replay server on his own machine, without editing files or
restarting containers.

1. Enter the **market API URL** (e.g. `http://<his-public-ip>:8001`; a trailing `/v1` is removed), the **session ID**,
   the **bearer token**, optionally the **roll number**, and the **admin login** (`UI_ADMIN_USER` / `UI_ADMIN_PASSWORD`).
2. Before switching, the app checks the server: it must be reachable, accept the token and report the same session
   (`GET /v1/session`). Any failure is shown in the pop-up and nothing changes.
3. On success the agent is swapped for a replay agent at once: it polls that server, validates bars, checks drift,
   predicts, submits, and retrains in the background. Everything appears live in the other tabs, Grafana and Slack.
4. The connection is saved on the server volume (`evidence/state/connection.json`, never committed and never returned
   by any endpoint), so it survives restarts. **Disconnect** deletes it and goes back to offline mode.

Endpoints: `GET /ui/api/connection` (mode, URL, session; never the token), `POST /ui/api/connect` and
`POST /ui/api/disconnect` (both require the admin login; the pop-up is disabled when these variables are not set).
The market API has to be reachable from the deployment: from AWS that means a public IP with the port open, or a
tunnel such as `ngrok http 8001` or `cloudflared tunnel --url http://localhost:8001`.

---

## 10. Monitoring: Prometheus, Grafana, Alertmanager → Slack

* **Prometheus** scrapes `app:8000/metrics` every 10 s (`monitoring/prometheus/prometheus.yml`).
* **Alert rules** (`monitoring/prometheus/alerts.yml`): `NVDADriftDetected`, `NVDADataValidationFailure`,
  `NVDASubmissionFailures`, `NVDAModelRetrainRejectedOrFailed`, `NVDAAppDown`.
* **Grafana** is provisioned automatically (`monitoring/grafana/`): a 17-panel dashboard with submissions,
  abstentions, data-validation failures, drift flag, PSI per feature, rolling Brier model vs baseline, latency
  p50/p95, retrains by outcome, serving model and app health. Regenerate with `python scripts/build_dashboard.py`.
* **Alertmanager** sends every alert to Slack (`monitoring/alertmanager/alertmanager.yml`).

**How the Slack webhook is kept secret.** The URL exists only in the private `.env`. At start-up the Alertmanager
container writes it to `/tmp/slack_webhook` inside the container and reads it through `api_url_file`; no committed
file contains it. To send alerts to a different Slack channel (for example the instructor's own), put that webhook
in `SLACK_WEBHOOK_URL` and run `docker compose up -d alertmanager`; no code change is needed.

**Verify delivery:** `python scripts/fire_test_alert.py http://localhost:9093` sends a test alert; real alerts fire
from the rules above. Delivered alerts appear in the Slack channel `#nvda-21i-0708-alerts`
(workspace `MLOPS_ACTIVITY`). Redacted proof: `evidence/slack/alert_delivery.json` (Alertmanager counters: 2 sent,
0 failed; the real `NVDADriftDetected` alert from the replay demo) and `evidence/slack/slack_alert_screenshot.png`.

---

## 11. Tests

`make test` (or `docker compose exec app make test`) runs 55 pytest tests, about 15–30 s:

| File | Covers |
|---|---|
| `test_data_quality.py` | every validation rule, duplicate handling, canonical hash vs the contract reference, snapshot authority |
| `test_leakage.py` | features unchanged when future rows change, label definition and ties, last row unlabelled, `trained_through < as_of`, holdout after training rows |
| `test_contract.py` | payload keys/types/hashes, direction boundary (0.5 → DOWN), abstention envelopes, INVALID_DATA and MODEL_UNAVAILABLE, fallback model, offline/replay configuration, no secrets in logs |
| `test_duplicates_idempotence.py` | repeated polls, crash/restart resends the identical payload, 200 identical retry vs 409 conflict, transient retries with the same body, event mismatch discarded, closed events, no blind retry on 401 |
| `test_lifecycle.py` | promotion, forced rejection, baseline-losing candidate rejected, blocked training and automatic resume, rollback, tamper detection, PSI behaviour, drift → retrain → gate → promote in the agent |
| `test_api.py` | all five endpoints before/after the first event, `/ready` 503 without a model, control-panel UI and its data endpoints (no secrets) |

---

## 12. CI/CD (GitHub Actions → GHCR)

`.github/workflows/ci.yml` runs on every push, pull request and `v*` tag:

1. **test** — Python 3.12, install `requirements-app.txt`, restore DVC data, run pytest, upload JUnit results.
2. **image** — builds the Docker image after tests pass; on `main` and on `v*` tags it **pushes** to
   `ghcr.io/abdullah8168/nvda-21i-0708` with tags `sha-<full>`, `sha-<short>`, `main`, `latest` and the release
   version. Authentication uses the built-in `GITHUB_TOKEN`; there are no registry secrets in the repository.

The published image is public: `docker pull ghcr.io/abdullah8168/nvda-21i-0708:latest`.

---

## 13. Evidence files

| Path | Content |
|---|---|
| `evidence/model_manifest.json` | serving model path, version, SHA-256, `trained_through`, data SHA-256, DVC version, MLflow run id, validation metrics, promotion history |
| `evidence/model_selection.json` | walk-forward comparison of all candidate models |
| `evidence/mlflow_runs.json` | exported MLflow runs (initial v1, changed-snapshot v2) |
| `evidence/replay_demo/` | full replay against the mock in Docker: `predictions.jsonl`, `agent_events.jsonl`, `agent_receipts.jsonl`, `registry.json`, the archived malformed snapshot, and MLflow runs from the Compose server |
| `evidence/slack/` | redacted Alertmanager → Slack delivery proof and screenshot |

Replay demo summary (12 events, malformed bar at event 2, regime shift from event 3): 12/12 events accepted
(11 `PREDICTED`, 1 `ABSTAINED: INVALID_DATA`), 0 submission failures, 46/46 evidence records accepted; drift
detected at event 7 (max PSI 3.97) → retrain → gate passed (candidate 0.2493 vs baseline 0.2569) → `nvda-v4`
promoted and verified serving; drift persisted → second retrain at event 12 → `nvda-v5` promoted.

At runtime the live evidence (`predictions.jsonl`, `agent_events.jsonl`, `agent_receipts.jsonl`, `snapshots/`,
`state/`) is written to the `evidence` named volume; copy it out with `docker compose cp app:/evidence ./evidence-live`.

---

## 14. Instructor verification checklist

```bash
cp .env.example .env && edit .env                      # ROLL_NO, DATA_MODE, credentials, SLACK_WEBHOOK_URL
docker compose up --build -d && docker compose ps       # all Up, app healthy
curl localhost:8000/health ; curl localhost:8000/ready ; curl localhost:8000/agent/status
curl localhost:8000/prediction/latest ; curl -s localhost:8000/metrics | grep ^nvda_
docker compose exec app make test                       # 55 passed
docker compose exec app make train                      # MLflow run + gate decision
python scripts/fire_test_alert.py                       # Slack test alert
docker compose restart app && curl localhost:8000/ready # same model after restart (persistence)
```

Then open Grafana (http://localhost:3000), MLflow (http://localhost:5050) and the `evidence/` folder. A full
autonomous replay with malformed data and drift can be watched with the mock (section 8).

---

## 15. Repository layout

```
README.md  PLAN.md  DECISIONS.md  challenge.md  submission.json  prompts.jsonl
compose.yaml  Dockerfile  .dockerignore  .env.example  Makefile  pytest.ini
requirements.txt  requirements-app.txt
.github/workflows/ci.yml
.dvc/  data/nvda.csv.dvc  dvc_store/          DVC metadata and packaged remote
src/nvda/                                     application code
tests/                                        pytest suite
scripts/                                      extract, restore, compare, export, smoke replay, dashboard, test alert
models/                                       versioned bundled models + registry
monitoring/                                   Prometheus, Alertmanager, Grafana configuration
evidence/                                     manifests, MLflow exports, replay demo, Slack proof
```

---

## 16. Limitations

* **Uncertain signal.** Daily direction is close to random; the model's measured edge over the baseline is small
  (about 1 % Brier skill out of sample). Probabilities are estimates, not guarantees, and there is **no guarantee of
  returns**. This is not investment advice.
* **Data availability.** The model only knows prices and volume up to February 2018; events, news and fundamentals
  are not used. During replay it depends entirely on the instructor's snapshots; it never uses external data.
* **Drift.** Statistical tests need at least 30 recent sessions and performance drift needs at least 10 matured
  labels, so very early or very short regime changes may go undetected. A retrained model is only as good as the
  data visible at that moment.
* **Malformed data.** Invalid rows are dropped, not repaired; if the newest bar is invalid the service abstains.
  A dropped older row means some features span a two-day gap until the next corrected snapshot.
* **Operational.** A single app instance; state is on local Docker volumes. MLflow uses SQLite. If MLflow is down,
  training still completes and the run id is recorded as `null`.

---

## 17. Cloud deployment (AWS)

The service is also deployed on AWS so it can be reached at any time, 24/7:

| What | Public URL | Access |
|---|---|---|
| **Control panel** | **http://13.61.137.67:8000/** | open (read-only) |
| REST API / interactive docs | http://13.61.137.67:8000/docs | open |
| Grafana dashboard | http://13.61.137.67:3000/d/nvda-ops | open as viewer; admin password provided privately |
| MLflow | http://13.61.137.67:5050 | username + password (provided privately) |
| Prometheus | http://13.61.137.67:9090 | username + password (provided privately) |
| Alertmanager | http://13.61.137.67:9093 | username + password (provided privately) |

**Infrastructure**

| Item | Value |
|---|---|
| Region | `eu-north-1` (Stockholm) |
| Server | EC2 `m7i-flex.large` (2 vCPU, 8 GB RAM) + 2 GB swap, Ubuntu 24.04, 30 GB gp3 disk |
| Address | Elastic IP `13.61.137.67` (stays the same across reboots) |
| Firewall | security group `nvda-21i-0708-sg`: ports 8000, 3000, 5050, 9090, 9093 open; SSH (22) only from the owner's IP addresses |
| Software | Docker Engine + Compose; the same stack as locally, started with `docker compose -f compose.yaml -f compose.cloud.yaml up --build -d` in `/opt/nvda` |
| Restart behaviour | Docker starts on boot and every service has `restart: unless-stopped`, so the stack comes back by itself after a reboot |

**How it was deployed (reproducible)**

1. Create a key pair and the security group above; launch the instance with
   [`deploy/server_bootstrap.sh`](deploy/server_bootstrap.sh) as user-data. That script adds swap, installs Docker and
   clones this repository to `/opt/nvda`.
2. Copy the private `.env` to `/opt/nvda/.env` over SSH (`chmod 600`). On top of the normal keys it holds
   `GRAFANA_ADMIN_PASSWORD`, `BASIC_AUTH_USER` and `BASIC_AUTH_HASH` (a bcrypt hash made with
   `caddy hash-password`). It never goes into Git.
3. Start the stack with the cloud overlay [`compose.cloud.yaml`](compose.cloud.yaml). The overlay removes the direct
   ports of MLflow, Prometheus and Alertmanager and puts them behind a small Caddy gateway
   ([`deploy/Caddyfile`](deploy/Caddyfile)) that asks for a username and password on the same port numbers.

**Verified on the server:** all services up, `/ready` 200, control panel and docs 200, Grafana dashboard visible to
anonymous viewers, protected tools return 401 without credentials and 200 with them, Prometheus scraping
`nvda-app` (up), `make test` → 55 passed, `make train` → MLflow run logged and gate decision recorded, Slack test alert
delivered (Alertmanager: 1 sent, 0 failed).

**Operations**

```bash
ssh -i ~/.ssh/nvda-21i-0708-key.pem ubuntu@13.61.137.67
cd /opt/nvda && C="docker compose -f compose.yaml -f compose.cloud.yaml"
$C ps                                  # status
$C logs -f app                         # agent log
git pull && $C up --build -d           # update to the latest commit
```

**Switching the cloud server to the live replay:** edit `/opt/nvda/.env` (`DATA_MODE=replay`, `MARKET_API_URL`,
`MARKET_API_TOKEN`, `SESSION_ID`), then run `$C up -d`. The agent starts polling right away.

**Shutting it down after the evaluation period** removes all billable resources:

```bash
aws ec2 terminate-instances --instance-ids <instance-id>          # also deletes the disk
aws ec2 release-address --allocation-id <eip-allocation-id>       # frees the Elastic IP
aws ec2 delete-security-group --group-id sg-0beffc63ea3e42b92
aws ec2 delete-key-pair --key-name nvda-21i-0708-key
```
