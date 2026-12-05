# PLAN — NVDA Market Intelligence (roll 21i-0708)

Initial plan, committed first. Changes are appended in the **Evolution** section at the bottom; Git history shows
how the plan was followed.

## Goal
A self-operating service that, for every OPEN replay event, fetches the visible NVDA daily bars, validates them,
checks drift, predicts `probability_up` for the next session (or abstains with a reason), submits exactly once to
the instructor API, records evidence, and retrains + gates + promotes automatically on drift. Offline mode uses
the local CSV only and never contacts the central API.

## Time budget (≈ 135 min total)
| # | Step | Minutes | Commit |
|---|------|--------:|--------|
| 1 | Plan, repo scaffolding (`.gitignore`, `.env.example`, prompt log) | 10 | plan |
| 2 | Data: extract NVDA from `all_stocks_5yr.csv`, normalize, validate, DVC v1 + v2 snapshots | 15 | data |
| 3 | ML: leakage-safe features + labels, walk-forward evaluation vs baseline, MLflow runs, model registry + manifest, quality gate | 20 | model |
| 4 | Agent: mock instructor API, replay poller, idempotent submission, receipts, drift, auto-retrain, evidence logs | 30 | agent |
| 5 | REST API (`/health /ready /prediction/latest /metrics /agent/status`) + Prometheus metrics | 10 | api |
| 6 | Tests (data quality, leakage, contract, duplicates, promotion/fallback) + `Makefile` | 15 | tests |
| 7 | Dockerfile, `compose.yaml`, Prometheus, Grafana dashboard, Alertmanager → Slack | 20 | deploy |
| 8 | GitHub Actions: test + build on push, publish versioned image to GHCR on main | 10 | ci |
| 9 | README, DECISIONS, challenge.md, submission.json, evidence export | 5 | docs |

Out of scope (time): Kubernetes bonus, customer UI.

## Dataset
`all_stocks_5yr.csv` (505 S&P 500 tickers). Filter `Name == "NVDA"` → 1,259 sessions, 2013‑02‑08 → 2018‑02‑07,
columns `date,open,high,low,close,volume`. No splits in this window, so no re-adjustment. Clean history: no nulls,
duplicates or OHLC violations; malformed-data handling is tested with hand-made fixtures.

DVC snapshots: **v1** = sessions through 2017‑02‑07 (initial training snapshot), **v2** = full file (changed
snapshot). Remote = a directory packaged in the repo so `dvc pull` works for the instructor without credentials.

## ML design
* Label: `y_t = 1 if close_{t+1} > close_t else 0` (ties DOWN). Last visible row has no label and is never trained on.
* Features use only data through t: log returns (1, 2, 5, 10 day), rolling volatility (5, 20), range/close,
  close vs 10/20/50‑day mean, log-volume z-score (20), day-over-day volume change.
* Models compared with expanding-window walk-forward CV (no shuffling): historical base-rate baseline (the
  instructor's scoring baseline), regularised logistic regression, gradient boosting. Metric priority: **Brier**,
  then log loss, accuracy, balanced accuracy, coverage.
* Daily direction is close to a coin flip, so a well-calibrated, strongly regularised model that does not lose to
  the baseline on Brier is preferred over an accurate-looking but overconfident one.

## Lifecycle / quality gate (frozen in code)
Candidate is promoted only if, on the most recent chronological holdout: probabilities finite and in [0,1];
enough labelled rows; candidate Brier ≤ baseline Brier + small tolerance; candidate Brier ≤ incumbent Brier +
small tolerance. Otherwise REJECT and keep serving the incumbent. Every run logged to MLflow with data hash,
params, metrics, artifact; `models/registry.json` records the serving model and the full promotion history.

## Drift / bias (frozen in code)
* Data drift: PSI of daily return, 20‑day volatility and log volume, reference = training window, current = last
  N sessions; KS test as a second statistic.
* Performance drift: rolling Brier of matured predictions vs the baseline, with a minimum sample size.
* Malformed data → validation failure / abstention, never counted as drift.
* New actionable drift alert → RETRAIN_REQUESTED → TRAIN → QUALITY_CHECK → PROMOTE/REJECT; if not enough safe
  labelled data, record a blocked attempt and retry automatically later.

## Agent
One process: FastAPI app plus a background listener thread. Tool functions: fetch, validate, drift_check,
predict, submit, retrain. States: IDLE, WAITING, PROCESSING, SUBMITTED, CLOSED, FINISHED, ERROR. Durable state
(pending payloads, receipts, processed events) in a JSON store under `EVIDENCE_PATH`, so a restart never changes
an accepted decision. Logs: `predictions.jsonl`, `agent_events.jsonl`, `agent_receipts.jsonl`, raw snapshots.

## Deployment / monitoring
Compose services: `app` (API + agent), `mlflow`, `prometheus`, `grafana`, `alertmanager`. Named volumes for
evidence, models and mlruns. The Slack webhook lives only in the git-ignored `.env`; Alertmanager reads it from a
file generated at container start (`api_url_file`), so no webhook is ever committed. The instructor joins the Slack
channel and gets the URL privately; redacted delivery proof goes in `evidence/slack/`.

## Risks
| Risk | Mitigation |
|---|---|
| Not enough time | Strict time budget above; Kubernetes dropped |
| Leakage via rolling features/labels | Features computed on past rows only; leakage tests |
| Malformed replay data | Strict validation, keep the last valid history, abstain with INVALID_DATA |
| Duplicate/conflicting submission | Persist payload before POST; same payload on retry; processed-event store |
| Network failures / 429 / 503 | Bounded retries within the deadline, honour Retry-After |
| Secret leakage | `.env` git-ignored; tokens never logged; webhook via file |

## Evolution
* (to be appended as the work progresses)
