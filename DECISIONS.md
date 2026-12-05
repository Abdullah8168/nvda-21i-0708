# DECISIONS — alternatives, risks, debugging and policy rationale

Every threshold mentioned here is a constant in `src/nvda/policy.py` and is frozen with the submission.

## 1. Model family and features

| Option | Decision | Why |
|---|---|---|
| Logistic regression, strong L2 (C = 0.01) | **chosen** | Only candidate with positive out-of-sample Brier skill vs the instructor baseline (0.2480 vs 0.2509 over 709 walk-forward test days). Calibrated, fast (CPU, < 1 s to train), deterministic, easy to explain. |
| Logistic regression, weaker regularisation (C = 0.05 / 1.0) | rejected | ≈ 0 and −1.5 % skill: more variance, worse calibration. |
| Histogram gradient boosting | rejected | −1.2 % and −7.8 % skill: over-fits a near-random target. Kept in the code as a comparison and as the deliberately failing candidate in the rejection test. |
| Deep / sequence models | not tried | No evidence they help for a 1,259-row daily series; GPU-free requirement; harder to calibrate and audit. |

**Metric priority:** Brier score first, because live skill is scored as Brier relative to the baseline; log loss
second; accuracy and balanced accuracy are reported but not optimised (a model that always says UP already reaches
~54 % accuracy).

**Features:** only price/volume transformations computable at the close of *t*: returns (1, 2, 5, 10), gap,
volatility (5, 20, ratio), range, distance to 10/20/50-day means, volume z-score and change. They are scale-free
(log returns, ratios, z-scores), so they remain meaningful when the price level moves far outside the training
range, which is expected after February 2018.

## 2. Evaluation design and leakage control

* Labels use `close[t+1]`; the last visible row has no label and is excluded from training; ties are DOWN.
* Features use backward-looking `diff`/`rolling` only. A test changes all future rows and asserts that past
  features are identical.
* Model selection: expanding walk-forward (5 folds, first 500 rows for training only). Shuffled K-fold was rejected
  because it leaks future regimes into training.
* Quality gate: the most recent 120 labelled rows are held out from the candidate's fit; training rows are strictly
  earlier (tested).
* `trained_through` = last labelled date ≤ `as_of − 1 session`. If the serving model was trained past an event's
  `as_of` (possible only when replaying dates earlier than the model), the agent falls back to an earlier promoted
  model or abstains with `MODEL_UNAVAILABLE`.

## 3. Quality gate (promotion criteria)

| Criterion | Value | Rationale |
|---|---|---|
| Holdout | last 120 labelled sessions (~6 months) | recent enough to reflect the current regime; large enough for a stable Brier estimate |
| Valid probabilities | finite, within [0, 1] | contract requirement |
| vs baseline | candidate Brier ≤ baseline + 0.005 | a model must not be meaningfully worse than the scoring baseline; 0.005 ≈ 2 % of a typical Brier of 0.25, below the noise level of a 120-row holdout |
| vs incumbent | candidate Brier ≤ incumbent + 0.005 | prevents promoting a clearly worse model; the incumbent may have seen part of the holdout, which only makes the gate stricter |
| Minimum data | 250 training + 120 holdout labelled rows | below this the estimates are too noisy; the attempt is recorded as BLOCKED and retried automatically |

Pass → automatic promotion and reload; fail → REJECTED and the incumbent keeps serving; every decision is in
`models/registry.json` history, MLflow tags and `agent_events.jsonl`.

## 4. Drift and bias policy

* **Statistics:** PSI and the two-sample KS test on daily return, 20-day volatility and volume z-score. PSI is
  interpretable and robust to sample-size effects; KS adds a significance check so a large PSI on a tiny sample
  does not fire alone.
* **Thresholds:** PSI > 0.25 is the conventional "significant shift" level; KS p < 0.01 is strict to limit false
  alarms when testing three features on every event; ≥ 2 of 3 features must breach both, so a single noisy feature
  cannot trigger retraining.
* **Windows:** current = last 40 sessions (minimum 30 for a meaningful distribution), reference = serving model's
  last 250 training sessions (≈ 1 year) outside the current window.
* **Performance/bias:** on matured labels only, window 20, minimum 10; drift if rolling Brier exceeds the baseline
  by 0.05 or the mean predicted probability differs from the realised UP rate by more than 0.25.
* **Malformed data ≠ drift:** invalid rows are removed before computing statistics and produce `INVALID_DATA`.
* **Response:** new alert (or still active 5+ events after the last retrain) → retrain → gate → promote/reject.
  The 5-event cooldown stops a persistent shift from retraining on every single event while still re-adapting
  as more post-shift data arrives.
* **Abstention policy:** drift never causes abstention by itself (`DRIFT_UNSAFE` is reserved); abstaining scores the
  worst possible Brier, whereas the incumbent remains a reasonable forecaster until a better candidate passes.

## 5. Service architecture

| Option | Decision | Why |
|---|---|---|
| One process: FastAPI + agent thread | **chosen** | One container to configure; the API reads the agent's live state directly; the listener starts with the app |
| Separate worker + API containers | rejected | needs shared state or a queue; more failure modes for little gain |
| Airflow / scheduler | rejected | events are released manually by the instructor, so polling is the correct trigger; Airflow is not required |
| SQLite or Redis for state | rejected | JSON files written atomically (`os.replace`) on a named volume are enough for one writer and easy to audit |
| Retraining inline | rejected | could delay a submission past the deadline; retraining runs in a background thread after the POST |

## 6. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Duplicate or conflicting submissions | payload persisted before POST; identical payload on every retry; processed-event store survives restarts; tests for 200/409 |
| Deadline missed during network trouble | bounded retries with backoff and `Retry-After`, stop before the deadline; retraining never blocks the loop |
| Malformed or corrected snapshots | strict validation, never impute, latest snapshot authoritative, raw snapshot archived |
| Event changes between `/session` and `/bars` | identity check on session_id/event_id/as_of; mismatch discarded and re-polled |
| Secret leakage | `.env` git-ignored; token only in headers, never logged (tested); Slack webhook read from a container-local file; CI uses `GITHUB_TOKEN` |
| Mock-trained models leaking into a live replay | mock demo uses a separate Compose project (`-p nvda-demo`); README tells to run `docker compose down -v` before a live replay |
| MLflow unavailable | logging wrapped in try/except with short timeouts; training and serving continue, run id `null` |
| Port conflicts on the host | MLflow host port configurable (`MLFLOW_HOST_PORT`, default 5050) |

## 7. Debugging log (problems found during development and how they were verified)

1. **Package installation failed** with DNS errors on an unstable network → retried with `--retries 10 --timeout 60`;
   verified with `pip list`, `dvc --version`, `mlflow --version`.
2. **Git push could not find credentials** for the repository owner → configured a repository-local credential
   helper; verified by a successful `git push` and the commit author shown on GitHub.
3. **CRLF line endings** on Windows would break shell scripts inside Linux containers → `.gitattributes` with
   `eol=lf` and a renormalising commit.
4. **Copying files out of the DVC cache produced read-only files** (`PermissionError` when cleaning up) because
   `shutil.copy` copies permissions → switched to `shutil.copyfile`; verified by re-running the smoke replay twice.
5. **Port 8000 answered with a different service**: `localhost` resolved to IPv6 where another project's container
   was listening → tested against `127.0.0.1`, then stopped the other container before running Compose. Port 5000
   was also taken, so MLflow's host port became 5050.
6. **Mock replay abstained on every event with MODEL_UNAVAILABLE**: the bundled model was trained through
   2018-02-06 while the mock replays 2017 dates → added the leakage-safe fallback to the newest promoted model
   trained before `as_of`; covered by a test.
7. **Abstention payload reported a model trained after `as_of`** (found by inspecting the Docker replay evidence,
   event `evt-0002`): only predictions used the fallback → abstentions now report a leakage-safe model or `null`;
   regression test `test_abstention_never_reports_model_trained_after_as_of`.
8. **Alertmanager "Notify failed"** while no webhook was configured → expected; after adding the webhook,
   Alertmanager counters showed 2 Slack notifications sent and 0 failed, confirmed by the Slack screenshot.
