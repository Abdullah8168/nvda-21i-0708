"""Frozen decision policy: drift, retraining and quality-gate criteria.

These constants are part of the submitted implementation and are NOT read from the environment,
so runtime settings cannot change them during replay. Rationale: DECISIONS.md.
"""

# ---- model ----
MODEL_KIND = "logreg"          # chosen by walk-forward comparison (see DECISIONS.md)
MODEL_PARAMS = {"C": 0.01}

# ---- baseline (same rule the instructor uses for scoring) ----
BASELINE_WINDOW = 60
BASELINE_CLIP = (0.05, 0.95)

# ---- training / quality gate ----
MIN_TRAIN_ROWS = 250           # labelled rows with complete features needed to train at all
HOLDOUT_ROWS = 120             # most recent labelled rows held out for the gate
GATE_MAX_BRIER_VS_BASELINE = 0.005   # candidate Brier <= baseline Brier + this
GATE_MAX_BRIER_VS_INCUMBENT = 0.005  # candidate Brier <= incumbent Brier + this
GATE_PROB_RANGE = (0.0, 1.0)

# ---- data drift (PSI + KS on recent window vs training reference) ----
DRIFT_FEATURES = ["r1", "vol20", "vz20"]
DRIFT_REFERENCE_ROWS = 250     # most recent rows of the serving model's training data
DRIFT_CURRENT_ROWS = 40        # most recent visible sessions
DRIFT_MIN_CURRENT_ROWS = 30
PSI_BINS = 10
PSI_THRESHOLD = 0.25           # conventional "significant shift" level
KS_PVALUE = 0.01
DRIFT_MIN_FEATURES = 2         # >= 2 of 3 features must breach both PSI and KS to raise data drift

# ---- performance drift / bias on matured labels ----
PERF_WINDOW = 20
PERF_MIN_MATURED = 10
PERF_BRIER_MARGIN = 0.05       # rolling Brier > baseline Brier + margin => performance drift
PERF_BIAS_MAX = 0.25           # |mean(p) - mean(y)| over the window => calibration bias

# ---- retraining control ----
RETRAIN_COOLDOWN_EVENTS = 5    # after a retrain decision, ignore re-alerts for this many events

# ---- live inference ----
MIN_VALID_HISTORY = 60         # valid sessions required to forecast
