"""Date/label leakage: features look backwards only; labels never reach the last visible row."""
import numpy as np

from nvda import policy
from nvda.features import build_features, build_labels, latest_features, training_frame
from nvda.model import Registry, train_candidate


def test_features_unchanged_when_future_rows_change(dev_df):
    t = 800
    f1 = build_features(dev_df).iloc[: t + 1]
    future = dev_df.copy()
    future.loc[t + 1:, ["open", "high", "low", "close"]] *= 3.0
    future.loc[t + 1:, "volume"] *= 7
    f2 = build_features(future).iloc[: t + 1]
    assert np.allclose(f1.fillna(0).to_numpy(), f2.fillna(0).to_numpy())


def test_label_definition_and_ties_down(dev_df):
    df = dev_df.head(4).copy()
    df.loc[2, "close"] = df.loc[1, "close"]              # tie -> DOWN
    y = build_labels(df)
    assert y.iloc[1] == 0
    assert np.isnan(y.iloc[-1])                          # last row has no label
    assert y.iloc[0] == float(df.close.iloc[1] > df.close.iloc[0])


def test_training_frame_excludes_last_visible_row(dev_df):
    X, y, dates = training_frame(dev_df)
    assert dates.iloc[-1] == dev_df.date.iloc[-2]
    assert dev_df.date.iloc[-1] not in set(dates)


def test_latest_features_is_the_last_row(dev_df):
    X = latest_features(dev_df)
    assert X is not None and X.index[0] == dev_df.index[-1]


def test_trained_through_never_reaches_as_of(dev_df, tmp_path):
    hist = dev_df.head(700)
    res = train_candidate(hist, Registry(tmp_path), trigger="t", data_sha256="x")
    assert res.meta["trained_through"] < hist.date.iloc[-1]
    assert res.meta["trained_through"] == hist.date.iloc[-2]


def test_holdout_is_strictly_after_training_rows(dev_df):
    X, y, dates = training_frame(dev_df)
    cut = len(X) - policy.HOLDOUT_ROWS
    assert dates.iloc[:cut].max() < dates.iloc[cut:].min()
