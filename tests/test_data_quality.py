"""Data quality: validation rules, canonical hashing, snapshot merging."""
import hashlib
import json

import pytest

from conftest import DATA, good_bar
from nvda.data import canonical_sha256, load_csv, merge_history, validate_bars


def test_dev_csv_is_clean_and_complete():
    df, rep = load_csv(DATA)
    assert rep.issues == []
    assert list(df.columns) == ["date", "open", "high", "low", "close", "volume"]
    assert len(df) == 1259 and df.date.is_monotonic_increasing and df.date.is_unique


def test_valid_bar_passes():
    df, rep = validate_bars([good_bar()])
    assert len(df) == 1 and not rep.issues


@pytest.mark.parametrize("patch,rule", [
    ({"close": None}, "non_finite_price"),
    ({"close": float("nan")}, "non_finite_price"),
    ({"open": True}, "non_finite_price"),
    ({"low": -1.0}, "non_positive_price"),
    ({"high": 121.0}, "ohlc_inconsistent"),          # high < close
    ({"low": 123.5}, "ohlc_inconsistent"),           # low > open
    ({"volume": -5}, "invalid_volume"),
    ({"volume": 10.5}, "invalid_volume"),
    ({"volume": None}, "invalid_volume"),
    ({"date": "2025-02-30"}, "invalid_date"),
    ({"date": "06/03/2025"}, "invalid_date"),
])
def test_invalid_rows_are_rejected_not_repaired(patch, rule):
    bad = {**good_bar(), **patch}
    df, rep = validate_bars([good_bar("2025-03-05"), bad])
    assert len(df) == 1 and df.date.iloc[0] == "2025-03-05"
    assert rep.issues[0]["rule"] == rule


def test_missing_field_rejected():
    b = good_bar(); del b["volume"]
    _, rep = validate_bars([b])
    assert rep.issues[0]["rule"].startswith("missing_fields")


def test_zero_volume_allowed_and_integer_float_volume_accepted():
    df, rep = validate_bars([good_bar(v=0), good_bar("2025-03-07", v=5.0)])
    assert not rep.issues and df.volume.tolist() == [0, 5]


def test_duplicate_dates_drop_all_copies():
    df, rep = validate_bars([good_bar("2025-03-05"), good_bar("2025-03-06"), good_bar("2025-03-06", c=122.0)])
    assert df.date.tolist() == ["2025-03-05"]
    assert sum(i["rule"] == "duplicate_date" for i in rep.issues) == 2


def test_unsorted_input_is_sorted():
    df, _ = validate_bars([good_bar("2025-03-07"), good_bar("2025-03-05")])
    assert df.date.tolist() == ["2025-03-05", "2025-03-07"]


def test_canonical_hash_matches_contract_reference():
    bars = [good_bar("2025-03-06"), good_bar("2025-03-05", c=120.0)]
    ref = json.dumps(sorted(bars, key=lambda b: b["date"]), sort_keys=True, separators=(",", ":"),
                     ensure_ascii=False, allow_nan=False)
    assert canonical_sha256(bars) == hashlib.sha256(ref.encode()).hexdigest()


def test_canonical_hash_none_for_nan():
    assert canonical_sha256([{**good_bar(), "close": float("nan")}]) is None


def test_snapshot_is_authoritative_for_covered_dates():
    base, _ = validate_bars([good_bar("2025-03-05", c=120.0), good_bar("2025-03-06", c=123.0)])
    snap, _ = validate_bars([good_bar("2025-03-06", c=122.0), good_bar("2025-03-07", c=124.0)])
    m = merge_history(base, snap)
    assert m.date.tolist() == ["2025-03-05", "2025-03-06", "2025-03-07"]
    assert m.close.tolist() == [120.0, 122.0, 124.0]
