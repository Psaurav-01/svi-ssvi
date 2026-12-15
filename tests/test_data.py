from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from svi import data

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def table():
    snap = data.load_snapshot(ROOT / "data" / "raw")
    return data.total_variance_table(snap["chain"], snap["spot"]["SPX"], snap["risk_free_rate"])


def test_otm_only_and_ordered(table):
    q, _ = table
    assert ((q["type"] == "put") == (q["k"] < 0)).all()
    assert (q["w_mid"] > 0).all()
    assert (q["w_bid"] <= q["w_mid"] + 1e-12).all() and (q["w_mid"] <= q["w_ask"] + 1e-12).all()


def test_atm_total_variance_increases_with_maturity(table):
    q, _ = table
    theta = [np.interp(0.0, g["k"], g["w_mid"]) for _, g in q.groupby("expiry")]
    assert np.all(np.diff(theta) > 0)


def test_calendar_check_flags_a_crossing():
    k = np.linspace(-0.2, 0.2, 5)
    short = pd.DataFrame({"expiry": "A", "T": 0.1, "k": k, "w_mid": 0.02, "w_bid": 0.019})
    long_ = pd.DataFrame({"expiry": "B", "T": 0.2, "k": k, "w_mid": 0.01, "w_ask": 0.011})
    out = data.calendar_check(pd.concat([short, long_]), n_grid=5)
    assert (out["gap_mid"] > 0).all() and (out["gap_trade"] > 0).all()
