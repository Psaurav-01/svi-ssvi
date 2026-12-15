import numpy as np
import pytest

from svi import black76


@pytest.mark.parametrize("option", ["call", "put"])
@pytest.mark.parametrize("K", [5000.0, 7000.0, 8000.0])
@pytest.mark.parametrize("w", [1e-4, 0.01, 0.2])
def test_implied_total_variance_round_trip(option, K, w):
    F, DF = 7100.0, 0.98
    p = float(black76.price(F, K, DF, w, option))
    intrinsic = DF * max((F - K) if option == "call" else (K - F), 0.0)
    if p - intrinsic < 1e-6:  # no time value left: w cannot be recovered in double precision
        pytest.skip("no time value")
    assert black76.implied_total_variance(p, F, K, DF, option) == pytest.approx(w, rel=1e-6)


def test_put_call_parity():
    F, DF, w = 7100.0, 0.98, 0.04
    K = np.array([5000.0, 7100.0, 9000.0])
    c, p = black76.price(F, K, DF, w, "call"), black76.price(F, K, DF, w, "put")
    np.testing.assert_allclose(c - p, DF * (F - K), atol=1e-8)


def test_price_outside_bounds_gives_nan():
    F, K, DF = 7100.0, 7000.0, 0.98
    assert np.isnan(black76.implied_total_variance(DF * (F - K) * 0.9, F, K, DF, "call"))  # below intrinsic
    assert np.isnan(black76.implied_total_variance(DF * F * 1.01, F, K, DF, "call"))       # above upper bound


def test_vega_w_matches_finite_difference():
    F, K, DF, w, h = 7100.0, 6800.0, 0.98, 0.02, 1e-7
    fd = (black76.price(F, K, DF, w + h) - black76.price(F, K, DF, w - h)) / (2 * h)
    assert black76.vega_w(F, K, DF, w) == pytest.approx(fd, rel=1e-5)
