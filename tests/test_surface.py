import numpy as np
import pytest

from svi import black76
from svi.surface import Surface, simulate_local_vol
from svi.svi import SVI


def flat(var_rate, T):
    # SVI with b -> 0 is flat: w(k) = a. Tiny b keeps the class happy.
    return SVI(a=var_rate * T, b=1e-12, rho=0.0, m=0.0, sigma=0.1)


def test_flat_surface_local_vol_equals_implied_vol():
    s = Surface([flat(0.04, 0.25), flat(0.04, 1.0)], [0.25, 1.0])
    k = np.linspace(-0.5, 0.5, 11)
    for T in (0.1, 0.5, 0.9):
        np.testing.assert_allclose(s.local_var(k, T), 0.04, rtol=1e-6)
        np.testing.assert_allclose(s.implied_vol(k, T), 0.2, rtol=1e-6)


def test_interpolation_hits_slices_and_is_linear_in_T():
    a, b = flat(0.04, 0.25), flat(0.09, 1.0)
    s = Surface([a, b], [0.25, 1.0])
    assert s.w(0.0, 0.25) == pytest.approx(a.a)
    assert s.w(0.0, 1.0) == pytest.approx(b.a)
    assert s.w(0.0, 0.625) == pytest.approx(0.5 * (a.a + b.a))


def test_monte_carlo_under_flat_local_vol_gives_black_scholes():
    s = Surface([flat(0.04, 0.25), flat(0.04, 0.5)], [0.25, 0.5])
    paths = simulate_local_vol(s, 0.5, n_paths=200_000, steps_per_day=1, seed=1)
    X = paths[max(paths)]
    price = np.mean(np.maximum(np.exp(X) - 1.0, 0))
    iv = np.sqrt(black76.implied_total_variance(price, 1.0, 1.0, 1.0, "call") / 0.5)
    assert iv == pytest.approx(0.2, abs=0.002)
