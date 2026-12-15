import numpy as np
import pandas as pd
import pytest

from svi import ssvi
from svi.arbitrage import butterfly_report, calendar_report
from svi.svi import SVI, calibrate_arbitrage_free

K = np.linspace(-3, 3, 6001)


def test_slice_equals_ssvi_formula():
    m = ssvi.SSVI(rho=-0.6, eta=1.0, gamma=0.4, thetas=np.array([0.01, 0.04]), Ts=np.array([0.25, 1.0]))
    for i, th in enumerate(m.thetas):
        np.testing.assert_allclose(m.slice(i).w(K), m.w(K, th), rtol=1e-12)
        assert m.slice(i).w(0.0) == pytest.approx(th)          # theta is ATM total variance


def test_minimum_is_theta_times_one_minus_rho_squared():
    m = ssvi.SSVI(rho=-0.6, eta=1.0, gamma=0.4, thetas=np.array([0.02]), Ts=np.array([0.5]))
    assert m.slice(0).min_variance() == pytest.approx(0.02 * (1 - 0.36))


def test_power_law_ssvi_under_conditions_is_arbitrage_free():
    thetas = np.array([0.001, 0.003, 0.01, 0.03, 0.08])
    m = ssvi.SSVI(rho=-0.7, eta=2 / 1.7 * 0.999, gamma=0.45, thetas=thetas, Ts=np.arange(1, 6) / 5)
    sl = [m.slice(i) for i in range(len(thetas))]
    assert not any(butterfly_report(s, K)["bad"].any() for s in sl)
    assert not any(calendar_report(a, b, K)["bad"].any() for a, b in zip(sl[:-1], sl[1:]))


def test_calibration_recovers_synthetic_ssvi():
    true = ssvi.SSVI(rho=-0.65, eta=1.1, gamma=0.4, thetas=np.array([0.002, 0.008, 0.03]),
                     Ts=np.array([0.05, 0.25, 1.0]))
    k = np.linspace(-0.4, 0.2, 40)
    q = pd.concat([pd.DataFrame({"expiry": e, "T": T, "k": k, "w_mid": true.w(k, th)})
                   for e, T, th in zip("ABC", true.Ts, true.thetas)], ignore_index=True)
    fit, _ = ssvi.calibrate(q)
    assert fit.rho == pytest.approx(true.rho, abs=1e-4)
    np.testing.assert_allclose(fit.thetas, true.thetas, rtol=1e-4)


def test_penalised_refit_removes_butterfly_arbitrage():
    bad = SVI(a=-0.08, b=0.16, rho=-0.12, m=0.16, sigma=0.56)   # Stage 2, 126d: g < 0 far right
    assert butterfly_report(bad, K)["bad"].any()
    k = np.linspace(-1.0, 0.16, 60)
    fixed, info = calibrate_arbitrage_free(k, bad.w(k), np.ones_like(k), bad)
    assert not butterfly_report(fixed, np.linspace(-3, 3, 60001))["bad"].any()
    assert info["max_violation"] < 1e-6
