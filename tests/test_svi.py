import numpy as np
import pytest

from svi.svi import SVI, calibrate_direct, calibrate_quasi_explicit

TRUE = SVI(a=0.01, b=0.1, rho=-0.7, m=0.02, sigma=0.08)


def test_recovers_known_parameters():
    k = np.linspace(-0.6, 0.2, 80)
    fit, _ = calibrate_quasi_explicit(k, TRUE.w(k))
    for name, v in TRUE.as_dict().items():
        assert getattr(fit, name) == pytest.approx(v, abs=1e-5)


def test_fit_is_valid_svi_with_noise():
    rng = np.random.default_rng(0)
    k = np.linspace(-0.6, 0.2, 80)
    fit, _ = calibrate_quasi_explicit(k, TRUE.w(k) + rng.normal(0, 2e-4, k.size))
    assert fit.is_valid()
    assert np.max(np.abs(fit.w(k) - TRUE.w(k))) < 5e-4


def test_derivatives_match_finite_differences():
    k, h = np.array([-0.3, 0.0, 0.1]), 1e-5
    np.testing.assert_allclose(TRUE.dw(k), (TRUE.w(k + h) - TRUE.w(k - h)) / (2 * h), rtol=1e-6)
    np.testing.assert_allclose(TRUE.d2w(k), (TRUE.w(k + h) - 2 * TRUE.w(k) + TRUE.w(k - h)) / h**2,
                               rtol=1e-4)


def test_wings_and_minimum():
    left, right = TRUE.wing_slopes()
    assert left == pytest.approx(0.17) and right == pytest.approx(0.03)
    k = np.linspace(-1, 1, 200001)
    assert TRUE.w(k).min() == pytest.approx(TRUE.min_variance(), abs=1e-9)


def test_quasi_explicit_at_least_as_good_as_direct():
    k = np.linspace(-0.6, 0.2, 80)
    w = TRUE.w(k)
    _, qe = calibrate_quasi_explicit(k, w)
    _, di = calibrate_direct(k, w, x0=(0.02, 0.5, 0.5, -0.3, 0.5))
    assert qe["objective"] <= di["objective"] + 1e-14
