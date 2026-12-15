import numpy as np

from svi import black76
from svi.arbitrage import butterfly_report, calendar_report, durrleman_g, implied_density, intervals
from svi.svi import SVI


def test_flat_smile_has_lognormal_density():
    # constant w = Black-Scholes: g = 1 - ... reduces to the exact lognormal density
    w0 = 0.04
    k = np.linspace(-1, 1, 2001)
    g = durrleman_g(k, np.full_like(k, w0), 0 * k, 0 * k)
    assert (g > 0).all()
    dens = implied_density(k, np.full_like(k, w0), g)
    expected = np.exp(-(k + w0 / 2) ** 2 / (2 * w0)) / np.sqrt(2 * np.pi * w0)
    np.testing.assert_allclose(dens, expected, rtol=1e-10)


def test_g_sign_matches_call_price_convexity():
    f = SVI(a=-0.08, b=0.16, rho=-0.12, m=0.16, sigma=0.56)   # Stage 2, 126d: fails far right
    k = np.linspace(-1.0, 1.0, 4001)
    r = butterfly_report(f, k)
    assert r["bad"].any() and not r["bad"].all()
    F, DF = 7200.0, 0.98
    K = F * np.exp(k)
    C = black76.price(F, K, DF, r["w"])
    wt = (K[2:] - K[1:-1]) / (K[2:] - K[:-2])
    fly = wt * C[:-2] + (1 - wt) * C[2:] - C[1:-1]
    use = C[1:-1] > 1e-8 * F
    assert ((fly[use] < 0) == r["bad"][1:-1][use]).all()


def test_calendar_and_intervals():
    short = SVI(0.01, 0.1, -0.5, 0.0, 0.1)
    long_ = SVI(0.02, 0.1, -0.5, 0.0, 0.1)
    k = np.linspace(-1, 1, 101)
    assert not calendar_report(short, long_, k)["bad"].any()
    assert calendar_report(long_, short, k)["bad"].all()
    assert intervals(np.arange(6), np.array([0, 1, 1, 0, 1, 1], bool)) == [(1, 2), (4, 5)]
