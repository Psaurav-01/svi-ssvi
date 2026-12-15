"""Black-76: European options written on the forward F, discounted with DF.

    call = DF * (F N(d1) - K N(d2)),   put = DF * (K N(-d2) - F N(-d1))
    d1 = (ln(F/K) + w/2) / sqrt(w),    d2 = d1 - sqrt(w),    w = sigma^2 T

Everything here is written in total implied variance w = sigma^2 T and log-moneyness
k = ln(K/F), the two coordinates SVI uses. Only w enters the price, never sigma and T
separately: that is why total variance is the natural thing to model.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def price(F, K, DF, w, option="call"):
    """Black-76 price from total variance w = sigma^2 T."""
    F, K, w = np.asarray(F, float), np.asarray(K, float), np.asarray(w, float)
    sw = np.sqrt(w)
    d1 = (np.log(F / K) + 0.5 * w) / sw
    d2 = d1 - sw
    if option == "call":
        return DF * (F * norm.cdf(d1) - K * norm.cdf(d2))
    return DF * (K * norm.cdf(-d2) - F * norm.cdf(-d1))


def vega_w(F, K, DF, w):
    """dPrice / dw: how much the price moves per unit of total variance (same for calls and puts)."""
    sw = np.sqrt(w)
    d1 = (np.log(F / K) + 0.5 * w) / sw
    return DF * F * norm.pdf(d1) / (2 * sw)


def implied_total_variance(p, F, K, DF, option="call", w_hi=4.0):
    """Total variance w that reproduces price p. NaN if p is outside the no-arbitrage range
    (below discounted intrinsic value or above the upper bound DF*F for a call, DF*K for a put).
    Brent on w is enough here: a few thousand quotes take well under a second.
    """
    intrinsic = DF * max(F - K, 0.0) if option == "call" else DF * max(K - F, 0.0)
    upper = DF * F if option == "call" else DF * K
    if not (intrinsic < p < upper):
        return float("nan")
    f = lambda w: float(price(F, K, DF, w, option)) - p
    lo = 1e-10
    if f(lo) > 0:
        return float("nan")
    while f(w_hi) < 0 and w_hi < 100:
        w_hi *= 2
    return brentq(f, lo, w_hi, xtol=1e-14, rtol=1e-12)
