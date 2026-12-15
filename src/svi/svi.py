"""Raw SVI: one smile (one expiry) as a 5-parameter curve in total variance.

    w(k) = a + b * ( rho * (k - m) + sqrt((k - m)^2 + sigma^2) )      (Gatheral 2004)

    a      vertical level: shifts the whole smile up or down
    b      angle between the two wings (how steep they are overall)
    rho    rotation, -1 < rho < 1: rho < 0 makes the left (put) wing steeper (equity skew)
    m      horizontal shift: where the smile's bottom sits
    sigma  how round the bottom is (sigma -> 0 gives a sharp V)

Far from the money the smile becomes two straight lines: slope b(1 - rho) on the left
(going down in k) and b(1 + rho) on the right. Roger Lee's bound needs both <= 2.

Minimum total variance is a + b*sigma*sqrt(1 - rho^2) and must be >= 0.

Calibration: the quasi-explicit method (Zeliade Systems, 2009). With y = (k - m)/sigma,
    w = a + d*y + c*sqrt(y^2 + 1),     c = b*sigma,  d = rho*b*sigma
For fixed (m, sigma) this is LINEAR in (a, c, d), so the best (a, c, d) is a small
weighted least-squares problem with linear constraints, solved exactly. Only the two
non-linear parameters (m, sigma) need a numerical search. A 2-D search over a smooth
function is far more reliable than a 5-D search over a bumpy one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares, minimize


@dataclass
class SVI:
    a: float
    b: float
    rho: float
    m: float
    sigma: float

    def w(self, k):
        k = np.asarray(k, float)
        x = k - self.m
        return self.a + self.b * (self.rho * x + np.sqrt(x * x + self.sigma**2))

    def dw(self, k):
        x = np.asarray(k, float) - self.m
        return self.b * (self.rho + x / np.sqrt(x * x + self.sigma**2))

    def d2w(self, k):
        x = np.asarray(k, float) - self.m
        return self.b * self.sigma**2 / (x * x + self.sigma**2) ** 1.5

    def as_dict(self):
        return {"a": self.a, "b": self.b, "rho": self.rho, "m": self.m, "sigma": self.sigma}

    # Derived quantities a trader would quote
    def min_variance(self):
        return self.a + self.b * self.sigma * np.sqrt(1 - self.rho**2)

    def wing_slopes(self):
        """(left, right) asymptotic slopes of w in |k|; Lee needs both <= 2."""
        return self.b * (1 - self.rho), self.b * (1 + self.rho)

    def is_valid(self, tol=1e-10):
        return (self.b >= 0 and abs(self.rho) < 1 and self.sigma > 0
                and self.min_variance() >= -tol and max(self.wing_slopes()) <= 2 + tol)


def _inner(k, w, wt, m, sigma, w_max):
    """Best (a, c, d) for fixed (m, sigma): weighted LS with the SVI constraints
        c >= 0, |d| <= c                     (b >= 0, |rho| <= 1)
        c + |d| <= 2 sigma                   (Lee: b(1 + |rho|) <= 2)
        a + sqrt(c^2 - d^2) >= 0             (minimum total variance >= 0)
        a <= max(w)
    Zeliade's paper uses a >= 0, which is stricter than needed: a is the variance at the
    vertex only when rho = 0. On SPX (rho close to -1) a >= 0 badly distorts the fit.
    The problem is a tiny convex quadratic program; try the unconstrained solution first,
    and only call SLSQP when it breaks a constraint.
    """
    y = (k - m) / sigma
    X = np.column_stack([np.ones_like(y), np.sqrt(y * y + 1), y])   # columns: a, c, d
    Xw, ww = X * wt[:, None], w * wt
    beta, *_ = np.linalg.lstsq(Xw, ww, rcond=None)
    a, c, d = beta

    def ok(a, c, d, eps=1e-12):
        return (c >= -eps and abs(d) <= c + eps and c + abs(d) <= 2 * sigma + eps
                and a + np.sqrt(max(c * c - d * d, 0.0)) >= -eps and a <= w_max + eps)

    if not ok(a, c, d):
        cons = [{"type": "ineq", "fun": lambda p: p[1] - p[2]},
                {"type": "ineq", "fun": lambda p: p[1] + p[2]},
                {"type": "ineq", "fun": lambda p: 2 * sigma - p[1] - p[2]},
                {"type": "ineq", "fun": lambda p: 2 * sigma - p[1] + p[2]},
                {"type": "ineq", "fun": lambda p: p[0] + np.sqrt(max(p[1]**2 - p[2]**2, 0.0))}]
        x0 = np.array([w_max / 2, sigma / 2, 0.0])   # a feasible interior start
        res = minimize(lambda p: np.sum((Xw @ p - ww) ** 2), x0, method="SLSQP",
                       jac=lambda p: 2 * Xw.T @ (Xw @ p - ww),
                       bounds=[(-w_max, w_max), (0, 2 * sigma), (-2 * sigma, 2 * sigma)],
                       constraints=cons, options={"ftol": 1e-16, "maxiter": 200})
        a, c, d = res.x
    resid = Xw @ np.array([a, c, d]) - ww
    return float(resid @ resid), (a, c, d)


def _to_raw(a, c, d, m, sigma):
    b = c / sigma
    rho = d / c if c > 0 else 0.0
    return SVI(a, b, float(np.clip(rho, -0.999999, 0.999999)), m, sigma)


def calibrate_quasi_explicit(k, w, weights=None, vertex_in_data=True) -> tuple[SVI, dict]:
    """Fit raw SVI to (k, w). weights multiply the residuals (use 1 / bid-ask width).

    1. Coarse grid over (m, sigma), solving the inner linear problem at each point.
    2. Nelder-Mead on (m, log sigma) from the best grid point, with m kept inside the
       quoted k range and sigma between 0.001 and the k span. Without these bounds the
       optimiser can park the vertex far outside the data and fit the quotes with one
       branch of the hyperbola: a slightly better fit in-sample, but rho flips sign and
       the call wing extrapolates far too steeply. vertex_in_data=False lets m range
       half a k-span beyond the quotes on each side, to show that effect.
    """
    k, w = np.asarray(k, float), np.asarray(w, float)
    wt = np.ones_like(w) if weights is None else np.asarray(weights, float)
    w_max = float(w.max())
    span = k.max() - k.min()
    pad = 0.0 if vertex_in_data else span / 2
    m_lo, m_hi = k.min() - pad, k.max() + pad
    s_hi = max(span, 0.05) * (1 if vertex_in_data else 2)
    m_grid = np.linspace(m_lo, m_hi, 25 if vertex_in_data else 40)
    s_grid = np.geomspace(1e-3, s_hi, 20 if vertex_in_data else 25)

    n_inner = 0
    best = (np.inf, None)
    for m in m_grid:
        for s in s_grid:
            f, _ = _inner(k, w, wt, m, s, w_max)
            n_inner += 1
            if f < best[0]:
                best = (f, (m, s))

    def obj(p):
        nonlocal n_inner
        n_inner += 1
        return _inner(k, w, wt, p[0], np.exp(p[1]), w_max)[0]

    m0, s0 = best[1]
    res = minimize(obj, [m0, np.log(s0)], method="Nelder-Mead",
                   bounds=[(m_lo, m_hi), (np.log(1e-3), np.log(s_hi))],
                   options={"xatol": 1e-8, "fatol": 1e-14, "maxiter": 4000})
    m, s = res.x[0], float(np.exp(res.x[1]))
    f, (a, c, d) = _inner(k, w, wt, m, s, w_max)
    return _to_raw(a, c, d, m, s), {"objective": f, "inner_solves": n_inner}


def calibrate_direct(k, w, weights=None, x0=None) -> tuple[SVI, dict]:
    """The naive way, for comparison: all 5 parameters at once with a generic
    least-squares solver from a starting guess x0 = (a, b, rho, m, sigma).
    Only box bounds, as most first attempts do: nothing stops b(1 + |rho|) > 2."""
    k, w = np.asarray(k, float), np.asarray(w, float)
    wt = np.ones_like(w) if weights is None else np.asarray(weights, float)
    if x0 is None:
        x0 = (w.min(), 0.1, -0.5, 0.0, 0.1)

    def resid(p):
        return (SVI(*p).w(k) - w) * wt

    res = least_squares(resid, x0, bounds=([-1, 0, -0.999, -2, 1e-4], [1, 2, 0.999, 2, 2]),
                        method="trf", x_scale="jac", max_nfev=5000)
    return SVI(*res.x), {"objective": float(np.sum(res.fun**2)), "nfev": res.nfev}


def calibrate_arbitrage_free(k, w, weights, start: SVI, below: SVI | None = None,
                             k_check=np.linspace(-3.0, 3.0, 2401), g_margin=1e-4):
    """Gatheral & Jacquier (2014, section 5) recipe: refit raw SVI for one expiry with
    penalties that rule out static arbitrage on a wide k grid:
      * butterfly: Durrleman g(k) >= g_margin (a small safety margin, so g cannot dip
        below 0 between grid points) and w(k) > 0 on k_check
      * calendar: w(k) >= below.w(k) on k_check (below = previous, shorter expiry)
      * wings: both asymptotic slopes <= 2 (Lee) and >= the shorter expiry's slopes,
        so the curves cannot cross beyond the grid either
    Start from `start` (e.g. the SSVI slice). Same weights as the unconstrained fit.
    """
    from svi.arbitrage import durrleman_g

    k, w, wt = (np.asarray(v, float) for v in (k, w, weights))
    below_w = below.w(k_check) if below is not None else None
    below_slopes = below.wing_slopes() if below is not None else (0.0, 0.0)

    def resid(p):
        a, b, rho, m, sig = p
        f = SVI(a, b, rho, m, sig)
        fit = (f.w(k) - w) * wt
        wc = f.w(k_check)
        g = durrleman_g(k_check, np.maximum(wc, 1e-12), f.dw(k_check), f.d2w(k_check))
        pen = [np.maximum(g_margin - g, 0), np.maximum(1e-8 - wc, 0) * 1e3]
        if below is not None:
            pen.append(np.maximum(below_w - wc, 0) * 1e3)
        left, right = f.wing_slopes()
        pen.append(np.array([max(left - 2, 0), max(right - 2, 0),
                             max(below_slopes[0] - left, 0), max(below_slopes[1] - right, 0)]))
        return np.concatenate([fit, penalty * np.concatenate(pen)])

    penalty = 1.0

    # Raise the penalty in steps (a standard penalty-method schedule): the first pass finds the
    # fit, later passes push any remaining small violation to zero.
    x = [start.a, start.b, start.rho, start.m, start.sigma]
    for penalty in (1e2, 1e4, 1e6, 1e8):
        res = least_squares(resid, x, bounds=([-1, 1e-6, -0.9999, -3, 1e-4], [1, 4, 0.9999, 3, 5]),
                            x_scale="jac", max_nfev=20000)
        x = res.x
    f = SVI(*res.x)
    n = len(w)
    return f, {"objective": float(np.sum(res.fun[:n] ** 2)),
               "max_violation": float(np.abs(res.fun[n:]).max() / penalty)}
