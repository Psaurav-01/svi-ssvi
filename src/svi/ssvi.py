"""SSVI: one arbitrage-free surface for all expiries (Gatheral & Jacquier, 2014).

    w(k, T) = theta_T / 2 * ( 1 + rho*phi*k + sqrt((phi*k + rho)^2 + 1 - rho^2) ),
    phi = phi(theta_T)

theta_T  ATM total variance of expiry T (w at k = 0). One number per expiry.
rho      skew (tilt), shared by all expiries.
phi      how curved/steep the smile is, as a function of theta. Power law:
             phi(theta) = eta / ( theta^gamma * (1 + theta)^(1 - gamma) )
         Small theta (short expiry) -> big phi -> steep smile in k: short-dated skew is steep.

Every SSVI slice is a raw SVI slice, so Stage 2/3 tools apply to it directly:
    a = theta/2 (1 - rho^2),  b = theta*phi/2,  rho,  m = -rho/phi,  sigma = sqrt(1 - rho^2)/phi

No-arbitrage, by construction (Gatheral-Jacquier Theorems 4.1, 4.2, Remark 4.4):
  * calendar: theta_T non-decreasing in T, and theta*phi(theta) non-decreasing
    (true for the power law with 0 < gamma < 1)
  * butterfly: theta*phi*(1 + |rho|) < 4 and theta*phi^2*(1 + |rho|) <= 4 for all theta,
    which for the power law holds when eta*(1 + |rho|) <= 2 and 0 < gamma <= 1/2.
The calibration below is parametrised so these hold automatically.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from svi.svi import SVI


def phi_power(theta, eta, gamma):
    theta = np.asarray(theta, float)
    return eta / (theta**gamma * (1 + theta) ** (1 - gamma))


@dataclass
class SSVI:
    rho: float
    eta: float
    gamma: float
    thetas: np.ndarray          # ATM total variance per expiry, increasing
    Ts: np.ndarray              # matching maturities

    def phi(self, theta):
        return phi_power(theta, self.eta, self.gamma)

    def w(self, k, theta):
        k = np.asarray(k, float)
        p = self.phi(theta)
        r = self.rho
        return theta / 2 * (1 + r * p * k + np.sqrt((p * k + r) ** 2 + 1 - r * r))

    def slice(self, i) -> SVI:
        """Expiry i as a raw SVI object (so .w, .dw, .d2w and the Stage 3 checks work)."""
        th = float(self.thetas[i])
        p, r = float(self.phi(th)), self.rho
        return SVI(a=th / 2 * (1 - r * r), b=th * p / 2, rho=r, m=-r / p, sigma=np.sqrt(1 - r * r) / p)

    def theta_at(self, T):
        """theta for any maturity: linear in T between expiries (keeps it increasing),
        flat ATM vol (theta proportional to T) outside."""
        T = np.asarray(T, float)
        Ts, th = self.Ts, self.thetas
        out = np.interp(T, Ts, th)
        out = np.where(T < Ts[0], th[0] * T / Ts[0], out)
        return np.where(T > Ts[-1], th[-1] * T / Ts[-1], out)

    def conditions(self):
        th = self.thetas
        p = self.phi(th)
        r = abs(self.rho)
        return {
            "theta increasing": bool(np.all(np.diff(th) >= 0)),
            "max theta*phi*(1+|rho|) (< 4)": float(np.max(th * p * (1 + r))),
            "max theta*phi^2*(1+|rho|) (<= 4)": float(np.max(th * p * p * (1 + r))),
            "eta*(1+|rho|) (<= 2)": float(self.eta * (1 + r)),
            "gamma (0, 0.5]": float(self.gamma),
        }


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def _unpack(x, n):
    rho = np.tanh(x[0])
    gamma = 0.5 * _sigmoid(x[1])                   # (0, 0.5)
    eta = 2 / (1 + abs(rho)) * _sigmoid(x[2])      # eta (1 + |rho|) < 2
    thetas = np.cumsum(np.exp(x[3:3 + n]))         # positive and increasing
    return rho, eta, gamma, thetas


def calibrate(quotes, weights=None, theta0=None) -> tuple[SSVI, dict]:
    """Fit SSVI to all expiries at once.

    quotes: DataFrame with expiry, T, k, w_mid. weights: per-row residual weights.
    10 parameters for 7 expiries: rho, eta, gamma and the 7 thetas (theta increments are
    exp(.) so theta is always increasing). Residuals in total variance, times the weights.
    """
    q = quotes.sort_values(["T", "k"])
    exps = q.groupby("expiry")["T"].first().sort_values()
    Ts = exps.to_numpy()
    idx = q["expiry"].map({e: i for i, e in enumerate(exps.index)}).to_numpy()
    k, w = q["k"].to_numpy(), q["w_mid"].to_numpy()
    wt = np.ones_like(w) if weights is None else np.asarray(pd.Series(weights).loc[q.index], float)
    n = len(Ts)
    if theta0 is None:
        theta0 = np.array([np.interp(0.0, g["k"], g["w_mid"]) for _, g in q.groupby("expiry")])
    inc0 = np.diff(np.concatenate([[0.0], np.maximum.accumulate(theta0)]))
    inc0 = np.maximum(inc0, 1e-6)

    def resid(x):
        rho, eta, gamma, th = _unpack(x, n)
        theta = th[idx]
        p = phi_power(theta, eta, gamma)
        model = theta / 2 * (1 + rho * p * k + np.sqrt((p * k + rho) ** 2 + 1 - rho * rho))
        return (model - w) * wt

    best = None
    for rho0 in (-0.9, -0.7, -0.4):
        for g0 in (-1.0, 0.0, 1.0):
            x0 = np.concatenate([[np.arctanh(rho0), g0, 0.5], np.log(inc0)])
            res = least_squares(resid, x0, method="trf", x_scale="jac", max_nfev=20000)
            if best is None or res.cost < best.cost:
                best = res
    rho, eta, gamma, th = _unpack(best.x, n)
    return SSVI(rho, eta, gamma, th, Ts), {"objective": 2 * best.cost, "nfev": best.nfev,
                                            "expiries": list(exps.index)}
