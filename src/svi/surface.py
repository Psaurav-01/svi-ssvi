"""A full surface w(k, T) from a stack of arbitrage-free SVI slices, and what it is used for.

Between expiries, total variance is interpolated linearly in T at fixed k:
    w(k, T) = (1 - a) w_i(k) + a w_{i+1}(k),   a = (T - T_i) / (T_{i+1} - T_i)
Before the first expiry, w(k, T) = (T / T_1) w_1(k) (the first smile, scaled).
This keeps calendar arbitrage away (a mix of two ordered curves stays between them) and
makes w', w'' and dw/dT available in closed form, which local vol needs.

Local vol (Dupire, written in total variance; Gatheral 2006, eq. 1.10):
    sigma_loc^2(k, T) = (dw/dT) / g(k, T)
with g Durrleman's function from Stage 3. No calendar arbitrage -> numerator >= 0;
no butterfly arbitrage -> denominator > 0. So an arbitrage-free surface gives a real,
positive local vol everywhere, and an arbitrageable one does not.
"""

from __future__ import annotations

import numpy as np

from svi.arbitrage import durrleman_g


class Surface:
    def __init__(self, slices, Ts):
        order = np.argsort(Ts)
        self.slices = [slices[i] for i in order]
        self.Ts = np.asarray(Ts, float)[order]

    def _locate(self, T):
        Ts = self.Ts
        if T <= Ts[0]:
            return None, 0, T / Ts[0]
        if T >= Ts[-1]:
            i = len(Ts) - 2               # extend the last segment linearly in T
        else:
            i = int(np.searchsorted(Ts, T)) - 1
        return i, i + 1, (T - Ts[i]) / (Ts[i + 1] - Ts[i])

    def _mix(self, k, T, attr):
        i, j, a = self._locate(T)
        fj = getattr(self.slices[j], attr)(k)
        if i is None:
            return a * fj
        return (1 - a) * getattr(self.slices[i], attr)(k) + a * fj

    def w(self, k, T):
        return self._mix(k, T, "w")

    def dw(self, k, T):
        return self._mix(k, T, "dw")

    def d2w(self, k, T):
        return self._mix(k, T, "d2w")

    def dwdT(self, k, T):
        i, j, _ = self._locate(T)
        if i is None:
            return self.slices[0].w(k) / self.Ts[0]
        return (self.slices[j].w(k) - self.slices[i].w(k)) / (self.Ts[j] - self.Ts[i])

    def implied_vol(self, k, T):
        return np.sqrt(np.maximum(self.w(k, T), 0) / T)

    def g(self, k, T):
        return durrleman_g(k, self.w(k, T), self.dw(k, T), self.d2w(k, T))

    def local_var(self, k, T):
        """sigma_loc^2; nan where it is not a valid (finite, non-negative) number."""
        with np.errstate(divide="ignore", invalid="ignore"):
            v = self.dwdT(k, T) / self.g(k, T)
        return np.where(np.isfinite(v) & (v >= 0), v, np.nan)


def simulate_local_vol(surface, T_end, n_paths=100_000, steps_per_day=2, seed=0, k_clip=(-3, 3)):
    """Euler scheme for X = ln(F_t / F_0) under local vol:
        dX = -sigma^2/2 dt + sigma dW,  sigma = sigma_loc(X, t)
    (in forward terms the drift is just the martingale correction). Antithetic normals.
    Returns {t: X_t} at the end of each step, so options at any expiry <= T_end can be priced.
    """
    rng = np.random.default_rng(seed)
    n_steps = int(np.ceil(T_end * 365 * steps_per_day))
    dt = T_end / n_steps
    half = n_paths // 2
    X = np.zeros(2 * half)
    out = {}
    for s in range(n_steps):
        t_mid = (s + 0.5) * dt
        x = np.clip(X, *k_clip)
        var = surface.local_var(x, t_mid)
        var = np.nan_to_num(var, nan=0.0)
        z = rng.standard_normal(half)
        z = np.concatenate([z, -z])
        X = X - 0.5 * var * dt + np.sqrt(var * dt) * z
        out[(s + 1) * dt] = X.copy()
    return out
