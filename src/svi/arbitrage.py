"""Static arbitrage checks for a smile w(k) and for a stack of smiles.

Butterfly (one expiry). Call prices must be convex in strike: a butterfly spread
C(K - h) - 2C(K) + C(K + h) pays a non-negative amount, so it must cost >= 0. Its price,
divided by h^2 and the discount factor, is the risk-neutral density of the underlying at K
(Breeden-Litzenberger). In SVI coordinates, Durrleman's condition says the density is
proportional to

    g(k) = (1 - k w'/(2w))^2 - (w'^2 / 4)(1/w + 1/4) + w''/2

so no butterfly arbitrage  <=>  g(k) >= 0 for every k  (and w > 0).
The density of x = ln(S_T/F) is  p(k) = g(k) / sqrt(2 pi w) * exp(-d2^2 / 2),
d2 = -k / sqrt(w) - sqrt(w) / 2.

Calendar (two expiries). At every k, total variance must not fall with T.
"""

from __future__ import annotations

import numpy as np


def durrleman_g(k, w, dw, d2w):
    k, w, dw, d2w = map(np.asarray, (k, w, dw, d2w))
    with np.errstate(divide="ignore", invalid="ignore"):
        return (1 - k * dw / (2 * w)) ** 2 - dw**2 / 4 * (1 / w + 0.25) + d2w / 2


def implied_density(k, w, g):
    """Risk-neutral density of ln(S_T / F) implied by the smile."""
    with np.errstate(divide="ignore", invalid="ignore"):
        sw = np.sqrt(w)
        d2 = -k / sw - sw / 2
        return g / np.sqrt(2 * np.pi * w) * np.exp(-0.5 * d2**2)


def butterfly_report(smile, k_grid):
    """smile has .w, .dw, .d2w. Returns dict with g on the grid and where it fails."""
    w = smile.w(k_grid)
    g = durrleman_g(k_grid, w, smile.dw(k_grid), smile.d2w(k_grid))
    bad = (g < 0) | (w <= 0) | ~np.isfinite(g)
    return {"g": g, "w": w, "bad": bad, "min_g": float(np.nanmin(np.where(w > 0, g, np.nan))),
            "k_bad": k_grid[bad]}


def calendar_report(short, long, k_grid):
    """w_long - w_short on the grid; negative = calendar arbitrage."""
    gap = long.w(k_grid) - short.w(k_grid)
    return {"gap": gap, "bad": gap < 0, "k_bad": k_grid[gap < 0], "min_gap": float(gap.min())}


def intervals(k_grid, bad):
    """Contiguous k ranges where bad is True, as a list of (k_from, k_to)."""
    out, start = [], None
    for k, b in zip(k_grid, bad):
        if b and start is None:
            start = k
        if not b and start is not None:
            out.append((start, prev))
            start = None
        prev = k
    if start is not None:
        out.append((start, prev))
    return out
