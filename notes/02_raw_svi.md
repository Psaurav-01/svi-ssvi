# Stage 2: Raw SVI, one expiry at a time

## Concept note

**The formula.** For one expiry, total variance as a function of log-moneyness k = ln(K/F):

  w(k) = a + b · ( ρ(k − m) + √((k − m)² + σ²) )

It is a hyperbola: two straight-line wings joined by a smooth bottom. Each parameter has one job:

| Parameter | What it does |
|---|---|
| a | moves the whole smile up or down |
| b | how steep the wings are overall (angle between them) |
| ρ (−1 to 1) | tilts the smile: ρ < 0 makes the put wing steeper than the call wing (equity skew) |
| m | slides the smile left or right: where the bottom sits |
| σ | how rounded the bottom is (σ → 0 gives a sharp V) |

Far out, the wings are straight lines with slopes b(1 − ρ) on the put side and b(1 + ρ) on the call
side. Lee's moment formula says both must be ≤ 2. The lowest point of the smile is
a + bσ√(1 − ρ²), and it must be ≥ 0: total variance can't be negative.

**Why SVI?** Straight-line wings in total variance are exactly what Lee says the far wings must look
like, so SVI extrapolates sensibly beyond the last strike. It has only 5 parameters, so it smooths noise
instead of chasing it. It came out of Merrill Lynch (Gatheral, 1999) and is still the market standard.

**How to fit it: the quasi-explicit trick (Zeliade, 2009).** Substitute y = (k − m)/σ:

  w = a + d·y + c·√(y² + 1),  with c = bσ and d = ρbσ

Once m and σ are fixed, w is a **straight linear regression** in (a, c, d). So:
* **Inner step:** for a given (m, σ), solve for the best (a, c, d) exactly with least squares, subject to
  the constraints written in c and d: c ≥ 0, |d| ≤ c, c + |d| ≤ 2σ (Lee), a + √(c² − d²) ≥ 0.
* **Outer step:** search over only the 2 non-linear parameters (m, σ): a coarse grid, then Nelder-Mead.

A 2-D search over a smooth surface is far more reliable than throwing all 5 parameters at a generic
optimiser, which has many local minima and nothing to stop it breaking the constraints.

**Weights.** Each quote's error is divided by its bid-ask width in total variance (floored at the
expiry's median width), so tight, liquid quotes count more than wide ones.

## Real-data results (`scripts/stage2_raw_svi.py`)

SPX, 11 Dec 2026 close, 1,233 OTM quotes, 7 expiries (from Stage 1).

| Expiry | a | b | ρ | m | σ | RMSE, vol pts | inside half bid-ask |
|---|---|---|---|---|---|---|---|
| 10d | −0.0049 | 0.059 | −0.91 | −0.203 | 0.20 | 0.25 | 35% |
| 19d | −0.0132 | 0.059 | −0.76 | −0.168 | 0.34 | 0.19 | 52% |
| 28d | −0.0439 | 0.091 | −0.31 | −0.019 | 0.52 | 0.18 | 46% |
| 63d | −0.0617 | 0.126 | −0.12 | 0.112 | 0.51 | 0.27 | 21% |
| 126d | −0.0840 | 0.160 | −0.12 | 0.164 | 0.56 | 0.31 | 21% |
| 217d | −0.1297 | 0.198 | −0.15 | 0.208 | 0.70 | 0.26 | 25% |
| 371d | −0.2579 | 0.236 | −0.31 | 0.218 | 1.16 | 0.17 | 53% |

* **All 1,233 quotes: RMSE 0.24 vol points** (0.22 within ±2 ATM standard deviations, 0.31 in the wings),
  worst single miss 1.4 vol points. Fits take about 0.3 s per expiry. All 7 fits are valid SVI.
* The error is still about **3 times the half bid-ask (~0.08)**. The residuals are not random noise: they
  wave in a pattern, and the fit undershoots the last few far call quotes by about 1 vol point, where
  the market smile flattens out near 13.5%. Five parameters can't follow every bend of the SPX smile.
* **Constraints matter (method comparison, `results/stage2_method_comparison.csv`).** A generic
  5-parameter solver with box bounds only gets a *lower* weighted error on all 7 expiries. But 5 of its 7
  fits are not valid SVI: on 3 of them the call wing slope is about 3.8, which breaks Lee's bound of 2,
  so the fit looks good in-sample and is impossible beyond the data. Letting the vertex m
  leave the quoted range does something similar. ρ flips positive and the call wing shoots up beyond the
  last strike (see the last panel of `stage2_svi_residuals.png`). We keep m inside the data.
* **A warning for Stage 3.** At 10 and 19 days, the fit's minimum variance sits right at 0. The call
  wing then extrapolates to almost zero vol by k = +0.2 (dashed line in the chart). That is legal for
  Lee's bound but suspicious: Stage 3 checks whether it implies a negative probability density.

**What was and wasn't changed (data integrity).** No quote was dropped, moved or added after Stage 1:
all 1,233 cleaned quotes are used in every fit. The modelling choices, and when they were made:
* *Weights:* 1 / bid-ask width, floored at the expiry median. Sensitivity on the same quotes
  (overall RMSE / worst miss, vol points): floored weights 0.239 / 1.42 (used); raw 1/width weights
  0.295 / 2.76; no weights 0.221 / 1.32. The choice does not flatter the headline number: equal weights
  would give a slightly lower RMSE, because RMSE itself counts every quote equally.
* *Constraints, changed after a first run:* (1) the Lee bound was first coded as c + |d| ≤ 4σ, which is the
  bound for a different scaling of the formula; corrected to 2σ. (2) Zeliade's a ≥ 0 was replaced by the
  exact condition "minimum variance ≥ 0", because a ≥ 0 is stricter than SVI needs: with it, the first
  run's RMSEs were 0.5 to 6 vol points (ρ stuck at −1). (3) m is kept inside the quoted k range; the effect of freeing it is reported above.

![](../figures/stage2_svi_fits.png)
