# Stage 5: Using the surface

## Concept note

**From slices to a surface.** Stage 4 gave 7 arbitrage-free smiles. Between expiries, total variance is
interpolated linearly in T at fixed k. A mix of two curves that don't cross stays between them, so no
calendar arbitrage appears. Before the first expiry, the first smile is scaled down in proportion to T.

**Held-out test (out-of-sample).** Hide one expiry, rebuild everything from the other six, and predict
the hidden smile. This is the honest test of a surface: it measures how well the model fills gaps, which
is what it is used for, instead of how well it fits quotes it has already seen.

**Local volatility (Dupire).** Implied vol is one number per option, an average over the path. Local vol
σ_loc(S, t) is the vol "right now, at this spot level" that, plugged into dS/S = σ_loc dW, reproduces
*every* option price on the surface at once. In total variance (Gatheral):

  σ_loc²(k, T) = (∂w/∂T) / g(k)

The numerator is ≥ 0 exactly when there is no calendar arbitrage; the denominator is Durrleman's g from
Stage 3, > 0 exactly when there is no butterfly arbitrage. **So local vol only exists on an
arbitrage-free surface.** Rule of thumb: near the money, local vol skew is about twice the implied
skew, because implied vol averages local vol along the path.

**Checking local vol by Monte Carlo.** Simulate ln(F) under σ_loc and price options. If Dupire was done
right, the simulated prices give back the surface's implied vols.

**Variance swap and VIX.** The fair 30-day variance is (2/T)·∫ OTM option price(K)/K² dK. VIX is that
number computed from listed strikes. Computing it from the surface uses the model's wings beyond the
last strike too, so it shows how much variance sits in the wings.

## Real-data results (`scripts/stage5_using_the_surface.py`)

**Held-out expiries** (5 middle expiries hidden one at a time; RMSE in vol points against the hidden quotes):

| Hidden expiry | Arbitrage-free SVI | SSVI | Naive vol interpolation |
|---|---|---|---|
| 19d | **0.37** | 0.89 | 0.73 |
| 28d | **0.55** | 1.34 | 1.07 |
| 63d | **1.11** | 2.74 | 1.82 |
| 126d | **0.74** | 2.38 | 1.40 |
| 217d | **0.54** | 1.42 | 0.96 |

* Arbitrage-free SVI is best on all 5. Most of the naive method's error comes from strikes beyond its
  neighbours' quotes, where it just copies the last vol. Restricted to strikes both neighbours quote, the
  naive method wins at 28 days (0.26 vs 0.44). Out-of-sample error is 1.5 to 4 times the in-sample
  0.32, so the surface between expiries is less certain than at them.

**Local vol.** On a grid of k from −1.5 to +1 and 5 to 371 days (100,200 points):
* arbitrage-free surface: valid everywhere (min g = 0.0001 > 0)
* Stage 2 surface: **invalid on 19.9% of the grid** (negative or infinite σ_loc²)
* at 126 days, the local vol skew at the money is **1.66x** the implied skew (rule of thumb ≈ 2)
* Caveats: linear interpolation in T makes ∂w/∂T jump at each expiry, so local vol jumps there (the
  horizontal bands in the chart). Where g sits at the 10⁻⁴ margin in the far call wing, dividing by a
  tiny g makes local vol spike. Both are known artefacts of this simple construction.

**Monte Carlo under local vol** (100,000 antithetic paths, 2 steps a day): repricing all 977 quoted
options within ±2 ATM standard deviations gives back the surface within **0.03 to 0.16 vol points RMSE**
per expiry (largest at 10 to 28 days, where a half-day step is coarse), and the market within 0.20 to 0.30.

**30-day variance swap vs VIX:**
| Measure | Vol, % |
|---|---|
| Variance swap from the surface, k from −3 to +3 | 22.07 |
| Same, strikes limited to the quoted 28-day range | 21.82 |
| VIX rebuilt from the chain (Project 1, Cboe formula) | 22.04 |
| VIX close, 11 Dec 2026 | 23.25 |
| 30-day ATM implied vol | 18.68 |
| SPX realised vol, last 21 trading days | 27.12 |

The surface agrees with the Cboe-formula rebuild to 0.03 vol points; the remaining 1.2-point gap to the
published VIX is in the inputs, not the model (Cboe uses live SPX/SPXW quotes and its own strike
cut-off rules; we have a Yahoo close snapshot). The wings beyond the quoted strikes add 0.25 vol points.
In 10-year context (2016-01-04 to 2026-12-11, 2,752 days), VIX 23.25 is at the **82nd percentile**
(median 16.87), and recent realised vol (27.1%) was above it.

![](../figures/stage5_holdout.png)
