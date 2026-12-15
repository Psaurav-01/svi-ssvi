# Stage 3: Static arbitrage checks on the SVI surface

## Concept note

**Static arbitrage** is a set of trades in today's options (no dynamic hedging) that costs nothing or
less and can never lose. A usable surface must not contain any. Two kinds matter.

**1. Butterfly arbitrage (one expiry).** Buy the K−h call, sell two K calls, buy the K+h call. The
payoff is a small tent, never negative, so the price must be ≥ 0. Equivalently, call prices must be
**convex in strike**. Breeden-Litzenberger: the second derivative of the call price in strike, divided by
the discount factor, *is* the risk-neutral density of S_T. So "no butterfly arbitrage" means "the implied
density is never negative."

In SVI coordinates, Durrleman's condition expresses this with w and its first two derivatives in k:

  g(k) = (1 − k·w′/(2w))² − (w′²/4)·(1/w + 1/4) + w″/2 ≥ 0

and the density of ln(S_T/F) is g(k)/√(2πw)·exp(−d₂²/2). A smile that is too steep, or bends the wrong
way, pushes g below zero.

**2. Calendar arbitrage (two expiries).** At the same forward-moneyness k, total variance must not
fall as T grows (Stage 1). On a plot of w(k), the curves for longer expiries must lie on top.

**Why per-expiry SVI can fail both.** Each expiry was fitted on its own. Raw SVI is never guaranteed
to have g ≥ 0, and nothing ties one expiry's curve to the next. Inside the quotes the data keeps the
fits honest. Outside, each curve does whatever its 5 parameters imply.

## Real-data results (`scripts/stage3_arbitrage.py`)

Stage 2 SVI fits checked on k from −1.5 to +1.0 (K from 22% to 272% of the forward).

| Check | Inside quoted strikes | Beyond the last quote |
|---|---|---|
| Butterfly, g(k) ≥ 0 | **0 violations** in all 7 expiries | **6 of 7 expiries fail**: negative density in the far call wing from k ≈ +0.53 to +0.86 onwards (10d also in the put wing, k −0.57 to −0.30). Only 371d passes. |
| Calendar, w rises with T | **0 crossings** in all 6 pairs | **3 of 6 pairs cross**: 126d/217d and 217d/371d for k > +0.37 to +0.40, and 10d/19d in the put wing below k = −0.37 |

* Cross-check: computing butterfly prices directly from SVI call prices gives the same sign as g(k)
  at every grid point where the price is not lost in rounding (100% agreement).
* The negative density is small (about −1e−5 at 126 days) and the probability mass still sums to
  about 1, but **any** negative region is a free trade for someone pricing far OTM calls off this surface.
* Takeaway: per-expiry SVI is a good *interpolator* inside the quotes and an unsafe *extrapolator*.
  The fix is to fit all expiries together under conditions that rule out arbitrage everywhere, which is
  Stage 4: SSVI.

![](../figures/stage3_arbitrage.png)
