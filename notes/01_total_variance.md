# Stage 1: From option quotes to total implied variance

## Concept note

**Why a surface model at all?** Stage 4 of Project 1 gave implied vols only at listed strikes and
expiries. To price anything in between (a 45-day option, a strike between two quotes), to compute
local vol, or to hedge consistently, we need a smooth function σ(K, T) that also has **no static
arbitrage**. SVI and SSVI are the industry's standard parametric answer.

**The two coordinates SVI uses.**
* **Log-moneyness k = ln(K/F)**, measured against the *forward* F of that expiry, not spot. Using F
  takes rates and dividends out of the picture, so k = 0 is "at the money" for every expiry.
* **Total implied variance w = σ²T.** Black-76 only ever uses σ and T through σ²T, so w is the
  quantity the price depends on. Two reasons it is the right thing to model:
  1. **Calendar arbitrage becomes a picture.** At a fixed k, w must not fall as T grows. (A calendar
     spread at the same forward moneyness cannot have negative value.) So the w(k) curves for
     different expiries must stack and never cross.
  2. **Interpolation in time is natural.** Variance adds up over time, so interpolating w linearly
     in T is the simplest arbitrage-friendly choice. Interpolating σ is not.

**Getting F and the discount factor from the market.** For each expiry, fit C − P = DF·(F − K)
across strikes near the money (put-call parity). The slope gives DF, the intercept gives F. No
dividend forecast and no rate assumption.

**Out-of-the-money quotes only.** Puts below F, calls above. An ITM option's price is mostly
intrinsic value, so a small price error turns into a big vol error. OTM prices are pure time value.

**Bid and ask, not just mid.** Each quote is inverted three times (bid, mid, ask). The bid-ask band
in vol is what a calibration has to respect: a fit inside the band is as good as the data allows.

**Roger Lee's moment formula.** For large |k|, w(k) can grow at most linearly, with slope ≤ 2.
Faster growth would give a negative probability density far in the wings. It matters when a model
extrapolates beyond the last listed strike, which SVI does.

## Real-data results (`scripts/stage1_total_variance.py`)

Data: Yahoo Finance SPX options, quotes as of Fri 11 Dec 2026 close (snapshot 14 Dec 2026), same
snapshot as Project 1. 2,593 raw quotes → 1,233 clean OTM quotes on 7 expiries (10 to 371 days).
The 19 Jan 2027 expiry drops out: only 45 quotes, too few call/put pairs for a parity forward.

| Check | Result |
|---|---|
| ATM vol term structure | flat, 18.6% to 19.1% |
| ATM total variance θ_T | 0.00099 (10d) → 0.0372 (371d), strictly increasing ✓ |
| Median bid-ask width | 0.11 to 0.18 vol points per expiry; widest at 10 days (up to 1.3 in the put wing) |
| Wing reach | down to k = −1.17 (K ≈ 31% of F) at 1 year; calls only up to k = +0.22 |
| Lee ratio w/|k| at the last strike | ≤ 0.23 left, ≤ 0.09 right: far below 2, the bound only matters for extrapolation |
| Calendar check, 6 neighbouring pairs × 41 k points | **0 crossings**, even at mid. Smallest margin 0.0004 (10d vs 19d) |

Takeaway: the cleaned data is already free of calendar arbitrage, and the noise level a fit should
aim for is about 0.15 vol points.

![](../figures/stage1_total_variance.png)
