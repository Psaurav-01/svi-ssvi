# Stage 4: SSVI, and an arbitrage-free surface

## Concept note

**SSVI (Surface SVI, Gatheral & Jacquier 2014)** describes every expiry with the same shape:

  w(k, T) = θ_T/2 · ( 1 + ρφk + √((φk + ρ)² + 1 − ρ²) ),  φ = φ(θ_T)

* **θ_T** is the ATM total variance of expiry T, one number per expiry: the term structure.
* **ρ** is the skew, shared by all expiries.
* **φ(θ)** controls how curved and steep each smile is. With the power law
  φ(θ) = η / (θ^γ (1+θ)^(1−γ)), short expiries (small θ) get a large φ: steep smiles in k, which is
  the short-dated skew we saw in Project 1.

The whole surface is just ρ, η, γ plus one θ per expiry: **10 parameters here instead of SVI's 35.**
Every SSVI slice is a raw SVI slice, so the Stage 2 and Stage 3 tools apply directly.

**Why people use it: no arbitrage by theorem.** Gatheral and Jacquier prove simple conditions:
* calendar: θ_T rises with T, and θφ(θ) rises with θ (true for the power law with 0 < γ < 1)
* butterfly: θφ(1+|ρ|) < 4 and θφ²(1+|ρ|) ≤ 4, which for the power law holds when η(1+|ρ|) ≤ 2 and γ ≤ ½

We build these into the parametrisation (θ increments are positive, η and γ are squashed into their
allowed ranges), so every fitted surface is arbitrage-free, everywhere, by construction.

**The catch: the floor.** An SSVI slice's lowest total variance is exactly θ(1 − ρ²). One ρ has to serve
both the steep put wing and the call side for all expiries, which puts a floor under how far the call
side can dip below ATM.

**The practical recipe (Gatheral-Jacquier, section 5).** Use SSVI as an arbitrage-free starting point,
then refit raw SVI one expiry at a time, shortest first, with penalties that forbid arbitrage:
Durrleman g(k) ≥ 10⁻⁴ (a small safety margin so g can't dip below 0 between grid points),
w(k) ≥ previous expiry's w(k) on k from −3 to +3, and wing slopes that are ≤ 2 (Lee) and don't fall
with maturity, so curves can't cross beyond the grid either. Each slice keeps SVI's 5 parameters of
flexibility, and the penalties keep it honest where there are no quotes.

## Real-data results (`scripts/stage4_ssvi.py`)

Same 1,233 quotes and the same weights as Stage 2; nothing dropped. Arbitrage checked on k from −3 to +3
(60,001 points), a wider range than Stage 3.

| Surface | Parameters | RMSE, vol pts | Worst miss | Butterfly arbitrage | Calendar arbitrage |
|---|---|---|---|---|---|
| SVI per expiry (Stage 2) | 35 | **0.24** | 1.42 | 7 of 7 expiries | 3 of 6 pairs |
| SSVI, power-law φ | 10 | 1.60 | 14.2 | 0 | 0 |
| **Arbitrage-free SVI (penalised refit)** | 35 | **0.32** | 2.54 | **0** | **0** |

(Stage 3 found butterfly arbitrage in 6 of 7 expiries on k from −1.5 to +1; on the wider −3 to +3 range
the 1-year slice fails too.)

* **SSVI fit:** ρ = −0.638, η = 1.221, γ = 0.456. The butterfly bound η(1+|ρ|) ≤ 2 is binding (it
  equals 2.000), so the no-arbitrage condition is what limits the fit. ATM vols from θ: 17.9% to 19.1%.
* **Why SSVI misses on SPX:** its floor is θ(1 − ρ²) = 0.59·θ. The market's lowest quoted total
  variance is 0.49 to 0.56 of θ at every expiry: the SPX call side dips lower than one-ρ SSVI allows.
  So SSVI overshoots the call wing and, to compromise, undershoots the deep put wing (up to 14 vol pts
  at 63 days). Letting ρ and φ vary per expiry did not help in an exploratory check (RMSE 1.41; not part of the script): the 3-parameter
  slice shape is the limit, not the optimiser.
* **The arbitrage-free refit costs 0.08 vol points** of RMSE over unconstrained SVI (0.32 vs 0.24),
  and removes every butterfly and calendar violation. The butterfly penalty binds in the far call wing
  (g sits at the 10⁻⁴ margin somewhere between k ≈ 0.3 and 0.8, depending on the expiry), which is exactly where Stage 3 found the problems.
* Setting check: with a margin of 10⁻³ instead of 10⁻⁴, the 10-day RMSE rises from 0.28 to 0.60; 10⁻⁴
  is enough for g ≥ 0 on the 60,001-point grid.

![](../figures/stage4_ssvi_vs_svi.png)
