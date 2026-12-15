# SVI / SSVI implied volatility surface (real SPX quotes)

Calibrates arbitrage-free implied volatility surfaces to real S&P 500 index options: raw SVI one expiry
at a time, SSVI across the whole surface, and the Gatheral-Jacquier penalised refit that combines them.
Every surface is tested for butterfly and calendar arbitrage, then used out of sample, for Dupire local
vol and for a 30-day variance swap compared with VIX.

**Data.** Yahoo Finance SPX option chain, quotes as of Friday 11 Dec 2026 close (snapshot taken
14 Dec 2026): 2,593 raw quotes, 1,233 after cleaning (out-of-the-money, 7 expiries from 10 to 371 days).
Daily SPX and VIX closes 2016-01-04 to 2026-12-11 (2,752 trading days) for context. Same snapshot as the
[derivatives-pricing](https://github.com/Psaurav-01/derivatives-pricing) project. No quote is dropped or
changed after the documented Stage 1 cleaning; every modelling choice and its effect is in `notes/`.

## Results

| Surface | Params | In-sample RMSE (vol pts) | Hidden-expiry RMSE (vol pts) | Butterfly arbitrage | Calendar arbitrage | Local vol valid |
|---|---|---|---|---|---|---|
| SVI per expiry | 35 | 0.24 | – | 7 of 7 expiries | 3 of 6 pairs | 80% of grid |
| SSVI (power-law φ) | 10 | 1.60 | 0.89 – 2.74 | none | none | – |
| **Arbitrage-free SVI** | 35 | **0.32** | **0.37 – 1.11** | **none** | **none** | **100%** |
| Naive vol interpolation (baseline) | – | – | 0.73 – 1.82 | – | – | – |

Arbitrage checked on log-moneyness k from −3 to +3 (60,001 points). Hidden-expiry test: each of the 5
middle expiries removed in turn, surface rebuilt from the other 6.

* Quote noise: median bid-ask about 0.15 vol points. SVI's 5 parameters can't follow every bend of the
  SPX smile, so even the best fit is 2 to 3 times the half spread.
* SSVI is arbitrage-free by theorem but too rigid for SPX: its smile can't dip below θ(1 − ρ²) = 0.59·θ,
  while the SPX call side reaches 0.49 to 0.56·θ.
* Local vol from the arbitrage-free surface, checked by Monte Carlo (100,000 paths): reprices 977 options
  to within 0.03 to 0.16 vol points of the surface per expiry. Local skew is 1.66x the implied skew at the
  money (126 days).
* 30-day variance swap from the surface: 22.07, vs 22.04 from the Cboe formula on the same chain and
  23.25 for the published VIX (82nd percentile of 2016 to 2026).

![SSVI vs SVI](figures/stage4_ssvi_vs_svi.png)

![Hidden-expiry test](figures/stage5_holdout.png)

## Stages

| Stage | Topic | Note |
|---|---|---|
| 1 | Quotes → total implied variance w(k, T), parity forwards, bid/ask vols | `notes/01_total_variance.md` |
| 2 | Raw SVI per expiry, quasi-explicit calibration | `notes/02_raw_svi.md` |
| 3 | Static arbitrage: Durrleman butterfly and calendar checks | `notes/03_static_arbitrage.md` |
| 4 | SSVI, and the arbitrage-free SVI refit | `notes/04_ssvi.md` |
| 5 | Hidden-expiry test, Dupire local vol, Monte Carlo check, variance swap vs VIX | `notes/05_using_the_surface.md` |

## Layout

```
data/raw/      snapshot CSVs (committed, so results reproduce without downloading)
src/svi/       black76, market (cleaning, parity forwards), data, svi, ssvi, arbitrage, surface
scripts/       one script per stage, writes results/ and figures/
tests/         pytest
```

## Run

```
pip install -r requirements.txt
set PYTHONPATH=src          (Windows cmd; on Mac/Linux: export PYTHONPATH=src)
python scripts/stage1_total_variance.py
python scripts/stage2_raw_svi.py
python scripts/stage3_arbitrage.py
python scripts/stage4_ssvi.py
python scripts/stage5_using_the_surface.py
python -m pytest
```

## References

Gatheral (2004), *A parsimonious arbitrage-free implied volatility parameterization* · Zeliade Systems
(2009), *Quasi-explicit calibration of Gatheral's SVI model* · Gatheral & Jacquier (2014),
*Arbitrage-free SVI volatility surfaces* · Lee (2004), *The moment formula for implied volatility at
extreme strikes* · Gatheral (2006), *The Volatility Surface*.
