"""Stage 3: is the Stage 2 SVI surface free of static arbitrage?

Input: results/stage2_svi_params.csv (raw SVI per expiry, SPX 11 Dec 2026 close) and
results/stage1_total_variance.csv (for each expiry's quoted k range).

1. Butterfly: Durrleman's g(k) >= 0 on k in [-1.5, 1.0], i.e. a non-negative implied
   density. Split into inside the quoted range vs extrapolation.
2. Cross-check with prices: the butterfly C(K-h) - 2C(K) + C(K+h) from SVI call prices
   must be negative exactly where g < 0.
3. Calendar: w_long(k) >= w_short(k) for each pair of neighbouring expiries.

Run: python scripts/stage3_arbitrage.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from svi import black76
from svi.arbitrage import butterfly_report, calendar_report, implied_density, intervals
from svi.svi import SVI

ROOT = Path(__file__).resolve().parents[1]
K_GRID = np.linspace(-1.5, 1.0, 5001)


def fmt(iv):
    return "; ".join(f"[{a:+.3f}, {b:+.3f}]" for a, b in iv) if iv else "none"


def main():
    params = pd.read_csv(ROOT / "results" / "stage2_svi_params.csv")
    quotes = pd.read_csv(ROOT / "results" / "stage1_total_variance.csv")
    fits = {r.expiry: SVI(r.a, r.b, r.rho, r.m, r.sigma) for r in params.itertuples()}
    rng = quotes.groupby("expiry")["k"].agg(["min", "max"])
    days = params.set_index("expiry")["days"]
    fwd = quotes.groupby("expiry")[["forward", "DF", "T"]].first()

    fly_rows, dens = [], {}
    for exp, f in fits.items():
        lo, hi = rng.loc[exp, "min"], rng.loc[exp, "max"]
        r = butterfly_report(f, K_GRID)
        inside = (K_GRID >= lo) & (K_GRID <= hi)
        dens[exp] = implied_density(K_GRID, r["w"], r["g"])

        # Price cross-check: second difference of SVI call prices on a strike grid
        F, DF = fwd.loc[exp, "forward"], fwd.loc[exp, "DF"]
        K = F * np.exp(K_GRID)
        C = black76.price(F, K, DF, np.maximum(r["w"], 1e-12), "call")
        # convexity in K on a log grid: compare C(K) to the chord between its neighbours
        wgt = (K[2:] - K[1:-1]) / (K[2:] - K[:-2])
        fly = wgt * C[:-2] + (1 - wgt) * C[2:] - C[1:-1]      # >= 0 if convex
        # compare signs wherever the price is not lost in rounding (C > 1e-8 F)
        use = C[1:-1] > 1e-8 * F
        agree = np.mean((fly[use] < 0) == r["bad"][1:-1][use])

        fly_rows.append({
            "expiry": exp, "days": days[exp],
            "quoted_k_range": f"[{lo:+.3f}, {hi:+.3f}]",
            "min_g": round(r["min_g"], 4),
            "g<0_inside_quotes": int((r["bad"] & inside).sum()),
            "g<0_k_ranges": fmt(intervals(K_GRID, r["bad"])),
            "first_bad_k_right_of_quotes": (round(float(K_GRID[r["bad"] & (K_GRID > hi)].min()), 3)
                                            if (r["bad"] & (K_GRID > hi)).any() else None),
            "density_mass_on_grid": round(float(np.trapezoid(np.nan_to_num(dens[exp]), K_GRID)), 4),
            "price_check_agrees_%": round(100 * agree, 1),
        })
    fly = pd.DataFrame(fly_rows)

    cal_rows, exps = [], list(fits)
    for a, b in zip(exps[:-1], exps[1:]):
        r = calendar_report(fits[a], fits[b], K_GRID)
        lo = max(rng.loc[a, "min"], rng.loc[b, "min"])
        hi = min(rng.loc[a, "max"], rng.loc[b, "max"])
        inside = (K_GRID >= lo) & (K_GRID <= hi)
        cal_rows.append({
            "short": a, "long": b,
            "common_quoted_k_range": f"[{lo:+.3f}, {hi:+.3f}]",
            "crossings_inside_quotes": int((r["bad"] & inside).sum()),
            "crossing_k_ranges": fmt(intervals(K_GRID, r["bad"])),
            "min_gap_w": round(r["min_gap"], 5),
        })
    cal = pd.DataFrame(cal_rows)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.max_colwidth", 60)
    print("Butterfly (Durrleman g >= 0) on k in [-1.5, 1.0]:")
    print(fly.to_string(index=False))
    print("\nCalendar (w_long - w_short >= 0):")
    print(cal.to_string(index=False))
    n_fly = int((fly["min_g"] < 0).sum())
    n_cal = int((cal["min_gap_w"] < 0).sum())
    print(f"\nButterfly arbitrage in {n_fly} of {len(fly)} slices, "
          f"{int(fly['g<0_inside_quotes'].sum())} grid points inside quoted ranges.")
    print(f"Calendar arbitrage in {n_cal} of {len(cal)} neighbouring pairs, "
          f"{int(cal['crossings_inside_quotes'].sum())} grid points inside quoted ranges.")

    out = ROOT / "results"
    fly.to_csv(out / "stage3_butterfly.csv", index=False)
    cal.to_csv(out / "stage3_calendar.csv", index=False)

    # Chart: (left) g(k) per expiry, (middle) implied density for 126d, (right) calendar crossings
    cmap = plt.get_cmap("viridis")
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(16, 4.6))
    for i, (exp, f) in enumerate(fits.items()):
        r = butterfly_report(f, K_GRID)
        a1.plot(K_GRID, r["g"], color=cmap(i / 6), lw=1.1, label=f"{days[exp]}d")
    a1.axhline(0, color="black", lw=0.8)
    a1.set_ylim(-0.05, 0.4)
    a1.axvspan(rng["max"].min(), rng["max"].max(), color="grey", alpha=0.15,
               label="last quoted call strikes")
    a1.set_xlabel("k = ln(K/F)")
    a1.set_ylabel("Durrleman g(k)")
    a1.set_title("Butterfly check: g(k) must stay ≥ 0")
    a1.legend(frameon=False, fontsize=7, ncol=2)

    exp = "2027-04-16"
    d = dens[exp]
    a2.plot(K_GRID, d, color="tab:blue", lw=1.2)
    a2.fill_between(K_GRID, d, 0, where=d < 0, color="tab:red", alpha=0.6, label="negative density")
    a2.axvline(rng.loc[exp, "max"], color="grey", ls=":", lw=0.8)
    a2.text(rng.loc[exp, "max"], a2.get_ylim()[1] * 0.9, " last quote", fontsize=7, color="grey")
    a2.set_xlim(-0.8, 1.0)
    a2.set_xlabel("x = ln(S_T / F)")
    a2.set_ylabel("density")
    a2.set_title(f"{exp} ({days[exp]}d): implied density of ln(S_T/F)")
    inset = a2.inset_axes([0.55, 0.35, 0.42, 0.35])
    z = K_GRID > 0.4
    inset.plot(K_GRID[z], d[z], color="tab:blue", lw=1)
    inset.fill_between(K_GRID[z], d[z], 0, where=d[z] < 0, color="tab:red", alpha=0.6)
    inset.axhline(0, color="black", lw=0.6)
    inset.tick_params(labelsize=6)
    inset.set_title("zoom k > 0.4", fontsize=7)
    a2.legend(frameon=False, fontsize=7, loc="upper left")

    for i, (exp, f) in enumerate(fits.items()):
        if exp in ("2027-04-16", "2027-07-16", "2027-12-17"):
            a3.plot(K_GRID, f.w(K_GRID), color=cmap(i / 6), lw=1.3, label=f"{days[exp]}d")
            a3.plot(np.clip(K_GRID, rng.loc[exp, "min"], rng.loc[exp, "max"]),
                    f.w(np.clip(K_GRID, rng.loc[exp, "min"], rng.loc[exp, "max"])),
                    color=cmap(i / 6), lw=3, alpha=0.5)
    a3.set_xlim(-0.2, 1.0)
    a3.set_ylim(0, 0.12)
    a3.set_xlabel("k = ln(K/F)")
    a3.set_ylabel("total variance w")
    a3.set_title("Calendar check: longer expiries cross below\nshorter ones past the quotes (thick = quoted)")
    a3.legend(frameon=False, fontsize=8)
    fig.suptitle("Static arbitrage in per-expiry SVI: SPX, 11 Dec 2026 close", fontsize=11)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "stage3_arbitrage.png", dpi=150)


if __name__ == "__main__":
    main()
