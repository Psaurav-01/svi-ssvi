"""Stage 1: from SPX option quotes to total implied variance w(k, T).

Data: Yahoo Finance SPX option chain, quotes as of Fri 11 Dec 2026 close (snapshot taken
14 Dec 2026), 7 expiries from 10 days to 1 year. Same snapshot as Project 1.

1. Clean the chain (Project 1 rules) and read each expiry's forward F and discount
   factor DF from put-call parity, so no dividend or rate assumption enters.
2. Keep out-of-the-money quotes and invert mid, bid and ask into total variance
   w = sigma^2 T on log-moneyness k = ln(K/F).
3. Per expiry: ATM total variance theta_T (the SSVI input), bid-ask width, wing reach,
   and Roger Lee's wing bound w(k)/|k| <= 2.
4. Calendar check on the raw data: w must not fall with T at fixed k.

Run: python scripts/stage1_total_variance.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from svi import data

ROOT = Path(__file__).resolve().parents[1]


def main():
    snap = data.load_snapshot(ROOT / "data" / "raw")
    S, r = snap["spot"]["SPX"], snap["risk_free_rate"]
    log = []
    q, fwd = data.total_variance_table(snap["chain"], S, r, log=log)
    q["iv_spread_volpts"] = 100 * (q["iv_ask"] - q["iv_bid"])

    # Per-expiry summary
    rows = []
    for exp, g in q.groupby("expiry", sort=False):
        f = fwd.set_index("expiry").loc[exp]
        theta = float(np.interp(0.0, g["k"], g["w_mid"]))          # ATM total variance
        near = g[np.abs(g["k"]) <= 0.05]
        left, right = g[g["k"] < 0], g[g["k"] > 0]
        rows.append({
            "expiry": exp, "days": round(f["T"] * 365), "T": round(f["T"], 5),
            "quotes": len(g), "puts": int((g["type"] == "put").sum()),
            "calls": int((g["type"] == "call").sum()),
            "forward": round(f["forward"], 2), "DF": round(f["DF"], 6),
            "parity_rate_%": round(100 * f["implied_rate"], 3),
            "k_min": round(g["k"].min(), 3), "k_max": round(g["k"].max(), 3),
            "ATM_vol_%": round(100 * np.sqrt(theta / f["T"]), 2),
            "theta_ATM_total_var": round(theta, 6),
            "median_bidask_volpts_|k|<=5%": round(near["iv_spread_volpts"].median(), 3),
            "median_bidask_volpts_all": round(g["iv_spread_volpts"].median(), 3),
            "lee_left_max_w/|k|": round((left["w_mid"] / -left["k"]).iloc[0], 3),
            "lee_right_max_w/|k|": round((right["w_mid"] / right["k"]).iloc[-1], 3),
        })
    summary = pd.DataFrame(rows)

    cal = data.calendar_check(q)
    cal_summary = cal.groupby(["short", "long"]).agg(
        grid_points=("k", "size"),
        mid_crossings=("gap_mid", lambda s: int((s > 0).sum())),
        tradable_crossings=("gap_trade", lambda s: int((s > 0).sum())),
        smallest_margin=("gap_mid", lambda s: float(-s.max())),
    ).reset_index()

    theta_increasing = bool(np.all(np.diff(summary["theta_ATM_total_var"]) > 0))

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(pd.DataFrame(log).to_string(index=False))
    print(f"\n{len(q)} OTM quotes on {q['expiry'].nunique()} expiries\n")
    print(summary.to_string(index=False))
    print("\nCalendar check (w_short - w_long must be <= 0 at every k):")
    print(cal_summary.to_string(index=False))
    print(f"\nATM total variance increasing in T: {theta_increasing}")

    out = ROOT / "results"
    q.drop(columns="iv_spread_volpts").to_csv(out / "stage1_total_variance.csv", index=False)
    summary.to_csv(out / "stage1_expiry_summary.csv", index=False)
    pd.DataFrame(log).to_csv(out / "stage1_cleaning_log.csv", index=False)
    cal_summary.to_csv(out / "stage1_calendar_check.csv", index=False)

    # Chart 1: total variance by expiry. No-calendar-arbitrage = the curves never cross.
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4))
    cmap = plt.get_cmap("viridis")
    for i, (exp, g) in enumerate(q.groupby("expiry", sort=False)):
        d = summary.set_index("expiry").loc[exp, "days"]
        g = g[(g["k"] >= -0.5) & (g["k"] <= 0.25)]
        col = cmap(i / (len(summary) - 1))
        a1.plot(g["k"], g["w_mid"], color=col, lw=1.2, label=f"{exp} ({d}d)")
        a2.plot(g["k"], 100 * g["iv_mid"], color=col, lw=1.2)
    a1.axvline(0, color="grey", lw=0.8, ls=":")
    a1.set_xlabel("log-moneyness k = ln(K/F)")
    a1.set_ylabel("total implied variance w = σ²T")
    a1.set_title("Total variance: curves stack, never cross")
    a1.legend(frameon=False, fontsize=7)
    a2.axvline(0, color="grey", lw=0.8, ls=":")
    a2.set_xlabel("log-moneyness k = ln(K/F)")
    a2.set_ylabel("implied vol, %")
    a2.set_title("Same data as implied vol: short expiries steepest")
    fig.suptitle("SPX, 11 Dec 2026 close, out-of-the-money quotes (Yahoo Finance)", fontsize=10)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "stage1_total_variance.png", dpi=150)

    # Chart 2: what the calibration will have to respect: the bid-ask band
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    g = q[(q["expiry"] == "2027-04-16") & (q["k"] >= -0.06) & (q["k"] <= 0.06)]
    a1.vlines(g["k"], 100 * g["iv_bid"], 100 * g["iv_ask"], color="tab:blue", alpha=0.6,
              lw=2, label="bid to ask")
    a1.plot(g["k"], 100 * g["iv_mid"], ".", color="black", ms=3, label="mid")
    a1.set_xlabel("log-moneyness k")
    a1.set_ylabel("implied vol, %")
    a1.set_title("2027-04-16 (126d), zoom near the money: each bar = one quote")
    a1.legend(frameon=False, fontsize=8)
    for i, (exp, h) in enumerate(q.groupby("expiry", sort=False)):
        h = h[(h["k"] >= -0.5) & (h["k"] <= 0.25)]
        d = summary.set_index("expiry").loc[exp, "days"]
        a2.scatter(h["k"], h["iv_spread_volpts"], s=4, color=cmap(i / (len(summary) - 1)),
                   label=f"{d}d")
    a2.set_yscale("log")
    a2.set_xlabel("log-moneyness k")
    a2.set_ylabel("ask vol − bid vol, vol points (log scale)")
    a2.set_title("Bid-ask width: ~0.15 vol pts typical, widest at 10 days")
    a2.legend(frameon=False, fontsize=7, markerscale=3, ncol=2)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "stage1_bid_ask.png", dpi=150)


if __name__ == "__main__":
    main()
