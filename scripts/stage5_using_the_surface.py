"""Stage 5: using the arbitrage-free surface.

Inputs: results/stage1_total_variance.csv (SPX quotes, 11 Dec 2026 close),
results/stage2_svi_params.csv, results/stage4_arbfree_svi_params.csv, and
data/raw/history_2026-12-14.csv (SPX and VIX daily closes, 2016-01-04 to 2026-12-11).

1. Held-out expiry test: hide one middle expiry at a time, rebuild the surface from the
   other six, and predict the hidden smile. Three ways:
     - arbitrage-free SVI (Stage 4 recipe, refitted on 6 expiries), linear in T in total variance
     - SSVI (refitted on 6 expiries), theta of the hidden expiry interpolated linearly in T
     - naive: implied vol interpolated linearly in T at fixed k between the neighbouring
       market smiles (no model)
2. Local vol (Dupire): sigma_loc^2 = (dw/dT) / g(k). Where is it valid on the arbitrage-free
   surface vs the Stage 2 surface?
3. Check local vol: simulate SPX under it (Monte Carlo) and reprice every quoted option
   within 2 ATM standard deviations. It should give back the surface's implied vols.
4. 30-day variance swap rate from the surface (the VIX recipe, applied to the model),
   compared with the VIX close, and that VIX level in its 10-year history.

Run: python scripts/stage5_using_the_surface.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from svi import black76, ssvi
from svi.svi import SVI, calibrate_arbitrage_free
from svi.surface import Surface, simulate_local_vol

ROOT = Path(__file__).resolve().parents[1]


def weights(q):
    spread = q["w_ask"] - q["w_bid"]
    return 1 / np.maximum(spread, spread.groupby(q["expiry"]).transform("median"))


def build_arbfree(q, wt, exps, stage2):
    """Stage 4 recipe on the given expiries only: SSVI, then penalised SVI shortest-first."""
    sub = q[q["expiry"].isin(exps)]
    model, _ = ssvi.calibrate(sub, wt.loc[sub.index])
    slices, prev = [], None
    for i, e in enumerate(exps):
        g = sub[sub["expiry"] == e]
        cands = [calibrate_arbitrage_free(g["k"], g["w_mid"], wt.loc[g.index], s, prev)
                 for s in (model.slice(i), stage2[e])]
        f, _ = min(cands, key=lambda c: c[1]["objective"])
        slices.append(f)
        prev = f
    return slices, model


def errors(iv, g):
    err = 100 * (iv - g["iv_mid"].to_numpy())
    inside = (iv >= g["iv_bid"].to_numpy()) & (iv <= g["iv_ask"].to_numpy())
    return np.sqrt(np.mean(err**2)), np.abs(err).max(), 100 * inside.mean()


def main():
    q = pd.read_csv(ROOT / "results" / "stage1_total_variance.csv")
    wt = weights(q)
    T_of = q.groupby("expiry")["T"].first().sort_values()
    exps = list(T_of.index)
    p2 = pd.read_csv(ROOT / "results" / "stage2_svi_params.csv").set_index("expiry")
    stage2 = {e: SVI(*p2.loc[e, ["a", "b", "rho", "m", "sigma"]]) for e in exps}
    p4 = pd.read_csv(ROOT / "results" / "stage4_arbfree_svi_params.csv").set_index("expiry")
    full = Surface([SVI(*p4.loc[e, ["a", "b", "rho", "m", "sigma"]]) for e in exps], T_of.to_numpy())
    days = {e: round(T * 365) for e, T in T_of.items()}

    # 1. Held-out expiry test
    rows, preds = [], {}
    for j in range(1, len(exps) - 1):
        hide = exps[j]
        keep = [e for e in exps if e != hide]
        g = q[q["expiry"] == hide]
        T, k = T_of[hide], g["k"].to_numpy()
        slices, model = build_arbfree(q, wt, keep, stage2)
        surf = Surface(slices, T_of[keep].to_numpy())
        iv_af = surf.implied_vol(k, T)
        theta = np.interp(T, T_of[keep].to_numpy(), model.thetas)
        iv_ss = np.sqrt(model.w(k, theta) / T)
        lo, hi = q[q["expiry"] == exps[j - 1]], q[q["expiry"] == exps[j + 1]]
        a = (T - T_of[exps[j - 1]]) / (T_of[exps[j + 1]] - T_of[exps[j - 1]])
        iv_nv = (1 - a) * np.interp(k, lo["k"], lo["iv_mid"]) + a * np.interp(k, hi["k"], hi["iv_mid"])
        both = (k >= max(lo["k"].min(), hi["k"].min())) & (k <= min(lo["k"].max(), hi["k"].max()))
        row = {"hidden_expiry": hide, "days": days[hide], "quotes": len(g),
               "quotes_inside_neighbours_range": int(both.sum())}
        for name, iv in (("arbfree_SVI", iv_af), ("SSVI", iv_ss), ("naive_vol_interp", iv_nv)):
            r, mx, ins = errors(iv, g)
            r_in, _, _ = errors(iv[both], g[both])
            row.update({f"{name}_rmse": round(r, 3), f"{name}_rmse_common_range": round(r_in, 3),
                        f"{name}_max": round(mx, 2), f"{name}_inside_bidask_%": round(ins, 1)})
        rows.append(row)
        preds[hide] = (g, iv_af, iv_ss, iv_nv)
        print(f"hid {hide}: arb-free SVI {row['arbfree_SVI_rmse']:.3f}, SSVI {row['SSVI_rmse']:.3f}, "
              f"naive {row['naive_vol_interp_rmse']:.3f} vol pts")
    hold = pd.DataFrame(rows)

    # 2. Local vol validity on a grid
    K = np.linspace(-1.5, 1.0, 501)
    TT = np.linspace(5 / 365, T_of.iloc[-1], 200)
    s2 = Surface([stage2[e] for e in exps], T_of.to_numpy())
    lv_af = np.array([full.local_var(K, t) for t in TT])
    lv_s2 = np.array([s2.local_var(K, t) for t in TT])
    min_g = min(float(full.g(K, t).min()) for t in TT)

    # 3. Monte Carlo under local vol
    paths = simulate_local_vol(full, T_of.iloc[-1], n_paths=100_000, steps_per_day=2, seed=7)
    times = np.array(list(paths))
    mc_rows, mc_points = [], []
    for e, T in T_of.items():
        X = paths[times[np.argmin(np.abs(times - T))]]
        g = q[q["expiry"] == e]
        g = g[np.abs(g["k"] / np.sqrt(full.w(0.0, T))) <= 2]
        iv_mc = []
        for kk in g["k"]:
            K_ = np.exp(kk)
            o = "call" if kk >= 0 else "put"
            pay = np.maximum(np.exp(X) - K_, 0) if o == "call" else np.maximum(K_ - np.exp(X), 0)
            iv_mc.append(np.sqrt(black76.implied_total_variance(pay.mean(), 1.0, K_, 1.0, o) / T))
        iv_mc = np.array(iv_mc)
        e_surf = 100 * (iv_mc - full.implied_vol(g["k"].to_numpy(), T))
        e_mkt = 100 * (iv_mc - g["iv_mid"].to_numpy())
        mc_rows.append({"expiry": e, "days": days[e], "options": len(g),
                        "MC_minus_surface_rmse": round(np.sqrt(np.mean(e_surf**2)), 3),
                        "MC_minus_surface_mean": round(e_surf.mean(), 3),
                        "MC_minus_market_rmse": round(np.sqrt(np.mean(e_mkt**2)), 3)})
        mc_points.append(pd.DataFrame({"expiry": e, "k": g["k"], "iv_mc": iv_mc, "iv_mid": g["iv_mid"]}))
    mc = pd.DataFrame(mc_rows)

    # 4. 30-day variance swap from the surface vs VIX
    T30 = 30 / 365
    kk = np.linspace(-3, 3, 60001)
    w30 = np.maximum(full.w(kk, T30), 1e-14)
    Kk = np.exp(kk)
    otm = np.where(kk < 0, black76.price(1.0, Kk, 1.0, w30, "put"), black76.price(1.0, Kk, 1.0, w30, "call"))
    integrand = otm / Kk            # (price / K^2) dK with dK = K dk
    vs30 = 100 * np.sqrt(2 / T30 * np.trapezoid(integrand, kk))
    q28 = q[q["expiry"] == "2027-01-08"]
    m = (kk >= q28["k"].min()) & (kk <= q28["k"].max())
    vs30_quoted = 100 * np.sqrt(2 / T30 * np.trapezoid(integrand[m], kk[m]))
    atm30 = 100 * np.sqrt(full.w(0.0, T30) / T30)
    hist = pd.read_csv(ROOT / "data" / "raw" / "history_2026-12-14.csv", parse_dates=["date"])
    vix = hist.set_index("date")["VIX"]
    vix_now = float(vix.iloc[-1])
    pct = 100 * (vix < vix_now).mean()
    ret = np.log(hist["SPX"]).diff()
    rv21 = 100 * ret.tail(21).std() * np.sqrt(252)
    vs = pd.DataFrame([
        {"measure": "30-day variance swap from surface, k in [-3, 3]", "vol_%": round(vs30, 2)},
        {"measure": "same, strikes limited to the quoted 28-day range", "vol_%": round(vs30_quoted, 2)},
        {"measure": "30-day ATM implied vol from surface", "vol_%": round(atm30, 2)},
        {"measure": "VIX close 11 Dec 2026", "vol_%": vix_now},
        {"measure": "VIX rebuilt from the cleaned chain (Project 1, Cboe formula)", "vol_%": 22.04},
        {"measure": "SPX realised vol, last 21 trading days", "vol_%": round(rv21, 2)},
        {"measure": f"VIX percentile, {hist['date'].min().date()} to {hist['date'].max().date()} "
                    f"({len(vix)} days)", "vol_%": round(pct, 1)},
        {"measure": "VIX median over the same 10 years", "vol_%": round(float(vix.median()), 2)},
    ])

    lv = pd.DataFrame([
        {"surface": "arbitrage-free SVI (Stage 4)", "grid_points": lv_af.size,
         "local_vol_invalid_%": round(100 * np.isnan(lv_af).mean(), 2), "min_g": round(min_g, 6)},
        {"surface": "SVI per expiry (Stage 2)", "grid_points": lv_s2.size,
         "local_vol_invalid_%": round(100 * np.isnan(lv_s2).mean(), 2), "min_g": None},
    ])
    # ATM skew: local vol vs implied vol at 126 days (rule of thumb: local skew ~ 2x implied)
    T126, h = T_of["2027-04-16"], 0.01
    iv_skew = (full.implied_vol(h, T126) - full.implied_vol(-h, T126)) / (2 * h)
    lv_skew = (np.sqrt(full.local_var(h, T126)) - np.sqrt(full.local_var(-h, T126))) / (2 * h)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print()
    print(hold.to_string(index=False))
    print()
    print(lv.to_string(index=False))
    print(f"ATM skew at 126d: implied {iv_skew:.3f}, local {lv_skew:.3f}, ratio {lv_skew / iv_skew:.2f}")
    print()
    print(mc.to_string(index=False))
    print()
    print(vs.to_string(index=False))

    out = ROOT / "results"
    hold.to_csv(out / "stage5_holdout.csv", index=False)
    lv.assign(atm_skew_ratio_local_over_implied_126d=round(lv_skew / iv_skew, 3)).to_csv(
        out / "stage5_local_vol.csv", index=False)
    mc.to_csv(out / "stage5_mc_reprice.csv", index=False)
    vs.to_csv(out / "stage5_variance_swap_vs_vix.csv", index=False)

    # Chart 1: held-out predictions
    fig, axs = plt.subplots(1, len(preds) + 1, figsize=(20, 4.2))
    for ax, (hide, (g, a_, s_, n_)) in zip(axs, preds.items()):
        ax.fill_between(g["k"], 100 * g["iv_bid"], 100 * g["iv_ask"], color="black", alpha=0.25, lw=0)
        ax.plot(g["k"], 100 * g["iv_mid"], ".", ms=2, color="black", label="market (hidden)")
        ax.plot(g["k"], 100 * a_, color="tab:red", lw=1.2, label="arbitrage-free SVI")
        ax.plot(g["k"], 100 * s_, color="tab:orange", lw=1.2, ls="--", label="SSVI")
        ax.plot(g["k"], 100 * n_, color="tab:blue", lw=1, ls=":", label="naive vol interp")
        r = hold.set_index("hidden_expiry").loc[hide]
        ax.set_title(f"hide {hide} ({days[hide]}d)\nRMSE: arb-free {r['arbfree_SVI_rmse']:.2f}, "
                     f"SSVI {r['SSVI_rmse']:.2f}, naive {r['naive_vol_interp_rmse']:.2f}", fontsize=8)
        ax.set_xlabel("k", fontsize=8)
        ax.tick_params(labelsize=7)
    axs[0].set_ylabel("implied vol, %")
    axs[0].legend(frameon=False, fontsize=7)
    ax = axs[-1]
    x = np.arange(len(hold))
    for jj, (name, c) in enumerate((("arbfree_SVI", "tab:red"), ("SSVI", "tab:orange"),
                                    ("naive_vol_interp", "tab:blue"))):
        ax.bar(x + (jj - 1) * 0.27, hold[f"{name}_rmse"], 0.27, color=c, label=name.replace("_", " "))
    ax.set_xticks(x, [f"{d}d" for d in hold["days"]], fontsize=7)
    ax.set_ylabel("out-of-sample RMSE, vol pts")
    ax.set_title("Predicting a hidden expiry", fontsize=9)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "stage5_holdout.png", dpi=150)

    # Chart 2: local vol
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(16, 4.4))
    kplot = np.linspace(-0.4, 0.2, 400)
    a1.plot(kplot, 100 * full.implied_vol(kplot, T126), color="tab:red", label="implied vol")
    a1.plot(kplot, 100 * np.sqrt(full.local_var(kplot, T126)), color="tab:purple", label="local vol")
    a1.set_xlabel("k = ln(K/F)")
    a1.set_ylabel("vol, %")
    a1.set_title(f"126d: local vol skew is {lv_skew / iv_skew:.1f}x the implied skew at the money")
    a1.legend(frameon=False, fontsize=8)
    ext = [K[0], K[-1], TT[0] * 365, TT[-1] * 365]
    for ax, arr, title in ((a2, lv_af, "Local vol, arbitrage-free surface"),
                           (a3, lv_s2, "Local vol, Stage 2 surface (white = invalid)")):
        im = ax.imshow(100 * np.sqrt(arr), origin="lower", aspect="auto", extent=ext,
                       vmin=0, vmax=80, cmap="viridis")
        ax.set_xlim(-0.8, 1.0)
        ax.set_xlabel("k = ln(K/F)")
        ax.set_ylabel("days")
        ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=[a2, a3], label="local vol, % (capped at 80)")
    fig.savefig(ROOT / "figures" / "stage5_local_vol.png", dpi=150, bbox_inches="tight")

    # Chart 3: MC under local vol gives back the smiles
    fig, ax = plt.subplots(figsize=(7, 4.4))
    mcp = pd.concat(mc_points)
    cmap = plt.get_cmap("viridis")
    for i, (e, g) in enumerate(mcp.groupby("expiry")):
        ax.plot(g["k"], 100 * g["iv_mid"], ".", ms=2, color=cmap(i / 6))
        ax.plot(g["k"], 100 * g["iv_mc"], "-", lw=1, color=cmap(i / 6), label=f"{days[e]}d")
    ax.set_xlabel("k = ln(K/F)")
    ax.set_ylabel("implied vol, %")
    ax.set_title("Monte Carlo under local vol (lines) vs market (dots)")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "stage5_mc_reprice.png", dpi=150)


if __name__ == "__main__":
    main()
