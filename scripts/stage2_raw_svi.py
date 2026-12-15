"""Stage 2: raw SVI fitted to each SPX expiry on its own.

Input: results/stage1_total_variance.csv (Stage 1: 1,233 OTM SPX quotes, 7 expiries,
Yahoo Finance, quotes as of 11 Dec 2026 close).

1. Fit w(k) = a + b(rho(k - m) + sqrt((k - m)^2 + sigma^2)) to each expiry with the
   quasi-explicit method, weighting each quote by 1 / its bid-ask width in total variance
   (width floored at the expiry median so a few razor-thin quotes don't dominate).
2. Fit quality in vol points: RMSE, worst miss, share of fitted vols inside bid-ask,
   split into the core (|k| <= 2 ATM standard deviations) and the wings.
3. Compare three ways of fitting:
   - quasi-explicit, vertex m kept inside the quoted range (the method we use)
   - quasi-explicit, vertex free to leave the data
   - direct 5-parameter least squares with box bounds only, from 20 random starts
   to show what constraints buy you.

Run: python scripts/stage2_raw_svi.py
"""

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from svi.svi import calibrate_direct, calibrate_quasi_explicit

ROOT = Path(__file__).resolve().parents[1]
N_STARTS = 20


def weights(g):
    spread = (g["w_ask"] - g["w_bid"]).to_numpy()
    return 1.0 / np.maximum(spread, np.median(spread))


def vol_errors(fit, g):
    T = g["T"].iloc[0]
    iv = np.sqrt(np.maximum(fit.w(g["k"].to_numpy()), 0) / T)
    return iv, 100 * (iv - g["iv_mid"].to_numpy())


def main():
    q = pd.read_csv(ROOT / "results" / "stage1_total_variance.csv")
    rng = np.random.default_rng(42)
    rows, comp, fitted, fits = [], [], [], {}

    for exp, g in q.groupby("expiry"):
        T = g["T"].iloc[0]
        k, w, wt = g["k"].to_numpy(), g["w_mid"].to_numpy(), weights(g)
        t0 = time.perf_counter()
        fit, info = calibrate_quasi_explicit(k, w, wt)
        secs = time.perf_counter() - t0
        fits[exp] = fit
        iv, err = vol_errors(fit, g)
        theta = float(np.interp(0.0, k, w))
        core = np.abs(k / np.sqrt(theta)) <= 2
        inside = (iv >= g["iv_bid"]) & (iv <= g["iv_ask"])
        half = 50 * (g["iv_ask"] - g["iv_bid"]).to_numpy()
        left, right = fit.wing_slopes()
        rows.append({
            "expiry": exp, "days": round(T * 365), "quotes": len(g),
            **{p: round(v, 5) for p, v in fit.as_dict().items()},
            "ATM_vol_%": round(100 * np.sqrt(fit.w(0.0) / T), 3),
            "min_total_var": round(fit.min_variance(), 6),
            "left_wing_slope": round(left, 4), "right_wing_slope": round(right, 4),
            "valid_svi": fit.is_valid(),
            "rmse_volpts": round(np.sqrt(np.mean(err**2)), 3),
            "rmse_core_volpts": round(np.sqrt(np.mean(err[core] ** 2)), 3),
            "rmse_wings_volpts": round(np.sqrt(np.mean(err[~core] ** 2)), 3),
            "max_abs_volpts": round(np.abs(err).max(), 3),
            "median_half_spread_volpts": round(np.median(half), 3),
            "within_half_spread_%": round(100 * np.mean(np.abs(err) <= half), 1),
            "seconds": round(secs, 2),
        })
        fitted.append(g.assign(iv_svi=iv, err_volpts=err, inside_bidask=inside, core=core))

        # Method comparison
        free, finfo = calibrate_quasi_explicit(k, w, wt, vertex_in_data=False)
        best_direct, objs = None, []
        for _ in range(N_STARTS):
            x0 = (rng.uniform(-0.05, 0.05), rng.uniform(0.01, 1), rng.uniform(-0.95, 0.95),
                  rng.uniform(k.min(), k.max()), rng.uniform(0.01, 1))
            d, dinfo = calibrate_direct(k, w, wt, x0)
            objs.append(dinfo["objective"])
            if best_direct is None or dinfo["objective"] < best_direct[1]:
                best_direct = (d, dinfo["objective"])
        for name, f, obj in [("quasi-explicit, vertex in data", fit, info["objective"]),
                             ("quasi-explicit, vertex free", free, finfo["objective"]),
                             ("direct 5-param, box bounds (best of 20)", *best_direct)]:
            _, e = vol_errors(f, g)
            comp.append({"expiry": exp, "method": name, "objective": round(obj, 2),
                         "rmse_volpts": round(np.sqrt(np.mean(e**2)), 3),
                         "rho": round(f.rho, 3), "m": round(f.m, 3),
                         "right_wing_slope": round(f.wing_slopes()[1], 3),
                         "valid_svi": f.is_valid()})
        comp[-1]["direct_starts_within_1%_of_best"] = round(
            100 * np.mean(np.array(objs) <= 1.01 * best_direct[1]), 0)

    params = pd.DataFrame(rows)
    comp = pd.DataFrame(comp)
    fitted = pd.concat(fitted)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(params.to_string(index=False))
    print()
    print(comp.to_string(index=False))
    allq = fitted
    print(f"\nAll {len(allq)} quotes: RMSE {np.sqrt(np.mean(allq.err_volpts**2)):.3f} vol pts, "
          f"core {np.sqrt(np.mean(allq.err_volpts[allq.core]**2)):.3f}, "
          f"wings {np.sqrt(np.mean(allq.err_volpts[~allq.core]**2)):.3f}; "
          f"{100*allq.inside_bidask.mean():.1f}% of fitted vols inside bid-ask")

    out = ROOT / "results"
    params.to_csv(out / "stage2_svi_params.csv", index=False)
    comp.to_csv(out / "stage2_method_comparison.csv", index=False)
    fitted[["expiry", "T", "type", "strike", "k", "iv_bid", "iv_mid", "iv_ask", "iv_svi",
            "err_volpts", "inside_bidask", "core"]].to_csv(out / "stage2_svi_fits.csv", index=False)

    # Chart 1: the seven fits, with the SVI curve extended past the last quote (dashed)
    fig, axs = plt.subplots(2, 4, figsize=(15, 7))
    for ax, (exp, g) in zip(axs.flat, fitted.groupby("expiry")):
        f, T = fits[exp], g["T"].iloc[0]
        kk = np.linspace(g["k"].min(), g["k"].max(), 300)
        ext = np.linspace(g["k"].max(), g["k"].max() + 0.15, 50)
        ax.plot(g["k"], 100 * g["iv_mid"], ".", ms=2.5, color="grey", label="market mid")
        ax.plot(kk, 100 * np.sqrt(f.w(kk) / T), color="tab:red", lw=1.3, label="SVI")
        ax.plot(ext, 100 * np.sqrt(f.w(ext) / T), color="tab:red", lw=1, ls="--",
                label="SVI beyond last quote")
        r = params.set_index("expiry").loc[exp]
        ax.set_title(f"{exp} ({r['days']}d): RMSE {r['rmse_volpts']:.2f} vol pts", fontsize=9)
        ax.set_xlabel("k = ln(K/F)", fontsize=8)
        ax.tick_params(labelsize=7)
    axs[0, 0].set_ylabel("implied vol, %")
    axs[1, 0].set_ylabel("implied vol, %")
    axs[0, 0].legend(frameon=False, fontsize=7)
    ax = axs[1, 3]
    x = np.arange(len(params))
    ax.bar(x - 0.2, params["rmse_volpts"], 0.4, label="SVI RMSE")
    ax.bar(x + 0.2, params["median_half_spread_volpts"], 0.4, label="median half bid-ask")
    ax.set_xticks(x, [f"{d}d" for d in params["days"]], fontsize=7)
    ax.set_ylabel("vol points")
    ax.set_title("Fit error vs quote noise", fontsize=9)
    ax.legend(frameon=False, fontsize=7)
    fig.suptitle("Raw SVI, one fit per expiry: SPX, 11 Dec 2026 close", fontsize=11)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "stage2_svi_fits.png", dpi=150)

    # Chart 2: residuals against the bid-ask band, plus what constraints buy you
    fig, axs = plt.subplots(2, 4, figsize=(15, 7))
    for ax, (exp, g) in zip(axs.flat, fitted.groupby("expiry")):
        ax.fill_between(g["k"], 100 * (g["iv_bid"] - g["iv_mid"]), 100 * (g["iv_ask"] - g["iv_mid"]),
                        color="tab:blue", alpha=0.25, lw=0, label="bid-ask around mid")
        ax.plot(g["k"], g["err_volpts"], ".", ms=2.5, color="black", label="SVI − mid")
        ax.axhline(0, color="grey", lw=0.6)
        ax.set_title(f"{exp}", fontsize=9)
        ax.set_xlabel("k", fontsize=8)
        ax.tick_params(labelsize=7)
    axs[0, 0].set_ylabel("vol points")
    axs[1, 0].set_ylabel("vol points")
    axs[0, 0].legend(frameon=False, fontsize=7)
    ax = axs[1, 3]
    exp = "2027-04-16"
    g = fitted[fitted["expiry"] == exp]
    T = g["T"].iloc[0]
    g1 = q[q["expiry"] == exp]
    free, _ = calibrate_quasi_explicit(g1["k"], g1["w_mid"], weights(g1), vertex_in_data=False)
    kk = np.linspace(g1["k"].min(), 0.6, 300)
    ax.plot(g1["k"], 100 * g1["iv_mid"], ".", ms=2.5, color="grey", label="market mid")
    ax.plot(kk, 100 * np.sqrt(fits[exp].w(kk) / T), color="tab:red", lw=1.3, label="vertex in data")
    ax.plot(kk, 100 * np.sqrt(free.w(kk) / T), color="tab:purple", lw=1.3, ls="--", label="vertex free")
    ax.axvline(g1["k"].max(), color="grey", lw=0.6, ls=":")
    ax.set_xlim(-0.3, 0.6)
    ax.set_ylim(10, 40)
    ax.set_title(f"{exp}: same data, different call wing", fontsize=9)
    ax.set_xlabel("k", fontsize=8)
    ax.legend(frameon=False, fontsize=7)
    fig.suptitle("SVI residuals (model − mid) against the bid-ask band", fontsize=11)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "stage2_svi_residuals.png", dpi=150)


if __name__ == "__main__":
    main()
