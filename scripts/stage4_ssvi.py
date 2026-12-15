"""Stage 4: SSVI, and an arbitrage-free SVI surface built from it.

Input: results/stage1_total_variance.csv (1,233 OTM SPX quotes, 7 expiries, Yahoo Finance,
11 Dec 2026 close) and results/stage2_svi_params.csv. Same quotes and same weights as Stage 2
(1 / bid-ask width in total variance, floored at the expiry median). No quote is dropped.

1. SSVI (Gatheral-Jacquier 2014), power-law phi: 10 parameters for the whole surface
   (rho, eta, gamma + 7 ATM total variances theta). Arbitrage-free by theorem.
2. Why it fits SPX worse: an SSVI slice can never dip below theta * (1 - rho^2).
3. Gatheral-Jacquier section 5 recipe: refit raw SVI expiry by expiry, shortest first,
   starting from the SSVI slice (and from the Stage 2 fit; keep the better), with penalties
   that forbid butterfly arbitrage (g >= 1e-4) and calendar crossings on k in [-3, 3], and
   wing slopes that are <= 2 and do not decrease with maturity.
4. Check all three surfaces with the Stage 3 tests on a fine grid, k in [-3, 3].

Run: python scripts/stage4_ssvi.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from svi import ssvi
from svi.arbitrage import butterfly_report, calendar_report
from svi.svi import SVI, calibrate_arbitrage_free

ROOT = Path(__file__).resolve().parents[1]
K_FINE = np.linspace(-3.0, 3.0, 60001)


def weights(q):
    spread = q["w_ask"] - q["w_bid"]
    return 1 / np.maximum(spread, spread.groupby(q["expiry"]).transform("median"))


def check_surface(slices):
    """Stage 3 tests on k in [-3, 3]: (#slices with g < 0, #neighbour pairs crossing)."""
    fly = sum(butterfly_report(s, K_FINE)["bad"].any() for s in slices)
    cal = sum(calendar_report(a, b, K_FINE)["bad"].any() for a, b in zip(slices[:-1], slices[1:]))
    return int(fly), int(cal)


def main():
    q = pd.read_csv(ROOT / "results" / "stage1_total_variance.csv")
    p2 = pd.read_csv(ROOT / "results" / "stage2_svi_params.csv").set_index("expiry")
    wt = weights(q)
    exps = list(q.groupby("expiry")["T"].first().sort_values().index)
    days = p2["days"]

    # 1. SSVI
    model, info = ssvi.calibrate(q, wt)
    cond = model.conditions()
    print(f"SSVI: rho {model.rho:.4f}, eta {model.eta:.4f}, gamma {model.gamma:.4f}")
    for c, v in cond.items():
        print(f"   {c}: {v}")

    # 3. arbitrage-free SVI, shortest expiry first
    stage2 = [SVI(*p2.loc[e, ["a", "b", "rho", "m", "sigma"]]) for e in exps]
    ssvi_slices = [model.slice(i) for i in range(len(exps))]
    af, prev, af_rows = [], None, []
    for i, e in enumerate(exps):
        g = q[q["expiry"] == e]
        cands = [calibrate_arbitrage_free(g["k"], g["w_mid"], wt.loc[g.index], s, prev) + (name,)
                 for s, name in ((ssvi_slices[i], "SSVI slice"), (stage2[i], "Stage 2 fit"))]
        f, inf, start = min(cands, key=lambda c: c[1]["objective"])
        af.append(f)
        prev = f
        af_rows.append({"expiry": e, "days": days[e], **{p: round(v, 6) for p, v in f.as_dict().items()},
                        "left_wing_slope": round(f.wing_slopes()[0], 4),
                        "right_wing_slope": round(f.wing_slopes()[1], 4),
                        "best_start": start, "max_constraint_violation": inf["max_violation"]})

    # Fit quality, per expiry and method
    rows, fitted = [], []
    for i, e in enumerate(exps):
        g = q[q["expiry"] == e]
        T, k = g["T"].iloc[0], g["k"].to_numpy()
        theta_mkt = float(np.interp(0.0, k, g["w_mid"]))
        row = {"expiry": e, "days": days[e]}
        for name, sl in (("SVI", stage2[i]), ("SSVI", ssvi_slices[i]), ("arbfree_SVI", af[i])):
            iv = np.sqrt(np.maximum(sl.w(k), 0) / T)
            err = 100 * (iv - g["iv_mid"].to_numpy())
            row[f"{name}_rmse"] = round(np.sqrt(np.mean(err**2)), 3)
            row[f"{name}_max"] = round(np.abs(err).max(), 2)
            fitted.append(pd.DataFrame({"expiry": e, "method": name, "k": k, "iv_fit": iv,
                                        "iv_mid": g["iv_mid"].to_numpy(), "err_volpts": err}))
        # 2. the SSVI floor: min w / theta in the market vs 1 - rho^2 in SSVI
        row["market_min_w_over_theta"] = round(float(g["w_mid"].min()) / theta_mkt, 3)
        row["SSVI_floor_1_minus_rho2"] = round(1 - model.rho**2, 3)
        rows.append(row)
    comp = pd.DataFrame(rows)
    fitted = pd.concat(fitted)

    summary = []
    for name, sl, npar in (("SVI per expiry (Stage 2)", stage2, 35),
                           ("SSVI, power-law phi", ssvi_slices, 10),
                           ("arbitrage-free SVI (penalised refit)", af, 35)):
        key = {"SVI per expiry (Stage 2)": "SVI", "SSVI, power-law phi": "SSVI",
               "arbitrage-free SVI (penalised refit)": "arbfree_SVI"}[name]
        e = fitted[fitted["method"] == key]["err_volpts"]
        fly, cal = check_surface(sl)
        summary.append({"surface": name, "parameters": npar,
                        "rmse_volpts": round(np.sqrt(np.mean(e**2)), 3),
                        "max_abs_volpts": round(e.abs().max(), 2),
                        "expiries_with_butterfly_arb": f"{fly} of 7",
                        "expiry_pairs_with_calendar_arb": f"{cal} of 6"})
    summary = pd.DataFrame(summary)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print()
    print(comp.to_string(index=False))
    print()
    print(pd.DataFrame(af_rows).to_string(index=False))
    print("\nAll 1,233 quotes, arbitrage checked on k in [-3, 3] (60,001 points):")
    print(summary.to_string(index=False))

    out = ROOT / "results"
    pd.DataFrame([{"rho": model.rho, "eta": model.eta, "gamma": model.gamma,
                   **{f"theta_{e}": th for e, th in zip(exps, model.thetas)}, **cond}]
                 ).T.rename(columns={0: "value"}).to_csv(out / "stage4_ssvi_params.csv")
    pd.DataFrame(af_rows).to_csv(out / "stage4_arbfree_svi_params.csv", index=False)
    comp.to_csv(out / "stage4_fit_by_expiry.csv", index=False)
    summary.to_csv(out / "stage4_summary.csv", index=False)

    # Chart 1: smiles, SVI vs SSVI vs arbitrage-free SVI
    fig, axs = plt.subplots(2, 4, figsize=(15, 7))
    styles = {"SVI": ("tab:grey", ":", "SVI per expiry (Stage 2)"),
              "SSVI": ("tab:orange", "--", "SSVI (10 params)"),
              "arbfree_SVI": ("tab:red", "-", "arbitrage-free SVI")}
    for ax, (i, e) in zip(axs.flat, enumerate(exps)):
        g = q[q["expiry"] == e]
        T = g["T"].iloc[0]
        kk = np.linspace(g["k"].min(), g["k"].max() + 0.1, 300)
        ax.plot(g["k"], 100 * g["iv_mid"], ".", ms=2.5, color="black", label="market mid")
        for name, sl in (("SVI", stage2[i]), ("SSVI", ssvi_slices[i]), ("arbfree_SVI", af[i])):
            c, ls, lab = styles[name]
            ax.plot(kk, 100 * np.sqrt(np.maximum(sl.w(kk), 0) / T), color=c, ls=ls, lw=1.2, label=lab)
        ax.axvline(g["k"].max(), color="grey", lw=0.5, ls=":")
        r = comp.set_index("expiry").loc[e]
        ax.set_title(f"{e} ({days[e]}d): SSVI {r['SSVI_rmse']:.2f}, arb-free {r['arbfree_SVI_rmse']:.2f}",
                     fontsize=8.5)
        ax.tick_params(labelsize=7)
        ax.set_xlabel("k", fontsize=8)
    axs[0, 0].legend(frameon=False, fontsize=7)
    axs[0, 0].set_ylabel("implied vol, %")
    axs[1, 0].set_ylabel("implied vol, %")
    ax = axs[1, 3]
    x = np.arange(len(comp))
    for j, (name, (c, _, lab)) in enumerate(styles.items()):
        ax.bar(x + (j - 1) * 0.27, comp[f"{name}_rmse"], 0.27, color=c, label=lab)
    ax.set_xticks(x, [f"{d}d" for d in comp["days"]], fontsize=7)
    ax.set_ylabel("RMSE, vol points")
    ax.set_title("Fit error by expiry", fontsize=9)
    ax.legend(frameon=False, fontsize=7)
    fig.suptitle("SPX 11 Dec 2026: SSVI is arbitrage-free but too rigid; "
                 "penalised SVI refit keeps both (RMSE in vol points)", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "stage4_ssvi_vs_svi.png", dpi=150)

    # Chart 2: the final surface: total variance never crosses, density never negative
    cmap = plt.get_cmap("viridis")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    kk = np.linspace(-1.5, 1.0, 2001)
    for i, e in enumerate(exps):
        a1.plot(kk, af[i].w(kk), color=cmap(i / 6), lw=1.2, label=f"{days[e]}d")
        a2.plot(kk, butterfly_report(af[i], kk)["g"], color=cmap(i / 6), lw=1.2)
    a1.set_xlabel("k = ln(K/F)")
    a1.set_ylabel("total variance w")
    a1.set_title("Arbitrage-free SVI: curves stack everywhere (k from −1.5 to 1)")
    a1.legend(frameon=False, fontsize=7)
    a2.axhline(0, color="black", lw=0.8)
    a2.set_ylim(-0.05, 0.4)
    a2.set_xlabel("k = ln(K/F)")
    a2.set_ylabel("Durrleman g(k)")
    a2.set_title("…and g(k) ≥ 0: no negative density (compare Stage 3)")
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "stage4_arbfree_surface.png", dpi=150)


if __name__ == "__main__":
    main()
