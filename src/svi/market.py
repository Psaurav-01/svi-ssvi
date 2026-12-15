"""Clean an option-chain snapshot and read forwards out of put-call parity.

Carried over from Project 1 (derivative-pricing, src/pricing/market.py) so this repo
stands alone. Only the European (SPX) parts are kept.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Quotes in the snapshot are Friday 11 Dec 2026 closing quotes (16:00 New York = 21:00 UTC).
DEFAULT_VALUATION = pd.Timestamp("2026-12-11 21:00")


def _strike_arbitrage(g: pd.DataFrame, kind: str) -> pd.Series:
    """Reason each quote is dropped for static arbitrage in strike ('' = kept).

    Both tests hold for American as well as European options, because they only compare
    options with the same expiry and exercise style (Merton 1973):
      * monotone: C(K1) >= C(K2) and P(K1) <= P(K2) for K1 < K2.
        Traded version: a call at a higher strike cannot be BID above the ASK of a
        lower strike (you would sell it, buy the lower one, and never lose).
      * convex: C(K2) <= w C(K1) + (1-w) C(K3), w = (K3-K2)/(K3-K1), same for puts.
        Traded version: the BID of the middle strike cannot exceed the weighted ASKs of
        its neighbours (a butterfly you are paid to own).
    Repeatedly drop the quote with the largest violation until none are left.
    """
    g = g.sort_values("strike")
    K = g["strike"].to_numpy(float)
    bid, ask = g["bid"].to_numpy(float), g["ask"].to_numpy(float)
    keep = np.ones(len(K), bool)
    reason = np.array([""] * len(K), dtype=object)
    while keep.sum() >= 3:
        idx = np.flatnonzero(keep)
        k, bd, ak = K[idx], bid[idx], ask[idx]
        mono = bd[1:] - ak[:-1] if kind == "call" else bd[:-1] - ak[1:]
        w = (k[2:] - k[1:-1]) / (k[2:] - k[:-2])
        cvx = bd[1:-1] - (w * ak[:-2] + (1 - w) * ak[2:])
        if (mono <= 0).all() and (cvx <= 0).all():
            break
        s_mono = np.zeros(len(k))
        m = np.maximum(mono, 0)
        s_mono[:-1] += m
        s_mono[1:] += m
        s_cvx = np.zeros(len(k))
        s_cvx[1:-1] = np.maximum(cvx, 0)
        j = int(np.argmax(s_mono + s_cvx))
        keep[idx[j]] = False
        reason[idx[j]] = "not monotone in strike" if s_mono[j] >= s_cvx[j] else "not convex in strike"
    return pd.Series(reason, index=g.index)


def _calendar_arbitrage(g: pd.DataFrame) -> pd.Series:
    """Reason each quote is dropped for calendar arbitrage ('' = kept). American only.

    Same strike and type: an American option with a longer expiry can do everything the
    shorter one can, so it is worth at least as much, dividends or not.
    Traded version: the BID of the shorter expiry cannot exceed the ASK of the longer one
    (sell the short-dated, buy the long-dated, and you can never lose).
    For European options this rule can fail (e.g. deep ITM puts, dividends), so the
    European calendar check is done on total implied variance instead
    (see surface.calendar_violations).
    """
    g = g.sort_values("expiry")
    bid, ask = g["bid"].to_numpy(float), g["ask"].to_numpy(float)
    keep = np.ones(len(g), bool)
    reason = np.array([""] * len(g), dtype=object)
    while keep.sum() >= 2:
        idx = np.flatnonzero(keep)
        v = bid[idx][:-1] - ask[idx][1:]
        if (v <= 0).all():
            break
        j = int(np.argmax(v))
        # drop whichever side of the pair looks off: the one further from its strike's median
        pair = idx[[j, j + 1]]
        mids = 0.5 * (bid + ask)
        drop = pair[0] if bid[pair[0]] - np.median(mids[idx]) > np.median(mids[idx]) - ask[pair[1]] else pair[1]
        keep[drop] = False
        reason[drop] = "calendar: shorter expiry bid above longer ask"
    return pd.Series(reason, index=g.index)


def clean_chain(chain: pd.DataFrame, valuation=DEFAULT_VALUATION, max_rel_spread=0.25,
                log: list | None = None, name: str = "", floor=None,
                calendar: bool = False, return_dropped: bool = False):
    """Clean an option chain and add mid and year fraction T.

    Steps, in order (counts appended to `log` if given):
      1. bid > 0
      2. ask > bid (no crossed or locked quotes)
      3. relative spread (ask - bid) / mid <= max_rel_spread
      4. T > 0
      5. lower bound (only if `floor` is given): ASK >= the no-arbitrage floor, else you
         could buy the option for less than it is guaranteed to be worth. `floor` is a
         function of the chain, see american_floor and european_floor. 1-cent tolerance.
      6. monotone and convex in strike, per expiry and type (see _strike_arbitrage)
      7. calendar (only if `calendar`, for American chains): at the same strike, a longer
         expiry is worth at least a shorter one (see _calendar_arbitrage)
    A `stale` flag marks contracts whose last trade was before the valuation date;
    their bid and ask can still be live, so they are flagged, not dropped.

    Expiry is taken as 16:00 New York (21:00 UTC) on the expiry date and T is in
    calendar days / 365, matching how r and sigma are annualised.
    """
    df = chain.copy()
    df["reason"] = ""
    expiry_time = pd.to_datetime(df["expiry"]) + pd.Timedelta(hours=21)
    df["T"] = (expiry_time - valuation).dt.total_seconds() / (365 * 24 * 3600)
    df["mid"] = 0.5 * (df["bid"] + df["ask"])
    df["rel_spread"] = (df["ask"] - df["bid"]) / df["mid"]

    def drop(mask, why):
        df.loc[mask & (df["reason"] == ""), "reason"] = why

    drop(~(df["bid"] > 0), "bid = 0")
    drop(~(df["ask"] > df["bid"]), "ask <= bid")
    drop(~(df["rel_spread"] <= max_rel_spread), f"spread > {max_rel_spread:.0%} of mid")
    drop(~(df["T"] > 0), "expired")
    if floor is not None:
        df["floor"] = floor(df)
        drop(df["ask"] < df["floor"] - 0.01, "ask below no-arbitrage floor")
    live = df[df["reason"] == ""]
    strike_reason = pd.concat([_strike_arbitrage(g, kind)
                               for (_, kind), g in live.groupby(["expiry", "type"])])
    df.loc[strike_reason.index, "reason"] = strike_reason
    if calendar:
        live = df[df["reason"] == ""]
        cal = pd.concat([_calendar_arbitrage(g) for _, g in live.groupby(["type", "strike"])])
        df.loc[cal.index, "reason"] = cal

    order = ["bid = 0", "ask <= bid", f"spread > {max_rel_spread:.0%} of mid", "expired",
             "ask below no-arbitrage floor", "not monotone in strike", "not convex in strike",
             "calendar: shorter expiry bid above longer ask"]
    clean = df[df["reason"] == ""].drop(columns="reason")
    last = pd.to_datetime(clean["lastTradeDate"], utc=True).dt.tz_localize(None)
    clean["stale"] = last.dt.normalize() < valuation.normalize()
    if log is not None:
        log.append({"chain": name, "step": "raw quotes", "removed": None, "rows_left": len(df)})
        left = len(df)
        for why in order:
            n = int((df["reason"] == why).sum())
            if (why == "ask below no-arbitrage floor" and floor is None) or \
               (why.startswith("calendar") and not calendar):
                continue
            left -= n
            log.append({"chain": name, "step": why, "removed": n, "rows_left": left})
        log.append({"chain": name, "step": "flag only: last trade before valuation day",
                    "removed": 0, "rows_left": int(clean["stale"].sum())})
    clean = clean.reset_index(drop=True)
    if return_dropped:
        return clean, df[df["reason"] != ""].copy()
    return clean


def american_floor(spot_low: float, spot_high: float):
    """American lower bound = intrinsic value, since you can exercise now.

    The spot at quote time is uncertain (the close and the level implied by the quotes
    differ), so use the conservative end: calls >= max(spot_low - K, 0),
    puts >= max(K - spot_high, 0).
    """
    def f(df):
        call = df["type"] == "call"
        return np.where(call, np.maximum(spot_low - df["strike"], 0.0),
                        np.maximum(df["strike"] - spot_high, 0.0))
    return f


def european_floor(forwards: pd.DataFrame):
    """European lower bound from the parity forward: C >= DF (F - K)+, P >= DF (K - F)+.

    This is the discounted intrinsic value: no early exercise, so only the forward counts.
    """
    fw = forwards.set_index("expiry")

    def f(df):
        F = df["expiry"].map(fw["forward"])
        DF = df["expiry"].map(fw["DF"])
        sign = np.where(df["type"] == "call", 1.0, -1.0)
        out = DF * np.maximum(sign * (F - df["strike"]), 0.0)
        return out.fillna(0.0)  # expiries with no parity fit: no floor test
    return f


def clean_european(chain, spot, r, log=None, name="", max_rel_spread=0.25, return_dropped=False):
    """Two passes for a European chain: clean, fit parity forwards, then re-clean with the floor."""
    first = clean_chain(chain, max_rel_spread=max_rel_spread)
    fwd = parity_forwards(first, spot, r)
    return clean_chain(chain, max_rel_spread=max_rel_spread, log=log, name=name,
                       floor=european_floor(fwd), return_dropped=return_dropped)


def parity_forwards(df: pd.DataFrame, spot: float, r: float, band=0.10) -> pd.DataFrame:
    """For each expiry, fit C - P = DF*F - DF*K across strikes near the money.

    The slope gives the market discount factor DF and the intercept gives DF*F, so
    the implied forward and dividend yield come straight from quotes with no model.
    """
    rows = []
    for exp, g in df.groupby("expiry"):
        c = g[g["type"] == "call"].set_index("strike")["mid"]
        p = g[g["type"] == "put"].set_index("strike")["mid"]
        both = c.index.intersection(p.index)
        both = both[np.abs(both / spot - 1) <= band]
        if len(both) < 10:
            continue
        K = both.to_numpy(float)
        y = (c[both] - p[both]).to_numpy(float)
        # Weekend snapshots carry some stale quotes: refit after dropping outliers
        # (residual > 4 x robust sigma) until nothing more is dropped.
        keep = np.ones(len(K), bool)
        for _ in range(5):
            slope, intercept = np.polyfit(K[keep], y[keep], 1)
            res = y - (intercept + slope * K)
            mad = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep])))
            new_keep = np.abs(res) <= max(4 * mad, 0.05)
            if new_keep.sum() < 5 or (new_keep == keep).all():
                break
            keep = new_keep
        K, y = K[keep], y[keep]
        DF = -slope
        F = intercept / DF
        T = g["T"].iloc[0]
        resid = y - (intercept + slope * K)
        rows.append({
            "expiry": exp, "T": T, "n_strikes": len(K),
            "forward": F, "DF": DF,
            "implied_rate": -np.log(DF) / T,
            "implied_div_yield": r - np.log(F / spot) / T,
            "parity_rmse": float(np.sqrt(np.mean(resid**2))),
        })
    return pd.DataFrame(rows)
