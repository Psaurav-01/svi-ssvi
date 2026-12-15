"""Stage 1: turn a cleaned SPX chain into the data SVI fits, total implied variance w(k)
per expiry, with a bid and an ask total variance around every mid.

Coordinates
    k = ln(K / F_T)          log-moneyness against the parity forward of that expiry
    w = sigma_imp^2 * T      total implied variance
Only out-of-the-money quotes are used (puts for K < F, calls for K >= F): they are the
liquid side, and their prices are pure time value, so the implied vol is not swamped by
intrinsic value.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from svi import black76, market

STAMP = "2026-12-14"


def load_snapshot(raw_dir: str | Path, stamp: str = STAMP) -> dict:
    raw_dir = Path(raw_dir)
    meta = json.loads((raw_dir / f"snapshot_{stamp}.json").read_text())
    meta["chain"] = pd.read_csv(raw_dir / meta["files"]["SPX"])
    meta["history_df"] = pd.read_csv(raw_dir / meta["history"]["file"], parse_dates=["date"])
    return meta


def total_variance_table(chain: pd.DataFrame, spot: float, r: float, max_rel_spread=0.25,
                         min_mid=0.10, log: list | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean the chain, get parity forwards, and invert mid, bid and ask into total variance.

    Returns (quotes, forwards). quotes has one row per OTM option:
      expiry, T, type, strike, forward, DF, k, bid, ask, mid,
      w_mid, w_bid, w_ask, iv_mid, iv_bid, iv_ask, vega_w
    """
    clean = market.clean_european(chain, spot, r, log=log, name="SPX", max_rel_spread=max_rel_spread)
    fwd = market.parity_forwards(clean, spot, r)
    df = clean.merge(fwd[["expiry", "forward", "DF"]], on="expiry")  # expiries with no forward drop out
    n_no_fwd = len(clean) - len(df)
    df["k"] = np.log(df["strike"] / df["forward"])
    otm = ((df["type"] == "put") & (df["k"] < 0)) | ((df["type"] == "call") & (df["k"] >= 0))
    n_itm = int((~otm).sum())
    df = df[otm].copy()
    n_tiny = int((df["mid"] < min_mid).sum())
    df = df[df["mid"] >= min_mid].copy()

    for col in ("mid", "bid", "ask"):
        df[f"w_{col}"] = [black76.implied_total_variance(p, F, K, D, o)
                          for p, F, K, D, o in zip(df[col], df["forward"], df["strike"],
                                                   df["DF"], df["type"])]
    n_nan = int(df["w_mid"].isna().sum())
    df = df[df["w_mid"].notna()].copy()
    for col in ("mid", "bid", "ask"):
        df[f"iv_{col}"] = np.sqrt(df[f"w_{col}"] / df["T"])
    df["vega_w"] = black76.vega_w(df["forward"], df["strike"], df["DF"], df["w_mid"])

    if log is not None:
        left = len(clean)
        for step, n in [("expiry has no parity forward (< 10 strike pairs)", n_no_fwd),
                        ("in-the-money side (keep OTM only)", n_itm),
                        (f"mid below {min_mid:.2f} index points", n_tiny),
                        ("mid outside Black-76 price bounds", n_nan)]:
            left -= n
            log.append({"chain": "SPX", "step": step, "removed": n, "rows_left": left})

    cols = ["expiry", "T", "type", "strike", "forward", "DF", "k", "bid", "ask", "mid",
            "w_mid", "w_bid", "w_ask", "iv_mid", "iv_bid", "iv_ask", "vega_w"]
    return df[cols].sort_values(["T", "k"]).reset_index(drop=True), fwd


def calendar_check(quotes: pd.DataFrame, n_grid: int = 41) -> pd.DataFrame:
    """Total variance must not fall with maturity at fixed k (no calendar arbitrage).

    For each pair of neighbouring expiries, on a k grid covering both smiles, interpolate
    w linearly in k and record:
      gap_mid   = w_short(mid) - w_long(mid)         > 0 means the mids cross
      gap_trade = w_short(bid) - w_long(ask)         > 0 means you could actually trade it
    A crossing of the mids that disappears once you pay the bid-ask spread is noise, not
    a money machine.
    """
    rows = []
    exps = quotes.groupby("expiry")["T"].first().sort_values()
    for (e1, T1), (e2, T2) in zip(exps.items(), list(exps.items())[1:]):
        a = quotes[quotes["expiry"] == e1]
        b = quotes[quotes["expiry"] == e2]
        lo, hi = max(a["k"].min(), b["k"].min()), min(a["k"].max(), b["k"].max())
        for k in np.linspace(lo, hi, n_grid):
            wa = {c: np.interp(k, a["k"], a[c]) for c in ("w_mid", "w_bid")}
            wb = {c: np.interp(k, b["k"], b[c]) for c in ("w_mid", "w_ask")}
            rows.append({"short": e1, "long": e2, "k": k,
                         "gap_mid": wa["w_mid"] - wb["w_mid"],
                         "gap_trade": wa["w_bid"] - wb["w_ask"]})
    return pd.DataFrame(rows)
