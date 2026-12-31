"""
features_price.py
Price and volume features computed strictly from information up to day t.

Every rolling window is trailing (centre=False) and every feature is shifted
so that the row for day t uses only closes up to and including t.  The
helper `assert_no_lookahead` re-computes the features on a truncated series
and checks they are identical, which is the strongest test that no future
value leaks in.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PRICE_FEATURES = [
    "ret_1", "ret_5", "ret_20", "vol_20", "vol_ratio_5_20",
    "rsi_14", "dist_ma_20", "volume_z_20", "hl_range",
]


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def price_features_one(g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values("Date").copy()
    c = g["Close"]
    r = c.pct_change()
    f = pd.DataFrame(index=g.index)
    f["ret_1"] = r
    f["ret_5"] = c.pct_change(5)
    f["ret_20"] = c.pct_change(20)
    f["vol_20"] = r.rolling(20, min_periods=10).std()
    f["vol_ratio_5_20"] = r.rolling(5, min_periods=3).std() / f["vol_20"]
    f["rsi_14"] = _rsi(c)
    f["dist_ma_20"] = c / c.rolling(20, min_periods=10).mean() - 1
    if "Volume" in g.columns:
        v = np.log1p(g["Volume"].astype(float))
        f["volume_z_20"] = (v - v.rolling(20, min_periods=10).mean()) / v.rolling(20, min_periods=10).std()
    else:
        f["volume_z_20"] = np.nan
    if {"High", "Low"} <= set(g.columns):
        f["hl_range"] = (g["High"] - g["Low"]) / c
    else:
        f["hl_range"] = np.nan
    return f


def add_price_features(prices: pd.DataFrame, ticker_col="ticker") -> pd.DataFrame:
    p = prices.copy()
    p["Date"] = pd.to_datetime(p["Date"]).dt.normalize()
    feats = p.groupby(ticker_col, group_keys=False).apply(price_features_one)
    return p.join(feats)


def assert_no_lookahead(prices: pd.DataFrame, ticker_col="ticker", n_checks: int = 5,
                        seed: int = 0) -> dict:
    """
    Truncate each series at random dates and confirm the feature values on the
    last kept day are unchanged.  Any difference means a feature used the future.
    """
    rng = np.random.default_rng(seed)
    full = add_price_features(prices, ticker_col)
    failures = []
    for t, g in prices.groupby(ticker_col):
        g = g.sort_values("Date")
        if len(g) < 60:
            continue
        for cut in rng.integers(40, len(g) - 1, size=n_checks):
            trunc = g.iloc[: cut + 1]
            f_trunc = price_features_one(trunc.assign(Date=pd.to_datetime(trunc["Date"]))).iloc[-1]
            f_full = full.loc[trunc.index[-1], PRICE_FEATURES]
            diff = (f_trunc[PRICE_FEATURES] - f_full).abs().max()
            if np.isfinite(diff) and diff > 1e-9:
                failures.append({"ticker": t, "row": int(trunc.index[-1]), "max_diff": float(diff)})
    return {"passed": not failures, "failures": failures[:10]}
