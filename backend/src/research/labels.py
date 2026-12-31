"""
labels.py
Targets derived from prices, never from the text.

The default target is the sign of the next-day *excess* return of a stock over
the market index, so that a model cannot score well by predicting the market's
drift.  A dead zone removes days whose move is smaller than a threshold, which
are dominated by noise and bid-ask bounce.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


def make_returns(prices: pd.DataFrame, date_col="Date", ticker_col="ticker",
                 close_col="Close") -> pd.DataFrame:
    p = prices[[date_col, ticker_col, close_col]].copy()
    p[date_col] = pd.to_datetime(p[date_col]).dt.normalize()
    p = p.sort_values([ticker_col, date_col]).drop_duplicates([ticker_col, date_col])
    p["ret"] = p.groupby(ticker_col)[close_col].pct_change()
    # Forward return: close(t) -> close(t+1), known only after t+1.
    p["fwd_ret"] = p.groupby(ticker_col)["ret"].shift(-1)
    return p


def add_targets(df: pd.DataFrame, market: Optional[pd.DataFrame] = None,
                date_col="Date", dead_zone: float = 0.0) -> pd.DataFrame:
    """
    df must hold fwd_ret.  market (optional) holds date_col and mkt_fwd_ret.
    Adds fwd_excess, y (1 up, 0 down) and keep (False inside the dead zone).
    """
    out = df.copy()
    if market is not None and "mkt_fwd_ret" in market.columns:
        out = out.merge(market[[date_col, "mkt_fwd_ret"]], on=date_col, how="left")
        out["fwd_excess"] = out["fwd_ret"] - out["mkt_fwd_ret"].fillna(0.0)
    else:
        # Fallback market proxy: equal-weight cross-sectional mean of the universe.
        cs = out.groupby(date_col)["fwd_ret"].transform("mean")
        out["fwd_excess"] = out["fwd_ret"] - cs
    out["y"] = (out["fwd_excess"] > 0).astype(int)
    out["keep"] = out["fwd_excess"].abs() >= dead_zone
    out.loc[out["fwd_ret"].isna(), "keep"] = False
    return out
