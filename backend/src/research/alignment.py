"""
alignment.py
Point-in-time alignment of news to trading days.

Tadawul trades Sunday to Thursday, continuous session 10:00-15:00 Riyadh time
(UTC+3), followed by a closing auction.  A news item can only inform the
close-to-close return of the first trading day whose *open* comes after the
item was published.  We therefore map every item to a "decision day" d:

    published before the cutoff on trading day t  -> features usable for the
                                                     return from close(t) to close(t+1)
    published after the cutoff, or on a weekend   -> pushed to the next trading day

The cutoff defaults to 15:00 Riyadh time.  Items with no time of day are
treated conservatively as published after the close.
"""
from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd

RIYADH_TZ = "Asia/Riyadh"
DEFAULT_CUTOFF = "15:00"


def to_riyadh(ts: pd.Series) -> pd.Series:
    t = pd.to_datetime(ts, errors="coerce", utc=False)
    if getattr(t.dt, "tz", None) is None:
        # Naive timestamps are assumed to be UTC (GDELT, most APIs).
        t = t.dt.tz_localize("UTC")
    return t.dt.tz_convert(RIYADH_TZ)


def assign_decision_day(published: pd.Series,
                        trading_days: Iterable,
                        cutoff: str = DEFAULT_CUTOFF,
                        has_time: Optional[pd.Series] = None) -> pd.Series:
    """
    Return, for each publication time, the trading day t on whose close the
    information is first usable.  The prediction target for that row is the
    return from close(t) to close(t+1).
    """
    days = pd.DatetimeIndex(pd.to_datetime(sorted(set(pd.to_datetime(list(trading_days)).normalize()))))
    local = to_riyadh(published)
    hh, mm = (int(x) for x in cutoff.split(":"))
    local_date = local.dt.tz_localize(None).dt.normalize()
    minutes = local.dt.hour * 60 + local.dt.minute
    after_cut = minutes >= hh * 60 + mm
    if has_time is not None:
        after_cut = after_cut | (~has_time.astype(bool))
    # Candidate day: same calendar day if before the cutoff, else the next day.
    candidate = local_date + pd.to_timedelta(after_cut.astype(int), unit="D")
    pos = days.searchsorted(candidate.values, side="left")
    out = pd.Series(pd.NaT, index=published.index, dtype="datetime64[ns]")
    ok = pos < len(days)
    out[ok] = days[pos[ok]]
    return out


def aggregate_daily_news(news: pd.DataFrame, feature_cols: list,
                         ticker_col: str = "ticker", day_col: str = "decision_day") -> pd.DataFrame:
    """Aggregate item-level features to one row per ticker and decision day."""
    g = news.groupby([ticker_col, day_col])
    agg = g[feature_cols].mean()
    agg["news_count"] = g.size()
    return agg.reset_index()
