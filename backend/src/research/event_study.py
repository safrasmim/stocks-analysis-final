"""
event_study.py
Classic market-model event study of company news and announcements
(MacKinlay 1997), aligned with the same point-in-time rule as the forecasting
study.

Day 0 is the decision day from alignment.assign_decision_day: the first
trading day on whose close the item was public.  Four windows separate four
questions an examiner will ask:

  pre    [-5, -1]  Did prices move before the item was public?  A large pre-event
                   drift points to leakage elsewhere, or to a late timestamp.
  day0   [ 0,  0]  Do announcements move prices at all?  (The reaction on the day
                   the item became public; not tradable by a close-to-close rule.)
  next   [+1, +1]  Is anything left for the next day?  This is exactly the target
                   of the forecasting study, so a zero here explains a null result.
  drift  [+2, +5]  Is there slow diffusion that a longer horizon could use?

Abnormal returns use a market model fitted on [-130, -11]; with fewer than 60
estimation days the market-adjusted model (alpha 0, beta 1) is used.  Test
statistics are reported both across events and after averaging events that
share a date, because same-day events are correlated.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

from . import alignment
from .news_features import EVENT_PATTERNS, lexicon_features

WINDOWS = {"pre": (-5, -1), "day0": (0, 0), "next": (1, 1), "drift": (2, 5)}
EST = (-130, -11)
MIN_EST = 60
PATH = (-5, 5)


def _market_returns(prices: pd.DataFrame, market: Optional[pd.DataFrame]):
    """TASI returns when supplied; otherwise the sum and count of universe returns
    per day, so each stock can be compared with the other stocks only."""
    if market is not None and len(market):
        m = market.copy()
        m["Date"] = pd.to_datetime(m["Date"]).dt.normalize()
        m = m.sort_values("Date").drop_duplicates("Date")
        return m.set_index("Date")["Close"].pct_change(), None
    r = prices.sort_values(["ticker", "Date"]).copy()
    r["ret"] = r.groupby("ticker")["Close"].pct_change()
    g = r.groupby("Date")["ret"]
    return g.sum(min_count=1), g.count()


def _t(x: np.ndarray) -> Dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return {"n": int(len(x)), "mean": float(np.mean(x)) if len(x) else None, "t": None, "p": None}
    t, p = stats.ttest_1samp(x, 0.0)
    return {"n": int(len(x)), "mean": float(x.mean()), "median": float(np.median(x)),
            "share_positive": float((x > 0).mean()), "t": float(t), "p": float(p)}


def abnormal_returns(prices: pd.DataFrame, events: pd.DataFrame,
                     market: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """One row per event with CARs for each window and the AR path -5..+5."""
    msum, mcount = _market_returns(prices, market)
    out: List[dict] = []
    for tk, g in prices.sort_values("Date").groupby("ticker"):
        g = g.drop_duplicates("Date")
        dates = pd.DatetimeIndex(g["Date"].values)
        r = g["Close"].pct_change().values
        if mcount is None:
            m = msum.reindex(dates).values
        else:   # leave-one-out equal-weight market, so an event does not move its own benchmark
            own = np.nan_to_num(r)
            k = mcount.reindex(dates).values - np.isfinite(r)
            m = np.where(k > 0, (msum.reindex(dates).values - own) / np.maximum(k, 1), np.nan)
        ev = events[events["ticker"] == tk]
        if ev.empty:
            continue
        pos = dates.get_indexer(pd.DatetimeIndex(ev["decision_day"].values))
        for (_, e), i0 in zip(ev.iterrows(), pos):
            if i0 < 0 or i0 + PATH[1] >= len(dates) or i0 + PATH[0] < 1:
                continue
            a, b = max(1, i0 + EST[0]), i0 + EST[1]
            ri, mi = r[a:b + 1], m[a:b + 1]
            ok = np.isfinite(ri) & np.isfinite(mi)
            if ok.sum() >= MIN_EST:
                beta, alpha = np.polyfit(mi[ok], ri[ok], 1)
                model = "market"
            else:
                alpha, beta, model = 0.0, 1.0, "market_adjusted"
            span = np.arange(i0 + PATH[0], i0 + PATH[1] + 1)
            ar = r[span] - (alpha + beta * m[span])
            row = {"ticker": tk, "day0": dates[i0], "model": model, **{c: e[c] for c in e.index
                   if c.startswith("evt_") or c in ("lex_tone", "n_items")}}
            for k, (lo, hi) in WINDOWS.items():
                row[f"car_{k}"] = float(np.nansum(ar[lo - PATH[0]: hi - PATH[0] + 1]))
            for j, v in zip(range(PATH[0], PATH[1] + 1), ar):
                row[f"ar_{j}"] = float(v)
            out.append(row)
    return pd.DataFrame(out)


def events_from_news(news: pd.DataFrame, trading_days, cutoff: str = "15:00") -> pd.DataFrame:
    n = news.copy()
    n["ticker"] = n["ticker"].astype(str)
    ts_col = "published_at" if "published_at" in n.columns else "date"
    has_time = n[ts_col].astype(str).str.contains(r"\d{1,2}:\d{2}")
    n["decision_day"] = alignment.assign_decision_day(n[ts_col], trading_days, cutoff, has_time)
    n = n.dropna(subset=["decision_day"])
    n = n.join(lexicon_features(n["text"]))
    agg = {c: "max" for c in EVENT_PATTERNS}
    agg["lex_tone"] = "mean"
    g = n.groupby(["ticker", "decision_day"]).agg(agg)
    g["n_items"] = n.groupby(["ticker", "decision_day"]).size()
    return g.reset_index()


def summarize(car: pd.DataFrame) -> Dict:
    if car.empty:
        return {"n_events": 0}
    groups = {"all": car}
    for c in EVENT_PATTERNS:
        if c in car:
            sub = car[car[c] > 0]
            if len(sub) >= 10:
                groups[c] = sub
    if "lex_tone" in car:
        groups["tone_positive"] = car[car["lex_tone"] > 0]
        groups["tone_negative"] = car[car["lex_tone"] < 0]
    table = []
    for name, d in groups.items():
        row = {"group": name, "n_events": int(len(d))}
        for k in WINDOWS:
            row[k] = _t(d[f"car_{k}"].values)
            by_day = d.groupby("day0")[f"car_{k}"].mean().values
            row[f"{k}_date_clustered"] = _t(by_day)
        table.append(row)
    path = {}
    for name in ("all", "tone_positive", "tone_negative"):
        if name in groups and len(groups[name]):
            d = groups[name]
            ar = d[[f"ar_{j}" for j in range(PATH[0], PATH[1] + 1)]].mean().values
            path[name] = [{"day": j, "caar": float(v)} for j, v in
                          zip(range(PATH[0], PATH[1] + 1), np.cumsum(ar))]
    spread = None
    if "tone_positive" in groups and "tone_negative" in groups:
        a, b = groups["tone_positive"]["car_next"], groups["tone_negative"]["car_next"]
        if len(a) >= 3 and len(b) >= 3:
            t, p = stats.ttest_ind(a, b, equal_var=False)
            spread = {"next_day_positive_minus_negative": float(a.mean() - b.mean()),
                      "t": float(t), "p": float(p)}
    return {"n_events": int(len(car)),
            "market_model_share": float((car["model"] == "market").mean()),
            "windows": {k: list(v) for k, v in WINDOWS.items()},
            "table": table, "caar_path": path, "tone_spread_next_day": spread}


def run_event_study(prices: pd.DataFrame, news: pd.DataFrame,
                    market: Optional[pd.DataFrame] = None, cutoff: str = "15:00") -> Dict:
    days = sorted(pd.to_datetime(prices["Date"]).dt.normalize().unique())
    ev = events_from_news(news, days, cutoff)
    car = abnormal_returns(prices, ev, market)
    return summarize(car)
