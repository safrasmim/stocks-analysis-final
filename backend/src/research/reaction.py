"""
reaction.py
Is news visible in prices at all, and in which direction?

The forecasting study asks whether news helps predict the *next* day. It finds
nothing, and the event study shows why: the market reacts before and on the
day an item becomes public. This module looks at that reaction directly, on
the day it happens, in four ways the close-to-close forecast cannot see:

  size     |excess return| on the reaction day, scaled by the stock's own
           recent volatility, against stock-days without news
  gap      |excess opening jump| for items published outside trading hours
  range    high-low range against the stock's recent median
  volume   volume against the stock's recent median

and, for results announcements whose text gives the profit change, the signed
reaction: do stocks with rising profit beat those with falling profit on the
reaction day, at the open, and on the following days (post-announcement drift,
the only part a next-day forecast could use)?

Timing (Riyadh, Tadawul Sunday to Thursday, session 10:00 to 15:00):
  pre_open    published on a trading day before 10:00  -> reaction day is that day
  in_session  published 10:00 to 15:00                -> reaction day is that day
  after_close published at or after 15:00, on a non-trading day, or date-only
                                                       -> next trading day
Tests compare event days with control days of the same date (no item for that
stock within three trading days) and average by date, because stocks move
together on the same day.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

from . import alignment
from .earnings import add_profit_fields

QUIET = 3          # control days: no item for the stock within this many trading days
SD_WIN, MED_WIN = 60, 20


def daily_metrics(prices: pd.DataFrame) -> pd.DataFrame:
    p = prices.sort_values(["ticker", "Date"]).drop_duplicates(["ticker", "Date"]).copy()
    g = p.groupby("ticker")
    prev = g["Close"].shift(1)
    p["gap"] = p["Open"] / prev - 1
    p["day"] = p["Close"] / prev - 1
    p["intra"] = p["Close"] / p["Open"] - 1
    p["rng"] = (p["High"] - p["Low"]) / prev
    p["vol"] = p["Volume"].where(p["Volume"] > 0)
    bad = (p["Open"] <= 0) | (p["High"] < p["Low"]) | p["vol"].isna()
    p.loc[bad, ["gap", "day", "intra", "rng"]] = np.nan
    for c in ("gap", "day", "intra"):          # leave-one-out equal-weight market
        s = p.groupby("Date")[c].transform("sum")
        k = p.groupby("Date")[c].transform("count")
        own = p[c].fillna(0)
        m = (s - own) / (k - p[c].notna().astype(int)).replace(0, np.nan)
        p[f"ex_{c}"] = p[c] - m
    g = p.groupby("ticker")
    sd = g["ex_day"].transform(lambda x: x.shift(1).rolling(SD_WIN, min_periods=20).std())
    p["move_z"] = p["ex_day"].abs() / sd
    p["gap_z"] = p["ex_gap"].abs() / sd
    p["rng_ratio"] = p["rng"] / g["rng"].transform(lambda x: x.shift(1).rolling(SD_WIN, min_periods=20).median())
    p["log_vol_ratio"] = np.log(p["vol"] / g["vol"].transform(
        lambda x: x.shift(1).rolling(MED_WIN, min_periods=10).median()))
    p["next_ex"] = g["ex_day"].shift(-1)
    p["drift_ex"] = sum(g["ex_day"].shift(-k).fillna(0) for k in range(2, 6))
    p["pre_ex"] = sum(g["ex_day"].shift(k).fillna(0) for k in range(1, 6))
    return p.replace([np.inf, -np.inf], np.nan)


def reaction_days(news: pd.DataFrame, trading_days) -> pd.DataFrame:
    n = add_profit_fields(news)
    days = pd.DatetimeIndex(sorted(set(pd.to_datetime(list(trading_days)).normalize())))
    local = alignment.to_riyadh(n["published_at"])
    date = local.dt.tz_localize(None).dt.normalize()
    mins = local.dt.hour * 60 + local.dt.minute
    on_day = date.isin(days)
    date_only = n["date_only"].astype(bool) if "date_only" in n.columns else pd.Series(False, index=n.index)
    timing = np.where(date_only | ~on_day | (mins >= 15 * 60), "after_close",
                      np.where(mins < 10 * 60, "pre_open", "in_session"))
    same = timing != "after_close"
    pos = np.where(same, days.searchsorted(date.values, "left"), days.searchsorted(date.values, "right"))
    ok = pos < len(days)
    n = n.assign(timing=timing, ticker=n["ticker"].astype(str))
    n["R"] = pd.NaT
    n.loc[ok, "R"] = days[pos[ok]]
    n = n.dropna(subset=["R"]).sort_values("published_at")

    def sign(x):
        s = np.sign(x[x != 0].sum()) if (x != 0).any() else 0
        return int(s) if (x[x != 0] == s).all() else 0   # conflicting signs -> unknown

    ev = n.groupby(["ticker", "R"]).agg(
        timing=("timing", "first"), n_items=("text", "size"), is_results=("is_results", "max"),
        profit_sign=("profit_sign", sign), profit_change_pct=("profit_change_pct", "median")).reset_index()
    return ev.rename(columns={"R": "Date"})


def _t(x) -> Dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return {"n": int(len(x)), "mean": float(x.mean()) if len(x) else None, "p": None}
    t, p = stats.ttest_1samp(x, 0.0)
    return {"n": int(len(x)), "mean": float(x.mean()), "t": float(t), "p": float(p)}


def _compare(ev: pd.DataFrame, ctl: pd.DataFrame, col: str) -> Dict:
    """Event days against control days of the same date; one difference per date."""
    a = ev.groupby("Date")[col].mean()
    b = ctl.groupby("Date")[col].mean()
    d = (a - b).dropna()
    r = _t(d.values)
    em, cm = float(ev[col].mean()), float(ctl.loc[ctl["Date"].isin(d.index), col].mean())
    return {"event_mean": em, "control_mean": cm, "n_events": int(ev[col].notna().sum()),
            "n_dates": r["n"], "diff": r["mean"], "p": r["p"]}


def run_reaction(prices: pd.DataFrame, news: pd.DataFrame) -> Dict:
    need = {"Open", "High", "Low", "Close", "Volume"}
    if not need.issubset(prices.columns):
        return {"skipped": f"prices lack {sorted(need - set(prices.columns))}"}
    m = daily_metrics(prices)
    ev = reaction_days(news, m["Date"].unique())
    m = m.reset_index(drop=True)
    m["pos"] = m.groupby("ticker").cumcount()
    key = ev.merge(m[["ticker", "Date", "pos"]], on=["ticker", "Date"], how="inner")
    near = set()
    for tk, ps in key.groupby("ticker")["pos"]:
        for p0 in ps:
            near.update((tk, p0 + k) for k in range(-QUIET, QUIET + 1))
    is_near = pd.Series([(t, p) in near for t, p in zip(m["ticker"], m["pos"])], index=m.index)
    ctl = m[~is_near]
    e = key.drop(columns="pos").merge(m, on=["ticker", "Date"], how="left")

    groups = {"all items": e, "results": e[e["is_results"]],
              "results, profit up": e[e["is_results"] & (e["profit_sign"] > 0)],
              "results, profit down": e[e["is_results"] & (e["profit_sign"] < 0)],
              "other items": e[~e["is_results"]]}
    for tm in ("pre_open", "in_session", "after_close"):
        groups[f"timing: {tm}"] = e[e["timing"] == tm]
    vis: List[Dict] = []
    for name, d in groups.items():
        if len(d) < 10:
            continue
        row = {"group": name, "n": int(len(d))}
        for c in ("move_z", "rng_ratio", "log_vol_ratio"):
            row[c] = _compare(d, ctl, c)
        outside = d[d["timing"] != "in_session"]
        row["gap_z"] = _compare(outside, ctl, "gap_z") if len(outside) >= 10 else None
        vis.append(row)

    signed = e[e["is_results"] & (e["profit_sign"] != 0)]
    direction, spread, rank = [], {}, None
    for name, s in (("profit up", 1), ("profit down", -1)):
        d = signed[signed["profit_sign"] == s]
        if len(d) < 5:
            continue
        row = {"group": name, "n": int(len(d))}
        for c, lab in (("pre_ex", "days_-5_to_-1"), ("ex_gap", "open_gap"), ("ex_day", "reaction_day"),
                       ("next_ex", "next_day"), ("drift_ex", "days_+2_to_+5")):
            row[lab] = _t(d.groupby("Date")[c].mean().values)
        direction.append(row)
    up, dn = signed[signed["profit_sign"] > 0], signed[signed["profit_sign"] < 0]
    if len(up) >= 5 and len(dn) >= 5:
        for c, lab in (("ex_day", "reaction_day"), ("ex_gap", "open_gap"), ("next_ex", "next_day"),
                       ("drift_ex", "days_+2_to_+5")):
            a, b = up[c].dropna(), dn[c].dropna()
            t, p = stats.ttest_ind(a, b, equal_var=False)
            spread[lab] = {"up_minus_down": float(a.mean() - b.mean()), "t": float(t), "p": float(p)}
    pc = signed.dropna(subset=["profit_change_pct", "ex_day"])
    if len(pc) >= 10:
        rho, p = stats.spearmanr(pc["profit_change_pct"].clip(-200, 200), pc["ex_day"])
        rho2, p2 = stats.spearmanr(pc["profit_change_pct"].clip(-200, 200), pc["next_ex"], nan_policy="omit")
        rank = {"n": int(len(pc)), "reaction_day_rho": float(rho), "reaction_day_p": float(p),
                "next_day_rho": float(rho2), "next_day_p": float(p2)}

    return {"n_items": int(len(news)), "n_events": int(len(e)), "n_control_days": int(len(ctl)),
            "timing_share": e["timing"].value_counts(normalize=True).round(3).to_dict(),
            "results_events": int(e["is_results"].sum()),
            "results_with_profit_direction": int(len(signed)),
            "visibility": vis, "direction": direction, "spread": spread, "rank_correlation": rank,
            "meaning": ("move_z is |excess return| over the stock's 60-day volatility (about 0.8 on an "
                        "ordinary day); rng_ratio and volume are against the stock's recent median; "
                        "p-values compare event and control days of the same date, one difference per date.")}
