"""
backtest.py
Turns probabilities into positions and measures net-of-cost performance.

Positions are taken at the close of the decision day and held for one day,
so the strategy return on day t+1 is position(t) * excess_return(t+1) minus
costs on every change of position.  Costs are charged per unit of turnover in
basis points and swept over a range, because the honest question is the
cost level at which the edge disappears.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def positions_from_proba(p_up, mode: str = "long_short", band: float = 0.0) -> np.ndarray:
    p = np.asarray(p_up, dtype=float)
    if mode == "long_only":
        return (p > 0.5 + band).astype(float)
    pos = np.where(p > 0.5 + band, 1.0, np.where(p < 0.5 - band, -1.0, 0.0))
    return pos


def run_backtest(df: pd.DataFrame, pos_col: str = "pos", ret_col: str = "fwd_excess",
                 cost_bps: float = 10.0, ticker_col: str = "ticker", date_col: str = "Date") -> dict:
    d = df.sort_values([ticker_col, date_col]).copy()
    d["turnover"] = d.groupby(ticker_col)[pos_col].diff().abs().fillna(d[pos_col].abs())
    d["gross"] = d[pos_col] * d[ret_col]
    d["net"] = d["gross"] - d["turnover"] * cost_bps / 1e4
    daily = d.groupby(date_col)[["gross", "net", "turnover"]].mean()
    out = {"cost_bps": cost_bps, "days": int(len(daily))}
    for k in ("gross", "net"):
        r = daily[k]
        sd = r.std(ddof=1)
        eq = (1 + r).cumprod()
        out[f"{k}_ann_return"] = float(r.mean() * 250)
        out[f"{k}_sharpe"] = float(r.mean() / sd * np.sqrt(250)) if sd > 0 else float("nan")
        out[f"{k}_max_drawdown"] = float((eq / eq.cummax() - 1).min()) if len(eq) else float("nan")
    out["avg_daily_turnover"] = float(daily["turnover"].mean())
    out["daily_net"] = daily["net"].tolist()
    return out


def cost_sweep(df: pd.DataFrame, costs=(0, 5, 10, 20, 30, 50), **kw) -> list:
    rows = []
    for c in costs:
        r = run_backtest(df, cost_bps=c, **kw)
        r.pop("daily_net", None)
        rows.append(r)
    return rows


def breakeven_cost(df: pd.DataFrame, **kw) -> float:
    """Cost in basis points at which the net annual return reaches zero."""
    g = run_backtest(df, cost_bps=0, **kw)
    t = g["avg_daily_turnover"]
    if t <= 0:
        return float("inf")
    return float(g["gross_ann_return"] / 250 / t * 1e4)
