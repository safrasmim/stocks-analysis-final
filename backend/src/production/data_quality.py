"""
data_quality.py
Checks run before any signal is published.  A 'block' stops publication; a
'warn' is shown beside the signal.  Thresholds reflect Tadawul rules: a daily
price limit of +/-10% for ordinary stocks, and a Sunday-to-Thursday week.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd

TADAWUL_DAILY_LIMIT = 0.10


@dataclass
class Check:
    name: str
    status: str          # ok | warn | block
    detail: str


@dataclass
class QualityReport:
    status: str
    as_of: Optional[str]
    checks: List[Check] = field(default_factory=list)

    def to_dict(self):
        return {"status": self.status, "as_of": self.as_of, "checks": [asdict(c) for c in self.checks]}


def _short_list(items, n: int = 8) -> str:
    items = list(items)
    if not items:
        return "none"
    head = ", ".join(items[:n])
    return head + (f" and {len(items) - n} more" if len(items) > n else "")


def _business_days_between(a: pd.Timestamp, b: pd.Timestamp) -> int:
    """Tadawul trading days (Sun-Thu) strictly after a and up to b."""
    if b <= a:
        return 0
    days = pd.date_range(a + pd.Timedelta(days=1), b, freq="D")
    return int(sum(d.dayofweek in (6, 0, 1, 2, 3) for d in days))


def check_prices(prices: pd.DataFrame, today: Optional[pd.Timestamp] = None,
                 max_stale_days: int = 2, max_gap_share: float = 0.05,
                 min_history: int = 250) -> QualityReport:
    p = prices.copy()
    p["Date"] = pd.to_datetime(p["Date"]).dt.normalize()
    p["ticker"] = p["ticker"].astype(str)
    today = pd.Timestamp(today or pd.Timestamp.utcnow().tz_localize(None)).normalize()
    checks: List[Check] = []
    last = p["Date"].max()

    stale = _business_days_between(last, today)
    checks.append(Check("freshness", "block" if stale > max_stale_days else "ok",
                        f"latest price {last.date()}, {stale} trading day(s) before {today.date()}"))

    dup = int(p.duplicated(["ticker", "Date"]).sum())
    checks.append(Check("duplicates", "warn" if dup else "ok", f"{dup} duplicate stock-days"))

    bad = int((p["Close"] <= 0).sum() + p["Close"].isna().sum())
    checks.append(Check("valid_prices", "block" if bad else "ok", f"{bad} missing or non-positive closes"))

    p = p.sort_values(["ticker", "Date"]).drop_duplicates(["ticker", "Date"])
    r = p.groupby("ticker")["Close"].pct_change()
    recent = p["Date"] >= last - pd.Timedelta(days=30)
    jumps = p.loc[recent & (r.abs() > TADAWUL_DAILY_LIMIT + 0.005), ["ticker", "Date"]]
    checks.append(Check("price_limit", "warn" if len(jumps) else "ok",
                        f"{len(jumps)} move(s) beyond the +/-10% daily limit in the last 30 days"
                        + (f" ({_short_list([f'{t} {d.date()}' for t, d in zip(jumps['ticker'], jumps['Date'])], 5)})" if len(jumps) else "")
                        + (" (check for splits, rights issues or bad ticks)" if len(jumps) else "")))

    all_days = pd.Index(sorted(p["Date"].unique()))
    window = all_days[all_days >= last - pd.Timedelta(days=90)]
    gaps = []
    in_window = p[p["Date"].isin(window)].groupby("ticker").size()
    for tk in sorted(p["ticker"].unique()):
        share = 1 - int(in_window.get(tk, 0)) / max(len(window), 1)
        if share > max_gap_share:
            gaps.append(f"{tk} {share:.0%}")
    checks.append(Check("coverage", "warn" if gaps else "ok",
                        (f"{len(gaps)} stock(s) miss more than {max_gap_share:.0%} of the last 90 days: {_short_list(gaps)}"
                         if gaps else "no stock misses more than "
                         f"{max_gap_share:.0%} of the last 90 days")))

    hist = p.groupby("ticker").size()
    short = hist[hist < min_history].index.tolist()
    checks.append(Check("history", "warn" if short else "ok",
                        (f"{len(short)} of {len(hist)} stocks have fewer than {min_history} days: {_short_list(short)}"
                         if short else f"all {len(hist)} stocks have at least {min_history} days")))

    latest_tk = p[p["Date"] == last]["ticker"].nunique()
    n_tk = p["ticker"].nunique()
    checks.append(Check("latest_coverage", "warn" if latest_tk < n_tk else "ok",
                        f"{latest_tk} of {n_tk} tickers have a price on {last.date()}"))

    status = "block" if any(c.status == "block" for c in checks) else \
             "warn" if any(c.status == "warn" for c in checks) else "ok"
    return QualityReport(status, str(last.date()), checks)
