"""
data_audit.py
Provenance and quality checks for every dataset the study uses.

The audit answers: where did the data come from, what period does it cover,
is anything missing or duplicated, and does it look synthetic?  A dataset that
fails the synthetic-data check must not be used for headline results.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


@dataclass
class DatasetAudit:
    name: str
    rows: int
    start: Optional[str]
    end: Optional[str]
    columns: List[str]
    missing_share: Dict[str, float]
    duplicate_rows: int
    sources: Dict[str, int] = field(default_factory=dict)
    synthetic_flags: List[str] = field(default_factory=list)
    status: str = "pass"          # pass | warn | fail
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _date_range(df: pd.DataFrame, col: str):
    if col not in df.columns or df.empty:
        return None, None
    d = pd.to_datetime(df[col], errors="coerce", utc=True, format="mixed").dropna()
    if d.empty:
        return None, None
    return d.min().strftime("%Y-%m-%d"), d.max().strftime("%Y-%m-%d")


def template_share(texts: pd.Series) -> float:
    """
    Share of texts that collapse onto another text once numbers are masked.
    Real news rarely repeats a sentence skeleton; template generators do.
    """
    if texts.empty:
        return 0.0
    masked = texts.astype(str).str.lower().map(lambda t: re.sub(r"[\d.,]+", "#", t).strip())
    return float(masked.duplicated(keep=False).mean())


def audit_news(df: pd.DataFrame, name: str = "news") -> DatasetAudit:
    date_col = next((c for c in ("date", "published_at", "timestamp") if c in df.columns), "date")
    start, end = _date_range(df, date_col)
    a = DatasetAudit(
        name=name, rows=len(df), start=start, end=end, columns=list(df.columns),
        missing_share={c: float(df[c].isna().mean()) for c in df.columns},
        duplicate_rows=int(df.duplicated().sum()),
        sources=df["source"].value_counts().to_dict() if "source" in df.columns else {},
    )
    tshare = template_share(df["text"]) if "text" in df.columns else 0.0
    if tshare > 0.30:
        a.synthetic_flags.append(
            f"{tshare:.0%} of texts share a sentence template once numbers are masked")
    if "published_at" not in df.columns and "timestamp" not in df.columns:
        a.synthetic_flags.append(
            "no publication timestamp: cannot prove the news was public before the prediction")
    if "url" not in df.columns and "source" not in df.columns:
        a.synthetic_flags.append("no source or URL: provenance cannot be verified")
    if "label" in df.columns and not {"published_at", "timestamp"} & set(df.columns):
        a.notes.append("labels are stored with the text instead of being derived from prices")
    a.status = "fail" if len(a.synthetic_flags) >= 2 else ("warn" if a.synthetic_flags else "pass")
    return a


def audit_prices(df: pd.DataFrame, name: str = "prices",
                 date_col: str = "Date", ticker_col: str = "ticker") -> DatasetAudit:
    start, end = _date_range(df, date_col)
    a = DatasetAudit(
        name=name, rows=len(df), start=start, end=end, columns=list(df.columns),
        missing_share={c: float(df[c].isna().mean()) for c in df.columns},
        duplicate_rows=int(df.duplicated(subset=[date_col, ticker_col]).sum())
        if {date_col, ticker_col} <= set(df.columns) else int(df.duplicated().sum()),
        sources=df["source"].value_counts().to_dict() if "source" in df.columns else {},
    )
    if {date_col, ticker_col, "Close"} <= set(df.columns):
        for t, g in df.groupby(ticker_col):
            r = g.sort_values(date_col)["Close"].pct_change().dropna()
            if r.empty:
                continue
            if (r.abs() > 0.30).any():
                a.notes.append(f"{t}: {int((r.abs() > 0.30).sum())} daily moves above 30% "
                               "(check splits, rights issues or bad ticks)")
            if (r == 0).mean() > 0.20:
                a.notes.append(f"{t}: {(r == 0).mean():.0%} zero-return days (stale prices?)")
            a.notes.append(f"{t}: {len(g)} rows, {g[date_col].min()} to {g[date_col].max()}")
    if a.duplicate_rows:
        a.status = "warn"
    return a


def audit_macro(df: pd.DataFrame, name: str = "macro", date_col: str = "date") -> DatasetAudit:
    start, end = _date_range(df, date_col)
    a = DatasetAudit(
        name=name, rows=len(df), start=start, end=end, columns=list(df.columns),
        missing_share={c: float(df[c].isna().mean()) for c in df.columns},
        duplicate_rows=int(df.duplicated().sum()),
        sources=df["source"].value_counts().to_dict() if "source" in df.columns else {},
    )
    num = df.select_dtypes(include=[np.number])
    # Real macro series are persistent; i.i.d. random draws are not.
    lag1 = {}
    for c in num.columns:
        s = num[c].dropna()
        if len(s) > 12:
            lag1[c] = float(s.autocorr(lag=1))
    level_cols = [c for c in ("gdp_growth", "inflation_rate", "interest_rate", "unemployment_rate")
                  if c in lag1]
    if level_cols and np.nanmean([lag1[c] for c in level_cols]) < 0.5:
        a.synthetic_flags.append(
            "level series such as interest and unemployment rates show almost no persistence "
            f"(mean lag-1 autocorrelation {np.nanmean([lag1[c] for c in level_cols]):.2f}); "
            "real series are highly persistent, so these look randomly generated")
    if "source" not in df.columns and "release_date" not in df.columns:
        a.synthetic_flags.append("no source or release date: publication lag cannot be enforced")
    a.notes.append("lag-1 autocorrelation: " + ", ".join(f"{k}={v:.2f}" for k, v in lag1.items()))
    a.status = "fail" if len(a.synthetic_flags) >= 2 else ("warn" if a.synthetic_flags else "pass")
    return a
