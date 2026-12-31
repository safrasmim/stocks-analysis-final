"""
adapters.py
Turn the Mubasher TDWL files produced by the live pipeline into the inputs the
leakage-safe study expects.

  data/processed/ohlc_tdwl.csv                (fetch_mubasher_ohlc.py)
      date,ticker,open,high,low,close,volume  ->  Date,Open,High,Low,Close,Volume,ticker
  data/ingested/tdwl_news_announcements.parquet (fetch_tdwl_news_announcements.py)
      published_at, headline, ticker, item_type  ->  ticker, published_at (UTC), text, source

Time zone.  The ingestion code tags Mubasher's raw timestamps as UTC without
checking what clock the feed uses.  If the feed is really Riyadh time (UTC+3),
an item stamped 14:00 would be treated as 17:00 Riyadh and pushed to the next
trading day, or the reverse.  `source_tz` lets the study be run both ways; the
thesis reports the sensitivity (examiner question "news_timing").
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd


def mubasher_ohlc_to_prices(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    cols = {c: c.lower() for c in df.columns}
    df = df.rename(columns=cols)
    need = {"date", "ticker", "close"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    out = pd.DataFrame({
        "Date": pd.to_datetime(df["date"]).dt.normalize(),
        "Open": df.get("open", df["close"]),
        "High": df.get("high", df["close"]),
        "Low": df.get("low", df["close"]),
        "Close": df["close"],
        "Volume": df.get("volume", 0),
        "ticker": df["ticker"].astype(str).str.replace(r"\.SR$", "", regex=True),
    })
    out = out.dropna(subset=["Close"]).drop_duplicates(["ticker", "Date"], keep="last")
    return out.sort_values(["ticker", "Date"]).reset_index(drop=True)


def mubasher_news_to_events(path, source_tz: str = "UTC") -> pd.DataFrame:
    path = Path(path)
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    text_col = next(c for c in ("headline", "text", "title") if c in df.columns)
    raw = df["raw_datetime"] if "raw_datetime" in df.columns else None
    if raw is not None and source_tz.upper() != "UTC":
        ts = pd.to_datetime(raw.astype(str), format="mixed", errors="coerce")
        ts = ts.dt.tz_localize(source_tz, nonexistent="shift_forward", ambiguous="NaT").dt.tz_convert("UTC")
    else:
        ts = pd.to_datetime(df["published_at"], utc=True, errors="coerce")
        if source_tz.upper() != "UTC":
            # published_at was tagged UTC by the ingester; re-read the wall clock in source_tz
            ts = ts.dt.tz_localize(None).dt.tz_localize(source_tz).dt.tz_convert("UTC")
    out = pd.DataFrame({
        "ticker": df["ticker"].astype(str).str.replace(r"\.SR$", "", regex=True),
        "published_at": ts,
        "text": df[text_col].astype(str),
        "source": df.get("item_type", pd.Series("mubasher", index=df.index)).astype(str),
    })
    out = out.dropna(subset=["published_at"])
    out = out[out["text"].str.strip().str.len() > 0]
    return out.drop_duplicates(["ticker", "published_at", "text"]).reset_index(drop=True)


def find_mubasher(data_dir) -> dict:
    d = Path(data_dir)
    ohlc = d / "processed" / "ohlc_tdwl.csv"
    news: Optional[Path] = None
    for cand in (d / "ingested" / "tdwl_news_announcements.parquet",
                 d / "ingested" / "tdwl_news_announcements.csv"):
        if cand.exists():
            news = cand
            break
    return {"ohlc": ohlc if ohlc.exists() else None, "news": news}
