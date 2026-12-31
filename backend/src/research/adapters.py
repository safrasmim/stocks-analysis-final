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
    # A stamp of exactly midnight in the source clock usually means the feed kept
    # only the date. Such an item could have been published after the close, so
    # it is placed at 23:59 Riyadh on that date: it can then only affect the next
    # session, which never lets the model see news before it was public.
    local = out["published_at"].dt.tz_convert(source_tz)
    date_only = (local.dt.hour == 0) & (local.dt.minute == 0) & (local.dt.second == 0)
    if date_only.any():
        moved = (local[date_only].dt.tz_localize(None).dt.normalize()
                 + pd.Timedelta(hours=23, minutes=59)).dt.tz_localize("Asia/Riyadh").dt.tz_convert("UTC")
        out.loc[date_only, "published_at"] = moved
    out["date_only"] = date_only.values
    out = out[out["text"].str.strip().str.len() > 0]
    return out.drop_duplicates(["ticker", "published_at", "text"]).reset_index(drop=True)


def news_clock_check(events: pd.DataFrame) -> dict:
    """Where the news timestamps fall on the Riyadh clock under the chosen reading.

    Saudi company announcements are published on Tadawul's website during the
    working week (Sunday to Thursday), mostly between 07:00 and 23:00 Riyadh time.
    If many items land between 00:00 and 06:00 or on Fridays and Saturdays, the
    time zone used to read the raw timestamps is probably wrong, and the
    pre-announcement and event-day results should not be trusted.
    """
    if events.empty:
        return {"n": 0}
    t = pd.to_datetime(events["published_at"], utc=True).dt.tz_convert("Asia/Riyadh")
    hours = t.dt.hour
    trading = (t.dt.dayofweek.isin([6, 0, 1, 2, 3])) & (t.dt.hour * 60 + t.dt.minute).between(600, 900)
    night = hours.between(0, 5)
    weekend = t.dt.dayofweek.isin([4, 5])
    return {
        "n": int(len(t)),
        "date_only_moved_to_23_59": int(events["date_only"].sum()) if "date_only" in events else 0,
        "share_00_06_riyadh": round(float(night.mean()), 3),
        "share_fri_sat": round(float(weekend.mean()), 3),
        "share_in_trading_hours": round(float(trading.mean()), 3),
        "share_after_15_00_cutoff": round(float((t.dt.hour >= 15).mean()), 3),
        "hour_histogram_riyadh": {int(h): int(c) for h, c in hours.value_counts().sort_index().items()},
        "meaning": "Under a correct time-zone reading few items fall between 00:00 and 06:00 Riyadh or on "
                   "Friday and Saturday. Compare this block between runs with different --news-tz values.",
    }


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
