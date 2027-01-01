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

import numpy as np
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
    out = out.sort_values(["ticker", "Date"]).reset_index(drop=True)
    return adjust_corporate_actions(out)


# Tadawul limits a stock to +-10% a day, so an opening gap well beyond that from
# the previous close can only come from a corporate action (bonus shares, a
# split, a rights issue) that the exchange applied to the reference price.
# Mubasher's minute bars are not adjusted, so without this step such a gap
# looks like a huge one-day return, which the models would learn as reversal.
CORPORATE_ACTION_GAP = 0.105


def adjust_corporate_actions(prices: pd.DataFrame, gap: float = CORPORATE_ACTION_GAP,
                             skip_first_days: int = 5, market_wide: int = 3) -> pd.DataFrame:
    """Back-adjust prices for opening gaps beyond the daily limit.

    For each such day the earlier prices are multiplied by open_t / close_{t-1}
    and earlier volumes divided by it, the same way data vendors adjust for
    bonus issues. The first few days of a stock's history are skipped because
    new listings trade with wider limits. When `market_wide` or more stocks
    gap on the same day, that is a data problem (a bad file, a changed
    instrument id or price scale), not a set of corporate actions, so those
    days are not adjusted and are reported in attrs["suspect_days"] instead.
    """
    cand = []
    for tkr, g in prices.groupby("ticker", sort=False):
        g = g.sort_values("Date")
        ratio = (g["Open"] / g["Close"].shift(1)).to_numpy()
        hits = np.where((np.arange(len(g)) >= skip_first_days) & np.isfinite(ratio) & (ratio > 0)
                        & (np.abs(ratio - 1) > gap))[0]
        for k in hits:
            cand.append((tkr, pd.Timestamp(g["Date"].iloc[k]), float(ratio[k])))
    per_day = pd.Series([d for _, d, _ in cand]).value_counts() if cand else pd.Series(dtype=int)
    bad_days = set(per_day[per_day >= market_wide].index)
    adjust = {(t, d): r for t, d, r in cand if d not in bad_days}

    out, events = [], []
    for tkr, g in prices.groupby("ticker", sort=False):
        g = g.sort_values("Date").copy()
        factor = pd.Series(1.0, index=g.index)
        for (t2, day), r in adjust.items():
            if t2 != tkr:
                continue
            factor.loc[g["Date"] < day] *= r
            events.append({"ticker": tkr, "date": str(day.date()), "factor": round(r, 4)})
        for c in ("Open", "High", "Low", "Close"):
            g[c] = g[c] * factor
        g["Volume"] = g["Volume"] / factor
        out.append(g)
    res = pd.concat(out).sort_values(["ticker", "Date"]).reset_index(drop=True) if out else prices
    res.attrs["corporate_actions"] = events
    res.attrs["suspect_days"] = [{"date": str(d.date()), "stocks_gapping": int(per_day[d]),
                                  "gaps": {t: round(r, 4) for t, dd, r in cand if dd == d}}
                                 for d in sorted(bad_days)]
    return res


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
        # Body and the feed's other fields are kept for the profit-change extractor;
        # sentiment still reads the title only.
        "body": (df["body"].fillna("").astype(str) if "body" in df.columns else "")
                + " " + (df["extra"].fillna("").astype(str) if "extra" in df.columns else ""),
    })
    out["body"] = out["body"].str.strip()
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


def attach_finbert(events: pd.DataFrame, data_dir) -> pd.DataFrame:
    """Add FinBERT scores from data/ingested/news_finbert.csv, matched on the
    ticker and the item text (scripts/score_news_finbert.py writes the file)."""
    import hashlib
    path = Path(data_dir) / "ingested" / "news_finbert.csv"
    if not path.exists() or events.empty:
        return events
    sc = pd.read_csv(path)
    need = {"key", "fb_pos", "fb_neg", "fb_tone"}
    if not need <= set(sc.columns):
        return events
    out = events.copy()
    raw = out["ticker"].astype(str) + "|" + out["text"].astype(str).str.strip()
    out["key"] = raw.map(lambda s: hashlib.sha1(s.encode("utf-8")).hexdigest())
    keep = ["key", "fb_pos", "fb_neg", "fb_tone"] + (["fb_model"] if "fb_model" in sc.columns else [])
    out = out.merge(sc[keep].drop_duplicates("key"), on="key", how="left").drop(columns="key")
    return out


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
