"""
runner.py
One entry point for the validation study, shared by the CLI
(scripts/run_validation_study.py) and the API (POST /research/run), so both
pick the same data in the same order.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from .adapters import (attach_finbert, find_mubasher, mubasher_news_to_events,
                       mubasher_ohlc_to_prices, news_clock_check)
from .study import _clean, run_study


def run_validation(data_dir: Path, source: str = "auto", news_tz: str = "UTC",
                   dead_zone: float = 0.0, out: Optional[Path] = None) -> Dict:
    data_dir = Path(data_dir)
    skipped = []

    def opt(f, min_rows=2):
        # A file that exists but holds (almost) no rows, such as one a failed
        # download left behind, is treated as missing rather than crashing the study.
        path = data_dir / f
        if not path.exists():
            return None
        with open(path, "rb") as fh:
            n = sum(1 for _ in fh) - 1
        if n < min_rows:
            skipped.append(f"{f} ({max(n, 0)} rows)")
            return None
        return str(path)
    mub = find_mubasher(data_dir)
    # Auto mode uses whichever price source has the longer history per stock:
    # the Mubasher archive is a rolling window of about a year, while Yahoo's
    # adjusted daily prices go back to 2018. News comes from Mubasher either way.
    mub_long = False
    if mub["ohlc"] is not None:
        mub_days = float(mubasher_ohlc_to_prices(mub["ohlc"]).groupby("ticker").size().median())
        yahoo = data_dir / "stock_prices_full.csv"
        if not yahoo.exists():
            yahoo = data_dir / "stock_prices.csv"
        yahoo_days = 0.0
        if yahoo.exists():
            yp = pd.read_csv(yahoo, usecols=lambda c: c in ("Date", "ticker"))
            yahoo_days = float(yp.groupby("ticker").size().median()) if len(yp) else 0.0
        mub_long = mub_days >= 250 and mub_days >= yahoo_days
    use_mub = source == "mubasher" or (source == "auto" and mub_long)
    sources = {}
    if use_mub:
        if mub["ohlc"] is None:
            raise FileNotFoundError("No data/processed/ohlc_tdwl.csv. Run scripts/fetch_mubasher_ohlc.py first.")
        work = data_dir / "validation" / "_inputs"
        work.mkdir(parents=True, exist_ok=True)
        prices = work / "prices_tdwl.csv"
        px = mubasher_ohlc_to_prices(mub["ohlc"])
        px.to_csv(prices, index=False)
        ca = px.attrs.get("corporate_actions", [])
        sources["prices"] = "Mubasher TDWL OHLC (data/processed/ohlc_tdwl.csv)"
        sources["corporate_actions"] = (f"{len(ca)} opening gaps beyond the 10% daily limit back-adjusted: "
                                        + ", ".join(f"{e['ticker']} {e['date']} x{e['factor']}" for e in ca[:20])) if ca else "none found"
        sus = px.attrs.get("suspect_days", [])
        if sus:
            sources["suspect_price_days"] = "; ".join(
                f"{d['date']}: {d['stocks_gapping']} stocks gap beyond the daily limit at once "
                f"({', '.join(f'{t} x{r}' for t, r in d['gaps'].items())}), likely a data error, not adjusted"
                for d in sus)
        news = None
        if mub["news"] is not None:
            ev = mubasher_news_to_events(mub["news"], news_tz)
            clock = news_clock_check(ev)
            ev = attach_finbert(ev, data_dir)
            news = str(work / "news_tdwl.csv")
            ev.to_csv(news, index=False)
            sources["news"] = f"Mubasher TDWL news and announcements, timestamps read as {news_tz} ({len(ev)} items)"
        elif opt("news_real.csv"):
            news = opt("news_real.csv")
            sources["news"] = "GDELT headlines (data/news_real.csv)"
    else:
        prices = data_dir / "stock_prices_full.csv"
        if not prices.exists():
            prices = data_dir / "stock_prices.csv"
        sources["prices"] = f"Yahoo daily prices ({prices.name})"
        # Mubasher announcements are preferred to GDELT headlines when both exist:
        # they are company-specific and come from the exchange's own feed.
        news = None
        if mub["news"] is not None:
            work = data_dir / "validation" / "_inputs"
            work.mkdir(parents=True, exist_ok=True)
            ev = mubasher_news_to_events(mub["news"], news_tz)
            clock = news_clock_check(ev)
            ev = attach_finbert(ev, data_dir)
            news = str(work / "news_tdwl.csv")
            ev.to_csv(news, index=False)
            sources["news"] = f"Mubasher TDWL news and announcements, timestamps read as {news_tz} ({len(ev)} items)"
        elif opt("news_real.csv"):
            news = opt("news_real.csv")
            sources["news"] = "GDELT headlines (data/news_real.csv)"
    if opt("market_index.csv"):
        sources["market"] = "TASI index (data/market_index.csv)"
    if opt("macro_daily.csv"):
        sources["macro"] = "Brent, USD index, US 10y, VIX (data/macro_daily.csv)"
    out = Path(out) if out else data_dir / "validation"
    r = run_study(prices, out, opt("market_index.csv"), opt("macro_daily.csv"), news,
                  opt("raw_news_sample.csv"), opt("macro_indicators.csv"), dead_zone=dead_zone,
                  prototype_dataset_path=opt("processed/real_training_data.csv"))
    if skipped:
        if any(x.startswith("market_index.csv") for x in skipped):
            sources["market"] = "TASI index unavailable (download empty); market proxy is the equal-weight mean of the stocks"
        rest = [x for x in dict.fromkeys(skipped) if not x.startswith("market_index.csv")]
        if rest:
            sources["skipped_empty_files"] = ", ".join(rest)
    r["data_sources"] = sources
    if "clock" in locals():
        r["news_clock_check"] = clock
    r["settings"] = {**r.get("settings", {}), "news_tz": news_tz, "source": "mubasher" if use_mub else "yahoo"}
    (out / "validity_report.json").write_text(json.dumps(_clean(r), indent=2, default=str))
    return r
