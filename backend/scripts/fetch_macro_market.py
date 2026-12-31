"""
fetch_macro_market.py
Download real, daily market and macro series and the TASI index, and save
them in the formats the research study expects.  Run on your own machine:

    python scripts/fetch_macro_market.py --start 2018-01-01

Outputs
  data/market_index.csv   Date, Close                        (TASI, ^TASI.SR)
  data/macro_daily.csv    date, brent_ret_1, brent_ret_5, usd_index_ret_5,
                          us10y_change_5, vix_level, source
  data/stock_prices_full.csv  every stock in the universe (src/universe.py), adjusted OHLCV

Daily market series are used instead of monthly GDP or CPI because they are
observed without revision and without a publication lag.  Monthly releases
(SAMA repo rate, Saudi CPI) can be added to data/macro_releases.csv with a
release_date column; the study lags them to that date automatically.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.config import DATA_DIR
from src.universe import load_universe

TICKERS = load_universe()  # core stocks plus data/registry/universe.json

SERIES = {
    "brent": "BZ=F",          # Brent crude futures
    "usd_index": "DX-Y.NYB",  # US dollar index (SAR is pegged to USD)
    "us10y": "^TNX",          # US 10-year Treasury yield x10
    "vix": "^VIX",            # global risk appetite
}


def _download(symbol, start, end):
    """Download one Yahoo series; return an empty frame (never raise) on failure."""
    import yfinance as yf
    try:
        df = yf.download(symbol, start=start, end=end, progress=False, auto_adjust=True)
    except Exception as e:  # network, Yahoo API changes, delisted symbols
        print(f"  {symbol}: download failed ({e})")
        return pd.DataFrame(columns=["Date", "Open", "High", "Low", "Close", "Volume"])
    if df is None or df.empty:
        return pd.DataFrame(columns=["Date", "Open", "High", "Low", "Close", "Volume"])
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    df = df.reset_index().rename(columns={"index": "Date", "Datetime": "Date"})
    df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None).dt.normalize()
    return df.dropna(subset=["Close"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2018-01-01")
    ap.add_argument("--end", default=None)
    a = ap.parse_args()
    failed = []

    # 1. Stock prices first: they are the one input the study cannot do without.
    rows = []
    for code, info in TICKERS.items():
        d = _download(f"{code}.SR", a.start, a.end)
        if d.empty:
            print(f"  {code}: no data"); failed.append(f"{code}.SR"); continue
        d["ticker"] = code; d["name"] = info["name"]; d["source"] = "yahoo"
        rows.append(d[["Date", "Open", "High", "Low", "Close", "Volume", "ticker", "name", "source"]])
        print(f"  {code} {info['name']}: {len(d)} rows")
    if rows:
        pd.concat(rows).to_csv(DATA_DIR / "stock_prices_full.csv", index=False)
        print(f"stock_prices_full: {sum(len(r) for r in rows)} rows")

    # 2. TASI index. An empty file is never written, because the study would
    # read it as a market index with no rows.
    tasi = _download("^TASI.SR", a.start, a.end)
    print(f"TASI: {len(tasi)} rows")
    if len(tasi):
        tasi[["Date", "Close"]].to_csv(DATA_DIR / "market_index.csv", index=False)
    else:
        failed.append("^TASI.SR")

    # 3. Daily macro series; any that fail are left out.
    frames = {}
    for name, sym in SERIES.items():
        d = _download(sym, a.start, a.end)
        print(f"{name} ({sym}): {len(d)} rows")
        if d.empty:
            failed.append(sym); continue
        frames[name] = d.set_index("Date")["Close"]
    if frames:
        m = pd.DataFrame(frames).sort_index().ffill()
        out = pd.DataFrame(index=m.index)
        if "brent" in m:
            out["brent_ret_1"] = m["brent"].pct_change()
            out["brent_ret_5"] = m["brent"].pct_change(5)
        if "usd_index" in m:
            out["usd_index_ret_5"] = m["usd_index"].pct_change(5)
        if "us10y" in m:
            out["us10y_change_5"] = m["us10y"].diff(5) / 10
        if "vix" in m:
            out["vix_level"] = m["vix"]
        out = out.reset_index().rename(columns={"index": "date", "Date": "date"})
        out["source"] = "yahoo"
        # US and oil markets close after Tadawul; the study lags each value by one
        # business day so the Riyadh decision only sees the previous US close.
        out.to_csv(DATA_DIR / "macro_daily.csv", index=False)
        print(f"macro_daily: {len(out)} rows")

    if failed:
        print("\nNo data for: " + ", ".join(failed))
        print("If every symbol failed, Yahoo changed its API: run  pip install -U yfinance  and try again.")
        if not rows:
            sys.exit(1)


if __name__ == "__main__":
    main()
