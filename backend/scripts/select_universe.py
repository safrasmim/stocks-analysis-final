"""
select_universe.py  --  choose the study's stocks by liquidity, from data

Ranks every stock in data/processed/ohlc_tdwl.csv by its median daily traded
value (close x volume) over the last year, keeps those with enough history,
and saves the top N to data/registry/universe.json. The fetch scripts, the
study and the hybrid engine then use the core stocks plus this list.

    python scripts/select_universe.py --top 30

A rule stated in advance (most traded, enough history) avoids picking stocks
because they happened to look predictable, and liquid stocks are the ones a
strategy could actually trade at the assumed cost.
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.universe import UNIVERSE_FILE, load_universe  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ohlc", default="data/processed/ohlc_tdwl.csv")
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--min-days", type=int, default=100,
                    help="trading days in the Mubasher file; the long price history comes from Yahoo")
    ap.add_argument("--lookback-days", type=int, default=250, help="window for the liquidity ranking")
    a = ap.parse_args()

    df = pd.read_csv(a.ohlc)
    df.columns = [c.lower() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"])
    df["ticker"] = df["ticker"].astype(str)
    df["value"] = df["close"] * df["volume"]
    last = df["date"].max()
    recent = df[df["date"] > last - pd.Timedelta(days=int(a.lookback_days * 1.45))]
    stats = pd.DataFrame({
        "days": df.groupby("ticker").size(),
        "first": df.groupby("ticker")["date"].min().dt.date.astype(str),
        "median_value_sar": recent.groupby("ticker")["value"].median(),
    }).dropna()
    eligible = stats[stats["days"] >= a.min_days].sort_values("median_value_sar", ascending=False)
    chosen = eligible.head(a.top)
    if chosen.empty:
        longest = int(stats["days"].max()) if len(stats) else 0
        raise SystemExit(f"No stock has {a.min_days} trading days in {a.ohlc}; the longest has {longest}. "
                         "The price file is too short: check that fetch_mubasher_ohlc.py downloaded the "
                         "older dates (scripts/diagnose_mubasher.py shows why it did not), or lower --min-days.")

    known = load_universe()
    tickers = {t: {"name": known.get(t, {}).get("name", t),
                   "sector": known.get(t, {}).get("sector", "General"),
                   "description": known.get(t, {}).get("description", ""),
                   "median_value_sar": round(float(r.median_value_sar)),
                   "days": int(r.days)} for t, r in chosen.iterrows()}
    UNIVERSE_FILE.parent.mkdir(parents=True, exist_ok=True)
    UNIVERSE_FILE.write_text(json.dumps({
        "rule": f"top {a.top} by median daily traded value over the last {a.lookback_days} trading days, "
                f"at least {a.min_days} trading days of history",
        "as_of": str(last.date()),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tickers": tickers,
    }, indent=2), encoding="utf-8")
    print(f"{len(stats)} stocks in the price file, {len(eligible)} with at least {a.min_days} days.")
    print(chosen.to_string())
    print(f"Saved {len(chosen)} stocks to {UNIVERSE_FILE}")
    print("Next: python scripts/fetch_macro_market.py   (long adjusted price history for these stocks)")
    print("      python scripts/fetch_tdwl_news_announcements.py --backfill-from 2022-01-01")


if __name__ == "__main__":
    main()
