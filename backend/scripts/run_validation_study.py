"""
run_validation_study.py
One command for the thesis results chapter.

    python scripts/run_validation_study.py                     # best data available
    python scripts/run_validation_study.py --source mubasher   # TDWL OHLC + announcements
    python scripts/run_validation_study.py --source yahoo --fetch
    python scripts/run_validation_study.py --news-tz Asia/Riyadh   # timestamp sensitivity

Data, in order of preference (--source auto):
  1. Mubasher TDWL: data/processed/ohlc_tdwl.csv and
     data/ingested/tdwl_news_announcements.parquet (from the live pipeline)
  2. Yahoo / GDELT: data/stock_prices_full.csv (else data/stock_prices.csv),
     data/news_real.csv
Always used when present:
  data/market_index.csv  TASI index -> excess returns over the market
  data/macro_daily.csv   Brent, USD index, US 10y, VIX (lagged one day)
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
try:
    from src.config import DATA_DIR
except Exception:            # the study needs only pandas/scikit-learn, not the API settings
    DATA_DIR = Path(__file__).resolve().parent.parent / "data"
from src.research.runner import run_validation


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true", help="download Yahoo prices, TASI, macro and GDELT news first")
    ap.add_argument("--source", choices=["auto", "mubasher", "yahoo"], default="auto")
    ap.add_argument("--news-tz", default="UTC",
                    help="clock used by Mubasher timestamps (UTC as tagged by the ingester, or Asia/Riyadh)")
    ap.add_argument("--dead-zone", type=float, default=0.0)
    ap.add_argument("--out", default=None, help="output folder (default data/validation)")
    a = ap.parse_args()
    here = Path(__file__).parent
    if a.fetch:
        subprocess.run([sys.executable, str(here / "fetch_macro_market.py")], check=True)
        subprocess.run([sys.executable, str(here / "fetch_news_gdelt.py")], check=True)

    r = run_validation(DATA_DIR, a.source, a.news_tz, a.dead_zone, Path(a.out) if a.out else None)
    sources = r["data_sources"]
    print("Data:", json.dumps(sources, indent=2))
    for q in r["examiner_questions"]:
        print(f"[{q['status'].upper():5s}] {q['question']}\n        {q['evidence']}")


if __name__ == "__main__":
    main()
