"""
run_validation_study.py
One command for the thesis results chapter.

    python scripts/run_validation_study.py            # whatever data exists
    python scripts/run_validation_study.py --fetch    # download real data first

Uses real files when present:
  data/stock_prices_full.csv (else data/stock_prices.csv)
  data/market_index.csv      TASI index -> excess returns over the market
  data/macro_daily.csv       Brent, USD index, US 10y, VIX (lagged one day)
  data/news_real.csv         timestamped GDELT headlines
"""
import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.config import DATA_DIR
from src.research.study import run_study


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--dead-zone", type=float, default=0.0)
    a = ap.parse_args()
    here = Path(__file__).parent
    if a.fetch:
        subprocess.run([sys.executable, str(here / "fetch_macro_market.py")], check=True)
        subprocess.run([sys.executable, str(here / "fetch_news_gdelt.py")], check=True)
    prices = DATA_DIR / "stock_prices_full.csv"
    if not prices.exists():
        prices = DATA_DIR / "stock_prices.csv"
    opt = lambda f: str(DATA_DIR / f) if (DATA_DIR / f).exists() else None
    r = run_study(prices, DATA_DIR / "validation", opt("market_index.csv"), opt("macro_daily.csv"),
                  opt("news_real.csv"), opt("raw_news_sample.csv"), opt("macro_indicators.csv"),
                  dead_zone=a.dead_zone)
    for q in r["examiner_questions"]:
        print(f"[{q['status'].upper():5s}] {q['question']}\n        {q['evidence']}")


if __name__ == "__main__":
    main()
