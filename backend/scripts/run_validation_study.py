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
from src.research.adapters import find_mubasher, mubasher_news_to_events, mubasher_ohlc_to_prices
from src.research.study import run_study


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

    opt = lambda f: str(DATA_DIR / f) if (DATA_DIR / f).exists() else None
    mub = find_mubasher(DATA_DIR)
    use_mub = a.source == "mubasher" or (a.source == "auto" and mub["ohlc"] is not None)
    sources = {}
    if use_mub:
        if mub["ohlc"] is None:
            sys.exit("No data/processed/ohlc_tdwl.csv. Run scripts/fetch_mubasher_ohlc.py first.")
        work = DATA_DIR / "validation" / "_inputs"
        work.mkdir(parents=True, exist_ok=True)
        prices = work / "prices_tdwl.csv"
        mubasher_ohlc_to_prices(mub["ohlc"]).to_csv(prices, index=False)
        sources["prices"] = "Mubasher TDWL OHLC (data/processed/ohlc_tdwl.csv)"
        news = None
        if mub["news"] is not None:
            news = work / "news_tdwl.csv"
            ev = mubasher_news_to_events(mub["news"], a.news_tz)
            ev.to_csv(news, index=False)
            news = str(news)
            sources["news"] = f"Mubasher TDWL news and announcements, timestamps read as {a.news_tz} ({len(ev)} items)"
        elif opt("news_real.csv"):
            news = opt("news_real.csv")
            sources["news"] = "GDELT headlines (data/news_real.csv)"
    else:
        prices = DATA_DIR / "stock_prices_full.csv"
        if not prices.exists():
            prices = DATA_DIR / "stock_prices.csv"
        news = opt("news_real.csv")
        sources["prices"] = f"Yahoo daily prices ({prices.name})"
        if news:
            sources["news"] = "GDELT headlines (data/news_real.csv)"
    if opt("market_index.csv"):
        sources["market"] = "TASI index (data/market_index.csv)"
    if opt("macro_daily.csv"):
        sources["macro"] = "Brent, USD index, US 10y, VIX (data/macro_daily.csv)"

    out = Path(a.out) if a.out else DATA_DIR / "validation"
    r = run_study(prices, out, opt("market_index.csv"), opt("macro_daily.csv"),
                  news, opt("raw_news_sample.csv"), opt("macro_indicators.csv"),
                  dead_zone=a.dead_zone,
                  prototype_dataset_path=opt("processed/real_training_data.csv"))
    r["data_sources"] = sources
    r["settings"] = {**r.get("settings", {}), "news_tz": a.news_tz, "source": "mubasher" if use_mub else "yahoo"}
    (out / "validity_report.json").write_text(json.dumps(r, indent=2, default=str))
    print("Data:", json.dumps(sources, indent=2))
    for q in r["examiner_questions"]:
        print(f"[{q['status'].upper():5s}] {q['question']}\n        {q['evidence']}")


if __name__ == "__main__":
    main()
