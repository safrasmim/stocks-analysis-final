"""
fetch_news_gdelt.py
Collect real, timestamped English headlines about each Tadawul company from
the GDELT 2.0 DOC API (free, no key).  Run on your own machine:

    python scripts/fetch_news_gdelt.py --start 2022-01-01 --end 2026-02-28

Output: data/news_real.csv with
    ticker, published_at (UTC), text (headline), source (domain), url, language

Why GDELT: every record carries the time the article was first seen, which
lets the study prove that each headline was public before the 15:00 Riyadh
decision cutoff.  The API returns at most 250 records per query, so the
script walks through the period in monthly windows.  Arabic coverage can be
added with sourcelang:arabic and an Arabic sentiment model.
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.config import DATA_DIR, TICKERS

API = "https://api.gdeltproject.org/api/v2/doc/doc"

QUERIES = {
    "1120": '("Al Rajhi Bank" OR "Alrajhi Bank")',
    "1150": '("Alinma Bank")',
    "2010": '(SABIC OR "Saudi Basic Industries")',
    "7010": '("Saudi Telecom" OR "stc group")',
    "4325": '("Masar" AND Saudi)',
    "2222": '(Aramco)',
    "1211": '(Maaden OR "Saudi Arabian Mining")',
    "4110": '(Tawuniya)',
}


def fetch_window(query, start, end):
    params = {"query": f"{query} sourcelang:english", "mode": "artlist", "format": "json",
              "maxrecords": 250, "sort": "datedesc",
              "startdatetime": start.strftime("%Y%m%d%H%M%S"),
              "enddatetime": end.strftime("%Y%m%d%H%M%S")}
    r = requests.get(API, params=params, timeout=60)
    if r.status_code != 200 or not r.text.strip().startswith("{"):
        return []
    return r.json().get("articles", [])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2022-01-01")
    ap.add_argument("--end", default=pd.Timestamp.utcnow().strftime("%Y-%m-%d"))
    ap.add_argument("--sleep", type=float, default=5.0, help="seconds between calls (rate limit)")
    a = ap.parse_args()
    months = pd.date_range(a.start, a.end, freq="MS")
    rows = []
    for code, q in QUERIES.items():
        if code not in TICKERS:
            continue
        for m0 in months:
            m1 = min(m0 + pd.offsets.MonthBegin(1), pd.Timestamp(a.end))
            arts = fetch_window(q, m0, m1)
            for x in arts:
                rows.append({"ticker": code,
                             "published_at": pd.to_datetime(x.get("seendate"), format="%Y%m%dT%H%M%SZ", utc=True),
                             "text": x.get("title", ""), "source": x.get("domain", ""),
                             "url": x.get("url", ""), "language": x.get("language", "")})
            print(f"{code} {m0:%Y-%m}: {len(arts)} articles")
            time.sleep(a.sleep)
    df = pd.DataFrame(rows).drop_duplicates(subset=["ticker", "url"])
    df = df.sort_values("published_at")
    df.to_csv(DATA_DIR / "news_real.csv", index=False)
    print(f"Saved {len(df)} headlines to {DATA_DIR / 'news_real.csv'}")


if __name__ == "__main__":
    main()
