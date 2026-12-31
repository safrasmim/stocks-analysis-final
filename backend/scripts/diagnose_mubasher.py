"""
diagnose_mubasher.py  --  why do older dates return 0 rows, and is a price jump real?

    python scripts/diagnose_mubasher.py --dates 20220104 20240102 20250902 20260705

For each date it lists what the archive ZIP holds and whether any of our SIDs
are in it, and it prints each stock's prices around the dates. Paste the
output back so the price pipeline can be fixed from facts, not guesses.
"""
import argparse
import io
import json
import zipfile
from pathlib import Path

import pandas as pd
import requests

FILES_URL = "https://data-sa9.mubasher.net/pro_plus_archives/trades/tdwl/files.txt"
ZIP_URL = "https://data-sa9.mubasher.net/pro_plus_archives/ohlc/tdwl/{d}.zip"
SID_MAP = Path("data/processed/sid_map.json")
OHLC = Path("data/processed/ohlc_tdwl.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dates", nargs="+", default=["20220104", "20240102", "20250902", "20260705"])
    a = ap.parse_args()
    s = requests.Session(); s.headers["User-Agent"] = "Mozilla/5.0"

    sid_map = json.loads(SID_MAP.read_text(encoding="utf-8")) if SID_MAP.exists() else {}
    sids = {str(x): t for t, v in sid_map.items() for x in v}
    print(f"sid_map.json: {len(sid_map)} tickers, {len(sids)} SIDs")
    for t, v in list(sid_map.items())[:10]:
        print(f"  {t}: {v}")

    r = s.get(FILES_URL, timeout=60)
    import re
    days = sorted(set(re.findall(r"20\d{6}", r.text)))
    print(f"\nfiles.txt lists {len(days)} dates, first {days[:1]}, last {days[-1:]}")
    by_year = pd.Series([d[:4] for d in days]).value_counts().sort_index()
    print("  dates per year:", dict(by_year))

    for d in a.dates:
        rr = s.get(ZIP_URL.format(d=d), timeout=60)
        print(f"\n{d}: HTTP {rr.status_code}, {len(rr.content)} bytes")
        if rr.status_code != 200:
            continue
        try:
            z = zipfile.ZipFile(io.BytesIO(rr.content))
        except zipfile.BadZipFile:
            print("  not a zip"); continue
        names = z.namelist()
        ours = [n for n in names if n.replace(".csv", "").strip() in sids]
        print(f"  {len(names)} files; {len(ours)} match our SIDs; first names: {names[:8]}")
        if names:
            head = z.read(names[0]).decode("utf-8", errors="replace").splitlines()[:2]
            print(f"  first file starts: {head}")

    if OHLC.exists():
        df = pd.read_csv(OHLC)
        df["date"] = pd.to_datetime(df["date"])
        print(f"\nohlc_tdwl.csv: {len(df)} rows, {df['ticker'].nunique()} tickers, "
              f"{df['date'].min().date()} to {df['date'].max().date()}")
        print("  rows per ticker:", df.groupby("ticker").size().to_dict())
        win = df[(df["date"] >= "2026-06-25") & (df["date"] <= "2026-07-12")]
        if not win.empty:
            print("\nCloses around 2026-07-05:")
            print(win.pivot_table(index="date", columns="ticker", values="close").round(2).to_string())


if __name__ == "__main__":
    main()
