"""
probe_news_fields.py  --  which fields does the Mubasher feed send for each item?

    python scripts/probe_news_fields.py

Prints, for announcements and for news, the full header of the feed and two raw
records, then a sample of stored results announcements. It answers one
question: does the feed carry the announcement body (where the profit figures
are), or only the title?  Paste the output back.
"""
from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd

from src.config import DATA_DIR
from src.ingestion.mubasher_tdwl import (REQUEST_TYPE_ANNOUNCEMENT, REQUEST_TYPE_NEWS,
                                         MubasherRequestConfig, build_mix2_url, fetch_mix2_json)


def main() -> int:
    cfg = MubasherRequestConfig()
    now = datetime.now(timezone.utc)
    for name, rt, key, days in (("announcements", REQUEST_TYPE_ANNOUNCEMENT, "ANNL", 30),
                                ("news", REQUEST_TYPE_NEWS, "NWSL", 7)):
        url = build_mix2_url(rt=rt, config=cfg, start_dt=now - timedelta(days=days), end_dt=now)
        try:
            payload = fetch_mix2_json(url)
        except Exception as e:                                   # noqa: BLE001
            print(f"\n{name}: request failed: {e}")
            continue
        header = (payload.get("HED") or {}).get(key, "")
        recs = (payload.get("DAT") or {}).get(key) or []
        print(f"\n=== {name}: {len(recs)} records in the last {days} days ===")
        print("header fields:", header.split("|") if isinstance(header, str) else header)
        for r in recs[:2]:
            print("record:", str(r)[:700])
        lens = [max((len(x) for x in str(r).split("|")), default=0) for r in recs[:200]]
        if lens:
            print("longest field in a record (characters): median", int(pd.Series(lens).median()),
                  "max", max(lens))

    store = DATA_DIR / "ingested" / "tdwl_news_announcements.parquet"
    if store.exists():
        df = pd.read_parquet(store)
        print(f"\n=== stored items: {len(df)}; columns: {list(df.columns)} ===")
        res = df[df["headline"].astype(str).str.contains("result|profit|loss", case=False)]
        print(f"{len(res)} stored titles mention results, profit or loss; 15 of them:")
        for h in res["headline"].astype(str).head(15):
            print("  -", h[:200])
        if "body" in df.columns:
            print("items with a body:", int(df["body"].fillna("").astype(str).str.len().gt(0).sum()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
