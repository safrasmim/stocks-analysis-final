"""
fetch_mubasher_ohlc.py  --  download + parse Mubasher OHLC ZIPs
Requires data/processed/sid_map.json (run build_sid_map.py first)

Usage:
    python scripts/fetch_mubasher_ohlc.py --start 2022-01-01
"""

import argparse
import io
import json
import logging
import time
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

FILES_URL = "https://data-sa9.mubasher.net/pro_plus_archives/trades/tdwl/files.txt"
ZIP_URL   = "https://data-sa9.mubasher.net/pro_plus_archives/ohlc/tdwl/{d}.zip"
SID_MAP   = Path("data/processed/sid_map.json")
OUT_PATH  = Path("data/processed/ohlc_tdwl.csv")
TIMEOUT   = 60

LOG = logging.getLogger(__name__)

# CSV columns inside each ZIP file
HDR = "INS|TMIN|OP|HIG|LOW|CLS|VOL|TOVR|NOTR|VWAP|CIT|CIV|CITR|COT|COV|COTR|CHG|PCHG|MCAP|PER|PBR|PSR|PCR|DYR|LAST|CNV|CNT|PFCF|DY|TBQ|DA|TAQ|UTV|BBP|BAP|DTV"


def http_get(url, session, binary=False):
    for n in range(1, 4):
        try:
            r = session.get(url, timeout=TIMEOUT)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.content if binary else r.text
        except requests.RequestException as e:
            LOG.warning("attempt %d/3: %s", n, e)
            time.sleep(2 ** n)
    return None


def available_dates(session):
    txt = http_get(FILES_URL, session)
    if not txt:
        return []
    out = []
    for ln in txt.splitlines():
        p = ln.strip().split(",")[0].replace(".zip", "").strip()
        if p.isdigit() and len(p) == 8:
            try:  # files.txt also holds ids that look like dates (e.g. 20787397)
                d = datetime.strptime(p, "%Y%m%d")
            except ValueError:
                continue
            if datetime(2000, 1, 1) <= d <= datetime.now() + timedelta(days=1):
                out.append(p)
    LOG.info("files.txt: %d dates", len(out))
    return sorted(out)


def parse_csv_to_daily(raw_text, ticker, trade_date):
    """Aggregate minute-bar CSV into one daily OHLC row."""
    lines = raw_text.strip().splitlines()
    if len(lines) < 2:
        return None

    header = lines[0].split("|")
    ci = {c: i for i, c in enumerate(header)}

    op_list, hi_list, lo_list, cl_list, vol_list, tov_list = [], [], [], [], [], []

    for ln in lines[1:]:
        if not ln.strip():
            continue

        p = ln.split("|")

        def gf(name):
            ix = ci.get(name)
            if ix is None or ix >= len(p):
                return None
            try:
                return float(p[ix])
            except Exception:
                return None

        op = gf("OP")
        hi = gf("HIG")
        lo = gf("LOW")
        cl = gf("CLS")
        vo = gf("VOL")
        tv = gf("TOVR")
        if tv is not None:
            tov_list.append(tv)

        if op is not None:
            op_list.append(op)
        if hi is not None:
            hi_list.append(hi)
        if lo is not None:
            lo_list.append(lo)
        if cl is not None:
            cl_list.append(cl)
        if vo is not None:
            vol_list.append(vo)

    if not cl_list:
        return None

    return {
        "date": trade_date,
        "ticker": ticker,
        "open": op_list[0] if op_list else None,
        "high": max(hi_list) if hi_list else None,
        "low": min(lo_list) if lo_list else None,
        "close": cl_list[-1] if cl_list else None,
        "volume": sum(vol_list) if vol_list else None,
        "bars": len(cl_list),
        "turnover": sum(tov_list) if tov_list else None,
    }


def fetch_zip(date_str, session, sid_to_ticker):
    url = ZIP_URL.format(d=date_str)
    content = http_get(url, session, binary=True)
    if not content:
        return []

    rows = []
    trade_date = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:]}"

    try:
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            for fname in zf.namelist():
                sid = fname.replace(".csv", "").strip()
                tkr = sid_to_ticker.get(sid)
                if not tkr:
                    continue

                raw = zf.read(fname).decode("utf-8", errors="replace")
                row = parse_csv_to_daily(raw, tkr, trade_date)
                if row:
                    row["sid"] = sid
                    rows.append(row)
    except zipfile.BadZipFile:
        LOG.warning("bad zip: %s", date_str)

    return rows


def resolve_instrument_sids(session, sid_map, dates):
    """Keep one instrument SID per ticker.

    sid_map.json can list many ids per ticker (announcement ids as well as the
    instrument's). If two instruments map to one ticker, their daily rows
    collide and the price series jumps between them. The ZIP file names are
    instrument SIDs, so for each ticker this keeps the SID that appears in the
    latest ZIPs with the highest turnover (the main share line).
    """
    cand = {}
    for t, sids in sid_map.items():
        for sid in sids:
            cand.setdefault(str(sid), t)
    best, seen = {}, {}
    for ds in reversed(dates[-3:]):
        content = http_get(ZIP_URL.format(d=ds), session, binary=True)
        if not content:
            continue
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            for fname in zf.namelist():
                sid = fname.replace(".csv", "").strip()
                t = cand.get(sid)
                if not t:
                    continue
                row = parse_csv_to_daily(zf.read(fname).decode("utf-8", errors="replace"), t, ds)
                tov = (row or {}).get("turnover") or 0.0
                seen.setdefault(t, set()).add(sid)
                if tov >= best.get(t, (None, -1.0))[1]:
                    best[t] = (sid, tov)
        break
    multi = {t: sorted(v) for t, v in seen.items() if len(v) > 1}
    if multi:
        LOG.warning("%d tickers had more than one instrument SID; kept the highest-turnover one: %s",
                    len(multi), dict(list(multi.items())[:10]))
    return {sid: t for t, (sid, _) in best.items()}


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2022-01-01")
    p.add_argument("--end", default=datetime.now().strftime("%Y-%m-%d"))
    p.add_argument("--output", default=str(OUT_PATH))
    p.add_argument("--sleep", type=float, default=0.3)
    p.add_argument("--probe", action="store_true",
                   help="try every Sunday-Thursday date, not only those in files.txt (the list is a rolling window)")
    p.add_argument("--rebuild", action="store_true", help="refetch every date into a fresh file")
    a = p.parse_args()

    if not SID_MAP.exists():
        print("ERROR: sid_map.json not found. Run first:")
        print("  python scripts/build_sid_map.py")
        return 1

    sid_map = json.loads(SID_MAP.read_text(encoding="utf-8"))

    session = requests.Session()
    session.headers["User-Agent"] = "Mozilla/5.0"

    s_dt = datetime.strptime(a.start, "%Y-%m-%d")
    e_dt = datetime.strptime(a.end, "%Y-%m-%d")

    avail = set(available_dates(session))
    wanted = []
    cur = s_dt
    while cur <= e_dt:
        ds = cur.strftime("%Y%m%d")
        if ds in avail or (a.probe and cur.weekday() in (6, 0, 1, 2, 3)):
            wanted.append(ds)
        cur += timedelta(days=1)

    sid_to_ticker = resolve_instrument_sids(session, sid_map, sorted(avail))
    if not sid_to_ticker:
        LOG.error("Could not resolve instrument SIDs from the latest archive files.")
        return 1
    LOG.info("SID map: %d tickers resolved to one instrument SID each", len(sid_to_ticker))
    Path("data/processed/sid_resolved.json").write_text(
        json.dumps({t: s for s, t in sid_to_ticker.items()}, indent=2), encoding="utf-8")

    LOG.info("%d ZIP files available in requested range", len(wanted))

    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    done = set()
    existing = None

    if out.exists() and not a.rebuild:
        existing = pd.read_csv(out)
        old_tickers = set(existing["ticker"].astype(str)) if "ticker" in existing.columns else set()
        if "sid" not in existing.columns or old_tickers != set(sid_to_ticker.values()):
            # Built with an older SID map (possibly two instruments per ticker) or for
            # other tickers: start again so every row comes from the resolved SIDs.
            LOG.info("Existing file was built with a different SID map; rebuilding from scratch.")
            existing = None
        elif "date" in existing.columns:
            done = set(pd.to_datetime(existing["date"]).dt.strftime("%Y%m%d").tolist())

    todo = [d for d in wanted if d not in done]
    LOG.info("Fetching %d new dates...", len(todo))

    if not todo:
        LOG.info("No new dates to fetch. Output already up to date: %s", out)
        return 0

    new_rows = []
    for i, ds in enumerate(todo, 1):
        rows = fetch_zip(ds, session, sid_to_ticker)
        new_rows.extend(rows)
        LOG.info("[%d/%d] %s -> %d rows", i, len(todo), ds, len(rows))
        time.sleep(a.sleep)

    # If every requested date produced 0 rows, fail clearly
    if not new_rows:
        LOG.warning("No rows fetched for %d pending dates. Check sid_map.json and source availability.", len(todo))
        return 1

    ndf = pd.DataFrame(new_rows)

    if existing is not None and not existing.empty:
        combined = pd.concat([existing, ndf], ignore_index=True)
    else:
        combined = ndf

    combined["date"] = pd.to_datetime(combined["date"])
    combined = (
        combined
        .drop_duplicates(subset=["date", "ticker"])
        .sort_values(["ticker", "date"])
        .reset_index(drop=True)
    )

    combined.to_csv(out, index=False)

    print("=" * 55)
    print("SAVED  : " + str(out))
    print("ROWS   : " + str(len(combined)))
    print("RANGE  : " + str(combined["date"].min().date()) + " -> " + str(combined["date"].max().date()))
    print("TICKERS:")
    for t, n in combined["ticker"].value_counts().items():
        print("  " + str(t).ljust(8) + str(n) + " days")
    print("=" * 55)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())