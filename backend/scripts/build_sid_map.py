"""
build_sid_map.py  --  find the Mubasher SID for each ticker
Reads TSID from the ANNL mix2 response and saves a JSON mapping.

  python scripts/build_sid_map.py                      # the current universe
  python scripts/build_sid_map.py --all --since 2022-01-01
        # every ticker that published an announcement since 2022, so that
        # fetch_mubasher_ohlc.py downloads prices for the whole market and
        # select_universe.py can pick the most liquid stocks
"""
import argparse, json, sys, time
from datetime import datetime
from pathlib import Path
from urllib.parse import urlencode
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.universe import load_universe  # noqa: E402

TICKERS = sorted(load_universe().keys())
ALL = False
OUT     = Path("data/processed/sid_map.json")

# Date windows to search — go back further if ticker not found
WINDOWS = []  # filled in main(): one window per month, newest first


def month_windows(since: str):
    start = datetime.strptime(since, "%Y-%m-%d").replace(day=1)
    cur = datetime.now().replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    out = []
    while cur >= start:
        nxt = (cur.replace(day=28) + __import__("datetime").timedelta(days=4)).replace(day=1)
        out.append((cur.strftime("%Y%m%d000000"), nxt.strftime("%Y%m%d000000")))
        cur = (cur - __import__("datetime").timedelta(days=1)).replace(day=1)
    return out


def fetch_annl(sd, ed, session):
    params = {
        "SID":"sid","UID":"123","RT":25,"E":"TDWL","UE":"TDWL",
        "L":"EN","AE":1,"UNC":0,"M":1,"H":1,
        "SD":sd,"ED":ed,
    }
    url = "https://data-sa9.mubasher.net/mix2?" + urlencode(params)
    try:
        r = session.get(url, timeout=60)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        print("  fetch error:", e)
        return None


def extract_tsids(payload):
    """Return dict of ticker -> list of TSIDs from ANNL response."""
    result = {}
    hed = (payload.get("HED") or {}).get("ANNL") or ""
    recs = (payload.get("DAT") or {}).get("ANNL") or []
    if not hed or not recs:
        return result
    cols = hed.split("|")
    ci   = {c:i for i,c in enumerate(cols)}
    i_s    = ci.get("S")
    i_tsid = ci.get("TSID")
    i_si   = ci.get("SI")
    if i_s is None:
        return result
    for rec in recs:
        parts = rec.split("|")
        tkr   = parts[i_s].strip() if i_s < len(parts) else ""
        if not tkr or (not ALL and tkr not in TICKERS):
            continue
        tsids = []
        if i_tsid is not None and i_tsid < len(parts):
            v = parts[i_tsid].strip()
            if v:
                tsids += [x.strip() for x in v.split(",") if x.strip()]
        if i_si is not None and i_si < len(parts):
            v = parts[i_si].strip()
            if v:
                tsids += [x.strip() for x in v.split(",") if x.strip()]
        if tkr not in result:
            result[tkr] = []
        for sid in tsids:
            if sid and sid not in result[tkr]:
                result[tkr].append(sid)
    return result


def main():
    global TICKERS, ALL
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", nargs="*", help="default: the current universe")
    ap.add_argument("--all", action="store_true", help="map every ticker found in the feed")
    ap.add_argument("--since", default="2022-01-01", help="search announcements back to this date")
    a = ap.parse_args()
    ALL = a.all
    if a.tickers:
        TICKERS = sorted(a.tickers)
    WINDOWS[:] = month_windows(a.since)
    session = requests.Session()
    session.headers["User-Agent"] = "Mozilla/5.0"
    mapping = {}

    for sd, ed in WINDOWS:
        still_needed = [t for t in TICKERS if t not in mapping]
        if not still_needed and not ALL:
            break
        print("Searching", sd[:8], "->", ed[:8], "  mapped so far:", len(mapping))
        payload = fetch_annl(sd, ed, session)
        if not payload:
            time.sleep(3)
            continue
        found = extract_tsids(payload)
        for tkr, sids in found.items():
            if sids:
                if tkr not in mapping:
                    print("  FOUND", tkr, "->", sids)
                mapping.setdefault(tkr, [])
                for sid in sids:
                    if sid not in mapping[tkr]:
                        mapping[tkr].append(sid)
        time.sleep(1)

    print()
    print("=" * 50)
    print("MAPPING RESULT:")
    for t in (sorted(mapping) if ALL else TICKERS):
        sids = mapping.get(t, [])
        status = "OK  -> " + str(sids) if sids else "MISSING"
        print("  " + t.ljust(6) + status)
    missing = [t for t in TICKERS if t not in mapping]
    if missing:
        print("WARNING: no SID found for:", missing)
    print("=" * 50)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(mapping, indent=2))
    print("Saved to:", OUT)
    print()
    print("Next step:")
    print("  python scripts/fetch_mubasher_ohlc.py --start 2022-01-01")


if __name__ == "__main__":
    main()
