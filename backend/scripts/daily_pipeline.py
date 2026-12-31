"""
daily_pipeline.py
Production daily run: data checks, (re)training, gated signals, ledger, drift.
Schedule it after the Tadawul close, e.g. 16:00 Riyadh time Sunday-Thursday:

    cron:   0 13 * * 0-4  cd /app/backend && python scripts/daily_pipeline.py     (13:00 UTC)

    python scripts/daily_pipeline.py                 # normal run
    python scripts/daily_pipeline.py --retrain       # force a new model version
    python scripts/daily_pipeline.py --fetch         # refresh Mubasher prices first

Exit code 0 = ok, 1 = warnings (published with caveats), 2 = blocked (nothing published).
"""
import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.production.service import run_daily

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--fetch", action="store_true", help="run scripts/fetch_mubasher_ohlc.py first")
    ap.add_argument("--source", choices=["auto", "mubasher", "yahoo"], default="auto")
    ap.add_argument("--today", default=None, help="override today's date (YYYY-MM-DD) for back-runs")
    ap.add_argument("--allow-stale", action="store_true", help="publish even when prices are stale")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    if a.fetch:
        subprocess.run([sys.executable, str(Path(__file__).parent / "fetch_mubasher_ohlc.py")], check=True)
    r = run_daily(DATA_DIR, retrain=a.retrain, source=a.source, today=a.today, allow_stale=a.allow_stale)
    for s in r["steps"]:
        print(f"[{s['status'].upper():5s}] {s['step']}: {s['detail']}")
    sys.exit({"ok": 0, "warn": 1, "block": 2}[r["status"]])


if __name__ == "__main__":
    main()
