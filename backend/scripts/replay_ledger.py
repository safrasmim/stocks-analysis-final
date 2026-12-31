"""
replay_ledger.py
Rebuild what the live ledger would have recorded over a past period, with
the same code path and no look-ahead: on each trading day d the model is
trained only on rows whose label was known before d (dates up to d-2, since a
label needs the close of the following day), then scores day d.  Models are
refitted every --refit-days trading days, as the scheduled service would.

The replay is written to a separate ledger (data/production/replay_ledger.sqlite)
and is never mixed with the live one, because a replay, however careful, is
still a backtest.

    python scripts/replay_ledger.py --start 2025-06-01
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.production.ledger import Ledger
from src.production.service import load_inputs
from src.production.signals import score_latest, train_production_model

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", default=None)
    ap.add_argument("--refit-days", type=int, default=21)
    ap.add_argument("--source", default="auto")
    a = ap.parse_args()
    prices, market, desc = load_inputs(DATA_DIR, a.source)
    n = prices.groupby("ticker").size()
    prices = prices[prices["ticker"].isin(n[n >= 250].index)]
    days = sorted(prices["Date"].unique())
    start = pd.Timestamp(a.start); end = pd.Timestamp(a.end) if a.end else days[-1]
    run_days = [d for d in days if start <= d <= end]
    path = DATA_DIR / "production" / "replay_ledger.sqlite"
    if path.exists():
        path.unlink()
    led = Ledger(path)
    gate = {"tradable": False, "reason": "replay"}
    model, version = None, None
    for i, d in enumerate(run_days):
        pos = days.index(d)
        if model is None or i % a.refit_days == 0:
            cutoff = days[pos - 2] if pos >= 2 else None
            hist = prices[prices["Date"] <= cutoff]
            model, info, _ = train_production_model(hist, market)
            version = f"replay-{pd.Timestamp(d).strftime('%Y%m%d')}"
        today = prices[prices["Date"] <= d]
        scored = score_latest(model, today, gate, tickers=info["tickers"])
        scored["signals"] = [s for s in scored["signals"] if s["Date"] == pd.Timestamp(d).strftime("%Y-%m-%d")]
        led.record(scored, version, "replay")
    led.score(prices, market)
    tr = led.track_record()
    print(f"Replay {run_days[0].date()} to {run_days[-1].date()} on {desc}: {tr['scored']} scored signals over "
          f"{tr['days']} days, hit rate {tr.get('hit_rate', float('nan')):.3f}, "
          f"gross long-short {tr.get('mean_daily_ls_bps_gross', float('nan')):.1f} bps/day, "
          f"gross Sharpe {tr.get('ann_sharpe_gross') or float('nan'):.2f}")


if __name__ == "__main__":
    main()
