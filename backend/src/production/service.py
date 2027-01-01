"""
service.py
The daily run, in order:

  1. load data (Mubasher TDWL if present, else Yahoo files)
  2. data-quality checks; a 'block' stops publication
  3. retrain if asked, if no model exists, or if the model is older than max_model_age_days
  4. evidence gate from the latest validity report
  5. score the latest day and append to the ledger (never overwritten)
  6. score earlier ledger rows whose outcome is now known
  7. feature drift against the training sample
  8. write data/production/daily_report.json, served by the API

Each step is logged, and the report records the model version and data hash
behind every number, so a published signal can always be traced.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from ..research.adapters import find_mubasher, mubasher_ohlc_to_prices
from ..universe import load_universe
from ..research.features_price import PRICE_FEATURES
from ..research.study import _clean
from . import alerts, audit, model_card
from .data_quality import check_prices
from .ledger import Ledger
from .monitor import drift
from .registry import Registry, code_version, data_hash
from .signals import evidence_gate, score_latest, train_production_model

log = logging.getLogger("production")


def load_inputs(data_dir: Path, source: str = "auto"):
    """Prices for the study universe. In auto mode the source with the longer
    history per stock is used, as in the validation study: Mubasher's archive
    is a rolling window of about a year, Yahoo's adjusted prices go back to 2018."""
    data_dir = Path(data_dir)
    mub = find_mubasher(data_dir)
    yahoo = data_dir / "stock_prices_full.csv"
    yahoo = yahoo if yahoo.exists() else data_dir / "stock_prices.csv"
    try:
        universe = set(load_universe())
    except Exception:
        universe = set()

    def median_days(df):
        d = df[df["ticker"].astype(str).isin(universe)] if universe else df
        return float(d.groupby("ticker").size().median()) if len(d) else 0.0

    mub_px = mubasher_ohlc_to_prices(mub["ohlc"]) if mub["ohlc"] is not None else None
    yh_px = pd.read_csv(yahoo) if yahoo.exists() else None
    if source == "mubasher" or (source == "auto" and mub_px is not None and
                                (yh_px is None or median_days(mub_px) >= median_days(yh_px))):
        if mub_px is None:
            raise FileNotFoundError("data/processed/ohlc_tdwl.csv not found")
        prices, desc = mub_px, "Mubasher TDWL OHLC"
    else:
        if yh_px is None:
            raise FileNotFoundError("no price file found (stock_prices_full.csv or ohlc_tdwl.csv)")
        prices, desc = yh_px, f"Yahoo daily prices ({yahoo.name})"
    prices["ticker"] = prices["ticker"].astype(str)
    prices["Date"] = pd.to_datetime(prices["Date"]).dt.normalize()
    if universe and prices["ticker"].isin(universe).any():
        # The service scores the same stocks the study validated, not every listed stock.
        prices = prices[prices["ticker"].isin(universe)].reset_index(drop=True)
        desc += f", {prices['ticker'].nunique()} study stocks"
    market = pd.read_csv(data_dir / "market_index.csv") if (data_dir / "market_index.csv").exists() else None
    return prices, market, desc


def run_daily(data_dir: Path, retrain: bool = False, source: str = "auto",
              today: Optional[str] = None, max_model_age_days: int = 30,
              allow_stale: bool = False, triggered_by: str = "cli") -> Dict:
    data_dir = Path(data_dir)
    out_dir = data_dir / "production"
    out_dir.mkdir(parents=True, exist_ok=True)
    reg = Registry(out_dir / "models")
    ledger = Ledger(out_dir / "ledger.sqlite")
    report: Dict = {"run_at": pd.Timestamp.utcnow().isoformat(), "steps": []}

    def step(name, status, detail):
        report["steps"].append({"step": name, "status": status, "detail": detail})
        getattr(log, "warning" if status != "ok" else "info")("%s: %s", name, detail)

    prices, market, desc = load_inputs(data_dir, source)
    h = data_hash(prices)
    report["data"] = {"source": desc, "hash": h, "rows": int(len(prices)),
                      "tickers": sorted(prices["ticker"].unique().tolist())}
    step("load", "ok", f"{desc}, {len(prices)} rows, hash {h}")

    q = check_prices(prices, pd.Timestamp(today) if today else None)
    report["quality"] = q.to_dict()
    step("quality", q.status, "; ".join(f"{c.name}: {c.detail}" for c in q.checks if c.status != "ok") or "all checks passed")

    need_train = retrain or not reg.versions()
    if not need_train:
        _, meta = reg.load()
        age = (pd.Timestamp.utcnow() - pd.Timestamp(meta["saved_at"])).days
        need_train = age > max_model_age_days
    if need_train:
        model, info, panel = train_production_model(prices, market)
        meta = {**info, "data_hash": h, "data_source": desc, "code_version": code_version(data_dir.parent.parent)}
        version = reg.save(model, meta)
        step("train", "ok", f"trained {version} on {info['rows']} stock-days {info['train_start']} to {info['train_end']}")
    model, meta = reg.load()
    report["model"] = meta

    vr = data_dir / "validation" / "validity_report.json"
    gate = evidence_gate(json.loads(vr.read_text()) if vr.exists() else None)
    report["gate"] = gate
    model_card.write(reg.root / meta["version"], meta, gate)
    step("evidence_gate", "ok" if gate["tradable"] else "warn", gate["reason"])

    if q.status == "block" and not allow_stale:
        report["published"] = False
        step("publish", "block", "data-quality block: no signals published")
    else:
        scored = score_latest(model, prices, gate, tickers=meta.get("tickers"))
        n = ledger.record(scored, meta["version"], h)
        report["signals"] = scored
        report["published"] = True
        step("publish", "ok", f"{len(scored['signals'])} signals for {scored['as_of']}, {n} new ledger rows")

    n_scored = ledger.score(prices, market)
    report["track_record"] = ledger.track_record()
    step("score_ledger", "ok", f"{n_scored} earlier signals scored against realised returns")

    from ..research.features_price import add_price_features
    f = add_price_features(prices)
    f["Date"] = pd.to_datetime(f["Date"])
    cut = pd.Timestamp(meta["train_end"])
    recent = f[f["Date"] > f["Date"].max() - pd.Timedelta(days=60)]
    train = f[f["Date"] <= cut]
    report["drift"] = drift(train, recent, PRICE_FEATURES)
    step("drift", report["drift"]["status"], f"max PSI {report['drift']['max_psi']:.3f} over the last 60 days")

    statuses = [s["status"] for s in report["steps"]]
    report["status"] = "block" if "block" in statuses else "warn" if "warn" in statuses else "ok"
    (out_dir / "daily_report.json").write_text(json.dumps(_clean(report), indent=2, default=str))
    audit.append(out_dir / "audit.jsonl", {"job": "daily_run", "triggered_by": triggered_by,
                                           "args": {"retrain": retrain, "source": source, "today": today},
                                           "status": report["status"], "model_version": meta["version"],
                                           "data_hash": h, "published": report.get("published")})
    report["alert_sent"] = alerts.notify(report)
    return report
