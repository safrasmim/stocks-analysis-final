"""
Tests for the production layer.  Run:  python tests/test_production.py  (or pytest)
They check what a reviewer of a live system would ask: stale data blocks
publication, published signals are never rewritten, outcomes are scored
against the right day, the evidence gate refuses to call an unproven model
tradable, and the whole daily run works end to end.
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.production.data_quality import check_prices
from src.production.ledger import Ledger
from src.production.monitor import psi
from src.production.registry import Registry, data_hash
from src.production.signals import evidence_gate


def _prices(n=400, tickers=("1120", "2010", "7010"), end="2026-02-19", seed=0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(end=end, periods=n)
    out = []
    for t in tickers:
        c = 50 * np.exp(np.cumsum(rng.normal(0, 0.012, n)))
        out.append(pd.DataFrame({"Date": days, "Open": c, "High": c * 1.01, "Low": c * 0.99, "Close": c,
                                 "Volume": rng.integers(1e5, 1e6, n), "ticker": t}))
    return pd.concat(out, ignore_index=True)


def test_quality_blocks_stale_and_bad_prices():
    p = _prices()
    assert check_prices(p, pd.Timestamp("2026-02-20")).status in ("ok", "warn")
    assert check_prices(p, pd.Timestamp("2026-03-15")).status == "block"           # weeks old
    bad = p.copy(); bad.loc[bad.index[-1], "Close"] = 0
    assert check_prices(bad, pd.Timestamp("2026-02-20")).status == "block"
    jump = p.copy(); jump.loc[jump.index[-5], "Close"] *= 1.5                       # beyond the 10% limit
    rep = check_prices(jump, pd.Timestamp("2026-02-20"))
    assert any(c.name == "price_limit" and c.status == "warn" for c in rep.checks)


def test_ledger_never_rewrites_and_scores_next_day():
    with tempfile.TemporaryDirectory() as d:
        led = Ledger(Path(d) / "l.sqlite")
        sig = {"gate": {"tradable": False}, "signals": [
            {"Date": "2026-02-18", "ticker": "1120", "prob_outperform": 0.6, "signal": "overweight",
             "action": "monitor only"}]}
        assert led.record(sig, "v1", "h") == 1
        sig["signals"][0]["prob_outperform"] = 0.1                                   # attempted rewrite
        assert led.record(sig, "v1", "h") == 0
        assert led.frame()["prob"].iloc[0] == 0.6
        p = pd.DataFrame({"Date": ["2026-02-18", "2026-02-19"] * 2, "ticker": ["1120", "1120", "2010", "2010"],
                          "Close": [100, 110, 100, 100]})
        assert led.score(p) == 1
        # 1120 +10%, universe mean +5%, so excess +5%
        assert abs(led.frame()["realised_excess"].iloc[0] - 0.05) < 1e-9
        tr = led.track_record()
        assert tr["scored"] == 1 and tr["hit_rate"] == 1.0


def test_gate_refuses_unproven_model():
    rep = {"results": [{"model": "logistic:price", "auc": 0.50, "backtest_10bps": {"net_sharpe": -1.5},
                        "breakeven_cost_bps": 0.5}],
           "robustness": {"multiple_testing": {"rows": [{"model": "logistic:price", "p_holm": 1.0}]}}}
    g = evidence_gate(rep)
    assert not g["tradable"] and "No demonstrated edge" in g["reason"]
    rep["results"][0]["backtest_10bps"]["net_sharpe"] = 1.2
    rep["robustness"]["multiple_testing"]["rows"][0]["p_holm"] = 0.01
    assert evidence_gate(rep)["tradable"]
    assert not evidence_gate(None)["tradable"]


def test_registry_and_hash():
    p = _prices()
    assert data_hash(p) == data_hash(p.sample(frac=1, random_state=1))             # order-independent
    with tempfile.TemporaryDirectory() as d:
        reg = Registry(Path(d))
        v = reg.save({"w": 1}, {"data_hash": data_hash(p)})
        m, meta = reg.load()
        assert m == {"w": 1} and meta["version"] == v


def test_psi_detects_shift():
    rng = np.random.default_rng(1)
    a = rng.normal(0, 1, 5000)
    assert psi(a, rng.normal(0, 1, 1000)) < 0.1
    assert psi(a, rng.normal(1.5, 1, 1000)) > 0.25


def test_daily_run_end_to_end():
    from src.production.service import run_daily
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        _prices().to_csv(d / "stock_prices.csv", index=False)
        r = run_daily(d, today="2026-02-20")
        assert r["published"] and len(r["signals"]["signals"]) == 3
        assert all(s["action"] == "monitor only" for s in r["signals"]["signals"])   # no validation report
        assert (d / "production" / "daily_report.json").exists()
        again = run_daily(d, today="2026-02-20")                                     # idempotent publication
        assert "0 new ledger rows" in next(s["detail"] for s in again["steps"] if s["step"] == "publish")
        stale = run_daily(d, today="2026-04-01")
        assert not stale["published"] and stale["status"] == "block"



def test_alerts_audit_and_model_card():
    import os
    from src.production import alerts, audit
    from src.production.model_card import render
    rep = {"status": "block", "run_at": "2026-02-20T13:00:00", "steps": [
        {"step": "quality", "status": "block", "detail": "freshness: stale"}, {"step": "load", "status": "ok", "detail": ""}]}
    msg = alerts.build_message(rep)["text"]
    assert "BLOCK" in msg and "quality" in msg and "load" not in msg
    os.environ.pop("ALERT_WEBHOOK_URL", None)
    assert alerts.notify(rep) is False                      # no webhook: logged only, never raises
    assert alerts.notify({**rep, "status": "ok"}) is False
    os.environ["ALERT_WEBHOOK_URL"] = "http://insecure.example"
    assert alerts.notify(rep) is False                      # plain http refused
    os.environ.pop("ALERT_WEBHOOK_URL")
    with tempfile.TemporaryDirectory() as d:
        audit.append(Path(d) / "a.jsonl", {"job": "x"}); audit.append(Path(d) / "a.jsonl", {"job": "y"})
        assert [e["job"] for e in audit.tail(Path(d) / "a.jsonl")] == ["x", "y"]
    card = render({"version": "v1", "features": ["ret_1"], "tickers": ["1120"]}, {"tradable": False, "reason": "No edge."})
    assert "NOT PASSED" in card and "Not investment advice" in card

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
