"""
signals.py
Train the production model and score the latest day.

Design rules carried over from the research study:
  * the production model is exactly a configuration that was evaluated out of
    sample (price-only regularised logistic regression on next-day excess
    return), retrained on all labelled history;
  * features for day t use closes up to t only, so a signal computed after the
    15:00 Riyadh close is a forecast for the close-to-close return of t+1;
  * every signal carries the evidence gate: if the out-of-sample study did not
    show a significant, cost-surviving edge, the service still publishes the
    probabilities but marks them 'no demonstrated edge - do not trade'.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from ..research import baselines
from ..research.features_price import PRICE_FEATURES, add_price_features
from ..research.study import build_panel


def train_production_model(prices: pd.DataFrame, market: Optional[pd.DataFrame] = None,
                           min_rows_per_ticker: int = 250):
    # Same universe rule as the validation study: too little history, no model.
    n = prices.groupby("ticker").size()
    prices = prices[prices["ticker"].isin(n[n >= min_rows_per_ticker].index)]
    panel, _, _, _ = build_panel(prices, market)
    panel = panel[panel["keep"]].dropna(subset=PRICE_FEATURES[:4] + ["y"])
    X = panel[PRICE_FEATURES].replace([np.inf, -np.inf], np.nan).values.astype(float)
    y = panel["y"].values.astype(int)
    model = baselines.make_logit().fit(X, y)
    info = {"rows": int(len(panel)), "tickers": sorted(panel["ticker"].unique().tolist()),
            "train_start": str(panel["Date"].min().date()), "train_end": str(panel["Date"].max().date()),
            "features": PRICE_FEATURES, "model": "logistic regression (C=0.1, standardised, median imputation)",
            "target": "sign of next-day excess return", "up_share": float(y.mean())}
    return model, info, panel


def evidence_gate(report: Optional[Dict], model_key: str = "logistic:price",
                  alpha: float = 0.05, cost_bps: int = 10) -> Dict:
    """Decide from the validity report whether signals may be acted on."""
    if not report:
        return {"tradable": False, "reason": "No validation report found; run the validation study first."}
    res = {r["model"]: r for r in report.get("results", [])}
    mt = {r["model"]: r for r in report.get("robustness", {}).get("multiple_testing", {}).get("rows", [])}
    r = res.get(model_key)
    if r is None:
        return {"tradable": False, "reason": f"{model_key} was not evaluated in the validation report."}
    p_holm = mt.get(model_key, {}).get("p_holm")
    sharpe = r.get("backtest_10bps", {}).get("net_sharpe")
    be = r.get("breakeven_cost_bps")
    ok_sig = p_holm is not None and p_holm < alpha
    ok_cost = sharpe is not None and sharpe > 0
    reasons = []
    if not ok_sig:
        reasons.append(f"out-of-sample direction is not significant after multiple-testing correction "
                       f"(Holm p = {p_holm:.3f})" if p_holm is not None else "no multiple-testing result")
    if not ok_cost:
        reasons.append(f"net Sharpe at {cost_bps} bps is {sharpe:.2f}; break-even cost is {be:.1f} bps"
                       if sharpe is not None and be is not None else "no cost-adjusted result")
    cands = []
    for k, x in res.items():
        cands.append({"model": k, "holm_p": mt.get(k, {}).get("p_holm"), "auc": x.get("auc"),
                      "net_sharpe_10bps": x.get("backtest_10bps", {}).get("net_sharpe"),
                      "breakeven_cost_bps": x.get("breakeven_cost_bps")})
    cands.sort(key=lambda c: (c["holm_p"] if c["holm_p"] is not None else 1.0))
    return {"tradable": ok_sig and ok_cost, "model": model_key, "candidates": cands, "holm_p": p_holm, "net_sharpe_10bps": sharpe,
            "breakeven_cost_bps": be, "auc": r.get("auc"), "report_generated_at": report.get("generated_at"),
            "reason": "Out-of-sample evidence supports trading." if ok_sig and ok_cost else
                      "No demonstrated edge, so signals are for monitoring only: " + "; ".join(reasons) + "."}


def score_latest(model, prices: pd.DataFrame, gate: Dict, band: float = 0.02,
                 tickers=None) -> Dict:
    if tickers:
        prices = prices[prices["ticker"].astype(str).isin([str(t) for t in tickers])]
    f = add_price_features(prices)
    f["Date"] = pd.to_datetime(f["Date"]).dt.normalize()
    last = f.groupby("ticker")["Date"].transform("max")
    today = f[f["Date"] == last].copy()
    X = today[PRICE_FEATURES].replace([np.inf, -np.inf], np.nan).values.astype(float)
    p = model.predict_proba(X)[:, 1]
    today["prob_outperform"] = p
    today["signal"] = np.where(p > 0.5 + band, "overweight", np.where(p < 0.5 - band, "underweight", "neutral"))
    if not gate.get("tradable"):
        today["action"] = "monitor only"
    else:
        today["action"] = today["signal"]
    today["rank"] = today["prob_outperform"].rank(ascending=False).astype(int)
    rows = today.sort_values("rank")[["ticker", "Date", "prob_outperform", "signal", "action", "rank",
                                     "ret_1", "ret_5", "vol_20"]]
    rows["Date"] = rows["Date"].dt.strftime("%Y-%m-%d")
    return {"as_of": rows["Date"].max(), "forecast_for": "next trading day close-to-close excess return",
            "gate": gate, "signals": rows.to_dict("records")}
