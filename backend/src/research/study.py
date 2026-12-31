"""
study.py
End-to-end, leakage-safe study and validity report.

    python -m src.research.study --prices data/stock_prices.csv \
        [--market data/market_index.csv] [--macro data/macro_daily.csv] \
        [--news data/news_real.csv] [--legacy-news data/raw_news_sample.csv]

Writes data/validation/validity_report.json, which the API serves to the
"Validity Lab" page.  Every number in the thesis results chapter should come
from this file so that the text and the app can never disagree.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

from . import alignment, backtest, baselines, data_audit, event_study, leakage, reaction, robustness, stats_tests
from .features_price import PRICE_FEATURES, add_price_features, assert_no_lookahead
from .labels import add_targets, make_returns
from .metrics import classification_report
from .news_features import FINBERT_FEATURES, NEWS_FEATURES, lexicon_features
from .walkforward import check_folds, walk_forward_splits

warnings.filterwarnings("ignore")

MODEL_FACTORIES = {
    "logistic": baselines.make_logit,
    "random_forest": lambda: RandomForestClassifier(
        n_estimators=300, max_depth=4, min_samples_leaf=50, max_features="sqrt",
        n_jobs=-1, random_state=42),
    "gradient_boosting": lambda: HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.03, max_iter=200, min_samples_leaf=50,
        l2_regularization=1.0, random_state=42),
}


# ── data assembly ──────────────────────────────────────────────────────────────
def load_prices(path: Path) -> pd.DataFrame:
    p = pd.read_csv(path)
    p["ticker"] = p["ticker"].astype(str)
    p["Date"] = pd.to_datetime(p["Date"]).dt.normalize()
    return p


def build_panel(prices: pd.DataFrame, market: Optional[pd.DataFrame] = None,
                macro: Optional[pd.DataFrame] = None, news: Optional[pd.DataFrame] = None,
                dead_zone: float = 0.0, macro_lag_days: int = 1, cutoff: str = "15:00"):
    pf = add_price_features(prices)
    rets = make_returns(prices)
    panel = pf.merge(rets[["Date", "ticker", "ret", "fwd_ret"]], on=["Date", "ticker"], how="left")

    mkt = None
    if market is not None and len(market.dropna(subset=["Close"])) < 2:
        market = None  # empty index file: fall back to the equal-weight market proxy
    if market is not None:
        m = market.copy(); m["Date"] = pd.to_datetime(m["Date"]).dt.normalize()
        m = m.sort_values("Date")
        m["mkt_ret"] = m["Close"].pct_change()
        m["mkt_fwd_ret"] = m["mkt_ret"].shift(-1)
        mkt = m[["Date", "mkt_ret", "mkt_fwd_ret"]]
        panel = panel.merge(mkt[["Date", "mkt_ret"]], on="Date", how="left")
    panel = add_targets(panel, mkt, dead_zone=dead_zone)

    macro_cols: List[str] = []
    if macro is not None:
        mc = macro.copy(); mc["date"] = pd.to_datetime(mc["date"]).dt.normalize()
        macro_cols = [c for c in mc.columns if c not in ("date", "source", "release_date")
                      and pd.api.types.is_numeric_dtype(mc[c])]
        # Publication lag: a value dated d is only usable from d + lag.
        mc["usable_from"] = mc["date"] + pd.tseries.offsets.BDay(macro_lag_days)
        if "release_date" in mc.columns:
            mc["usable_from"] = pd.to_datetime(mc["release_date"]).dt.normalize()
        mc = mc.sort_values("usable_from")
        panel = panel.sort_values("Date")
        panel = pd.merge_asof(panel, mc[["usable_from", *macro_cols]], left_on="Date",
                              right_on="usable_from", direction="backward").drop(columns="usable_from")

    news_cols: List[str] = []
    align_check = None
    if news is not None and len(news):
        n = news.copy(); n["ticker"] = n["ticker"].astype(str)
        ts_col = "published_at" if "published_at" in n.columns else "date"
        has_time = n[ts_col].astype(str).str.contains(r"\d{1,2}:\d{2}")
        trading_days = sorted(panel["Date"].unique())
        n["decision_day"] = alignment.assign_decision_day(n[ts_col], trading_days, cutoff, has_time)
        n = n.dropna(subset=["decision_day"])
        n = n.join(lexicon_features(n["text"]))
        # FinBERT scores, when scripts/score_news_finbert.py has been run, ride
        # along as extra item columns and are aggregated the same way.
        fb_cols = [c for c in FINBERT_FEATURES if c in n.columns]
        daily = alignment.aggregate_daily_news(n, NEWS_FEATURES + fb_cols)
        daily = daily.rename(columns={"decision_day": "Date"})
        news_cols = [*NEWS_FEATURES, "news_count"]
        panel = panel.merge(daily, on=["ticker", "Date"], how="left")
        panel["news_count"] = panel["news_count"].fillna(0)
        panel[NEWS_FEATURES] = panel[NEWS_FEATURES].fillna(0)
        if fb_cols:
            panel[fb_cols] = panel[fb_cols].fillna(0)
        # Every item must be published before the close of its decision day + cutoff.
        local = alignment.to_riyadh(n[ts_col]).dt.tz_localize(None)
        hh, mm = (int(x) for x in cutoff.split(":"))
        limit = n["decision_day"] + pd.Timedelta(hours=hh, minutes=mm)
        align_check = {"items": int(len(n)), "items_after_cutoff": int((local >= limit).sum()),
                       "passed": bool((local >= limit).sum() == 0)}

    panel = panel.sort_values(["Date", "ticker"]).reset_index(drop=True)
    return panel, macro_cols, news_cols, align_check


# ── positive control for the news path ─────────────────────────────────────────
def news_positive_control(prices: pd.DataFrame, market: Optional[pd.DataFrame], folds_fn,
                          accuracies=(0.5, 0.55, 0.6), coverage: float = 0.3,
                          seed: int = 7) -> List[dict]:
    """
    Feed the real pipeline synthetic news whose tone matches the next-day excess
    move with a known probability, then measure what price+news adds over price.

    accuracy 0.5 is a placebo for the news path: tone carries no information,
    so any gain would reveal leakage in alignment or aggregation.  Higher
    accuracies show the pipeline can find a genuine news effect of that size.
    Items are stamped 11:00 Riyadh on the decision day, inside the session.
    """
    base, _, _, _ = build_panel(prices, market)
    base = base[base["keep"]].dropna(subset=PRICE_FEATURES[:4] + ["fwd_excess"]).reset_index(drop=True)
    rng = np.random.default_rng(seed)
    out = []
    for acc in accuracies:
        pick = base.sample(frac=coverage, random_state=int(rng.integers(1e9)))
        good = rng.random(len(pick)) < acc
        up = (pick["fwd_excess"].values > 0) == good
        texts = np.where(up, "Company reports strong profit growth and record dividend",
                         "Company reports weak results, profit falls on impairment loss")
        ts = (pick["Date"] + pd.Timedelta(hours=8)).dt.tz_localize("UTC")   # 11:00 Riyadh
        news = pd.DataFrame({"ticker": pick["ticker"].values, "published_at": ts.values,
                             "text": texts, "source": "synthetic"})
        panel, _, news_cols, align = build_panel(prices, market, None, news)
        panel = panel[panel["keep"]].dropna(subset=PRICE_FEATURES[:4]).reset_index(drop=True)
        folds = folds_fn(panel["Date"])
        test_idx = np.concatenate([f.test_idx for f in folds])
        y = panel["y"].values
        row = {"tone_accuracy": acc, "coverage": coverage, "items": int(len(news)),
               "alignment_passed": bool(align and align["passed"])}
        pv = {}
        for name, cols in (("price", PRICE_FEATURES), ("price+news", PRICE_FEATURES + news_cols)):
            X = panel[cols].replace([np.inf, -np.inf], np.nan).values.astype(float)
            X = np.where(np.isnan(X), np.nanmedian(X, axis=0), X)
            pv[name] = _oos_predict(baselines.make_logit, X, y, folds)[test_idx]
            row[f"auc_{name}"] = classification_report(y[test_idx], pv[name])["auc"]
        yt = y[test_idx]
        row["auc_gain"] = row["auc_price+news"] - row["auc_price"]
        row["dm_logloss"] = stats_tests.diebold_mariano(_log_loss_vec(yt, pv["price+news"]),
                                                        _log_loss_vec(yt, pv["price"]))
        row["clustered_p"] = stats_tests.clustered_directional_test(
            yt, (pv["price+news"] >= 0.5).astype(int), panel["Date"].values[test_idx])["p_value"]
        out.append(row)
    return out


# ── evaluation ────────────────────────────────────────────────────────────────
def _oos_predict(factory, X, y, folds):
    p = np.full(len(y), np.nan)
    for f in folds:
        m = factory(); m.fit(X[f.train_idx], y[f.train_idx])
        p[f.test_idx] = m.predict_proba(X[f.test_idx])[:, 1]
    return p


def _log_loss_vec(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def run_study(prices_path: Path, out_dir: Path, market_path=None, macro_path=None,
              news_path=None, legacy_news_path=None, macro_path_legacy=None,
              n_folds: int = 5, embargo: int = 1, dead_zone: float = 0.0,
              min_rows_per_ticker: int = 250, power_reps: int = 50,
              news_positive_control_on: bool = True, prototype_dataset_path=None) -> dict:
    t0 = time.time()
    prices = load_prices(prices_path)
    counts = prices.groupby("ticker").size()
    dropped = counts[counts < min_rows_per_ticker].index.tolist()
    prices = prices[~prices["ticker"].isin(dropped)]
    market = pd.read_csv(market_path) if market_path else None
    macro = pd.read_csv(macro_path) if macro_path else None
    news = pd.read_csv(news_path) if news_path else None

    report: Dict = {"generated_at": pd.Timestamp.utcnow().isoformat(),
                    "config": {"n_folds": n_folds, "embargo_days": embargo, "dead_zone": dead_zone,
                               "decision_cutoff_riyadh": "15:00", "target": "sign of next-day excess return",
                               "tickers_dropped_short_history": dropped}}

    # 1. Data audit
    audits = [data_audit.audit_prices(prices).to_dict()]
    if macro is not None:
        audits.append(data_audit.audit_macro(macro).to_dict())
    if macro_path_legacy and Path(macro_path_legacy).exists():
        audits.append(data_audit.audit_macro(pd.read_csv(macro_path_legacy), "legacy macro (repo)").to_dict())
    if news is not None:
        audits.append(data_audit.audit_news(news, "news").to_dict())
    legacy = None
    if legacy_news_path and Path(legacy_news_path).exists():
        legacy = pd.read_csv(legacy_news_path)
        audits.append(data_audit.audit_news(legacy, "legacy news (repo)").to_dict())
    report["data_audit"] = audits

    # 2. Panel
    panel, macro_cols, news_cols, align_check = build_panel(prices, market, macro, news, dead_zone)
    panel = panel[panel["keep"]].dropna(subset=PRICE_FEATURES[:4]).reset_index(drop=True)
    report["panel"] = {"rows": int(len(panel)), "tickers": sorted(panel["ticker"].unique().tolist()),
                       "start": str(panel["Date"].min())[:10], "end": str(panel["Date"].max())[:10],
                       "up_share": float(panel["y"].mean()),
                       "market_proxy": "TASI index" if market is not None else
                                       "equal-weight mean of the universe"}

    folds = walk_forward_splits(panel["Date"], n_folds=n_folds, embargo=embargo)
    report["folds"] = [{"k": f.k, "train": f.train_days, "test": f.test_days,
                        "n_train": int(len(f.train_idx)), "n_test": int(len(f.test_idx))} for f in folds]
    test_idx = np.concatenate([f.test_idx for f in folds])
    y = panel["y"].values

    feature_sets = {"price": PRICE_FEATURES}
    if macro_cols:
        feature_sets["price+macro"] = PRICE_FEATURES + macro_cols
    fb_cols = [c for c in FINBERT_FEATURES if c in panel.columns]
    if news_cols:
        feature_sets["news"] = news_cols
        feature_sets["price+news"] = PRICE_FEATURES + news_cols
        if fb_cols:
            # Robustness check: the same news scored by a finance language model
            # instead of the word list, with the news count kept.
            feature_sets["finbert"] = fb_cols + ["news_count"]
            feature_sets["price+finbert"] = PRICE_FEATURES + fb_cols + ["news_count"]
        if macro_cols:
            feature_sets["price+macro+news"] = PRICE_FEATURES + macro_cols + news_cols

    # 3. Baselines
    te = panel.iloc[test_idx]
    preds: Dict[str, np.ndarray] = {}
    base_p = {}
    p = np.full(len(y), np.nan)
    for f in folds:
        p[f.test_idx] = baselines.majority(y[f.train_idx], len(f.test_idx))
    base_p["majority"] = p
    for name, fn in (("persistence", baselines.persistence), ("reversal", baselines.reversal),
                     ("momentum_20", baselines.momentum)):
        p = np.full(len(y), np.nan); p[test_idx] = fn(te)
        base_p[name] = p
    preds.update({f"baseline:{k}": v for k, v in base_p.items()})

    # 4. Models x feature sets
    for fs, cols in feature_sets.items():
        X = panel[cols].replace([np.inf, -np.inf], np.nan).values.astype(float)
        X = np.where(np.isnan(X), np.nanmedian(X, axis=0), X)
        for mname, fac in MODEL_FACTORIES.items():
            preds[f"{mname}:{fs}"] = _oos_predict(fac, X, y, folds)

    n_trials = len(preds)
    ref_key = "logistic:price"
    results = []
    yt = y[test_idx]
    for key, p in preds.items():
        pt = p[test_idx]
        rep = classification_report(yt, pt)
        yhat = (pt >= 0.5).astype(int)
        rep["model"] = key
        rep["pesaran_timmermann"] = stats_tests.pesaran_timmermann(yt, yhat)
        rep["directional_clustered"] = stats_tests.clustered_directional_test(yt, yhat, te["Date"].values)
        rep["binomial"] = stats_tests.binomial_test(int((yhat == yt).sum()), len(yt))
        rep["accuracy_ci"] = stats_tests.block_bootstrap_ci((yhat == yt).astype(float), block=20)
        if key != ref_key and ref_key in preds:
            rep["dm_vs_logistic_price"] = stats_tests.diebold_mariano(
                _log_loss_vec(yt, pt), _log_loss_vec(yt, preds[ref_key][test_idx]))
            rep["mcnemar_vs_logistic_price"] = stats_tests.mcnemar(
                yt, yhat, (preds[ref_key][test_idx] >= 0.5).astype(int))
        bt = te[["Date", "ticker", "fwd_excess"]].copy()
        bt["pos"] = backtest.positions_from_proba(pt, "long_short", band=0.02)
        b10 = backtest.run_backtest(bt, cost_bps=10)
        rep["backtest_10bps"] = {k: v for k, v in b10.items() if k != "daily_net"}
        rep["breakeven_cost_bps"] = backtest.breakeven_cost(bt)
        rep["deflated_sharpe"] = stats_tests.deflated_sharpe(b10["daily_net"], n_trials)
        rep["cost_sweep"] = backtest.cost_sweep(bt)
        # Regime breakdown
        tdf = te.assign(hit=(yhat == yt).astype(int))
        tdf["year"] = tdf["Date"].dt.year
        rep["by_year"] = tdf.groupby("year")["hit"].agg(["mean", "size"]).reset_index() \
            .rename(columns={"mean": "accuracy", "size": "n"}).to_dict("records")
        vol_med = tdf["vol_20"].median()
        rep["by_volatility"] = {
            "low_vol_accuracy": float(tdf.loc[tdf["vol_20"] <= vol_med, "hit"].mean()),
            "high_vol_accuracy": float(tdf.loc[tdf["vol_20"] > vol_med, "hit"].mean())}
        results.append(rep)
    report["results"] = sorted(results, key=lambda r: -r["auc"] if np.isfinite(r["auc"]) else 0)
    report["n_trials"] = n_trials

    # 5. Leakage and integrity tests
    Xp = panel[PRICE_FEATURES].replace([np.inf, -np.inf], np.nan).values.astype(float)
    Xp = np.where(np.isnan(Xp), np.nanmedian(Xp, axis=0), Xp)
    integrity = {
        "folds_strictly_chronological": check_folds(folds, panel["Date"]),
        "price_features_no_lookahead": assert_no_lookahead(prices),
        "label_shuffle_placebo": leakage.label_shuffle_placebo(baselines.make_logit, Xp, y, folds),
        "future_canary": leakage.future_canary(baselines.make_logit, Xp, y, panel["fwd_excess"].values, folds),
        "feature_target_correlation": leakage.feature_target_corr(
            panel, PRICE_FEATURES + macro_cols + news_cols),
    }
    if align_check is not None:
        integrity["news_published_before_decision"] = align_check
    if legacy is not None:
        integrity["legacy_label_agreement"] = leakage.legacy_label_agreement(
            legacy, make_returns(load_prices(prices_path)).rename(columns={"Date": "Date"}))
    if prototype_dataset_path and Path(prototype_dataset_path).exists():
        integrity["prototype_dataset"] = leakage.audit_prototype_dataset(pd.read_csv(prototype_dataset_path))
    report["integrity"] = integrity

    # 6. Robustness: sensitivity to design choices, statistical power, feature importance
    best_fs = max((x for x in report["results"] if not x["model"].startswith("baseline")),
                  key=lambda x: x["auc"] or 0)["model"]
    best_model_name, best_set = best_fs.split(":")
    report["robustness"] = {
        "sensitivity": robustness.sensitivity(panel, PRICE_FEATURES),
        "power": robustness.power_analysis(panel, PRICE_FEATURES, reps=power_reps),
        "importance": robustness.fold_importance(panel, feature_sets[best_set],
                                                 MODEL_FACTORIES[best_model_name]),
        "importance_model": best_fs,
    }
    report["robustness"]["minimum_detectable"] = robustness.minimum_detectable(report["robustness"]["power"])
    report["robustness"]["multiple_testing"] = robustness.multiple_testing(report["results"])
    best_key = max((x for x in report["results"] if not x["model"].startswith("baseline")),
                   key=lambda x: x["auc"] or 0)["model"]
    report["robustness"]["calibration"] = {
        k: robustness.calibration(y[test_idx], preds[k][test_idx])
        for k in dict.fromkeys([ref_key, best_key]) if k in preds}
    report["robustness"]["horizons"] = robustness.horizon_sensitivity(panel, prices, PRICE_FEATURES, market,
                                                                     n_folds=n_folds)
    if news_positive_control_on:
        report["robustness"]["news_positive_control"] = news_positive_control(
            prices, market, lambda d: walk_forward_splits(d, n_folds=n_folds, embargo=embargo))

    # 7. Event study of the real news, when supplied
    if news is not None and len(news):
        report["event_study"] = event_study.run_event_study(prices, news, market)
        # Is news visible on the day it lands (size, gap, range, volume), and does
        # the profit direction in results announcements move prices?
        try:
            report["news_reaction"] = reaction.run_reaction(prices, news)
        except Exception as e:                                   # noqa: BLE001
            report["news_reaction"] = {"skipped": f"{type(e).__name__}: {e}"}
    if news is not None and "fb_tone" in news.columns:
        cov = float(news["fb_tone"].notna().mean())
        model = news["fb_model"].dropna().iloc[0] if "fb_model" in news.columns and news["fb_model"].notna().any() else "FinBERT"
        report["finbert_coverage"] = f"{model}, {cov:.0%} of {len(news)} items scored"
    report["examiner_questions"] = examiner_questions(report, bool(news_cols), bool(macro_cols))
    report["runtime_sec"] = round(time.time() - t0, 1)

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "validity_report.json", "w", encoding="utf-8") as f:
        json.dump(_clean(report), f, indent=2, default=str)
    return report


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


# ── examiner questions ─────────────────────────────────────────────────────────
def examiner_questions(r: dict, has_news: bool, has_macro: bool) -> List[dict]:
    integ = r["integrity"]
    res = {x["model"]: x for x in r["results"]}
    best_model = max((x for x in r["results"] if not x["model"].startswith("baseline")),
                     key=lambda x: x["auc"] or 0)
    best_base = max((x for x in r["results"] if x["model"].startswith("baseline")),
                    key=lambda x: x["accuracy"])
    q = []

    def add(qid, question, status, evidence, response):
        q.append({"id": qid, "question": question, "status": status,
                  "evidence": evidence, "how_the_app_answers": response})

    used = [a for a in r["data_audit"] if "legacy" not in a["name"]]
    legacy = [a for a in r["data_audit"] if "legacy" in a["name"]]
    fails = [a for a in used if a["status"] == "fail"]
    add("data_real", "Is the data used for results real, sourced and dated?",
        "fail" if fails else "pass",
        "; ".join(f"{a['name']}: {', '.join(a['synthetic_flags'])}" for a in fails) or
        "Datasets used for results (" + ", ".join(a["name"] for a in used) +
        ") passed the provenance checks.",
        "Data audit tab: provenance, date range, template-share and persistence tests per dataset. "
        "Datasets that fail are excluded from headline results.")
    if legacy:
        lf = [a for a in legacy if a["status"] == "fail"]
        add("legacy_data", "Were the earlier results built on synthetic data?",
            "fail" if lf else "pass",
            "; ".join(f"{a['name']}: {', '.join(a['synthetic_flags'])}" for a in lf) or
            "Earlier datasets passed the provenance checks.",
            "The earlier 82% accuracy came from template headlines whose labels were set by the "
            "template's tone; the study reports it only as a cautionary example.")
    if "legacy_label_agreement" in integ:
        la = integ["legacy_label_agreement"]
        add("legacy_labels", "Did the earlier labels come from actual price moves?",
            "fail" if not la.get("passed") else "pass",
            f"Stored labels of the earlier news dataset agree with the real next-day move on "
            f"{la.get('agreement_next_day', float('nan')):.1%} of {la.get('matched')} matched rows "
            f"(p = {la.get('p_value_next_day_vs_50pct', float('nan')):.2f} against 50%).",
            "Labels are now computed only from prices: the sign of the next-day excess return "
            "over the market, optionally with a dead zone.")
    add("chronology", "Could the model have trained on the future?",
        "pass" if integ["folds_strictly_chronological"]["passed"] and
        integ["price_features_no_lookahead"]["passed"] else "fail",
        f"{len(r['folds'])} expanding walk-forward folds with a {r['config']['embargo_days']}-day "
        f"embargo; truncation test on price features "
        f"{'passed' if integ['price_features_no_lookahead']['passed'] else 'failed'}.",
        "Walk-forward splits replace the random 80/20 split; features are recomputed on truncated "
        "history to prove no future value is used.")
    if "news_published_before_decision" in integ:
        a = integ["news_published_before_decision"]
        add("news_timing", "Was every news item public before the prediction was made?",
            "pass" if a["passed"] else "fail",
            f"{a['items_after_cutoff']} of {a['items']} items fall after their decision cutoff.",
            "News is mapped to the first trading day whose 15:00 Riyadh cutoff follows publication.")
    else:
        add("news_timing", "Was every news item public before the prediction was made?", "open",
            "No timestamped real news supplied yet.",
            "Run scripts/fetch_news_gdelt.py to collect timestamped headlines, then rerun the study.")
    pl = integ["label_shuffle_placebo"]; ca = integ["future_canary"]
    add("placebo", "Would the pipeline report skill on pure noise?",
        "pass" if pl["passed"] else "fail",
        f"Shuffled-label AUC {pl['auc_mean']:.3f}; injected future feature raises AUC to "
        f"{ca['auc_with_future_feature']:.3f}, so leakage would be caught.",
        "Placebo and canary tests run on every study.")
    add("baselines", "Does the model beat simple benchmarks?",
        "pass" if best_model["accuracy"] > best_base["accuracy"] and
        best_model["directional_clustered"]["p_value"] < 0.05 else "warn",
        f"Best model {best_model['model']}: accuracy {best_model['accuracy']:.3f}, AUC "
        f"{best_model['auc']:.3f}, date-clustered directional test p = "
        f"{best_model['directional_clustered']['p_value']:.3f}. "
        f"Best baseline {best_base['model']}: accuracy {best_base['accuracy']:.3f}.",
        "Majority, persistence, reversal, momentum and price-only logistic baselines on identical folds.")
    ds = best_model["deflated_sharpe"]
    add("economic", "Is the signal useful after trading costs and multiple testing?",
        "pass" if (best_model["backtest_10bps"]["net_sharpe"] or -1) > 0 and (ds.get("dsr") or 0) > 0.95
        else "warn",
        f"Net Sharpe at 10 bps {best_model['backtest_10bps']['net_sharpe']:.2f}; break-even cost "
        f"{best_model['breakeven_cost_bps']:.1f} bps; deflated Sharpe probability "
        f"{(ds.get('dsr') or float('nan')):.2f} across {r['n_trials']} configurations.",
        "Cost sweep from 0 to 50 bps and the Deflated Sharpe Ratio for every configuration.")
    add("regimes", "Does performance hold across years and volatility regimes?",
        "info",
        "By year: " + ", ".join(f"{int(x['year'])} {x['accuracy']:.3f}" for x in best_model["by_year"]),
        "Per-year and high/low volatility breakdowns for every model.")
    rb = r.get("robustness", {})
    if rb:
        sens = rb["sensitivity"]
        sig = [x for x in sens if x["pt_p"] < 0.05]
        add("sensitivity", "Do the conclusions depend on arbitrary design choices?",
            "pass" if len(sig) in (0, len(sens)) else "warn",
            f"{len(sens)} variants of dead zone, embargo and fold count; accuracy ranges "
            f"{min(x['accuracy'] for x in sens):.3f} to {max(x['accuracy'] for x in sens):.3f}; "
            f"{len(sig)} of {len(sens)} variants show a significant date-clustered directional test.",
            "Sensitivity grid over dead zone (0, 0.25%, 0.5%), embargo (1, 5 days) and folds (5, 8).")
        md = rb.get("minimum_detectable")
        fp = next((x["detection_rate"] for x in rb["power"] if x["signal_correlation"] == 0), None)
        add("power", "Could the study detect a real effect if one existed?",
            "info",
            (f"A signal with correlation {md['signal_correlation']:.2f} to the forward excess return is "
             f"detected in {md['detection_rate']:.0%} of simulations (mean accuracy {md['mean_accuracy']:.3f}); "
             f"weaker effects may go undetected. With no injected signal the price features alone pass in {fp:.0%} of runs; this is a false-positive rate only if prices carry no signal, so a figure well above 5% means the real price pattern is being detected." if md else
             "No simulated strength reached 80% detection; the design is under-powered for small effects."),
            "Power simulation injects signals of known strength into the real price panel.")
        imp = rb["importance"]
        add("importance", "Which inputs drive the model, and is that stable?",
            "info",
            f"Top features for {rb['importance_model']}: " +
            ", ".join(f"{x['feature']} ({x['mean_auc_drop']:+.4f})" for x in imp["features"][:3]) +
            f"; rank stability across folds (Spearman) {imp['rank_stability_spearman']:.2f}.",
            "Permutation importance on every test fold, with stability across folds.")
    add("macro_value", "Do macro variables add information?",
        "open" if not has_macro else "info",
        "No real, release-dated macro series supplied yet." if not has_macro else
        "See price versus price+macro rows with Diebold-Mariano tests.",
        "Run scripts/fetch_macro_market.py for Brent, USD index, US yields and TASI; "
        "values are lagged to their release date.")
    add("news_value", "Does news add information beyond prices?",
        "open" if not has_news else "info",
        "No real news supplied yet." if not has_news else
        "See price versus price+news rows with Diebold-Mariano and McNemar tests.",
        "Ablation compares price, news, and combined feature sets on identical folds.")
    res = {x["model"]: x for x in r.get("results", [])}
    fb = res.get("logistic:price+finbert")
    base = res.get("logistic:price")
    if has_news:
        if fb and base:
            dm = fb.get("dm_vs_logistic_price", {})
            add("finbert", "Would a finance language model instead of a word list change the news result?",
                "info",
                f"Same news scored by FinBERT ({r.get('finbert_coverage', 'coverage not recorded')}): "
                f"logistic price+FinBERT AUC {fb['auc']:.3f} against {base['auc']:.3f} for price alone; "
                f"Diebold-Mariano p = {dm.get('p_value', float('nan')):.3f} "
                f"({'worse' if dm.get('mean_diff', 0) > 0 else 'better'} log loss).",
                "Run scripts/score_news_finbert.py once; the study then adds FinBERT feature sets "
                "on the same folds and counts them in the multiple-testing correction.")
        else:
            add("finbert", "Would a finance language model instead of a word list change the news result?",
                "open", "Not run: no FinBERT scores found (data/ingested/news_finbert.csv).",
                "Run scripts/score_news_finbert.py once, then rerun the study.")
    mt = r.get("robustness", {}).get("multiple_testing")
    if mt:
        sig_raw = [x["model"] for x in mt["rows"] if x["p_raw"] < 0.05]
        sig_holm = [x["model"] for x in mt["rows"] if x["significant_holm"]]
        add("multiple_testing", "You tried many configurations. Does anything survive a correction for that?",
            "info",
            f"{mt['n_tests']} configurations tested. Significant before correction: "
            f"{', '.join(sig_raw) or 'none'}. After Holm correction: {', '.join(sig_holm) or 'none'}.",
            "Holm and Benjamini-Hochberg adjustments over every configuration, baselines included, "
            "alongside the Deflated Sharpe Ratio for the trading results.")
    hz = r.get("robustness", {}).get("horizons")
    if hz:
        add("horizon", "Is next-day simply the wrong horizon?", "info",
            "; ".join(f"{x['horizon_days']}-day excess return: logistic AUC {x['logistic_auc']:.3f} "
                      f"(clustered p {x['logistic_clustered_p']:.2f}), reversal AUC {x['reversal_auc']:.3f}"
                      for x in hz) + ".",
            "The benchmark is repeated for 1, 3 and 5-day targets with the embargo set to the horizon, "
            "so overlapping labels cannot leak.")
    cal = r.get("robustness", {}).get("calibration", {})
    if cal:
        k, c = next(iter(cal.items()))
        if c.get("ece") is not None:
            add("calibration", "Are the predicted probabilities meaningful?", "info",
                f"{k}: expected calibration error {c['ece']:.3f}; predictions span only "
                f"{c['prediction_range']:.3f} around 0.5, so the model is close to saying 'no idea' on every day.",
                "Reliability tables are reported for the reference and best models, because a near-chance "
                "AUC with well-calibrated, narrow probabilities is an honest model, not a broken one.")
    pd_audit = integ.get("prototype_dataset")
    if pd_audit:
        add("prototype_dataset", "Is the March prototype's training table safe to split at random?",
            "fail" if pd_audit["flags"] else "pass",
            (f"{pd_audit['rows']} rows on {pd_audit['stock_days']} stock-days. " +
             ("; ".join(pd_audit["flags"]) + "." if pd_audit["flags"] else "No twins across the split and no "
              "feature reproduces the label.")),
            "The thesis results use a stock-day panel (one row per stock and day) with walk-forward folds, "
            "so no stock-day can sit on both sides of a split.")
    pc = r.get("robustness", {}).get("news_positive_control")
    if pc:
        zero = next((x for x in pc if x["tone_accuracy"] == 0.5), None)
        found = [x for x in pc if x["tone_accuracy"] > 0.5 and (x["clustered_p"] or 1) < 0.05]
        ok = zero is not None and abs(zero["auc_gain"]) < 0.01 and bool(found)
        add("news_pipeline", "If news did carry information, would this pipeline find it?",
            "pass" if ok else "warn",
            (f"Synthetic news on {int(pc[0]['coverage'] * 100)}% of stock-days, fed through the real alignment "
             f"and features: with uninformative tone the AUC gain is {zero['auc_gain']:+.3f}; "
             + "; ".join(f"with tone matching the next-day move {int(x['tone_accuracy'] * 100)}% of the time "
                         f"the AUC gain is {x['auc_gain']:+.3f} (clustered p = {x['clustered_p']:.3f})"
                         for x in pc if x["tone_accuracy"] > 0.5)) if zero else "Not run.",
            "A positive control: a null news result is only informative if the same pipeline detects "
            "a planted effect and ignores an uninformative one.")
    es = r.get("event_study")
    if es and es.get("n_events"):
        allr = next(x for x in es["table"] if x["group"] == "all")
        d0, nx, pre = allr["day0_date_clustered"], allr["next_date_clustered"], allr["pre_date_clustered"]
        f = lambda v: "n/a" if v is None else f"{v * 100:+.2f}%"
        g = lambda v: "n/a" if v is None else f"{v:.3g}"
        add("announcement_effect", "Do announcements move prices, and is anything left by the next day?",
            "info",
            f"{es['n_events']} stock-day events. Mean abnormal return on the day the item became public "
            f"{f(d0['mean'])} (p = {g(d0['p'])}), the next day {f(nx['mean'])} (p = {g(nx['p'])}), "
            f"the five days before {f(pre['mean'])} (p = {g(pre['p'])}); p-values average events "
            "that share a date.",
            "A market-model event study with the same timing rule separates the price reaction to "
            "news from the next-day return the forecasting models try to predict.")
    nr = r.get("news_reaction")
    if nr and nr.get("visibility"):
        allv = nr["visibility"][0]
        f2 = lambda v: "n/a" if v is None else f"{v:.3g}"
        mz, lv = allv["move_z"], allv["log_vol_ratio"]
        sp = nr.get("spread", {}).get("reaction_day")
        nx = nr.get("spread", {}).get("next_day")
        ev = (f"{nr['n_events']} news days. Size of the excess move, in units of the stock's own volatility, "
              f"{mz['event_mean']:.2f} on news days against {mz['control_mean']:.2f} on quiet days of the "
              f"same dates (p = {f2(mz['p'])}); volume {np.exp(lv['event_mean']):.2f}x its recent median "
              f"against {np.exp(lv['control_mean']):.2f}x (p = {f2(lv['p'])}).")
        ev += (f" Results with the profit direction in the text: {nr['results_with_profit_direction']}"
               + (f"; rising minus falling profit on the reaction day {sp['up_minus_down'] * 100:+.2f}% "
                  f"(p = {f2(sp['p'])}), the next day {nx['up_minus_down'] * 100:+.2f}% (p = {f2(nx['p'])})."
                  if sp and nx else "; too few to compare."))
        add("news_reaction", "Is news visible in prices at all, even if it does not predict the next day?",
            "info", ev,
            "News is tested where the market reacts, on the day it lands: size of the move, opening jump, "
            "range and volume against quiet days, and the signed reaction to the profit change.")
    elif not has_news:
        add("announcement_effect", "Do announcements move prices, and is anything left by the next day?",
            "open", "No real news supplied yet.",
            "Run the study with the Mubasher announcements or GDELT headlines to fill the event study.")
    return q


def main():
    ap = argparse.ArgumentParser()
    base = Path(__file__).resolve().parents[2]
    ap.add_argument("--prices", default=str(base / "data" / "stock_prices.csv"))
    ap.add_argument("--market"); ap.add_argument("--macro"); ap.add_argument("--news")
    ap.add_argument("--legacy-news", default=str(base / "data" / "raw_news_sample.csv"))
    ap.add_argument("--legacy-macro", default=str(base / "data" / "macro_indicators.csv"))
    ap.add_argument("--out", default=str(base / "data" / "validation"))
    ap.add_argument("--folds", type=int, default=5); ap.add_argument("--embargo", type=int, default=1)
    ap.add_argument("--dead-zone", type=float, default=0.0)
    a = ap.parse_args()
    r = run_study(Path(a.prices), Path(a.out), a.market, a.macro, a.news, a.legacy_news,
                  a.legacy_macro, a.folds, a.embargo, a.dead_zone)
    print(json.dumps({q["id"]: q["status"] for q in r["examiner_questions"]}, indent=2))
    print(f"Report written to {a.out}/validity_report.json in {r['runtime_sec']}s")


if __name__ == "__main__":
    main()
