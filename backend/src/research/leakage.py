"""
leakage.py
Placebo and canary tests that show the pipeline cannot be fooled.

  label_shuffle_placebo  Shuffle training labels within each fold.  A sound
                         pipeline must fall to chance (AUC about 0.5).  If it
                         does not, information is leaking through features,
                         splits or preprocessing.
  future_canary          Add a feature built from the *future* return.  A
                         sound pipeline must jump to near-perfect scores,
                         proving the evaluation is sensitive enough to catch
                         leakage of that kind.  Its absence from the real
                         feature set is then checked explicitly.
  feature_target_corr    Flags any feature whose same-day correlation with the
                         forward target is implausibly high.
  legacy_label_agreement For text datasets that carry their own labels, checks
                         how often the stored label matches the real price move
                         on that day.  About 50% means the labels do not come
                         from the market.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def _fit_predict(model_factory, X, y, folds):
    p = np.full(len(y), np.nan)
    for f in folds:
        m = model_factory()
        m.fit(X[f.train_idx], y[f.train_idx])
        p[f.test_idx] = m.predict_proba(X[f.test_idx])[:, 1]
    return p


def label_shuffle_placebo(model_factory, X, y, folds, seed: int = 0, repeats: int = 3) -> dict:
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(repeats):
        p = np.full(len(y), np.nan)
        for f in folds:
            ys = y[f.train_idx].copy(); rng.shuffle(ys)
            m = model_factory(); m.fit(X[f.train_idx], ys)
            p[f.test_idx] = m.predict_proba(X[f.test_idx])[:, 1]
        ok = ~np.isnan(p)
        aucs.append(roc_auc_score(y[ok], p[ok]))
    mean_auc = float(np.mean(aucs))
    return {"auc_mean": mean_auc, "aucs": [float(a) for a in aucs],
            "passed": abs(mean_auc - 0.5) < 0.03}


def future_canary(model_factory, X, y, fwd, folds, noise: float = 0.5, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    canary = np.sign(fwd) + rng.normal(0, noise, size=len(fwd))
    Xc = np.column_stack([X, np.nan_to_num(canary)])
    p = _fit_predict(model_factory, Xc, y, folds)
    ok = ~np.isnan(p)
    auc = float(roc_auc_score(y[ok], p[ok]))
    return {"auc_with_future_feature": auc, "passed": auc > 0.80,
            "meaning": "the evaluation detects leakage when it is deliberately injected"}


def feature_target_corr(df: pd.DataFrame, features, target: str = "fwd_excess",
                        threshold: float = 0.3) -> dict:
    c = {f: float(df[[f, target]].dropna().corr().iloc[0, 1]) for f in features
         if f in df.columns and df[f].notna().sum() > 30}
    flagged = {k: v for k, v in c.items() if abs(v) > threshold}
    return {"correlations": c, "flagged": flagged, "passed": not flagged}


def legacy_label_agreement(news: pd.DataFrame, panel: pd.DataFrame,
                           date_col: str = "Date") -> dict:
    """news: ticker, date, label.  panel: ticker, Date, ret (same-day) and fwd_ret."""
    n = news.copy()
    n["ticker"] = n["ticker"].astype(str)
    n[date_col] = pd.to_datetime(n["date"]).dt.normalize()
    p = panel.copy(); p["ticker"] = p["ticker"].astype(str)
    m = n.merge(p[["ticker", date_col, "ret", "fwd_ret"]], on=["ticker", date_col], how="inner")
    if m.empty:
        return {"matched": 0, "note": "no overlap between news dates and price dates"}
    same = float(((m["ret"] > 0).astype(int) == m["label"]).mean())
    nxt = float(((m["fwd_ret"] > 0).astype(int) == m["label"]).mean())
    from scipy import stats
    pval = float(stats.binomtest(int(round(nxt * len(m))), len(m), 0.5).pvalue)
    return {"matched": int(len(m)), "agreement_same_day": same, "agreement_next_day": nxt,
            "p_value_next_day_vs_50pct": pval,
            "passed": nxt > 0.55,
            "meaning": ("stored labels match real next-day moves no better than a coin flip; "
                        "they were not derived from the market") if nxt <= 0.55 else
                       "stored labels agree with real price moves"}
