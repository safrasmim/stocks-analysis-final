"""
robustness.py
Answers three further examiner questions:

  sensitivity    Do the conclusions change under other reasonable choices of
                 dead zone, embargo length and number of folds?
  power          With this many stocks and days, how large would a real news
                 effect have to be before the tests could detect it?  A null
                 result is only informative if the study had the power to
                 find an effect of a size that matters.
  importance     Which features does the best model rely on, and is that
                 ranking stable from fold to fold?
"""
from __future__ import annotations

from typing import Callable, Dict, List

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

from . import baselines, stats_tests
from .walkforward import walk_forward_splits


def _matrix(df: pd.DataFrame, cols: List[str]) -> np.ndarray:
    X = df[cols].replace([np.inf, -np.inf], np.nan).values.astype(float)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    return np.where(np.isnan(X), med, X)


def _oos(factory: Callable, X, y, folds):
    p = np.full(len(y), np.nan)
    for f in folds:
        m = factory(); m.fit(X[f.train_idx], y[f.train_idx])
        p[f.test_idx] = m.predict_proba(X[f.test_idx])[:, 1]
    return p


def sensitivity(panel: pd.DataFrame, cols: List[str], factory: Callable = baselines.make_logit,
                dead_zones=(0.0, 0.0025, 0.005), embargos=(1, 5), n_folds_list=(5, 8)) -> List[dict]:
    rows = []
    for dz in dead_zones:
        sub = panel[panel["fwd_excess"].abs() >= dz].reset_index(drop=True)
        X = _matrix(sub, cols); y = sub["y"].values
        for emb in embargos:
            for nf in n_folds_list:
                folds = walk_forward_splits(sub["Date"], n_folds=nf, embargo=emb)
                p = _oos(factory, X, y, folds)
                ok = ~np.isnan(p)
                yhat = (p[ok] >= 0.5).astype(int)
                pt = stats_tests.clustered_directional_test(y[ok], yhat, sub["Date"].values[ok])
                rows.append({"dead_zone": dz, "embargo": emb, "folds": nf, "n_test": int(ok.sum()),
                             "accuracy": float((yhat == y[ok]).mean()),
                             "majority_rate": float(max(y[ok].mean(), 1 - y[ok].mean())),
                             "auc": float(roc_auc_score(y[ok], p[ok])),
                             "pt_p": pt["p_value"]})
    return rows


def power_analysis(panel: pd.DataFrame, cols: List[str], factory: Callable = baselines.make_logit,
                   strengths=(0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15), reps: int = 50,
                   n_folds: int = 5, seed: int = 0) -> List[dict]:
    """
    Add a synthetic 'news' feature whose correlation with the forward excess
    return is set to each strength, on the real price panel, and record how
    often the price+signal model passes the date-clustered directional test at 5%.
    The zero-strength row is the test's false-positive rate, which should be near 5%.
    The smallest strength detected in at least 80% of runs is the minimum
    detectable effect for this study design.
    """
    rng = np.random.default_rng(seed)
    X0 = _matrix(panel, cols); y = panel["y"].values
    z = (panel["fwd_excess"] - panel["fwd_excess"].mean()) / panel["fwd_excess"].std()
    z = z.values
    folds = walk_forward_splits(panel["Date"], n_folds=n_folds, embargo=1)
    out = []
    for rho in strengths:
        hits, accs, aucs = 0, [], []
        for _ in range(reps):
            noise = rng.normal(size=len(z))
            sig = rho * z + np.sqrt(max(1 - rho ** 2, 0)) * noise
            X = np.column_stack([X0, sig])
            p = _oos(factory, X, y, folds); ok = ~np.isnan(p)
            yhat = (p[ok] >= 0.5).astype(int)
            pt = stats_tests.clustered_directional_test(y[ok], yhat, panel["Date"].values[ok])
            hits += pt["p_value"] < 0.05
            accs.append((yhat == y[ok]).mean()); aucs.append(roc_auc_score(y[ok], p[ok]))
        out.append({"signal_correlation": rho, "detection_rate": hits / reps,
                    "mean_accuracy": float(np.mean(accs)), "mean_auc": float(np.mean(aucs))})
    return out


def minimum_detectable(power_rows: List[dict], target: float = 0.8):
    for r in power_rows:
        if r["signal_correlation"] > 0 and r["detection_rate"] >= target:
            return r
    return None


def fold_importance(panel: pd.DataFrame, cols: List[str], factory: Callable, n_folds: int = 5,
                    seed: int = 0) -> dict:
    """Permutation importance (drop in AUC) on each test fold, and its stability."""
    X = _matrix(panel, cols); y = panel["y"].values
    folds = walk_forward_splits(panel["Date"], n_folds=n_folds, embargo=1)
    per_fold = []
    for f in folds:
        m = factory(); m.fit(X[f.train_idx], y[f.train_idx])
        r = permutation_importance(m, X[f.test_idx], y[f.test_idx], scoring="roc_auc",
                                   n_repeats=5, random_state=seed)
        per_fold.append(r.importances_mean)
    imp = np.vstack(per_fold)
    mean = imp.mean(axis=0); sd = imp.std(axis=0)
    ranks = np.argsort(np.argsort(-imp, axis=1), axis=1)
    # Stability: mean Spearman correlation of feature rankings between folds.
    from scipy.stats import spearmanr
    cors = [spearmanr(ranks[i], ranks[j])[0] for i in range(len(folds)) for j in range(i + 1, len(folds))]
    table = sorted([{"feature": c, "mean_auc_drop": float(mean[i]), "sd": float(sd[i]),
                     "positive_in_folds": int((imp[:, i] > 0).sum())} for i, c in enumerate(cols)],
                   key=lambda r: -r["mean_auc_drop"])
    return {"features": table, "rank_stability_spearman": float(np.nanmean(cors)) if cors else None,
            "n_folds": len(folds)}
