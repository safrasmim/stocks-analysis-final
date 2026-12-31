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
    The zero-strength row shows how often the price features alone pass. It is a
    false-positive rate only when prices carry no signal; when the sample has a real
    price pattern (such as short-term reversal) it is that pattern's detection rate.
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


# ── multiple testing ───────────────────────────────────────────────────────────
def multiple_testing(results: List[dict], key: str = "directional_clustered", alpha: float = 0.05) -> Dict:
    """
    Holm (family-wise) and Benjamini-Hochberg (false discovery rate) adjustment of
    the date-clustered p-values across every configuration tried, baselines
    included, so a single significant row cannot be a product of trying many.
    """
    names = [r["model"] for r in results]
    p = np.array([r[key]["p_value"] if r.get(key) else np.nan for r in results], float)
    ok = np.isfinite(p)
    m = int(ok.sum())
    holm = np.full(len(p), np.nan); bh = np.full(len(p), np.nan)
    if m:
        idx = np.where(ok)[0]; order = idx[np.argsort(p[idx])]
        run = 0.0
        for i, j in enumerate(order):
            run = max(run, min(1.0, (m - i) * p[j])); holm[j] = run
        run = 1.0
        for i, j in reversed(list(enumerate(order))):
            run = min(run, min(1.0, p[j] * m / (i + 1))); bh[j] = run
    rows = [{"model": n, "p_raw": float(a), "p_holm": float(b), "p_bh": float(c),
             "significant_holm": bool(b < alpha), "significant_bh": bool(c < alpha)}
            for n, a, b, c in zip(names, p, holm, bh)]
    return {"n_tests": m, "alpha": alpha, "rows": sorted(rows, key=lambda r: r["p_raw"])}


# ── calibration ────────────────────────────────────────────────────────────────
def calibration(y, p, bins: int = 10) -> Dict:
    """Reliability table and expected calibration error (equal-count bins)."""
    y = np.asarray(y, float); p = np.asarray(p, float)
    ok = np.isfinite(p); y, p = y[ok], p[ok]
    if len(y) < bins * 5:
        return {"n": int(len(y)), "ece": None, "bins": []}
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    which = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    out, ece = [], 0.0
    for b in range(len(edges) - 1):
        s = which == b
        if not s.any():
            continue
        mp, fy = float(p[s].mean()), float(y[s].mean())
        ece += s.mean() * abs(mp - fy)
        out.append({"mean_predicted": mp, "observed_up": fy, "n": int(s.sum())})
    spread = float(p.max() - p.min())
    return {"n": int(len(y)), "ece": float(ece), "prediction_range": spread, "bins": out}


# ── horizon ────────────────────────────────────────────────────────────────────
def horizon_sensitivity(panel: pd.DataFrame, prices: pd.DataFrame, cols: List[str],
                        market: pd.DataFrame = None, horizons=(1, 3, 5), n_folds: int = 5,
                        factory: Callable = baselines.make_logit) -> List[dict]:
    """
    Repeat the price-only benchmark for h-day excess returns.  Overlapping
    h-day labels would leak across the train/test boundary, so the embargo is
    set to h days.  Answers: is next-day simply the wrong horizon?
    """
    px = prices[["Date", "ticker", "Close"]].copy()
    px["Date"] = pd.to_datetime(px["Date"]).dt.normalize()
    px = px.sort_values(["ticker", "Date"]).drop_duplicates(["ticker", "Date"])
    mk = None
    if market is not None and len(market):
        mk = market[["Date", "Close"]].copy(); mk["Date"] = pd.to_datetime(mk["Date"]).dt.normalize()
        mk = mk.sort_values("Date").drop_duplicates("Date").set_index("Date")["Close"]
    rows = []
    for h in horizons:
        f = px.copy()
        f["fwd_h"] = f.groupby("ticker")["Close"].shift(-h) / f["Close"] - 1
        if mk is not None:
            mf = (mk.shift(-h) / mk - 1).rename("mkt_h")
            f = f.merge(mf, left_on="Date", right_index=True, how="left")
            f["exc_h"] = f["fwd_h"] - f["mkt_h"]
        else:
            f["exc_h"] = f["fwd_h"] - f.groupby("Date")["fwd_h"].transform("mean")
        sub = panel.drop(columns=[c for c in ("exc_h",) if c in panel]).merge(
            f[["Date", "ticker", "exc_h"]], on=["Date", "ticker"], how="left")
        sub = sub.dropna(subset=["exc_h"]).sort_values(["Date", "ticker"]).reset_index(drop=True)
        y = (sub["exc_h"] > 0).astype(int).values
        folds = walk_forward_splits(sub["Date"], n_folds=n_folds, embargo=max(1, h))
        p = _oos(factory, _matrix(sub, cols), y, folds)
        ok = ~np.isnan(p)
        test = sub[ok]
        row = {"horizon_days": h, "embargo": max(1, h), "n_test": int(ok.sum()),
               "majority_rate": float(max(y[ok].mean(), 1 - y[ok].mean()))}
        for name, pp in (("logistic", p[ok]), ("reversal", 1 - np.where(np.sign(test["ret_1"].fillna(0)) > 0, 0.55,
                         np.where(np.sign(test["ret_1"].fillna(0)) < 0, 0.45, 0.5)))):
            yhat = (pp >= 0.5).astype(int)
            row[f"{name}_accuracy"] = float((yhat == y[ok]).mean())
            row[f"{name}_auc"] = float(roc_auc_score(y[ok], pp))
            row[f"{name}_clustered_p"] = stats_tests.clustered_directional_test(
                y[ok], yhat, test["Date"].values)["p_value"]
            # Gross edge of one position held h days: mean of sign(prediction) x h-day excess return.
            sgn = np.where(pp > 0.5, 1.0, np.where(pp < 0.5, -1.0, 0.0))
            row[f"{name}_edge_bps_per_trade"] = float(np.mean(sgn * test["exc_h"].values) * 1e4)
        rows.append(row)
    return rows
