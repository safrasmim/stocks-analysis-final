"""
stats_tests.py
Significance tests for forecast comparisons.

  binomial_test        Is hit rate above 50% beyond chance?
  pesaran_timmermann   Directional accuracy test that accounts for the
                       base rates of predicted and realised ups
                       (Pesaran and Timmermann, 1992).
  mcnemar              Do two classifiers make significantly different errors
                       on the same test days?
  diebold_mariano      Equal predictive accuracy under a loss function, with a
                       Newey-West long-run variance (Diebold and Mariano, 1995).
  block_bootstrap_ci   Confidence interval that respects serial dependence.
  deflated_sharpe      Sharpe ratio corrected for the number of strategies
                       tried and for non-normal returns (Bailey and
                       Lopez de Prado, 2014).
"""
from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np
from scipy import stats


def binomial_test(hits: int, n: int, p0: float = 0.5) -> dict:
    r = stats.binomtest(hits, n, p0, alternative="greater")
    return {"hit_rate": hits / n if n else float("nan"), "p_value": float(r.pvalue)}


def pesaran_timmermann(y_true, y_pred) -> dict:
    y = np.asarray(y_true).astype(int)
    x = np.asarray(y_pred).astype(int)
    n = len(y)
    if n < 10:
        return {"stat": float("nan"), "p_value": float("nan")}
    p_hat = np.mean(y == x)
    py, px = y.mean(), x.mean()
    p_star = py * px + (1 - py) * (1 - px)
    v_hat = p_star * (1 - p_star) / n
    v_star = ((2 * py - 1) ** 2 * px * (1 - px) / n + (2 * px - 1) ** 2 * py * (1 - py) / n
              + 4 * py * px * (1 - py) * (1 - px) / n ** 2)
    denom = math.sqrt(max(v_hat - v_star, 1e-12))
    s = (p_hat - p_star) / denom
    return {"stat": float(s), "p_value": float(1 - stats.norm.cdf(s))}


def mcnemar(y, pred_a, pred_b) -> dict:
    y = np.asarray(y); a = np.asarray(pred_a) == y; b = np.asarray(pred_b) == y
    n01 = int(np.sum(a & ~b)); n10 = int(np.sum(~a & b))
    if n01 + n10 == 0:
        return {"a_only_right": n01, "b_only_right": n10, "p_value": 1.0}
    r = stats.binomtest(min(n01, n10), n01 + n10, 0.5)
    return {"a_only_right": n01, "b_only_right": n10, "p_value": float(r.pvalue)}


def _newey_west_var(d: np.ndarray, lags: int) -> float:
    d = d - d.mean(); n = len(d)
    v = np.dot(d, d) / n
    for l in range(1, lags + 1):
        w = 1 - l / (lags + 1)
        v += 2 * w * np.dot(d[l:], d[:-l]) / n
    return v / n


def diebold_mariano(loss_a, loss_b, lags: int = 5) -> dict:
    """Negative stat means model A has lower loss.  Two-sided p-value."""
    d = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) < 20:
        return {"stat": float("nan"), "p_value": float("nan"), "mean_diff": float("nan")}
    var = _newey_west_var(d, lags)
    s = d.mean() / math.sqrt(max(var, 1e-18))
    return {"stat": float(s), "p_value": float(2 * (1 - stats.norm.cdf(abs(s)))),
            "mean_diff": float(d.mean())}


def block_bootstrap_ci(values: Sequence[float], stat: Callable = np.mean, block: int = 10,
                       n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> dict:
    v = np.asarray(values, dtype=float)
    n = len(v)
    if n < block * 2:
        return {"estimate": float(stat(v)) if n else float("nan"), "lo": float("nan"), "hi": float("nan")}
    rng = np.random.default_rng(seed)
    n_blocks = int(math.ceil(n / block))
    boots = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, n - block + 1, size=n_blocks)
        sample = np.concatenate([v[s:s + block] for s in starts])[:n]
        boots[b] = stat(sample)
    return {"estimate": float(stat(v)), "lo": float(np.quantile(boots, alpha / 2)),
            "hi": float(np.quantile(boots, 1 - alpha / 2))}


def deflated_sharpe(returns, n_trials: int, sr_trials_var: float | None = None,
                    periods_per_year: int = 250) -> dict:
    """
    Probability that the true Sharpe ratio exceeds the best Sharpe expected
    from n_trials unskilled strategies.  Values below 0.95 mean the backtest
    cannot be distinguished from luck at the 5% level.
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    n = len(r)
    if n < 30 or r.std() == 0:
        return {"sharpe_annual": float("nan"), "dsr": float("nan")}
    sr = r.mean() / r.std(ddof=1)
    skew = stats.skew(r); kurt = stats.kurtosis(r, fisher=False)
    if sr_trials_var is None:
        sr_trials_var = 1.0 / n           # variance of SR estimates under the null
    emc = 0.5772156649
    z1 = stats.norm.ppf(1 - 1 / max(n_trials, 2))
    z2 = stats.norm.ppf(1 - 1 / (max(n_trials, 2) * math.e))
    sr0 = math.sqrt(sr_trials_var) * ((1 - emc) * z1 + emc * z2)
    denom = math.sqrt(max(1 - skew * sr + (kurt - 1) / 4 * sr ** 2, 1e-12))
    dsr = stats.norm.cdf((sr - sr0) * math.sqrt(n - 1) / denom)
    return {"sharpe_annual": float(sr * math.sqrt(periods_per_year)),
            "sr0_annual": float(sr0 * math.sqrt(periods_per_year)),
            "n_trials": int(n_trials), "dsr": float(dsr)}


def clustered_directional_test(y_true, y_pred, dates, lags: int = 5) -> dict:
    """
    Directional accuracy test that is robust to cross-sectional and serial
    dependence.  The classic Pesaran-Timmermann test treats every stock-day as
    independent; in a panel, stocks on the same day move together, so its
    p-values are too small.  Here the excess hit rate over the Pesaran-
    Timmermann benchmark p* is averaged within each date, and the mean of
    those daily values is tested with a Newey-West standard error.
    """
    y = np.asarray(y_true).astype(int); x = np.asarray(y_pred).astype(int)
    d = np.asarray(dates)
    py, px = y.mean(), x.mean()
    p_star = py * px + (1 - py) * (1 - px)
    import pandas as _pd
    daily = _pd.Series((y == x).astype(float) - p_star).groupby(d).mean().sort_index().values
    if len(daily) < 30:
        return {"stat": float("nan"), "p_value": float("nan"), "n_dates": int(len(daily))}
    var = _newey_west_var(daily, lags)
    s = daily.mean() / math.sqrt(max(var, 1e-18))
    return {"stat": float(s), "p_value": float(1 - stats.norm.cdf(s)), "n_dates": int(len(daily)),
            "excess_hit_rate": float(daily.mean())}
