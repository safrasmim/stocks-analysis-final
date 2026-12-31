"""
walkforward.py
Expanding-window walk-forward splits with an embargo gap.

Random or stratified splits let the model train on days after the test days,
which inflates accuracy whenever there is serial correlation, overlapping
news, or regime structure.  Here every test fold lies strictly after its
training data, with `embargo` trading days dropped in between so that targets
spanning several days cannot straddle the boundary (purging, after
Lopez de Prado, 2018).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, List, Tuple

import numpy as np
import pandas as pd


@dataclass
class Fold:
    k: int
    train_days: Tuple[str, str]
    test_days: Tuple[str, str]
    train_idx: np.ndarray
    test_idx: np.ndarray


def walk_forward_splits(dates: pd.Series, n_folds: int = 5, min_train_frac: float = 0.4,
                        embargo: int = 1) -> List[Fold]:
    d = pd.to_datetime(dates).dt.normalize()
    uniq = np.array(sorted(d.unique()))
    n = len(uniq)
    start = int(n * min_train_frac)
    edges = np.linspace(start, n, n_folds + 1).astype(int)
    folds = []
    for k in range(n_folds):
        test_lo, test_hi = edges[k], edges[k + 1]
        train_hi = max(0, test_lo - embargo)
        if train_hi <= 10 or test_hi <= test_lo:
            continue
        train_days = uniq[:train_hi]
        test_days = uniq[test_lo:test_hi]
        tr = np.where(d.isin(train_days))[0]
        te = np.where(d.isin(test_days))[0]
        folds.append(Fold(k, (str(train_days[0])[:10], str(train_days[-1])[:10]),
                          (str(test_days[0])[:10], str(test_days[-1])[:10]), tr, te))
    return folds


def check_folds(folds: List[Fold], dates: pd.Series) -> dict:
    """Verify every training date precedes every test date in each fold."""
    d = pd.to_datetime(dates).values
    bad = [f.k for f in folds if d[f.train_idx].max() >= d[f.test_idx].min()]
    return {"passed": not bad, "bad_folds": bad}
