"""
monitor.py
Population stability index (PSI) of each feature: recent window against the
training sample.  PSI above 0.25 is the usual threshold for a material shift,
0.10-0.25 for a moderate one.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    e = expected[np.isfinite(expected)]; a = actual[np.isfinite(actual)]
    if len(e) < bins * 5 or len(a) < bins:
        return float("nan")
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    pe = np.histogram(e, edges)[0] / len(e); pa = np.histogram(a, edges)[0] / len(a)
    pe = np.clip(pe, 1e-4, None); pa = np.clip(pa, 1e-4, None)
    return float(np.sum((pa - pe) * np.log(pa / pe)))


def drift(train: pd.DataFrame, recent: pd.DataFrame, features: List[str]) -> Dict:
    rows = []
    for f in features:
        v = psi(train[f].values.astype(float), recent[f].values.astype(float))
        rows.append({"feature": f, "psi": v,
                     "level": "n/a" if not np.isfinite(v) else "high" if v > 0.25 else "moderate" if v > 0.10 else "low"})
    worst = max((r["psi"] for r in rows if np.isfinite(r["psi"])), default=float("nan"))
    return {"max_psi": worst, "status": "warn" if np.isfinite(worst) and worst > 0.25 else "ok", "features": rows}
