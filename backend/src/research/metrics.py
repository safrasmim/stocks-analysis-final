"""
metrics.py
Classification and probability metrics suited to near-balanced, noisy
directional targets.  Accuracy alone hides class imbalance, so balanced
accuracy, the Matthews correlation coefficient and probabilistic scores
(Brier, log loss) are always reported alongside it.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss,
                             f1_score, log_loss, matthews_corrcoef, roc_auc_score)


def classification_report(y, p_up, threshold: float = 0.5) -> dict:
    y = np.asarray(y).astype(int)
    p = np.clip(np.asarray(p_up, dtype=float), 1e-6, 1 - 1e-6)
    yhat = (p >= threshold).astype(int)
    out = {
        "n": int(len(y)),
        "up_share": float(y.mean()) if len(y) else float("nan"),
        "accuracy": float(accuracy_score(y, yhat)),
        "balanced_accuracy": float(balanced_accuracy_score(y, yhat)),
        "mcc": float(matthews_corrcoef(y, yhat)) if len(np.unique(yhat)) > 1 else 0.0,
        "f1_up": float(f1_score(y, yhat, zero_division=0)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
    }
    out["auc"] = float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan")
    return out
