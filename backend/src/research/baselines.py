"""
baselines.py
Benchmarks every proposed model must beat before any claim is made.

  majority      predicts the training set's majority class
  persistence   predicts that today's excess move repeats tomorrow
  reversal      predicts that today's excess move reverses tomorrow
  momentum_20   sign of the trailing 20-day return
  logit_price   logistic regression on price features only

Each returns a probability of "up" so that all models share one evaluation path.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


def majority(y_train, n_test):
    p = float(np.mean(y_train))
    return np.full(n_test, 1.0 if p >= 0.5 else 0.0) * 0.98 + 0.01


def persistence(test_df: pd.DataFrame, col: str = "ret_1"):
    s = np.sign(test_df[col].fillna(0).values)
    return np.where(s > 0, 0.55, np.where(s < 0, 0.45, 0.5))


def reversal(test_df: pd.DataFrame, col: str = "ret_1"):
    return 1 - persistence(test_df, col)


def momentum(test_df: pd.DataFrame, col: str = "ret_20"):
    return persistence(test_df, col)


def make_logit():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=0.1, max_iter=2000))
