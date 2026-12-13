"""Unsupervised anomaly score (Isolation Forest) on the numeric view of a claim.

Kept in its own module so pickled bundles reference claimsense.fraud.anomaly, not __main__.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from claimsense.fraud.features import ENGINEERED, NUMERIC, ORDINAL


class AnomalyScorer:
    cols = list(ORDINAL) + NUMERIC + ENGINEERED

    def __init__(self, contamination: float = 0.06, seed: int = 42):
        self.model = IsolationForest(n_estimators=300, contamination=contamination, random_state=seed, n_jobs=-1)
        self.medians: pd.Series | None = None

    def _prep(self, X: pd.DataFrame) -> np.ndarray:
        return X[self.cols].astype(float).fillna(self.medians).to_numpy()

    def fit(self, X: pd.DataFrame) -> "AnomalyScorer":
        self.medians = X[self.cols].astype(float).median()
        self.model.fit(self._prep(X))
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        """Higher = more unusual."""
        return -self.model.score_samples(self._prep(X))
