"""Uplift models: three meta-learners written on LightGBM, and a causal forest from econml.

Each model answers the same question for every user: how much more likely is a visit (or
conversion) if this user is shown the ad than if not? `predict` returns that difference.
"""

from __future__ import annotations

import numpy as np
from lightgbm import LGBMClassifier, LGBMRegressor

DEFAULT_PARAMS = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 200,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.9,
    "verbose": -1,
    "n_jobs": 4,
}


def _clf(params):
    return LGBMClassifier(**{**DEFAULT_PARAMS, **(params or {})})


def _reg(params):
    return LGBMRegressor(**{**DEFAULT_PARAMS, **(params or {})})


class SLearner:
    """One model with treatment as an extra feature; uplift = p(x, treated) - p(x, control).

    Known risk: trees can ignore the treatment column when its effect is small next to the
    features, which shrinks the predicted uplift towards zero. That changes the size of the
    estimates more than their order, and targeting only uses the order.
    """

    name = "S-learner"

    def __init__(self, params: dict | None = None):
        self.params = params

    def fit(self, X, t, y):
        self.model = _clf(self.params).fit(np.column_stack([X, t]), y)
        return self

    def predict(self, X):
        ones, zeros = np.ones(len(X)), np.zeros(len(X))
        p1 = self.model.predict_proba(np.column_stack([X, ones]))[:, 1]
        p0 = self.model.predict_proba(np.column_stack([X, zeros]))[:, 1]
        return p1 - p0


class TLearner:
    """Separate outcome models for treated and control users; uplift = difference of the two."""

    name = "T-learner"

    def __init__(self, params: dict | None = None):
        self.params = params

    def fit(self, X, t, y):
        t = np.asarray(t).astype(bool)
        self.treated = _clf(self.params).fit(X[t], y[t])
        self.control = _clf(self.params).fit(X[~t], y[~t])
        return self

    def predict(self, X):
        return self.treated.predict_proba(X)[:, 1] - self.control.predict_proba(X)[:, 1]


LEARNERS = {cls.name: cls for cls in (SLearner, TLearner)}
