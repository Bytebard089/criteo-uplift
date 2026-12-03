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


def propensity_model() -> LGBMClassifier:
    """Predicts the chance of being treated from the features.

    Treatment was randomised within each pooled ad test, but the tests had different shares
    and populations, so the features predict treatment slightly (held-out AUC 0.509). A
    deliberately smooth model: it should capture that small tilt, not noise.
    """
    return LGBMClassifier(
        n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=2000, verbose=-1, n_jobs=4
    )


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


class XLearner:
    """Kunzel et al. (2019). Built for unequal groups like this one (85% treated, 15% control).

    1. Fit outcome models for treated and control users (as the T-learner does).
    2. Impute each user's effect: a treated user's outcome minus what the control model
       predicts for them, and the reverse for control users.
    3. Fit a regression on each set of imputed effects.
    4. Blend the two by the propensity e (the chance of being treated): the control-side
       model gets weight e because it was trained on the smaller group's imputed effects
       using the larger group's outcome model, which is the more reliable direction.
    """

    name = "X-learner"

    def __init__(self, params: dict | None = None):
        self.params = params

    def fit(self, X, t, y):
        t = np.asarray(t).astype(bool)
        y = np.asarray(y, float)
        mu1 = _clf(self.params).fit(X[t], y[t])
        mu0 = _clf(self.params).fit(X[~t], y[~t])
        d1 = y[t] - mu0.predict_proba(X[t])[:, 1]
        d0 = mu1.predict_proba(X[~t])[:, 1] - y[~t]
        self.tau1 = _reg(self.params).fit(X[t], d1)
        self.tau0 = _reg(self.params).fit(X[~t], d0)
        self.propensity = propensity_model().fit(X, t)
        return self

    def predict(self, X):
        e = np.clip(self.propensity.predict_proba(X)[:, 1], 0.01, 0.99)
        return e * self.tau0.predict(X) + (1 - e) * self.tau1.predict(X)


class CausalForest:
    """econml's CausalForestDML: a random forest whose splits maximise differences in effect.

    Outcome and treatment are first "residualised" (the part explained by the features is
    removed), then the forest estimates the effect on what is left. Slow, so it is trained
    on a smaller sample than the meta-learners.
    """

    name = "Causal forest"

    def __init__(self, n_estimators: int = 200, min_samples_leaf: int = 500, seed: int = 0):
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.seed = seed

    def fit(self, X, t, y):
        from econml.dml import CausalForestDML

        self.model = CausalForestDML(
            model_y=_reg({"n_estimators": 200}),
            model_t=propensity_model(),
            discrete_treatment=True,
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            max_samples=0.3,
            cv=2,
            random_state=self.seed,
            n_jobs=4,
        )
        self.model.fit(np.asarray(y, float), np.asarray(t, int), X=X)
        return self

    def predict(self, X):
        return np.asarray(self.model.effect(X)).ravel()


LEARNERS = {cls.name: cls for cls in (SLearner, TLearner, XLearner)}
