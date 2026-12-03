import numpy as np
import pytest

from criteo_uplift.learners import CausalForest, SLearner, TLearner, XLearner
from criteo_uplift.metrics import qini_coefficient

FAST = {"n_estimators": 80, "min_child_samples": 50}


@pytest.fixture(scope="module")
def synthetic():
    """Only users with x0 > 0 respond to the ad (+15 points); the rest are unaffected."""
    rng = np.random.default_rng(0)
    n = 30_000
    X = rng.normal(size=(n, 4))
    t = rng.binomial(1, 0.85, n)
    true_uplift = 0.15 * (X[:, 0] > 0)
    y = rng.binomial(1, 0.1 + 0.05 * (X[:, 1] > 0) + t * true_uplift)
    return X, t, y, true_uplift


@pytest.mark.parametrize("learner", [SLearner(FAST), TLearner(FAST), XLearner(FAST)], ids=lambda m: m.name)
def test_meta_learners_recover_who_responds(synthetic, learner):
    X, t, y, true_uplift = synthetic
    pred = learner.fit(X, t, y).predict(X)
    responders, others = pred[true_uplift > 0].mean(), pred[true_uplift == 0].mean()
    assert responders - others > 0.08
    assert qini_coefficient(y, t, pred) > 0.2


def test_causal_forest_recovers_who_responds(synthetic):
    X, t, y, true_uplift = synthetic
    pred = CausalForest(n_estimators=40, min_samples_leaf=100).fit(X, t, y).predict(X)
    assert pred[true_uplift > 0].mean() - pred[true_uplift == 0].mean() > 0.08


def test_x_learner_propensity_is_flat_under_random_assignment(synthetic):
    X, t, y, _ = synthetic
    model = XLearner(FAST).fit(X, t, y)
    e = model.propensity.predict_proba(X)[:, 1]
    assert abs(e.mean() - t.mean()) < 0.01
    assert e.std() < 0.03
