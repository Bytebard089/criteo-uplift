import numpy as np
import pytest
from sklift.metrics import qini_auc_score, qini_curve, uplift_auc_score
from sklift.metrics import uplift_at_k as sk_uplift_at_k

from criteo_uplift.metrics import (
    RankedOutcomes,
    auuc,
    perfect_qini_score,
    qini_coefficient,
    uplift_at_k,
)


@pytest.fixture
def experiment():
    rng = np.random.default_rng(1)
    n = 20_000
    x = rng.normal(size=n)
    t = rng.binomial(1, 0.85, n)
    p = 0.05 + 0.04 * t * (x > 0)
    y = rng.binomial(1, p)
    # Rounded scores create ties, which the curves must group the same way scikit-uplift does.
    score = np.round(x + rng.normal(scale=0.5, size=n), 1)
    return y, t, score


def test_qini_curve_matches_scikit_uplift(experiment):
    y, t, score = experiment
    x_ours, q_ours = RankedOutcomes(y, t, score).qini()
    x_sk, q_sk = qini_curve(y, score, t)
    np.testing.assert_allclose(x_ours, x_sk)
    np.testing.assert_allclose(q_ours, q_sk)


def test_normalised_areas_match_scikit_uplift(experiment):
    y, t, score = experiment
    assert qini_coefficient(y, t, score) == pytest.approx(qini_auc_score(y, score, t))
    assert auuc(y, t, score) == pytest.approx(uplift_auc_score(y, score, t))


def test_uplift_at_k_matches_scikit_uplift(experiment):
    y, t, score = experiment
    assert uplift_at_k(y, t, score, 0.3) == pytest.approx(sk_uplift_at_k(y, score, t, strategy="overall", k=0.3))


def test_oracle_scores_one_and_informative_beats_random(experiment):
    y, t, score = experiment
    assert qini_coefficient(y, t, perfect_qini_score(y, t)) == pytest.approx(1.0)
    noise = np.random.default_rng(2).normal(size=len(y))
    assert qini_coefficient(y, t, score) > qini_coefficient(y, t, noise)
