import numpy as np
import pytest
from sklift.metrics import qini_auc_score, qini_curve, uplift_auc_score
from sklift.metrics import uplift_at_k as sk_uplift_at_k

from criteo_uplift.metrics import (
    RankedOutcomes,
    auuc,
    bootstrap_metrics,
    budget_curve,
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


def test_bootstrap_point_estimates_equal_direct_metrics():
    rng = np.random.default_rng(4)
    n = 20_000
    score = rng.normal(size=n)
    t = rng.binomial(1, 0.85, n)
    y = rng.binomial(1, 0.05 + 0.15 * t * (score > 0))
    noise = np.random.default_rng(3).normal(size=len(y))
    res = bootstrap_metrics(y, t, {"model": score, "random": noise}, reference="random", n_boot=30)
    m = res["models"]["model"]
    assert m["qini"]["point"] == pytest.approx(qini_coefficient(y, t, score))
    assert m["qini"]["low"] <= m["qini"]["point"] <= m["qini"]["high"]
    assert m["qini_minus_reference"]["low"] > 0
    assert "qini_minus_reference" not in res["models"]["random"]
    pair = res["pairwise"]["model"]["random"]
    assert pair["qini_difference"]["point"] == pytest.approx(m["qini_minus_reference"]["point"])
    assert res["pairwise"]["random"]["model"]["a_beats_b_share"] == pytest.approx(1 - pair["a_beats_b_share"])


def test_budget_curve_at_full_targeting_equals_average_effect(experiment):
    y, t, score = experiment
    effect = y[t == 1].mean() - y[t == 0].mean()
    full = budget_curve(y, t, score, np.array([1.0]), population=100_000)[0]
    assert full == pytest.approx(effect * 100_000)


def test_weighted_budget_curve_ends_at_weighted_effect(experiment):
    y, t, score = experiment
    w = np.random.default_rng(5).uniform(0.5, 2.0, size=len(y))
    effect = np.average(y[t == 1], weights=w[t == 1]) - np.average(y[t == 0], weights=w[t == 0])
    full = budget_curve(y, t, score, np.array([1.0]), weights=w)[0]
    assert full == pytest.approx(effect * 100_000)


def test_unit_weights_change_nothing(experiment):
    y, t, score = experiment
    noise = np.random.default_rng(6).normal(size=len(y))
    plain = bootstrap_metrics(y, t, {"m": score, "r": noise}, reference="r", n_boot=5)
    ones = bootstrap_metrics(y, t, {"m": score, "r": noise}, reference="r", n_boot=5, weights=np.ones(len(y)))
    assert plain["models"]["m"]["qini"] == pytest.approx(ones["models"]["m"]["qini"])
