import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from criteo_uplift import checks
from criteo_uplift.data import FEATURES


@pytest.fixture
def parquet(tmp_path):
    rng = np.random.default_rng(0)
    n = 50_000
    cols = {f: rng.normal(size=n).astype(np.float32) for f in FEATURES}
    t = rng.binomial(1, 0.85, n)
    y = rng.binomial(1, 0.05 + 0.02 * t)
    path = tmp_path / "x.parquet"
    pq.write_table(pa.table({**cols, "treatment": t.astype(np.uint8), "visit": y.astype(np.uint8)}), path)
    return str(path), t, y


def test_average_effect_matches_numpy(parquet):
    path, t, y = parquet
    res = checks.average_effect(duckdb.connect(), path, "visit")
    assert res["effect"] == pytest.approx(y[t == 1].mean() - y[t == 0].mean())
    assert res["low"] < res["effect"] < res["high"]


def test_random_assignment_is_balanced(parquet):
    path, _, _ = parquet
    smds = checks.balance(duckdb.connect(), path)
    assert len(smds) == len(FEATURES)
    assert max(abs(s["smd"]) for s in smds) < 0.05


def test_treatment_share_interval_covers_observed(parquet):
    path, t, _ = parquet
    res = checks.treatment_share(duckdb.connect(), path)
    assert res["share"] == pytest.approx(t.mean())
    assert res["low"] < res["share"] < res["high"]


def test_cupac_reduces_variance_without_moving_the_estimate():
    rng = np.random.default_rng(0)
    n = 60_000
    X = rng.normal(size=(n, 3))
    t = rng.binomial(1, 0.5, n)
    y = (rng.random(n) < 0.1 + 0.3 * (X[:, 0] > 0) + 0.05 * t).astype(float)
    res = checks.cupac(X, t, y)
    # The features explain var(p) / var(y) = 0.0225 / 0.1875 = 12% of the outcome's variance.
    assert 0.07 < res["variance_reduction"] < 0.13
    assert abs(res["effect_adjusted"] - 0.05) < 4 * res["se_adjusted"]


def test_adjusted_effect_removes_a_tilt_the_raw_difference_keeps():
    """Users with x0 > 0 are treated more often and visit more anyway; the true effect is 0.02."""
    rng = np.random.default_rng(1)
    n = 120_000
    X = rng.normal(size=(n, 3))
    e_true = np.where(X[:, 0] > 0, 0.9, 0.8)
    t = rng.binomial(1, e_true)
    y = rng.binomial(1, 0.05 + 0.10 * (X[:, 0] > 0) + 0.02 * t).astype(float)
    e = checks.cross_fitted_propensity(X, t)
    res = checks.adjusted_effect(X, t, y, e)
    assert res["effect_raw"] > 0.03
    for key in ("effect_ipw", "effect_aipw", "effect_regression"):
        assert abs(res[key] - 0.02) < 0.006
