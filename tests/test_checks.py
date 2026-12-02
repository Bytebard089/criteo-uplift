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
