import numpy as np
import pyarrow as pa

from criteo_uplift import data


def test_post_treatment_column_is_never_a_feature():
    assert not set(data.POST_TREATMENT) & set(data.FEATURES)
    assert not set(data.OUTCOMES) & set(data.FEATURES)


def test_stratified_mask_keeps_every_stratum_proportion():
    rng = np.random.default_rng(0)
    strata = np.r_[np.zeros(9_000, int), np.ones(1_000, int), np.full(30, 2)]
    mask = data.stratified_mask(strata, 0.3, rng)
    for value, size in [(0, 9_000), (1, 1_000), (2, 30)]:
        assert mask[strata == value].sum() == round(size * 0.3)


def test_split_is_disjoint_and_sized(monkeypatch):
    monkeypatch.setattr(data, "TRAIN_ROWS", 2_000)
    rng = np.random.default_rng(0)
    n = 10_000
    table = pa.table(
        {
            "row": np.arange(n),
            "treatment": rng.binomial(1, 0.85, n).astype(np.uint8),
            "visit": rng.binomial(1, 0.05, n).astype(np.uint8),
            "conversion": rng.binomial(1, 0.01, n).astype(np.uint8),
        }
    )
    train, test = data.split(table)
    train_rows, test_rows = set(train["row"].to_pylist()), set(test["row"].to_pylist())
    assert not train_rows & test_rows
    assert abs(len(test_rows) - 3_000) <= 4
    assert abs(len(train_rows) - 2_000) <= 4
