"""Experiment checks before any modelling: was assignment random, and how big is the average effect?

The group-level checks run as SQL in DuckDB straight on the Parquet file, so all 14M users
are used without loading them into memory.
"""

from __future__ import annotations

import math

import duckdb
import numpy as np
from lightgbm import LGBMRegressor
from scipy import stats

from .data import FEATURES

Z95 = 1.959964


def treatment_share(con: duckdb.DuckDBPyConnection, path: str, stated: float = 0.85) -> dict:
    """Observed treated share with a 95% interval, next to the share the dataset card states.

    The card rounds to two decimals, so a classic sample-ratio-mismatch test against 0.85
    would flag any deviation in the third decimal at this sample size. The interval is the
    honest summary; the chi-square p-value is reported with that caveat.
    """
    n, treated = con.execute(f"SELECT count(*), sum(treatment) FROM '{path}'").fetchone()
    share = treated / n
    se = math.sqrt(share * (1 - share) / n)
    chi2 = (treated - n * stated) ** 2 / (n * stated) + (n - treated - n * (1 - stated)) ** 2 / (n * (1 - stated))
    return {
        "n": int(n),
        "treated": int(treated),
        "share": share,
        "low": share - Z95 * se,
        "high": share + Z95 * se,
        "stated_share": stated,
        "chi2_vs_stated": chi2,
        "p_vs_stated": float(stats.chi2.sf(chi2, df=1)),
    }


def balance(con: duckdb.DuckDBPyConnection, path: str) -> list[dict]:
    """Standardised mean difference (SMD) of every feature between treated and control users.

    SMD = (mean_treated - mean_control) / pooled standard deviation. Below 0.1 is the usual
    "balanced" rule; with random assignment it should be close to 0.
    """
    parts = ", ".join(
        f"avg({f}) FILTER (treatment = 1), avg({f}) FILTER (treatment = 0), "
        f"var_samp({f}) FILTER (treatment = 1), var_samp({f}) FILTER (treatment = 0)"
        for f in FEATURES
    )
    row = con.execute(f"SELECT {parts} FROM '{path}'").fetchone()
    out = []
    for i, f in enumerate(FEATURES):
        m1, m0, v1, v0 = row[4 * i : 4 * i + 4]
        pooled = math.sqrt((v1 + v0) / 2)
        out.append({"feature": f, "mean_treated": m1, "mean_control": m0, "smd": (m1 - m0) / pooled if pooled else 0.0})
    return out


def average_effect(con: duckdb.DuckDBPyConnection, path: str, outcome: str) -> dict:
    """Average treatment effect: treated rate minus control rate, with a Welch 95% interval."""
    q = f"""
        SELECT
            avg({outcome}) FILTER (treatment = 1), var_samp({outcome}) FILTER (treatment = 1),
            count(*) FILTER (treatment = 1),
            avg({outcome}) FILTER (treatment = 0), var_samp({outcome}) FILTER (treatment = 0),
            count(*) FILTER (treatment = 0)
        FROM '{path}'
    """
    r1, v1, n1, r0, v0, n0 = con.execute(q).fetchone()
    diff = r1 - r0
    se = math.sqrt(v1 / n1 + v0 / n0)
    return {
        "outcome": outcome,
        "treated_rate": r1,
        "control_rate": r0,
        "effect": diff,
        "low": diff - Z95 * se,
        "high": diff + Z95 * se,
        "relative_lift": diff / r0,
        "se": se,
    }


def _welch(y, t):
    t = t.astype(bool)
    diff = y[t].mean() - y[~t].mean()
    se = math.sqrt(y[t].var(ddof=1) / t.sum() + y[~t].var(ddof=1) / (~t).sum())
    return diff, se


def cupac(X: np.ndarray, t: np.ndarray, y: np.ndarray, folds: int = 2, seed: int = 0) -> dict:
    """CUPED with a model prediction as the covariate (often called CUPAC).

    CUPED lowers the variance of an A/B estimate by subtracting the part of the outcome a
    pre-experiment variable already explains. This data has no pre-period metric, so the
    covariate is a model's prediction of the outcome from the pre-treatment features alone.
    The model never sees treatment, and predictions are cross-fitted (each row is predicted
    by a model trained on other rows), so the adjusted estimate stays unbiased.
    """
    rng = np.random.default_rng(seed)
    fold = rng.integers(0, folds, size=len(y))
    m = np.empty(len(y))
    for k in range(folds):
        model = LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=31, min_child_samples=500, verbose=-1)
        model.fit(X[fold != k], y[fold != k])
        m[fold == k] = model.predict(X[fold == k])

    y = y.astype(float)
    theta = np.cov(y, m)[0, 1] / m.var(ddof=1)
    y_adj = y - theta * (m - m.mean())
    raw, raw_se = _welch(y, t)
    adj, adj_se = _welch(y_adj, t)
    return {
        "theta": float(theta),
        "effect_raw": raw,
        "se_raw": raw_se,
        "effect_adjusted": adj,
        "se_adjusted": adj_se,
        "variance_reduction": 1 - (adj_se / raw_se) ** 2,
    }
