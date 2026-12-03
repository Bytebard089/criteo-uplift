"""Uplift evaluation: Qini and uplift curves, normalised areas, uplift@k, and a paired bootstrap.

There is no per-user ground truth for uplift (nobody is both shown and not shown the ad),
so every metric ranks users by predicted uplift and compares treated and control outcomes
inside the top of that ranking. Definitions follow scikit-uplift; tests check that they match.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class RankedOutcomes:
    """Outcomes and treatment sorted by descending score, with tie groups marked once.

    Sorting is the expensive step, so it happens here once and every curve (including
    each bootstrap replicate, which only changes row weights) reuses the order.
    """

    def __init__(self, y: np.ndarray, t: np.ndarray, score: np.ndarray):
        y, t, score = np.asarray(y, float), np.asarray(t, float), np.asarray(score, float)
        self.order = np.argsort(score, kind="mergesort")[::-1]
        self.y = y[self.order]
        self.t = t[self.order]
        s = score[self.order]
        # Users with equal scores cannot be separated, so the curve only has points where the score changes.
        self.cut = np.r_[np.flatnonzero(np.diff(s)), s.size - 1]

    def counts(self, w: np.ndarray | None = None):
        """Cumulative (n, n_treated, treated outcomes, control outcomes) at each tie-group end."""
        ws = np.ones_like(self.y) if w is None else np.asarray(w, float)[self.order]
        n = np.cumsum(ws)[self.cut]
        nt = np.cumsum(ws * self.t)[self.cut]
        yt = np.cumsum(ws * self.y * self.t)[self.cut]
        yc = np.cumsum(ws * self.y * (1 - self.t))[self.cut]
        return n, nt, yt, yc

    def qini(self, w: np.ndarray | None = None):
        """Qini curve: treated outcomes minus control outcomes scaled to the treated group's size."""
        n, nt, yt, yc = self.counts(w)
        nc = n - nt
        q = yt - yc * np.divide(nt, nc, out=np.zeros_like(nt), where=nc != 0)
        return np.r_[0.0, n], np.r_[0.0, q]

    def uplift(self, w: np.ndarray | None = None):
        """Uplift curve: (treated rate - control rate) among the top n, times n."""
        n, nt, yt, yc = self.counts(w)
        nc = n - nt
        rt = np.divide(yt, nt, out=np.zeros_like(yt), where=nt != 0)
        rc = np.divide(yc, nc, out=np.zeros_like(yc), where=nc != 0)
        return np.r_[0.0, n], np.r_[0.0, (rt - rc) * n]


def _normalised_area(x, curve, x_best, curve_best) -> float:
    # Area above the straight "random targeting" line, as a share of the best possible area.
    base = 0.5 * x[-1] * curve[-1]
    return float((np.trapezoid(curve, x) - base) / (np.trapezoid(curve_best, x_best) - base))


def perfect_qini_score(y: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Oracle ranking: treated responders first, control responders last."""
    y, t = np.asarray(y, float), np.asarray(t, float)
    return y * t - y * (1 - t)


def perfect_uplift_score(y: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Oracle ranking for the uplift curve, as defined in scikit-uplift."""
    y, t = np.asarray(y), np.asarray(t)
    control_responders = np.sum((y == 1) & (t == 0))
    treated_non_responders = np.sum((y == 0) & (t == 1))
    summand = y if control_responders > treated_non_responders else t
    return 2 * (y == t) + summand


def qini_coefficient(y, t, score) -> float:
    """Normalised area under the Qini curve: 0 = random targeting, 1 = perfect."""
    m, p = RankedOutcomes(y, t, score), RankedOutcomes(y, t, perfect_qini_score(y, t))
    return _normalised_area(*m.qini(), *p.qini())


def auuc(y, t, score) -> float:
    """Normalised area under the uplift curve: 0 = random targeting, 1 = perfect."""
    m, p = RankedOutcomes(y, t, score), RankedOutcomes(y, t, perfect_uplift_score(y, t))
    return _normalised_area(*m.uplift(), *p.uplift())


def uplift_at_k(y, t, score, k: float) -> float:
    """Treated rate minus control rate among the top k share of users."""
    y, t = np.asarray(y, float), np.asarray(t, float)
    top = np.argsort(np.asarray(score, float), kind="mergesort")[::-1][: int(len(y) * k)]
    yt, tt = y[top], t[top]
    return float(yt[tt == 1].mean() - yt[tt == 0].mean())


@dataclass
class Interval:
    point: float
    low: float
    high: float

    def as_dict(self) -> dict:
        return {"point": self.point, "low": self.low, "high": self.high}


def bootstrap_metrics(
    y: np.ndarray,
    t: np.ndarray,
    scores: dict[str, np.ndarray],
    reference: str,
    n_boot: int = 200,
    seed: int = 0,
    weights: np.ndarray | None = None,
) -> dict:
    """Qini coefficient and AUUC for every model, with 95% intervals, plus paired differences.

    Uses the Poisson bootstrap: each replicate gives every user a Poisson(1) weight instead of
    resampling rows, which keeps the sort order fixed and makes millions of rows cheap.
    The same weights are used for every model in a replicate, so differences are paired.
    `weights` (e.g. inverse propensity weights) multiply every replicate's weights.
    """
    rng = np.random.default_rng(seed)
    ranked = {name: RankedOutcomes(y, t, s) for name, s in scores.items()}
    best_q = RankedOutcomes(y, t, perfect_qini_score(y, t))
    best_u = RankedOutcomes(y, t, perfect_uplift_score(y, t))

    def one(w):
        bq, bu = best_q.qini(w), best_u.uplift(w)
        return {
            name: (_normalised_area(*r.qini(w), *bq), _normalised_area(*r.uplift(w), *bu)) for name, r in ranked.items()
        }

    base = np.ones(len(y)) if weights is None else np.asarray(weights, float)
    point = one(None if weights is None else base)
    reps = [one(base * rng.poisson(1.0, size=len(y))) for _ in range(n_boot)]

    def interval(values, est):
        lo, hi = np.percentile(values, [2.5, 97.5])
        return Interval(float(est), float(lo), float(hi)).as_dict()

    out = {"n_boot": n_boot, "reference": reference, "models": {}}
    for name in scores:
        q = [r[name][0] for r in reps]
        u = [r[name][1] for r in reps]
        entry = {"qini": interval(q, point[name][0]), "auuc": interval(u, point[name][1])}
        if name != reference:
            dq = [r[name][0] - r[reference][0] for r in reps]
            entry["qini_minus_reference"] = interval(dq, point[name][0] - point[reference][0])
            entry["qini_beats_reference_share"] = float(np.mean(np.array(dq) > 0))
        out["models"][name] = entry
    # Every pair, so "A beats B" claims rest on paired resamples rather than overlapping intervals.
    out["pairwise"] = {
        a: {
            b: {
                "qini_difference": interval([r[a][0] - r[b][0] for r in reps], point[a][0] - point[b][0]),
                "a_beats_b_share": float(np.mean([r[a][0] > r[b][0] for r in reps])),
            }
            for b in scores
            if b != a
        }
        for a in scores
    }
    return out


def budget_curve(y, t, score, shares: np.ndarray, population: int = 100_000, weights=None) -> np.ndarray:
    """Extra outcomes caused by the ad when targeting the top share of users, per `population` users.

    Extra outcomes in the top group = (treated rate - control rate) x group size, read off
    the uplift curve. Random targeting would earn the overall effect x group size instead.
    """
    x, u = RankedOutcomes(y, t, score).uplift(weights)
    n_total = x[-1]
    return np.interp(np.asarray(shares) * n_total, x, u) / n_total * population
