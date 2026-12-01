"""Uplift evaluation: Qini and uplift curves, normalised areas, uplift@k, and a paired bootstrap.

There is no per-user ground truth for uplift (nobody is both shown and not shown the ad),
so every metric ranks users by predicted uplift and compares treated and control outcomes
inside the top of that ranking. Definitions follow scikit-uplift; tests check that they match.
"""

from __future__ import annotations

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
