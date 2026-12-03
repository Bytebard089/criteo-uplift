"""Step 4: score every model on the held-out test set, with bootstrap intervals; write reports and demo data.

Two versions of each metric are reported:
- weighted by inverse propensity (the headline): corrects the small tilt in assignment found
  by check_experiment.py, so treated and control users are compared like for like;
- unweighted: the usual benchmark definition, comparable with published numbers.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from criteo_uplift import checks, data  # noqa: E402
from criteo_uplift.metrics import RankedOutcomes, bootstrap_metrics, budget_curve, uplift_at_k  # noqa: E402

MODELS = ["X-learner", "T-learner", "S-learner", "Causal forest", "Random"]
REFERENCE = "T-learner"
SHARES = np.round(np.linspace(0.01, 1.0, 100), 2)
COLORS = {
    "X-learner": "#6b7a90",
    "T-learner": "#1f3a68",
    "S-learner": "#c2410c",
    "Causal forest": "#2f7d5b",
    "Random": "#a8a29e",
}


def downsample(x, y, points=200):
    grid = np.linspace(0, x[-1], points)
    return grid / x[-1], np.interp(grid, x, y) / x[-1]


def evaluate(outcome: str, n_boot: int) -> dict:
    pred = pq.read_table(f"data/predictions_{outcome}.parquet").to_pandas()
    y, t = pred["y"].to_numpy(), pred["t"].to_numpy()
    X, _, _ = data.arrays(data.TEST, outcome)
    e = checks.cross_fitted_propensity(X, t)
    w = checks.ipw_weights(t, e)
    scores = {m: pred[m].to_numpy() for m in MODELS}

    weighted = bootstrap_metrics(y, t, scores, REFERENCE, n_boot=n_boot, seed=1, weights=w)
    unweighted = bootstrap_metrics(y, t, scores, REFERENCE, n_boot=n_boot, seed=2)
    tb = t == 1
    effect = np.average(y[tb], weights=w[tb]) - np.average(y[~tb], weights=w[~tb])

    result = {
        "n_test": int(len(y)),
        "weighted_effect": float(effect),
        "pairwise_weighted": weighted["pairwise"],
        "models": {},
        "curves": {},
    }
    for m in MODELS:
        result["models"][m] = {
            "weighted": weighted["models"][m],
            "unweighted": unweighted["models"][m],
            "uplift_at_10pct": uplift_at_k(y, t, scores[m], 0.10),
            "uplift_at_30pct": uplift_at_k(y, t, scores[m], 0.30),
            # Qini only scores the ranking; this shows whether the size of the predictions is right too.
            "mean_predicted_uplift": float(scores[m].mean()) if m != "Random" else None,
        }
        qx, qy = downsample(*RankedOutcomes(y, t, scores[m]).qini(w))
        result["curves"][m] = {
            "qini_x": qx.round(4).tolist(),
            "qini_y": qy.round(6).tolist(),
            "budget_per_100k": budget_curve(y, t, scores[m], SHARES, weights=w).round(1).tolist(),
        }
    result["curves"]["shares"] = SHARES.tolist()
    # The demo's crowd: 600 real test users ranked by the best model's predicted uplift.
    best = max((m for m in MODELS if m != "Random"), key=lambda m: weighted["models"][m]["qini"]["point"])
    crowd = np.sort(np.random.default_rng(7).choice(scores[best], size=600, replace=False))[::-1]
    result["best_model"] = best
    result["crowd"] = crowd.round(5).tolist()
    result["curves"]["random_per_100k"] = (SHARES * effect * 100_000).round(1).tolist()
    return result


def plot(outcome: str, res: dict) -> None:
    c = res["curves"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    for m in MODELS:
        axes[0].plot(c[m]["qini_x"], c[m]["qini_y"], color=COLORS[m], lw=2 if m == "S-learner" else 1.4, label=m)
        if m != "Random":
            axes[1].plot(c["shares"], c[m]["budget_per_100k"], color=COLORS[m], lw=1.6, label=m)
    axes[1].plot(c["shares"], c["random_per_100k"], color=COLORS["Random"], ls="--", label="Random targeting")
    axes[0].set(
        title=f"Qini curve ({outcome}, propensity-weighted)", xlabel="Share of users targeted", ylabel="Extra per user"
    )
    axes[1].set(
        title=f"Extra {outcome}s per 100K users", xlabel="Share of users targeted", ylabel=f"Extra {outcome}s caused"
    )
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.25)
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(f"reports/figures/{outcome}_curves.png")
    plt.close(fig)


def table(outcome: str, res: dict) -> str:
    rows = [
        f"### {outcome.capitalize()} ({res['n_test']:,} test users)\n",
        "| Model | Qini, weighted [95% CI] | Qini, unweighted [95% CI] | "
        f"Beats {REFERENCE} (share of resamples) | Uplift in top 10% | Mean predicted uplift |",
        "|---|---|---|---|---|---|",
    ]
    for m in MODELS:
        r = res["models"][m]
        qw, qu = r["weighted"]["qini"], r["unweighted"]["qini"]
        beats = r["weighted"].get("qini_beats_reference_share")
        mean = r["mean_predicted_uplift"]
        rows.append(
            f"| {m} | {qw['point']:.3f} [{qw['low']:.3f}, {qw['high']:.3f}] | "
            f"{qu['point']:.3f} [{qu['low']:.3f}, {qu['high']:.3f}] | "
            f"{'reference' if beats is None else f'{beats:.0%}'} | {r['uplift_at_10pct'] * 100:.2f} pts | "
            f"{'' if mean is None else f'{mean * 100:.2f} pts'} |"
        )
    effect_pts = res["weighted_effect"] * 100
    rows.append(f"\nMeasured average effect (propensity-weighted): {effect_pts:.2f} pts.\n")
    return "\n".join(rows) + "\n"


if __name__ == "__main__":
    import sys

    n_boot = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    Path("reports/figures").mkdir(parents=True, exist_ok=True)
    results = {}
    for outcome in data.OUTCOMES:
        results[outcome] = evaluate(outcome, n_boot)
        plot(outcome, results[outcome])
        print(table(outcome, results[outcome]))
    Path("reports/results.json").write_text(json.dumps(results, indent=2))
    Path("reports/results.md").write_text(
        f"# Results\n\nBootstrap: {n_boot} Poisson replicates, paired across models.\n\n"
        + "\n".join(table(o, r) for o, r in results.items())
    )

    checks_report = json.loads(Path("reports/experiment_checks.json").read_text())
    training = json.loads(Path("reports/training.json").read_text())
    demo = {"results": results, "checks": checks_report, "training": training, "models": MODELS, "colors": COLORS}
    Path("app/demo_data.json").write_text(json.dumps(demo))
