"""Step 3: tune the base model, fit every uplift model on the training sample, score the test set."""

import json
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from lightgbm import LGBMClassifier, early_stopping
from sklearn.metrics import log_loss

from criteo_uplift import data
from criteo_uplift.learners import DEFAULT_PARAMS, CausalForest, SLearner, TLearner, XLearner

FOREST_ROWS = 500_000


def tune(X, t, y, seed=0):
    """Pick tree size and count by validation log loss of the outcome model.

    Uplift itself cannot be validated row by row, so the base learners are tuned on what they
    can be scored on: predicting the outcome. The test set is not touched.
    """
    rng = np.random.default_rng(seed)
    val = rng.random(len(y)) < 0.2
    Xt = np.column_stack([X, t])
    results = []
    for leaves in (15, 31, 63):
        params = {**DEFAULT_PARAMS, "num_leaves": leaves, "n_estimators": 1000}
        model = LGBMClassifier(**params).fit(
            Xt[~val], y[~val], eval_set=[(Xt[val], y[val])], callbacks=[early_stopping(50, verbose=False)]
        )
        loss = log_loss(y[val], model.predict_proba(Xt[val])[:, 1])
        results.append({"num_leaves": leaves, "n_estimators": int(model.best_iteration_), "log_loss": loss})
    best = min(results, key=lambda r: r["log_loss"])
    return {"num_leaves": best["num_leaves"], "n_estimators": max(best["n_estimators"], 50)}, results


if __name__ == "__main__":
    Path("models").mkdir(exist_ok=True)
    report = {}
    for outcome in data.OUTCOMES:
        X, t, y = data.arrays(data.TRAIN, outcome)
        Xte, tte, yte = data.arrays(data.TEST, outcome)
        params, grid = tune(X, t, y)
        print(outcome, "tuned:", params)
        scores = {"t": tte, "y": yte}
        timing = {}
        for model in (SLearner(params), TLearner(params), XLearner(params)):
            start = time.perf_counter()
            scores[model.name] = model.fit(X, t, y).predict(Xte)
            timing[model.name] = time.perf_counter() - start
            print(f"  {model.name}: {timing[model.name]:.0f}s")

        rng = np.random.default_rng(1)
        sub = rng.choice(len(y), size=FOREST_ROWS, replace=False)
        start = time.perf_counter()
        scores["Causal forest"] = CausalForest().fit(X[sub], t[sub], y[sub]).predict(Xte)
        timing["Causal forest"] = time.perf_counter() - start
        print(f"  Causal forest: {timing['Causal forest']:.0f}s")
        # A random score is the floor every model must clear.
        scores["Random"] = rng.random(len(yte))

        pq.write_table(pa.table(scores), f"data/predictions_{outcome}.parquet", compression="zstd")
        report[outcome] = {"params": params, "grid": grid, "seconds": timing, "train_rows": len(y)}
    Path("reports/training.json").write_text(json.dumps(report, indent=2))
