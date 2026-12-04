# Who does an ad actually change?

Uplift modelling on Criteo's public ad experiment: 13,979,592 users, 85% shown ads and 15% held back at random. A normal model predicts who will visit the site. An uplift model predicts who visits *because of the ad*, so a limited budget goes to the people the ad persuades instead of people who would have come anyway.

[**Live demo**](https://criteo-uplift.streamlit.app) · [Results table](reports/results.md) · [Experiment checks](reports/experiment_checks.json)

![Demo: dragging the ad budget re-targets a crowd of real test users and moves each model along its curve](reports/figures/demo.gif)

## What I found

- The plain A/B readout overstates the ad by 42%. Treated minus control gives +1.03 visit points, but the dataset pools several ad tests, and the features predict who was treated a little (held-out AUC 0.510; feature imbalance up to 0.049 standard deviations, about 65 times what chance allows with 14M users). Users who were more likely to be treated also visit more on their own. Correcting for that gives +0.73 points [0.68, 0.77], and three different corrections agree (inverse propensity weighting 0.73, doubly robust 0.73, regression adjustment 0.72).
- Ranked by the best model, the top 25% of users account for 95% of the extra visits that showing ads to everyone would cause. With a budget for 20% of users, the model earns 676 extra visits per 100,000 users against 147 from random targeting: 4.6 times as many.
- The simplest model ranked best. On 4.2M held-out users the S-learner had the highest Qini coefficient for visits and conversions. It beat the causal forest in 98% of paired bootstrap resamples (visits) and every other model in 100%. Its estimates are slightly shrunk towards zero, which is expected of an S-learner (average 0.69 points against the measured 0.73), but targeting only uses the order.
- CUPED-style variance reduction with a model-predicted covariate cut the variance of the visit estimate by 31%, so a future test could reach the same precision with about 30% fewer users.

| Model (visits) | Qini, propensity-weighted [95% CI] | Qini, unweighted | Uplift in top 10% | Mean predicted uplift |
|---|---|---|---|---|
| S-learner | **0.073** [0.068, 0.079] | 0.088 | 5.85 pts | 0.69 pts |
| Causal forest | 0.070 [0.066, 0.076] | 0.084 | 5.21 pts | 0.61 pts |
| X-learner | 0.066 [0.061, 0.072] | 0.082 | 5.68 pts | 0.74 pts |
| T-learner | 0.060 [0.055, 0.066] | 0.077 | 5.57 pts | 0.74 pts |
| Random scores | 0.003 [-0.001, 0.007] | 0.003 | 1.11 pts | |

Qini coefficient: 0 is random targeting, 1 is a perfect ranking. Average effect for comparison: 0.73 pts. Conversions follow the same order (S-learner 0.178, causal forest 0.169, X-learner 0.134, T-learner 0.117); full tables in [reports/results.md](reports/results.md).

## How it works

1. DuckDB reads the 311 MB file; 30% of users are held out, stratified by treatment, visit and conversion, and never touched until the final evaluation. Models train on a 3M-user stratified sample of the rest. A guard fails the run if row counts or base rates differ from the dataset card.
2. Before any model is trained, the treated share, feature balance (standardised mean differences) and the average effect are computed in SQL over all 14M users. A cross-fitted propensity model (each user scored by a model that never saw them) measures how predictable treatment is; that is where the tilt above showed up.
3. S-, T- and X-learners are written by hand on LightGBM ([learners.py](src/criteo_uplift/learners.py)); the causal forest comes from econml. The X-learner blends its two halves by each user's estimated chance of treatment rather than a fixed 85%. Tree size and count are tuned on validation log loss of the outcome, since uplift has no per-user label.
4. Qini and uplift curves are implemented in [metrics.py](src/criteo_uplift/metrics.py) and tested to match scikit-uplift exactly. Every model is scored with inverse propensity weights (correcting the tilt) and without (comparable with published numbers). Intervals come from a 200-replicate Poisson bootstrap that uses the same resample for every model, so "A beats B" is a paired comparison.

## Run it

Needs Python 3.12 and [uv](https://docs.astral.sh/uv/). The full pipeline takes about 20 minutes and stays under 2 GB of memory on an 8 GB M3 MacBook.

```bash
uv sync
make prepare    # download (311 MB) and split
make checks     # randomisation checks and corrected average effect
make train      # tune and fit four models, score the test set
make evaluate   # bootstrap metrics, figures, demo data
make app        # the demo, at http://localhost:8501
make test       # 23 tests and lint
```

```
src/criteo_uplift/   data.py (download, split), checks.py (experiment checks), learners.py, metrics.py
scripts/             one script per pipeline step
app/                 Streamlit demo; reads only app/demo_data.json
reports/             results, experiment checks, figures
tests/               metric cross-checks against scikit-uplift, learners on synthetic data with known effects
```

## Limits

- Features are anonymised and randomly projected, so the models say *who* to target, not *why*.
- Conversions are rare (0.29% of users), so conversion results have wide intervals.
- The propensity correction assumes the features capture what differs between the pooled tests. Three methods agreeing makes that likely but does not prove it.
- The demo explores held-out results; it does not score new users.

## Data

[Criteo Uplift Prediction Dataset v2.1](https://ailab.criteo.com/?p=859), licensed CC BY-NC-SA 4.0 and downloaded by the scripts, never stored in this repository. Diemert, Betlei, Renaudin and Amini, *A Large Scale Benchmark for Uplift Modeling*, AdKDD 2018. Code: MIT licence.
