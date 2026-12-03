# Results

Bootstrap: 200 Poisson replicates, paired across models.

### Visit (4,193,878 test users)

| Model | Qini, weighted [95% CI] | Qini, unweighted [95% CI] | Beats T-learner (share of resamples) | Uplift in top 10% | Mean predicted uplift |
|---|---|---|---|---|---|
| X-learner | 0.066 [0.061, 0.072] | 0.082 [0.076, 0.086] | 100% | 5.68 pts | 0.74 pts |
| T-learner | 0.060 [0.055, 0.066] | 0.077 [0.072, 0.082] | reference | 5.57 pts | 0.74 pts |
| S-learner | 0.073 [0.068, 0.079] | 0.088 [0.083, 0.093] | 100% | 5.85 pts | 0.69 pts |
| Causal forest | 0.070 [0.066, 0.076] | 0.084 [0.078, 0.089] | 100% | 5.21 pts | 0.61 pts |
| Random | 0.003 [-0.001, 0.007] | 0.003 [-0.000, 0.006] | 0% | 1.11 pts |  |

Measured average effect (propensity-weighted): 0.73 pts.


### Conversion (4,193,878 test users)

| Model | Qini, weighted [95% CI] | Qini, unweighted [95% CI] | Beats T-learner (share of resamples) | Uplift in top 10% | Mean predicted uplift |
|---|---|---|---|---|---|
| X-learner | 0.134 [0.108, 0.161] | 0.140 [0.118, 0.167] | 94% | 0.73 pts | 0.10 pts |
| T-learner | 0.117 [0.095, 0.142] | 0.124 [0.103, 0.150] | reference | 0.72 pts | 0.10 pts |
| S-learner | 0.178 [0.153, 0.203] | 0.185 [0.162, 0.214] | 100% | 0.81 pts | 0.10 pts |
| Causal forest | 0.169 [0.145, 0.196] | 0.179 [0.155, 0.206] | 100% | 0.82 pts | 0.09 pts |
| Random | 0.007 [-0.008, 0.021] | 0.007 [-0.006, 0.021] | 0% | 0.12 pts |  |

Measured average effect (propensity-weighted): 0.10 pts.

