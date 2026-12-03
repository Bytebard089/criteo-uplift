"""Step 2: check the randomisation and measure the average effect before any modelling."""

import json
from pathlib import Path

import duckdb

from criteo_uplift import checks, data

if __name__ == "__main__":
    con = duckdb.connect()
    full = str(data.FULL)
    report = {
        "treatment_share": checks.treatment_share(con, full),
        "balance": checks.balance(con, full),
        "average_effect": {o: checks.average_effect(con, full, o) for o in data.OUTCOMES},
        "cupac_on_test_set": {},
        "adjusted_effect_on_test_set": {},
    }
    for outcome in data.OUTCOMES:
        X, t, y = data.arrays(data.TEST, outcome)
        report["cupac_on_test_set"][outcome] = checks.cupac(X, t, y)
        e = checks.cross_fitted_propensity(X, t)
        report["adjusted_effect_on_test_set"][outcome] = checks.adjusted_effect(X, t, y, e)

    Path("reports").mkdir(exist_ok=True)
    Path("reports/experiment_checks.json").write_text(json.dumps(report, indent=2))
    s = report["treatment_share"]
    print(f"treated share {s['share']:.5f} [{s['low']:.5f}, {s['high']:.5f}], card says {s['stated_share']}")
    print("largest |SMD|:", max(abs(b["smd"]) for b in report["balance"]))
    for o, e in report["average_effect"].items():
        c = report["cupac_on_test_set"][o]
        a = report["adjusted_effect_on_test_set"][o]
        print(
            f"{o}: propensity AUC {a['propensity_auc']:.4f}; raw {a['effect_raw']:.5f}, IPW {a['effect_ipw']:.5f}, "
            f"AIPW {a['effect_aipw']:.5f} [{a['aipw_low']:.5f}, {a['aipw_high']:.5f}], "
            f"regression {a['effect_regression']:.5f}"
        )
        print(
            f"{o}: effect {e['effect']:.5f} [{e['low']:.5f}, {e['high']:.5f}], lift {e['relative_lift']:.1%}; "
            f"CUPAC variance reduction {c['variance_reduction']:.1%}"
        )
