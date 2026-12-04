"""Demo: who does an ad actually change? Reads only app/demo_data.json, so it runs without the data or models."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

HERE = Path(__file__).parent
DATA = json.loads((HERE / "demo_data.json").read_text())
REPO = "https://github.com/Bytebard089/criteo-uplift"

st.set_page_config(page_title="Who does an ad actually change?", page_icon="◐", layout="wide")


def asset(name: str) -> str:
    return (HERE / "assets" / name).read_text()


checks = DATA["checks"]
effect = {o: checks["adjusted_effect_on_test_set"][o] for o in ("visit", "conversion")}
share = checks["treatment_share"]
max_smd = max(abs(b["smd"]) for b in checks["balance"])
# Under pure random assignment an SMD has standard error sqrt(1/n_treated + 1/n_control).
smd_ratio = max_smd / ((1 / share["treated"] + 1 / (share["n"] - share["treated"])) ** 0.5)
overstated = effect["visit"]["effect_raw"] / effect["visit"]["effect_aipw"] - 1

payload = {
    "models": DATA["models"],
    "colors": DATA["colors"],
    "outcomes": {
        o: {
            "curves": DATA["results"][o]["curves"],
            "crowd": DATA["results"][o]["crowd"],
            "best": DATA["results"][o]["best_model"],
        }
        for o in ("visit", "conversion")
    },
}

st.html(f"<style>{asset('style.css')}</style>")

st.html(
    f"""
<header class="cu-hero">
  <p class="cu-kicker">Criteo incrementality experiment &middot; {share["n"]:,} users</p>
  <h1>Who does an ad actually <em>change</em>?</h1>
  <p class="cu-lede">Most ad models predict who will visit. Uplift models predict who visits <em>because</em> of the ad,
  so the budget goes to people it persuades instead of people who would have come anyway.
  Drag the budget and watch who gets targeted.</p>
</header>
<script type="application/json" id="cu-data">{json.dumps(payload)}</script>
{asset("explorer.html")}
""",
    unsafe_allow_javascript=True,
)
# The explorer's code goes in its own call, after its markup.
st.html(f"<script>{asset('explorer.js')}</script>", unsafe_allow_javascript=True)

v = effect["visit"]
bands = v["by_propensity_band"]
typical = next(b for b in bands if b["propensity_band"] == [0.84, 0.86])
high = [b for b in bands if b["propensity_band"][0] >= 0.86]
high_share = sum(b["share_of_users"] for b in high)
scale = max(v["effect_raw"], v["aipw_high"])

st.html(
    f"""
<section class="cu-finding">
  <h2>The plain A/B readout overstated the ad by {overstated:.0%}</h2>
  <p>Treated minus control says the ad adds <b>{v["effect_raw"] * 100:.2f}</b> visit points. But this dataset pools several
  ad tests, and the features predict who was treated a little (held-out AUC {v["propensity_auc"]:.3f}; feature imbalance
  up to {max_smd:.3f} standard deviations, about {smd_ratio:.0f} times what chance allows at this size). Users who were more likely
  to be treated also visit far more on their own, so the plain difference mixes the ad with who was in each group.</p>
  <div class="cu-bars" role="img" aria-label="Plain difference {v["effect_raw"] * 100:.2f} points; corrected
  {v["effect_aipw"] * 100:.2f} points, 95% interval {v["aipw_low"] * 100:.2f} to {v["aipw_high"] * 100:.2f}">
    <div class="cu-bar-row"><span>Plain difference</span>
      <div class="cu-track"><div class="cu-bar cu-bar-raw" style="--w:{v["effect_raw"] / scale:.4f}"></div></div>
      <b>{v["effect_raw"] * 100:.2f} pts</b></div>
    <div class="cu-bar-row"><span>Corrected (doubly robust)</span>
      <div class="cu-track"><div class="cu-bar cu-bar-fix" style="--w:{v["effect_aipw"] / scale:.4f}"></div>
        <div class="cu-ci" style="--lo:{v["aipw_low"] / scale:.4f};--hi:{v["aipw_high"] / scale:.4f}"></div></div>
      <b>{v["effect_aipw"] * 100:.2f} pts</b></div>
  </div>
  <p class="cu-note">Three corrections agree: inverse propensity weighting {v["effect_ipw"] * 100:.2f}, doubly robust
  {v["effect_aipw"] * 100:.2f} [{v["aipw_low"] * 100:.2f}, {v["aipw_high"] * 100:.2f}], regression adjustment
  {v["effect_regression"] * 100:.2f}. For the {typical["share_of_users"]:.0%} of users with a typical chance of treatment
  the ad adds {typical["effect"] * 100:.2f} points; for the {high_share:.0%} most likely to be treated it is far larger.
  Every model score below is weighted to remove this tilt.</p>
</section>
<script>{asset("reveal.js")}</script>
""",
    unsafe_allow_javascript=True,
)

st.html('<h2 class="cu-h2">How the models compare on 4.2M held-out users</h2>')
tabs = st.tabs(["Visits", "Conversions"])
for tab, outcome in zip(tabs, ("visit", "conversion"), strict=True):
    rows = []
    for m in DATA["models"]:
        r = DATA["results"][outcome]["models"][m]
        q, qu = r["weighted"]["qini"], r["unweighted"]["qini"]
        beats = r["weighted"].get("qini_beats_reference_share")
        rows.append(
            {
                "Model": m,
                "Qini (weighted)": f"{q['point']:.3f}  [{q['low']:.3f}, {q['high']:.3f}]",
                "Qini (unweighted)": f"{qu['point']:.3f}  [{qu['low']:.3f}, {qu['high']:.3f}]",
                "Beats T-learner": "reference" if beats is None else f"{beats:.0%} of resamples",
                "Uplift in top 10%": f"{r['uplift_at_10pct'] * 100:.2f} pts",
                "Mean predicted uplift": ""
                if r["mean_predicted_uplift"] is None
                else f"{r['mean_predicted_uplift'] * 100:.2f} pts",
            }
        )
    with tab:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        res = DATA["results"][outcome]
        pair = res["pairwise_weighted"]["S-learner"]["Causal forest"]["a_beats_b_share"]
        st.caption(
            f"Qini coefficient: 0 is random targeting, 1 is perfect. Brackets are 95% bootstrap intervals "
            f"(200 resamples, paired across models). The S-learner beats the causal forest in {pair:.0%} of resamples. "
            f"Measured average effect: {res['weighted_effect'] * 100:.2f} pts; the last column shows each model's "
            "average prediction against it."
        )

st.html(
    f"""
<section class="cu-method">
  <h2>How it was built</h2>
  <ul>
    <li><b>Data.</b> {share["n"]:,} users from Criteo's randomised ad tests: 12 anonymised features, whether the user
    was shown ads (85%) or held back, and whether they visited or converted. 30% held out for testing before any
    modelling; models trained on a 3M-user stratified sample of the rest.</li>
    <li><b>Models.</b> S-, T- and X-learners written by hand on LightGBM, and a causal forest (econml). The simplest,
    the S-learner, ranked users best on both outcomes. Its estimates are slightly shrunk towards zero, as theory warns,
    but targeting only uses the order.</li>
    <li><b>Checks first.</b> Treated share, feature balance and propensity, in DuckDB SQL over all users, before any
    model was trained. CUPED with a model covariate cut the variance of the visit estimate by
    {checks["cupac_on_test_set"]["visit"]["variance_reduction"]:.0%}.</li>
    <li><b>Limits.</b> Features are anonymised, so the model says <em>who</em> to target, not <em>why</em>. Conversions
    are rare (0.29%), so their intervals are wide. The data is licensed for non-commercial use.</li>
  </ul>
  <p class="cu-foot">Built by Isha Tomar &middot; <a href="{REPO}">Code and full results on GitHub</a></p>
</section>
"""
)
