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
naive = checks["average_effect"]["visit"]

# The headline: what share of the full benefit the best model gets from a quarter of the budget.
visit = DATA["results"]["visit"]
best = visit["best_model"]
quarter = visit["curves"][best]["budget_per_100k"][24] / visit["curves"]["random_per_100k"][-1]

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
  <p class="cu-kicker">A data science project &middot; {share["n"]:,} real people</p>
  <h1>Who does an ad actually <em>change</em>?</h1>
  <p class="cu-lede">Companies pay every time they show an ad, but many people who see one would have visited the
  website anyway. This project finds the people an ad actually changes, using a real experiment run by the ad company
  Criteo: {share["n"]:,} people, 85% picked at random to be shown ads and 15% held back.</p>
  <div class="cu-types" role="list" aria-label="The four kinds of people an ad reaches">
    <div role="listitem"><i class="cu-dot cu-dot-on"></i><b>Persuadable</b><span>Visits only if shown the ad.
      The only people worth paying for.</span></div>
    <div role="listitem"><i class="cu-dot"></i><b>Sure thing</b><span>Visits anyway. The ad is wasted on them.</span></div>
    <div role="listitem"><i class="cu-dot"></i><b>Lost cause</b><span>Won't visit either way.</span></div>
    <div role="listitem"><i class="cu-dot cu-dot-ring"></i><b>Do not disturb</b><span>The ad puts them off.</span></div>
  </div>
  <p class="cu-lede">Nobody can be both shown and not shown the ad, so no one knows which kind a person is. A model
  can still learn it from millions of similar people in both groups, then sort everyone from most to least
  persuadable. With a limited budget, the ad goes to the top of that list.</p>
  <p class="cu-takeaway"><b>The result:</b> showing the ad to the model's top 25% earns {quarter:.0%} of the extra
  visits that showing it to everyone would.</p>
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
  <h2>The obvious calculation overstated the ad by {overstated:.0%}</h2>
  <p>The obvious way to measure an ad is to compare people who saw it with people who didn't:
  {naive["treated_rate"] * 100:.1f} visits per 100 people against {naive["control_rate"] * 100:.1f}, so the ad seems to
  add <b>{v["effect_raw"] * 100:.2f}</b> visits per 100 people. But this data combines several ad experiments, and the
  two groups are not perfectly alike: the people more likely to be shown the ad also tended to visit more on their own.
  The obvious comparison gives the ad credit for some of those visits. Checking the experiment before building any
  model caught this, and correcting for it gives <b>{v["effect_aipw"] * 100:.2f}</b>.</p>
  <p class="cu-bars-title">Extra visits per 100 people caused by the ad</p>
  <div class="cu-bars" role="img" aria-label="Obvious comparison {v["effect_raw"] * 100:.2f} points; corrected
  {v["effect_aipw"] * 100:.2f} points, 95% interval {v["aipw_low"] * 100:.2f} to {v["aipw_high"] * 100:.2f}">
    <div class="cu-bar-row"><span>Obvious comparison</span>
      <div class="cu-track"><div class="cu-bar cu-bar-raw" style="--w:{v["effect_raw"] / scale:.4f}"></div></div>
      <b>{v["effect_raw"] * 100:.2f}</b></div>
    <div class="cu-bar-row"><span>Corrected</span>
      <div class="cu-track"><div class="cu-bar cu-bar-fix" style="--w:{v["effect_aipw"] / scale:.4f}"></div>
        <div class="cu-ci" style="--lo:{v["aipw_low"] / scale:.4f};--hi:{v["aipw_high"] / scale:.4f}"></div></div>
      <b>{v["effect_aipw"] * 100:.2f}</b></div>
  </div>
  <p class="cu-note">For the technically minded: the features predict who was treated slightly (held-out AUC
  {v["propensity_auc"]:.3f}; feature imbalance up to {max_smd:.3f} standard deviations, about {smd_ratio:.0f} times what
  chance allows with this many people). Three corrections agree: inverse propensity weighting
  {v["effect_ipw"] * 100:.2f}, doubly robust {v["effect_aipw"] * 100:.2f} (95% interval {v["aipw_low"] * 100:.2f} to
  {v["aipw_high"] * 100:.2f}) and regression adjustment {v["effect_regression"] * 100:.2f}. For the
  {typical["share_of_users"]:.0%} of people with a typical chance of being shown the ad, it adds
  {typical["effect"] * 100:.2f} visits per 100; for the {high_share:.0%} most likely to be shown it, far more. Every
  model score below is corrected the same way.</p>
</section>
<script>{asset("reveal.js")}</script>
""",
    unsafe_allow_javascript=True,
)

st.html(
    '<h2 class="cu-h2">How the four methods compare</h2>'
    '<p class="cu-intro">Scored on 4.2 million people the models never saw while learning. The ranking score asks how '
    "much better a method's list is than picking people at random: 0 means no better, 1 means perfect.</p>"
)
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
                "Ranking score (Qini)": f"{q['point']:.3f}  [{q['low']:.3f}, {q['high']:.3f}]",
                "Without the correction": f"{qu['point']:.3f}",
                "Beats the T-learner": "reference" if beats is None else f"{beats:.0%} of reruns",
                "Extra per 100 in its top 10%": f"{r['uplift_at_10pct'] * 100:.2f}",
                "Average predicted effect": ""
                if r["mean_predicted_uplift"] is None
                else f"{r['mean_predicted_uplift'] * 100:.2f}",
            }
        )
    with tab:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        res = DATA["results"][outcome]
        pair = res["pairwise_weighted"]["S-learner"]["Causal forest"]["a_beats_b_share"]
        st.caption(
            "Brackets: the range the score would likely fall in if the experiment were rerun (95% interval from 200 "
            f"simulated reruns, the same reruns for every method). The S-learner beats the causal forest in {pair:.0%} "
            f"of them. The measured average effect is {res['weighted_effect'] * 100:.2f} extra per 100 people; the "
            "last column shows each method's average guess against it."
        )

st.html(
    f"""
<section class="cu-method">
  <h2>How it was built</h2>
  <h3>The four methods</h3>
  <ul>
    <li><b>S-learner:</b> one model predicts each person's chance of visiting twice, once as if shown the ad and once
    as if not, and takes the difference. The simplest method, and the best here.</li>
    <li><b>T-learner:</b> two separate models, one learned from people who saw the ad and one from people who didn't.</li>
    <li><b>X-learner:</b> a T-learner whose halves check each other's guesses, designed for groups of very different
    sizes like these (85% and 15%).</li>
    <li><b>Causal forest:</b> many decision trees, each built to split people into groups where the ad's effect
    differs most.</li>
  </ul>
  <h3>The process</h3>
  <ul>
    <li><b>Data.</b> For each person: 12 anonymous traits, whether they were shown ads, and whether they visited or
    converted (for example, bought something). 30% of people were set aside before any modelling and used only for the
    final scores; the models learned from 3 million of the rest.</li>
    <li><b>Checks first.</b> The share of people shown ads, how alike the two groups are, and the average effect were
    measured in SQL over all {share["n"]:,} people before any model was trained. That is where the problem above
    showed up. A variance-reduction technique (CUPED) would let a future test of this size reach the same precision
    with {checks["cupac_on_test_set"]["visit"]["variance_reduction"]:.0%} fewer people.</li>
    <li><b>Limits.</b> The traits are anonymous, so the model says <em>who</em> to show the ad to, not <em>why</em>.
    Conversions are rare (0.29% of people), so their scores are less certain. The data is licensed for
    non-commercial use.</li>
  </ul>
  <p class="cu-foot">Built by Isha Tomar &middot; <a href="{REPO}">Code and full results on GitHub</a></p>
</section>
"""
)
