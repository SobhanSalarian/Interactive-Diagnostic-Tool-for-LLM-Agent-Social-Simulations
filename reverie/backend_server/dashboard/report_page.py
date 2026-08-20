"""
report_page.py — Stage 4: Final Report.

Reconciles H1-H5 (experiment_analysis.py) with the human-rating reliability
gate (rating_ingestion.py). Mirrors the paper's own honesty about limits: if
Krippendorff's alpha doesn't clear 0.67 on a dimension, this page says so
plainly and states that reported believability is fully automated — it never
presents human ratings as if they fed the final numbers when they didn't.
"""
import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard import loaders, style
from dashboard._paths import rpath

import rating_ingestion as ri


def _condition_table(feature_table: pd.DataFrame) -> pd.DataFrame:
    agg = feature_table.groupby("condition").agg(
        n_trials=("trial", "count"),
        mean_believability=("believability", "mean"),
        success_rate=("coordination_success", "mean"),
        mean_coordination_score=("coordination_score", "mean"),
        mean_sustainability=("sustainability_score", "mean"),
    ).reset_index()
    return agg.round(4)


def _render_condition_table(run):
    ft = loaders.load_feature_table(run["scenario_path"])
    if ft is None:
        st.info("No `feature_table.csv` for this run.")
        return
    st.subheader("Condition-level summary")
    st.dataframe(_condition_table(ft), width="stretch", hide_index=True)


def _render_discrepancy(run, hyp_report):
    h5 = (hyp_report or {}).get("H5", {})
    per_trial = h5.get("per_trial", [])
    if not per_trial:
        st.info("No H5 discrepancy data for this run.")
        return

    st.subheader("Believability–reliability discrepancy (Δ = B − V)")
    df = pd.DataFrame(per_trial)
    fig = px.histogram(df, x="discrepancy", color="condition", nbins=24,
                        labels={"discrepancy": "Δ = B - V"})
    fig.add_vline(x=h5.get("gap_threshold", 0.20), line_dash="dash", line_color="crimson",
                  annotation_text="gap threshold")
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width="stretch")

    st.metric("Gap cases (Δ > gap threshold)", h5.get("n_gap_cases", 0))
    caption = h5.get("note", "")
    if run["scenario"] == "commons_dilemma":
        n_gap_enriched = sum(1 for t in per_trial if t["gap_case"] and t["condition"] != "baseline")
        caption += (
            f" This count is threshold-sensitive at the baseline cluster (20 "
            f"CD-baseline trials sit in a razor-thin Δ=0.191–0.223 band straddling "
            f"the cutoff) — the robust core is the {n_gap_enriched} gap cases from "
            f"non-baseline conditions. See `ANALYSIS_NOTES.md`."
        )
    st.caption(caption)


def _alpha_gate_banner(reliability):
    if reliability.get("acceptable"):
        st.markdown(
            '<p class="bg-gate-pass">✓ Human inter-rater reliability gate met '
            '(α ≥ 0.67 on every dimension) — human ratings are eligible to '
            'inform the reported composite.</p>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<p class="bg-gate-fail">✗ Human inter-rater reliability gate NOT met '
            '(α &lt; 0.67 on at least one dimension) — reported believability '
            'is fully automated; human ratings here are a sanity check only, '
            'not part of the scored composite.</p>',
            unsafe_allow_html=True,
        )


def _render_reliability_table(reliability):
    rows = [
        {"dimension": dim, "alpha": info["alpha"], "status": info["status"], "n_units": info["n_units"]}
        for dim, info in reliability["dimensions"].items()
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def _render_pilot_gate():
    """
    The companion study's existing human-rating evidence: a blinded,
    three-rater, 15-packet pilot at backend_server/pilot_packets/ — not
    scoped to any single experiment run (it was balanced across conditions,
    outcomes, phases and personas as a standalone sanity check). Shown here
    regardless of which run is selected, since that is how the paper itself
    reports it: as the one existing human-validation data point, and the
    reason reported believability is fully automated.
    """
    st.subheader("Existing human-rating pilot (companion study)")
    st.caption(
        "A separate, standalone 15-packet / 3-rater pilot — not tied to the "
        "run selected above. This is the sanity check the paper reports; it "
        "is not what determines whether *this* run's B is automated-only "
        "(every run's B is automated, regardless of this gate)."
    )
    report = loaders.load_pilot_agreement()
    if not report or report.get("status") == "error":
        st.info(f"No completed pilot ratings found ({(report or {}).get('detail', 'unknown error')}).")
        return

    reliability = report["reliability"]
    gate_met = all(info["passes_gate"] for info in reliability.values())
    if gate_met:
        st.markdown(
            '<p class="bg-gate-pass">✓ Human inter-rater reliability gate met '
            '(α ≥ 0.67 on every dimension) — human ratings are eligible to '
            'inform the reported composite.</p>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<p class="bg-gate-fail">✗ Human inter-rater reliability gate NOT met '
            '(α &lt; 0.67 on at least one dimension) — reported believability '
            'is fully automated; human ratings here are a sanity check only, '
            'not part of the scored composite.</p>',
            unsafe_allow_html=True,
        )
    rel_rows = [{"dimension": d, **info} for d, info in reliability.items()]
    st.dataframe(pd.DataFrame(rel_rows), width="stretch", hide_index=True)
    st.caption(
        f"{report['n_packets']} packets, {report['n_raters']} raters, "
        f"{report['n_ratings']} ratings. Threshold: α ≥ 0.67."
    )

    st.markdown("**Human-vs-automated agreement (preliminary convergent validity, not construct validity)**")
    agree_rows = [{"dimension": d, **info} for d, info in report["agreement_per_dimension"].items()]
    st.dataframe(pd.DataFrame(agree_rows), width="stretch", hide_index=True)
    overall = report.get("overall_composite_agreement")
    if overall:
        st.metric("Overall composite agreement (human vs automated B)", f"ρ={overall['rho']:+.2f}",
                   help=f"p={overall['p_value']}, n={overall['n']}. Carried almost entirely by "
                        f"planning plausibility — a sanity check, not validation, since the "
                        f"reliability gate above isn't met.")

    cert = report.get("gap_case_certification")
    if cert and cert["n_baseline_packets_rated"]:
        st.markdown("**Gap-case certification — direct human evidence of the gap**")
        st.write(
            f"Of {cert['n_baseline_packets_rated']} baseline (0%-success) packets rated, "
            f"**{cert['n_certified_believable_by_majority']} were certified believable by a "
            f"majority of raters.** Human raters themselves judged individually-believable "
            f"behaviour in a trial the group collectively failed — direct human evidence for "
            f"the believability-reliability gap, not just an automated-instrument artefact."
        )


def _render_human_eval_gate(run):
    st.subheader("This run's human ratings")
    report = ri.load_and_analyse_ratings(run["scenario_path"])
    if report.get("error") == "no_ratings_found":
        st.info(
            "No completed human ratings found under this run yet. Collect "
            "some via **3. Human Evaluation**, then revisit this page."
        )
        return

    reliability = report["reliability"]
    _alpha_gate_banner(reliability)
    _render_reliability_table(reliability)
    st.caption(
        f"{reliability['n_packets']} packets, {reliability['n_raters']} raters, "
        f"{reliability['n_ratings']} ratings. Threshold: α ≥ {report['alpha_threshold']}."
    )


def render():
    style.inject_base_styles()
    style.init_session_state()
    st.title("4. Final Report")
    style.render_status_strip()

    run = st.session_state.get("selected_run")
    if not run:
        st.warning("Select a run on the **1. Simulation** page first.")
        return

    st.caption(f"Run: `{run['run_folder']}` · scenario: `{run['scenario']}` · condition: `{run['condition']}`")

    if not run.get("has_analysis"):
        st.info("No `analysis/hypothesis_report.json` for this run — nothing to reconcile yet.")
        return

    hyp_report = loaders.load_hypothesis_report(run["scenario_path"])

    _render_condition_table(run)
    st.divider()
    _render_discrepancy(run, hyp_report)
    st.divider()
    _render_pilot_gate()
    st.divider()
    _render_human_eval_gate(run)
