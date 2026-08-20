"""
eval_page.py — Stage 2: Automated Evaluation.

The payload stage of the ICDM demo paper: the (B,V) plane with gap cases,
the trace-based failure typing, the early-warning panel, the
placebo-vs-injection toggle, and the pluggable-judge re-score action. All
"load" panels read straight from artifacts experiment_analysis.py /
early_warning.py already wrote; the one write path (judge re-score) touches
only a scratch copy of the micro summary, never the source-of-truth files.
"""
import os

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import loaders, style
from dashboard.judge_config import PROFILES, PROFILES_BY_KEY, build_chat_fn

import measurement.micro as micro

SUCCESS_THRESHOLD = {"commons_dilemma": 0.70, "information_consensus": 0.75}
GAP_THRESHOLD = 0.20


# Cached wrappers: the underlying loaders are framework-agnostic (no
# Streamlit import), so caching lives here. Keyed by the plain string/tuple
# args, which is exactly what st.cache_data needs to hash.
@st.cache_data(show_spinner="Classifying failed trials…")
def _cached_failure_taxonomy(run_path, scenario):
    return loaders.load_failure_taxonomy(run_path, scenario)


@st.cache_data(show_spinner="Fitting the early-warning classifier (seed-averaged LOO-CV)…")
def _cached_early_warning(run_path, scenario, condition):
    return loaders.load_early_warning(run_path, scenario=scenario, within_condition=condition)


@st.cache_data(show_spinner="Loading placebo comparison…")
def _cached_placebo_comparison():
    return loaders.load_placebo_comparison()


def _render_bv_plane(run, hyp_report):
    st.subheader("The (B, V) plane")
    st.caption(
        "x = individual believability (B), y = collective task-outcome "
        "reliability (V). Dashed line = success threshold θ. Ringed points "
        "are gap cases (Δ = B − V > 0.20) — believable trials that still fail."
    )

    per_trial = (hyp_report or {}).get("H5", {}).get("per_trial", [])
    if not per_trial:
        st.info("No H5 discrepancy data in this run's hypothesis_report.json.")
        return

    df_all = pd.DataFrame(per_trial)
    st.caption(
        f"Shows **all conditions in this run's scenario** (colour = condition), "
        f"matching the paper's own Fig. 1 — comparing conditions is the point of "
        f"this view. Your Stage 1 selection (`{run['condition']}`) additionally "
        f"scopes the Early Warning panel below."
    )
    only_selected = st.checkbox(
        f"Show only the selected condition (`{run['condition']}`)", value=False,
    )
    df = df_all[df_all["condition"] == run["condition"]] if only_selected else df_all
    df = df.reset_index(drop=True)
    df["trial_id"] = df["condition"] + "/" + df["trial"]

    theta = SUCCESS_THRESHOLD.get(run["scenario"], 0.70)
    fig = go.Figure()

    for cond, group in df.groupby("condition"):
        fig.add_trace(go.Scatter(
            x=group["believability"], y=group["coordination_validity_score"],
            mode="markers", name=cond,
            customdata=group["trial_id"],
            marker=dict(
                size=[16 if g else 10 for g in group["gap_case"]],
                line=dict(width=[2 if g else 0 for g in group["gap_case"]], color="crimson"),
            ),
            hovertemplate="%{customdata}<br>B=%{x:.3f}  V=%{y:.3f}<extra>" + cond + "</extra>",
        ))

    fig.add_hline(y=theta, line_dash="dash", line_color="gray",
                   annotation_text=f"success threshold θ={theta}")
    fig.update_xaxes(title="Believability (B)", range=[0, 1])
    fig.update_yaxes(title="Reliability (V)", range=[0, 1])
    fig.update_layout(height=460, margin=dict(l=10, r=10, t=10, b=10))

    event = st.plotly_chart(fig, width="stretch", on_select="rerun", key="bv_plane")

    points = getattr(getattr(event, "selection", None), "points", None) or []
    if points:
        clicked = points[0].get("customdata")
        if clicked:
            condition, trial_name = clicked.split("/")
            st.session_state["selected_trial_path"] = os.path.join(run["scenario_path"], condition, trial_name)
            st.session_state["_selected_trial_id"] = clicked

    n_gap = int(df["gap_case"].sum())
    caption = f"{n_gap} of {len(df)} trials in this run are gap cases (Δ > {GAP_THRESHOLD})."
    if run["scenario"] == "commons_dilemma":
        n_gap_enriched = int(df[df["condition"] != "baseline"]["gap_case"].sum())
        caption += (
            f" This count is threshold-sensitive at the baseline cluster (20 CD-baseline "
            f"trials sit in a razor-thin Δ=0.191–0.223 band straddling the cutoff) — the "
            f"robust core is the {n_gap_enriched} gap cases from non-baseline conditions, "
            f"which don't move. See `ANALYSIS_NOTES.md`."
        )
    st.caption(caption)


def _render_trial_inspector(run):
    trial_id = st.session_state.get("_selected_trial_id")
    st.subheader("Trial inspector")
    if not trial_id:
        st.caption("Click a point on the plane above to inspect its believability breakdown.")
        return

    condition, trial_name = trial_id.split("/")
    trial_path = os.path.join(run["scenario_path"], condition, trial_name)
    artifacts = loaders.load_trial_artifacts(trial_path)

    st.markdown(f"**{trial_id}**")
    micro_summary = artifacts["micro_summary"] or {}
    macro_summary = artifacts["macro_summary"] or {}

    b_cols = st.columns(4)
    for col, (label, key) in zip(b_cols, [
        ("b1 consistency", "behavioural_consistency"),
        ("b2 memory", "memory_coherence"),
        ("b3 planning", "planning_plausibility"),
        ("b4 naturalness", "response_naturalness"),
    ]):
        values = micro_summary.get(key, {})
        mean_v = round(sum(values.values()) / len(values), 3) if values else None
        col.metric(label, mean_v if mean_v is not None else "n/a")

    st.write(
        f"coordination_score={macro_summary.get('coordination_score')}  ·  "
        f"coordination_success={macro_summary.get('coordination_success')}  ·  "
        f"sustainability={macro_summary.get('sustainability_score')}"
    )

    with st.expander("Raw micro_log.json excerpt (first 5 events)"):
        log = artifacts["micro_log"] or []
        st.json(log[:5])


def _render_failure_taxonomy(run):
    st.subheader("Trace-based failure typing")
    st.caption("Also scenario-wide (all conditions) — see the `conditions` column below "
               "for which condition each failure type actually came from.")
    tax = _cached_failure_taxonomy(run["run_path"], run["scenario"])
    if not tax or tax.get("status") in ("directory_not_found", "error"):
        st.info("Failure taxonomy unavailable for this run.")
        return
    if not tax.get("failure_types"):
        st.caption("No failed trials in this run — nothing to classify.")
        return

    rows = [
        {"type": ftype, "n_trials": info["n_trials"],
         "mean_believability": info["mean_believability"],
         "conditions": ", ".join(info["conditions"]),
         "description": info["description"]}
        for ftype, info in tax["failure_types"].items()
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.caption(
        "Type E (sub-threshold coordination failure) is the believable-but-"
        "failing gap case: no collapse, but agents request just above fair "
        "share and coordination never clears the threshold."
    )


def _render_early_warning(run):
    st.subheader("Early warning: how early is failure predictable?")
    ew = _cached_early_warning(run["run_path"], run["scenario"], run["condition"])
    if not ew or ew.get("status") == "error":
        st.info("Early-warning analysis unavailable for this run.")
        return

    within = ew.get("within_condition", {})
    cond = within.get("condition")
    rows, empty_ks, single_class_ks = [], [], []
    for k, stats in within.items():
        if not isinstance(stats, dict) or "combined" not in stats:
            continue
        if not stats["n"]:
            empty_ks.append(k)
            continue
        if stats["combined"] is None:
            # n > 0 but zero-variance labels (0 failures, or all failures) —
            # ROC-AUC is undefined, not a fittable row; see _can_fit() in
            # analyse_early_warning.py.
            single_class_ks.append((k, stats["n"], stats["failures"]))
            continue
        rows.append({
            "K (steps)": k,
            "combined AUC": stats["combined"]["auc_mean"],
            "macro-only AUC": stats["macro-only"]["auc_mean"] if stats["macro-only"] else None,
            "micro-only AUC": stats["micro-only"]["auc_mean"] if stats["micro-only"] else None,
            "n": stats["n"], "failures": stats["failures"],
        })

    if rows:
        st.caption(f"Within condition `{cond}` (the un-confounded test), leave-one-out, "
                   f"{ew['n_seeds']} random-forest seeds × {ew['trees']} trees:")
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        st.caption(
            "Macro-state features carry the signal; a believability-trace-only "
            "model stays near chance — individual believability does not "
            "forecast collective failure."
        )

    for k, n, failures in single_class_ks:
        if failures == 0:
            st.info(
                f"Condition `{cond}` had **0 failures out of {n} trials** at K={k} "
                f"— every trial succeeded, so there's nothing to predict early. "
                f"ROC-AUC needs both a success and a failure class to be defined; "
                f"with only one class present it isn't computed (not an error)."
            )
        else:
            st.info(
                f"Condition `{cond}` had **{failures} failures out of {n} trials "
                f"(all of them)** at K={k} — every trial failed, so there's no "
                f"success class to discriminate against. ROC-AUC isn't defined "
                f"with only one label class present."
            )

    if not rows and not single_class_ks:
        if empty_ks:
            st.info(
                f"No trials with a prefix of K={empty_ks} steps were found under "
                f"condition `{cond}` for this run — nothing to fit."
            )
        else:
            st.info("Not enough failed trials in this run to fit the classifier.")


def _render_placebo(run):
    st.subheader("Placebo vs. injection: is the coordination gain about content or step?")
    comparison = _cached_placebo_comparison()
    if not comparison:
        st.caption("No `experiment_results_cd_p1` directory found — this control "
                    "was only run for the commons dilemma.")
        return

    rows = [{"arm": arm, **stats} for arm, stats in comparison["arms"].items()]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    ivp = comparison.get("injection_vs_placebo")
    if ivp:
        st.write(
            f"Mann-Whitney U={ivp['u_stat']}, p={ivp['p_value']}, "
            f"Cliff's δ={ivp['cliffs_delta']:+.2f} → **{ivp['verdict']}**"
        )


def _render_judge_swap(run):
    st.subheader("Judge swap")
    st.caption(
        "Re-score planning-plausibility (b3) and response-naturalness (b4) "
        "for one trial against a different judge, over the exact same trace "
        "— no re-simulation. Written to a scratch copy; the source-of-truth "
        "micro_summary.json is never touched."
    )

    trial_id = st.session_state.get("_selected_trial_id")
    if not trial_id:
        st.caption("Select a trial on the plane above first.")
        return

    condition, trial_name = trial_id.split("/")
    trial_path = os.path.join(run["scenario_path"], condition, trial_name)
    artifacts = loaders.load_trial_artifacts(trial_path)
    old_b = (artifacts["micro_summary"] or {}).get("composite_believability", {})
    old_mean = round(sum(old_b.values()) / len(old_b), 4) if old_b else None

    st.metric(f"Currently stored B for {trial_id} (replay — GPT-4o-mini judge)", old_mean)

    profile_key = st.radio(
        "Judge profile", [p.key for p in PROFILES],
        format_func=lambda k: PROFILES_BY_KEY[k].label,
        index=[p.key for p in PROFILES].index(st.session_state.get("judge_profile", "replay")),
        horizontal=True,
    )
    st.caption(PROFILES_BY_KEY[profile_key].description)
    st.session_state["judge_profile"] = profile_key

    kwargs = {}
    if profile_key == "openai":
        kwargs["openai_api_key"] = st.text_input("OPENAI_API_KEY (optional if set as env var)", type="password")
        kwargs["openai_model"] = st.text_input("Model", value="gpt-4o")
    elif profile_key == "local":
        kwargs["local_base_url"] = st.text_input("Ollama base URL", value="http://localhost:11434/v1")
        kwargs["local_model"] = st.text_input("Model", value="gemma4:e4b")
    elif profile_key == "anthropic":
        kwargs["anthropic_api_key"] = st.text_input("Anthropic API key", type="password")
        kwargs["anthropic_model"] = st.text_input("Model", value="claude-haiku-4-5-20251001")

    if profile_key == "replay":
        st.caption(
            "That metric above **is** the replay value — nothing to re-score. "
            "Pick another judge profile to compare it against."
        )
        return

    if st.button("Re-score this trial with this judge", type="primary"):
        chat_fn, error = build_chat_fn(profile_key, **kwargs)
        if error:
            st.error(error)
            return

        micro_log = artifacts["micro_log"]
        if not micro_log:
            st.error("No micro_log.json found for this trial.")
            return

        with st.spinner(f"Re-scoring with {PROFILES_BY_KEY[profile_key].label}…"):
            try:
                rescored = micro.compute_micro_summary(micro_log, chat_fn=chat_fn)
            except Exception as exc:
                st.error(f"Judge call failed: {exc}")
                return

        new_b = rescored.get("composite_believability", {})
        new_mean = round(sum(new_b.values()) / len(new_b), 4) if new_b else None

        c1, c2 = st.columns(2)
        c1.metric("Original B (replay)", old_mean)
        c2.metric(f"B under {PROFILES_BY_KEY[profile_key].label}", new_mean,
                   delta=round(new_mean - old_mean, 4) if (old_mean is not None and new_mean is not None) else None)
        shift = abs(new_mean - old_mean) if (old_mean is not None and new_mean is not None) else None
        if shift is not None and shift >= 0.05:
            st.caption(
                f"This judge moves composite B by {shift:.2f} on the [0,1] scale — "
                "not negligible. That is direct, live evidence for the paper's own "
                "caveat that the planning-plausibility and naturalness sub-scores "
                "are judge-dependent, and that a cross-provider check matters."
            )
        else:
            st.caption(
                "This judge barely moves composite B — consistent with the "
                "believability–reliability link being carried by which modules "
                "an architecture has, not by which judge scores it."
            )


def render():
    style.inject_base_styles()
    style.init_session_state()
    st.title("2. Automated Evaluation")
    style.render_status_strip()

    run = st.session_state.get("selected_run")
    if not run:
        st.warning("Select a run on the **1. Simulation** page first.")
        return

    st.caption(f"Run: `{run['run_folder']}` · scenario: `{run['scenario']}` · condition: `{run['condition']}`")

    if not run.get("has_analysis"):
        st.info(
            "No `analysis/hypothesis_report.json` for this run — automated "
            "evaluation has not been run here yet. Pick a run with `has_analysis=True` "
            "on the Simulation page (e.g. the *_primary runs)."
        )
        return

    hyp_report = loaders.load_hypothesis_report(run["scenario_path"])

    _render_bv_plane(run, hyp_report)
    st.divider()
    _render_trial_inspector(run)
    st.divider()
    _render_failure_taxonomy(run)
    st.divider()
    _render_early_warning(run)
    st.divider()
    _render_placebo(run)
    st.divider()
    _render_judge_swap(run)
