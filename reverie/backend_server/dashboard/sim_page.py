"""
sim_page.py — Stage 1: Simulation (load-only in v1).

Browse the runs already produced by experiment_runner.py and pick one
(scenario + condition) to carry into Stage 2 (Automated Evaluation). "Run a
new simulation" is intentionally disabled in v1 — it is the slowest and
highest-risk part of the pipeline to make reliable live at a demo booth, so
it ships as a fast-follow once the load-only path is solid. See the build
plan's Context section for the reasoning.
"""
import streamlit as st

from dashboard import loaders, style
from dashboard.registry import build_registry


def _describe_run(row):
    trials = loaders.list_trial_dirs(row["path"])
    manifest = None
    if trials:
        manifest = loaders.load_trial_artifacts(trials[0])["run_manifest"]
    return trials, manifest


def render():
    style.inject_base_styles()
    style.init_session_state()
    st.title("1. Simulation")
    style.render_status_strip()

    st.caption(
        "Browse existing experiment runs. Each row is one scenario/condition "
        "combination already produced by experiment_runner.py — nothing here "
        "is recomputed."
    )

    registry = build_registry()
    if registry.empty:
        st.warning("No `experiment_results_*` runs found under backend_server/.")
        return

    scenario_filter = st.multiselect(
        "Scenario", sorted(registry["scenario"].unique()),
        default=sorted(registry["scenario"].unique()),
    )

    only_analysed = st.checkbox(
        "Only show runs with automated evaluation (recommended)",
        value=True,
        help="Most robustness-control runs (placebo arms, persona-panel "
             "replications, IC counterbalance/label controls) were "
             "deliberately analysed through their own smaller scripts "
             "instead of the general H1-H5 pipeline, so they have no "
             "analysis/hypothesis_report.json — Stage 2's plane, failure "
             "typing, and early-warning panels need that file. Uncheck to "
             "browse those runs anyway (e.g. to inspect raw trial data).",
    )

    filtered = registry[registry["scenario"].isin(scenario_filter)]
    if only_analysed:
        filtered = filtered[filtered["has_analysis"]]
    filtered = filtered.reset_index(drop=True)

    display_cols = ["run_folder", "scenario", "condition", "n_trials", "has_analysis"]
    event = st.dataframe(
        filtered[display_cols],
        width="stretch",
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key="sim_registry_table",
    )

    selected_rows = event.selection.rows if hasattr(event, "selection") else []
    if selected_rows:
        row = filtered.iloc[selected_rows[0]].to_dict()
        if st.session_state.get("selected_run") != row:
            st.session_state["selected_run"] = row
            st.session_state["selected_trial_path"] = None  # invalidate downstream drill-down
        st.success(f"Selected: {row['scenario']} / {row['condition']} ({row['n_trials']} trials)")

        trials, manifest = _describe_run(row)
        with st.expander("Run manifest (trial 0)", expanded=False):
            if manifest:
                st.json(manifest)
            else:
                st.write("No run_manifest.json found for this run's first trial.")

        st.caption(f"{len(trials)} trial directories found under `{row['path']}`.")
    else:
        st.info("Select a row above to carry a run into Stage 2 (Automated Evaluation).")

    st.divider()
    st.button(
        "▶ Run a new simulation…",
        disabled=True,
        help="Coming in v1.1 — live simulation launch is deferred so the demo "
             "always has a fast, reliable load-only path. Load an existing run above.",
    )
