"""
style.py — shared look-and-feel and the cross-page pipeline breadcrumb.

Kept deliberately plain (per the "professional, easy, simple" brief): a
neutral palette, generous spacing, no animation. The breadcrumb reads/writes
st.session_state so every page shows the same "where am I in the pipeline"
status strip.
"""
import streamlit as st

SESSION_KEYS = {
    "selected_run": None,          # dict: run_folder/scenario/condition/path/scenario_path/run_path/n_trials
    "selected_trial_path": None,   # str, set when a trial is inspected in stage 2
    "judge_profile": "replay",     # judge_config.PROFILES_BY_KEY key
}


def init_session_state():
    for key, default in SESSION_KEYS.items():
        if key not in st.session_state:
            st.session_state[key] = default


BASE_CSS = """
<style>
.bg-status-strip {
    display: flex;
    gap: 0.75rem;
    align-items: center;
    padding: 0.6rem 1rem;
    border-radius: 0.5rem;
    background: rgba(120, 120, 120, 0.08);
    border: 1px solid rgba(120, 120, 120, 0.18);
    font-size: 0.85rem;
    margin-bottom: 1.2rem;
    flex-wrap: wrap;
}
.bg-status-chip {
    padding: 0.15rem 0.6rem;
    border-radius: 999px;
    background: rgba(120, 120, 120, 0.12);
}
.bg-status-chip.bg-status-set {
    background: rgba(46, 125, 50, 0.16);
    font-weight: 600;
}
.bg-status-chip.bg-status-unset {
    color: rgba(120, 120, 120, 0.9);
}
.bg-gate-pass {
    color: #1b5e20;
    font-weight: 600;
}
.bg-gate-fail {
    color: #b71c1c;
    font-weight: 600;
}
</style>
"""


def inject_base_styles():
    st.markdown(BASE_CSS, unsafe_allow_html=True)


def render_status_strip():
    """Persistent 'where am I in the pipeline' strip, shown at the top of every stage page."""
    init_session_state()
    run = st.session_state.get("selected_run")
    trial = st.session_state.get("selected_trial_path")
    judge = st.session_state.get("judge_profile", "replay")

    def chip(label, value, is_set):
        cls = "bg-status-set" if is_set else "bg-status-unset"
        return f'<span class="bg-status-chip {cls}">{label}: {value}</span>'

    run_label = f"{run['scenario']} / {run['condition']}" if run else "none selected"
    trial_label = trial.rsplit("/", 1)[-1] if trial else "none"

    html = (
        '<div class="bg-status-strip">'
        + chip("Selected run", run_label, run is not None)
        + chip("Trial in view", trial_label, trial is not None)
        + chip("Judge", judge, judge != "replay")
        + "</div>"
    )
    st.markdown(html, unsafe_allow_html=True)
