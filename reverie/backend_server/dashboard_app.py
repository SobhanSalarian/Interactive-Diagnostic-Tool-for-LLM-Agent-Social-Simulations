"""
dashboard_app.py — Believability-Reliability Dashboard entry point.

Run from backend_server/:
    streamlit run dashboard_app.py

Four-stage pipeline console (v1 is load-only across all stages — see the
build plan for why "run a new simulation" is a deferred fast-follow):

    1. Simulation           — browse existing experiment_results_*/ runs
    2. Automated Evaluation — (B,V) plane, gap cases, failure typing,
                               early warning, placebo toggle, judge swap
    3. Human Evaluation     — the existing human_eval_ui.py, reused as-is
    4. Final Report         — reconciled H1-H5 + human-rating reliability gate
"""
import streamlit as st

from dashboard import sim_page, eval_page, report_page, style

st.set_page_config(
    page_title="Believability-Reliability Dashboard",
    page_icon="🔎",
    layout="wide",
)

pages = [
    st.Page(sim_page.render, title="1. Simulation", icon="🧪",
            url_path="simulation", default=True),
    st.Page(eval_page.render, title="2. Automated Evaluation", icon="📊",
            url_path="automated-evaluation"),
    st.Page("human_eval_ui.py", title="3. Human Evaluation", icon="🧑‍🤝‍🧑",
            url_path="human-evaluation"),
    st.Page(report_page.render, title="4. Final Report", icon="📈",
            url_path="final-report"),
]

style.init_session_state()
current_page = st.navigation(pages)
current_page.run()
