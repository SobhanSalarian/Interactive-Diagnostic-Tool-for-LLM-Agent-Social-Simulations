# Interactive Diagnostic Tool for LLM-Agent Social Simulations

Companion code for *"Diagnosing the Believability–Reliability Gap in
LLM-Agent Simulations of Online Communities"* (WISE 2026 / ICDM 2026
demo track). It runs generative-agent social simulations (commons dilemma,
information consensus, and related scenarios), scores each trial's
individual **believability (B)** against the group's collective
**task-outcome reliability (V)**, and provides an interactive dashboard for
exploring where the two diverge.

## Repository layout

```
reverie/backend_server/     Simulation engine, analysis pipeline, and dashboard
  ├─ persona/                Generative-agent cognitive architecture (perceive,
  │                          retrieve, plan, execute, reflect) — based on the
  │                          Park et al. generative-agents architecture
  ├─ scenarios/               Task definitions (commons_dilemma, information_consensus, …)
  ├─ measurement/             Believability / reliability scoring (micro.py)
  ├─ analysis/                Statistical analysis scripts behind the paper's figures
  ├─ dashboard/                Streamlit dashboard pages
  ├─ dashboard_app.py          Dashboard entry point
  ├─ experiment_runner.py      Headless experiment runner (produces experiment_results_*/)
  ├─ experiment_results_*/     Pre-computed experiment runs (data the dashboard reads)
  ├─ ANALYSIS_NOTES.md         How the paper's reported numbers map to the analysis code
  ├─ LIMITATIONS.md            Detailed, tiered limitations record
  └─ HUMAN_EVAL_README.md      Human-evaluation (rater) pipeline

environment/frontend_server/  Django-based 2D visual replay of a simulation run
                               (the original generative-agents "Smallville" viewer)
```

## Quickstart — the dashboard

The dashboard is a **read-only viewer**: it loads scores and traces that
`experiment_runner.py` / `experiment_analysis.py` already produced under
`experiment_results_*/` (already included in this repo) and requires
**no API key** for its default path.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cd reverie/backend_server
streamlit run dashboard_app.py
```

Open the URL Streamlit prints (default `http://localhost:8501`). Four
stages, navigable from the sidebar:

1. **Simulation** — browse existing `experiment_results_*/` runs and select
   one to carry forward.
2. **Automated Evaluation** — the (B, V) plane, gap cases, 7-way failure
   typing, early-warning classifier, and pluggable judge-swap panel
   (OpenAI / local Ollama / Anthropic — all optional, only needed if you
   want to re-score a trial against a different judge).
3. **Human Evaluation** — the rater UI (password-gated), reused from
   `human_eval_ui.py`.
4. **Final Report** — condition-level summary, the Δ = B − V distribution,
   and the human-rating reliability gate.

More detail on each stage: [`reverie/backend_server/dashboard/README.md`](reverie/backend_server/dashboard/README.md).

### Notes on `utils.py`

`reverie/backend_server/utils.py` holds local paths and, optionally, an
OpenAI API key — it's read by the simulation engine and by the dashboard's
judge-swap panel. It reads the key from the `OPENAI_API_KEY` environment
variable rather than storing one in the file, so it's safe to keep
version-controlled. Set `OPENAI_API_KEY` (and `ANTHROPIC_API_KEY`, if
you'll use the Anthropic judge profile) in your shell before launching if
you want the "OpenAI model swap" or "Anthropic" judge-swap profiles — the
default "Replay" profile and everything else in the dashboard works without
either.

## Running a new simulation

`experiment_runner.py` runs headless generative-agent trials and writes an
`experiment_results_*/` folder the dashboard can read:

```bash
cd reverie/backend_server
python experiment_runner.py --help
```

This requires a working `OPENAI_API_KEY` (the agents' cognition is
LLM-driven). See `preflight.py` for the pre-run validation checks it runs
automatically, and `ANALYSIS_NOTES.md` for how to reproduce the paper's
reported statistics from a completed run via `experiment_analysis.py`.

## The frontend visualizer (optional)

`environment/frontend_server/` is a separate Django app that renders a 2D
top-down replay of a simulation run (map, agent sprites, movement) — it is
not required for the dashboard above. See its own `Procfile` / files for
how it's served; it targets Python 3.9 and has its own
`requirements.txt`.

## Further reading

- [`reverie/backend_server/ANALYSIS_NOTES.md`](reverie/backend_server/ANALYSIS_NOTES.md) — how each reported figure in the paper is reproduced from the code.
- [`reverie/backend_server/LIMITATIONS.md`](reverie/backend_server/LIMITATIONS.md) — a detailed, tiered limitations record.
- [`reverie/backend_server/HUMAN_EVAL_README.md`](reverie/backend_server/HUMAN_EVAL_README.md) — the human-rater pipeline and packet generation.
- [`reverie/backend_server/dashboard/README.md`](reverie/backend_server/dashboard/README.md) — dashboard stages and judge-swap profiles in detail.
