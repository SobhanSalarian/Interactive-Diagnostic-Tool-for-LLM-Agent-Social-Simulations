# Believability–Reliability Dashboard

Interactive tool for the ICDM 2026 demo-track submission companion to
*"Diagnosing the Believability–Reliability Gap in LLM-Agent Simulations of
Online Communities."* It reads the event traces already produced by
`experiment_runner.py` and confronts individual believability (B) against
collective task-outcome reliability (V) on the same traces.

## Run it

```bash
cd reverie/backend_server
source ../../.venv/bin/activate     # or your own venv
streamlit run dashboard_app.py
```

No API key is required for the default path (everything loads pre-computed
scores already on disk). A key is only needed if you use the **OpenAI** or
**Anthropic** judge-swap profiles on the Automated Evaluation page.

## Four stages

1. **Simulation** — browse existing `experiment_results_*/` runs (load-only
   in v1; live simulation launch is a deferred fast-follow — see the
   project's build plan for why).
2. **Automated Evaluation** — the (B,V) plane with gap cases ringed, a
   trial inspector, the 7-way trace-based failure typing, the seed-averaged
   early-warning classifier, the placebo-vs-injection control, and the
   judge-swap panel.
3. **Human Evaluation** — the existing `human_eval_ui.py`, reused as-is.
4. **Final Report** — condition-level summary, the Δ = B − V distribution,
   and the human-rating reliability gate (α ≥ 0.67), including the
   companion study's own 15-packet/3-rater pilot result.

## Judge-swap profiles

The "planning plausibility" (b3) and "response naturalness" (b4)
sub-scores are LLM-judge outputs. Four profiles let you re-score a trial's
existing trace against a different judge without re-simulating anything:

| Profile | Needs a key? | Needs a network call? | Notes |
|---|---|---|---|
| Replay | No | No | Default — just shows the scores already on disk. |
| OpenAI model swap | Yes (`OPENAI_API_KEY`) | Yes | Same client the pipeline itself uses. |
| Local (Ollama + Gemma) | No | Yes (localhost) | See setup below. |
| Anthropic (BYO key) | Yes (entered in the UI) | Yes | Independent cross-provider check. |

### Local judge setup (one-time)

```bash
brew install ollama
brew services start ollama       # runs as a background service
ollama pull gemma4:e4b           # ~9.6 GB; Gemma 4's on-device default size
```

The dashboard talks to it over Ollama's OpenAI-compatible endpoint at
`http://localhost:11434/v1` — editable in the judge-swap panel if you run a
different host/port or model.

## What this does / doesn't write

Every "load" panel reads directly from artifacts `experiment_analysis.py` /
`early_warning.py` already wrote (`analysis/hypothesis_report.json`,
`analysis/feature_table.csv`, the failure taxonomy, the seed-averaged AUCs,
the placebo comparison) — nothing is invented or silently recomputed. The
one write path, judge re-score, calls
`measurement.micro.compute_micro_summary(..., chat_fn=...)` over the
existing trace and only ever shows the result in the UI; it never
overwrites the trial's source-of-truth `micro_summary.json`.
