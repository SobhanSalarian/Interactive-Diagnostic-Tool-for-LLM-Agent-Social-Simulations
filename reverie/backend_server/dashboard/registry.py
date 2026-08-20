"""
registry.py — read-only catalog of experiment runs already on disk.

Scans every ``experiment_results_*/`` folder under backend_server/ for the
``<scenario_slug>/<condition>/trial_*/`` layout used by
``experiment_runner.py`` (see ``run_experiment`` / ``run_experiment_matrix``),
and builds one row per (run folder, scenario, condition) triple. Never reads
individual trial payloads here — that is loaders.py's job once a user has
actually selected a run, so opening the Simulation page stays fast even with
many stored runs.
"""
import os

import pandas as pd

from dashboard._paths import BACKEND

KNOWN_SCENARIO_SLUGS = {"commons_dilemma", "information_consensus"}


def _count_trials(condition_dir):
    try:
        return sum(
            1 for name in os.listdir(condition_dir)
            if name.startswith("trial_")
            and os.path.isdir(os.path.join(condition_dir, name))
        )
    except OSError:
        return 0


def _has_file(condition_dir, *rel_parts):
    return os.path.exists(os.path.join(condition_dir, *rel_parts))


def build_registry(backend_dir=None):
    """
    Return a pandas DataFrame with one row per (run_folder, scenario,
    condition) already present on disk. Columns:

      run_folder   — e.g. "experiment_results_cd_primary"
      scenario     — e.g. "commons_dilemma"
      condition    — e.g. "baseline"
      n_trials     — number of trial_* directories found
      has_analysis — analysis/hypothesis_report.json exists for this scenario
      has_matrix   — matrix_results.json exists for this scenario
      path         — absolute path to <run_folder>/<scenario>/<condition>
    """
    base = backend_dir or BACKEND
    rows = []

    for entry in sorted(os.listdir(base)):
        if not entry.startswith("experiment_results_"):
            continue
        run_dir = os.path.join(base, entry)
        if not os.path.isdir(run_dir):
            continue

        for scenario in sorted(os.listdir(run_dir)):
            if scenario not in KNOWN_SCENARIO_SLUGS:
                continue
            scenario_dir = os.path.join(run_dir, scenario)
            if not os.path.isdir(scenario_dir):
                continue

            has_analysis = os.path.exists(
                os.path.join(scenario_dir, "analysis", "hypothesis_report.json")
            )
            has_matrix = os.path.exists(
                os.path.join(scenario_dir, "matrix_results.json")
            )

            for condition in sorted(os.listdir(scenario_dir)):
                condition_dir = os.path.join(scenario_dir, condition)
                if not os.path.isdir(condition_dir) or condition == "analysis":
                    continue
                n_trials = _count_trials(condition_dir)
                if n_trials == 0:
                    continue

                rows.append({
                    "run_folder": entry,
                    "scenario": scenario,
                    "condition": condition,
                    "n_trials": n_trials,
                    "has_analysis": has_analysis,
                    "has_matrix": has_matrix,
                    "path": condition_dir,
                    "scenario_path": scenario_dir,
                    "run_path": run_dir,
                })

    columns = ["run_folder", "scenario", "condition", "n_trials",
               "has_analysis", "has_matrix", "path", "scenario_path", "run_path"]
    return pd.DataFrame(rows, columns=columns)
