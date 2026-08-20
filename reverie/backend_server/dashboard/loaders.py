"""
loaders.py — thin, read-only wrappers around artifacts already on disk.

Every function here either returns parsed JSON/CSV that experiment_runner.py
/ experiment_analysis.py already wrote, or calls a deterministic,
already-implemented analysis function (early_warning.build_failure_taxonomy,
the seed-averaged AUC / placebo-comparison functions) over that same on-disk
data. Nothing here invents a number: a missing artifact returns None so the
page can say "not yet computed for this run" instead of showing a fabricated
value.
"""
import json
import os

import pandas as pd

from dashboard._paths import BACKEND, rpath

import early_warning as ew
from analysis.analyse_early_warning import compute_seed_averaged_auc
from analysis.analyse_p1_placebo import compute_placebo_comparison
from analysis.analyse_human_eval_full import compute_agreement_and_certification


def _read_json(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def load_hypothesis_report(scenario_path):
    """H1-H5 report already written by experiment_analysis.run_analysis()."""
    return _read_json(os.path.join(scenario_path, "analysis", "hypothesis_report.json"))


def load_feature_table(scenario_path):
    """Per-trial believability/coordination table as a DataFrame, or None."""
    path = os.path.join(scenario_path, "analysis", "feature_table.csv")
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


def load_matrix_results(scenario_path):
    """Raw per-condition/per-trial matrix_results.json, or None."""
    return _read_json(os.path.join(scenario_path, "matrix_results.json"))


def list_trial_dirs(condition_path):
    """Sorted absolute paths to trial_* directories under a condition."""
    if not os.path.isdir(condition_path):
        return []
    names = [n for n in os.listdir(condition_path) if n.startswith("trial_")]
    names.sort(key=lambda n: int(n.split("_")[-1]) if n.split("_")[-1].isdigit() else n)
    return [os.path.join(condition_path, n) for n in names]


def load_trial_artifacts(trial_path):
    """
    Everything needed to inspect one trial: manifest, summaries, and the
    micro-level event trace. Missing files come back as None per key rather
    than raising, since not every trial directory has every artifact
    (e.g. panel-seed runs have no analysis/ sibling).
    """
    return {
        "run_manifest": _read_json(os.path.join(trial_path, "run_manifest.json")),
        "micro_summary": _read_json(os.path.join(trial_path, "micro_summary.json")),
        "macro_summary": _read_json(os.path.join(trial_path, "macro_summary.json")),
        "micro_log": _read_json(os.path.join(trial_path, "micro_log.json")),
        "macro_log": _read_json(os.path.join(trial_path, "macro_log.json")),
    }


def load_failure_taxonomy(run_dir, scenario):
    """
    Deterministic 7-way failure typing over already-failed trials
    (early_warning.build_failure_taxonomy). Cheap — no LLM calls, no
    re-simulation; just reads macro_log.json/micro_log.json per failed trial.
    """
    try:
        return ew.build_failure_taxonomy(run_dir, scenario=scenario)
    except Exception as exc:
        return {"status": "error", "detail": str(exc)}


def load_early_warning(run_dir, scenario="commons_dilemma", **kwargs):
    """
    Seed-averaged early-warning AUCs (macro-only / micro-only / combined)
    via analysis.analyse_early_warning.compute_seed_averaged_auc — the exact
    canonical numbers the paper reports, not a re-derivation.

    Defaults here are tuned for interactive latency (fewer seeds/trees, only
    K=20, no pooled/taxonomy re-scan since the dashboard renders those
    separately) rather than the CLI's more exhaustive defaults; pass
    n_seeds/trees explicitly for a slower, more precise re-check.
    """
    kwargs.setdefault("k_values", (20,))
    kwargs.setdefault("n_seeds", 15)
    kwargs.setdefault("trees", 150)
    kwargs.setdefault("include_pooled", False)
    kwargs.setdefault("include_failure_taxonomy", False)
    try:
        return compute_seed_averaged_auc(results_dir=run_dir, scenario=scenario, **kwargs)
    except Exception as exc:
        return {"status": "error", "detail": str(exc)}


def load_pilot_agreement(ratings_csv=None, blind_key=None):
    """
    Canonical human-vs-automated agreement, reliability, and gap-case
    certification for the existing 15-packet/3-rater pilot, via
    analysis.analyse_human_eval_full.compute_agreement_and_certification —
    the script whose Krippendorff alpha and Spearman rho numbers match the
    paper exactly (it uses the `krippendorff` package and an explicit
    condition->dir map; see that module's docstring for why an earlier,
    simpler recomputation gave a spurious rho). Returns None if the ratings
    file doesn't exist or has no submitted rows.
    """
    csv_path = ratings_csv or rpath("pilot_packets", "human_eval_ratings.csv")
    key_path = blind_key or rpath("pilot_packets", "pilot_blind_key.json")
    try:
        return compute_agreement_and_certification(csv_path, key_path)
    except Exception as exc:
        return {"status": "error", "detail": str(exc)}


def load_placebo_comparison(p1_dir=None):
    """
    Injection-vs-placebo comparison via
    analysis.analyse_p1_placebo.compute_placebo_comparison. Returns None if
    the P1 directory isn't present (only run for the commons dilemma).
    """
    base = p1_dir or rpath("experiment_results_cd_p1", "commons_dilemma")
    if not os.path.isdir(base):
        return None
    try:
        return compute_placebo_comparison(p1_dir=base)
    except Exception as exc:
        return {"status": "error", "detail": str(exc)}
