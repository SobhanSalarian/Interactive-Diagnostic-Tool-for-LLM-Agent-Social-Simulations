"""Shared path resolution for the dashboard package.

Mirrors ``analysis/_paths.py`` — the dashboard lives in
``backend_server/dashboard/`` but reads experiment result folders that live
one level up in ``backend_server/``. Duplicated rather than imported across
sibling script folders (``analysis/`` has no ``__init__.py``) to keep this
package import-safe regardless of how Streamlit launches the entry script.
"""
import os
import sys

# backend_server/  (parent of this dashboard/ folder)
BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Make backend_server importable (measurement/, early_warning, persona/, ...).
if BACKEND not in sys.path:
    sys.path.insert(0, BACKEND)

# analysis/*.py use bare `from _paths import ...` (they're designed to be run
# as standalone scripts, where Python puts their own directory on sys.path
# automatically). Add it explicitly here so the dashboard can import them as
# analysis.analyse_x instead of duplicating their statistics.
_ANALYSIS_DIR = os.path.join(BACKEND, "analysis")
if _ANALYSIS_DIR not in sys.path:
    sys.path.insert(0, _ANALYSIS_DIR)


def rpath(*parts):
    """Absolute path to a file/dir under backend_server/."""
    return os.path.join(BACKEND, *parts)
