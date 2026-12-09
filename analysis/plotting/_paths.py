"""Portable defaults for inherited plotting scripts.

Override these paths with environment variables when using a historical result
archive. Full raw result trees are not bundled in the supplementary snapshot.
"""
import os
from pathlib import Path

PROJECT_ROOT = Path(os.environ.get("QADV_ROOT", str(Path(__file__).resolve().parents[2])))
PRODUCTION_ROOT = PROJECT_ROOT
RESULTS_ROOT = Path(os.environ.get("QADV_RESULTS_ROOT", str(PROJECT_ROOT / "results" / "first_post_hit")))
LANDSCAPE_STATS = Path(os.environ.get("QADV_LANDSCAPE_STATS", str(PROJECT_ROOT / "landscape_stats" / "per_image")))
DATA_ROOT = Path(os.environ.get("QADV_ANALYSIS_DATA", str(PROJECT_ROOT / "analysis" / "data")))
PLOT_OUT = Path(os.environ.get("QADV_PLOT_OUT", str(PROJECT_ROOT / "analysis" / "generated")))
RESULTS_NOISELESS = Path(os.environ.get("QADV_RESULTS_NOISELESS", str(PROJECT_ROOT / "results" / "noiseless")))
RESULTS_NOISY = Path(os.environ.get("QADV_RESULTS_NOISY", str(PROJECT_ROOT / "results" / "noisy")))
RESULTS_AMORTIZATION = Path(os.environ.get("QADV_RESULTS_AMORTIZATION", str(PROJECT_ROOT / "results" / "amortization")))
