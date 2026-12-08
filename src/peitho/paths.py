"""
PEITHO — Project paths
======================
Single place that defines where Peitho stores its results.

    results/
    └── classification/
        ├── raw/                 ← raw JSON outputs (batch runners and ablation)
        └── diagnostics_*/       ← reports generated from the raw outputs

Paths are computed from the location of this file, so scripts work no matter
which folder they are run from. Folders are created the first time a path is
requested.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results"
CLASSIFICATION_DIR = RESULTS_DIR / "classification"
RAW_DIR = CLASSIFICATION_DIR / "raw"


def raw_path(filename: str) -> str:
    """Return the path of a raw classification output, creating raw/ if needed."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    return str(RAW_DIR / filename)


def classification_path(name: str) -> str:
    """Return a path inside results/classification/, creating it if needed."""
    CLASSIFICATION_DIR.mkdir(parents=True, exist_ok=True)
    return str(CLASSIFICATION_DIR / name)
