"""Central paths for the project.

All paths are derived from the repository root so the project can be moved
intact. Override with environment variables when datasets live elsewhere
(e.g. on another disk).
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = Path(os.environ.get("AIDET_DATA", PROJECT_ROOT / "data"))
MODELS_DIR = Path(os.environ.get("AIDET_MODELS", PROJECT_ROOT / "models"))
CONFIGS_DIR = Path(os.environ.get("AIDET_CONFIGS", PROJECT_ROOT / "configs"))
RESULTS_DIR = Path(os.environ.get("AIDET_RESULTS", PROJECT_ROOT / "results"))

DATASETS_DIR = DATA_DIR / "datasets"
PROCESSED_DIR = DATASETS_DIR / "processed"
COMBINED_DIR = PROCESSED_DIR / "combined"

DEFAULT_DATASET_YAML = COMBINED_DIR / "dataset.yaml"
DEFAULT_MODEL_YAML = CONFIGS_DIR / "model.yaml"
DEFAULT_PIPELINE_YAML = CONFIGS_DIR / "pipeline.yaml"

RESULTS_HISTORICAL_DIR = RESULTS_DIR / "historical"


def ensure_dirs() -> None:
    """Create runtime directories if they do not exist yet."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_HISTORICAL_DIR.mkdir(parents=True, exist_ok=True)
