"""Paths and settings. Data lives outside the project so OneDrive doesn't sync it."""

import os
from pathlib import Path

WORK_DIR = Path(os.environ.get("ML_WORK_DIR", Path.home() / "ml-work"))
RAW_DIR = WORK_DIR / "data" / "microlens"
CACHE_DIR = WORK_DIR / "cache" / "pinmatch"
RESULTS_DIR = Path(__file__).parent / "results"

SEED = 42
