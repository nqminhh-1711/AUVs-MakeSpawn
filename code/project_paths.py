"""Stable project locations, independent of the working directory."""
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_DIR = PROJECT_DIR.parent
RESULT_DIR = WORKSPACE_DIR / "result"
DATASET_DIR = WORKSPACE_DIR / "dataset"
