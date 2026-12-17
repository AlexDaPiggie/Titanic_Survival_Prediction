"""Project paths and shared constants."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
REPORTS = ROOT / "reports"
PARAMS_DIR = REPORTS / "params"
SUBMISSIONS = ROOT / "submissions"

SEED = 2026
TARGET = "Survived"
ID = "PassengerId"
