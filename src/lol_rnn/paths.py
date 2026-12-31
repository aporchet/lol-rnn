"""Chemins du projet (surchargeables par la variable d'environnement LOL_DATA_DIR)."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("LOL_DATA_DIR", PROJECT_ROOT / "data")).expanduser()
RAW_DIR = DATA_DIR / "crawl" / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
MLFLOW_DB = PROJECT_ROOT / "mlflow.db"
