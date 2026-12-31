"""Configuration MLflow commune (même base quel que soit le dossier courant)."""

from __future__ import annotations

import mlflow

from lol_rnn.paths import MLFLOW_DB


def setup_mlflow(experiment: str) -> None:
    # Chemin absolu : le notebook (lancé depuis notebooks/) et les scripts (lancés depuis
    # la racine) lisent et écrivent dans la même base.
    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB.as_posix()}")
    client = mlflow.MlflowClient()
    exp = client.get_experiment_by_name(experiment)
    if exp is not None and exp.lifecycle_stage == "deleted":
        client.restore_experiment(exp.experiment_id)  # sinon MLflow refuse de la réutiliser
    mlflow.set_experiment(experiment)


def flatten(d: dict, prefix: str = "") -> dict:
    """{'xgb': {'max_depth': 4}} -> {'xgb.max_depth': 4} (pour mlflow.log_params)."""
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, f"{key}."))
        else:
            out[key] = v
    return out
