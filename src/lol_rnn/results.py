"""Lecture des runs MLflow pour le notebook (aucun entraînement ici)."""

from __future__ import annotations

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient

from lol_rnn.evaluation import HORIZONS
from lol_rnn.paths import MLFLOW_DB

PARAMS = {"params.data.name": "data", "params.data.level": "level",
          "params.data.minute_tokens": "minute_tokens", "params.model.cell": "cell",
          "params.model.hidden_size": "hidden_size", "params.model.num_layers": "num_layers",
          "params.model.pooling": "pooling", "params.n_params": "n_params",
          "params.task": "task"}


def representation_label(row) -> str:
    if row["data"] == "minutes":
        return "minutes"
    return f"tokens {row['level']}" + (" + <min>" if str(row["minute_tokens"]) == "True" else "")


def load_runs(experiment: str = "many_to_one") -> pd.DataFrame:
    """Un run terminé par ligne : paramètres utiles + toutes les métriques finales."""
    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB.as_posix()}")
    runs = mlflow.search_runs(experiment_names=[experiment], filter_string="attributes.status = 'FINISHED'")
    if runs.empty:
        raise RuntimeError(f"Aucun run terminé dans l'expérience « {experiment} ».")
    runs = runs[runs["metrics.test_auc_mean"].notna()]
    out = runs[["run_id", "tags.mlflow.runName"] + [c for c in PARAMS if c in runs]].rename(
        columns={"tags.mlflow.runName": "run_name", **PARAMS})
    for c in ("hidden_size", "num_layers", "n_params"):
        out[c] = pd.to_numeric(out[c])
    metrics = runs.filter(like="metrics.").rename(columns=lambda c: c.removeprefix("metrics."))
    out = pd.concat([out, metrics], axis=1)
    out["representation"] = out.apply(representation_label, axis=1)
    return out.reset_index(drop=True)


def by_horizon(runs: pd.DataFrame, split: str = "test", metric: str = "auc") -> pd.DataFrame:
    """Format long : une ligne par (run, horizon)."""
    cols = {f"{split}_{metric}_h{h}": h for h in HORIZONS if f"{split}_{metric}_h{h}" in runs}
    long = runs.melt(id_vars=[c for c in runs.columns if c not in cols], value_vars=list(cols),
                     var_name="col", value_name=metric)
    long["horizon"] = long["col"].map(cols)
    return long.drop(columns="col")


def metric_history(run_id: str, key: str = "val_auc_mean") -> pd.DataFrame:
    client = MlflowClient(tracking_uri=f"sqlite:///{MLFLOW_DB.as_posix()}")
    hist = client.get_metric_history(run_id, key)
    return pd.DataFrame({"epoch": [m.step for m in hist], key: [m.value for m in hist]})
