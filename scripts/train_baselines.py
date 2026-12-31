#!/usr/bin/env python3
"""
Entraîne la baseline XGBoost à chaque horizon et pour chaque jeu de features.

    uv run scripts/train_baselines.py

- choix du nombre d'arbres par early stopping sur la validation ;
- métriques val/test loggées dans MLflow (un run parent, un run enfant par modèle) ;
- résultats écrits dans results/ pour le notebook :
    baseline_xgb_metrics.csv     métriques par (modèle, horizon, split)
    baseline_xgb_preds.parquet   prédictions test (pour les comparaisons avec les RNN)
    baseline_xgb_importance.csv  importance (gain) des features
La règle « l'équipe en tête au gold gagne » est calculée au passage comme référence.
"""

from __future__ import annotations

import hydra
import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from lol_rnn.baselines import fit_xgb, gain_importance, tabular_features
from lol_rnn.data.prepare import load_tables
from lol_rnn.evaluation import binary_metrics, games_at_horizon
from lol_rnn.paths import RESULTS_DIR
from lol_rnn.tracking import flatten, setup_mlflow


@hydra.main(version_base="1.3", config_path="../configs", config_name="baseline_xgb")
def main(cfg: DictConfig) -> None:
    games, minutes, _ = load_tables(drop_afk=True)
    split = {s: games[games["split"] == s] for s in ("train", "val", "test")}
    RESULTS_DIR.mkdir(exist_ok=True)
    setup_mlflow(cfg.mlflow.experiment)
    xgb_params = OmegaConf.to_container(cfg.xgb, resolve=True)

    metrics, preds, importances = [], [], []
    with mlflow.start_run(run_name="xgb-baselines"):
        mlflow.log_params(flatten(OmegaConf.to_container(cfg, resolve=True)))
        for h in cfg.horizons:
            data_h = {s: games_at_horizon(g, h) for s, g in split.items()}

            # Référence : règle du gold (score = écart de gold, pas une probabilité)
            for s in ("val", "test"):
                X, y = tabular_features(minutes, data_h[s], h, "snapshot")
                score = X["gold_diff"].to_numpy()
                p = 1 / (1 + np.exp(-score / 1000))  # sigmoïde pour avoir une « proba » indicative
                metrics.append({"model": "gold_rule", "horizon": h, "split": s,
                                **binary_metrics(y, p)})

            for fs in cfg.feature_sets:
                X, y = {}, {}
                for s, g in data_h.items():
                    X[s], y[s] = tabular_features(minutes, g, h, fs, tuple(cfg.lags))
                with mlflow.start_run(run_name=f"xgb-{fs}-h{h}", nested=True):
                    mlflow.log_params({"feature_set": fs, "horizon": h, "n_features": X["train"].shape[1],
                                       "n_train": len(y["train"])})
                    model = fit_xgb(X["train"], y["train"], X["val"], y["val"], xgb_params, cfg.seed)
                    mlflow.log_metric("best_iteration", model.best_iteration)
                    for s in ("val", "test"):
                        p = model.predict_proba(X[s])[:, 1]
                        m = binary_metrics(y[s], p)
                        mlflow.log_metrics({f"{s}_{k}": v for k, v in m.items() if k != "n"})
                        metrics.append({"model": f"xgb_{fs}", "horizon": h, "split": s, **m})
                        if s == "test":
                            preds.append(pd.DataFrame({"match_id": X[s].index, "horizon": h,
                                                       "model": f"xgb_{fs}", "p_blue": p, "y": y[s]}))
                    imp = gain_importance(model)
                    importances.append(pd.DataFrame({"feature": imp.index, "gain": imp.values,
                                                     "model": f"xgb_{fs}", "horizon": h}))
                    mlflow.xgboost.log_model(model, name="model")
                test_auc = metrics[-1]["auc"]
                print(f"h={h:>2} min  {fs:<8}  arbres={model.best_iteration:>4}  AUC test={test_auc:.3f}")

        metrics_df = pd.DataFrame(metrics)
        metrics_df.to_csv(RESULTS_DIR / "baseline_xgb_metrics.csv", index=False)
        pd.concat(preds).to_parquet(RESULTS_DIR / "baseline_xgb_preds.parquet", index=False)
        pd.concat(importances).to_csv(RESULTS_DIR / "baseline_xgb_importance.csv", index=False)
        mlflow.log_artifacts(str(RESULTS_DIR), artifact_path="results")
    print(f"\nRésultats écrits dans {RESULTS_DIR}")


if __name__ == "__main__":
    main()
