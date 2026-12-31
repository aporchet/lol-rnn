"""
Protocole d'évaluation commun à TOUS les modèles (baselines et RNN).

À l'horizon h (en minutes), on évalue sur les parties encore en cours à la minute h
(celles qui ont un instantané à la minute h), avec uniquement l'information
disponible jusqu'à h. Tous les modèles sont ainsi comparés sur les mêmes parties.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

HORIZONS = [5, 10, 15, 20, 25, 30, 35, 40]


def games_at_horizon(games: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Parties encore en cours à la minute `horizon`."""
    return games[games["n_minutes"] > horizon]


def binary_metrics(y_true, p_pred) -> dict:
    y_true = np.asarray(y_true)
    p = np.clip(np.asarray(p_pred, dtype=float), 1e-6, 1 - 1e-6)
    return {
        "auc": roc_auc_score(y_true, p),
        "accuracy": accuracy_score(y_true, p >= 0.5),
        "log_loss": log_loss(y_true, p, labels=[0, 1]),
        "brier": brier_score_loss(y_true, p),
        "n": len(y_true),
    }
