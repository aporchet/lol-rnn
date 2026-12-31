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


def paired_bootstrap_auc_diff(
    preds_a: pd.DataFrame,
    preds_b: pd.DataFrame,
    n_boot: int = 1000,
    seed: int = 0,
    level: float = 0.95,
) -> pd.DataFrame:
    """Écart d'AUC (modèle a − modèle b) à chaque horizon, avec intervalle de confiance
    par bootstrap APPARIÉ : à chaque tirage, les mêmes parties de test sont rééchantillonnées
    pour les deux modèles.

    preds_a, preds_b : colonnes match_id, horizon, p_blue, y (format de results/preds/).
    Renvoie une ligne par horizon : diff, low, high, n, et p_le_0 = part des tirages où
    l'écart est <= 0 (indicatif : proche de 0 => avantage de a robuste).
    """
    rng = np.random.default_rng(seed)
    merged = preds_a.merge(
        preds_b[["match_id", "horizon", "p_blue"]],
        on=["match_id", "horizon"],
        suffixes=("_a", "_b"),
    )
    alpha = (1 - level) / 2
    rows = []
    for h, d in merged.groupby("horizon"):
        y = d["y"].to_numpy().astype(int)
        pa, pb = d["p_blue_a"].to_numpy(), d["p_blue_b"].to_numpy()
        n = len(y)
        diffs = []
        for _ in range(n_boot):
            idx = rng.integers(0, n, n)
            if (
                y[idx].min() == y[idx].max()
            ):  # tirage avec une seule classe : AUC non définie
                continue
            diffs.append(
                roc_auc_score(y[idx], pa[idx]) - roc_auc_score(y[idx], pb[idx])
            )
        diffs = np.asarray(diffs)
        rows.append(
            {
                "horizon": h,
                "diff": roc_auc_score(y, pa) - roc_auc_score(y, pb),
                "low": np.quantile(diffs, alpha),
                "high": np.quantile(diffs, 1 - alpha),
                "n": n,
                "p_le_0": float((diffs <= 0).mean()),
            }
        )
    return pd.DataFrame(rows)
