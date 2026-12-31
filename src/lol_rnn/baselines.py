"""
Baseline tabulaire : XGBoost sur des features calculées à l'horizon h.

Deux jeux de features :
- snapshot : l'instantané à la minute h (les 17 écarts bleu − rouge) + la minute ;
- history  : snapshot + variations sur les dernières minutes (valeur(h) − valeur(h − lag)).
  C'est la version « tabulaire » de la trajectoire : si elle n'apporte rien par rapport
  au snapshot, la dynamique a peu de valeur ajoutée… du moins sous cette forme.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from lol_rnn.data.parse import MINUTE_FEATURES


def tabular_features(minutes: pd.DataFrame, games: pd.DataFrame, horizon: int,
                     feature_set: str = "snapshot", lags=(5, 10)) -> tuple[pd.DataFrame, np.ndarray]:
    """Renvoie (X, y) pour les parties de `games`, à la minute `horizon`."""
    m = minutes[minutes["match_id"].isin(games["match_id"])]
    snap = m[m["minute"] == horizon].set_index("match_id")[MINUTE_FEATURES]
    X = snap.copy()
    X["minute"] = horizon
    if feature_set == "history":
        for lag in lags:
            past = (m[m["minute"] == max(horizon - lag, 0)]
                    .set_index("match_id")[MINUTE_FEATURES].reindex(snap.index))
            X = X.join((snap - past).add_suffix(f"_d{lag}"))
    elif feature_set != "snapshot":
        raise ValueError(f"feature_set inconnu : {feature_set}")
    y = games.set_index("match_id").loc[X.index, "blue_win"].to_numpy()
    return X, y


def fit_xgb(X_train, y_train, X_val, y_val, params: dict, seed: int = 42) -> XGBClassifier:
    params = dict(params)
    model = XGBClassifier(objective="binary:logistic", eval_metric="logloss",
                          random_state=seed, **params)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    return model


def gain_importance(model: XGBClassifier) -> pd.Series:
    gain = pd.Series(model.get_booster().get_score(importance_type="gain"))
    return (gain / gain.sum()).sort_values(ascending=False)
