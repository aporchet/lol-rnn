"""
Chargement des tables et préparation commune au notebook et aux scripts d'entraînement.

Les choix de préparation (filtrage, normalisation, vocabulaire) sont faits ici une
seule fois : le notebook les présente, train.py les réutilise à l'identique.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from lol_rnn.data.parse import MINUTE_FEATURES
from lol_rnn.data.tokens import Vocab, make_tokens
from lol_rnn.paths import PROCESSED_DIR


def load_tables(processed_dir: Path = PROCESSED_DIR, drop_afk: bool = True):
    """Renvoie (games, minutes, events), filtrés de façon cohérente."""
    processed_dir = Path(processed_dir)
    games = pd.read_parquet(processed_dir / "games.parquet")
    minutes = pd.read_parquet(processed_dir / "minutes.parquet")
    events = pd.read_parquet(processed_dir / "events.parquet")
    if drop_afk:
        games = games[games["any_afk"] == 0]
    keep = set(games["match_id"])
    minutes = minutes[minutes["match_id"].isin(keep)].reset_index(drop=True)
    events = events[events["match_id"].isin(keep)].reset_index(drop=True)
    return games.reset_index(drop=True), minutes, events


def fit_artifacts(games: pd.DataFrame, minutes: pd.DataFrame, events: pd.DataFrame,
                  out_dir: Path = PROCESSED_DIR, min_freq: int = 20) -> dict:
    """Apprend sur le TRAIN la normalisation et les vocabulaires, et les sauvegarde."""
    from lol_rnn.data.datasets import Standardizer  # import local : torch pas requis ailleurs

    out_dir = Path(out_dir)
    train_ids = set(games.loc[games["split"] == "train", "match_id"])
    std = Standardizer.fit(minutes[minutes["match_id"].isin(train_ids)], MINUTE_FEATURES)
    std.save(out_dir / "standardizer.json")
    train_events = events[events["match_id"].isin(train_ids)]
    vocabs = {}
    for level in ("coarse", "fine"):
        vocabs[level] = Vocab.build(make_tokens(train_events, level), min_freq=min_freq)
        vocabs[level].save(out_dir / f"vocab_{level}.json")
    return {"standardizer": std, **{f"vocab_{k}": v for k, v in vocabs.items()}}
