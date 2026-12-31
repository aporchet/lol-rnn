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


def load_sequences(data_cfg, games: pd.DataFrame, minutes: pd.DataFrame, events: pd.DataFrame,
                   processed_dir: Path = PROCESSED_DIR, use_cache: bool = True) -> dict:
    """Construit (ou relit en cache) les séquences d'une représentation.

    data_cfg : config Hydra `data` (name = minutes | tokens ; level, minute_tokens pour tokens).
    Renvoie {"seqs", "pad_value", "input_dim" ou "vocab_size", "pad_id"}.
    Le cache (data/processed/cache/) évite de reconstruire les séquences à chaque run d'un sweep.
    """
    import pickle

    from lol_rnn.data.datasets import Standardizer, minute_sequences
    from lol_rnn.data.tokens import Vocab, token_sequences

    processed_dir = Path(processed_dir)
    if not (processed_dir / "standardizer.json").exists():
        fit_artifacts(games, minutes, events, processed_dir)

    if data_cfg.name == "minutes":
        key = "minutes"
    else:
        key = f"tokens_{data_cfg.level}_{'min' if data_cfg.minute_tokens else 'nomin'}"
    cache = processed_dir / "cache" / f"{key}.pkl"

    if data_cfg.name == "minutes":
        info = {"input_dim": len(MINUTE_FEATURES), "pad_value": 0.0}
    else:
        vocab = Vocab.load(processed_dir / f"vocab_{data_cfg.level}.json")
        info = {"vocab_size": len(vocab), "pad_id": vocab.pad_id, "pad_value": vocab.pad_id}

    if use_cache and cache.exists():
        with cache.open("rb") as f:
            seqs = pickle.load(f)
    else:
        if data_cfg.name == "minutes":
            std = Standardizer.load(processed_dir / "standardizer.json")
            seqs = minute_sequences(std.transform(minutes), MINUTE_FEATURES)
        else:
            seqs = token_sequences(events, games, vocab, data_cfg.level, data_cfg.minute_tokens)
        cache.parent.mkdir(exist_ok=True)
        with cache.open("wb") as f:
            pickle.dump(seqs, f, protocol=pickle.HIGHEST_PROTOCOL)
    return {"seqs": seqs, **info}
