"""Datasets PyTorch pour séquences de longueur variable (minutes ou tokens)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


class Standardizer:
    """Centrage-réduction des features par minute, appris sur le train uniquement."""

    def __init__(self, mean: dict, std: dict):
        self.mean, self.std = mean, std

    @classmethod
    def fit(cls, df: pd.DataFrame, features: list[str]) -> "Standardizer":
        return cls(df[features].mean().to_dict(),
                   df[features].std().replace(0, 1).to_dict())

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = list(self.mean)
        out = df.copy()
        out[cols] = (df[cols] - pd.Series(self.mean)) / pd.Series(self.std)
        return out

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps({"mean": self.mean, "std": self.std}, indent=1),
                              encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Standardizer":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(d["mean"], d["std"])


def minute_sequences(minutes: pd.DataFrame, features: list[str]) -> dict:
    """match_id -> (x [T, F] float32, t [T] float32 en minutes)."""
    minutes = minutes.sort_values(["match_id", "minute"])
    x_all = minutes[features].to_numpy(np.float32)
    t_all = minutes["minute"].to_numpy(np.float32)
    ids = minutes["match_id"].to_numpy()
    bounds = np.flatnonzero(ids[1:] != ids[:-1]) + 1
    starts = np.concatenate([[0], bounds])
    ends = np.concatenate([bounds, [len(ids)]])
    return {ids[s]: (x_all[s:e], t_all[s:e]) for s, e in zip(starts, ends)}


class GameSequenceDataset(Dataset):
    """Une partie = (séquence d'entrée, temps de chaque pas, label blue_win).

    horizon        : si donné (en minutes), on ne garde que les pas avec t <= horizon.
                     C'est ce qui permet de comparer les représentations à temps de jeu égal.
    random_horizon : (entraînement) à chaque tirage, la partie est coupée à une minute
                     aléatoire entre min_horizon et sa dernière minute. Un même modèle apprend
                     ainsi à prédire depuis n'importe quel moment de la partie.
    """

    def __init__(self, games: pd.DataFrame, seqs: dict, horizon: float | None = None,
                 random_horizon: bool = False, min_horizon: int = 3):
        self.match_ids = games["match_id"].tolist()
        self.labels = games["blue_win"].to_numpy(np.float32)
        self.last_minute = (games["n_minutes"] - 1).to_numpy()
        self.seqs = seqs
        self.horizon = horizon
        self.random_horizon = random_horizon
        self.min_horizon = min_horizon

    def __len__(self) -> int:
        return len(self.match_ids)

    def __getitem__(self, i: int) -> dict:
        x, t = self.seqs[self.match_ids[i]]
        h = self.horizon
        if self.random_horizon:
            hi = max(self.min_horizon, int(self.last_minute[i]))
            h = int(torch.randint(self.min_horizon, hi + 1, (1,)))
        if h is not None:
            keep = max(1, int(np.searchsorted(t, h, side="right")))
            x, t = x[:keep], t[:keep]
        return {"x": torch.from_numpy(np.ascontiguousarray(x)),
                "t": torch.from_numpy(np.ascontiguousarray(t)),
                "y": torch.tensor(self.labels[i])}


def collate_sequences(batch: list[dict], pad_value: float = 0.0) -> dict:
    """Padding à droite + longueurs + masque (True = vrai pas de temps)."""
    lengths = torch.tensor([len(b["x"]) for b in batch])
    x = pad_sequence([b["x"] for b in batch], batch_first=True, padding_value=pad_value)
    t = pad_sequence([b["t"] for b in batch], batch_first=True, padding_value=0.0)
    mask = torch.arange(x.shape[1])[None, :] < lengths[:, None]
    return {"x": x, "t": t, "lengths": lengths, "mask": mask,
            "y": torch.stack([b["y"] for b in batch])}
