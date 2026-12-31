"""
Représentation « séquence de tokens » : chaque événement majeur devient un mot.

Deux granularités :
- coarse : TYPE_ÉQUIPE            ex. KILL_BLUE, DRAGON_RED, TOWER_BLUE
- fine   : TYPE_ÉQUIPE_DÉTAIL     ex. KILL_BLUE_ADC (le bleu tue l'ADC adverse),
                                      TOWER_RED_MID_INNER, DRAGON_BLUE_FIRE
L'équipe est toujours celle qui profite de l'événement.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

PAD, UNK, BOS, MIN = "<pad>", "<unk>", "<bos>", "<min>"
SPECIALS = [PAD, UNK, BOS, MIN]


def make_tokens(events: pd.DataFrame, level: str = "fine") -> pd.Series:
    base = events["kind"].astype(str) + "_" + events["team"].astype(str)
    if level == "coarse":
        return base
    if level != "fine":
        raise ValueError("level doit valoir 'coarse' ou 'fine'")
    detail = events["detail"].astype(str)
    return base.where(detail == "", base + "_" + detail)


class Vocab:
    def __init__(self, itos: list[str]):
        self.itos = list(itos)
        self.stoi = {s: i for i, s in enumerate(self.itos)}

    @classmethod
    def build(cls, tokens, min_freq: int = 20) -> "Vocab":
        counts = Counter(tokens)
        kept = sorted(t for t, c in counts.items() if c >= min_freq)
        return cls(SPECIALS + kept)

    def __len__(self) -> int:
        return len(self.itos)

    @property
    def pad_id(self) -> int:
        return self.stoi[PAD]

    def encode(self, tokens) -> np.ndarray:
        unk = self.stoi[UNK]
        return np.array([self.stoi.get(t, unk) for t in tokens], dtype=np.int64)

    def decode(self, ids) -> list[str]:
        return [self.itos[i] for i in ids]

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.itos, indent=0), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Vocab":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))


def token_sequences(events: pd.DataFrame, games: pd.DataFrame, vocab: Vocab,
                    level: str = "fine", minute_tokens: bool = False) -> dict:
    """match_id -> (ids [L] int64, t [L] float32 en minutes).

    Chaque séquence commence par <bos> à t = 0 (jamais vide, même à un horizon de 1 min).
    Avec minute_tokens=True, un token <min> est inséré à chaque minute écoulée :
    le modèle « entend » le temps passer même quand il ne se passe rien.
    """
    ev = events[events["match_id"].isin(games["match_id"])].copy()
    ev["token"] = make_tokens(ev, level)
    ev["t_min"] = ev["t_s"] / 60
    duration_min = games.set_index("match_id")["duration_s"] / 60
    bos, mn = vocab.stoi[BOS], vocab.stoi[MIN]

    seqs = {}
    for match_id, g in ev.groupby("match_id", sort=False, observed=True):
        ids = vocab.encode(g["token"].tolist())
        t = g["t_min"].to_numpy(np.float32)
        if minute_tokens:
            m = np.arange(1, int(duration_min[match_id]) + 1, dtype=np.float32)
            ids = np.concatenate([ids, np.full(len(m), mn, dtype=np.int64)])
            t = np.concatenate([t, m])
            order = np.argsort(t, kind="stable")
            ids, t = ids[order], t[order]
        seqs[match_id] = (np.concatenate([[bos], ids]).astype(np.int64),
                          np.concatenate([[0.0], t]).astype(np.float32))
    for match_id in games["match_id"]:  # parties sans aucun événement majeur (rare)
        seqs.setdefault(match_id, (np.array([bos]), np.zeros(1, np.float32)))
    return seqs
