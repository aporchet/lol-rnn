#!/usr/bin/env python3
"""
Étape one-shot : parties brutes (JSON.gz du crawler) -> tables Parquet.

    uv run scripts/build_dataset.py                       # chemins par défaut (data/)
    uv run scripts/build_dataset.py --raw D:/lol/raw --out data/processed --workers 8

Produit dans --out :
    games.parquet    une ligne par partie (label blue_win, durée, patch, split train/val/test)
    minutes.parquet  une ligne par (partie, minute) : écarts bleu − rouge
    events.parquet   une ligne par événement majeur (kills, tours, objectifs...)
    build_report.json  comptes, parties rejetées, types d'événements inconnus
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from lol_rnn.data.parse import InvalidGame, parse_game
from lol_rnn.paths import PROCESSED_DIR, RAW_DIR

SPLITS = {"train": 0.8, "val": 0.1, "test": 0.1}


def parse_chunk(paths: list[str]):
    games, minutes, events, rejected, unknown = [], [], [], Counter(), Counter()
    for path in paths:
        try:
            with gzip.open(path, "rt", encoding="utf-8") as f:
                raw = json.load(f)
            g, m, e = parse_game(raw, unknown)
        except InvalidGame as err:
            rejected[str(err)] += 1
            continue
        except (OSError, json.JSONDecodeError, KeyError):
            rejected["fichier_illisible"] += 1
            continue
        games.append(g)
        minutes.extend(m)
        events.extend(e)
    return games, minutes, events, rejected, unknown


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default=str(RAW_DIR))
    p.add_argument("--out", default=str(PROCESSED_DIR))
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    files = sorted(str(f) for f in Path(args.raw).glob("*.json.gz"))
    if not files:
        raise SystemExit(f"Aucun fichier .json.gz dans {args.raw}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(files)} parties à traiter avec {args.workers} processus…")

    t0 = time.time()
    chunks = [files[i:i + 500] for i in range(0, len(files), 500)]
    games, minutes, events = [], [], []
    rejected, unknown = Counter(), Counter()
    with ProcessPoolExecutor(args.workers) as pool:
        for k, (g, m, e, r, u) in enumerate(pool.map(parse_chunk, chunks), 1):
            games += g
            minutes += m
            events += e
            rejected.update(r)
            unknown.update(u)
            print(f"  {min(k * 500, len(files))}/{len(files)} ({time.time() - t0:.0f} s)")

    games_df = pd.DataFrame(games).sort_values("match_id").reset_index(drop=True)
    # Split aléatoire par partie, reproductible
    rng = np.random.default_rng(args.seed)
    u = rng.random(len(games_df))
    games_df["split"] = np.select([u < SPLITS["train"], u < SPLITS["train"] + SPLITS["val"]],
                                  ["train", "val"], "test")

    minutes_df = pd.DataFrame(minutes)
    events_df = pd.DataFrame(events)
    for col in ("kind", "team", "detail"):
        events_df[col] = events_df[col].astype("category")
    for col in minutes_df.columns.drop(["match_id", "minute"]):
        minutes_df[col] = minutes_df[col].astype("float32")
    events_df["t_s"] = events_df["t_s"].astype("float32")

    games_df.to_parquet(out / "games.parquet", index=False)
    minutes_df.to_parquet(out / "minutes.parquet", index=False)
    events_df.to_parquet(out / "events.parquet", index=False)

    report = {"n_files": len(files), "n_games": len(games_df), "n_minutes": len(minutes_df),
              "n_events": len(events_df), "rejected": dict(rejected),
              "unknown_event_types": dict(unknown),
              "split_counts": games_df["split"].value_counts().to_dict(),
              "build_seconds": round(time.time() - t0, 1)}
    (out / "build_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
