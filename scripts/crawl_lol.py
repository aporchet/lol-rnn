#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["requests>=2.31"]
# ///
"""
Crawler de parties League of Legends via l'API officielle Riot.

Cible par défaut : EUW, Ranked Solo/Duo, joueurs Émeraude–Diamant,
parties de plus de 10 minutes, 30 000 parties (match + timeline).

Utilisation :
    uv run crawl_lol.py --out /chemin/vers/dossier_donnees

La clé API est lue dans la variable d'environnement RIOT_API_KEY,
ou dans un fichier .env (RIOT_API_KEY=RGAPI-...) placé dans le dossier
courant ou à côté du script. Ne commite jamais ce .env.

Le script reprend automatiquement là où il s'est arrêté : relance
simplement la même commande (après Ctrl+C, une coupure réseau, ou
quand la clé de développement a expiré au bout de 24 h).

Structure produite dans --out :
    raw/EUW1_xxxxxxxx.json.gz   une partie = {"meta", "match", "timeline"}
    index.csv                   une ligne par partie gardée (léger, pratique)
    state/                      fichiers de reprise (joueurs, rejets, ladder)
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import random
import sys
import time
from collections import deque
from pathlib import Path

import requests

PLATFORM_HOST = "https://euw1.api.riotgames.com"   # league-v4 (classement)
REGIONAL_HOST = "https://europe.api.riotgames.com"  # match-v5 (parties)
QUEUE_NAME = "RANKED_SOLO_5x5"
QUEUE_ID = 420
DIVISIONS = ["I", "II", "III", "IV"]

# Limites d'une clé de développement : 20 req/s et 100 req/2 min,
# appliquées séparément pour chaque hôte. On garde une petite marge.
DEV_LIMITS = [(19, 1.0), (95, 120.0)]

INDEX_FIELDS = ["match_id", "game_version", "duration_s", "blue_win",
                "game_start_ms", "seed_tier", "seed_division"]


class KeyRejected(Exception):
    """Clé absente, invalide ou expirée (401/403)."""


# --------------------------------------------------------------------------
# Limitation du débit
# --------------------------------------------------------------------------
class RateLimiter:
    """Fenêtres glissantes : bloque tant qu'une des limites serait dépassée."""

    def __init__(self, limits: list[tuple[int, float]]):
        self.limits = limits
        self.max_window = max(s for _, s in limits)
        self.history: deque[float] = deque()

    def wait(self) -> None:
        while True:
            now = time.monotonic()
            while self.history and now - self.history[0] > self.max_window:
                self.history.popleft()
            delay = 0.0
            for n, window in self.limits:
                recent = [t for t in self.history if now - t < window]
                if len(recent) >= n:
                    delay = max(delay, window - (now - recent[-n]) + 0.05)
            if delay <= 0:
                self.history.append(now)
                return
            time.sleep(delay)


class RiotClient:
    def __init__(self, api_key: str, limits=DEV_LIMITS):
        self.session = requests.Session()
        self.session.headers["X-Riot-Token"] = api_key
        self.limiters = {PLATFORM_HOST: RateLimiter(limits),
                         REGIONAL_HOST: RateLimiter(limits)}
        self.n_requests = 0

    def get(self, host: str, path: str, params: dict | None = None):
        """Renvoie le JSON, ou None si la ressource n'existe pas (404)."""
        for attempt in range(6):
            self.limiters[host].wait()
            try:
                r = self.session.get(host + path, params=params, timeout=30)
            except requests.RequestException as e:
                wait = min(60, 2 ** attempt)
                print(f"  réseau : {e.__class__.__name__}, nouvel essai dans {wait}s")
                time.sleep(wait)
                continue
            self.n_requests += 1
            if r.status_code == 200:
                return r.json()
            if r.status_code == 404:
                return None
            if r.status_code in (401, 403):
                raise KeyRejected(f"{r.status_code} sur {path}")
            if r.status_code == 429:
                wait = int(r.headers.get("Retry-After", 10))
                print(f"  429 (limite atteinte), pause de {wait}s")
                time.sleep(wait)
                continue
            if r.status_code >= 500:
                wait = min(60, 2 ** attempt)
                print(f"  erreur serveur {r.status_code}, nouvel essai dans {wait}s")
                time.sleep(wait)
                continue
            r.raise_for_status()
        raise RuntimeError(f"Échec répété sur {path}")


# --------------------------------------------------------------------------
# État persistant (reprise)
# --------------------------------------------------------------------------
def _load_lines(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {line.split("\t")[0].strip() for line in path.read_text("utf-8").splitlines()
            if line.strip()}


def _append_line(path: Path, line: str) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


class State:
    def __init__(self, out: Path):
        self.out = out
        self.raw_dir = out / "raw"
        self.state_dir = out / "state"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.state_dir.mkdir(parents=True, exist_ok=True)

        # Fichiers temporaires laissés par un arrêt brutal
        for tmp in self.raw_dir.glob(".*.tmp"):
            tmp.unlink()

        self.done = {p.name[: -len(".json.gz")] for p in self.raw_dir.glob("*.json.gz")}
        self.rejected = _load_lines(self.state_dir / "rejected.tsv")
        self.players_done = _load_lines(self.state_dir / "players_done.txt")

        self.ladder_path = self.state_dir / "ladder.json"
        self.ladder = json.loads(self.ladder_path.read_text("utf-8")) if self.ladder_path.exists() else {}

        self.players_path = self.state_dir / "players.jsonl"
        self.players: list[dict] = []
        if self.players_path.exists():
            with self.players_path.open(encoding="utf-8") as f:
                self.players = [json.loads(l) for l in f if l.strip()]
        self.known_puuids = {p["puuid"] for p in self.players}

        self.index_path = out / "index.csv"
        if not self.index_path.exists():
            with self.index_path.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(INDEX_FIELDS)

    def reject(self, match_id: str, reason: str) -> None:
        self.rejected.add(match_id)
        _append_line(self.state_dir / "rejected.tsv", f"{match_id}\t{reason}")

    def player_done(self, puuid: str) -> None:
        self.players_done.add(puuid)
        _append_line(self.state_dir / "players_done.txt", puuid)

    def add_players(self, players: list[dict]) -> None:
        with self.players_path.open("a", encoding="utf-8") as f:
            for p in players:
                f.write(json.dumps(p) + "\n")
        self.players.extend(players)
        self.known_puuids.update(p["puuid"] for p in players)

    def save_ladder(self) -> None:
        self.ladder_path.write_text(json.dumps(self.ladder, indent=1), "utf-8")

    def save_game(self, match_id: str, meta: dict, match: dict, timeline: dict) -> int:
        final = self.raw_dir / f"{match_id}.json.gz"
        tmp = self.raw_dir / f".{match_id}.tmp"
        with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=6) as f:
            json.dump({"meta": meta, "match": match, "timeline": timeline}, f,
                      separators=(",", ":"))
        os.replace(tmp, final)  # écriture atomique : jamais de fichier à moitié écrit
        self.done.add(match_id)

        info = match["info"]
        blue_win = next((t["win"] for t in info["teams"] if t["teamId"] == 100), None)
        with self.index_path.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([match_id, info.get("gameVersion"), meta["duration_s"],
                                    int(bool(blue_win)), info.get("gameStartTimestamp"),
                                    meta["seed_tier"], meta["seed_division"]])
        return final.stat().st_size


# --------------------------------------------------------------------------
# Logique de collecte
# --------------------------------------------------------------------------
def fetch_ladder(client: RiotClient, state: State, tiers: list[str], pages: int) -> int:
    """Ajoute des joueurs depuis les pages suivantes du classement de chaque division."""
    new: list[dict] = []
    for tier in tiers:
        for div in DIVISIONS:
            key = f"{tier}_{div}"
            last = state.ladder.get(key, 0)
            if last < 0:  # division épuisée
                continue
            for page in range(last + 1, last + pages + 1):
                entries = client.get(PLATFORM_HOST,
                                     f"/lol/league/v4/entries/{QUEUE_NAME}/{tier}/{div}",
                                     {"page": page})
                if not entries:
                    state.ladder[key] = -1
                    break
                for e in entries:
                    puuid = e.get("puuid")
                    if puuid and puuid not in state.known_puuids:
                        state.known_puuids.add(puuid)
                        new.append({"puuid": puuid, "tier": tier, "division": div})
                state.ladder[key] = page
            state.save_ladder()
    random.shuffle(new)  # mélange les tiers/divisions
    state.add_players(new)
    print(f"Classement : +{len(new)} joueurs (total {len(state.players)})")
    return len(new)


def game_duration_s(info: dict) -> float:
    # Depuis le patch 11.20, gameDuration est en secondes si gameEndTimestamp existe.
    d = info.get("gameDuration", 0)
    return d if "gameEndTimestamp" in info else d / 1000


def reject_reason(match: dict | None, min_duration_s: float) -> str | None:
    if match is None:
        return "introuvable"
    info = match.get("info", {})
    if info.get("queueId") != QUEUE_ID:
        return "mauvaise_file"
    if game_duration_s(info) < min_duration_s:
        return "trop_courte"
    if any(p.get("gameEndedInEarlySurrender") for p in info.get("participants", [])):
        return "remake"
    return None


def fmt_duration(seconds: float) -> str:
    h, rem = divmod(int(seconds), 3600)
    return f"{h}h{rem // 60:02d}"


def run(args) -> None:
    out = Path(args.out).expanduser().resolve()
    state = State(out)
    client = RiotClient(args.api_key)
    min_duration_s = args.min_duration * 60
    start_time = int(time.time()) - args.days * 86400
    target = args.target

    print(f"Dossier de sortie : {out}")
    print(f"Déjà collectées : {len(state.done)} / {target} "
          f"(rejetées : {len(state.rejected)}, joueurs traités : {len(state.players_done)})")

    t0 = time.monotonic()
    n0 = len(state.done)
    bytes_written = 0
    n_written = 0

    while len(state.done) < target:
        pending = [p for p in state.players if p["puuid"] not in state.players_done]
        if not pending:
            if fetch_ladder(client, state, args.tiers, args.pages) == 0:
                print("Plus aucun joueur disponible dans le classement : arrêt.")
                break
            continue

        for player in pending:
            if len(state.done) >= target:
                break
            ids = client.get(REGIONAL_HOST,
                             f"/lol/match/v5/matches/by-puuid/{player['puuid']}/ids",
                             {"queue": QUEUE_ID, "type": "ranked", "startTime": start_time,
                              "start": 0, "count": args.ids_per_player}) or []
            for mid in ids:
                if len(state.done) >= target:
                    break
                if mid in state.done or mid in state.rejected:
                    continue
                if not mid.startswith("EUW1_"):
                    state.reject(mid, "autre_serveur")
                    continue

                match = client.get(REGIONAL_HOST, f"/lol/match/v5/matches/{mid}")
                reason = reject_reason(match, min_duration_s)
                if reason:
                    state.reject(mid, reason)
                    continue
                timeline = client.get(REGIONAL_HOST, f"/lol/match/v5/matches/{mid}/timeline")
                if timeline is None:
                    state.reject(mid, "timeline_absente")
                    continue

                duration = game_duration_s(match["info"])
                meta = {"seed_tier": player["tier"], "seed_division": player["division"],
                        "duration_s": round(duration), "collected_at": int(time.time())}
                bytes_written += state.save_game(mid, meta, match, timeline)
                n_written += 1

                n = len(state.done)
                elapsed = time.monotonic() - t0
                rate = (n - n0) / elapsed * 3600 if elapsed > 0 else 0
                eta = (target - n) / rate * 3600 if rate > 0 else 0
                avg_kb = bytes_written / n_written / 1024
                print(f"[{n}/{target}] {mid}  {duration / 60:4.1f} min  "
                      f"patch {match['info'].get('gameVersion', '?').rsplit('.', 2)[0]:>6}  "
                      f"| {rate:5.0f} parties/h  ETA {fmt_duration(eta)}  "
                      f"| ~{avg_kb:.0f} Ko/partie, ~{avg_kb * target / 1024 ** 2:.1f} Go au total")
            state.player_done(player["puuid"])

    print(f"\nTerminé : {len(state.done)} parties dans {out / 'raw'}")


# --------------------------------------------------------------------------
# Entrée
# --------------------------------------------------------------------------
def load_api_key() -> str | None:
    key = os.environ.get("RIOT_API_KEY")
    if key:
        return key.strip()
    for env_file in (Path.cwd() / ".env", Path(__file__).resolve().parent / ".env"):
        if env_file.exists():
            for line in env_file.read_text("utf-8").splitlines():
                if line.strip().startswith("RIOT_API_KEY="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None


def main() -> None:
    p = argparse.ArgumentParser(description="Crawler de parties LoL (API Riot, EUW).")
    p.add_argument("--out", required=True, help="Dossier où stocker les données")
    p.add_argument("--target", type=int, default=30_000, help="Nombre de parties voulu")
    p.add_argument("--min-duration", type=float, default=10, help="Durée minimale (minutes)")
    p.add_argument("--tiers", nargs="+", default=["EMERALD", "DIAMOND"],
                   help="Rangs des joueurs de départ")
    p.add_argument("--days", type=int, default=14,
                   help="Ne garder que les parties des N derniers jours (homogénéité du patch)")
    p.add_argument("--ids-per-player", type=int, default=20,
                   help="Parties récentes examinées par joueur (diversité des joueurs)")
    p.add_argument("--pages", type=int, default=2,
                   help="Pages de classement chargées par division à chaque recharge")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    random.seed(args.seed)
    args.tiers = [t.upper() for t in args.tiers]
    args.api_key = load_api_key()
    if not args.api_key:
        sys.exit("Aucune clé : définis RIOT_API_KEY ou crée un fichier .env (RIOT_API_KEY=RGAPI-...).")

    try:
        run(args)
    except KeyRejected as e:
        print(f"\nClé refusée ({e}). Elle a sans doute expiré (24 h pour une clé de dev).\n"
              "Régénère-la sur https://developer.riotgames.com, mets-la à jour dans .env "
              "et relance la même commande : la collecte reprendra où elle s'est arrêtée.")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nArrêt demandé. Relance la même commande pour reprendre.")


if __name__ == "__main__":
    main()
