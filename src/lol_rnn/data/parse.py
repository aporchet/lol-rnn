"""
Parsing d'une partie brute (réponse match-v5 + timeline de l'API Riot).

Une partie brute donne trois choses :
- une ligne « partie » (métadonnées + label `blue_win`) ;
- une ligne par minute (représentation « série temporelle ») : écarts bleu − rouge ;
- une ligne par événement majeur (représentation « séquence de tokens »).

Conventions :
- BLUE = équipe 100, RED = équipe 200 ; les écarts sont toujours bleu − rouge.
- `team` d'un événement = l'équipe qui en PROFITE. Attention : dans l'API,
  BUILDING_KILL / TURRET_PLATE_DESTROYED portent l'équipe qui PERD le bâtiment.
- La dernière frame de la timeline (instantané à la fin de partie, nexus détruit)
  est retirée des minutes, et GAME_END des événements : ce serait une fuite du label.
"""

from __future__ import annotations

from collections import Counter

TEAM = {100: "BLUE", 200: "RED"}
OTHER = {100: 200, 200: 100}
ROLE = {"TOP": "TOP", "JUNGLE": "JGL", "MIDDLE": "MID", "BOTTOM": "ADC", "UTILITY": "SUP"}
LANE = {"TOP_LANE": "TOP", "MID_LANE": "MID", "BOT_LANE": "BOT"}
TOWER = {"OUTER_TURRET": "OUTER", "INNER_TURRET": "INNER", "BASE_TURRET": "BASE",
         "NEXUS_TURRET": "NEXUS"}
MONSTER = {"BARON_NASHOR": "BARON", "RIFTHERALD": "HERALD", "HORDE": "GRUBS",
           "ATAKHAN": "ATAKHAN"}

# Compteurs cumulés utilisés comme features par minute (écart bleu − rouge)
COUNT_FEATURES = ["kills", "towers", "inhibs", "plates", "dragons", "elders",
                  "barons", "heralds", "grubs", "wards_placed", "wards_killed"]
SNAPSHOT_FEATURES = ["gold", "xp", "cs", "level", "dmg_champs"]
MINUTE_FEATURES = ([f"{f}_diff" for f in SNAPSHOT_FEATURES]
                   + [f"{f}_diff" for f in COUNT_FEATURES] + ["gold_total"])

KIND_TO_COUNT = {"KILL": "kills", "TOWER": "towers", "INHIB": "inhibs", "PLATE": "plates",
                 "DRAGON": "dragons", "ELDER": "elders", "BARON": "barons",
                 "HERALD": "heralds", "GRUBS": "grubs"}


class InvalidGame(Exception):
    pass


def _parse_events(frames: list, team_of: dict, role_of: dict, unknown: Counter):
    """Renvoie (événements majeurs, événements « wards ») triés par temps."""
    major, wards = [], []
    last_dragon_team = None
    for frame in frames:
        for e in frame["events"]:
            etype, ts = e["type"], e["timestamp"] / 1000
            if etype == "CHAMPION_KILL":
                victim_team = team_of.get(e["victimId"])
                if victim_team:
                    major.append((ts, "KILL", OTHER[victim_team], role_of[e["victimId"]]))
            elif etype == "CHAMPION_SPECIAL_KILL":
                if e.get("killType") == "KILL_ACE" and e.get("killerId") in team_of:
                    major.append((ts, "ACE", team_of[e["killerId"]], ""))
            elif etype == "BUILDING_KILL":
                owner = e.get("teamId")
                if owner not in OTHER:
                    continue
                lane = LANE.get(e.get("laneType"), "")
                if e.get("buildingType") == "TOWER_BUILDING":
                    detail = f"{lane}_{TOWER.get(e.get('towerType'), 'UNK')}".strip("_")
                    major.append((ts, "TOWER", OTHER[owner], detail))
                elif e.get("buildingType") == "INHIBITOR_BUILDING":
                    major.append((ts, "INHIB", OTHER[owner], lane))
            elif etype == "TURRET_PLATE_DESTROYED":
                owner = e.get("teamId")
                if owner in OTHER:
                    major.append((ts, "PLATE", OTHER[owner], LANE.get(e.get("laneType"), "")))
            elif etype == "ELITE_MONSTER_KILL":
                team = e.get("killerTeamId")
                if team not in OTHER:
                    continue
                mtype, sub = e.get("monsterType"), e.get("monsterSubType") or ""
                if mtype == "DRAGON":
                    if sub == "ELDER_DRAGON":
                        major.append((ts, "ELDER", team, ""))
                    else:
                        major.append((ts, "DRAGON", team, sub.replace("_DRAGON", "")))
                        last_dragon_team = team
                else:
                    major.append((ts, MONSTER.get(mtype, mtype), team, ""))
            elif etype == "DRAGON_SOUL_GIVEN":
                team = e.get("teamId") if e.get("teamId") in OTHER else last_dragon_team
                if team:
                    major.append((ts, "SOUL", team, str(e.get("name", "")).upper()))
            elif etype == "WARD_PLACED":
                if e.get("creatorId") in team_of:
                    wards.append((ts, "wards_placed", team_of[e["creatorId"]]))
            elif etype == "WARD_KILL":
                if e.get("killerId") in team_of:
                    wards.append((ts, "wards_killed", team_of[e["killerId"]]))
            elif etype in ("GAME_END", "ITEM_PURCHASED", "ITEM_DESTROYED", "ITEM_SOLD",
                           "ITEM_UNDO", "SKILL_LEVEL_UP", "LEVEL_UP", "PAUSE_END",
                           "CHAMPION_TRANSFORM", "OBJECTIVE_BOUNTY_PRESTART",
                           "OBJECTIVE_BOUNTY_FINISH"):
                continue
            else:
                unknown[etype] += 1
    major.sort(key=lambda x: x[0])
    wards.sort(key=lambda x: x[0])
    return major, wards


def parse_game(raw: dict, unknown: Counter | None = None):
    """Transforme une partie brute en (partie, minutes, événements)."""
    unknown = unknown if unknown is not None else Counter()
    match, timeline, meta = raw["match"], raw["timeline"], raw.get("meta", {})
    info, tl = match["info"], timeline["info"]
    match_id = match["metadata"]["matchId"]

    participants = info["participants"]
    if len(participants) != 10:
        raise InvalidGame("pas_10_joueurs")
    team_of = {p["participantId"]: p["teamId"] for p in participants}
    role_of = {p["participantId"]: ROLE.get(p.get("teamPosition"), "UNK") for p in participants}
    winners = [t["teamId"] for t in info["teams"] if t.get("win")]
    if len(winners) != 1:
        raise InvalidGame("vainqueur_indetermine")
    frames = tl["frames"]
    if tl.get("frameInterval", 60000) != 60000 or len(frames) < 3:
        raise InvalidGame("timeline_invalide")

    duration = info["gameDuration"] if "gameEndTimestamp" in info else info["gameDuration"] / 1000
    major, wards = _parse_events(frames, team_of, role_of, unknown)

    # ---- partie
    champs = {100: [], 200: []}
    for p in sorted(participants, key=lambda p: p["participantId"]):
        champs[p["teamId"]].append(p.get("championName", ""))
    game = {
        "match_id": match_id,
        "patch": ".".join(info.get("gameVersion", "?").split(".")[:2]),
        "duration_s": float(duration),
        "blue_win": int(winners[0] == 100),
        "surrender": int(any(p.get("gameEndedInSurrender") for p in participants)),
        "any_afk": int(any(p.get("wasAfk") for p in participants)),
        "game_start_ms": info.get("gameStartTimestamp"),
        "seed_tier": meta.get("seed_tier"),
        "n_minutes": len(frames) - 1,
        "blue_champs": "|".join(champs[100]),
        "red_champs": "|".join(champs[200]),
    }

    # ---- minutes (on retire la dernière frame = instantané de fin de partie)
    counts = {100: Counter(), 200: Counter()}
    timed = sorted([(ts, KIND_TO_COUNT[k], t) for ts, k, t, _ in major if k in KIND_TO_COUNT]
                   + wards, key=lambda x: x[0])
    i = 0
    minutes = []
    for minute, frame in enumerate(frames[:-1]):
        ts = frame["timestamp"] / 1000
        while i < len(timed) and timed[i][0] <= ts:
            _, feat, team = timed[i]
            counts[team][feat] += 1
            i += 1
        snap = {100: Counter(), 200: Counter()}
        for pid_str, pf in frame["participantFrames"].items():
            team = team_of.get(int(pid_str))
            if team is None:
                continue
            s = snap[team]
            s["gold"] += pf.get("totalGold", 0)
            s["xp"] += pf.get("xp", 0)
            s["cs"] += pf.get("minionsKilled", 0) + pf.get("jungleMinionsKilled", 0)
            s["level"] += pf.get("level", 0)
            s["dmg_champs"] += pf.get("damageStats", {}).get("totalDamageDoneToChampions", 0)
        row = {"match_id": match_id, "minute": minute}
        for f in SNAPSHOT_FEATURES:
            row[f"{f}_diff"] = snap[100][f] - snap[200][f]
        for f in COUNT_FEATURES:
            row[f"{f}_diff"] = counts[100][f] - counts[200][f]
        row["gold_total"] = snap[100]["gold"] + snap[200]["gold"]
        minutes.append(row)

    # ---- événements majeurs
    events = [{"match_id": match_id, "t_s": ts, "kind": kind, "team": TEAM[team],
               "detail": detail} for ts, kind, team, detail in major]
    return game, minutes, events
