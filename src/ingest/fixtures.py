"""Fetch World Cup fixtures from football-data.org (free tier).

API: https://www.football-data.org/documentation/quickstart
Competition code for FIFA World Cup is "WC".
"""
from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any

import requests

from ..features import store
from ..teams import canonical

BASE = "https://api.football-data.org/v4"
COMPETITION_CODE = "WC"


def _headers() -> dict[str, str]:
    key = os.environ.get("FOOTBALL_DATA_API_KEY", "")
    return {"X-Auth-Token": key}


def fetch_matches(stage: str | None = None) -> list[dict[str, Any]]:
    """Fetch raw match list from API. Returns API payload's 'matches' array."""
    params: dict[str, str] = {}
    if stage:
        params["stage"] = stage
    r = requests.get(
        f"{BASE}/competitions/{COMPETITION_CODE}/matches",
        headers=_headers(),
        params=params,
        timeout=15,
    )
    r.raise_for_status()
    return r.json().get("matches", [])


def normalise(raw: dict[str, Any]) -> dict[str, Any]:
    """Convert one football-data.org match payload into our store schema."""
    home = raw["homeTeam"]["name"] or raw["homeTeam"].get("shortName") or "TBD"
    away = raw["awayTeam"]["name"] or raw["awayTeam"].get("shortName") or "TBD"
    kickoff = raw["utcDate"]  # already ISO 8601 UTC
    fx_id = f"{_short(home)}-{_short(away)}-{kickoff[:10]}"
    status_map = {"SCHEDULED": "scheduled", "TIMED": "scheduled",
                  "IN_PLAY": "in_play", "PAUSED": "in_play",
                  "FINISHED": "finished", "AWARDED": "finished"}
    score_home, score_away = final_score(raw)
    return {
        "id": fx_id,
        "home_team": home,
        "away_team": away,
        "kickoff_utc": kickoff,
        "venue": raw.get("venue"),
        "stage": raw.get("stage", "").lower() or None,
        "status": status_map.get(raw.get("status", ""), "scheduled"),
        "score_home": score_home,
        "score_away": score_away,
        "raw": raw,
    }


def final_score(raw: dict[str, Any]) -> tuple[int, int] | tuple[None, None]:
    """Score of a finished match with extra time but without the shootout.

    football-data.org adds shootout goals to `fullTime`, so knockout matches
    that went past 90 minutes are summed from their parts instead.
    """
    if raw.get("status") not in ("FINISHED", "AWARDED"):
        return None, None
    score = raw["score"]
    if score.get("duration", "REGULAR") == "REGULAR":
        return score["fullTime"]["home"], score["fullTime"]["away"]
    regular, extra = score.get("regularTime") or {}, score.get("extraTime") or {}
    parts = [regular.get("home"), extra.get("home"), regular.get("away"), extra.get("away")]
    if None in parts:
        return None, None  # keep the match, but do not guess its score
    return parts[0] + parts[1], parts[2] + parts[3]


def _short(team: str) -> str:
    """3-letter team code for use in fixture IDs. Falls back to first 3 chars.

    Fixtures and odds come from different APIs and are matched by this ID, so
    every spelling of a team has to give the same code.
    """
    team = canonical(team)
    overrides = {
        "Argentina": "ARG", "Brazil": "BRA", "France": "FRA", "Spain": "ESP",
        "Portugal": "POR", "Germany": "GER", "England": "ENG",
        "Netherlands": "NED", "Italy": "ITA", "Belgium": "BEL",
        "Uruguay": "URU", "Croatia": "CRO", "Colombia": "COL",
        "Switzerland": "SUI", "Mexico": "MEX", "Morocco": "MAR",
        "Denmark": "DEN", "USA": "USA", "Senegal": "SEN", "Japan": "JPN",
        "Iran": "IRN", "Ecuador": "ECU", "Australia": "AUS",
        "South Korea": "KOR", "Wales": "WAL", "Serbia": "SRB",
        "Egypt": "EGY", "Algeria": "ALG", "Poland": "POL", "Canada": "CAN",
        "Tunisia": "TUN", "Saudi Arabia": "KSA", "Chile": "CHI",
        "Ghana": "GHA", "Costa Rica": "CRC", "Norway": "NOR",
        "Sweden": "SWE", "Turkiye": "TUR", "Czech Republic": "CZE",
        "South Africa": "RSA", "Paraguay": "PAR", "Ireland": "IRL",
        "Honduras": "HON", "Jamaica": "JAM", "New Zealand": "NZL",
        "Panama": "PAN", "Cape Verde": "CPV", "Uzbekistan": "UZB",
        "Austria": "AUT", "Bosnia and Herzegovina": "BIH", "Curacao": "CUW",
        "DR Congo": "COD", "Haiti": "HAI", "Iraq": "IRQ", "Ivory Coast": "CIV",
        "Jordan": "JOR", "Qatar": "QAT", "Scotland": "SCO",
    }
    return overrides.get(team, team[:3].upper())


def sync(conn) -> int:
    """Pull all WC fixtures and upsert into store. Returns count."""
    matches = fetch_matches()
    count = 0
    for raw in matches:
        try:
            fx = normalise(raw)
            store.upsert_fixture(conn, fx)
            count += 1
        except KeyError:
            continue
    return count
