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
    return {
        "id": fx_id,
        "home_team": home,
        "away_team": away,
        "kickoff_utc": kickoff,
        "venue": raw.get("venue"),
        "stage": raw.get("stage", "").lower() or None,
        "status": status_map.get(raw.get("status", ""), "scheduled"),
        "raw": raw,
    }


def _short(team: str) -> str:
    """3-letter team code for use in fixture IDs. Falls back to first 3 chars."""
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
