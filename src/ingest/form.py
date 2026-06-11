"""
Fetch team form from football-data.org:
- WC 2026 results so far (group stage)
- Returns last N match results per team as list of {date, opp, scored, conceded, result}
"""
from __future__ import annotations

import os
from typing import Any

import requests

BASE_URL = "https://api.football-data.org/v4"
WC_CODE  = "WC"   # football-data.org competition code for FIFA World Cup


def _headers() -> dict:
    key = os.environ.get("FOOTBALL_DATA_API_KEY", "")
    return {"X-Auth-Token": key}


def fetch_wc_results(team_name: str, max_matches: int = 5) -> list[dict[str, Any]]:
    """
    Return most recent WC 2026 results for this team.
    Falls back gracefully if API fails.
    """
    try:
        # Get all WC matches played so far
        r = requests.get(
            f"{BASE_URL}/competitions/{WC_CODE}/matches",
            headers=_headers(),
            params={"status": "FINISHED"},
            timeout=8,
        )
        r.raise_for_status()
        matches = r.json().get("matches", [])
    except Exception:
        return []

    team_lower = team_name.lower()
    results = []
    for m in matches:
        ht = m["homeTeam"]["name"] or ""
        at = m["awayTeam"]["name"] or ""
        home_match = team_lower in ht.lower()
        away_match = team_lower in at.lower()
        if not (home_match or away_match):
            continue

        hs = m["score"]["fullTime"].get("home")
        as_ = m["score"]["fullTime"].get("away")
        if hs is None or as_ is None:
            continue

        if home_match:
            scored, conceded, opponent = hs, as_, at
            won = hs > as_
            drew = hs == as_
        else:
            scored, conceded, opponent = as_, hs, ht
            won = as_ > hs
            drew = as_ == hs

        result = "W" if won else ("D" if drew else "L")
        results.append({
            "date":      m["utcDate"][:10],
            "opponent":  opponent,
            "scored":    scored,
            "conceded":  conceded,
            "result":    result,
            "score_str": f"{scored}–{conceded}",
        })

    results.sort(key=lambda x: x["date"], reverse=True)
    return results[:max_matches]


def fetch_team_wc_stats(team_name: str) -> dict[str, Any]:
    """Aggregate WC group-stage stats: played, W/D/L, GF, GA, form string."""
    matches = fetch_wc_results(team_name, max_matches=10)
    if not matches:
        return {"played": 0, "form": "No WC results yet", "matches": []}

    w = sum(1 for m in matches if m["result"] == "W")
    d = sum(1 for m in matches if m["result"] == "D")
    l = sum(1 for m in matches if m["result"] == "L")
    gf = sum(m["scored"] for m in matches)
    ga = sum(m["conceded"] for m in matches)
    form_str = " ".join(m["result"] for m in reversed(matches))  # oldest→newest

    return {
        "played":  len(matches),
        "wins":    w,
        "draws":   d,
        "losses":  l,
        "gf":      gf,
        "ga":      ga,
        "form":    form_str,
        "matches": matches,
    }
