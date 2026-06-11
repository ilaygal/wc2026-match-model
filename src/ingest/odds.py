"""Fetch World Cup match odds from the-odds-api.com (free tier: 500 req/mo).

Sport key: "soccer_fifa_world_cup".
Markets requested: h2h (1X2), totals (over/under), btts (both teams to score).

The free tier doesn't include all markets at all bookmakers. We average across
whichever bookmakers respond — Pinnacle if available, else aggregate.
"""
from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any

import requests

from ..features import store
from ..ingest.fixtures import _short

BASE = "https://api.the-odds-api.com/v4"
SPORT_KEY = "soccer_fifa_world_cup"
REGIONS = "eu,uk"
MARKETS = "h2h,totals"


def fetch_odds() -> list[dict[str, Any]]:
    key = os.environ.get("ODDS_API_KEY", "")
    if not key:
        return []
    r = requests.get(
        f"{BASE}/sports/{SPORT_KEY}/odds",
        params={"apiKey": key, "regions": REGIONS, "markets": MARKETS,
                "oddsFormat": "decimal", "dateFormat": "iso"},
        timeout=15,
    )
    r.raise_for_status()
    return r.json()


def _fixture_id_for(event: dict[str, Any]) -> str:
    home = event["home_team"]
    away = event["away_team"]
    kickoff = event["commence_time"]
    return f"{_short(home)}-{_short(away)}-{kickoff[:10]}"


def _parse_h2h(outcomes: list[dict[str, Any]], home: str, away: str) -> list[tuple[str, float]]:
    out = []
    for o in outcomes:
        name = o["name"]
        price = float(o["price"])
        if name == home:
            out.append(("home", price))
        elif name == away:
            out.append(("away", price))
        else:  # "Draw"
            out.append(("draw", price))
    return out


def _parse_totals(outcomes: list[dict[str, Any]]) -> list[tuple[str, float]]:
    # We only care about the 2.5 line for Phase 1.
    out = []
    for o in outcomes:
        if abs(float(o.get("point", 0)) - 2.5) > 0.01:
            continue
        name = o["name"].lower()
        out.append((f"{name}_2.5", float(o["price"])))
    return out


def _parse_btts(outcomes: list[dict[str, Any]]) -> list[tuple[str, float]]:
    out = []
    for o in outcomes:
        name = o["name"].lower()  # "Yes" / "No"
        out.append((f"btts_{name}", float(o["price"])))
    return out


def sync(conn) -> int:
    """Fetch and store latest odds. Returns count of (market, selection, bookmaker) rows."""
    events = fetch_odds()
    now = datetime.now(timezone.utc).isoformat()
    written = 0
    for ev in events:
        fixture_id = _fixture_id_for(ev)
        home = ev["home_team"]
        away = ev["away_team"]
        for book in ev.get("bookmakers", []):
            bookmaker = book["key"]
            for mk in book.get("markets", []):
                key = mk["key"]
                outcomes = mk.get("outcomes", [])
                if key == "h2h":
                    parsed = _parse_h2h(outcomes, home, away)
                elif key == "totals":
                    parsed = _parse_totals(outcomes)
                elif key == "btts":
                    parsed = _parse_btts(outcomes)
                else:
                    continue
                for selection, price in parsed:
                    store.insert_odds(conn, {
                        "fixture_id": fixture_id,
                        "market": key,
                        "selection": selection,
                        "decimal_odds": price,
                        "bookmaker": bookmaker,
                        "fetched_at": now,
                    })
                    written += 1
    return written
