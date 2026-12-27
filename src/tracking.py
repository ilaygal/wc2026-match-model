"""Append-only log of every forecast, written before the match kicks off.

Without it there is no way to show later what the model really said.
"""
from __future__ import annotations

import csv
from collections.abc import Collection, Mapping
from datetime import datetime
from pathlib import Path

FIELDS = ["predicted_at_utc", "fixture_id", "kickoff_utc", "home_team", "away_team", "elo_home", "elo_away",
          "market", "selection", "p_model", "odds", "flagged"]


def log_predictions(
    path: Path,
    fixture: Mapping,
    probs: Mapping[tuple[str, str], float],
    odds: Mapping[tuple[str, str], float],
    flagged: Collection[tuple[str, str]],
    ratings: tuple[float, float],
    now: datetime,
) -> int:
    """Add one row per (market, selection). Returns the number of rows written,
    which is 0 once the match has started: a late forecast proves nothing."""
    kickoff = datetime.fromisoformat(fixture["kickoff_utc"].replace("Z", "+00:00"))
    if now >= kickoff:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, FIELDS, lineterminator="\n")
        if is_new:
            writer.writeheader()
        for (market, selection), p in probs.items():
            writer.writerow({
                "predicted_at_utc": f"{now:%Y-%m-%dT%H:%M:%SZ}", "fixture_id": fixture["id"],
                "kickoff_utc": f"{kickoff:%Y-%m-%dT%H:%M:%SZ}",
                "home_team": fixture["home_team"], "away_team": fixture["away_team"],
                "elo_home": round(ratings[0], 1), "elo_away": round(ratings[1], 1),
                "market": market, "selection": selection, "p_model": round(p, 6),
                "odds": odds.get((market, selection), ""), "flagged": (market, selection) in flagged,
            })
    return len(probs)
