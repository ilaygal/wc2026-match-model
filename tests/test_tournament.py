"""The tournament simulator has to play the groups that were actually drawn."""
import csv
from collections import defaultdict
from pathlib import Path

from src.model.tournament import KNOWN_GROUPS

MATCHES = Path(__file__).parents[1] / "data/backtest/matches_2026.csv"


def groups_played():
    """Teams that met in the group stage, as one set of names per group."""
    group = defaultdict(set)
    with MATCHES.open(encoding="utf-8") as f:
        for m in csv.DictReader(f):
            if m["stage"] == "group-stage":
                for team in (m["home_team"], m["away_team"]):
                    group[team] |= {m["home_team"], m["away_team"]}
    return {frozenset(teams) for teams in group.values()}


def test_simulated_groups_are_the_ones_that_were_played():
    assert {frozenset(teams) for teams in KNOWN_GROUPS.values()} == groups_played()
