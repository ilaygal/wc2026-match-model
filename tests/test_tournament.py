"""The tournament simulator: real groups, official rules, official bracket."""
import csv
import random
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import pytest

from src.features.elo import three_way_probabilities
from src.model import tournament
from src.model.scores import expected_goals

MATCHES = Path(__file__).parents[1] / "data/backtest/matches_2026.csv"
KNOCKOUT_ROUNDS = ["round-of-32", "round-of-16", "quarterfinals", "semifinals", "final"]


def matches(stage):
    with MATCHES.open(encoding="utf-8") as f:
        return [m for m in csv.DictReader(f) if m["stage"] == stage]


def ties(stage):
    return {frozenset((m["home_team"], m["away_team"])) for m in matches(stage)}


def group_results():
    """Actual group scores in the shape the simulator uses."""
    groups = {letter: {} for letter in tournament.KNOWN_GROUPS}
    letter_of = {team: letter for letter, teams in tournament.KNOWN_GROUPS.items() for team in teams}
    for m in matches("group-stage"):
        score = int(m["home_90"]), int(m["away_90"])
        groups[letter_of[m["home_team"]]][m["home_team"], m["away_team"]] = score
    return groups


# ── the real 2026 tournament ─────────────────────────────────────────────────

def test_simulated_groups_are_the_ones_that_were_played():
    played = defaultdict(set)
    for m in matches("group-stage"):
        for team in (m["home_team"], m["away_team"]):
            played[team] |= {m["home_team"], m["away_team"]}
    assert {frozenset(teams) for teams in tournament.KNOWN_GROUPS.values()} == set(map(frozenset, played.values()))


def test_real_group_results_lead_to_the_real_knockout_ties():
    """From the actual group scores, every tie up to the final must come out right."""
    alive = tournament.round_of_32(group_results(), defaultdict(float))
    for stage, next_stage in zip(KNOCKOUT_ROUNDS, KNOCKOUT_ROUNDS[1:] + [None]):
        assert {frozenset(pair) for pair in zip(alive[::2], alive[1::2])} == ties(stage)
        if next_stage:
            went_through = frozenset().union(*ties(next_stage))
            alive = [team for team in alive if team in went_through]


# ── rules ────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("why, results, order", [
    ("head-to-head comes before goal difference",
     {("A", "B"): (1, 0), ("A", "C"): (1, 0), ("A", "D"): (0, 1),
      ("B", "C"): (5, 0), ("B", "D"): (5, 0), ("C", "D"): (0, 0)}, "ABDC"),
    ("head-to-head is applied again to the teams that are still level",
     {("A", "B"): (1, 0), ("C", "A"): (2, 1), ("B", "C"): (2, 1),
      ("A", "D"): (1, 0), ("B", "D"): (5, 0), ("C", "D"): (1, 0)}, "CABD"),
    ("goal difference decides when head-to-head cannot",
     {("A", "B"): (0, 0), ("A", "C"): (1, 0), ("A", "D"): (1, 0),
      ("B", "C"): (3, 0), ("B", "D"): (1, 0), ("C", "D"): (1, 0)}, "BACD"),
])
def test_group_ranking(why, results, order):
    assert "".join(tournament.rank_group(results, defaultdict(float))) == order, why


def test_third_place_table_covers_every_combination_once():
    slots = tournament.THIRD_PLACE_SLOTS
    assert set(slots) == {frozenset(c) for c in combinations("ABCDEFGHIJKL", 8)}
    for qualified, row in slots.items():
        assert set(row) == {"1A", "1B", "1D", "1E", "1G", "1I", "1K", "1L"}
        assert sorted(row.values()) == sorted(qualified)
        assert all(winner[1] != third for winner, third in row.items())


# ── probabilities ────────────────────────────────────────────────────────────

def test_scorelines_keep_the_elo_probabilities():
    scores = tournament.scoreline_probabilities(1900, 1700)
    elo = three_way_probabilities(1900, 1700)
    assert sum(p for (h, a), p in scores.items() if h > a) == pytest.approx(elo["home"])
    assert sum(p for (h, a), p in scores.items() if h == a) == pytest.approx(elo["draw"])


def test_a_team_that_never_loses_wins_the_cup():
    random.seed(1)
    ratings = {team: 1500 for teams in tournament.KNOWN_GROUPS.values() for team in teams} | {"Haiti": 4000}
    winner = tournament.simulate_tournament(ratings, n=300)["top_winners"][0]
    assert winner == {"team": "Haiti", "pct": 100.0}


def test_equal_teams_have_equal_chances():
    random.seed(1)
    ratings = {team: 1800 for teams in tournament.KNOWN_GROUPS.values() for team in teams}
    top = tournament.simulate_tournament(ratings, n=3000)["top_winners"]
    assert top[0]["pct"] < 3.5  # 1 in 48 is 2.1%


def test_goal_table_lists_teams_with_their_goals_per_tournament():
    random.seed(1)
    ratings = {team: 1500 for teams in tournament.KNOWN_GROUPS.values() for team in teams} | {"Haiti": 4000}
    table = tournament.simulate_tournament(ratings, n=50)["top_attacks"]
    goals_per_match = expected_goals(4000, 1500)[0]
    assert table[0] == {"team": "Haiti", "xg": pytest.approx(8 * goals_per_match)}  # champions play 8 matches
    assert all(set(row) == {"team", "xg"} for row in table)
