"""
Monte Carlo simulator of the 2026 World Cup.

Every run plays the 72 group matches, ranks the groups by the official rules,
puts the 32 qualified teams in the official bracket and plays it to the final.
It always starts from the opening match; results already played only count
through the Elo ratings.
"""
from __future__ import annotations

import csv
import random
from collections import Counter
from collections.abc import Iterable, Mapping
from itertools import combinations, groupby, permutations
from pathlib import Path
from typing import Any

from ..features.elo import three_way_probabilities
from .scores import expected_goals, score_matrix

SIMULATIONS = 5000

Match = tuple[str, str]
Results = Mapping[Match, tuple[int, int]]

# Round of 32, ordered so that winners of neighbouring ties meet in the next
# round, all the way to the final. "1E" is the winner of group E, "2A" the
# runner-up of group A, and "3" a third-placed team.
BRACKET = [
    ("1E", "3"), ("1I", "3"), ("2A", "2B"), ("1F", "2C"),
    ("2K", "2L"), ("1H", "2J"), ("1D", "3"), ("1G", "3"),
    ("1C", "2F"), ("2E", "2I"), ("1A", "3"), ("1L", "3"),
    ("1J", "2H"), ("2D", "2G"), ("1B", "3"), ("1K", "3"),
]


def _load_third_place_slots() -> dict[frozenset[str], dict[str, str]]:
    """Which third-placed team each group winner meets, for all 495 possible
    sets of qualified groups. From Annex C of the regulations, via Wikipedia."""
    path = Path(__file__).parents[2] / "data" / "third_place_slots.csv"
    with path.open(encoding="utf-8") as f:
        return {frozenset(row.pop("third_place_groups")): row for row in csv.DictReader(f)}


THIRD_PLACE_SLOTS = _load_third_place_slots()

# The WC 2026 draw: 48 teams in 12 groups. Names match data/elo_initial.json;
# tests/test_tournament.py checks the groups against the matches played.
KNOWN_GROUPS: dict[str, list[str]] = {
    "A": ["Mexico", "South Africa", "South Korea", "Czech Republic"],
    "B": ["Canada", "Bosnia and Herzegovina", "Qatar", "Switzerland"],
    "C": ["Brazil", "Morocco", "Haiti", "Scotland"],
    "D": ["USA", "Paraguay", "Australia", "Turkiye"],
    "E": ["Germany", "Curacao", "Ivory Coast", "Ecuador"],
    "F": ["Netherlands", "Japan", "Sweden", "Tunisia"],
    "G": ["Belgium", "Egypt", "Iran", "New Zealand"],
    "H": ["Spain", "Cape Verde", "Saudi Arabia", "Uruguay"],
    "I": ["France", "Senegal", "Iraq", "Norway"],
    "J": ["Argentina", "Algeria", "Austria", "Jordan"],
    "K": ["Portugal", "DR Congo", "Uzbekistan", "Colombia"],
    "L": ["England", "Croatia", "Ghana", "Panama"],
}

# WC 2026 top-billed players per team (for goal-scorer display)
TOP_PLAYERS: dict[str, list[str]] = {
    "Argentina":    ["Lionel Messi", "Lautaro Martínez", "Julián Álvarez"],
    "France":       ["Kylian Mbappé", "Antoine Griezmann", "Ousmane Dembélé"],
    "Brazil":       ["Vinicius Jr.", "Rodrygo", "Raphinha"],
    "England":      ["Harry Kane", "Jude Bellingham", "Phil Foden"],
    "Portugal":     ["Cristiano Ronaldo", "Rafael Leão", "Bernardo Silva"],
    "Germany":      ["Kai Havertz", "Jamal Musiala", "Florian Wirtz"],
    "Spain":        ["Álvaro Morata", "Pedri", "Ferran Torres"],
    "Netherlands":  ["Memphis Depay", "Virgil van Dijk", "Xavi Simons"],
    "Belgium":      ["Romelu Lukaku", "Kevin De Bruyne", "Lois Openda"],
    "Uruguay":      ["Darwin Núñez", "Federico Valverde", "Rodrigo Bentancur"],
    "Mexico":       ["Hirving Lozano", "Henry Martín", "Santiago Giménez"],
    "United States":["Christian Pulisic", "Gio Reyna", "Ricardo Pepi"],
    "Morocco":      ["Hakim Ziyech", "Achraf Hakimi", "Youssef En-Nesyri"],
    "Japan":        ["Takumi Minamino", "Daichi Kamada", "Ritsu Doan"],
    "Senegal":      ["Sadio Mané", "Ismaïla Sarr", "Famara Diédhiou"],
    "Croatia":      ["Luka Modrić", "Ivan Perišić", "Andrej Kramarić"],
    "Colombia":     ["Luis Díaz", "James Rodríguez", "Falcao"],
    "South Korea":  ["Son Heung-min", "Lee Kang-in", "Hwang Hee-chan"],
}


def _win_prob(r_home: float, r_away: float) -> float:
    """Chance that the home team goes through a knockout tie. A draw is 50/50."""
    probs = three_way_probabilities(r_home, r_away)
    return probs["home"] + probs["draw"] / 2


def scoreline_probabilities(r_home: float, r_away: float) -> dict[tuple[int, int], float]:
    """Poisson scorelines, rescaled so that win, draw and loss keep the Elo
    probabilities the rest of the project uses."""
    def outcome(score: tuple[int, int]) -> str:
        return "home" if score[0] > score[1] else "away" if score[0] < score[1] else "draw"

    elo = three_way_probabilities(r_home, r_away)
    matrix = score_matrix(*expected_goals(r_home, r_away))
    poisson: Counter[str] = Counter()
    for score, p in matrix.items():
        poisson[outcome(score)] += p
    return {score: p * elo[outcome(score)] / poisson[outcome(score)] for score, p in matrix.items()}


def _record(team: str, results: Results) -> tuple[int, int, int]:
    """(points, goal difference, goals scored) of one team."""
    points = scored = conceded = 0
    for (home, away), (goals_home, goals_away) in results.items():
        if team == home:
            own, other = goals_home, goals_away
        elif team == away:
            own, other = goals_away, goals_home
        else:
            continue
        points += 3 if own > other else 1 if own == other else 0
        scored += own
        conceded += other
    return points, scored - conceded, scored


def rank_group(results: Results, ratings: Mapping[str, float]) -> list[str]:
    """Teams of one group from first to last, by the 2026 tie-break rules.

    Level on points: head-to-head record first, applied again to teams it leaves
    level, then goal difference and goals in all matches. The last official
    criteria, cards and the FIFA ranking, are replaced by the Elo rating.
    """
    def level(teams: Iterable[str], key) -> list[list[str]]:
        return [list(tied) for _, tied in groupby(sorted(teams, key=key, reverse=True), key)]

    def split(tied: list[str]) -> list[str]:
        if len(tied) == 1:
            return tied
        among = {match: score for match, score in results.items() if set(match) <= set(tied)}
        head_to_head = {team: _record(team, among) for team in tied}
        parts = level(tied, head_to_head.get)
        if len(parts) == 1:
            return sorted(tied, key=lambda team: (overall[team], ratings[team]), reverse=True)
        return [team for part in parts for team in split(part)]

    overall = {team: _record(team, results) for match in results for team in match}
    return [team for tied in level(overall, lambda team: overall[team][0]) for team in split(tied)]


def round_of_32(groups: Mapping[str, Results], ratings: Mapping[str, float]) -> list[str]:
    """The 32 qualified teams in bracket order: neighbours play each other."""
    place, thirds = {}, []
    for letter, results in groups.items():
        first, second, third, _ = rank_group(results, ratings)
        place |= {f"1{letter}": first, f"2{letter}": second, f"3{letter}": third}
        thirds.append((_record(third, results), ratings[third], letter))
    best_thirds = frozenset(letter for *_, letter in sorted(thirds, reverse=True)[:8])
    meets = THIRD_PLACE_SLOTS[best_thirds]
    return [place[slot if slot != "3" else f"3{meets[tie[0]]}"] for tie in BRACKET for slot in tie]


def simulate_tournament(elo_ratings: dict[str, float], n: int = SIMULATIONS) -> dict[str, Any]:
    """Play the World Cup n times. Returns the likeliest winners and the teams
    with the most expected goals per tournament."""
    ratings = {team: elo_ratings.get(team, 1500) for teams in KNOWN_GROUPS.values() for team in teams}
    win_prob = {(a, b): _win_prob(ratings[a], ratings[b]) for a, b in permutations(ratings, 2)}
    xg = {(a, b): expected_goals(ratings[a], ratings[b]) for a, b in permutations(ratings, 2)}

    # All n scores of a group match are drawn at once, which is much faster.
    schedule = {letter: list(combinations(teams, 2)) for letter, teams in KNOWN_GROUPS.items()}
    drawn = {}
    for home, away in (match for group in schedule.values() for match in group):
        scores = scoreline_probabilities(ratings[home], ratings[away])
        drawn[home, away] = random.choices(list(scores), list(scores.values()), k=n)

    wins: Counter[str] = Counter()
    played = Counter({match: n for match in drawn})
    for i in range(n):
        groups = {letter: {match: drawn[match][i] for match in group} for letter, group in schedule.items()}
        alive = round_of_32(groups, ratings)
        while len(alive) > 1:
            pairs = list(zip(alive[::2], alive[1::2]))
            played.update(pairs)
            alive = [a if random.random() < win_prob[a, b] else b for a, b in pairs]
        wins[alive[0]] += 1

    xg_total: Counter[str] = Counter()
    for (a, b), times in played.items():
        xg_total[a] += xg[a, b][0] * times
        xg_total[b] += xg[a, b][1] * times

    return {
        "top_winners": [{"team": team, "pct": round(count / n * 100, 1)} for team, count in wins.most_common(8)],
        "top_scorer_picks": [
            {"team": team, "player": TOP_PLAYERS.get(team, [team + " striker"])[0], "xg": round(total / n, 2)}
            for team, total in xg_total.most_common(5)
        ],
        "simulations": n,
    }
