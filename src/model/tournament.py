"""
Monte Carlo tournament simulator.
Simulates the remaining bracket N times using Elo win probabilities.
Returns:
  - Top teams by win probability
  - Expected goals leaders (proxy for top scorer race)
"""
from __future__ import annotations

import random
from collections import defaultdict
from typing import Any

from ..features.elo import three_way_probabilities
from .scores import expected_goals

SIMULATIONS = 5000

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


def _win_prob(r_home: float, r_away: float) -> tuple[float, float]:
    """Win probability for knockout (no draw): home_win_p, away_win_p."""
    probs = three_way_probabilities(r_home, r_away, 0.0)
    pw, pd, pl = probs["home"], probs["draw"], probs["away"]
    # In knockout, draw → 50/50 extra time (simplified)
    p_home_ko = pw + pd * 0.5
    p_away_ko = pl + pd * 0.5
    return p_home_ko, p_away_ko


def simulate_tournament(elo_ratings: dict[str, float], n: int = SIMULATIONS) -> dict[str, Any]:
    """
    Run N Monte Carlo simulations of the full WC bracket.
    Returns win_counts, final_counts, sf_counts, expected_goals_per_team.
    """
    win_counts:  defaultdict[str, int] = defaultdict(int)
    final_counts: defaultdict[str, int] = defaultdict(int)
    sf_counts:   defaultdict[str, int] = defaultdict(int)
    xg_totals:   defaultdict[str, float] = defaultdict(float)

    for _ in range(n):
        # Group stage: top 2 per group advance (simplified: pick by Elo strength)
        bracket: list[str] = []
        for group, teams in KNOWN_GROUPS.items():
            team_elos = [(t, elo_ratings.get(t, 1500)) for t in teams]
            team_elos.sort(key=lambda x: x[1], reverse=True)
            # Top 2 advance with some randomness
            ranked = []
            pool = list(team_elos)
            remaining = pool[:]
            while len(ranked) < 2 and remaining:
                total = sum(e for _, e in remaining)
                r = random.uniform(0, total)
                cumul = 0.0
                for t, e in remaining:
                    cumul += e
                    if cumul >= r:
                        ranked.append(t)
                        remaining = [(x, y) for x, y in remaining if x != t]
                        break
            bracket.extend(ranked[:2])

        # Simulate knockout rounds until 2 remain → Final
        survivors = bracket[:]
        while len(survivors) > 2:
            random.shuffle(survivors)
            next_round = []
            # Pair up; if odd number give last team a bye
            for i in range(0, len(survivors) - 1, 2):
                t1, t2 = survivors[i], survivors[i + 1]
                r1, r2 = elo_ratings.get(t1, 1500), elo_ratings.get(t2, 1500)
                p1, _ = _win_prob(r1, r2)
                xg1, xg2 = expected_goals(r1, r2)
                xg_totals[t1] += xg1
                xg_totals[t2] += xg2
                winner = t1 if random.random() < p1 else t2
                next_round.append(winner)
            if len(survivors) % 2 == 1:
                next_round.append(survivors[-1])  # bye
            survivors = next_round

        # Final
        if len(survivors) >= 2:
            t1, t2 = survivors[0], survivors[1]
            for t in [t1, t2]:
                sf_counts[t] += 1
                final_counts[t] += 1
            r1, r2 = elo_ratings.get(t1, 1500), elo_ratings.get(t2, 1500)
            p1, _ = _win_prob(r1, r2)
            xg1, xg2 = expected_goals(r1, r2)
            xg_totals[t1] += xg1
            xg_totals[t2] += xg2
            champion = t1 if random.random() < p1 else t2
            win_counts[champion] += 1
        elif len(survivors) == 1:
            win_counts[survivors[0]] += 1

    # Build output
    all_teams = list(set(list(win_counts.keys()) + list(final_counts.keys()) + list(sf_counts.keys())))
    all_teams = [t for t in all_teams if t in elo_ratings]
    all_teams.sort(key=lambda t: elo_ratings.get(t, 0), reverse=True)

    top_winners = sorted(
        [(t, round(win_counts[t] / n * 100, 1)) for t in all_teams if win_counts.get(t, 0) > 0],
        key=lambda x: x[1], reverse=True,
    )[:8]

    # Expected goals leaders (avg xG per simulation, scaled by "tournament depth")
    avg_xg = {t: round(xg_totals[t] / n, 2) for t in all_teams if xg_totals.get(t, 0) > 0}
    top_scorers_team = sorted(avg_xg.items(), key=lambda x: x[1], reverse=True)[:5]

    # Map to player names
    top_scorer_picks = []
    for team, xg in top_scorers_team:
        players = TOP_PLAYERS.get(team, [team + " striker"])
        top_scorer_picks.append({
            "team": team,
            "player": players[0],
            "xg": xg,
        })

    return {
        "top_winners": [{"team": t, "pct": p} for t, p in top_winners],
        "top_scorer_picks": top_scorer_picks,
        "simulations": n,
    }
