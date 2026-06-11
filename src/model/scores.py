"""
Predict most likely exact scores using a simple Poisson model.
Expected goals derived from Elo strength differential.
"""
from __future__ import annotations
import math

MAX_GOALS = 7   # max goals per team in the score matrix


def _poisson_pmf(k: int, lam: float) -> float:
    return (lam ** k) * math.exp(-lam) / math.factorial(k)


def expected_goals(rating_home: float, rating_away: float, home_advantage: float = 0.0) -> tuple[float, float]:
    """
    Rough xG from Elo differential.
    Average WC match has ~2.6 total goals.
    Elo diff of 200 ≈ 60/40 strength → ~0.3 goal swing per team.
    """
    diff = (rating_home + home_advantage - rating_away) / 400.0   # normalised
    avg_goals_each = 1.50   # WC baseline (~3 goals/match avg)
    swing = diff * 0.60     # stronger team scores more, weaker less
    xg_home = max(0.20, avg_goals_each + swing)
    xg_away = max(0.20, avg_goals_each - swing)
    return xg_home, xg_away


def score_matrix(xg_home: float, xg_away: float) -> dict[tuple[int, int], float]:
    """P(home_goals, away_goals) for all scorelines up to MAX_GOALS each."""
    matrix: dict[tuple[int, int], float] = {}
    for h in range(MAX_GOALS + 1):
        for a in range(MAX_GOALS + 1):
            matrix[(h, a)] = _poisson_pmf(h, xg_home) * _poisson_pmf(a, xg_away)
    return matrix


def top_scores(
    rating_home: float,
    rating_away: float,
    home_advantage: float = 0.0,
    n: int = 5,
) -> list[dict]:
    """Return top-N most likely exact scorelines with probability."""
    xg_h, xg_a = expected_goals(rating_home, rating_away, home_advantage)
    matrix = score_matrix(xg_h, xg_a)
    sorted_scores = sorted(matrix.items(), key=lambda x: x[1], reverse=True)
    return [
        {
            "score": f"{h}–{a}",
            "home_goals": h,
            "away_goals": a,
            "probability": round(p * 100, 1),
            "xg_home": round(xg_h, 2),
            "xg_away": round(xg_a, 2),
        }
        for (h, a), p in sorted_scores[:n]
    ]
