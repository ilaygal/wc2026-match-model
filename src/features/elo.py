"""World Football Elo — initial seeding + post-match update.

We only need win/draw/loss probabilities, not goal expectation, so the standard
two-team Elo logistic suffices for Phase 1.

Reference formulas (eloratings.net):
    expected_home = 1 / (1 + 10 ** ((rating_away - rating_home_adj) / 400))
    new_rating    = rating + k * goal_diff_multiplier * (result - expected)
    goal_diff_multiplier:
        1 if abs(margin) <= 1
        1.5 if abs(margin) == 2
        (11 + abs(margin)) / 8 otherwise
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from . import store


def expected_score(rating_home: float, rating_away: float, home_advantage: float = 0.0) -> float:
    """Probability of home win + 0.5 * draw, in [0, 1]."""
    return 1.0 / (1.0 + 10 ** ((rating_away - (rating_home + home_advantage)) / 400))


def three_way_probabilities(
    rating_home: float,
    rating_away: float,
    home_advantage: float = 0.0,
    draw_share: float = 0.28,
) -> dict[str, float]:
    """Split Elo expectation into 1X2 probabilities.

    Elo natively gives only one number. To get a draw probability we carve a
    fixed share out of the symmetric middle of the distribution. 0.28 matches
    historical international football draw rate.
    """
    e_home = expected_score(rating_home, rating_away, home_advantage)
    # Carve out draw_share centred on equality.
    p_draw = draw_share * (1 - 2 * abs(e_home - 0.5))
    p_home = e_home - p_draw / 2
    p_away = (1 - e_home) - p_draw / 2
    # Numeric safety.
    total = p_home + p_draw + p_away
    return {"home": p_home / total, "draw": p_draw / total, "away": p_away / total}


def goal_diff_multiplier(margin: int) -> float:
    m = abs(margin)
    if m <= 1:
        return 1.0
    if m == 2:
        return 1.5
    return (11 + m) / 8.0


def update_after_match(
    rating_home: float,
    rating_away: float,
    score_home: int,
    score_away: int,
    k: float = 60.0,
    home_advantage: float = 0.0,
) -> tuple[float, float]:
    e_home = expected_score(rating_home, rating_away, home_advantage)
    if score_home > score_away:
        result_home = 1.0
    elif score_home < score_away:
        result_home = 0.0
    else:
        result_home = 0.5
    mult = goal_diff_multiplier(score_home - score_away)
    delta = k * mult * (result_home - e_home)
    return rating_home + delta, rating_away - delta


def seed_from_file(conn, path: Path) -> int:
    """Load initial ratings from JSON {team: rating}. Returns count loaded."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    now = datetime.now(timezone.utc).isoformat()
    loaded = 0
    for team, rating in data.items():
        if team.startswith("_"):
            continue
        store.set_elo(conn, team, float(rating), now)
        loaded += 1
    return loaded


ALIASES: dict[str, str] = {
    "United States": "USA",
    "Czechia": "Czech Republic",
    "Türkiye": "Turkiye",
    "South Korea": "Korea Republic",
    "Bosnia-Herzegovina": "Bosnia and Herzegovina",
    "Korea Republic": "South Korea",
    "IR Iran": "Iran",
    "England": "England",
}


def get_or_default(conn, team: str, default: float = 1500.0) -> float:
    canonical = ALIASES.get(team, team)
    rating = store.get_elo(conn, canonical) or store.get_elo(conn, team)
    return rating if rating is not None else default
