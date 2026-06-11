"""Combine Elo + market consensus into final probabilities per market.

Phase 1: no Poisson layer yet. We re-normalise the blend weights across only
Elo and market so totals still sum to 1.

For totals (Over/Under 2.5) and BTTS, Elo can't say much directly. We fall back
to a soft prior derived from team strength: stronger teams score slightly more,
so:

    p_over_2.5_elo = 0.50 + 0.0008 * (avg_rating - 1800)   # capped to [0.30, 0.70]
    p_btts_elo     = 0.50 + 0.0006 * (avg_rating - 1800)   # capped to [0.30, 0.70]

These priors are deliberately weak — the market weight will dominate.
"""
from __future__ import annotations

from ..features.elo import three_way_probabilities


def _renormalise(weights: dict[str, float], active: list[str]) -> dict[str, float]:
    total = sum(weights[k] for k in active)
    return {k: weights[k] / total for k in active}


def _cap(x: float, lo: float = 0.30, hi: float = 0.70) -> float:
    return max(lo, min(hi, x))


def implied_from_odds(odds: dict[tuple[str, str], float]) -> dict[tuple[str, str], float]:
    """Convert decimal odds to overround-corrected implied probabilities.

    Normalisation is done per market — sum of selections within a market = 1.
    """
    by_market: dict[str, list[tuple[str, float]]] = {}
    for (market, selection), price in odds.items():
        by_market.setdefault(market, []).append((selection, 1.0 / price))
    out: dict[tuple[str, str], float] = {}
    for market, items in by_market.items():
        total = sum(p for _, p in items)
        for selection, p in items:
            out[(market, selection)] = p / total
    return out


def blend_probabilities(
    home: str,
    away: str,
    rating_home: float,
    rating_away: float,
    home_advantage: float,
    market_odds: dict[tuple[str, str], float],
    weights: dict[str, float],
) -> dict[tuple[str, str], float]:
    """Return {(market, selection): probability}.

    Phase 1: active layers = {elo, market}.
    """
    active = ["elo", "market"]
    w = _renormalise(weights, active)

    elo_1x2 = three_way_probabilities(rating_home, rating_away, home_advantage)
    avg_rating = (rating_home + rating_away) / 2
    elo_priors = {
        ("h2h", "home"): elo_1x2["home"],
        ("h2h", "draw"): elo_1x2["draw"],
        ("h2h", "away"): elo_1x2["away"],
        ("totals", "over_2.5"): _cap(0.50 + 0.0008 * (avg_rating - 1800)),
        ("totals", "under_2.5"): 0.0,  # filled below
        ("btts", "btts_yes"): _cap(0.50 + 0.0006 * (avg_rating - 1800)),
        ("btts", "btts_no"): 0.0,
    }
    elo_priors[("totals", "under_2.5")] = 1 - elo_priors[("totals", "over_2.5")]
    elo_priors[("btts", "btts_no")] = 1 - elo_priors[("btts", "btts_yes")]

    market_implied = implied_from_odds(market_odds) if market_odds else {}

    out: dict[tuple[str, str], float] = {}
    for key, elo_p in elo_priors.items():
        market_p = market_implied.get(key)
        if market_p is None:
            out[key] = elo_p  # no market signal, fall back to Elo prior
        else:
            out[key] = w["elo"] * elo_p + w["market"] * market_p
    return out
