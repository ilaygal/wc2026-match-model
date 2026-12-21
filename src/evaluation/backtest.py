"""Walk-forward backtest of the World Cup 2026 model.

The production functions (Elo update, blend, value filter) are imported, not
copied, so the backtest measures the code that would have run.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from ..features.elo import update_after_match
from ..model.blend import blend_probabilities, implied_from_odds
from ..value import find_value
from .metrics import settle_flat_stakes

SELECTIONS = {
    "h2h": ["home", "draw", "away"],
    "totals": ["over_2.5", "under_2.5"],
}
PREDICTORS = ["naive", "elo", "market", "blend"]
BET_COLUMNS = ["match", "kickoff_utc", "home_team", "away_team", "market", "selection",
               "p_model", "p_market", "odds", "edge", "won", "profit"]


def prematch_ratings(
    matches: pd.DataFrame,
    seeds: Mapping[str, float],
    k: float,
    home_advantage: float,
    default: float,
    hours_until_known: float,
    update: bool = True,
) -> pd.DataFrame:
    """Elo ratings of both teams just before each kick-off.

    A result moves the ratings only for matches that start at least
    `hours_until_known` after it kicked off. Extra-time goals count towards the
    update and shootouts count as draws, as on eloratings.net.
    """
    ratings = dict(seeds)
    kickoffs = pd.to_datetime(matches["kickoff_utc"])
    wait = pd.Timedelta(hours=hours_until_known)
    pending: list[tuple[pd.Timestamp, Any]] = []
    rows: dict[Any, tuple[float, float]] = {}
    for index in kickoffs.sort_values(kind="stable").index:
        now = kickoffs[index]
        while update and pending and pending[0][0] + wait <= now:
            done = matches.loc[pending.pop(0)[1]]
            home, away = done["home_team"], done["away_team"]
            ratings[home], ratings[away] = update_after_match(
                ratings.get(home, default), ratings.get(away, default),
                int(done["home_aet"]), int(done["away_aet"]), k=k, home_advantage=home_advantage)
        match = matches.loc[index]
        rows[index] = (float(ratings.get(match["home_team"], default)),
                       float(ratings.get(match["away_team"], default)))
        pending.append((now, index))
    return pd.DataFrame.from_dict(rows, orient="index", columns=["elo_home", "elo_away"]).loc[matches.index]


def ratings_from_history(results: pd.DataFrame, settings: Mapping[str, Any]) -> dict[str, float]:
    """Rebuild ratings from a list of past internationals, oldest first."""
    ratings: dict[str, float] = {}
    start, k_table = settings["start_rating"], settings["k_by_tournament"]
    for r in results.sort_values("date", kind="stable").itertuples():
        ratings[r.home_team], ratings[r.away_team] = update_after_match(
            ratings.get(r.home_team, start), ratings.get(r.away_team, start),
            int(r.home_score), int(r.away_score),
            k=k_table.get(r.tournament, settings["k_other"]),
            home_advantage=0 if r.neutral else settings["home_advantage"])
    return ratings


def h2h_outcomes(matches: pd.DataFrame) -> np.ndarray:
    """0 home win, 1 draw, 2 away win, after 90 minutes."""
    return (1 - np.sign(matches["home_90"] - matches["away_90"])).to_numpy(dtype=int)


def totals_outcomes(matches: pd.DataFrame) -> np.ndarray:
    """0 over 2.5 goals, 1 under, after 90 minutes."""
    return (matches["home_90"] + matches["away_90"] < 2.5).to_numpy(dtype=int)


def baseline_rates(past: pd.DataFrame) -> dict[str, list[float]]:
    """How often each outcome happened in past tournaments."""
    h2h = np.bincount(h2h_outcomes(past), minlength=3) / len(past)
    totals = np.bincount(totals_outcomes(past), minlength=2) / len(past)
    return {"h2h": h2h.tolist(), "totals": totals.tolist()}


def market_odds(match, totals_line: float = 2.5, price: str = "avg") -> dict[tuple[str, str], float]:
    """Prices for one match, keyed the way the production code expects."""
    odds = {("h2h", s): float(match[f"{price}_{s}"]) for s in SELECTIONS["h2h"]}
    if match["total_line"] == totals_line:
        odds[("totals", "over_2.5")] = float(match["over_price"])
        odds[("totals", "under_2.5")] = float(match["under_price"])
    return odds


def _model(match, rating, odds, weights) -> dict[tuple[str, str], float]:
    # The pipeline passes home_advantage=0 for every World Cup match.
    return blend_probabilities(match["home_team"], match["away_team"], rating["elo_home"],
                               rating["elo_away"], 0.0, odds, weights)


def forecasts(
    matches: pd.DataFrame,
    ratings: pd.DataFrame,
    rates: Mapping[str, list[float]],
    weights: Mapping[str, float],
    market: str,
) -> dict[str, np.ndarray]:
    """Probabilities from all four predictors for one market ("h2h" or "totals").

    For totals, pass only matches whose main line is 2.5.
    """
    keys = [(market, s) for s in SELECTIONS[market]]
    rows: dict[str, list[list[float]]] = {name: [] for name in PREDICTORS}
    for index, match in matches.iterrows():
        odds = market_odds(match)
        sources = {
            "elo": _model(match, ratings.loc[index], {}, weights),
            "market": implied_from_odds(odds),
            "blend": _model(match, ratings.loc[index], odds, weights),
        }
        rows["naive"].append(list(rates[market]))
        for name, probs in sources.items():
            rows[name].append([probs[key] for key in keys])
    return {name: np.array(values) for name, values in rows.items()}


def value_bets(
    matches: pd.DataFrame,
    ratings: pd.DataFrame,
    weights: Mapping[str, float],
    value_cfg: Mapping[str, float],
    totals_line: float = 2.5,
    price: str = "avg",
) -> pd.DataFrame:
    """Every bet the production value filter flags, settled at one unit each.

    Probabilities always come from average odds, as in the pipeline. `price`
    picks the 1X2 odds the bet is checked against and paid at.
    """
    winners = {
        "h2h": dict(zip(matches.index, h2h_outcomes(matches))),
        "totals": dict(zip(matches.index, totals_outcomes(matches))),
    }
    bets = []
    for index, match in matches.iterrows():
        average = market_odds(match, totals_line)
        implied = implied_from_odds(average)
        probs = _model(match, ratings.loc[index], average, weights)
        for bet in find_value(probs, market_odds(match, totals_line, price), **value_cfg):
            won = SELECTIONS[bet.market][winners[bet.market][index]] == bet.selection
            bets.append({
                "match": index, "kickoff_utc": match["kickoff_utc"],
                "home_team": match["home_team"], "away_team": match["away_team"],
                "market": bet.market, "selection": bet.selection, "p_model": bet.p_model,
                "p_market": implied[(bet.market, bet.selection)], "odds": bet.decimal_odds,
                "edge": bet.edge, "won": won,
            })
    table = pd.DataFrame(bets, columns=[c for c in BET_COLUMNS if c != "profit"])
    table["profit"] = settle_flat_stakes(table["odds"], table["won"])
    return table[BET_COLUMNS].sort_values(["kickoff_utc", "match"], kind="stable", ignore_index=True)
