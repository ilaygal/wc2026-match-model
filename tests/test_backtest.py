"""Walk-forward engine: no match may use information from its own future."""
import numpy as np
import pandas as pd
import pytest

from src.evaluation import backtest
from src.features.elo import three_way_probabilities, update_after_match

SEEDS = {"A": 1800.0, "B": 1700.0, "C": 1600.0}
ELO = {"k": 60, "home_advantage": 0, "default": 1500, "hours_until_known": 3}
WEIGHTS = {"poisson": 0.45, "elo": 0.35, "market": 0.20}


def match(kickoff, home, away, home_goals=1, away_goals=0, **extra):
    row = {
        "kickoff_utc": kickoff, "home_team": home, "away_team": away,
        "home_90": home_goals, "away_90": away_goals,
        "home_aet": home_goals, "away_aet": away_goals,
        "avg_home": 2.0, "avg_draw": 3.5, "avg_away": 4.0,
        "max_home": 2.2, "max_draw": 3.7, "max_away": 4.4,
        "total_line": 2.5, "over_price": 1.9, "under_price": 1.9,
    }
    row.update(extra)
    return row


def frame(*rows):
    return pd.DataFrame(rows)


def test_first_match_uses_the_seed_ratings():
    got = backtest.prematch_ratings(frame(match("2026-06-11T19:00:00Z", "A", "B")), SEEDS, **ELO)
    assert got.iloc[0].tolist() == [1800.0, 1700.0]


def test_later_match_uses_the_updated_rating():
    matches = frame(match("2026-06-11T19:00:00Z", "A", "B", 2, 0), match("2026-06-15T19:00:00Z", "A", "C"))
    expected, _ = update_after_match(1800, 1700, 2, 0, k=60)
    got = backtest.prematch_ratings(matches, SEEDS, **ELO)
    assert got.iloc[1]["elo_home"] == pytest.approx(expected)


def test_a_result_is_not_used_before_the_match_can_have_finished():
    matches = frame(match("2026-06-11T19:00:00Z", "A", "B", 5, 0), match("2026-06-11T21:00:00Z", "A", "C"))
    got = backtest.prematch_ratings(matches, SEEDS, **ELO)
    assert got.iloc[1]["elo_home"] == 1800.0


def test_changing_a_result_never_changes_earlier_or_same_match_ratings():
    base = [match("2026-06-11T19:00:00Z", "A", "B"), match("2026-06-15T19:00:00Z", "B", "C"),
            match("2026-06-20T19:00:00Z", "A", "C")]
    altered = [base[0], {**base[1], "home_aet": 9, "away_aet": 0}, base[2]]
    before = backtest.prematch_ratings(frame(*base), SEEDS, **ELO)
    after = backtest.prematch_ratings(frame(*altered), SEEDS, **ELO)
    pd.testing.assert_frame_equal(before.iloc[:2], after.iloc[:2])
    assert before.iloc[2]["elo_away"] != after.iloc[2]["elo_away"]


def test_ratings_come_back_in_input_order_when_matches_are_unsorted():
    matches = frame(match("2026-06-15T19:00:00Z", "A", "C"), match("2026-06-11T19:00:00Z", "A", "B", 2, 0))
    got = backtest.prematch_ratings(matches, SEEDS, **ELO)
    assert got.iloc[1]["elo_home"] == 1800.0
    assert got.iloc[0]["elo_home"] > 1800.0


def test_frozen_ratings_never_move():
    matches = frame(match("2026-06-11T19:00:00Z", "A", "B", 5, 0), match("2026-06-15T19:00:00Z", "A", "C"))
    got = backtest.prematch_ratings(matches, SEEDS, **ELO, update=False)
    assert got.iloc[1]["elo_home"] == 1800.0


def test_unrated_team_gets_the_default():
    got = backtest.prematch_ratings(frame(match("2026-06-11T19:00:00Z", "A", "Nowhere")), SEEDS, **ELO)
    assert got.iloc[0]["elo_away"] == 1500


def test_history_ratings_use_the_tournament_k_and_home_advantage():
    results = pd.DataFrame([
        {"date": "2020-01-01", "home_team": "A", "away_team": "B", "home_score": 1, "away_score": 0,
         "tournament": "Friendly", "neutral": False},
    ])
    settings = {"start_rating": 1500, "home_advantage": 100, "k_by_tournament": {"Friendly": 20}, "k_other": 30}
    home, away = update_after_match(1500, 1500, 1, 0, k=20, home_advantage=100)
    assert backtest.ratings_from_history(results, settings) == pytest.approx({"A": home, "B": away})


def test_outcomes_are_read_from_the_ninety_minute_score():
    matches = frame(match("x", "A", "B", 2, 1), match("x", "A", "B", 1, 1), match("x", "A", "B", 0, 1))
    assert backtest.h2h_outcomes(matches).tolist() == [0, 1, 2]
    assert backtest.totals_outcomes(matches).tolist() == [0, 1, 1]


def test_baseline_rates_come_from_past_tournaments():
    past = frame(match("x", "A", "B", 3, 0), match("x", "A", "B", 0, 0),
                 match("x", "A", "B", 0, 1), match("x", "A", "B", 1, 0))
    rates = backtest.baseline_rates(past)
    assert rates["h2h"] == pytest.approx([0.5, 0.25, 0.25])
    assert rates["totals"] == pytest.approx([0.25, 0.75])


def forecasts(market):
    matches = frame(match("2026-06-11T19:00:00Z", "A", "B"))
    ratings = backtest.prematch_ratings(matches, SEEDS, **ELO)
    rates = {"h2h": [0.4, 0.25, 0.35], "totals": [0.5, 0.5]}
    return backtest.forecasts(matches, ratings, rates, WEIGHTS, market)


def test_h2h_forecasts_match_the_production_model():
    got = forecasts("h2h")
    elo = list(three_way_probabilities(1800, 1700).values())
    inverse = np.array([1 / 2.0, 1 / 3.5, 1 / 4.0])
    market = inverse / inverse.sum()
    share = 0.35 / 0.55
    assert got["elo"][0] == pytest.approx(elo)
    assert got["market"][0] == pytest.approx(market)
    assert got["blend"][0] == pytest.approx(share * np.array(elo) + (1 - share) * market)
    assert got["naive"][0] == pytest.approx([0.4, 0.25, 0.35])


@pytest.mark.parametrize("market", ["h2h", "totals"])
def test_every_forecast_sums_to_one(market):
    for probs in forecasts(market).values():
        assert probs.sum(axis=1) == pytest.approx(1.0)


VALUE = {"min_edge": 0.04, "min_probability": 0.35}


def bets_for(price="avg", **changes):
    matches = frame(match("2026-06-11T19:00:00Z", "A", "B", **changes))
    ratings = backtest.prematch_ratings(matches, SEEDS, **ELO)
    return backtest.value_bets(matches, ratings, WEIGHTS, VALUE, totals_line=2.5, price=price)


def test_value_bets_are_flagged_by_the_production_rule_and_settled():
    bets = bets_for(avg_home=2.4)
    home = bets[bets.selection == "home"].iloc[0]
    assert home.won and home.profit == pytest.approx(1.4)
    assert home.edge == pytest.approx(home.p_model * 2.4 - 1)


def test_losing_value_bet_costs_one_unit():
    bets = bets_for(avg_home=2.4, home_goals=0, away_goals=0)
    assert bets[bets.selection == "home"].iloc[0].profit == -1.0


def test_totals_are_not_bet_when_the_main_line_is_not_two_and_a_half():
    assert (bets_for(over_price=9.0).market == "totals").any()
    assert not (bets_for(over_price=9.0, total_line=3.5).market == "totals").any()


def test_best_price_changes_the_payout_but_not_the_forecast():
    average = bets_for(avg_home=2.4, max_home=2.6)
    best = bets_for("max", avg_home=2.4, max_home=2.6)
    pick = lambda b: b[b.selection == "home"].iloc[0]
    assert pick(best).odds == 2.6
    assert pick(best).p_model == pytest.approx(pick(average).p_model)


def test_no_flags_gives_an_empty_table_with_the_same_columns():
    none = bets_for(avg_home=1.01, avg_draw=1.01, avg_away=1.01, over_price=1.01, under_price=1.01)
    assert none.empty and "profit" in none.columns
