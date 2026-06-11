"""Model sanity: 2022 final ARG vs FRA. Both elite. Model should not be wildly lopsided."""
from src.features.elo import three_way_probabilities


def test_2022_final_close_match():
    # Ratings near eloratings.net values at end of 2022 group stage.
    p = three_way_probabilities(rating_home=2100, rating_away=2080, home_advantage=0.0)
    assert 0.30 < p["home"] < 0.45
    assert 0.30 < p["away"] < 0.45
    assert 0.20 < p["draw"] < 0.35
