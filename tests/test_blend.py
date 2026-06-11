from src.model.blend import blend_probabilities, implied_from_odds


def test_implied_overround_normalised():
    odds = {("h2h", "home"): 2.00, ("h2h", "draw"): 3.50, ("h2h", "away"): 4.00}
    implied = implied_from_odds(odds)
    total = sum(p for (m, _), p in implied.items() if m == "h2h")
    assert abs(total - 1.0) < 1e-9


def test_blend_phase1_uses_elo_and_market_only():
    probs = blend_probabilities(
        home="A", away="B",
        rating_home=2000, rating_away=1800,
        home_advantage=0.0,
        market_odds={("h2h", "home"): 1.80, ("h2h", "draw"): 3.50, ("h2h", "away"): 4.50},
        weights={"poisson": 0.45, "elo": 0.35, "market": 0.20},
    )
    h2h_total = probs[("h2h", "home")] + probs[("h2h", "draw")] + probs[("h2h", "away")]
    assert abs(h2h_total - 1.0) < 0.02  # blended of two normalised distributions
    assert probs[("h2h", "home")] > probs[("h2h", "away")]


def test_blend_falls_back_to_elo_prior_when_no_market():
    probs = blend_probabilities(
        home="A", away="B",
        rating_home=2000, rating_away=1500,
        home_advantage=0.0,
        market_odds={},
        weights={"poisson": 0.45, "elo": 0.35, "market": 0.20},
    )
    assert probs[("h2h", "home")] > 0.70  # huge favourite
