from src.features.elo import (
    expected_score, three_way_probabilities, goal_diff_multiplier, update_after_match
)


def test_expected_score_symmetric():
    assert abs(expected_score(1800, 1800) - 0.5) < 1e-9


def test_expected_score_favorite_above_half():
    assert expected_score(2000, 1800) > 0.7


def test_three_way_sums_to_one():
    p = three_way_probabilities(2000, 1800)
    assert abs(sum(p.values()) - 1.0) < 1e-9
    assert p["home"] > p["away"]


def test_three_way_equal_strength_has_max_draw():
    p_eq = three_way_probabilities(1800, 1800)
    p_un = three_way_probabilities(2000, 1500)
    assert p_eq["draw"] > p_un["draw"]


def test_goal_diff_multiplier_steps():
    assert goal_diff_multiplier(1) == 1.0
    assert goal_diff_multiplier(2) == 1.5
    assert goal_diff_multiplier(3) == (11 + 3) / 8.0


def test_update_after_match_zero_sum():
    rh, ra = update_after_match(1800, 1800, 2, 1)
    assert abs((rh - 1800) + (ra - 1800)) < 1e-9
    assert rh > 1800  # winner gains
