from src.value import find_value


def test_value_detected_positive_edge():
    probs = {("h2h", "home"): 0.55}
    odds = {("h2h", "home"): 2.00}  # implied 0.50, model 0.55 -> edge 0.10
    bets = find_value(probs, odds, min_edge=0.05, min_probability=0.15)
    assert len(bets) == 1
    assert bets[0].edge > 0.09


def test_no_value_when_edge_below_threshold():
    probs = {("h2h", "home"): 0.52}
    odds = {("h2h", "home"): 2.00}  # edge 0.04
    assert find_value(probs, odds, min_edge=0.05) == []


def test_low_probability_rejected_even_with_edge():
    probs = {("h2h", "home"): 0.10}
    odds = {("h2h", "home"): 12.00}  # edge 0.20 but prob too low
    assert find_value(probs, odds, min_probability=0.15) == []


def test_sorted_by_edge_descending():
    probs = {
        ("h2h", "home"): 0.55,
        ("totals", "over_2.5"): 0.60,
    }
    odds = {
        ("h2h", "home"): 2.00,    # edge 0.10
        ("totals", "over_2.5"): 1.90,  # edge 0.14
    }
    bets = find_value(probs, odds)
    assert bets[0].market == "totals"
    assert bets[1].market == "h2h"
