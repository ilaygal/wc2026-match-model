"""Unit tests for the evaluation metrics. Expected values are worked out by hand."""
import math

import numpy as np
import pytest

from src.evaluation import metrics

PERFECT = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
UNIFORM = np.full((2, 3), 1 / 3)
OUTCOMES = np.array([0, 2])


def test_log_loss_is_mean_negative_log_of_probability_given_to_the_outcome():
    probs = np.array([[0.5, 0.3, 0.2], [0.1, 0.1, 0.8]])
    expected = -(math.log(0.5) + math.log(0.8)) / 2
    assert metrics.log_loss(probs, OUTCOMES) == pytest.approx(expected)


def test_log_loss_of_uniform_forecast_is_log_of_class_count():
    assert metrics.log_loss(UNIFORM, OUTCOMES) == pytest.approx(math.log(3))


def test_log_loss_stays_finite_when_the_outcome_was_given_zero_probability():
    probs = np.array([[0.0, 0.5, 0.5]])
    assert math.isfinite(metrics.log_loss(probs, np.array([0])))


def test_brier_score_sums_squared_error_over_classes():
    probs = np.array([[0.5, 0.3, 0.2]])
    expected = (0.5 - 1) ** 2 + 0.3**2 + 0.2**2
    assert metrics.brier_score(probs, np.array([0])) == pytest.approx(expected)


def test_brier_score_is_zero_for_a_perfect_forecast():
    assert metrics.brier_score(PERFECT, OUTCOMES) == pytest.approx(0.0)


def test_accuracy_counts_matches_where_the_top_pick_happened():
    probs = np.array([[0.6, 0.2, 0.2], [0.6, 0.2, 0.2]])
    assert metrics.accuracy(probs, OUTCOMES) == pytest.approx(0.5)


@pytest.mark.parametrize("bad", [
    np.array([[0.5, 0.5, 0.5]]),
    np.array([[1.2, -0.1, -0.1]]),
    np.array([[np.nan, 0.5, 0.5]]),
])
def test_invalid_probabilities_are_rejected(bad):
    with pytest.raises(ValueError):
        metrics.log_loss(bad, np.array([0]))


def test_mismatched_lengths_are_rejected():
    with pytest.raises(ValueError):
        metrics.brier_score(UNIFORM, np.array([0]))


def test_reliability_table_groups_forecasts_and_reports_observed_rate():
    # Every class probability is one forecast: 0.8 and 0.7 happened, the rest did not.
    probs = np.array([[0.8, 0.2], [0.3, 0.7]])
    table = metrics.reliability_table(probs, np.array([0, 1]), edges=[0.0, 0.5, 1.0])
    low, high = table[0], table[1]
    assert (low["n"], high["n"]) == (2, 2)
    assert low["mean_predicted"] == pytest.approx(0.25)
    assert low["observed_rate"] == pytest.approx(0.0)
    assert high["mean_predicted"] == pytest.approx(0.75)
    assert high["observed_rate"] == pytest.approx(1.0)


def test_reliability_table_puts_probability_one_in_the_last_bucket():
    table = metrics.reliability_table(PERFECT, OUTCOMES, edges=[0.0, 0.5, 1.0])
    assert table[1]["n"] == 2


def test_reliability_table_leaves_out_empty_buckets():
    table = metrics.reliability_table(UNIFORM, OUTCOMES, edges=[0.0, 0.5, 1.0])
    assert [row["n"] for row in table] == [6]


def test_expected_calibration_error_weights_gaps_by_bucket_size():
    probs = np.array([[0.8, 0.2], [0.3, 0.7]])
    got = metrics.expected_calibration_error(probs, np.array([0, 1]), edges=[0.0, 0.5, 1.0])
    assert got == pytest.approx(0.25)


def test_wilson_interval_matches_a_published_value():
    # 8 successes out of 10, 95 percent: (0.490, 0.943).
    low, high = metrics.wilson_interval(8, 10)
    assert low == pytest.approx(0.490, abs=1e-3)
    assert high == pytest.approx(0.943, abs=1e-3)


def test_settle_bets_pays_odds_minus_one_on_a_win_and_loses_the_stake():
    profit = metrics.settle_flat_stakes(odds=[2.5, 3.0], won=[True, False])
    assert list(profit) == pytest.approx([1.5, -1.0])


def test_betting_summary_reports_count_hit_rate_and_roi():
    summary = metrics.betting_summary(odds=[2.5, 3.0, 2.0, 2.0], won=[True, False, False, True])
    assert summary["bets"] == 4
    assert summary["hit_rate"] == pytest.approx(0.5)
    assert summary["profit"] == pytest.approx(0.5)
    assert summary["roi"] == pytest.approx(0.125)


def test_betting_summary_with_no_bets_has_no_roi():
    summary = metrics.betting_summary(odds=[], won=[])
    assert summary["bets"] == 0
    assert math.isnan(summary["roi"]) and math.isnan(summary["hit_rate"])


def test_cluster_bootstrap_is_reproducible_and_brackets_the_mean():
    values = np.arange(20, dtype=float)
    first = metrics.cluster_bootstrap_ci(values, clusters=range(20), n_boot=500, seed=1)
    again = metrics.cluster_bootstrap_ci(values, clusters=range(20), n_boot=500, seed=1)
    assert first == again
    assert first[0] < values.mean() < first[1]


def test_cluster_bootstrap_keeps_bets_on_the_same_match_together():
    # Two matches whose bets cancel out inside each match: every resample averages zero.
    low, high = metrics.cluster_bootstrap_ci(
        [1.0, -1.0, 5.0, -5.0], clusters=["a", "a", "b", "b"], n_boot=200, seed=1)
    assert low == pytest.approx(0.0) and high == pytest.approx(0.0)
