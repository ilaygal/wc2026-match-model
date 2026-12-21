"""Cleaning rules for the backtest dataset, on small hand-made inputs."""
import pandas as pd
import pytest

from src.evaluation import dataset


def sheet_row(**changes):
    row = {
        "Home": "Spain", "Away": "Argentina", "Date": pd.Timestamp("2026-07-19"), "Time": "20:00:00",
        "HGFT": 1, "AGFT": 0, "HG1st": 0, "AG1st": 0, "HG2nd": 0, "AG2nd": 0,
        "HGET": 1.0, "AGET": 0.0, "HGP": None, "HGP.1": None, "Finished": "Extra time",
        "H-Avg": 2.23, "D-Avg": 2.99, "A-Avg": 3.56, "H-Max": 2.43, "D-Max": 3.15, "A-Max": 3.70,
    }
    row.update(changes)
    return row


def test_ninety_minute_score_ignores_extra_time_goals_in_the_full_time_column():
    # The source lists the 2026 final as 1-0 at full time; the goal came in extra time.
    tidy = dataset.tidy_matches(pd.DataFrame([sheet_row()])).iloc[0]
    assert (tidy.home_90, tidy.away_90) == (0, 0)
    assert (tidy.home_aet, tidy.away_aet) == (1, 0)
    assert tidy.score_corrected


def test_match_decided_in_ninety_minutes_is_left_alone():
    raw = pd.DataFrame([sheet_row(HGFT=2, HG1st=1, HG2nd=1, HGET=None, AGET=None, Finished="90 minutes")])
    tidy = dataset.tidy_matches(raw).iloc[0]
    assert (tidy.home_90, tidy.home_aet, tidy.score_corrected) == (2, 2, False)


def test_team_names_are_mapped_to_the_names_used_by_the_elo_seeds():
    raw = pd.DataFrame([sheet_row(Home="Turkey", Away="D.R. Congo")])
    tidy = dataset.tidy_matches(raw).iloc[0]
    assert (tidy.home_team, tidy.away_team) == ("Turkiye", "DR Congo")


def test_missing_odds_are_an_error_not_a_guess():
    with pytest.raises(ValueError, match="odds"):
        dataset.tidy_matches(pd.DataFrame([sheet_row(**{"D-Avg": None})]))


def reference(home_score, away_score, home="Spain", away="Argentina"):
    return pd.DataFrame([{"date": "2026-07-19", "home_team": home, "away_team": away,
                          "home_score": home_score, "away_score": away_score}])


def test_cross_check_accepts_the_same_result_with_teams_listed_the_other_way_round():
    tidy = dataset.tidy_matches(pd.DataFrame([sheet_row()]))
    assert dataset.score_mismatches(tidy, reference(0, 1, "Argentina", "Spain")) == []


def test_cross_check_reports_a_different_score():
    tidy = dataset.tidy_matches(pd.DataFrame([sheet_row()]))
    assert len(dataset.score_mismatches(tidy, reference(2, 0))) == 1


def test_cross_check_reports_a_match_missing_from_the_reference():
    tidy = dataset.tidy_matches(pd.DataFrame([sheet_row()]))
    assert len(dataset.score_mismatches(tidy, reference(1, 0, "Spain", "France"))) == 1


def test_cross_check_tells_two_meetings_of_the_same_teams_apart_by_date():
    tidy = dataset.tidy_matches(pd.DataFrame([sheet_row()]))
    earlier = reference(3, 3).assign(date="2026-06-15")
    assert dataset.score_mismatches(tidy, pd.concat([earlier, reference(1, 0)])) == []


def price(decimal):
    return {"decimal": decimal}


def espn_event(home="Spain", away="Argentina", line="2.5"):
    event = {
        "id": "1", "date": "2026-07-19T19:00Z", "season": {"slug": "final"},
        "competitions": [{"competitors": [
            {"homeAway": "home", "team": {"displayName": home}},
            {"homeAway": "away", "team": {"displayName": away}},
        ]}],
    }

    def side(opening, closing):
        return {"open": {"moneyLine": price(opening)}, "close": {"moneyLine": price(closing)}}

    totals = {"over": price(2.30), "under": price(1.62), "draw": price(3.05), "total": {"american": line}}
    odds = {"items": [
        {"provider": {"name": "Bet 365"}},
        {"provider": {"name": "DraftKings"}, "open": totals, "close": totals,
         "homeTeamOdds": side(2.2, 2.3), "awayTeamOdds": side(3.6, 3.7)},
    ]}
    return event, odds


def test_espn_row_uses_draftkings_closing_prices():
    row = dataset.parse_espn(*espn_event())
    assert (row["total_line"], row["over_price"], row["under_price"]) == (2.5, 2.30, 1.62)
    assert (row["dk_close_home"], row["dk_close_draw"], row["dk_close_away"]) == (2.3, 3.05, 3.7)
    assert (row["kickoff_utc"], row["stage"]) == ("2026-07-19T19:00:00Z", "final")


def test_joining_espn_swaps_sides_when_the_sources_disagree_on_home_team():
    tidy = dataset.tidy_matches(pd.DataFrame([sheet_row()]))
    joined = dataset.join_espn(tidy, [dataset.parse_espn(*espn_event("Argentina", "Spain"))]).iloc[0]
    assert (joined.home_team, joined.dk_close_home, joined.dk_close_away) == ("Spain", 3.7, 2.3)


def test_joining_espn_fails_loudly_when_a_match_has_no_partner():
    tidy = dataset.tidy_matches(pd.DataFrame([sheet_row()]))
    with pytest.raises(ValueError, match="Spain"):
        dataset.join_espn(tidy, [dataset.parse_espn(*espn_event("France", "Spain"))])


def test_football_data_org_scores_leave_out_the_shootout():
    raw = {"homeTeam": {"name": "Switzerland"}, "awayTeam": {"name": "Colombia"},
           "utcDate": "2026-07-07T20:00:00Z", "status": "FINISHED",
           "score": {"duration": "PENALTY_SHOOTOUT", "fullTime": {"home": 4, "away": 3},
                     "regularTime": {"home": 0, "away": 0}, "extraTime": {"home": 0, "away": 0},
                     "penalties": {"home": 4, "away": 3}}}
    row = dataset.football_data_org_results([raw]).iloc[0]
    assert (row.home_team, row.home_score, row.away_score) == ("Switzerland", 0, 0)


def test_football_data_org_skips_matches_that_have_not_finished():
    raw = {"homeTeam": {"name": "A"}, "awayTeam": {"name": "B"}, "utcDate": "2026-07-07T20:00:00Z",
           "status": "TIMED", "score": {"duration": "REGULAR", "fullTime": {"home": None, "away": None}}}
    assert dataset.football_data_org_results([raw]).empty
