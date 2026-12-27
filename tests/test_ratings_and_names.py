"""Team names, starting ratings and the Elo replay the live pipeline relies on."""
import csv
import json
from pathlib import Path

import pandas as pd
import pytest

from src.evaluation import backtest
from src.features import elo, store
from src.ingest.fixtures import _short, final_score, normalise
from src.ingest.odds import _fixture_id_for

ROOT = Path(__file__).parents[1]
SEEDS = {"A": 1800, "B": 1700}


@pytest.fixture
def conn(tmp_path):
    with store.connect(tmp_path / "wc.sqlite") as c:
        yield c


@pytest.fixture
def cfg(tmp_path):
    path = tmp_path / "seeds.json"
    path.write_text(json.dumps(SEEDS), encoding="utf-8")
    return {"elo": {"k_factor": 60, "initial_ratings_file": str(path)}}


def api_match(home, away, kickoff, score=None, status=None):
    full = {"home": score[0], "away": score[1]} if score else {"home": None, "away": None}
    return {"homeTeam": {"name": home}, "awayTeam": {"name": away}, "utcDate": kickoff,
            "status": status or ("FINISHED" if score else "TIMED"),
            "score": {"duration": "REGULAR", "fullTime": full}}


def add(conn, *args, **kwargs):
    store.upsert_fixture(conn, normalise(api_match(*args, **kwargs)))


# ── names ────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("results_name, odds_name", [
    ("United States", "USA"), ("Cape Verde Islands", "Cape Verde"), ("Congo DR", "DR Congo"),
    ("Turkey", "Türkiye"), ("Czechia", "Czech Republic"), ("IR Iran", "Iran"),
    ("Korea Republic", "South Korea"), ("Côte d'Ivoire", "Ivory Coast"),
    ("Bosnia-Herzegovina", "Bosnia & Herzegovina"), ("Curaçao", "Curacao"),
])
def test_both_apis_give_a_match_the_same_id(results_name, odds_name):
    fixture = normalise(api_match(results_name, "Spain", "2026-06-15T19:00:00Z"))
    event = {"home_team": odds_name, "away_team": "Spain", "commence_time": "2026-06-15T19:00:00Z"}
    assert fixture["id"] == _fixture_id_for(event)


def finalists():
    with open(ROOT / "data/backtest/matches_2026.csv", encoding="utf-8") as f:
        return sorted({row[side] for row in csv.DictReader(f) for side in ("home_team", "away_team")})


def test_every_finalist_has_its_own_code():
    assert len({_short(team) for team in finalists()}) == 48


def test_every_finalist_has_a_starting_rating():
    ratings = json.loads((ROOT / "data/elo_initial.json").read_text(encoding="utf-8"))
    assert [team for team in finalists() if team not in ratings] == []


def test_rating_lookup_understands_api_spellings(conn):
    store.set_elo(conn, "Turkiye", 1900, "now")
    assert elo.get_or_default(conn, "Turkey") == 1900


# ── scores ───────────────────────────────────────────────────────────────────

def test_final_score_of_a_normal_match():
    assert final_score(api_match("A", "B", "2026-06-15T19:00:00Z", (2, 1))) == (2, 1)


def test_final_score_counts_extra_time_but_not_the_shootout():
    raw = api_match("A", "B", "2026-07-07T20:00:00Z", (5, 4))
    raw["score"].update(duration="PENALTY_SHOOTOUT", regularTime={"home": 0, "away": 0},
                        extraTime={"home": 1, "away": 1}, penalties={"home": 4, "away": 3})
    assert final_score(raw) == (1, 1)


@pytest.mark.parametrize("parts", [{}, {"regularTime": {"home": None, "away": None}, "extraTime": {"home": 0, "away": 0}}])
def test_shootout_without_a_breakdown_is_kept_but_has_no_score(conn, parts):
    raw = api_match("A", "B", "2026-07-07T20:00:00Z", (5, 4))
    raw["score"].update(duration="PENALTY_SHOOTOUT", **parts)
    store.upsert_fixture(conn, normalise(raw))
    row = conn.execute("SELECT status, score_home, score_away FROM fixtures").fetchone()
    assert tuple(row) == ("finished", None, None)


def test_unfinished_match_has_no_final_score():
    live = api_match("A", "B", "2026-06-15T19:00:00Z", (1, 0), status="IN_PLAY")
    assert final_score(live) == (None, None)


def test_syncing_again_after_the_match_fills_in_the_score(conn):
    add(conn, "A", "B", "2026-06-15T19:00:00Z")
    add(conn, "A", "B", "2026-06-15T19:00:00Z", (2, 0))
    row = conn.execute("SELECT status, score_home, score_away FROM fixtures").fetchone()
    assert tuple(row) == ("finished", 2, 0)


# ── replay ───────────────────────────────────────────────────────────────────

def test_finished_matches_move_the_ratings(conn, cfg):
    add(conn, "A", "B", "2026-06-15T19:00:00Z", (2, 0))
    elo.refresh_ratings(conn, cfg)
    expected = elo.update_after_match(1800, 1700, 2, 0, k=60)
    assert (store.get_elo(conn, "A"), store.get_elo(conn, "B")) == pytest.approx(expected)


def test_refreshing_twice_changes_nothing_even_for_unrated_teams(conn, cfg):
    add(conn, "A", "Nowhere", "2026-06-15T19:00:00Z", (0, 3))
    elo.refresh_ratings(conn, cfg)
    first = (store.get_elo(conn, "A"), store.get_elo(conn, "Nowhere"))
    elo.refresh_ratings(conn, cfg)
    assert (store.get_elo(conn, "A"), store.get_elo(conn, "Nowhere")) == first


def test_a_match_never_sees_its_own_result_or_later_ones(conn, cfg):
    add(conn, "A", "B", "2026-06-15T19:00:00Z", (5, 0))
    add(conn, "A", "B", "2026-06-20T19:00:00Z", (5, 0))
    elo.refresh_ratings(conn, cfg, before="2026-06-15T19:00:00Z")
    assert store.get_elo(conn, "A") == 1800


def test_scheduled_matches_are_ignored(conn, cfg):
    add(conn, "A", "B", "2026-06-15T19:00:00Z")
    elo.refresh_ratings(conn, cfg)
    assert store.get_elo(conn, "A") == 1800


def test_live_replay_gives_the_same_ratings_as_the_backtest(conn):
    """The whole tournament through the live code path, against the walk-forward engine."""
    seeds_file = ROOT / "data/backtest/elo_seeds_2026-06-11.json"
    seeds = {t: r for t, r in json.loads(seeds_file.read_text(encoding="utf-8")).items() if t[0] != "_"}
    matches = pd.read_csv(ROOT / "data/backtest/matches_2026.csv")
    for m in matches.itertuples():
        add(conn, m.home_team, m.away_team, m.kickoff_utc, (m.home_aet, m.away_aet))
    expected = backtest.prematch_ratings(matches, seeds, k=60, home_advantage=0, default=1500, hours_until_known=3)
    cfg = {"elo": {"k_factor": 60, "initial_ratings_file": str(seeds_file)}}
    for i in [0, 20, 50, 71, 90, 103]:
        m = matches.loc[i]
        elo.refresh_ratings(conn, cfg, before=m.kickoff_utc)
        live = [elo.get_or_default(conn, m.home_team), elo.get_or_default(conn, m.away_team)]
        assert live == pytest.approx(expected.loc[i].tolist())
