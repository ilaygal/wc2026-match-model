"""Sending a report: ratings are loaded, and the forecast is saved before kick-off."""
import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

from src import pipeline, tracking
from src.features import store

ROOT = Path(__file__).parents[1]
KICKOFF = datetime(2026, 6, 15, 19, 0, tzinfo=timezone.utc)


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = yaml.safe_load((ROOT / "config.yml").read_text(encoding="utf-8"))
    config["elo"]["initial_ratings_file"] = str(ROOT / "data/elo_initial.json")
    return config


@pytest.fixture
def sent(monkeypatch):
    emails = []
    monkeypatch.setattr(pipeline.email_mod, "send", lambda subject, body: emails.append(subject))
    return emails


def add_fixture(conn, kickoff):
    iso = kickoff.isoformat().replace("+00:00", "Z")
    store.upsert_fixture(conn, {"id": "ESP-HAI", "home_team": "Spain", "away_team": "Haiti", "kickoff_utc": iso,
                                "stage": "group_stage"})
    for selection, price in (("home", 1.30), ("draw", 5.50), ("away", 11.0)):
        store.insert_odds(conn, {"fixture_id": "ESP-HAI", "market": "h2h", "selection": selection,
                                 "decimal_odds": price, "bookmaker": "x", "fetched_at": iso})
    return conn.execute("SELECT * FROM fixtures").fetchone()


def logged(cfg):
    path = Path(cfg["predictions_log"])
    return list(csv.DictReader(path.open(encoding="utf-8"))) if path.exists() else []


def test_a_brand_new_database_still_uses_the_real_ratings(cfg):
    with store.connect() as conn:
        add_fixture(conn, KICKOFF)
        probs, _, _ = pipeline._bets_for_fixture(conn, "ESP-HAI", "Spain", "Haiti", KICKOFF.isoformat(), cfg)
    assert probs[("h2h", "home")] > 0.7


def test_report_saves_every_probability_with_its_odds_and_ratings(cfg, sent):
    with store.connect() as conn:
        fx = add_fixture(conn, KICKOFF)
        pipeline.send_report(conn, fx, cfg, now=KICKOFF - timedelta(minutes=30))
    rows = logged(cfg)
    assert sent and len(rows) == 7
    home = next(r for r in rows if (r["market"], r["selection"]) == ("h2h", "home"))
    assert float(home["odds"]) == 1.30 and float(home["elo_home"]) > float(home["elo_away"])
    assert home["predicted_at_utc"] < home["kickoff_utc"]
    over = next(r for r in rows if r["selection"] == "over_2.5")
    assert over["odds"] == "" and over["flagged"] == "False"


def test_forecast_is_saved_even_when_the_email_fails(cfg, monkeypatch):
    def broken(subject, body):
        raise RuntimeError("smtp down")
    monkeypatch.setattr(pipeline.email_mod, "send", broken)
    with store.connect() as conn:
        fx = add_fixture(conn, KICKOFF)
        with pytest.raises(RuntimeError):
            pipeline.send_report(conn, fx, cfg, now=KICKOFF - timedelta(minutes=30))
    assert len(logged(cfg)) == 7


def test_nothing_is_logged_once_the_match_has_started(cfg, sent):
    with store.connect() as conn:
        fx = add_fixture(conn, KICKOFF)
        pipeline.send_report(conn, fx, cfg, now=KICKOFF)
    assert logged(cfg) == []


def test_second_report_adds_rows_under_the_same_header(cfg, sent):
    with store.connect() as conn:
        fx = add_fixture(conn, KICKOFF)
        for minutes in (180, 30):
            pipeline.send_report(conn, fx, cfg, now=KICKOFF - timedelta(minutes=minutes))
    rows = logged(cfg)
    assert len(rows) == 14 and len({r["predicted_at_utc"] for r in rows}) == 2


def test_fire_reports_only_the_match_in_its_window(cfg, sent, monkeypatch):
    monkeypatch.setattr(pipeline.ingest_fixtures, "sync", lambda conn: 0)
    monkeypatch.setattr(pipeline.ingest_odds, "sync", lambda conn: 0)
    with store.connect() as conn:
        add_fixture(conn, datetime.now(timezone.utc) + timedelta(minutes=30))
    pipeline.cmd_fire(cfg)
    assert len(sent) == 1 and len(logged(cfg)) == 7
