"""SQLite cache for fixtures, odds, and Elo state.

One file at data/wc.sqlite. Tables are deliberately denormalised — we read more
than we write and the dataset is tiny (~104 fixtures).
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

DB_PATH = Path("data/wc.sqlite")

SCHEMA = """
CREATE TABLE IF NOT EXISTS fixtures (
    id            TEXT PRIMARY KEY,           -- e.g. "BRA-ARG-2026-06-21"
    home_team     TEXT NOT NULL,
    away_team     TEXT NOT NULL,
    kickoff_utc   TEXT NOT NULL,              -- ISO 8601
    venue         TEXT,
    stage         TEXT,                       -- "group" | "r32" | "r16" | ...
    status        TEXT DEFAULT 'scheduled',   -- scheduled | in_play | finished
    score_home    INTEGER,                    -- final score with extra time, without shootout
    score_away    INTEGER,
    raw_json      TEXT                        -- original API payload for debugging
);

CREATE TABLE IF NOT EXISTS odds (
    fixture_id    TEXT NOT NULL,
    market        TEXT NOT NULL,              -- "h2h" | "totals" | "btts"
    selection     TEXT NOT NULL,              -- "home" | "draw" | "away" | "over_2.5" | "btts_yes"
    decimal_odds  REAL NOT NULL,
    bookmaker     TEXT NOT NULL,
    fetched_at    TEXT NOT NULL,
    PRIMARY KEY (fixture_id, market, selection, bookmaker, fetched_at)
);

CREATE TABLE IF NOT EXISTS elo (
    team          TEXT PRIMARY KEY,
    rating        REAL NOT NULL,
    updated_at    TEXT NOT NULL
);
"""


@contextmanager
def connect(db_path: Path = DB_PATH) -> Iterator[sqlite3.Connection]:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        conn.executescript(SCHEMA)
        yield conn
        conn.commit()
    finally:
        conn.close()


def upsert_fixture(conn: sqlite3.Connection, fx: dict[str, Any]) -> None:
    conn.execute(
        """INSERT INTO fixtures (id, home_team, away_team, kickoff_utc, venue, stage, status,
                                 score_home, score_away, raw_json)
           VALUES (:id, :home_team, :away_team, :kickoff_utc, :venue, :stage, :status,
                   :score_home, :score_away, :raw_json)
           ON CONFLICT(id) DO UPDATE SET
             kickoff_utc = excluded.kickoff_utc,
             venue       = excluded.venue,
             stage       = excluded.stage,
             status      = excluded.status,
             score_home  = excluded.score_home,
             score_away  = excluded.score_away,
             raw_json    = excluded.raw_json""",
        {
            "id": fx["id"],
            "home_team": fx["home_team"],
            "away_team": fx["away_team"],
            "kickoff_utc": fx["kickoff_utc"],
            "venue": fx.get("venue"),
            "stage": fx.get("stage"),
            "status": fx.get("status", "scheduled"),
            "score_home": fx.get("score_home"),
            "score_away": fx.get("score_away"),
            "raw_json": json.dumps(fx.get("raw", {})),
        },
    )


def insert_odds(conn: sqlite3.Connection, row: dict[str, Any]) -> None:
    conn.execute(
        """INSERT OR IGNORE INTO odds
           (fixture_id, market, selection, decimal_odds, bookmaker, fetched_at)
           VALUES (:fixture_id, :market, :selection, :decimal_odds, :bookmaker, :fetched_at)""",
        row,
    )


def latest_odds(conn: sqlite3.Connection, fixture_id: str) -> dict[tuple[str, str], float]:
    """Return {(market, selection): avg_decimal_odds} across bookmakers, latest snapshot."""
    rows = conn.execute(
        """SELECT market, selection, AVG(decimal_odds) AS avg_odds
           FROM odds
           WHERE fixture_id = ?
             AND fetched_at = (SELECT MAX(fetched_at) FROM odds WHERE fixture_id = ?)
           GROUP BY market, selection""",
        (fixture_id, fixture_id),
    ).fetchall()
    return {(r["market"], r["selection"]): r["avg_odds"] for r in rows}


def get_fixture(conn: sqlite3.Connection, fixture_id: str) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM fixtures WHERE id = ?", (fixture_id,)).fetchone()


def finished_fixtures(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    """Matches with a final score, oldest first."""
    return conn.execute(
        """SELECT * FROM fixtures
           WHERE status = 'finished' AND score_home IS NOT NULL AND score_away IS NOT NULL
           ORDER BY kickoff_utc, id"""
    ).fetchall()


def clear_elo(conn: sqlite3.Connection) -> None:
    conn.execute("DELETE FROM elo")


def get_elo(conn: sqlite3.Connection, team: str) -> float | None:
    row = conn.execute("SELECT rating FROM elo WHERE team = ?", (team,)).fetchone()
    return row["rating"] if row else None


def set_elo(conn: sqlite3.Connection, team: str, rating: float, updated_at: str) -> None:
    conn.execute(
        """INSERT INTO elo (team, rating, updated_at) VALUES (?, ?, ?)
           ON CONFLICT(team) DO UPDATE SET rating = excluded.rating, updated_at = excluded.updated_at""",
        (team, rating, updated_at),
    )
