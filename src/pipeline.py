"""End-to-end pipeline orchestrator.

Two entry modes:

    python -m src.pipeline --sync-only
        Refresh fixtures + odds caches. Does not email.

    python -m src.pipeline --dry-run
        Build a sample report for one synthetic fixture. Writes to
        data/sample_report.md. Does not email. Works with zero API keys.

    python -m src.pipeline --fire
        Look for fixtures kicking off in 3h or 30min (per config offsets)
        and send a digest per matching fixture.
"""
from __future__ import annotations

import argparse
import io
import os
import sys

# Force UTF-8 on Windows consoles so ─ ═ ₪ render without crashing.
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytz
import yaml
from dotenv import load_dotenv

from .delivery import email as email_mod
from .delivery.render import build_subject, render_report, write_sample
from .features import elo, store
from .features.elo import get_or_default
from .ingest import fixtures as ingest_fixtures
from .ingest import odds as ingest_odds
from .model.blend import blend_probabilities
from .value import find_value


CONFIG_PATH = Path("config.yml")


def load_config() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def _kickoff_local(iso_utc: str, tz_name: str) -> str:
    dt = datetime.fromisoformat(iso_utc.replace("Z", "+00:00"))
    local = dt.astimezone(pytz.timezone(tz_name))
    return local.strftime("%a %d %b %H:%M %Z")


def _bets_for_fixture(conn, fx_id: str, home: str, away: str, cfg: dict) -> tuple:
    r_home = get_or_default(conn, home)
    r_away = get_or_default(conn, away)
    odds_map = store.latest_odds(conn, fx_id)
    probs = blend_probabilities(
        home=home, away=away,
        rating_home=r_home, rating_away=r_away,
        home_advantage=0.0,
        market_odds=odds_map,
        weights=cfg["blend"],
    )
    bets = find_value(
        probabilities=probs,
        odds=odds_map,
        min_edge=cfg["value"]["min_edge"],
        min_probability=cfg["value"]["min_probability"],
    )
    return probs, bets, odds_map


def _build_context(home: str, away: str, kickoff_iso: str, venue: str | None,
                   stage: str | None, probs: dict, bets: list, cfg: dict,
                   odds_dict: dict | None = None) -> dict:
    return {
        "home_team": home,
        "away_team": away,
        "kickoff_local": _kickoff_local(kickoff_iso, cfg["timezone"]),
        "venue": venue,
        "stage": stage or "match",
        "p_home": probs.get(("h2h", "home"), 0.0),
        "p_draw": probs.get(("h2h", "draw"), 0.0),
        "p_away": probs.get(("h2h", "away"), 0.0),
        "p_over": probs.get(("totals", "over_2.5"), 0.0),
        "p_btts": probs.get(("btts", "btts_yes"), 0.0),
        "bets": bets,
        "probs": probs,
        "odds_dict": odds_dict or {},
        "commentary": "",  # Phase 2: LLM fills this
        "unit_ils": cfg["bankroll"]["unit_ils"],
        "max_units": cfg["bankroll"]["max_units_per_pick"],
        "example_odds": (bets[0].decimal_odds if bets else 2.00),
    }


def cmd_dry_run(cfg: dict) -> None:
    """Synthesize a fixture + odds entirely in memory and render a sample."""
    with store.connect() as conn:
        elo.seed_from_file(conn, Path(cfg["elo"]["initial_ratings_file"]))
        # Fake a Brazil vs Argentina fixture in 3h.
        kickoff = (datetime.now(timezone.utc) + timedelta(hours=3)).isoformat()
        fx_id = "BRA-ARG-sample"
        store.upsert_fixture(conn, {
            "id": fx_id, "home_team": "Brazil", "away_team": "Argentina",
            "kickoff_utc": kickoff, "venue": "MetLife Stadium, NJ",
            "stage": "group", "status": "scheduled", "raw": {},
        })
        # Fake bookmaker odds.
        now = datetime.now(timezone.utc).isoformat()
        sample_odds = [
            ("h2h", "home", 3.40), ("h2h", "draw", 3.20), ("h2h", "away", 2.10),
            ("totals", "over_2.5", 1.85), ("totals", "under_2.5", 1.95),
            ("btts", "btts_yes", 1.70), ("btts", "btts_no", 2.10),
        ]
        for market, sel, price in sample_odds:
            store.insert_odds(conn, {
                "fixture_id": fx_id, "market": market, "selection": sel,
                "decimal_odds": price, "bookmaker": "sample", "fetched_at": now,
            })
        probs, bets, odds_map = _bets_for_fixture(conn, fx_id, "Brazil", "Argentina", cfg)
        ctx = _build_context("Brazil", "Argentina", kickoff,
                             "MetLife Stadium, NJ", "group", probs, bets, cfg, odds_map)
        report = render_report(ctx)
        out_path = Path("data/sample_report.md")
        write_sample(report, out_path)
        subject = build_subject("Brazil", "Argentina", bets[0] if bets else None)
        print(f"Subject: {subject}")
        print(f"Sample written: {out_path}")
        print("---")
        print(report)


def cmd_sync(cfg: dict) -> None:
    with store.connect() as conn:
        elo.seed_from_file(conn, Path(cfg["elo"]["initial_ratings_file"]))
        n_fx = ingest_fixtures.sync(conn)
        n_odds = ingest_odds.sync(conn)
        print(f"Fixtures synced: {n_fx}, odds rows: {n_odds}")


def cmd_fire_one(cfg: dict, fixture_id: str) -> None:
    """Force-send digest for a specific fixture ID, ignoring time window."""
    with store.connect() as conn:
        elo.seed_from_file(conn, Path(cfg["elo"]["initial_ratings_file"]))
        fx = conn.execute("SELECT * FROM fixtures WHERE id = ?", (fixture_id,)).fetchone()
        if not fx:
            print(f"Fixture not found: {fixture_id}")
            return
        probs, bets, odds_map = _bets_for_fixture(
            conn, fx["id"], fx["home_team"], fx["away_team"], cfg
        )
        ctx = _build_context(
            fx["home_team"], fx["away_team"], fx["kickoff_utc"],
            fx["venue"], fx["stage"], probs, bets, cfg, odds_map,
        )
        body = render_report(ctx)
        subject = build_subject(fx["home_team"], fx["away_team"], bets[0] if bets else None)
        email_mod.send(subject, body)
        print(f"Sent: {subject}")


def cmd_fire(cfg: dict) -> None:
    """Find fixtures kicking off near an offset window and email digests."""
    offsets = cfg["digest_offsets_min"]
    window_min = 7  # +/- 7min around each offset = covers 15-min cron cadence
    now_utc = datetime.now(timezone.utc)
    target_windows = [
        (now_utc + timedelta(minutes=o - window_min),
         now_utc + timedelta(minutes=o + window_min)) for o in offsets
    ]
    with store.connect() as conn:
        # Make sure caches are fresh before firing.
        ingest_fixtures.sync(conn)
        ingest_odds.sync(conn)
        rows = conn.execute(
            "SELECT * FROM fixtures WHERE status = 'scheduled' ORDER BY kickoff_utc"
        ).fetchall()
        for fx in rows:
            ko = datetime.fromisoformat(fx["kickoff_utc"].replace("Z", "+00:00"))
            if not any(lo <= ko <= hi for lo, hi in target_windows):
                continue
            probs, bets, odds_map = _bets_for_fixture(
                conn, fx["id"], fx["home_team"], fx["away_team"], cfg
            )
            ctx = _build_context(
                fx["home_team"], fx["away_team"], fx["kickoff_utc"],
                fx["venue"], fx["stage"], probs, bets, cfg, odds_map,
            )
            body = render_report(ctx)
            subject = build_subject(fx["home_team"], fx["away_team"], bets[0] if bets else None)  # noqa
            email_mod.send(subject, body)
            print(f"Sent: {subject}")


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(prog="src.pipeline")
    parser.add_argument("--dry-run", action="store_true", help="Render synthetic sample, no API or email")
    parser.add_argument("--sync-only", action="store_true", help="Refresh fixtures + odds, no email")
    parser.add_argument("--fire", action="store_true", help="Send digests for fixtures matching offset windows")
    parser.add_argument("--fixture-id", help="Force-send digest for this fixture ID, ignoring time window")
    args = parser.parse_args(argv)
    cfg = load_config()

    if args.dry_run:
        cmd_dry_run(cfg)
    elif args.sync_only:
        cmd_sync(cfg)
    elif args.fixture_id:
        cmd_fire_one(cfg, args.fixture_id)
    elif args.fire:
        cmd_fire(cfg)
    else:
        parser.print_help()
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
