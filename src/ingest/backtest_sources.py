"""Download the raw sources behind the World Cup 2026 backtest.

Three of the four need no key. football-data.org is used as an extra check when
FOOTBALL_DATA_API_KEY is set, and skipped otherwise.
"""
from __future__ import annotations

import io
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from typing import Any

import pandas as pd
import requests

from . import fixtures

TIMEOUT = 30
WORKERS = 4  # stay polite to public endpoints


def _get(url: str, **kwargs) -> requests.Response:
    r = requests.get(url, timeout=TIMEOUT, **kwargs)
    r.raise_for_status()
    return r


def fetch_odds_workbook(url: str) -> dict[str, pd.DataFrame]:
    """football-data.co.uk World Cup workbook: results and 1X2 odds, one sheet per tournament."""
    return pd.read_excel(io.BytesIO(_get(url).content), sheet_name=None)


def fetch_international_results(url: str) -> pd.DataFrame:
    """Every men's international since 1872 (CC0)."""
    return pd.read_csv(io.BytesIO(_get(url).content))


def fetch_espn(scoreboard_url: str, odds_url: str, first_day: date, last_day: date,
               ) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """(event, odds) for every match between two dates.

    These are the JSON endpoints behind ESPN's own site. They are public but
    undocumented, so they may change or disappear; the committed CSV does not
    depend on them.
    """
    days = [first_day + timedelta(n) for n in range((last_day - first_day).days + 1)]
    with ThreadPoolExecutor(WORKERS) as pool:
        boards = pool.map(lambda d: _get(scoreboard_url, params={"dates": f"{d:%Y%m%d}"}).json(), days)
        events = {e["id"]: e for board in boards for e in board.get("events", [])}
        odds = pool.map(lambda i: _get(odds_url.format(event_id=i)).json(), events)
        return list(zip(events.values(), odds))


def fetch_football_data_org() -> list[dict[str, Any]] | None:
    """All World Cup matches, or None when no API key is configured."""
    if not os.environ.get("FOOTBALL_DATA_API_KEY"):
        return None
    return fixtures.fetch_matches()
