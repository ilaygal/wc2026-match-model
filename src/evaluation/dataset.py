"""Clean, cross-check and join the raw sources behind the backtest.

Nothing here touches the network; downloads live in src/ingest/backtest_sources.py.
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import pandas as pd

BOOKMAKER = "DraftKings"
MAX_DATE_GAP_DAYS = 2  # sources disagree on the calendar day of late kick-offs

# Every source spells some teams its own way. Values are the names used in
# data/elo_initial.json, or a plain spelling for teams that file leaves out.
TEAM_NAMES = {
    "United States": "USA",
    "Turkey": "Turkiye", "Türkiye": "Turkiye",
    "Czechia": "Czech Republic",
    "Korea Republic": "South Korea",
    "IR Iran": "Iran",
    "Cape Verde Islands": "Cape Verde",
    "Bosnia & Herzegovina": "Bosnia and Herzegovina",
    "Bosnia-Herzegovina": "Bosnia and Herzegovina",
    "D.R. Congo": "DR Congo", "Congo DR": "DR Congo",
    "Curaçao": "Curacao",
    "Côte d'Ivoire": "Ivory Coast",
}

ODDS_COLUMNS = {
    "H-Avg": "avg_home", "D-Avg": "avg_draw", "A-Avg": "avg_away",
    "H-Max": "max_home", "D-Max": "max_draw", "A-Max": "max_away",
}


def canonical(team: str) -> str:
    return TEAM_NAMES.get(team, team)


def tidy_matches(sheet: pd.DataFrame, require_odds: bool = True) -> pd.DataFrame:
    """Turn one football-data.co.uk World Cup sheet into one clean row per match.

    1X2 and totals bets settle on the score after 90 minutes. The sheet's
    full-time column sometimes includes an extra-time or shootout goal, so the
    90-minute score is rebuilt from the two halves. `score_corrected` marks the
    rows where that changed something.
    """
    home_90 = (sheet["HG1st"] + sheet["HG2nd"]).astype(int)
    away_90 = (sheet["AG1st"] + sheet["AG2nd"]).astype(int)
    out = pd.DataFrame({
        "date": pd.to_datetime(sheet["Date"]).dt.strftime("%Y-%m-%d"),
        "home_team": sheet["Home"].map(canonical),
        "away_team": sheet["Away"].map(canonical),
        "home_90": home_90,
        "away_90": away_90,
        "home_aet": home_90 + sheet["HGET"].astype(float).fillna(0).astype(int),
        "away_aet": away_90 + sheet["AGET"].astype(float).fillna(0).astype(int),
        "decided_in": sheet["Finished"].str.lower(),
        "score_corrected": (home_90 != sheet["HGFT"]) | (away_90 != sheet["AGFT"]),
    })
    if require_odds:
        odds = sheet[list(ODDS_COLUMNS)].apply(pd.to_numeric, errors="coerce")
        bad = odds.isna().any(axis=1) | (odds <= 1).any(axis=1)
        if bad.any():
            raise ValueError(f"missing or impossible odds in {int(bad.sum())} matches")
        out = pd.concat([out, odds.rename(columns=ODDS_COLUMNS)], axis=1)
    return out.reset_index(drop=True)


def score_mismatches(matches: pd.DataFrame, reference: pd.DataFrame) -> list[str]:
    """Compare final scores (extra time included, shootout excluded) with an
    independent source. Returns one line per match that differs or is missing."""
    lookup: dict[frozenset, list[tuple[pd.Timestamp, dict[str, int]]]] = {}
    for r in reference.itertuples():
        home, away = canonical(r.home_team), canonical(r.away_team)
        lookup.setdefault(frozenset((home, away)), []).append(
            (pd.Timestamp(r.date), {home: int(r.home_score), away: int(r.away_score)}))
    problems = []
    for m in matches.itertuples():
        ours = {m.home_team: int(m.home_aet), m.away_team: int(m.away_aet)}
        candidates = [
            score for day, score in lookup.get(frozenset(ours), [])
            if abs((day - pd.Timestamp(m.date)).days) <= MAX_DATE_GAP_DAYS
        ]
        if not candidates:
            problems.append(f"{m.date} {m.home_team} v {m.away_team}: not in the reference")
        elif ours not in candidates:
            problems.append(f"{m.date} {m.home_team} v {m.away_team}: {ours} against {candidates[0]}")
    return problems


def parse_espn(event: dict[str, Any], odds: dict[str, Any]) -> dict[str, Any]:
    """Pull kick-off, stage and one bookmaker's prices out of ESPN's JSON."""
    teams = {c["homeAway"]: canonical(c["team"]["displayName"])
             for c in event["competitions"][0]["competitors"]}
    book = next(i for i in odds["items"] if i["provider"]["name"] == BOOKMAKER)
    close = book["close"]
    row = {
        "home_team": teams["home"], "away_team": teams["away"],
        "kickoff_utc": pd.Timestamp(event["date"]).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "stage": event["season"]["slug"],
        "total_line": float(close["total"]["american"]),
        "over_price": close["over"]["decimal"], "under_price": close["under"]["decimal"],
    }
    for moment in ("open", "close"):
        row[f"dk_{moment}_home"] = book["homeTeamOdds"][moment]["moneyLine"]["decimal"]
        row[f"dk_{moment}_draw"] = book[moment]["draw"]["decimal"]
        row[f"dk_{moment}_away"] = book["awayTeamOdds"][moment]["moneyLine"]["decimal"]
    return row


def _swap_sides(row: dict[str, Any]) -> dict[str, Any]:
    out = dict(row)
    for a, b in (("home_team", "away_team"), ("dk_open_home", "dk_open_away"),
                 ("dk_close_home", "dk_close_away")):
        out[a], out[b] = row[b], row[a]
    return out


def join_espn(matches: pd.DataFrame, espn_rows: Iterable[dict[str, Any]]) -> pd.DataFrame:
    """Attach ESPN data to each match, in kick-off order."""
    by_teams: dict[tuple[str, str], dict[str, Any]] = {}
    for row in espn_rows:
        for version in (row, _swap_sides(row)):
            by_teams.setdefault((version["home_team"], version["away_team"]), version)
    keys = list(zip(matches["home_team"], matches["away_team"]))
    missing = [f"{h} v {a}" for h, a in keys if (h, a) not in by_teams]
    if missing:
        raise ValueError(f"no ESPN match for: {', '.join(missing)}")
    extra = pd.DataFrame([by_teams[k] for k in keys]).drop(columns=["home_team", "away_team"])
    joined = pd.concat([matches.reset_index(drop=True), extra], axis=1)
    return joined.sort_values(["kickoff_utc", "home_team"], ignore_index=True)


def football_data_org_results(raw_matches: Iterable[dict[str, Any]]) -> pd.DataFrame:
    """Final scores from football-data.org, without shootout goals, in the shape
    `score_mismatches` expects."""
    rows = []
    for m in raw_matches:
        if m.get("status") not in ("FINISHED", "AWARDED"):
            continue
        score = m["score"]
        if score.get("duration", "REGULAR") == "REGULAR":
            home, away = score["fullTime"]["home"], score["fullTime"]["away"]
        else:
            home, away = (score["regularTime"][s] + score["extraTime"][s] for s in ("home", "away"))
        rows.append({"date": m["utcDate"][:10], "home_team": m["homeTeam"]["name"],
                     "away_team": m["awayTeam"]["name"], "home_score": home, "away_score": away})
    return pd.DataFrame(rows, columns=["date", "home_team", "away_team", "home_score", "away_score"])
