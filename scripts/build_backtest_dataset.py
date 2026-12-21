"""Download, clean and cross-check the backtest data, then save it as CSV.

    python -m scripts.build_backtest_dataset

The CSVs are committed, so this only needs running to rebuild them.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from src.evaluation import dataset
from src.ingest import backtest_sources as sources
from src.pipeline import load_config

EXPECTED_MATCHES = 104


def _report(label: str, matches: pd.DataFrame, reference: pd.DataFrame) -> None:
    problems = dataset.score_mismatches(matches, reference)
    print(f"{label}: {len(matches) - len(problems)} of {len(matches)} final scores agree")
    for line in problems:
        print("  ", line)
    if problems:
        sys.exit("Scores disagree between sources. Nothing was saved.")


def main() -> None:
    load_dotenv()
    cfg = load_config()["backtest"]
    out = Path(cfg["data_dir"])
    urls = cfg["sources"]

    workbook = sources.fetch_odds_workbook(urls["odds_workbook"])
    international = sources.fetch_international_results(urls["international_results"])
    world_cups = international[international["tournament"] == "FIFA World Cup"]
    espn = sources.fetch_espn(urls["espn_scoreboard"], urls["espn_odds"], cfg["first_day"], cfg["last_day"])

    matches = dataset.tidy_matches(workbook["WorldCup2026"])
    matches = dataset.join_espn(matches, [dataset.parse_espn(e, o) for e, o in espn])
    if len(matches) != EXPECTED_MATCHES:
        sys.exit(f"Expected {EXPECTED_MATCHES} matches, found {len(matches)}")
    _report("2026 against international_results", matches, world_cups)

    org = sources.fetch_football_data_org()
    if org is None:
        print("football-data.org check skipped: FOOTBALL_DATA_API_KEY is not set")
    else:
        _report("2026 against football-data.org", matches, dataset.football_data_org_results(org))

    past = pd.concat([
        dataset.tidy_matches(workbook[f"WorldCup{year}"], require_odds=False).assign(tournament=year)
        for year in cfg["baseline_tournaments"]
    ]).sort_values(["date", "home_team"], ignore_index=True)
    _report("Past tournaments against international_results", past, world_cups)

    before = international[
        (international["date"] < str(cfg["first_day"])) & international["home_score"].notna()
    ].copy()
    for side in ("home_team", "away_team"):
        before[side] = before[side].map(dataset.canonical)
    before = before.astype({"home_score": int, "away_score": int})

    out.mkdir(parents=True, exist_ok=True)
    matches.to_csv(out / "matches_2026.csv", index=False, lineterminator="\n")
    past.to_csv(out / "past_world_cups.csv", index=False, lineterminator="\n")
    before[["date", "home_team", "away_team", "home_score", "away_score", "tournament", "neutral"]].to_csv(
        out / "internationals_before_2026.csv.gz", index=False, lineterminator="\n",
        compression={"method": "gzip", "mtime": 0})
    print(f"Corrected 90-minute scores in 2026: {int(matches['score_corrected'].sum())}")
    print(f"Matches with a {cfg['totals_line']} totals line: {int((matches['total_line'] == cfg['totals_line']).sum())}")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
