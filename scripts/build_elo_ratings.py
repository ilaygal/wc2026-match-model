"""Build data/elo_initial.json from match history.

    python -m scripts.build_elo_ratings

Replays every men's international up to 10 June 2026 (saved in data/backtest/)
and keeps the teams that took part in the 2026 World Cup cycle. Needs no internet.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.evaluation.backtest import ratings_from_history
from src.pipeline import load_config

HOSTS = {"Canada", "Mexico", "USA"}  # qualified automatically, so absent from qualifying
CYCLE_START = "2023-09-01"


def main() -> None:
    cfg = load_config()
    history = pd.read_csv(Path(cfg["backtest"]["data_dir"]) / "internationals_before_2026.csv.gz")
    ratings = ratings_from_history(history, cfg["elo"]["history"])

    qualifying = history[(history["tournament"] == "FIFA World Cup qualification") & (history["date"] >= CYCLE_START)]
    teams = set(qualifying["home_team"]) | set(qualifying["away_team"]) | HOSTS
    table = {
        "_comment": "Elo ratings on 10 June 2026, the day before the World Cup. "
                    "Built by scripts/build_elo_ratings.py; do not edit by hand.",
        **{team: round(ratings[team]) for team in sorted(teams, key=lambda t: (-ratings[t], t))},
    }
    out = Path(cfg["elo"]["initial_ratings_file"])
    out.write_text(json.dumps(table, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(teams)} teams saved to {out}")


if __name__ == "__main__":
    main()
