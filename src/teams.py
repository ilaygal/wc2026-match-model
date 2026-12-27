"""One spelling per national team.

football-data.org, The Odds API, ESPN and football-data.co.uk all spell some
teams differently. Ratings, fixture IDs and the backtest go through `canonical`
so the sources line up.
"""
from __future__ import annotations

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


def canonical(team: str) -> str:
    return TEAM_NAMES.get(team, team)
