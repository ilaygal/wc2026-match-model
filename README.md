# World Cup 2026 Match Prediction Model

A Python pipeline that estimates match-outcome probabilities for FIFA World Cup 2026 fixtures and compares them with bookmaker prices.

For each upcoming match it:

1. **Ingests data from APIs**: fixtures, bookmaker odds, recent team form and news.
2. **Rates teams with Elo**, updated after every result.
3. **Converts odds to implied probabilities**, correcting for the bookmaker margin (overround).
4. **Blends the two signals** (Elo and market consensus) into a final probability per market: match result (1X2) and over/under 2.5 goals.
5. **Flags mispriced odds**, where the model's probability times the decimal odds clears a configurable edge threshold.
6. **Renders a pre-match report** and emails it before kick-off.

The tool is decision support only. It does not place bets.

## How it works

| Stage | Module | What it does |
|---|---|---|
| Ingest | `src/ingest/` | Fixtures and results (football-data.org), odds (The Odds API), form, news RSS |
| Features | `src/features/elo.py` | Elo ratings with configurable K-factor and home advantage |
| Model | `src/model/blend.py` | Margin-corrected implied probabilities, weighted blend with Elo |
| Value | `src/value.py` | Edge = p_model × odds − 1, with minimum edge and minimum probability filters |
| Delivery | `src/delivery/` | Jinja2 report, Gmail delivery |
| Schedule | `.github/workflows/` | GitHub Actions job (currently manual trigger) |

All weights and thresholds live in `config.yml`.

## Tests

```bash
pip install -r requirements.txt
pytest
```

Tests cover the Elo maths, the probability blend, the value filter, and a sanity check on a real fixture (Argentina vs France).

## Run locally

```bash
python -m venv .venv
.venv\Scripts\activate          # PowerShell
pip install -r requirements.txt
cp .env.example .env             # add your own API keys
python -m src.pipeline --dry-run --fixture-id sample
```

The dry run writes a sample report to `data/sample_report.md` without sending email.

## Environment variables

| Variable | Source |
|---|---|
| `FOOTBALL_DATA_API_KEY` | https://www.football-data.org (free tier) |
| `ODDS_API_KEY` | https://the-odds-api.com (free tier) |
| `GMAIL_USER`, `GMAIL_APP_PASSWORD`, `REPORT_TO_EMAIL` | Gmail app password, for report delivery |

## Roadmap

- [x] Phase 1: fixtures and odds ingest, Elo and market blend, emailed report
- [ ] Phase 2: Poisson goal model, news signals
- [ ] Phase 3: Monte Carlo tournament simulation, automatic grading of past predictions, ROI dashboard

## Stack

Python · requests · PyYAML · Jinja2 · pytest · GitHub Actions

Built through AI-assisted development (Claude Code).
