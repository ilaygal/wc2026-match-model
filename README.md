# World Cup 2026 Match Prediction Model

A Python pipeline that estimates match-outcome probabilities for FIFA World Cup 2026 fixtures and compares them with bookmaker prices.

For each upcoming match it:

1. **Ingests data from APIs**: fixtures, bookmaker odds, recent team form and news.
2. **Rates teams with Elo**, starting from ratings built on every men's international since 1872 and updated after every finished match.
3. **Converts odds to implied probabilities**, correcting for the bookmaker margin (overround).
4. **Blends the two signals** (Elo and market consensus) into a final probability per market: match result (1X2) and over/under 2.5 goals.
5. **Flags mispriced odds**, where the model's probability times the decimal odds clears a configurable edge threshold.
6. **Logs the forecast** to `data/predictions_log.csv` before kick-off, then **emails a pre-match report**.

The tool is decision support only. It does not place bets.

## Results: did it beat the market?

**No.** I backtested all 104 World Cup 2026 matches after the tournament. Each match was forecast using only results known before kick-off, with the ratings, weights and thresholds committed on 11 June 2026, before the first match. The model did not run live during the tournament, so this is a reconstruction, not a track record.

Match result (home, draw or away after 90 minutes), 104 matches:

| Predictor | Log loss | Brier score | Accuracy |
|---|---|---|---|
| Market only (bookmaker odds, margin removed) | **0.844** | **0.499** | **63.5%** |
| Blend: the model, 64% Elo and 36% market | 0.901 | 0.528 | 62.5% |
| Elo only | 0.980 | 0.563 | 60.6% |
| Naive (outcome rates at the 2014 to 2022 World Cups) | 1.086 | 0.657 | 44.2% |

Lower log loss and Brier score are better.

![Metric comparison](docs/img/metric_comparison.png)

- **Adding Elo to the odds made the forecast worse.** Match by match, the blend's log loss was 0.057 higher than the market's (95% interval 0.005 to 0.108). Every Elo share I tried in hindsight was worse than 0%.
- **Elo alone was overconfident.** Outcomes it gave about 86% happened 67% of the time.
- **The value bets were a coin toss.** The rule flagged 98 bets in 75 of the 104 matches. They returned **-1.7%** at average odds, with a 95% interval of -25% to +23%. 1X2 bets made 11.4% over 52 bets and over/under bets lost 16.6% over 46, and neither result is distinguishable from zero. The model expected about +20%.
- **Over/under 2.5 goals** could only be scored on the 83 matches with a 2.5 line. No predictor did much better than always saying 50/50.

![Cumulative ROI of flagged bets](docs/img/cumulative_roi.png)

**Limitations.** This is one tournament of 104 matches, so a handful of different results would change the numbers. The odds are near-closing averages: the pipeline would have seen slightly earlier prices, and nobody can actually bet at the average. The June ratings were typed by hand, and 10 of the 48 teams had none. Two scores in the source counted extra-time goals as 90-minute goals, the final among them. I corrected both and checked every score against a second source.

**What the backtest led me to fix:** ratings are now built from match history, so no team is missing one. Elo updates after every match. Team names line up across data sources. Every forecast is saved before kick-off. The table above still describes the June version. With the new ratings the blend improves to 0.893 log loss, which is still behind the market.

**Still to do:** start from the market and make any other signal earn its weight on past tournaments.

The full analysis, including calibration and robustness checks, is in [`notebooks/backtest.ipynb`](notebooks/backtest.ipynb). The data is in [`data/backtest/`](data/backtest/), and can be rebuilt with `python -m scripts.build_backtest_dataset`. The live ratings are rebuilt with `python -m scripts.build_elo_ratings`.

## How it works

| Stage | Module | What it does |
|---|---|---|
| Ingest | `src/ingest/` | Fixtures and results (football-data.org), odds (The Odds API), form, news RSS |
| Features | `src/features/elo.py` | Elo ratings with configurable K-factor and home advantage |
| Model | `src/model/blend.py` | Margin-corrected implied probabilities, weighted blend with Elo |
| Tournament | `src/model/tournament.py` | Monte Carlo simulation: all group matches, official tie-breaks and the official 32-team bracket |
| Value | `src/value.py` | Edge = p_model × odds − 1, with minimum edge and minimum probability filters |
| Evaluation | `src/evaluation/` | Backtest dataset, walk-forward forecasts, metrics and charts |
| Tracking | `src/tracking.py` | Saves every forecast before kick-off |
| Delivery | `src/delivery/` | Jinja2 report, Gmail delivery |
| Schedule | `.github/workflows/` | GitHub Actions job (currently manual trigger) |

All weights and thresholds live in `config.yml`.

## Tests

```bash
pip install -r requirements-backtest.txt
pytest
```

Tests cover the Elo maths, the probability blend, the value filter, a sanity check on a real fixture (Argentina vs France), team names and ratings, the prediction log, and the backtest. Another test feeds the real group scores to the tournament simulator and checks that every knockout tie up to the final comes out right. One test replays the whole tournament through the live code and checks that it produces the same ratings as the backtest.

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
- [x] Post-tournament backtest of all 104 matches (see Results)
- [x] Monte Carlo tournament simulation
- [ ] Phase 3: automatic grading of past predictions, ROI dashboard

## Stack

Python · pandas · NumPy · Matplotlib · Jupyter · requests · PyYAML · Jinja2 · pytest · GitHub Actions

Built through AI-assisted development (Claude Code).
