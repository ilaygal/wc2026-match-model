# Backtest data

Rebuild with `python -m scripts.build_backtest_dataset`.

| File | Contents | Source |
|---|---|---|
| `matches_2026.csv` | All 104 World Cup 2026 matches: scores, 1X2 odds, totals prices | football-data.co.uk (scores, 1X2), ESPN (kick-off, stage, totals) |
| `past_world_cups.csv` | 192 matches from 2014, 2018 and 2022, used for the naive baseline | football-data.co.uk |
| `internationals_before_2026.csv.gz` | Men's internationals up to 10 June 2026, used for the live ratings and one sensitivity check | [international_results](https://github.com/martj42/international_results) (CC0) |
| `elo_seeds_2026-06-11.json` | The project's ratings as committed before the first kick-off. The backtest uses these | This repo, commit f8a7689 |
| `predictions_2026.csv`, `value_bets_2026.csv` | Forecasts and flagged bets, written by the notebook | `notebooks/backtest.ipynb` |

## Columns in `matches_2026.csv`

| Column | Meaning |
|---|---|
| `date` | Match date as listed by the source (UK time) |
| `home_90`, `away_90` | Score after 90 minutes. 1X2 and totals bets settle on this |
| `home_aet`, `away_aet` | Score including extra time, excluding the shootout. Elo updates use this |
| `score_corrected` | True where the source's full-time column wrongly included a later goal |
| `avg_*`, `max_*` | Average and best 1X2 price across bookmakers |
| `total_line`, `over_price`, `under_price` | DraftKings main totals line and its closing prices |
| `dk_open_*`, `dk_close_*` | DraftKings opening and closing 1X2 prices, used to check the timing of `avg_*` |

## Checks and known issues

- Every final score agrees with international_results, which is maintained separately.
- Two 2026 scores were corrected (Switzerland v Colombia and the final). The
  source's own half-time and second-half goals show both were 0-0 after 90 minutes.
- The source does not say when its 1X2 odds were collected. They sit much closer
  to DraftKings closing prices than to opening prices, so they are treated as
  near-closing.
- The main totals line was 2.5 in 83 of 104 matches. The other 21 have no
  over/under 2.5 price here and are left out of that part of the evaluation.
- The ESPN endpoints are public but undocumented and may stop working.
- Odds belong to their publishers. No explicit reuse licence was found for the
  football-data.co.uk or ESPN data.
