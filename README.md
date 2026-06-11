# wc2026-betting

Decision-support tool for FIFA World Cup 2026 betting. Emails a pre-match report per fixture: model probabilities, value bets vs. bookmaker odds, news flags, suggested unit stake.

**Not a profit guarantee.** Bankroll discipline matters more than model quality.

## Phase status

- [x] **Phase 1 (group stage MVP)** — fixtures + odds ingest, Elo+market model, Gmail digest, manual Sheet logging.
- [ ] Phase 2 — Poisson layer, news RSS, LLM commentary, IMAP reply parser.
- [ ] Phase 3 — Monte Carlo outrights, post-match auto-grading, ROI dashboard.

## Quickstart (local dry run)

```bash
python -m venv .venv
.venv\Scripts\activate          # PowerShell
pip install -r requirements.txt
cp .env.example .env             # fill in API keys, Gmail app password
python -m src.pipeline --dry-run --fixture-id sample
```

Sample report writes to `data/sample_report.md`. Open it; if it reads well, run without `--dry-run` to email yourself.

## Environment variables

| Var | Source |
|---|---|
| `FOOTBALL_DATA_API_KEY` | https://www.football-data.org/client/register (free) |
| `ODDS_API_KEY` | https://the-odds-api.com (500 req/mo free) |
| `GMAIL_USER` | your Gmail address |
| `GMAIL_APP_PASSWORD` | https://myaccount.google.com/apppasswords (needs 2FA) |
| `REPORT_TO_EMAIL` | where digests go (usually same as GMAIL_USER) |
| `ANTHROPIC_API_KEY` | Phase 2+ only |

## Scheduling

GitHub Actions cron in `.github/workflows/`. The `pre_match_digest.yml` workflow runs every 15 min and only fires when a fixture is exactly 3h or 30min away (Europe/Jerusalem clock).

## Layout

See `docs/plan.md` (mirrored from the originating spec).
