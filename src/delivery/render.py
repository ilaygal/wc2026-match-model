"""Render pre-match report from Jinja2 template."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from jinja2 import Environment, BaseLoader


# ── plain-language labels ────────────────────────────────────────────────────
def _bet_label(market: str, selection: str, home: str, away: str) -> str:
    if market == "h2h":
        return {"home": f"{home} wins", "away": f"{away} wins", "draw": "Draw"}.get(selection, selection)
    if market == "totals":
        return {"over_2.5": "Over 2.5 goals", "under_2.5": "Under 2.5 goals"}.get(selection, selection)
    if market == "btts":
        return {"btts_yes": "Both teams score", "btts_no": "Not both teams score"}.get(selection, selection)
    return f"{market}: {selection}"


def _winner_line(p_home: float, p_draw: float, p_away: float, home: str, away: str) -> str:
    best_p = max(p_home, p_draw, p_away)
    if best_p == p_home:
        return f"{home} wins  ({p_home*100:.0f}%)"
    if best_p == p_away:
        return f"{away} wins  ({p_away*100:.0f}%)"
    return f"Draw  ({p_draw*100:.0f}%)"


def _combo_line(bets, home: str, away: str) -> str:
    """Suggest a 2-leg combo if 2+ medium/high bets exist."""
    good = [b for b in bets if b.confidence in ("medium", "high")][:2]
    if len(good) < 2:
        return ""
    labels = [_bet_label(b.market, b.selection, home, away) for b in good]
    combo_odds = round(good[0].decimal_odds * good[1].decimal_odds, 2)
    return f"Combo: {labels[0]}  +  {labels[1]}  → @{combo_odds:.2f} combined"


TEMPLATE = """\
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
⚽  {{ home_team }} vs {{ away_team }}
    {{ stage|upper }}  |  {{ kickoff_local }}{% if venue %}
    📍 {{ venue }}{% endif %}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
🧠 MODEL PREDICTION
   Most likely outcome: {{ winner_line }}

   Result chances:
   ✅ {{ home_team }} wins:  {{ "%.0f" % (p_home*100) }}%
   🤝 Draw:                  {{ "%.0f" % (p_draw*100) }}%
   ✅ {{ away_team }} wins:  {{ "%.0f" % (p_away*100) }}%

   Goals:
   ⚽ Over 2.5 goals:       {{ "%.0f" % (p_over*100) }}%
   ⚽ Under 2.5 goals:      {{ "%.0f" % ((1-p_over)*100) }}%
   🔵 Both teams score:     {{ "%.0f" % (p_btts*100) }}%

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📊 ALL BETTING OPTIONS  (odds = best price found; verify on Winner)
{{ all_markets_table }}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{% if bets %}
⭐ RECOMMENDED BETS  (model finds real edge over bookmaker price)
{% for b in bets %}
   {{ loop.index }}. BET: {{ "%-30s" % bet_label(b.market, b.selection) }}
      Price: @{{ "%.2f" % b.decimal_odds }}  |  Model says: {{ "%.0f" % (b.p_model*100) }}%  |  Edge: +{{ "%.0f" % (b.edge*100) }}%
{% endfor %}
{% if combo_line %}
🔗 COMBO (higher payout, higher risk):
   {{ combo_line }}
{% endif %}
{% else %}
⛔ NO STRONG EDGE FOUND — model not confident enough to recommend a bet.
   If you want to bet anyway, best guess is: {{ winner_line }}
{% endif %}
{% if commentary %}
📰 NEWS & INTEL
{{ commentary }}
{% endif %}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
💡 HOW TO INTERPRET:
   "Edge +12%" = model thinks this bet pays 12% more than the risk is worth
   Combo = multiply both odds together for combined payout

💰 BANKROLL: 1 unit = ₪{{ unit_ils }}.  Max {{ max_units }} units per bet.

📲 TO LOG: reply to this email:
   bet: <what you bet> @<odds> ₪<amount>
   E.g.:  bet: {{ home_team }} wins @{{ "%.2f" % example_odds }} ₪{{ unit_ils * 2 }}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""


def _all_markets_table(probs: dict, odds: dict, home: str, away: str) -> str:
    """Render every available market as a readable table."""
    MARKET_ORDER = [
        ("h2h", "home"), ("h2h", "draw"), ("h2h", "away"),
        ("totals", "over_2.5"), ("totals", "under_2.5"),
        ("btts", "btts_yes"), ("btts", "btts_no"),
    ]
    lines = []
    for key in MARKET_ORDER:
        market, selection = key
        label = _bet_label(market, selection, home, away)
        p = probs.get(key, 0.0)
        price = odds.get(key)
        if price:
            implied = 1 / price * 100
            lines.append(
                f"   {label:<32}  @{price:>5.2f}  "
                f"(model {p*100:>3.0f}%  /  bookie implies {implied:>3.0f}%)"
            )
        elif p > 0:
            lines.append(
                f"   {label:<32}  no price  "
                f"(model {p*100:>3.0f}%)"
            )
    return "\n".join(lines) if lines else "   (no odds data)"


def render_report(ctx: dict[str, Any]) -> str:
    home = ctx["home_team"]
    away = ctx["away_team"]

    ctx["winner_line"] = _winner_line(
        ctx["p_home"], ctx["p_draw"], ctx["p_away"], home, away
    )
    ctx["combo_line"] = _combo_line(ctx.get("bets", []), home, away)
    ctx["all_markets_table"] = _all_markets_table(
        ctx.get("probs", {}), ctx.get("odds_dict", {}), home, away
    )

    def bet_label(market: str, selection: str) -> str:
        return _bet_label(market, selection, home, away)

    env = Environment(loader=BaseLoader(), trim_blocks=True, lstrip_blocks=False)
    env.globals["bet_label"] = bet_label
    tpl = env.from_string(TEMPLATE)
    return tpl.render(**ctx)


def build_subject(home: str, away: str, top_bet) -> str:
    home_code = home[:3].upper()
    away_code = away[:3].upper()
    if top_bet is None:
        return f"[WC] {home_code} vs {away_code} — no value today"
    label = _bet_label(top_bet.market, top_bet.selection, home, away)
    return (
        f"[WC] {home_code} vs {away_code} — {label} @{top_bet.decimal_odds:.2f}"
    )


def write_sample(report: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report, encoding="utf-8")
