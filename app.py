"""
WC 2026 Betting Assistant — local web UI.
Run: python app.py  → opens at http://localhost:5050
"""
from __future__ import annotations

import json
import threading
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import yaml
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template_string, request

from src.features import elo as elo_mod
from src.features import store
from src.features.elo import get_or_default
from src.ingest import fixtures as ingest_fixtures
from src.ingest import odds as ingest_odds
from src.ingest.news import fetch_team_news
from src.ingest.form import fetch_team_wc_stats
from src.model.blend import blend_probabilities
from src.model.scores import top_scores
from src.model.tournament import simulate_tournament
from src.value import find_value
from src.delivery import email as email_mod
from src.delivery.render import build_subject, render_report

load_dotenv()
app = Flask(__name__)
cfg = yaml.safe_load(Path("config.yml").read_text())

# ── helpers ─────────────────────────────────────────────────────────────────

def _analyse(fx_id: str) -> dict:
    with store.connect() as conn:
        elo_mod.seed_from_file(conn, Path(cfg["elo"]["initial_ratings_file"]))
        fx = conn.execute("SELECT * FROM fixtures WHERE id=?", (fx_id,)).fetchone()
        if not fx:
            return {"error": "Fixture not found"}
        home, away = fx["home_team"], fx["away_team"]
        odds = store.latest_odds(conn, fx_id)
        probs = blend_probabilities(
            home, away,
            get_or_default(conn, home), get_or_default(conn, away),
            0.0, odds, cfg["blend"],
        )
        bets = find_value(probs, odds, cfg["value"]["min_edge"], cfg["value"]["min_probability"])

        # Build all-markets table
        MARKETS = [
            (("h2h", "home"), home + " wins"),
            (("h2h", "draw"), "Draw"),
            (("h2h", "away"), away + " wins"),
            (("totals", "over_2.5"), "Over 2.5 goals"),
            (("totals", "under_2.5"), "Under 2.5 goals"),
            (("btts", "btts_yes"), "Both teams score"),
        ]
        all_markets = []
        for key, label in MARKETS:
            p = probs.get(key, 0.0)
            price = odds.get(key)
            bookie_pct = round(100 / price) if price else None
            has_edge = any(b.market == key[0] and b.selection == key[1] for b in bets)
            all_markets.append({
                "label": label,
                "model_pct": round(p * 100),
                "price": round(price, 2) if price else None,
                "bookie_pct": bookie_pct,
                "has_edge": has_edge,
            })

        recommended = [
            {
                "label": _bet_label(b.market, b.selection, home, away),
                "price": round(b.decimal_odds, 2),
                "model_pct": round(b.p_model * 100),
                "edge_pct": round(b.edge * 100),
                "confidence": b.confidence,
            }
            for b in bets
        ]

        combo = None
        good = [b for b in bets if b.confidence in ("medium", "high")][:2]
        if len(good) == 2:
            combo_label = (
                _bet_label(good[0].market, good[0].selection, home, away)
                + " + "
                + _bet_label(good[1].market, good[1].selection, home, away)
            )
            combo = {
                "label": combo_label,
                "price": round(good[0].decimal_odds * good[1].decimal_odds, 2),
            }

        # Determine best guess winner
        ph, pd, pa = probs.get(("h2h","home"),0), probs.get(("h2h","draw"),0), probs.get(("h2h","away"),0)
        if ph >= pd and ph >= pa:
            winner_guess = f"{home} wins ({ph*100:.0f}%)"
        elif pa >= ph and pa >= pd:
            winner_guess = f"{away} wins ({pa*100:.0f}%)"
        else:
            winner_guess = f"Draw ({pd*100:.0f}%)"

        # Elo ratings (inside same connection)
        elo_home = round(get_or_default(conn, home))
        elo_away = round(get_or_default(conn, away))

        # Score prediction
        predicted_scores = top_scores(elo_home, elo_away, home_advantage=0.0, n=5)

    # Fetch form + news in parallel OUTSIDE the DB connection (avoids timeout holding lock)
    with ThreadPoolExecutor(max_workers=3) as ex:
        fut_hf   = ex.submit(fetch_team_wc_stats, home)
        fut_af   = ex.submit(fetch_team_wc_stats, away)
        fut_news = ex.submit(fetch_team_news, home, away, 6)
        try:
            home_form = fut_hf.result(timeout=12)
        except Exception:
            home_form = {"played": 0, "form": "unavailable", "matches": []}
        try:
            away_form = fut_af.result(timeout=12)
        except Exception:
            away_form = {"played": 0, "form": "unavailable", "matches": []}
        try:
            news = fut_news.result(timeout=12)
        except Exception:
            news = []

    return {
            "fixture_id": fx_id,
            "home": home,
            "away": away,
            "kickoff": fx["kickoff_utc"],
            "venue": fx["venue"],
            "stage": fx["stage"],
            "winner_guess": winner_guess,
            "p_home": round(ph * 100),
            "p_draw": round(pd * 100),
            "p_away": round(pa * 100),
            "p_over": round(probs.get(("totals","over_2.5"),0) * 100),
            "p_btts": round(probs.get(("btts","btts_yes"),0) * 100),
            "all_markets": all_markets,
            "recommended": recommended,
            "combo": combo,
            "elo_home": elo_home,
            "elo_away": elo_away,
            "predicted_scores": predicted_scores,
            "form_home": home_form,
            "form_away": away_form,
            "news": news,
        }


def _bet_label(market, selection, home, away):
    if market == "h2h":
        return {"home": f"{home} wins", "away": f"{away} wins", "draw": "Draw"}.get(selection, selection)
    if market == "totals":
        return {"over_2.5": "Over 2.5 goals", "under_2.5": "Under 2.5 goals"}.get(selection, selection)
    if market == "btts":
        return {"btts_yes": "Both teams score", "btts_no": "Not both teams score"}.get(selection, selection)
    return f"{market}: {selection}"


def _upcoming_fixtures(limit: int = 20):
    now = datetime.now(timezone.utc).isoformat()
    with store.connect() as conn:
        rows = conn.execute(
            "SELECT * FROM fixtures WHERE status='scheduled' AND home_team != 'TBD' "
            "AND kickoff_utc > ? ORDER BY kickoff_utc LIMIT ?",
            (now, limit),
        ).fetchall()
    return [dict(r) for r in rows]


# ── routes ───────────────────────────────────────────────────────────────────

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>WC 2026 Betting</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800;900&display=swap');
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: 'Inter', 'Segoe UI', sans-serif; background: #060a0f; color: #e2e8f0; min-height: 100vh; }

  /* ── Header ── */
  header {
    background: linear-gradient(135deg, #041510 0%, #07260f 60%, #041510 100%);
    padding: 14px 20px; display: flex; align-items: center; justify-content: space-between;
    border-bottom: 1px solid #16a34a55; box-shadow: 0 2px 24px rgba(22,163,74,.25);
    position: sticky; top: 0; z-index: 50;
  }
  .header-left { display: flex; align-items: center; gap: 10px; }
  header h1 { font-size: 1.25rem; font-weight: 900; letter-spacing: -0.5px; }
  header .sub { font-size: .72rem; color: #4ade80; margin-top: 1px; opacity: .8; }
  .header-right { display: flex; gap: 8px; align-items: center; }
  .btn { padding: 7px 14px; border: none; border-radius: 8px; cursor: pointer;
         font-size: .78rem; font-weight: 700; transition: all .18s; font-family: inherit; }
  .btn-sync  { background: rgba(30,58,95,.9); color: #93c5fd; border: 1px solid #2d5a8e44; }
  .btn-sync:hover { background: #2d5a8e; }
  .btn-tourn { background: rgba(49,33,7,.9); color: #fbbf24; border: 1px solid #7c520044; }
  .btn-tourn:hover { background: #4a3209; }
  .sync-msg { font-size: .72rem; color: #475569; }
  .spinner { display:none; width:13px; height:13px; border:2px solid #1e3a5f;
             border-top-color:#60a5fa; border-radius:50%; animation:spin .7s linear infinite; flex-shrink:0; }
  @keyframes spin { to{transform:rotate(360deg)} }

  /* ── Layout ── */
  .layout { display: flex; height: calc(100vh - 53px); overflow: hidden; }

  /* ── Sidebar (desktop) ── */
  .sidebar { width: 280px; min-width: 260px; background: #090d14; border-right: 1px solid #111c2a;
             overflow-y: auto; padding: 14px 12px; flex-shrink: 0; }
  .sidebar-title { font-size: .65rem; font-weight: 800; color: #334155; text-transform: uppercase;
                   letter-spacing: 1.2px; margin-bottom: 10px; padding: 0 4px; }
  .match-card { background: #0c1520; border: 1px solid #152030; border-radius: 10px;
                padding: 11px 13px; cursor: pointer; margin-bottom: 7px; transition: all .15s; }
  .match-card:hover { border-color: #16a34a66; background: #091a0f; transform: translateX(2px); }
  .match-card.active { border-color: #16a34a; background: #071a0d; box-shadow: 0 0 0 1px #16a34a33, 0 4px 16px rgba(22,163,74,.15); }
  .mc-teams { font-size: .88rem; font-weight: 800; margin-bottom: 3px; line-height: 1.3; }
  .mc-meta  { font-size: .65rem; color: #475569; }
  .mc-time  { font-size: .68rem; color: #38bdf8; margin-top: 3px; font-weight: 700; }

  /* ── Main ── */
  .main { flex: 1; overflow-y: auto; padding: 20px 24px; }

  /* ── Placeholder ── */
  .placeholder { display:flex; flex-direction:column; align-items:center; justify-content:center;
                 height:65vh; color:#1e2d3d; text-align:center; }
  .placeholder .icon { font-size:5rem; margin-bottom:16px; filter: grayscale(.6); }
  .placeholder p { font-size:.95rem; color: #334155; }

  /* ── Section cards ── */
  .section { background: #0a1421; border: 1px solid #111c2e; border-radius: 16px;
             padding: 18px 20px; margin-bottom: 14px; }
  .section-title { font-size: .65rem; font-weight: 800; color: #475569; text-transform: uppercase;
                   letter-spacing: 1.4px; margin-bottom: 14px; display: flex; align-items: center; gap: 6px; }

  /* ── Match header ── */
  .match-header { background: linear-gradient(135deg, #051208 0%, #081e0e 50%, #051208 100%);
                  border: 1px solid #16a34a33; border-radius: 16px; padding: 20px 22px;
                  margin-bottom: 14px; position: relative; overflow: hidden; }
  .match-header::before { content: ''; position: absolute; top: -40px; right: -40px;
    width: 160px; height: 160px; background: radial-gradient(circle, rgba(22,163,74,.12) 0%, transparent 70%); }
  .mh-stage { font-size: .65rem; color: #4ade80; font-weight: 800; text-transform: uppercase;
              letter-spacing: 1.2px; margin-bottom: 8px; }
  .mh-teams { font-size: 1.65rem; font-weight: 900; letter-spacing: -0.5px; margin-bottom: 6px; line-height: 1.2; }
  .mh-meta  { font-size: .78rem; color: #475569; }

  /* ── Pick card ── */
  .pick-card { background: linear-gradient(135deg, #041c0d 0%, #062e14 60%, #041c0d 100%);
               border: 1.5px solid #16a34a; border-radius: 16px; padding: 20px 22px;
               margin-bottom: 14px; position: relative; overflow: hidden; }
  .pick-card::after { content: ''; position: absolute; top: 0; left: 0; right: 0; height: 2px;
    background: linear-gradient(90deg, transparent, #4ade80, transparent); opacity: .6; }
  .pick-label { font-size: .62rem; font-weight: 800; color: #4ade80; text-transform: uppercase;
                letter-spacing: 1.8px; margin-bottom: 10px; display: flex; align-items: center; gap: 6px; }
  .pick-label::before { content: ''; width: 6px; height: 6px; background: #4ade80; border-radius: 50%;
    box-shadow: 0 0 8px #4ade80; animation: pulse 2s infinite; }
  @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:.4} }
  .pick-row { display: flex; align-items: flex-start; justify-content: space-between; gap: 16px; }
  .pick-info { flex: 1; }
  .pick-bet  { font-size: 1.25rem; font-weight: 900; color: #ffffff; margin-bottom: 6px; }
  .pick-odds { font-size: 2.8rem; font-weight: 900; color: #4ade80; line-height: 1; font-variant-numeric: tabular-nums; }
  .pick-why  { font-size: .78rem; color: #6ee7b7; line-height: 1.6; margin-top: 10px; }
  .pick-skip { background: #0d0808; border: 1px solid #2d1515; border-radius: 14px;
               padding: 16px 18px; margin-bottom: 14px; color: #64748b; }

  /* ── Combo ── */
  .combo-card { background: #0f0c04; border: 1px solid #92400e55; border-radius: 12px;
                padding: 14px 16px; margin-top: 12px; }
  .combo-label { font-size: .62rem; color: #f59e0b; font-weight: 800; text-transform: uppercase;
                 letter-spacing: 1.2px; margin-bottom: 6px; }
  .combo-odds { font-size: 1.6rem; font-weight: 900; color: #fbbf24; }
  .combo-note { font-size: .72rem; color: #78350f; margin-top: 4px; }

  /* ── Probs grid ── */
  .probs-grid { display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px; }
  .prob-cell { background: #0c1828; border: 1px solid #152030; border-radius: 12px;
               padding: 12px 6px; text-align: center; transition: border-color .2s; }
  .prob-cell:hover { border-color: #1e3a5f; }
  .pc-label { font-size: .6rem; color: #475569; font-weight: 700; margin-bottom: 6px;
              text-transform: uppercase; letter-spacing: .5px; line-height: 1.3; }
  .pc-pct { font-size: 1.6rem; font-weight: 900; }
  .pc-bar { height: 3px; border-radius: 2px; margin-top: 6px; transition: width .5s; }
  .pct-hi  { color: #4ade80; } .pct-hi  ~ .pc-bar { background: #16a34a; }
  .pct-mid { color: #fbbf24; } .pct-mid ~ .pc-bar { background: #d97706; }
  .pct-lo  { color: #f87171; } .pct-lo  ~ .pc-bar { background: #dc2626; }

  /* ── Scores ── */
  .scores-row { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 6px; }
  .score-pill { border-radius: 12px; padding: 10px 14px; text-align: center; min-width: 76px;
                background: #0c1828; border: 1px solid #152030; transition: all .2s; }
  .score-pill:hover { transform: translateY(-2px); }
  .sp-score { font-size: 1.2rem; font-weight: 900; color: #e2e8f0; }
  .sp-pct   { font-size: .65rem; color: #475569; margin-top: 3px; }
  .sp-top   { background: linear-gradient(135deg, #041c0d 0%, #062e14 100%);
              border-color: #16a34a55; box-shadow: 0 4px 16px rgba(22,163,74,.15); }
  .sp-top .sp-score { color: #4ade80; }
  .sp-top .sp-pct   { color: #6ee7b7; }
  .xg-line { font-size: .72rem; color: #334155; margin-top: 10px; display: flex; gap: 16px; flex-wrap: wrap; }
  .xg-team { color: #475569; } .xg-val { color: #60a5fa; font-weight: 700; }

  /* ── Bets table ── */
  .bets-table { width: 100%; border-collapse: collapse; font-size: .82rem; }
  .bets-table th { text-align: left; padding: 6px 10px; color: #334155; font-size: .62rem;
                   font-weight: 800; text-transform: uppercase; letter-spacing: .8px;
                   border-bottom: 1px solid #111c2e; }
  .bets-table td { padding: 9px 10px; border-bottom: 1px solid #0a1421; vertical-align: middle; }
  .bets-table tr:last-child td { border-bottom: none; }
  .bets-table tr.good-bet { background: rgba(22,163,74,.07); }
  .bets-table tr.good-bet td:first-child { font-weight: 800; color: #4ade80; }
  .bet-price { font-weight: 800; color: #e2e8f0; }
  .good-tag { display: inline-block; background: linear-gradient(135deg, #052e16, #064e1c);
              color: #4ade80; font-size: .58rem; font-weight: 800; padding: 2px 7px;
              border-radius: 5px; border: 1px solid #16a34a55; margin-left: 6px; vertical-align: middle; }
  .verdict-yes { color: #4ade80; font-weight: 800; font-size: .78rem; }
  .verdict-no  { color: #1e2d3d; font-size: .78rem; }
  .btn-email { background: linear-gradient(135deg, #052e16, #064e1c); color: #4ade80;
               border: 1px solid #16a34a55; width: 100%; padding: 13px; font-size: .9rem;
               margin-top: 12px; border-radius: 12px; letter-spacing: .3px; }
  .btn-email:hover { background: linear-gradient(135deg, #064e1c, #0a6624); border-color: #16a34a; }

  /* ── Stats ── */
  .team-cols { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  .team-box  { background: #080f1a; border: 1px solid #111c2e; border-radius: 12px; padding: 14px; }
  .tb-name   { font-size: .88rem; font-weight: 800; margin-bottom: 8px; }
  .elo-badge { display: inline-flex; align-items: baseline; gap: 4px; background: #0c1828;
               border: 1px solid #1e3350; border-radius: 8px; padding: 6px 10px; margin-bottom: 8px; }
  .elo-num   { font-size: 1.5rem; font-weight: 900; color: #60a5fa; }
  .elo-label { font-size: .62rem; color: #334155; }
  .form-dots { display: flex; gap: 4px; flex-wrap: wrap; margin: 8px 0; }
  .fd { width: 24px; height: 24px; border-radius: 6px; font-size: .62rem; font-weight: 900;
        display: flex; align-items: center; justify-content: center; }
  .fd-W { background: #052e16; color: #4ade80; border: 1px solid #16a34a44; }
  .fd-D { background: #1c1a06; color: #fbbf24; border: 1px solid #a1620744; }
  .fd-L { background: #1c0606; color: #f87171; border: 1px solid #991b1b44; }
  .form-stats { font-size: .7rem; color: #334155; margin-top: 4px; }
  .match-log { margin-top: 8px; }
  .ml-row { display: flex; justify-content: space-between; align-items: center;
            padding: 5px 0; border-bottom: 1px solid #0a1421; font-size: .7rem; }
  .ml-row:last-child { border-bottom: none; }
  .ml-opp { color: #64748b; flex: 1; margin: 0 8px; }
  .ml-score { font-weight: 800; padding: 2px 8px; border-radius: 5px; font-size: .68rem; }
  .ms-W { background: #052e16; color: #4ade80; }
  .ms-D { background: #1c1a06; color: #fbbf24; }
  .ms-L { background: #1c0606; color: #f87171; }

  /* ── News ── */
  .news-list { display: flex; flex-direction: column; gap: 10px; }
  .news-card { background: #080f1a; border: 1px solid #111c2e; border-radius: 12px; padding: 12px 14px;
               transition: border-color .2s; }
  .news-card:hover { border-color: #1e3a5f; }
  .nc-title a { color: #60a5fa; font-weight: 700; font-size: .85rem; text-decoration: none; line-height: 1.4; }
  .nc-title a:hover { color: #93c5fd; }
  .nc-meta { font-size: .64rem; color: #334155; margin: 4px 0; }
  .nc-summary { font-size: .76rem; color: #475569; line-height: 1.55; margin-top: 4px; }

  /* ── Modal ── */
  .modal-bg { display:none; position:fixed; inset:0; background:rgba(0,0,0,.8); backdrop-filter:blur(4px);
              z-index:100; align-items:center; justify-content:center; }
  .modal-bg.open { display:flex; }
  .modal { background: #0a1421; border: 1px solid #111c2e; border-radius: 20px;
           padding: 24px 28px; max-width: 600px; width: 92%; max-height: 85vh; overflow-y:auto; }
  .modal h2 { font-size: 1rem; font-weight: 900; margin-bottom: 18px; color: #fbbf24; }
  .modal-close { float: right; background: none; border: none; color: #334155;
                 cursor: pointer; font-size: 1.3rem; line-height: 1; }
  .modal-close:hover { color: #64748b; }
  .tourn-row { display:flex; align-items:center; gap:12px; padding:10px 0; border-bottom:1px solid #111c2e; }
  .tourn-row:last-child { border-bottom:none; }
  .tr-rank { font-size:.75rem; color:#334155; width:22px; text-align:center; }
  .tr-team { flex:1; font-weight:800; font-size:.88rem; }
  .tr-bar-bg { width:140px; background:#0c1828; border-radius:4px; height:6px; flex-shrink:0; }
  .tr-bar { height:6px; border-radius:4px; background: linear-gradient(90deg, #16a34a, #4ade80); }
  .tr-pct { font-size:.85rem; font-weight:900; color:#4ade80; width:38px; text-align:right; }
  .scorer-row { display:flex; align-items:center; gap:10px; padding:8px 0; border-bottom:1px solid #111c2e; }
  .scorer-row:last-child { border-bottom:none; }
  .sr-num { font-size:1rem; font-weight:900; color:#fbbf24; width:22px; text-align:center; }
  .sr-info { flex:1; }
  .sr-player { font-weight:800; font-size:.88rem; }
  .sr-team { font-size:.68rem; color:#475569; }
  .sr-xg { font-size:.8rem; color:#60a5fa; font-weight:700; }

  /* ── Toast ── */
  .toast { position:fixed; bottom:20px; right:20px; background:linear-gradient(135deg,#052e16,#064e1c);
           border:1px solid #16a34a55; color:#4ade80; padding:11px 18px; border-radius:10px;
           font-weight:800; font-size:.82rem; display:none; z-index:999;
           box-shadow:0 8px 32px rgba(22,163,74,.3); }

  /* ── MOBILE RESPONSIVE ── */
  @media (max-width: 768px) {
    header { padding: 10px 14px; }
    header h1 { font-size: 1rem; }
    header .sub { display: none; }

    .layout { flex-direction: column; height: auto; overflow: visible; }

    /* Sidebar becomes a horizontal scrolling match strip */
    .sidebar { width: 100%; min-width: unset; max-height: none; border-right: none;
               border-bottom: 1px solid #111c2a; padding: 10px;
               display: flex; flex-direction: column; }
    #matchesGrid { display: flex; gap: 8px; overflow-x: auto; padding-bottom: 6px;
                   scroll-snap-type: x mandatory; }
    #matchesGrid::-webkit-scrollbar { height: 3px; }
    #matchesGrid::-webkit-scrollbar-track { background: transparent; }
    #matchesGrid::-webkit-scrollbar-thumb { background: #1e3a5f; border-radius: 2px; }
    .match-card { min-width: 160px; max-width: 170px; margin-bottom: 0; scroll-snap-align: start; flex-shrink: 0; transform: none !important; }
    .mc-teams { font-size: .8rem; }

    .sidebar-title { display: none; }

    .main { padding: 12px 14px; }
    .mh-teams { font-size: 1.25rem; }
    .probs-grid { grid-template-columns: repeat(3, 1fr); }
    .pc-pct { font-size: 1.35rem; }
    .pick-odds { font-size: 2.2rem; }
    .pick-bet { font-size: 1.1rem; }
    .team-cols { grid-template-columns: 1fr; }
    .scores-row { gap: 6px; }
    .score-pill { min-width: 64px; padding: 8px 10px; }
    .sp-score { font-size: 1.05rem; }
    .tr-bar-bg { width: 80px; }
    .modal { padding: 18px; }
    .bets-table { font-size: .78rem; }
    .bets-table td, .bets-table th { padding: 7px 6px; }
  }

  @media (max-width: 400px) {
    .probs-grid { grid-template-columns: repeat(3, 1fr); gap: 5px; }
    .pc-pct { font-size: 1.1rem; }
    .match-card { min-width: 145px; }
  }
</style>
</head>
<body>

<header>
  <div class="header-left">
    <span style="font-size:1.6rem">&#x26BD;</span>
    <div>
      <h1>World Cup 2026</h1>
      <div class="sub">Betting Intelligence</div>
    </div>
  </div>
  <div class="header-right">
    <div class="spinner" id="syncSpinner"></div>
    <span class="sync-msg" id="syncStatus"></span>
    <button class="btn btn-sync" onclick="syncData()">&#x1F504; Sync</button>
    <button class="btn btn-tourn" onclick="openTournament()">&#x1F3C6; Predict</button>
  </div>
</header>

<div class="layout">
  <!-- Sidebar: match list -->
  <div class="sidebar">
    <div class="sidebar-title">Upcoming Matches</div>
    <div id="matchesGrid"><div style="color:#334155;font-size:.8rem;padding:8px;">Loading…</div></div>
  </div>

  <!-- Main area -->
  <div class="main" id="mainArea">
    <div class="placeholder" id="placeholder">
      <div class="icon">&#x26BD;</div>
      <p>Select a match from the left to see the analysis</p>
    </div>
    <div id="analysis" style="display:none">
      <div id="matchHeader"></div>
      <div id="pickCard"></div>
      <div id="probsSection"></div>
      <div id="scoresSection"></div>
      <div id="betsSection"></div>
      <div id="statsSection"></div>
      <div id="newsSection"></div>
      <button class="btn btn-email" id="emailBtn" onclick="sendEmail()" style="display:none">
        &#x1F4E7; Send full analysis to my email
      </button>
    </div>
  </div>
</div>

<!-- Tournament modal -->
<div class="modal-bg" id="tournModal">
  <div class="modal">
    <button class="modal-close" onclick="closeTournament()">&#x2715;</button>
    <h2>&#x1F3C6; Tournament Prediction — 5,000 simulations</h2>
    <div id="tournContent"><div style="color:#64748b">Loading...</div></div>
  </div>
</div>

<div class="toast" id="toast"></div>

<script>
let currentFixtureId = null;

function pctClass(p) {
  return p >= 50 ? 'pct-hi' : p >= 30 ? 'pct-mid' : 'pct-lo';
}

// ── Sidebar matches ──────────────────────────────────────────────────────────
async function loadMatches() {
  const res = await fetch('/api/fixtures');
  const data = await res.json();
  const grid = document.getElementById('matchesGrid');
  if (!data.length) {
    grid.innerHTML = '<div style="color:#475569;font-size:.8rem;">No fixtures. Click Sync.</div>';
    return;
  }
  grid.innerHTML = data.map(fx => {
    const ko = new Date(fx.kickoff_utc);
    const timeStr = ko.toLocaleString('he-IL', {
      weekday:'short', day:'numeric', month:'short',
      hour:'2-digit', minute:'2-digit', timeZone:'Asia/Jerusalem'
    });
    const safeId = fx.id.replace(/'/g, "\\'");
    return `<div class="match-card" id="card-${fx.id}" onclick="analyse('${safeId}')">
      <div class="mc-teams">${fx.home_team} vs ${fx.away_team}</div>
      <div class="mc-meta">${fx.stage || 'Group Stage'}</div>
      <div class="mc-time">&#x1F550; ${timeStr}</div>
    </div>`;
  }).join('');
}

// ── Main analysis ─────────────────────────────────────────────────────────────
async function analyse(fxId) {
  document.querySelectorAll('.match-card').forEach(c => c.classList.remove('active'));
  const card = document.getElementById('card-' + fxId);
  if (card) card.classList.add('active');
  currentFixtureId = fxId;

  document.getElementById('placeholder').style.display = 'none';
  document.getElementById('analysis').style.display = 'block';
  document.getElementById('emailBtn').style.display = 'none';
  ['matchHeader','pickCard','probsSection','scoresSection','betsSection','statsSection','newsSection']
    .forEach(id => document.getElementById(id).innerHTML =
      id === 'matchHeader' ? '<div style="color:#475569;padding:20px 0;">Loading...</div>' : '');

  const res = await fetch('/api/analyse/' + encodeURIComponent(fxId));
  const d = await res.json();
  if (d.error) {
    document.getElementById('matchHeader').innerHTML = `<div style="color:#f87171">${d.error}</div>`;
    return;
  }

  // Match header
  const ko = new Date(d.kickoff);
  const koStr = ko.toLocaleString('he-IL', {weekday:'long', day:'numeric', month:'long',
    hour:'2-digit', minute:'2-digit', timeZone:'Asia/Jerusalem'});
  document.getElementById('matchHeader').innerHTML = `
    <div class="match-header">
      <div class="mh-stage">&#x1F3DF; ${d.stage || 'Group Stage'}</div>
      <div class="mh-teams">${d.home} <span style="color:#334155">vs</span> ${d.away}</div>
      <div class="mh-meta">&#x1F550; ${koStr}${d.venue ? ' &nbsp;&#x1F4CD; ' + d.venue : ''}</div>
    </div>`;

  // THE PICK
  if (d.recommended.length) {
    const top = d.recommended[0];
    const confIcon = {'high':'&#x1F7E2;','medium':'&#x1F7E1;','low':'&#x1F534;'}[top.confidence] || '';
    let pickHtml = `
      <div class="pick-card">
        <div class="pick-label">&#x2B50; Best Bet</div>
        <div class="pick-row">
          <div class="pick-info">
            <div class="pick-bet">${top.label}</div>
            <div class="pick-odds">${top.price}</div>
          </div>
        </div>
        <div class="pick-why">
          ${confIcon} Our model gives this <strong>${top.model_pct}%</strong> chance.
          This price implies only <strong>${Math.round(100/top.price)}%</strong> — that's a
          <strong>+${top.edge_pct}% edge</strong>. Confidence: <strong>${top.confidence}</strong>.
        </div>
      </div>`;
    if (d.recommended.length > 1) {
      const second = d.recommended[1];
      pickHtml += `
        <div class="section" style="margin-bottom:12px;">
          <div class="section-title">Also worth considering</div>
          <div style="display:flex;align-items:center;justify-content:space-between;">
            <div>
              <div style="font-weight:700;font-size:.95rem;">${second.label}</div>
              <div style="font-size:.75rem;color:#64748b;margin-top:3px;">
                Model: ${second.model_pct}% &nbsp;|&nbsp; Edge: +${second.edge_pct}%
              </div>
            </div>
            <div style="font-size:1.5rem;font-weight:900;color:#e2e8f0;">${second.price}</div>
          </div>
        </div>`;
    }
    if (d.combo) {
      pickHtml += `
        <div class="combo-card">
          <div class="combo-label">&#x1F517; Combo Bet (higher risk, higher reward)</div>
          <div style="font-size:.85rem;color:#d97706;margin-bottom:6px;">${d.combo.label}</div>
          <div class="combo-odds">${d.combo.price}</div>
          <div class="combo-note">Combine both bets for this combined odds. Only if confident in both.</div>
        </div>`;
    }
    document.getElementById('pickCard').innerHTML = pickHtml;
    document.getElementById('emailBtn').style.display = 'block';
  } else {
    document.getElementById('pickCard').innerHTML = `
      <div class="pick-skip">
        <div style="font-size:.85rem;margin-bottom:4px;"><strong style="color:#f87171">&#x26D4; No strong bet found for this match</strong></div>
        <div style="font-size:.8rem;">The bookmaker prices are fair — no clear edge. Best guess if you want to bet: <strong style="color:#e2e8f0">${d.winner_guess}</strong></div>
      </div>`;
    document.getElementById('emailBtn').style.display = 'block';
  }

  // Probabilities
  const probs = [
    {label: d.home + ' wins', pct: d.p_home},
    {label: 'Draw',            pct: d.p_draw},
    {label: d.away + ' wins',  pct: d.p_away},
    {label: 'Over 2.5 goals',  pct: d.p_over},
    {label: 'Both score',      pct: d.p_btts},
  ];
  document.getElementById('probsSection').innerHTML = `
    <div class="section">
      <div class="section-title">&#x1F4CA; Match Probabilities</div>
      <div class="probs-grid">
        ${probs.map(p => `
          <div class="prob-cell">
            <div class="pc-label">${p.label}</div>
            <div class="pc-pct ${pctClass(p.pct)}">${p.pct}%</div>
            <div class="pc-bar ${pctClass(p.pct)}" style="width:${Math.min(p.pct,100)}%"></div>
          </div>`).join('')}
      </div>
    </div>`;

  // Score predictions
  if (d.predicted_scores && d.predicted_scores.length) {
    const scores = d.predicted_scores;
    const xgH = scores[0]?.xg_home || '?';
    const xgA = scores[0]?.xg_away || '?';
    document.getElementById('scoresSection').innerHTML = `
      <div class="section">
        <div class="section-title">&#x1F3AF; Most Likely Exact Scores</div>
        <div class="scores-row">
          ${scores.map((s,i) => `
            <div class="score-pill ${i===0?'sp-top':''}">
              <div class="sp-score">${s.score}</div>
              <div class="sp-pct">${s.probability}%</div>
            </div>`).join('')}
        </div>
        <div class="xg-line">
          <span>Expected goals:</span>
          <span><span class="xg-team">${d.home}</span> <span class="xg-val">${xgH}</span></span>
          <span>vs</span>
          <span><span class="xg-team">${d.away}</span> <span class="xg-val">${xgA}</span></span>
        </div>
        <div style="font-size:.65rem;color:#1e2d3d;margin-top:6px;">
          &#x2139; In football, any exact score has ~8–16% probability — these are the HIGHEST likelihood ones.
        </div>
      </div>`;
  }

  // All bets table — clear language
  const verdicts = {
    'true':  '<span class="verdict-yes">&#x2705; Worth betting</span>',
    'false': '<span class="verdict-no">Skip</span>',
  };
  document.getElementById('betsSection').innerHTML = `
    <div class="section">
      <div class="section-title">&#x1F4CB; All Bet Options &mdash; <span style="color:#475569;text-transform:none;letter-spacing:0;font-weight:400">compare with Winner before placing</span></div>
      <table class="bets-table">
        <thead><tr>
          <th>Bet</th><th>Chance</th><th>Price</th><th>Worth it?</th>
        </tr></thead>
        <tbody>
          ${d.all_markets.map(m => `
            <tr class="${m.has_edge ? 'good-bet' : ''}">
              <td>${m.label}${m.has_edge ? '<span class="good-tag">EDGE</span>' : ''}</td>
              <td>${m.model_pct}%</td>
              <td class="bet-price">${m.price ? '@' + m.price : '&mdash;'}</td>
              <td>${verdicts[String(m.has_edge)]}</td>
            </tr>`).join('')}
        </tbody>
      </table>
      <div style="font-size:.7rem;color:#475569;margin-top:10px;">
        &#x26A0; <b>Price</b> = best European bookmaker price found. Winner.co.il may differ slightly. Always verify before placing.
      </div>
    </div>`;

  // Stats
  function formDots(form) {
    if (!form || !form.form) return '<div style="color:#475569;font-size:.75rem;">No WC matches played yet</div>';
    const dots = form.form.split(' ').map(r =>
      `<div class="fd fd-${r}">${r}</div>`).join('');
    const log = (form.matches || []).map(m =>
      `<div class="ml-row">
        <span style="color:#475569;font-size:.65rem;">${m.date}</span>
        <span class="ml-opp">vs ${m.opponent}</span>
        <span class="ml-score ms-${m.result}">${m.score_str}</span>
       </div>`).join('');
    return `
      <div class="form-dots">${dots}</div>
      <div class="form-stats">${form.played} played &middot; ${form.wins}W ${form.draws}D ${form.losses}L &middot; ${form.gf} scored / ${form.ga} conceded</div>
      <div class="match-log">${log}</div>`;
  }

  document.getElementById('statsSection').innerHTML = `
    <div class="section">
      <div class="section-title">&#x1F4C8; Team Stats</div>
      <div class="team-cols">
        <div class="team-box">
          <div class="tb-name">${d.home}</div>
          <div class="elo-badge"><span class="elo-num">${d.elo_home}</span><span class="elo-label">Elo</span></div>
          <div style="font-size:.62rem;font-weight:700;color:#334155;margin-bottom:6px;text-transform:uppercase;letter-spacing:.8px;">WC 2026 form</div>
          ${formDots(d.form_home)}
        </div>
        <div class="team-box">
          <div class="tb-name">${d.away}</div>
          <div class="elo-badge"><span class="elo-num">${d.elo_away}</span><span class="elo-label">Elo</span></div>
          <div style="font-size:.62rem;font-weight:700;color:#334155;margin-bottom:6px;text-transform:uppercase;letter-spacing:.8px;">WC 2026 form</div>
          ${formDots(d.form_away)}
        </div>
      </div>
      <div style="font-size:.68rem;color:#334155;margin-top:10px;">
        &#x2139; Elo = global football strength, updated after each World Cup match. Top teams: Argentina ~2090, France ~2050, Brazil ~2000.
      </div>
    </div>`;

  // News
  if (d.news && d.news.length) {
    document.getElementById('newsSection').innerHTML = `
      <div class="section">
        <div class="section-title">&#x1F4F0; Latest News</div>
        <div class="news-list">
          ${d.news.map(n => `
            <div class="news-card">
              <div class="nc-title"><a href="${n.url}" target="_blank">${n.title}</a></div>
              <div class="nc-meta">${n.source} &middot; ${n.published}</div>
              ${n.summary ? `<div class="nc-summary">${n.summary}</div>` : ''}
            </div>`).join('')}
        </div>
      </div>`;
  } else {
    document.getElementById('newsSection').innerHTML = `
      <div class="section">
        <div class="section-title">&#x1F4F0; Latest News</div>
        <div style="color:#475569;font-size:.8rem;">No recent news found for these teams.</div>
      </div>`;
  }
}

// ── Sync ─────────────────────────────────────────────────────────────────────
async function syncData() {
  document.getElementById('syncSpinner').style.display = 'inline-block';
  document.getElementById('syncStatus').textContent = '...';
  document.getElementById('syncStatus').textContent = 'Syncing…';
  await fetch('/api/sync', {method:'POST'});
  // Poll until background thread finishes
  let attempts = 0;
  const poll = setInterval(async () => {
    attempts++;
    const st = await fetch('/api/sync-status').then(r => r.json());
    if (!st.running) {
      clearInterval(poll);
      document.getElementById('syncSpinner').style.display = 'none';
      document.getElementById('syncStatus').textContent = st.message || 'Done';
      loadMatches();
    }
    if (attempts > 60) { clearInterval(poll); document.getElementById('syncSpinner').style.display = 'none'; }
  }, 2000);
}

// ── Email ─────────────────────────────────────────────────────────────────────
async function sendEmail() {
  if (!currentFixtureId) return;
  const btn = document.getElementById('emailBtn');
  btn.textContent = 'Sending...';
  const res = await fetch('/api/send-email/' + encodeURIComponent(currentFixtureId), {method:'POST'});
  const d = await res.json();
  btn.textContent = '&#x1F4E7; Send full analysis to my email';
  showToast(d.ok ? '&#x2705; Email sent!' : '&#x274C; ' + d.error);
}

// ── Tournament ────────────────────────────────────────────────────────────────
async function openTournament() {
  document.getElementById('tournModal').classList.add('open');
  document.getElementById('tournContent').innerHTML = '<div style="color:#64748b;padding:20px 0;">Running 5,000 simulations...</div>';
  const res = await fetch('/api/tournament');
  const d = await res.json();
  const winners = d.top_winners || [];
  const maxPct = winners[0]?.pct || 1;
  const wHtml = winners.map((t, i) => `
    <div class="tourn-row">
      <div class="tr-rank">${i+1}</div>
      <div class="tr-team">${t.team}</div>
      <div class="tr-bar-bg"><div class="tr-bar" style="width:${t.pct/maxPct*100}%"></div></div>
      <div class="tr-pct">${t.pct}%</div>
    </div>`).join('');

  const scorers = d.top_scorer_picks || [];
  const sHtml = scorers.map((p, i) => `
    <div class="scorer-row">
      <div class="sr-num">${['&#x1F947;','&#x1F948;','&#x1F949;'][i] || (i+1)}</div>
      <div class="sr-info">
        <div class="sr-player">${p.player}</div>
        <div class="sr-team">${p.team}</div>
      </div>
      <div class="sr-xg">&#x26BD; ${p.xg} expected goals</div>
    </div>`).join('');

  document.getElementById('tournContent').innerHTML = `
    <div style="font-size:.75rem;color:#64748b;margin-bottom:16px;">
      Based on ${d.simulations?.toLocaleString()} simulated tournaments using current Elo ratings.
    </div>
    <div style="font-weight:800;font-size:.8rem;color:#64748b;text-transform:uppercase;letter-spacing:1px;margin-bottom:10px;">Who Wins the World Cup?</div>
    ${wHtml}
    <div style="font-weight:800;font-size:.8rem;color:#64748b;text-transform:uppercase;letter-spacing:1px;margin:20px 0 10px;">Top Scorer Race</div>
    ${sHtml}
    <div style="font-size:.68rem;color:#334155;margin-top:16px;">
      &#x26A0; Top scorer is estimated from team xG allocation — player data is limited at free tier.
    </div>`;
}

function closeTournament() {
  document.getElementById('tournModal').classList.remove('open');
}

// ── Toast ─────────────────────────────────────────────────────────────────────
function showToast(msg) {
  const t = document.getElementById('toast');
  t.innerHTML = msg;
  t.style.display = 'block';
  setTimeout(() => t.style.display = 'none', 3000);
}

loadMatches();
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/api/fixtures")
def api_fixtures():
    return jsonify(_upcoming_fixtures())


@app.route("/api/analyse/<fixture_id>")
def api_analyse(fixture_id):
    return jsonify(_analyse(fixture_id))


_sync_status = {"running": False, "message": "Not synced yet"}

def _run_sync():
    _sync_status["running"] = True
    try:
        with store.connect() as conn:
            elo_mod.seed_from_file(conn, Path(cfg["elo"]["initial_ratings_file"]))
            n_fx = ingest_fixtures.sync(conn)
            n_odds = ingest_odds.sync(conn)
        _sync_status["message"] = f"Done — {n_fx} fixtures, {n_odds} odds rows"
    except Exception as e:
        _sync_status["message"] = f"Error: {e}"
    finally:
        _sync_status["running"] = False

@app.route("/api/sync", methods=["POST"])
def api_sync():
    if _sync_status["running"]:
        return jsonify({"message": "Sync already running…", "ok": True})
    t = threading.Thread(target=_run_sync, daemon=True)
    t.start()
    return jsonify({"message": "Sync started", "ok": True})

@app.route("/api/sync-status")
def api_sync_status():
    return jsonify(_sync_status)


@app.route("/api/tournament")
def api_tournament():
    with store.connect() as conn:
        elo_mod.seed_from_file(conn, Path(cfg["elo"]["initial_ratings_file"]))
        rows = conn.execute("SELECT team, rating FROM elo").fetchall()
        elo_map = {r["team"]: r["rating"] for r in rows}
    result = simulate_tournament(elo_map, n=4000)
    return jsonify(result)


@app.route("/api/send-email/<fixture_id>", methods=["POST"])
def api_send_email(fixture_id):
    try:
        data = _analyse(fixture_id)
        if "error" in data:
            return jsonify({"ok": False, "error": data["error"]})
        # Build full text report for email
        with store.connect() as conn:
            elo_mod.seed_from_file(conn, Path(cfg["elo"]["initial_ratings_file"]))
            fx = conn.execute("SELECT * FROM fixtures WHERE id=?", (fixture_id,)).fetchone()
            odds = store.latest_odds(conn, fixture_id)
            probs = blend_probabilities(
                data["home"], data["away"],
                get_or_default(conn, data["home"]), get_or_default(conn, data["away"]),
                0.0, odds, cfg["blend"],
            )
            bets = find_value(probs, odds, cfg["value"]["min_edge"], cfg["value"]["min_probability"])
            from src.pipeline import _build_context
            ctx = _build_context(
                data["home"], data["away"], fx["kickoff_utc"],
                fx["venue"], fx["stage"], probs, bets, cfg, odds,
            )
            body = render_report(ctx)
            subject = build_subject(data["home"], data["away"], bets[0] if bets else None)
            email_mod.send(subject, body)
        return jsonify({"ok": True})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)})


# ── launch ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 5050))
    is_local = port == 5050

    if is_local:
        def open_browser():
            import time
            time.sleep(1)
            webbrowser.open(f"http://localhost:{port}")
        threading.Thread(target=open_browser, daemon=True).start()
        print(f"\n⚽ WC 2026 Betting Assistant → http://localhost:{port}\n")

    app.run(host="0.0.0.0", port=port, debug=False)
