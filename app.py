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
  body { font-family: 'Inter', 'Segoe UI', sans-serif; background: #080c10; color: #e2e8f0; min-height: 100vh; }

  /* Header */
  header {
    background: linear-gradient(135deg, #064e1c 0%, #0a6624 50%, #064e1c 100%);
    padding: 18px 32px; display: flex; align-items: center; justify-content: space-between;
    border-bottom: 2px solid #16a34a; box-shadow: 0 4px 20px rgba(22,163,74,.3);
  }
  .header-left { display: flex; align-items: center; gap: 12px; }
  header h1 { font-size: 1.4rem; font-weight: 900; letter-spacing: -0.5px; }
  header .sub { font-size: .8rem; color: #86efac; margin-top: 2px; }
  .header-btn { padding: 8px 18px; border: 1px solid #16a34a; border-radius: 8px;
                background: rgba(22,163,74,.15); color: #86efac; cursor: pointer;
                font-size: .85rem; font-weight: 600; transition: all .2s; }
  .header-btn:hover { background: rgba(22,163,74,.35); }

  /* Layout */
  .layout { display: flex; min-height: calc(100vh - 65px); }
  .sidebar { width: 300px; min-width: 280px; background: #0d1117; border-right: 1px solid #1a2332;
             overflow-y: auto; padding: 16px; }
  .main { flex: 1; overflow-y: auto; padding: 24px 28px; }

  /* Sidebar */
  .sidebar-title { font-size: .7rem; font-weight: 700; color: #64748b; text-transform: uppercase;
                   letter-spacing: 1px; margin-bottom: 10px; padding: 0 4px; }
  .match-card { background: #0f1923; border: 1px solid #1e2d3d; border-radius: 10px;
                padding: 12px 14px; cursor: pointer; margin-bottom: 8px;
                transition: all .15s; }
  .match-card:hover { border-color: #16a34a; background: #0a1f12; }
  .match-card.active { border-color: #16a34a; background: #0a1f12; box-shadow: 0 0 0 1px #16a34a; }
  .mc-teams { font-size: .92rem; font-weight: 700; margin-bottom: 3px; }
  .mc-meta  { font-size: .7rem; color: #64748b; }
  .mc-time  { font-size: .72rem; color: #38bdf8; margin-top: 3px; font-weight: 600; }

  /* Sync bar */
  .sync-bar { display: flex; gap: 10px; align-items: center; margin-bottom: 20px; }
  .btn { padding: 8px 16px; border: none; border-radius: 7px; cursor: pointer;
         font-size: .82rem; font-weight: 700; transition: all .2s; font-family: inherit; }
  .btn-sync  { background: #1e3a5f; color: #93c5fd; border: 1px solid #2d5a8e; }
  .btn-sync:hover { background: #2d5a8e; }
  .btn-tourn { background: #312107; color: #fbbf24; border: 1px solid #7c5200; }
  .btn-tourn:hover { background: #4a3209; }
  .btn-email { background: #1a3a1a; color: #86efac; border: 1px solid #166534;
               width: 100%; padding: 12px; font-size: .9rem; margin-top: 12px; border-radius: 8px; }
  .btn-email:hover { background: #166534; }
  .sync-msg { font-size: .78rem; color: #64748b; }
  .spinner { display:none; width:14px; height:14px; border:2px solid #1e3a5f;
             border-top-color:#60a5fa; border-radius:50%; animation:spin .7s linear infinite; }
  @keyframes spin { to{transform:rotate(360deg)} }

  /* Main content — no match selected */
  .placeholder { display:flex; flex-direction:column; align-items:center; justify-content:center;
                 height:60vh; color:#334155; text-align:center; }
  .placeholder .icon { font-size:4rem; margin-bottom:16px; opacity:.4; }
  .placeholder p { font-size:1rem; }

  /* Section cards */
  .section { background: #0d1825; border: 1px solid #1a2d42; border-radius: 14px;
             padding: 20px 22px; margin-bottom: 16px; }
  .section-title { font-size: .7rem; font-weight: 800; color: #64748b; text-transform: uppercase;
                   letter-spacing: 1.2px; margin-bottom: 16px; }

  /* Match header */
  .match-header { background: linear-gradient(135deg, #071a0e 0%, #0a2515 100%);
                  border: 1px solid #16a34a44; border-radius: 14px; padding: 22px 24px;
                  margin-bottom: 16px; }
  .mh-stage { font-size: .7rem; color: #4ade80; font-weight: 700; text-transform: uppercase;
              letter-spacing: 1px; margin-bottom: 8px; }
  .mh-teams { font-size: 1.8rem; font-weight: 900; letter-spacing: -1px; margin-bottom: 6px; }
  .mh-meta  { font-size: .82rem; color: #64748b; }

  /* THE PICK — top recommendation */
  .pick-card { background: linear-gradient(135deg, #052e16 0%, #064e1c 100%);
               border: 2px solid #16a34a; border-radius: 14px; padding: 20px 22px;
               margin-bottom: 16px; }
  .pick-label { font-size: .68rem; font-weight: 800; color: #4ade80; text-transform: uppercase;
                letter-spacing: 1.5px; margin-bottom: 12px; }
  .pick-bet  { font-size: 1.4rem; font-weight: 900; color: #ffffff; margin-bottom: 4px; }
  .pick-odds { font-size: 2.4rem; font-weight: 900; color: #4ade80; line-height: 1; margin-bottom: 10px; }
  .pick-why  { font-size: .82rem; color: #86efac; line-height: 1.5; }
  .pick-skip { background: #130a0a; border: 1px solid #3d1515; border-radius: 12px;
               padding: 16px 20px; margin-bottom: 16px; color: #94a3b8; }
  .pick-skip strong { color: #f87171; }

  /* Combo */
  .combo-card { background: #1c1408; border: 1px solid #78350f; border-radius: 10px;
                padding: 14px 16px; margin-top: 12px; }
  .combo-label { font-size: .68rem; color: #fbbf24; font-weight: 800; text-transform: uppercase;
                 letter-spacing: 1px; margin-bottom: 6px; }
  .combo-odds { font-size: 1.5rem; font-weight: 900; color: #fbbf24; }
  .combo-note { font-size: .75rem; color: #92400e; margin-top: 4px; }

  /* Probabilities grid */
  .probs-grid { display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px; margin-bottom: 14px; }
  .prob-cell { background: #111c2a; border: 1px solid #1e3350; border-radius: 10px;
               padding: 10px 6px; text-align: center; }
  .pc-label { font-size: .65rem; color: #64748b; font-weight: 600; margin-bottom: 5px;
              text-transform: uppercase; letter-spacing: .5px; }
  .pc-pct { font-size: 1.5rem; font-weight: 900; }
  .pct-hi  { color: #4ade80; }
  .pct-mid { color: #fbbf24; }
  .pct-lo  { color: #f87171; }

  /* Scores */
  .scores-row { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 4px; }
  .score-pill { background: #111c2a; border: 1px solid #1e3350; border-radius: 8px;
                padding: 7px 12px; text-align: center; min-width: 70px; }
  .sp-score { font-size: 1.1rem; font-weight: 900; color: #e2e8f0; }
  .sp-pct   { font-size: .68rem; color: #64748b; margin-top: 2px; }
  .sp-top   { border-color: #16a34a44; background: #071a0e; }
  .sp-top .sp-score { color: #4ade80; }

  /* All bets table */
  .bets-table { width: 100%; border-collapse: collapse; font-size: .85rem; }
  .bets-table th { text-align: left; padding: 7px 10px; color: #475569; font-size: .68rem;
                   font-weight: 700; text-transform: uppercase; letter-spacing: .8px;
                   border-bottom: 1px solid #1a2d42; }
  .bets-table td { padding: 10px 10px; border-bottom: 1px solid #0d1825; vertical-align: middle; }
  .bets-table tr:last-child td { border-bottom: none; }
  .bets-table tr.good-bet { background: rgba(22,163,74,.08); }
  .bets-table tr.good-bet td:first-child { font-weight: 700; color: #4ade80; }
  .bet-price { font-weight: 800; color: #e2e8f0; }
  .good-tag { display: inline-block; background: #052e16; color: #4ade80; font-size: .65rem;
              font-weight: 800; padding: 2px 7px; border-radius: 6px; border: 1px solid #16a34a;
              margin-left: 6px; vertical-align: middle; }
  .verdict-yes { color: #4ade80; font-weight: 700; font-size: .8rem; }
  .verdict-no  { color: #475569; font-size: .8rem; }

  /* Stats */
  .team-cols { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  .team-box  { background: #0a1520; border: 1px solid #1a2d42; border-radius: 10px; padding: 14px; }
  .tb-name   { font-size: .9rem; font-weight: 800; margin-bottom: 8px; }
  .elo-num   { font-size: 1.6rem; font-weight: 900; color: #60a5fa; }
  .elo-label { font-size: .65rem; color: #475569; margin-bottom: 8px; }
  .form-dots { display: flex; gap: 5px; flex-wrap: wrap; margin: 8px 0; }
  .fd { width: 22px; height: 22px; border-radius: 5px; font-size: .65rem; font-weight: 800;
        display: flex; align-items: center; justify-content: center; }
  .fd-W { background: #052e16; color: #4ade80; border: 1px solid #16a34a; }
  .fd-D { background: #1c1a06; color: #fbbf24; border: 1px solid #a16207; }
  .fd-L { background: #1c0606; color: #f87171; border: 1px solid #991b1b; }
  .form-stats { font-size: .72rem; color: #475569; margin-top: 4px; }
  .match-log { margin-top: 8px; }
  .ml-row { display: flex; justify-content: space-between; align-items: center;
            padding: 5px 0; border-bottom: 1px solid #0d1825; font-size: .72rem; }
  .ml-row:last-child { border-bottom: none; }
  .ml-opp { color: #94a3b8; }
  .ml-score { font-weight: 800; padding: 1px 7px; border-radius: 5px; font-size: .7rem; }
  .ms-W { background: #052e16; color: #4ade80; }
  .ms-D { background: #1c1a06; color: #fbbf24; }
  .ms-L { background: #1c0606; color: #f87171; }

  /* News */
  .news-list { display: flex; flex-direction: column; gap: 12px; }
  .news-card { background: #0a1520; border: 1px solid #1a2d42; border-radius: 10px; padding: 13px 15px; }
  .nc-title a { color: #60a5fa; font-weight: 700; font-size: .88rem; text-decoration: none; }
  .nc-title a:hover { color: #93c5fd; }
  .nc-meta { font-size: .68rem; color: #475569; margin: 4px 0; }
  .nc-summary { font-size: .78rem; color: #94a3b8; line-height: 1.5; }

  /* Tournament modal */
  .modal-bg { display:none; position:fixed; inset:0; background:rgba(0,0,0,.75);
              z-index:100; align-items:center; justify-content:center; }
  .modal-bg.open { display:flex; }
  .modal { background: #0d1825; border: 1px solid #1a2d42; border-radius: 16px;
           padding: 28px 32px; max-width: 600px; width: 90%; max-height: 80vh; overflow-y:auto; }
  .modal h2 { font-size: 1.1rem; font-weight: 800; margin-bottom: 20px; color: #fbbf24; }
  .modal-close { float: right; background: none; border: none; color: #64748b;
                 cursor: pointer; font-size: 1.2rem; }
  .tourn-row { display:flex; align-items:center; gap:12px; padding:10px 0;
               border-bottom: 1px solid #1a2d42; }
  .tourn-row:last-child { border-bottom:none; }
  .tr-rank { font-size:.8rem; color:#475569; width:24px; }
  .tr-team { flex:1; font-weight:700; }
  .tr-bar-bg { width:160px; background:#111c2a; border-radius:4px; height:8px; }
  .tr-bar { height:8px; border-radius:4px; background: linear-gradient(90deg, #16a34a, #4ade80); }
  .tr-pct { font-size:.85rem; font-weight:800; color:#4ade80; width:40px; text-align:right; }
  .scorer-row { display:flex; align-items:center; gap:10px; padding:8px 0;
                border-bottom:1px solid #1a2d42; }
  .scorer-row:last-child { border-bottom:none; }
  .sr-num { font-size:1.1rem; font-weight:900; color:#fbbf24; width:24px; }
  .sr-info { flex:1; }
  .sr-player { font-weight:700; font-size:.9rem; }
  .sr-team { font-size:.72rem; color:#64748b; }
  .sr-xg { font-size:.85rem; color:#94a3b8; }

  /* Toast */
  .toast { position:fixed; bottom:24px; right:24px; background:#16a34a; color:#fff;
           padding:11px 18px; border-radius:9px; font-weight:700; font-size:.85rem;
           display:none; z-index:999; box-shadow:0 4px 20px rgba(22,163,74,.4); }
</style>
</head>
<body>

<header>
  <div class="header-left">
    <span style="font-size:1.8rem">&#x26BD;</span>
    <div>
      <h1>World Cup 2026</h1>
      <div class="sub">Betting Intelligence</div>
    </div>
  </div>
  <button class="header-btn" onclick="openTournament()">&#x1F3C6; Tournament Predictor</button>
</header>

<div class="layout">
  <!-- Sidebar: match list -->
  <div class="sidebar">
    <div style="display:flex;gap:8px;margin-bottom:14px;">
      <button class="btn btn-sync" onclick="syncData()">&#x1F504; Sync</button>
      <div class="spinner" id="syncSpinner"></div>
      <span class="sync-msg" id="syncStatus"></span>
    </div>
    <div class="sidebar-title">Upcoming Matches</div>
    <div id="matchesGrid"><div style="color:#475569;font-size:.8rem;padding:8px;">Loading...</div></div>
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
        <div class="pick-bet">${top.label}</div>
        <div class="pick-odds">${top.price}</div>
        <div class="pick-why">
          ${confIcon} Model gives this <strong>${top.model_pct}%</strong> chance &mdash;
          the bookmaker's price implies only <strong>${Math.round(100/top.price)}%</strong>.
          That gap (+${top.edge_pct}%) is the edge. Confidence: ${top.confidence}.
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
          </div>`).join('')}
      </div>
    </div>`;

  // Score predictions
  if (d.predicted_scores && d.predicted_scores.length) {
    const scores = d.predicted_scores;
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
        <div style="font-size:.72rem;color:#475569;margin-top:10px;">
          Expected goals: ${d.home} ${scores[0]?.xg_home || '?'} &mdash; ${d.away} ${scores[0]?.xg_away || '?'}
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
          <div class="elo-num">${d.elo_home}</div>
          <div class="elo-label">Global Strength Rating (Elo)</div>
          <div style="font-size:.7rem;font-weight:700;color:#64748b;margin-bottom:4px;text-transform:uppercase;letter-spacing:.5px;">WC 2026 results</div>
          ${formDots(d.form_home)}
        </div>
        <div class="team-box">
          <div class="tb-name">${d.away}</div>
          <div class="elo-num">${d.elo_away}</div>
          <div class="elo-label">Global Strength Rating (Elo)</div>
          <div style="font-size:.7rem;font-weight:700;color:#64748b;margin-bottom:4px;text-transform:uppercase;letter-spacing:.5px;">WC 2026 results</div>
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
