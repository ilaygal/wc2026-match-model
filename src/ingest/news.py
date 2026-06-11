"""
Fetch recent football news from RSS feeds, filter by team names.
Returns list of {title, summary, source, url, published} dicts.
"""
from __future__ import annotations

import re
import time
from datetime import datetime, timezone
from typing import Any

import feedparser
import requests as _requests

FEEDS = [
    ("BBC Sport Football", "https://feeds.bbci.co.uk/sport/football/rss.xml"),
    ("ESPN Soccer",        "https://www.espn.com/espn/rss/soccer/news"),
    ("Goal.com",           "https://www.goal.com/feeds/en/news"),
    ("Sky Sports Football","https://www.skysports.com/rss/12040"),
    ("Guardian Football",  "https://www.theguardian.com/football/rss"),
]

# How many hours back to scan
LOOKBACK_HOURS = 48


def _parse_date(entry) -> datetime | None:
    ts = entry.get("published_parsed") or entry.get("updated_parsed")
    if ts:
        return datetime(*ts[:6], tzinfo=timezone.utc)
    return None


def fetch_team_news(home: str, away: str, max_items: int = 8) -> list[dict[str, Any]]:
    """Fetch recent news mentioning either team."""
    keywords = _team_keywords(home) | _team_keywords(away)
    cutoff = time.time() - LOOKBACK_HOURS * 3600
    results: list[dict] = []

    for source_name, url in FEEDS:
        try:
            resp = _requests.get(
                url, timeout=5,
                headers={"User-Agent": "Mozilla/5.0 (compatible; WC2026Bot/1.0)"}
            )
            feed = feedparser.parse(resp.content)
            for entry in feed.entries:
                # Check freshness
                pub = entry.get("published_parsed") or entry.get("updated_parsed")
                if pub and time.mktime(pub) < cutoff:
                    continue
                text = (entry.get("title", "") + " " + entry.get("summary", "")).lower()
                if not any(kw in text for kw in keywords):
                    continue
                dt = _parse_date(entry)
                results.append({
                    "title":     entry.get("title", ""),
                    "summary":   _clean(entry.get("summary", "")),
                    "source":    source_name,
                    "url":       entry.get("link", ""),
                    "published": dt.strftime("%b %d %H:%M") if dt else "",
                })
                if len(results) >= max_items * 3:
                    break
        except Exception:
            continue

    # Deduplicate by title similarity, limit
    seen: set[str] = set()
    deduped = []
    for item in results:
        key = re.sub(r"\W+", "", item["title"].lower())[:40]
        if key not in seen:
            seen.add(key)
            deduped.append(item)

    return deduped[:max_items]


def _team_keywords(team: str) -> set[str]:
    """Expand team name into search keywords."""
    ALIASES: dict[str, list[str]] = {
        "United States": ["usa", "usmnt", "united states", "us soccer"],
        "South Korea":   ["south korea", "korea republic"],
        "Czechia":       ["czech", "czechia"],
        "Bosnia-Herzegovina": ["bosnia"],
        "Saudi Arabia":  ["saudi", "saudi arabia"],
        "South Africa":  ["south africa", "bafana"],
        "IR Iran":       ["iran"],
    }
    base = team.lower()
    words = set(base.split()) | {base}
    extras = ALIASES.get(team, [])
    return words | set(extras)


def _clean(html: str) -> str:
    """Strip HTML tags and trim."""
    text = re.sub(r"<[^>]+>", " ", html)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:280] + ("…" if len(text) > 280 else "")
