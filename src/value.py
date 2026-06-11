"""Value detector: which bookmaker prices beat the model's probability?

edge = p_model * decimal_odds - 1

A bet is "recommended" only if edge > min_edge AND p_model > min_probability.
The second filter blocks long-shot picks where free-data noise dominates.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ValueBet:
    market: str
    selection: str
    decimal_odds: float
    p_model: float
    edge: float
    confidence: str

    @property
    def label(self) -> str:
        return f"{self.market}/{self.selection}"


def _confidence(p_model: float, edge: float) -> str:
    if p_model >= 0.55 and edge >= 0.10:
        return "high"
    if p_model >= 0.30 and edge >= 0.06:
        return "medium"
    return "low"


def find_value(
    probabilities: dict[tuple[str, str], float],
    odds: dict[tuple[str, str], float],
    min_edge: float = 0.05,
    min_probability: float = 0.15,
) -> list[ValueBet]:
    bets: list[ValueBet] = []
    for key, p in probabilities.items():
        price = odds.get(key)
        if price is None:
            continue
        edge = p * price - 1
        if edge <= min_edge or p < min_probability:
            continue
        bets.append(
            ValueBet(
                market=key[0],
                selection=key[1],
                decimal_odds=price,
                p_model=p,
                edge=edge,
                confidence=_confidence(p, edge),
            )
        )
    bets.sort(key=lambda b: b.edge, reverse=True)
    return bets
