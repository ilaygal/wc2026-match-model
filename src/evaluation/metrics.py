"""Metrics for probability forecasts and flat-stake betting.

Forecast functions take `probs`, an (n_matches, n_classes) array whose rows sum
to 1, and `outcomes`, the index of the class that happened in each match.
"""
from __future__ import annotations

from collections.abc import Hashable, Iterable, Sequence

import numpy as np

EPS = 1e-15


def _validate(probs, outcomes) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(probs, dtype=float)
    y = np.asarray(outcomes, dtype=int)
    if p.ndim != 2 or len(p) != len(y) or len(p) == 0:
        raise ValueError(f"probs {p.shape} and outcomes {y.shape} do not describe the same matches")
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("probabilities must be finite and between 0 and 1")
    if not np.allclose(p.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("each row of probabilities must sum to 1")
    if (y < 0).any() or (y >= p.shape[1]).any():
        raise ValueError("outcome index out of range")
    return p, y


def _one_hot(y: np.ndarray, n_classes: int) -> np.ndarray:
    return np.eye(n_classes)[y]


def log_loss_per_match(probs, outcomes) -> np.ndarray:
    p, y = _validate(probs, outcomes)
    return -np.log(np.clip(p[np.arange(len(y)), y], EPS, 1.0))


def brier_per_match(probs, outcomes) -> np.ndarray:
    p, y = _validate(probs, outcomes)
    return ((p - _one_hot(y, p.shape[1])) ** 2).sum(axis=1)


def correct_per_match(probs, outcomes) -> np.ndarray:
    p, y = _validate(probs, outcomes)
    return (p.argmax(axis=1) == y).astype(float)


def log_loss(probs, outcomes) -> float:
    """Mean negative log probability given to what happened. Lower is better."""
    return float(log_loss_per_match(probs, outcomes).mean())


def brier_score(probs, outcomes) -> float:
    """Multi-class Brier score: squared error summed over classes, averaged over
    matches. Ranges from 0 (perfect) to 2. For two classes this is twice the
    single-class version some texts use."""
    return float(brier_per_match(probs, outcomes).mean())


def accuracy(probs, outcomes) -> float:
    """Share of matches where the most likely class happened."""
    return float(correct_per_match(probs, outcomes).mean())


def wilson_interval(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95% interval for a proportion. Behaves sensibly for small n."""
    if n == 0:
        return float("nan"), float("nan")
    rate = successes / n
    denom = 1 + z**2 / n
    centre = (rate + z**2 / (2 * n)) / denom
    half = z * np.sqrt(rate * (1 - rate) / n + z**2 / (4 * n**2)) / denom
    return float(centre - half), float(centre + half)


def reliability_table(probs, outcomes, edges: Sequence[float]) -> list[dict[str, float]]:
    """Compare predicted probability with observed frequency, bucket by bucket.

    Every class probability counts as one forecast, so a 1X2 match adds three.
    Buckets are [low, high); the last one also includes its upper edge. Empty
    buckets are left out.
    """
    p, y = _validate(probs, outcomes)
    forecast = p.ravel()
    happened = _one_hot(y, p.shape[1]).ravel()
    bucket = np.clip(np.digitize(forecast, edges) - 1, 0, len(edges) - 2)
    rows = []
    for i in range(len(edges) - 1):
        mask = bucket == i
        n = int(mask.sum())
        if n == 0:
            continue
        hits = int(happened[mask].sum())
        low, high = wilson_interval(hits, n)
        rows.append({
            "bucket_low": edges[i], "bucket_high": edges[i + 1], "n": n,
            "mean_predicted": float(forecast[mask].mean()),
            "observed_rate": hits / n, "ci_low": low, "ci_high": high,
        })
    return rows


def expected_calibration_error(probs, outcomes, edges: Sequence[float]) -> float:
    """Average gap between predicted and observed, weighted by bucket size."""
    rows = reliability_table(probs, outcomes, edges)
    total = sum(r["n"] for r in rows)
    return float(sum(r["n"] * abs(r["mean_predicted"] - r["observed_rate"]) for r in rows) / total)


def settle_flat_stakes(odds: Iterable[float], won: Iterable[bool]) -> np.ndarray:
    """Profit per bet for a one-unit stake at decimal odds."""
    price = np.asarray(list(odds), dtype=float)
    hit = np.asarray(list(won), dtype=bool)
    if len(price) != len(hit):
        raise ValueError("odds and won must have the same length")
    return np.where(hit, price - 1.0, -1.0)


def betting_summary(odds: Iterable[float], won: Iterable[bool]) -> dict[str, float]:
    """Bet count, hit rate, profit in units and ROI at one unit per bet."""
    hit = list(won)
    profit = settle_flat_stakes(odds, hit)
    n = len(profit)
    nan = float("nan")
    return {
        "bets": n,
        "hit_rate": float(np.mean(hit)) if n else nan,
        "profit": float(profit.sum()),
        "roi": float(profit.mean()) if n else nan,
    }


def cluster_bootstrap_ci(
    values: Iterable[float],
    clusters: Iterable[Hashable],
    n_boot: int = 10_000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float]:
    """Percentile interval for a mean, resampling whole clusters.

    Bets on the same match win and lose together, so the match is the unit that
    gets resampled, not the bet.
    """
    v = np.asarray(list(values), dtype=float)
    _, idx = np.unique(np.asarray(list(clusters)), return_inverse=True)
    if len(v) == 0:
        return float("nan"), float("nan")
    k = idx.max() + 1
    sums = np.bincount(idx, weights=v, minlength=k)
    counts = np.bincount(idx, minlength=k)
    draws = np.random.default_rng(seed).integers(0, k, size=(n_boot, k))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    tail = (1 - level) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    return float(low), float(high)
