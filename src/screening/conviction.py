"""Shared high-conviction selection rules for live scans and historical tests."""

from __future__ import annotations

from typing import Dict, Iterable, List

MIN_FORECAST_STRENGTH = 65.0
MIN_DIRECTIONAL_VOTES = 3
MIN_DIRECTIONAL_CONSENSUS = 0.75
MAX_CONVICTION_PICKS = 10


def conviction_metrics(item: Dict) -> Dict:
    """Return a transparent conviction score; never treat it as a probability."""
    bias = str(item.get("combined_bias", "")).lower()
    status = str(item.get("bias_status", "")).lower()
    bullish = int(item.get("bullish_score", 0) or 0)
    bearish = int(item.get("bearish_score", 0) or 0)
    total = bullish + bearish
    dominant = max(bullish, bearish)
    consensus = dominant / total if total else 0.0
    forecast = float(item.get("forecast_strength", 0) or 0)

    eligible = (
        bias in ("bullish", "bearish")
        and status == "aligned"
        and total >= MIN_DIRECTIONAL_VOTES
        and consensus >= MIN_DIRECTIONAL_CONSENSUS
        and forecast >= MIN_FORECAST_STRENGTH
        and ((bias == "bullish" and bullish > bearish) or
             (bias == "bearish" and bearish > bullish))
    )
    liquidity = float(item.get("liquidity_score", 50) or 0)
    volume = float(item.get("volume_pressure_score", 50) or 0)
    kalman = float(item.get("kalman_directional_score", 50) or 0)
    score = (
        0.35 * min(max(forecast, 0.0), 100.0)
        + 0.25 * consensus * 100.0
        + 0.15 * kalman
        + 0.15 * volume
        + 0.10 * liquidity
    )
    return {
        "is_high_conviction": bool(eligible),
        "conviction_score": round(score, 2),
        "directional_consensus": round(consensus * 100.0, 1),
        "directional_votes": total,
        "conviction_reason": (
            f"{bias.title()} technical/forecast alignment; "
            f"{total} directional votes ({consensus:.0%} consensus); "
            f"forecast strength {forecast:.0f}/100"
        ) if eligible else "Does not meet high-conviction filters",
    }


def select_top_conviction_picks(items: Iterable[Dict], limit: int = MAX_CONVICTION_PICKS) -> List[Dict]:
    """Select up to ten strongest aligned candidates from one cross-section."""
    candidates = []
    for item in items:
        metrics = conviction_metrics(item)
        item.update(metrics)
        if metrics["is_high_conviction"]:
            candidates.append(item)
    return sorted(
        candidates,
        key=lambda x: (
            x.get("conviction_score", 0),
            x.get("forecast_strength", 0),
            x.get("quant_rank_score") if x.get("quant_rank_score") is not None else -1,
        ),
        reverse=True,
    )[:max(0, int(limit))]
