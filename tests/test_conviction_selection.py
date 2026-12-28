from src.screening.conviction import conviction_metrics, select_top_conviction_picks


def candidate(ticker, strength=80, bullish=4, bearish=0, bias="bullish", status="aligned"):
    return {
        "ticker": ticker,
        "combined_bias": bias,
        "bias_status": status,
        "forecast_strength": strength,
        "bullish_score": bullish,
        "bearish_score": bearish,
    }


def test_only_aligned_strong_consensus_candidates_qualify():
    assert conviction_metrics(candidate("GOOD"))["is_high_conviction"]
    assert not conviction_metrics(candidate("NEUTRAL", bias="neutral"))["is_high_conviction"]
    assert not conviction_metrics(candidate("CONFLICT", status="conflict"))["is_high_conviction"]
    assert not conviction_metrics(candidate("LOW_CONF", strength=64))["is_high_conviction"]
    assert not conviction_metrics(candidate("WEAK_VOTES", bullish=2))["is_high_conviction"]
    assert not conviction_metrics(candidate("MIXED_VOTES", bullish=3, bearish=2))["is_high_conviction"]


def test_selection_is_ranked_and_capped_at_ten():
    rows = [candidate(f"STOCK{i}", strength=70 + i) for i in range(15)]
    rows.append(candidate("REJECTED", bias="neutral"))
    picks = select_top_conviction_picks(rows)
    assert len(picks) == 10
    assert picks[0]["ticker"] == "STOCK14"
    assert all(row["is_high_conviction"] for row in picks)
