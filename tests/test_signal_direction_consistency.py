from src.screening.extended_signals import (
    _combine_directional_views,
    _summarize_signal_direction,
)
from src.screening.indicators import predict_next_day, estimate_historical_directional_probability
import pandas as pd


def test_oversold_and_setup_conditions_are_not_bullish_by_themselves():
    result = _summarize_signal_direction([
        "RSI Oversold",
        "MFI Low",
        "CCI Low",
        "TTM Squeeze (Potential Breakout)",
        "Near 52-Week Support (reversal unconfirmed)",
        "Volume Breakout (>2x)",
        "RSI Overbought",
        "MFI High",
        "CCI High",
        "VSA: Stopping Volume (Potential Bottom)",
        "VSA: Effort without Result (Absorption)",
    ])
    assert result["bullish_score"] == 0
    assert result["bearish_score"] == 0
    assert result["directional_bias"] == "neutral"
    assert result["conflicting_signals"] is False


def test_opposing_confirmed_signals_are_reported_as_mixed():
    result = _summarize_signal_direction([
        "Bullish MACD Cross",
        "Death Cross",
    ])
    assert result["bullish_score"] == 1
    assert result["bearish_score"] == 1
    assert result["directional_bias"] == "mixed"
    assert result["conflicting_signals"] is True


def test_directional_consensus_is_not_overridden_by_neutral_context():
    result = _summarize_signal_direction([
        "Bullish 9/21 EMA Cross",
        "RSI Oversold",
        "TTM Squeeze (Potential Breakout)",
    ])
    assert result["directional_bias"] == "bullish"
    assert result["bullish_score"] == 1
    assert result["bearish_score"] == 0


def test_mixed_bias_is_preserved_even_when_one_side_has_more_signals():
    result = _summarize_signal_direction([
        "Bullish MACD Cross",
        "Bullish 9/21 EMA Cross",
        "Golden Cross",
        "Death Cross",
    ])
    assert result["bullish_score"] == 3
    assert result["bearish_score"] == 1
    assert result["directional_bias"] == "mixed"
    assert result["conflicting_signals"] is True


def test_technical_and_forecast_disagreement_is_not_presented_as_a_single_direction():
    result = _combine_directional_views("bullish", "bearish")
    assert result == {"combined_bias": "mixed", "bias_status": "conflict"}


def test_one_sided_confirmation_is_labelled_unconfirmed():
    assert _combine_directional_views("bullish", "neutral") == {
        "combined_bias": "unconfirmed",
        "bias_status": "technical_only",
    }
    assert _combine_directional_views("neutral", "bearish") == {
        "combined_bias": "unconfirmed",
        "bias_status": "forecast_only",
    }


def test_aligned_views_produce_a_confirmed_direction():
    assert _combine_directional_views("bullish", "bullish") == {
        "combined_bias": "bullish",
        "bias_status": "aligned",
    }


def test_next_session_forecast_is_symmetric_for_rising_and_falling_prices():
    rising = [100 + i for i in range(60)]
    falling = [160 - i for i in range(60)]

    def frame(closes, bullish_candle):
        opens = [v - 0.5 if bullish_candle else v + 0.5 for v in closes]
        volumes = [1000] * (len(closes) - 1) + [3000]
        return pd.DataFrame({
            "Open": opens,
            "High": [max(o, v) + 1 for o, v in zip(opens, closes)],
            "Low": [min(o, v) - 1 for o, v in zip(opens, closes)],
            "Close": closes,
            "Volume": volumes,
        })

    bull = predict_next_day(frame(rising, True))
    bear = predict_next_day(frame(falling, False))
    assert bull["prediction"] == "Bullish"
    assert bear["prediction"] == "Bearish"
    assert bull["signed_score"] == -bear["signed_score"]
    assert bull["score"] == 100 - bear["score"]



def test_walk_forward_historical_probability_uses_only_matching_directional_signals():
    closes = [100 + i * 0.5 for i in range(90)]
    opens = [value - 0.2 for value in closes]
    frame = pd.DataFrame({
        "Open": opens,
        "High": [max(o, v) + 1 for o, v in zip(opens, closes)],
        "Low": [min(o, v) - 1 for o, v in zip(opens, closes)],
        "Close": closes,
        "Volume": [1000] * 90,
    })
    result = estimate_historical_directional_probability(
        frame, "bullish", lookback=40, min_samples=10
    )
    assert result["historical_samples"] >= 10
    assert result["historical_probability"] is not None
    assert result["historical_probability"] > 50
    assert result["probability_method"] == "walk_forward_historical_hit_rate"


def test_historical_probability_is_not_reported_with_too_few_samples():
    closes = [100 + i * 0.5 for i in range(45)]
    frame = pd.DataFrame({
        "Open": [value - 0.2 for value in closes],
        "High": [value + 1 for value in closes],
        "Low": [value - 1 for value in closes],
        "Close": closes,
        "Volume": [1000] * 45,
    })
    result = estimate_historical_directional_probability(
        frame, "bullish", lookback=10, min_samples=20
    )
    assert result["historical_probability"] is None

# Historical hit-rate regression coverage.
