from src.screening.extended_signals import _summarize_signal_direction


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
