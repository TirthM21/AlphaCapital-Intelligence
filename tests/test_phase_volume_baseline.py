import pandas as pd

from src.screening.phase_indicators import classify_phase


def test_phase_volume_expansion_uses_previous_20_sessions_only():
    close = pd.Series([100.0 + i * 0.2 for i in range(260)])
    volume = pd.Series([100.0] * 259 + [121.0])
    frame = pd.DataFrame(
        {
            "Open": close - 0.1,
            "High": close + 1.0,
            "Low": close - 1.0,
            "Close": close,
            "Volume": volume,
        }
    )

    result = classify_phase(frame, float(close.iloc[-1]))

    assert result["phase"] == 2
    assert any("Volume expansion" in reason for reason in result["reasons"])
