import numpy as np
import pandas as pd

from src.screening.market_quality import calculate_market_quality, kalman_local_trend


def test_kalman_local_trend_recovers_positive_drift():
    values = np.log(np.linspace(100, 150, 160))
    level, slope, innovation = kalman_local_trend(values)
    assert np.isfinite(level)
    assert slope > 0
    assert np.isfinite(innovation)


def test_market_quality_reports_liquidity_and_volume_features():
    idx = pd.date_range("2024-01-01", periods=100, freq="B")
    close = pd.Series(np.linspace(100, 120, 100), index=idx)
    volume = pd.Series(300_000, index=idx)
    frame = pd.DataFrame({"Close": close, "Volume": volume})
    metrics = calculate_market_quality(frame, "bullish")
    assert metrics["market_quality_eligible"] is True
    assert metrics["avg_turnover_20d_inr"] > 20_000_000
    assert metrics["kalman_trend_bps_per_day"] > 0
