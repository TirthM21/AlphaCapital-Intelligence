import numpy as np
import pandas as pd

from src.data.fetcher import YahooFinanceFetcher
from src.screening.quant_research import _ohlcv


def sample_frame():
    index = pd.date_range("2026-12-18", periods=4, freq="B")
    return pd.DataFrame(
        {
            "Open": [100.0, 101.0, 102.0, 103.0],
            "High": [103.0, 104.0, 105.0, 106.0],
            "Low": [99.0, 100.0, 101.0, 102.0],
            "Close": [101.0, 102.0, 103.0, np.nan],
            "Volume": [1000, 1100, 1200, 1300],
        },
        index=index,
    )


def test_price_normalizer_drops_incomplete_trailing_bar():
    frame = sample_frame()
    cleaned = YahooFinanceFetcher._normalize_price_frame(frame)

    assert len(cleaned) == 3
    assert cleaned.index[-1] == frame.index[-2]
    assert np.isfinite(cleaned[["Open", "High", "Low", "Close", "Volume"]].to_numpy()).all()
    assert (cleaned["Close"] > 0).all()


def test_price_normalizer_rejects_zero_volume_and_inconsistent_ohlc():
    frame = sample_frame().iloc[:3].copy()
    frame.loc[frame.index[0], "Volume"] = 0
    frame.loc[frame.index[1], "High"] = 99.0  # below open and close
    cleaned = YahooFinanceFetcher._normalize_price_frame(frame)

    assert list(cleaned.index) == [frame.index[2]]


def test_price_normalizer_flattens_yfinance_multiindex_columns():
    frame = sample_frame()
    frame.columns = pd.MultiIndex.from_product([["AAA.NS"], frame.columns])
    cleaned = YahooFinanceFetcher._normalize_price_frame(frame)

    assert {"Open", "High", "Low", "Close", "Volume"}.issubset(cleaned.columns)
    assert len(cleaned) == 3


def test_quant_research_ohlcv_uses_only_complete_positive_volume_bars():
    frame = sample_frame()
    frame.loc[frame.index[0], "Volume"] = 0
    frame.loc[frame.index[1], "Close"] = np.nan
    cleaned = _ohlcv(frame)

    assert list(cleaned.index) == [frame.index[2]]
