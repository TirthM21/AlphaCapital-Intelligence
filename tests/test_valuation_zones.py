import numpy as np
import pandas as pd
from src.analysis.valuation_zones import calculate_relative_valuation_zones


def test_output_schema_and_valid_zone():
    result = calculate_relative_valuation_zones(pd.Series(np.linspace(100, 120, 90)), window=60, min_periods=30)
    assert {"score", "center", "lower_2", "lower_1", "upper_1", "upper_2", "zone"} <= set(result.columns)
    assert result["zone"].iloc[-1] in {"Deep Value", "Undervalued", "Neutral", "Overvalued", "Extended"}


def test_deep_value_and_extended_thresholds():
    low = calculate_relative_valuation_zones(pd.Series([100.0] * 59 + [50.0]), window=60, min_periods=30)
    high = calculate_relative_valuation_zones(pd.Series([100.0] * 59 + [150.0]), window=60, min_periods=30)
    assert low["score"].iloc[-1] < -2 and low["zone"].iloc[-1] == "Deep Value"
    assert high["score"].iloc[-1] > 2 and high["zone"].iloc[-1] == "Extended"


def test_invalid_prices_remain_unclassified():
    result = calculate_relative_valuation_zones(pd.Series([100.0, 0.0, np.nan, 100.0]), window=4, min_periods=3)
    assert result["zone"].iloc[-1] == "Insufficient Data"


def test_invalid_window_raises():
    with np.testing.assert_raises(ValueError):
        calculate_relative_valuation_zones(pd.Series([1, 2, 3]), window=1)
