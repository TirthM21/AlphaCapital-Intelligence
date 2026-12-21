import numpy as np
import pandas as pd
import pytest

from src.analysis.valuecharts import (
    calculate_valuecharts,
    classify_value_zone,
    value_zone_color,
    ZONE_LABELS,
)


def sample_ohlc(n=12):
    close = np.linspace(100, 111, n)
    return pd.DataFrame({
        "Open": close - 0.4,
        "High": close + 1.0,
        "Low": close - 1.0,
        "Close": close,
    })


def test_valuecharts_uses_five_bar_floating_axis_and_dvu():
    frame = sample_ohlc()
    result = calculate_valuecharts(frame)
    median = (frame["High"] + frame["Low"]) / 2
    expected_axis = median.rolling(5).mean()
    vm = pd.concat([
        frame["High"] - frame["Low"],
        frame["Close"].diff().abs(),
    ], axis=1).max(axis=1)
    expected_dvu = vm.rolling(5).mean() / 5

    pd.testing.assert_series_equal(
        result["floating_axis"], expected_axis, check_names=False
    )
    pd.testing.assert_series_equal(result["dvu"], expected_dvu, check_names=False)
    assert result.loc[4, "VC_Close"] == pytest.approx(
        (frame.loc[4, "Close"] - expected_axis.loc[4]) / expected_dvu.loc[4]
    )


def test_valuecharts_warmup_rows_are_unavailable():
    result = calculate_valuecharts(sample_ohlc())
    assert result["VC_Close"].iloc[:4].isna().all()
    assert result["VC_Close"].iloc[4:].notna().all()
    assert result["VC_Zone"].iloc[:4].eq("Unavailable").all()


def test_five_zone_classification_and_three_color_families():
    assert [classify_value_zone(v) for v in (-2.5, -1.5, 0, 1.5, 2.5)] == list(ZONE_LABELS)
    assert value_zone_color(ZONE_LABELS[0]) == value_zone_color(ZONE_LABELS[4])
    assert value_zone_color(ZONE_LABELS[1]) == value_zone_color(ZONE_LABELS[3])
    assert value_zone_color(ZONE_LABELS[2]) != value_zone_color(ZONE_LABELS[1])


def test_invalid_input_is_rejected():
    with pytest.raises(ValueError):
        calculate_valuecharts(pd.DataFrame({"Close": [1, 2, 3]}))
