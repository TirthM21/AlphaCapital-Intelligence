"""ValueCharts-style volatility-adjusted relative price calculations.

Implements the calculation sequence disclosed in MicroQuant's public patent
US8612334B2: five-bar SMA of median price as the floating axis, a five-bar
average of max(high-low, abs(close-close[-1])) as the volatility measure,
and DVU = average volatility / 5.

This is an independent implementation of publicly disclosed calculations,
not MicroQuant's commercial software or a claim of exact platform parity.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


ZONE_BOUNDS = (-2.0, -1.0, 1.0, 2.0)
ZONE_LABELS = (
    "Significantly Undervalued",
    "Moderately Undervalued",
    "Fair Value",
    "Moderately Overvalued",
    "Significantly Overvalued",
)


def calculate_valuecharts(
    frame: pd.DataFrame,
    lookback: int = 5,
    volatility_scale: float = 5.0,
) -> pd.DataFrame:
    """Return OHLC expressed in dynamic volatility units around a floating axis.

    Formula:
      median = (high + low) / 2
      floating_axis = SMA(median, lookback)
      VM = max(high - low, abs(close - previous_close))
      DVU = SMA(VM, lookback) / volatility_scale
      VC_OHLC = (OHLC - floating_axis) / DVU

    The 5-bar / divide-by-5 settings reproduce the worked example disclosed
    in the patent. The input is not mutated. Incomplete warm-up rows remain NaN.
    """
    required = {"Open", "High", "Low", "Close"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing OHLC columns: {sorted(missing)}")
    if lookback < 1 or volatility_scale <= 0:
        raise ValueError("lookback and volatility_scale must be positive")

    data = frame.copy()
    for column in required:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    median_price = (data["High"] + data["Low"]) / 2.0
    floating_axis = median_price.rolling(lookback, min_periods=lookback).mean()
    intrabar_range = data["High"] - data["Low"]
    close_change = data["Close"].diff().abs()
    volatility_measure = pd.concat(
        [intrabar_range, close_change], axis=1
    ).max(axis=1, skipna=True)
    average_volatility = volatility_measure.rolling(
        lookback, min_periods=lookback
    ).mean()
    dvu = average_volatility / volatility_scale
    dvu = dvu.where(dvu > 0)

    data["floating_axis"] = floating_axis
    data["volatility_measure"] = volatility_measure
    data["dvu"] = dvu
    for source, target in (
        ("Open", "VC_Open"),
        ("High", "VC_High"),
        ("Low", "VC_Low"),
        ("Close", "VC_Close"),
    ):
        data[target] = (data[source] - floating_axis) / dvu

    data["VC_Zone"] = data["VC_Close"].map(classify_value_zone)
    return data


def classify_value_zone(value: float) -> str:
    """Map a normalized value to five readable zones.

    Public product material confirms five states and three color families,
    but does not publish all proprietary cut-offs. The ±1/±2 DVU thresholds
    are explicit, configurable display conventions—not asserted MicroQuant
    secret settings.
    """
    if pd.isna(value):
        return "Unavailable"
    if value <= ZONE_BOUNDS[0]:
        return ZONE_LABELS[0]
    if value <= ZONE_BOUNDS[1]:
        return ZONE_LABELS[1]
    if value < ZONE_BOUNDS[2]:
        return ZONE_LABELS[2]
    if value < ZONE_BOUNDS[3]:
        return ZONE_LABELS[3]
    return ZONE_LABELS[4]


def value_zone_color(zone: str) -> str:
    """Return the three-family palette described in MicroQuant's public guide."""
    if zone in (ZONE_LABELS[0], ZONE_LABELS[4]):
        return "#d9534f"  # red: significant extremes
    if zone in (ZONE_LABELS[1], ZONE_LABELS[3]):
        return "#f0c419"  # yellow: moderate valuation
    if zone == ZONE_LABELS[2]:
        return "#3caa65"  # green: fair value
    return "#888888"
