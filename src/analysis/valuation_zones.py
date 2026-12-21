import numpy as np
import pandas as pd


ZONE_LABELS = ("Deep Value", "Undervalued", "Neutral", "Overvalued", "Extended")


def calculate_relative_valuation_zones(close: pd.Series, window: int = 252, min_periods: int = 60) -> pd.DataFrame:
    """Calculate independent rolling price-relative zones, not intrinsic value."""
    if not isinstance(close, pd.Series):
        close = pd.Series(close)
    if window < 2 or min_periods < 2 or min_periods > window:
        raise ValueError("Require window >= 2 and 2 <= min_periods <= window")
    prices = pd.to_numeric(close, errors="coerce").astype(float)
    prices = prices.where(np.isfinite(prices) & (prices > 0))
    log_prices = np.log(prices)
    center_log = log_prices.rolling(window=window, min_periods=min_periods).mean()
    scale = log_prices.rolling(window=window, min_periods=min_periods).std(ddof=0)
    scale = scale.where(scale > np.finfo(float).eps)
    score = (log_prices - center_log) / scale
    result = pd.DataFrame(index=close.index)
    result["score"] = score
    result["center"] = np.exp(center_log)
    result["lower_2"] = np.exp(center_log - 2 * scale)
    result["lower_1"] = np.exp(center_log - scale)
    result["upper_1"] = np.exp(center_log + scale)
    result["upper_2"] = np.exp(center_log + 2 * scale)
    conditions = [score <= -2, (score > -2) & (score <= -1), (score > -1) & (score <= 1), (score > 1) & (score <= 2), score > 2]
    result["zone"] = np.select(conditions, ZONE_LABELS, default="Insufficient Data")
    return result
