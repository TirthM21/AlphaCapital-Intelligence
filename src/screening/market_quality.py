"""Liquidity, volume-pressure and adaptive Kalman trend features.

The Kalman filter is a local-linear-trend state estimator, not a price oracle.
All features use only bars present in the supplied frame (important for backtests).
"""
import numpy as np
import pandas as pd


MIN_AVG_TURNOVER_INR = 20_000_000  # INR 2 crore average daily traded value


def kalman_local_trend(log_prices):
    """Return filtered level and slope for a 2-state local linear trend model."""
    values = np.asarray(log_prices, dtype=float)
    if len(values) < 20 or not np.isfinite(values).all():
        return np.nan, np.nan, np.nan
    transition = np.array([[1.0, 1.0], [0.0, 1.0]])
    observation = np.array([[1.0, 0.0]])
    q = np.diag([1e-6, 1e-7])
    r = max(float(np.nanvar(np.diff(values[-60:]))) * 0.25, 1e-7)
    state = np.array([values[0], 0.0])
    covariance = np.eye(2)
    innovations = []
    for measurement in values[1:]:
        state = transition @ state
        covariance = transition @ covariance @ transition.T + q
        residual = float(measurement - (observation @ state)[0])
        innovation_var = float((observation @ covariance @ observation.T)[0, 0] + r)
        gain = (covariance @ observation.T) / innovation_var
        state = state + gain[:, 0] * residual
        covariance = (np.eye(2) - gain @ observation) @ covariance
        innovations.append(residual / np.sqrt(max(innovation_var, 1e-12)))
    innovation_z = float(innovations[-1]) if innovations else np.nan
    return float(state[0]), float(state[1]), innovation_z


def calculate_market_quality(frame, direction=None):
    """Calculate liquidity/volume/Kalman features; no future bars are accessed."""
    result = {
        "avg_turnover_20d_inr": np.nan, "median_turnover_60d_inr": np.nan,
        "relative_volume_20d": np.nan, "up_down_volume_ratio_20d": np.nan,
        "amihud_illiquidity_20d": np.nan, "kalman_trend_bps_per_day": np.nan,
        "kalman_innovation_z": np.nan, "liquidity_score": 0.0,
        "volume_pressure_score": 0.0, "kalman_directional_score": 0.0,
        "market_quality_eligible": False,
    }
    if frame is None or frame.empty or not {"Close", "Volume"}.issubset(frame.columns):
        return result
    close = pd.to_numeric(frame["Close"], errors="coerce").dropna()
    volume = pd.to_numeric(frame["Volume"], errors="coerce").reindex(close.index)
    turnover = close * volume
    turnover20 = turnover.tail(20).dropna()
    turnover60 = turnover.tail(60).dropna()
    if len(turnover20) < 15 or len(close) < 60:
        return result
    avg_turnover = float(turnover20.mean())
    median_turnover = float(turnover60.median()) if len(turnover60) else np.nan
    returns = close.pct_change()
    relative_volume = float(volume.iloc[-1] / volume.tail(20).iloc[:-1].mean()) if len(volume.tail(20)) > 1 and volume.tail(20).iloc[:-1].mean() > 0 else np.nan
    up = returns.tail(20) > 0
    down = returns.tail(20) < 0
    up_vol = float(volume.tail(20)[up].sum())
    down_vol = float(volume.tail(20)[down].sum())
    pressure = up_vol / down_vol if down_vol > 0 else (2.0 if up_vol > 0 else np.nan)
    amihud = float((returns.abs() / turnover.replace(0, np.nan)).tail(20).dropna().mean()) if len(turnover) else np.nan
    _, slope, innovation = kalman_local_trend(np.log(close.tail(120).values))
    liquidity_score = float(np.clip(np.log1p(avg_turnover / 1e7) / np.log1p(100), 0, 1) * 100)
    aligned_pressure = pressure if direction != "bearish" else (1.0 / pressure if pressure > 0 else np.nan)
    volume_score = float(np.clip(50 + 25 * np.tanh(np.log(max(aligned_pressure, 1e-6))), 0, 100)) if np.isfinite(aligned_pressure) else 0.0
    directional_slope = slope if direction == "bullish" else (-slope if direction == "bearish" else 0.0)
    directional_score = float(50 + 50 * np.tanh(directional_slope * 1000)) if np.isfinite(directional_slope) else 50.0
    result.update({
        "avg_turnover_20d_inr": round(avg_turnover, 2),
        "median_turnover_60d_inr": round(median_turnover, 2) if np.isfinite(median_turnover) else np.nan,
        "relative_volume_20d": round(relative_volume, 3) if np.isfinite(relative_volume) else np.nan,
        "up_down_volume_ratio_20d": round(pressure, 3) if np.isfinite(pressure) else np.nan,
        "amihud_illiquidity_20d": amihud,
        "kalman_trend_bps_per_day": round(slope * 10000, 3) if np.isfinite(slope) else np.nan,
        "kalman_innovation_z": round(innovation, 3) if np.isfinite(innovation) else np.nan,
        "liquidity_score": round(liquidity_score, 2),
        "volume_pressure_score": round(volume_score, 2),
        "kalman_directional_score": directional_score,
        "market_quality_eligible": bool(avg_turnover >= MIN_AVG_TURNOVER_INR),
    })
    return result
