"""Extended screening signals for diverse trading strategies.

This module provides detection for a wide range of trading signals including
momentum, trend reversals, crossovers, and price patterns.
"""

import numpy as np
import logging
from typing import Dict, List

import pandas as pd

from .indicators import (
    calculate_rsi,
    calculate_sma,
    calculate_ema,
    calculate_macd,
    calculate_mfi,
    calculate_cci,
    calculate_ttm_squeeze,
    calculate_psar,
    detect_volume_spike,
    calculate_atr,
    detect_nr4_nr7,
    detect_higher_hl,

    detect_vsa_signals,
    find_support_resistance,
    predict_next_day,
    calculate_aroon,
    calculate_fibonacci_levels,
    detect_candlestick_patterns,
    calculate_keltner_channels
)

from .quant_research import lorentzian_knn_score, latest_factor_snapshot, _ohlcv

logger = logging.getLogger(__name__)


# Only directional evidence belongs in these lists. Oversold/overbought,
# support/resistance proximity, volume spikes and volatility squeezes are
# context/setup conditions, not directional confirmations by themselves.
BULLISH_SIGNAL_TOKENS = (
    "Bullish",
    "Golden Cross",
    "Higher High / Higher Low Trend",
    "Upper Keltner Breakout",
    "52-Week High Breakout",
    "Aroon Bullish Crossover",
    "MACD Momentum Improving",
    "Lorentzian KNN (Bullish",
)

BULLISH_REVERSAL_TOKENS = (
    "Bullish RSI Divergence",
    "Candlestick: Bullish Engulfing",
    "Candlestick: Hammer",
    "Candlestick: Morning Star",
)

BEARISH_SIGNAL_TOKENS = (
    "Bearish",
    "Death Cross",
    "Lower High / Lower Low Trend",
    "52-Week Low",
    "Lower Keltner Breakdown",
    "VSA: No Demand",
    "MACD Momentum Deteriorating",
    "Candlestick: Shooting Star",
    "Lorentzian KNN (Bearish",
)

def _signal_direction(signal: str) -> str:
    """Return a direction only for explicit directional evidence."""
    if any(token in signal for token in BULLISH_SIGNAL_TOKENS + BULLISH_REVERSAL_TOKENS):
        return "bullish"
    if any(token in signal for token in BEARISH_SIGNAL_TOKENS):
        return "bearish"
    return "neutral"

def _summarize_signal_direction(signals: List[str]) -> Dict:
    """Summarize directional evidence without forcing a false consensus."""
    bullish = sum(_signal_direction(signal) == "bullish" for signal in signals)
    bearish = sum(_signal_direction(signal) == "bearish" for signal in signals)
    if bullish and bearish:
        # Do not hide opposing evidence behind a simple majority count.
        bias = "mixed"
    elif bullish:
        bias = "bullish"
    elif bearish:
        bias = "bearish"
    else:
        bias = "neutral"
    return {
        "bullish_score": bullish,
        "bearish_score": bearish,
        "directional_bias": bias,
        "conflicting_signals": bool(bullish and bearish),
    }


def _combine_directional_views(technical_bias: str, forecast_bias: str) -> Dict:
    """Reconcile technical evidence and the forecast without hiding disagreement."""
    if technical_bias in ("bullish", "bearish") and forecast_bias in ("bullish", "bearish"):
        if technical_bias == forecast_bias:
            return {"combined_bias": technical_bias, "bias_status": "aligned"}
        return {"combined_bias": "mixed", "bias_status": "conflict"}
    if technical_bias in ("bullish", "bearish"):
        return {"combined_bias": "unconfirmed", "bias_status": "technical_only"}
    if forecast_bias in ("bullish", "bearish"):
        return {"combined_bias": "unconfirmed", "bias_status": "forecast_only"}
    return {"combined_bias": "neutral", "bias_status": "no_directional_confirmation"}


def _is_valid_number(value: float) -> bool:
    return value is not None and not pd.isna(value) and np.isfinite(value)


def _candidate_triple_barrier_levels(
    close: pd.Series,
    bias: str,
    horizon: int = 5,
    volatility_window: int = 20,
    barrier_multiple: float = 1.5,
) -> Dict:
    """Create research-style volatility-scaled scenario levels, not calibrated forecasts."""
    if bias not in ("bullish", "bearish") or len(close) < volatility_window + 1:
        return {}

    prices = pd.to_numeric(close, errors="coerce").replace([np.inf, -np.inf], np.nan)
    returns = np.log(prices).diff().dropna().tail(volatility_window)
    sigma = returns.std(ddof=1)
    entry = prices.iloc[-1]
    if not _is_valid_number(sigma) or sigma <= 0 or not _is_valid_number(entry) or entry <= 0:
        return {}

    log_barrier = barrier_multiple * float(sigma) * np.sqrt(horizon)
    upper = float(entry * np.exp(log_barrier))
    lower = float(entry * np.exp(-log_barrier))
    if bias == "bullish":
        target, stop = upper, lower
    else:
        target, stop = lower, upper

    return {
        "target": round(target, 2),
        "stop": round(stop, 2),
        "risk_level_method": "triple_barrier_volatility_scaled",
        "risk_level_horizon_sessions": horizon,
        "risk_level_volatility_window": volatility_window,
        "risk_level_barrier_multiple": barrier_multiple,
    }


def _append_signal(signals: List[str], signal: str) -> None:
    if signal and signal not in signals:
        signals.append(signal)

def detect_crossover(series_fast: pd.Series, series_slow: pd.Series) -> str:
    """Detect if fast series crossed above or below the slow series."""
    if len(series_fast) < 2 or len(series_slow) < 2:
        return "none"
    
    if series_fast.iloc[-2] <= series_slow.iloc[-2] and series_fast.iloc[-1] > series_slow.iloc[-1]:
        return "bullish"
    elif series_fast.iloc[-2] >= series_slow.iloc[-2] and series_fast.iloc[-1] < series_slow.iloc[-1]:
        return "bearish"
    return "none"

def detect_inside_bar(df: pd.DataFrame) -> bool:
    """Detect if the current bar is inside the previous bar."""
    if len(df) < 2:
        return False
    
    curr = df.iloc[-1]
    prev = df.iloc[-2]
    
    return (curr['High'] < prev['High']) and (curr['Low'] > prev['Low'])

def detect_divergence(prices: pd.Series, indicator: pd.Series, window: int = 40) -> str:
    """Detect bullish or bearish divergence."""
    if len(prices) < window or len(indicator) < window:
        return "none"
        
    # Look for last 2 lows in price
    price_lows = []
    ind_lows = []
    
    # Simple check for the last 40 days - find 2 swing lows
    for i in range(5, window - 5):
        if prices.iloc[-i] < prices.iloc[-i+5] and prices.iloc[-i] < prices.iloc[-i-5]:
            price_lows.append(-i)
            ind_lows.append(indicator.iloc[-i])
            if len(price_lows) >= 2: break
            
    if len(price_lows) >= 2:
        # Bullish: Lower low in price, higher low in indicator
        if prices.iloc[price_lows[0]] < prices.iloc[price_lows[1]] and ind_lows[0] > ind_lows[1]:
            return "bullish"
            
    # Bearish: Higher high in price, lower high in indicator
    price_highs = []
    ind_highs = []
    for i in range(5, window - 5):
        if prices.iloc[-i] > prices.iloc[-i+5] and prices.iloc[-i] > prices.iloc[-i-5]:
            price_highs.append(-i)
            ind_highs.append(indicator.iloc[-i])
            if len(price_highs) >= 2: break
            
    if len(price_highs) >= 2:
        if prices.iloc[price_highs[0]] > prices.iloc[price_highs[1]] and ind_highs[0] < ind_highs[1]:
            return "bearish"
            
    return "none"

def score_extended_signals(ticker: str, df: pd.DataFrame) -> Dict:
    """Generate signals only from complete, internally valid OHLCV bars."""
    try:
        df = _ohlcv(df)
    except (ValueError, TypeError, KeyError) as exc:
        return {"ticker": ticker, "error": f"Invalid OHLCV data: {exc}"}
    if len(df) < 200:
        return {'ticker': ticker, 'error': 'Insufficient complete OHLCV data'}
    
    signals = []
    
    close = df['Close']
    high = df['High']
    low = df['Low']
    vol = df['Volume']
    
    # 1. Moving Averages
    sma_50 = calculate_sma(close, 50)
    sma_200 = calculate_sma(close, 200)
    ema_9 = calculate_ema(close, 9)
    ema_21 = calculate_ema(close, 21)
    
    macd_line, macd_signal, macd_hist = calculate_macd(close)

    # Golden / Death Cross
    ma_cross = detect_crossover(sma_50, sma_200)
    if ma_cross == "bullish":
        _append_signal(signals, "Golden Cross")
    elif ma_cross == "bearish":
        _append_signal(signals, "Death Cross")
        
    # EMA Cross (Short term)
    ema_cross = detect_crossover(ema_9, ema_21)
    if ema_cross == "bullish":
        _append_signal(signals, "Bullish 9/21 EMA Cross")
    elif ema_cross == "bearish":
        _append_signal(signals, "Bearish 9/21 EMA Cross")

    macd_cross = detect_crossover(macd_line, macd_signal)
    if macd_cross == "bullish":
        _append_signal(signals, "Bullish MACD Cross")
    elif macd_cross == "bearish":
        _append_signal(signals, "Bearish MACD Cross")
    elif len(macd_hist) >= 2 and _is_valid_number(macd_hist.iloc[-1]) and _is_valid_number(macd_hist.iloc[-2]):
        if macd_hist.iloc[-1] > macd_hist.iloc[-2] > 0:
            _append_signal(signals, "MACD Momentum Improving")
        elif macd_hist.iloc[-1] < macd_hist.iloc[-2] < 0:
            _append_signal(signals, "MACD Momentum Deteriorating")
    
    # 2. Momentum Indicators
    rsi = calculate_rsi(close, 14)
    mfi = calculate_mfi(high, low, close, vol, 14)
    cci = calculate_cci(high, low, close, 20)
    
    latest_rsi = rsi.iloc[-1]
    latest_mfi = mfi.iloc[-1]
    latest_cci = cci.iloc[-1]
    
    if _is_valid_number(latest_rsi):
        if latest_rsi > 70:
            _append_signal(signals, "RSI Overbought")
        elif latest_rsi < 30:
            _append_signal(signals, "RSI Oversold")
    
    # RSI Divergence
    rsi_div = detect_divergence(close, rsi)
    if rsi_div == "bullish":
        _append_signal(signals, "Bullish RSI Divergence")
    elif rsi_div == "bearish":
        _append_signal(signals, "Bearish RSI Divergence")
    
    if _is_valid_number(latest_mfi):
        if latest_mfi > 80:
            _append_signal(signals, "MFI High")
        elif latest_mfi < 20:
            _append_signal(signals, "MFI Low")
    
    if _is_valid_number(latest_cci):
        if latest_cci > 100:
            _append_signal(signals, "CCI High")
        elif latest_cci < -100:
            _append_signal(signals, "CCI Low")
    
    # 3. Volume
    if detect_volume_spike(vol, vol.iloc[-1], threshold=2.0):
        _append_signal(signals, "Volume Breakout (>2x)")
        
    # 4. Price Patterns
    if detect_inside_bar(df):
        _append_signal(signals, "Inside Bar")
        
    week_52_high = df['High'].shift(1).rolling(252, min_periods=200).max().iloc[-1]
    week_52_low = df['Low'].shift(1).rolling(252, min_periods=200).min().iloc[-1]

    if _is_valid_number(week_52_high) and close.iloc[-1] > week_52_high:
        _append_signal(signals, "52-Week High Breakout")
    elif _is_valid_number(week_52_low) and close.iloc[-1] < week_52_low:
        _append_signal(signals, "52-Week Low")
        
    # 5. Volatility & Trend
    psar = calculate_psar(high, low)
    if len(psar) >= 2 and _is_valid_number(psar.iloc[-1]) and _is_valid_number(psar.iloc[-2]):
        if psar.iloc[-1] < close.iloc[-1] and psar.iloc[-2] >= close.iloc[-2]:
            _append_signal(signals, "PSAR Trend Reversal (Bullish)")
        elif psar.iloc[-1] > close.iloc[-1] and psar.iloc[-2] <= close.iloc[-2]:
            _append_signal(signals, "PSAR Trend Reversal (Bearish)")
    # 13. TTM Squeeze Detection
    squeeze_series = calculate_ttm_squeeze(close, df['Low'], df['High'])
    squeeze = squeeze_series.iloc[-1]
    if squeeze:
        _append_signal(signals, "TTM Squeeze (Potential Breakout)")
        
    # 14. Keltner Channels
    k_mid, k_upper, k_lower = calculate_keltner_channels(df['High'], df['Low'], close)
    curr_price = close.iloc[-1]
    
    if _is_valid_number(k_upper.iloc[-1]) and curr_price > k_upper.iloc[-1]:
        _append_signal(signals, "Upper Keltner Breakout (Bullish Momentum)")
    elif _is_valid_number(k_lower.iloc[-1]) and curr_price < k_lower.iloc[-1]:
        _append_signal(signals, "Lower Keltner Breakdown (Bearish Momentum)")
    
    # Check for Keltner squeeze (narrow bands)
    k_range = (k_upper - k_lower) / k_mid
    if _is_valid_number(k_range.iloc[-1]) and _is_valid_number(k_range.tail(20).mean()) and k_range.iloc[-1] < k_range.tail(20).mean() * 0.8:
        _append_signal(signals, "Keltner Band Compression (Volatility Squeeze)")
    elif len(squeeze_series) >= 2 and bool(squeeze_series.iloc[-2]) and not bool(squeeze_series.iloc[-1]):
        _append_signal(signals, "Squeeze Breakout")
        
    # ATR Expansion
    atr = calculate_atr(high, low, close, 14)
    if len(atr) >= 2 and _is_valid_number(atr.iloc[-1]) and _is_valid_number(atr.iloc[-2]) and atr.iloc[-2] > 0:
        if atr.iloc[-1] > atr.iloc[-2] * 1.5:
            _append_signal(signals, "ATR Expansion (Volatility Jump)")
        
    # 6. Advanced Patterns
    nr = detect_nr4_nr7(df)
    if nr != "none":
        _append_signal(signals, f"Narrow Range ({nr}) - Consolidation")
        
    hl = detect_higher_hl(df)
    if hl == "higher_hl":
        _append_signal(signals, "Higher High / Higher Low Trend")
    elif hl == "lower_hl":
        _append_signal(signals, "Lower High / Lower Low Trend")
        
    lorentz_score = lorentzian_knn_score(df)
    if lorentz_score >= 70:
        _append_signal(signals, f"Lorentzian KNN (Bullish; score {lorentz_score:.1f}/100)")
    elif lorentz_score <= 30:
        _append_signal(signals, f"Lorentzian KNN (Bearish; score {lorentz_score:.1f}/100)")
        
    # 7. VSA Analysis
    vsa = detect_vsa_signals(df)
    for v in vsa:
        _append_signal(signals, f"VSA: {v}")
        
    # 8. Support / Resistance
    sr = find_support_resistance(df)
    if sr.get('resistance_52w', 0) and close.iloc[-1] > sr['resistance_52w'] * 0.98:
        _append_signal(signals, "Near 52-Week High Case")
    if sr.get('support_52w', 0) and close.iloc[-1] < sr['support_52w'] * 1.02:
        _append_signal(signals, "Near 52-Week Support (reversal unconfirmed)")
        
    # 8b. Fibonacci Awareness
    fib = calculate_fibonacci_levels(sr['resistance_52w'], sr['support_52w'])
    curr_price = close.iloc[-1]
    for lvl, price in fib.items():
        if price and abs(curr_price - price) / price < 0.01:
            _append_signal(signals, f"Near Fibonacci Level: {lvl}")
            
    # 9. Aroon Crossover
    aroon_up, aroon_down = calculate_aroon(high, low)
    if len(aroon_up) >= 2 and _is_valid_number(aroon_up.iloc[-1]) and _is_valid_number(aroon_up.iloc[-2]):
        if aroon_up.iloc[-1] > 70 and aroon_up.iloc[-2] <= 70:
            _append_signal(signals, "Aroon Bullish Crossover")
        if _is_valid_number(aroon_down.iloc[-1]) and _is_valid_number(aroon_down.iloc[-2]) and aroon_down.iloc[-1] > 70 and aroon_down.iloc[-2] <= 70:
            _append_signal(signals, "Aroon Bearish Crossover")
        
    # 10. Candlestick Patterns
    candles = detect_candlestick_patterns(df)
    for c in candles:
        _append_signal(signals, f"Candlestick: {c}")

    # 11. Next Day AI Prediction
    pred_data = predict_next_day(df)
    prediction_text = (
        f"Next-session rule-based estimate: {pred_data['prediction']} "
        f"(rule-based score {pred_data['confidence']}/100; not a probability)"
    )

    # Keep the forecast and the detected technical signals separate, then
    # publish one reconciled view that explicitly marks disagreement.
    direction_summary = _summarize_signal_direction(signals)
    forecast_bias = pred_data["prediction"].lower()
    combined_summary = _combine_directional_views(
        direction_summary["directional_bias"], forecast_bias
    )
    prediction_score = pred_data["score"]
    # Do not publish the old heuristic hit rate as strategy performance.
    # A valid strategy hit rate requires the complete entry/exit logic to be
    # evaluated out-of-sample with costs and overlapping-label purging.
    historical_probability = {
        "historical_probability": None,
        "historical_samples": 0,
        "historical_hits": 0,
        "probability_method": "not_strategy_validated",
    }
    quant_factors = latest_factor_snapshot(df)
    # Publish scenario levels only when technical direction and forecast agree.
    # These are volatility-scaled research barriers, not calibrated price forecasts.
    risk_levels = {}
    if combined_summary.get("combined_bias") in ("bullish", "bearish") and combined_summary.get("bias_status") == "aligned":
        risk_levels = _candidate_triple_barrier_levels(close, combined_summary["combined_bias"])

    return {
        'ticker': ticker,
        'signals': signals,
        'price': round(close.iloc[-1], 2),
        'rsi': round(latest_rsi, 1),
        'volume_ratio': round(vol.iloc[-1] / vol.iloc[-50:-1].mean(), 2) if len(vol) > 50 else 1.0,
        'prediction_score': prediction_score,
        'forecast_signed_score': pred_data.get('signed_score', 0),
        'forecast_bias': forecast_bias,
        'forecast_strength': pred_data.get('confidence', 0),
        'lorentzian': round(lorentz_score, 1),
        'lorentzian_method': 'lorentzian_distance_knn_5d_matured_labels',
        'quant_factors': quant_factors,
        **direction_summary,
        **combined_summary,
        'next_day_forecast': prediction_text,
        **historical_probability,
        'levels': sr,
        'fib_levels': fib,
        **risk_levels
    }
