import numpy as np
import pandas as pd

from src.data.fetcher import YahooFinanceFetcher
from src.screening.quant_research import _ohlcv
from src.screening.extended_signals import _candidate_triple_barrier_levels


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



def test_extended_signal_engine_ignores_incomplete_final_bar():
    from src.screening.extended_signals import score_extended_signals

    rng = np.random.default_rng(2026)
    n = 260
    close = 500.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, n)))
    open_ = close * (1 + rng.normal(0, 0.002, n))
    frame = pd.DataFrame(
        {
            "Open": open_,
            "High": np.maximum(open_, close) * 1.01,
            "Low": np.minimum(open_, close) * 0.99,
            "Close": close,
            "Volume": rng.integers(100_000, 500_000, n),
        },
        index=pd.bdate_range("2025-12-01", periods=n),
    )
    frame.iloc[-1, frame.columns.get_loc("Close")] = np.nan

    result = score_extended_signals("TEST.NS", frame)

    assert "error" not in result
    assert np.isfinite(result["price"]) and result["price"] > 0
    assert np.isfinite(result["levels"]["sma_50"])
    assert np.isfinite(result["levels"]["sma_200"])



def test_volatility_scaled_levels_are_directional_and_require_confirmation():
    close = pd.Series(
        100.0 * np.exp(np.cumsum(np.linspace(-0.003, 0.004, 60))),
        index=pd.bdate_range("2026-01-01", periods=60),
    )

    bullish = _candidate_triple_barrier_levels(close, "bullish")
    bearish = _candidate_triple_barrier_levels(close, "bearish")

    assert bullish["target"] > close.iloc[-1] > bullish["stop"]
    assert bearish["stop"] > close.iloc[-1] > bearish["target"]
    assert bullish["risk_level_horizon_sessions"] == 5
    assert bullish["risk_level_method"] == "triple_barrier_volatility_scaled"
    assert _candidate_triple_barrier_levels(close, "neutral") == {}


def test_batch_download_force_refresh_bypasses_valid_cache(monkeypatch, tmp_path):
    fetcher = YahooFinanceFetcher(cache_dir=str(tmp_path))
    cached = sample_frame().iloc[:3].copy()
    cache_path = fetcher._get_cache_path("TEST.NS", "prices_2y_1d")
    fetcher._save_to_cache(cached, cache_path)
    monkeypatch.setattr(fetcher, "_is_cache_valid", lambda path: True)
    downloaded = sample_frame().iloc[:3].copy()
    calls = []
    download_options = []

    def fake_download(tickers, **kwargs):
        calls.append(list(tickers))
        download_options.append(kwargs)
        frame = downloaded.copy()
        return frame

    monkeypatch.setattr("src.data.fetcher.yf.download", fake_download)
    result = fetcher.batch_download(["TEST.NS"], period="2y", force_refresh=True)

    assert calls == [["TEST.NS"]]
    assert download_options[0]["auto_adjust"] is True
    assert "TEST.NS" in result
    assert len(result["TEST.NS"]) == 3

def test_triple_barrier_gap_through_stop_uses_opening_fill():
    from src.screening.quant_research import triple_barrier_labels

    n = 35
    close = np.full(n, 100.0)
    close[:25] = 100.0 + np.sin(np.arange(25)) * 0.8
    close[25:] = 100.0
    frame = pd.DataFrame(
        {
            "Open": close.copy(),
            "High": close + 0.5,
            "Low": close - 0.5,
            "Close": close,
            "Volume": np.full(n, 10000),
        },
        index=pd.bdate_range("2026-01-01", periods=n),
    )
    # At event 24, the next session opens below its volatility-scaled stop.
    frame.iloc[25, frame.columns.get_loc("Open")] = 90.0
    frame.iloc[25, frame.columns.get_loc("High")] = 91.0
    frame.iloc[25, frame.columns.get_loc("Low")] = 89.0
    frame.iloc[25, frame.columns.get_loc("Close")] = 90.5

    labels = triple_barrier_labels(frame, horizon=5, volatility_window=20, pt_sl=1.5)
    event = labels.iloc[24]

    assert event["label"] == -1
    assert event["event_end"] == frame.index[25]
    assert event["event_return"] < -0.05


def test_deflated_sharpe_ratio_accounts_for_number_of_trials():
    from src.screening.quant_research import deflated_sharpe_ratio

    rng = np.random.default_rng(17)
    returns = rng.normal(0.001, 0.01, 500)
    one_trial = deflated_sharpe_ratio(returns, n_trials=1)
    many_trials = deflated_sharpe_ratio(returns, n_trials=100)

    assert 0.0 <= many_trials["deflated_sharpe_ratio"] <= 1.0
    assert many_trials["deflated_sharpe_ratio"] <= one_trial["deflated_sharpe_ratio"]
    assert many_trials["trials"] == 100


def test_pbo_cscv_reports_valid_selection_diagnostic():
    from src.screening.quant_research import probability_of_backtest_overfitting

    rng = np.random.default_rng(2026)
    returns = rng.normal(0.0002, 0.01, (160, 12))
    result = probability_of_backtest_overfitting(returns, n_blocks=8)

    assert 0.0 <= result["pbo"] <= 1.0
    assert result["cscv_splits"] == 70
    assert result["n_strategies"] == 12


def test_value_chart_renders_dynamic_axis_without_tick_label_mismatch(tmp_path):
    from run_extended_scan import generate_aligned_bullish_charts

    prices = 100.0 + np.linspace(0, 2, 35)
    prices[-1] = 125.0  # Deliberate extreme observation expands the DVU axis.
    chart_data = []
    for i, close in enumerate(prices):
        open_price = close - 0.2
        chart_data.append({
            "Date": str(pd.Timestamp("2026-01-01") + pd.Timedelta(days=i)),
            "Open": open_price,
            "High": max(open_price, close) + 0.5,
            "Low": min(open_price, close) - 0.5,
            "Close": close,
        })

    result = generate_aligned_bullish_charts(
        [{"ticker": "CHARTTEST.NS", "combined_bias": "bullish",
          "quant_rank_score": 90.0, "chart_data": chart_data, "signals": []}],
        tmp_path,
        "test",
    )

    assert len(result) == 1
    assert result[0].exists()


def test_prediction_metrics_include_calibration_and_brier_skill():
    from src.screening.quant_research import evaluate_predictions

    y = np.array([0, 1, 0, 1, 0, 1] * 20)
    p = np.full(len(y), y.mean())
    metrics = evaluate_predictions(y, p, threshold=0.5)

    assert abs(metrics["brier_skill_score"]) < 1e-10
    assert metrics["expected_calibration_error"] < 1e-10
    assert metrics["observations"] == len(y)
    assert metrics["calibration_bins"]


def test_purged_walk_forward_never_trains_on_overlapping_event_labels():
    from src.screening.quant_research import PurgedWalkForwardSplit

    dates = pd.bdate_range("2025-01-01", periods=200)
    event_end = dates + pd.offsets.BDay(5)
    splitter = PurgedWalkForwardSplit(n_splits=5, min_train_fraction=0.5)
    folds = list(splitter.split(dates, event_end))

    assert folds
    for train_idx, test_idx in folds:
        test_start = dates[test_idx].min()
        assert (event_end[train_idx] < test_start).all()
        assert (dates[train_idx] < test_start).all()


def test_batch_download_retries_transient_provider_failure(monkeypatch, tmp_path):
    fetcher = YahooFinanceFetcher(cache_dir=str(tmp_path), max_retries=2, retry_delay=0)
    calls = []

    def flaky_download(tickers, **kwargs):
        calls.append(list(tickers))
        if len(calls) == 1:
            raise RuntimeError("temporary provider error")
        return sample_frame().iloc[:3].copy()

    monkeypatch.setattr("src.data.fetcher.yf.download", flaky_download)
    monkeypatch.setattr("src.data.fetcher.time.sleep", lambda seconds: None)
    result = fetcher.batch_download(["TEST.NS"], period="2y", force_refresh=True)

    assert len(calls) == 2
    assert "TEST.NS" in result
    assert len(result["TEST.NS"]) == 3


def test_cross_sectional_ranks_exclude_stale_asof_observations():
    from src.screening.quant_research import FACTOR_COLUMNS, assign_cross_sectional_ranks

    base = {key: float(i + 1) for i, key in enumerate(FACTOR_COLUMNS)}
    results = [
        {"ticker": "A", "date": "2026-12-24", "quant_factors": base},
        {"ticker": "B", "date": "2026-12-24", "quant_factors": {**base, "mom_63": 99.0}},
        {"ticker": "STALE", "date": "2026-12-23", "quant_factors": {**base, "mom_63": 999.0}},
    ]
    ranked = assign_cross_sectional_ranks(results)

    assert ranked[0]["quant_rank_status"] == "ranked"
    assert ranked[1]["quant_rank_status"] == "ranked"
    assert ranked[2]["quant_rank_status"] == "stale_as_of"
    assert ranked[2]["quant_rank_score"] is None
    assert ranked[0]["quant_rank_as_of"] == "2026-12-24"
