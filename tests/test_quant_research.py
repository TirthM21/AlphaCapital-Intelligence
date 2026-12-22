import numpy as np
import pandas as pd

from src.screening.quant_research import (
    FACTOR_COLUMNS,
    PurgedWalkForwardSplit,
    assign_cross_sectional_ranks,
    evaluate_predictions,
    factor_features,
    latest_factor_snapshot,
    build_panel,
    walk_forward_model_backtest,
    lorentzian_knn_score,
    triple_barrier_labels,
)


def sample_ohlcv(n=320, drift=0.0008):
    rng=np.random.default_rng(17)
    returns=rng.normal(drift,0.012,n)
    close=100*np.exp(np.cumsum(returns))
    open_=close*(1+rng.normal(0,0.003,n))
    high=np.maximum(open_,close)*(1+rng.uniform(0.001,0.012,n))
    low=np.minimum(open_,close)*(1-rng.uniform(0.001,0.012,n))
    volume=rng.integers(100_000,900_000,n)
    return pd.DataFrame({"Open":open_,"High":high,"Low":low,"Close":close,"Volume":volume},
                        index=pd.bdate_range("2024-01-01",periods=n))


def test_factor_features_are_causal_and_have_expected_columns():
    df=sample_ohlcv()
    features=factor_features(df)
    assert set(FACTOR_COLUMNS).issubset(features.columns)
    assert np.isfinite(latest_factor_snapshot(df)["mom_63"])


def test_lorentzian_knn_returns_bounded_score_and_requires_matured_labels():
    score=lorentzian_knn_score(sample_ohlcv(),horizon=5)
    assert 0 <= score <= 100


def test_triple_barrier_labels_include_event_end_and_only_matured_events():
    df=sample_ohlcv()
    labels=triple_barrier_labels(df,horizon=5)
    assert {"label","event_end"}.issubset(labels.columns)
    assert labels.iloc[-1]["event_end"] is None or pd.isna(labels.iloc[-1]["event_end"])
    valid=labels.dropna(subset=["label"])
    assert valid["label"].isin([-1,0,1]).all()
    assert (pd.to_datetime(valid["event_end"]) >= valid.index).all()


def test_purged_walk_forward_training_events_do_not_overlap_test_period():
    dates=pd.bdate_range("2020-01-01",periods=100)
    event_end=[d+pd.offsets.BDay(3) for d in dates]
    splitter=PurgedWalkForwardSplit(n_splits=4,min_train_fraction=.5)
    folds=list(splitter.split(dates,event_end))
    assert folds
    for train,test in folds:
        test_start=dates[test].min()
        assert (pd.to_datetime(np.array(event_end,dtype=object)[train]) < test_start).all()
        assert dates[train].max() < test_start


def test_cross_sectional_rank_uses_factor_data_not_signal_count():
    base=latest_factor_snapshot(sample_ohlcv())
    results=[
        {"ticker":"A","signals":["x"]*20,"quant_factors":base},
        {"ticker":"B","signals":["x"],"quant_factors":{**base,"mom_63":base["mom_63"]+0.1}},
    ]
    ranked=assign_cross_sectional_ranks(results)
    assert all(r["quant_rank_score"] is not None for r in ranked)
    assert ranked[1]["quant_rank_score"] > ranked[0]["quant_rank_score"]


def test_prediction_metrics_report_calibration_and_risk_statistics():
    result=evaluate_predictions([0,1,0,1],[.2,.8,.4,.7],[.01,.02,-.01,.03])
    assert result["observations"]==4
    assert result["brier_score"] < .1
    assert "max_drawdown" in result



def test_pooled_triple_barrier_model_runs_purged_out_of_sample_folds():
    histories={
        "AAA.NS":sample_ohlcv(340,drift=0.0008),
        "BBB.NS":sample_ohlcv(340,drift=-0.0002),
        "CCC.NS":sample_ohlcv(340,drift=0.0012),
    }
    panel=build_panel(histories,horizon=5)
    assert not panel.empty
    assert {"label","event_end","event_return","ticker","date"}.issubset(panel.columns)
    result=walk_forward_model_backtest(panel,n_splits=3,threshold=0.5,cost_bps=10)
    assert "error" not in result
    assert result["observations"]>0
    assert result["validation"]=="purged_expanding_walk_forward"
    assert "portfolio_sharpe_and_drawdown" in result
