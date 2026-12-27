"""Quant research utilities: factor ranks, Lorentzian KNN, triple barriers and purged CV."""
from __future__ import annotations
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd

FACTOR_COLUMNS = ("mom_21","mom_63","mom_126","reversal_5","trend_tstat","realized_vol_21","downside_vol_21","amihud_21")

def _ohlcv(df):
    """Return chronologically ordered, complete and internally valid OHLCV bars."""
    cols=["Open","High","Low","Close","Volume"]
    if not set(cols).issubset(df.columns):
        raise ValueError("OHLCV columns are required")
    x=df[cols].apply(pd.to_numeric,errors="coerce").replace([np.inf,-np.inf],np.nan)
    x=x.dropna(subset=cols)
    x=x[
        (x.Open>0)&(x.High>0)&(x.Low>0)&(x.Close>0)&(x.Volume>0)&
        (x.High>=x[["Open","Close","Low"]].max(axis=1))&
        (x.Low<=x[["Open","Close","High"]].min(axis=1))
    ]
    if isinstance(x.index,pd.DatetimeIndex):
        x=x.sort_index()
        x=x.loc[~x.index.duplicated(keep="last")]
    return x

def factor_features(df):
    """Causal daily features inspired by momentum, reversal, trend and liquidity factors."""
    x=_ohlcv(df); c=x.Close; r=np.log(c).diff()
    f=pd.DataFrame(index=x.index)
    for n in (21,63,126): f[f"mom_{n}"]=c.pct_change(n)
    f["reversal_5"]=-c.pct_change(5)
    f["realized_vol_21"]=r.rolling(21,min_periods=15).std()*np.sqrt(252)
    f["downside_vol_21"]=r.clip(upper=0).pow(2).rolling(21,min_periods=15).mean().pow(.5)*np.sqrt(252)
    w=63; t=np.arange(w,dtype=float); z=t-t.mean(); den=np.dot(z,z)
    lp=np.log(c.to_numpy(dtype=float)); ts=np.full(len(x),np.nan)
    for end in range(w-1,len(x)):
        y=lp[end-w+1:end+1]
        if not np.isfinite(y).all(): continue
        slope=np.dot(z,y-y.mean())/den
        resid=y-(y.mean()+slope*z); se=np.sqrt(np.dot(resid,resid)/max(w-2,1)/den)
        if se>0: ts[end]=slope/se
    f["trend_tstat"]=ts
    traded=(c*x.Volume.where(x.Volume>0)).replace(0,np.nan)
    f["amihud_21"]=(c.pct_change().abs()/traded).rolling(21,min_periods=15).mean()*1e9
    f["volume_surprise"]=np.log(x.Volume.where(x.Volume>0)/x.Volume.where(x.Volume>0).rolling(63,min_periods=30).median())
    return f.replace([np.inf,-np.inf],np.nan)

def latest_factor_snapshot(df):
    f=factor_features(df).dropna(subset=list(FACTOR_COLUMNS))
    return {} if f.empty else {k:float(f.iloc[-1][k]) for k in FACTOR_COLUMNS}

def assign_cross_sectional_ranks(results: List[Dict]):
    # Cross-sectional ranks are comparable only when observations share the
    # same as-of session. Never mix stale prices with the latest market date.
    parsed_dates = []
    for item in results:
        value = pd.to_datetime(item.get("date"), errors="coerce")
        parsed_dates.append(value.normalize() if pd.notna(value) else pd.NaT)
    dated_mode = any(pd.notna(value) for value in parsed_dates)
    latest_date = max((value for value in parsed_dates if pd.notna(value)), default=pd.NaT)

    rows=[]; ids=[]
    for i,item in enumerate(results):
        item["quant_rank_score"] = None
        item["quant_rank_percentile"] = None
        item["quant_rank_as_of"] = None
        item["quant_rank_status"] = "missing_date" if dated_mode and pd.isna(parsed_dates[i]) else "not_ranked"
        if dated_mode and parsed_dates[i] != latest_date:
            item["quant_rank_status"] = "stale_as_of"
            continue
        d=item.get("quant_factors",{})
        if all(np.isfinite(d.get(k,np.nan)) for k in FACTOR_COLUMNS):
            rows.append(d); ids.append(i)
    if len(rows)<2:
        for i in ids:
            results[i]["quant_rank_status"] = "insufficient_cross_section"
            results[i]["quant_rank_as_of"] = str(latest_date.date()) if dated_mode else None
        return results
    frame=pd.DataFrame(rows,index=ids); rank=frame.rank(pct=True)
    score=(.18*rank.mom_21+.20*rank.mom_63+.16*rank.mom_126+.10*rank.reversal_5+
           .16*rank.trend_tstat+.10*(1-rank.realized_vol_21)+.06*(1-rank.downside_vol_21)+.04*(1-rank.amihud_21))*100
    pct=score.rank(pct=True)*100
    for i in ids:
        results[i]["quant_rank_score"]=round(float(score.loc[i]),2)
        results[i]["quant_rank_percentile"]=round(float(pct.loc[i]),1)
        results[i]["quant_factor_ranks"]={k:round(float(rank.loc[i,k]*100),1) for k in FACTOR_COLUMNS}
        results[i]["quant_rank_status"] = "ranked"
        results[i]["quant_rank_as_of"] = str(latest_date.date()) if dated_mode else None
    return results

def lorentzian_knn_score(df,horizon=5,lookback=180,neighbors=15,min_samples=40):
    """Lorentzian-distance KNN; only historical labels matured before the forecast date."""
    x=_ohlcv(df); c=x.Close; r=c.pct_change(); gain=r.clip(lower=0).rolling(14).mean(); loss=(-r.clip(upper=0)).rolling(14).mean()
    rsi=100-100/(1+gain/loss.replace(0,np.nan)); ema=c.ewm(span=20,adjust=False,min_periods=20).mean()
    med=x.Volume.rolling(20,min_periods=15).median()
    f=pd.DataFrame({"rsi":(rsi-50)/50,"ema_dist":c/ema-1,"mom5":c.pct_change(5),"mom20":c.pct_change(20),
                    "vol_surprise":np.log(x.Volume/med)},index=x.index).replace([np.inf,-np.inf],np.nan)
    cur=f.iloc[-1]; end=len(x)-horizon-1; start=max(30,end-lookback)
    if end<=start or cur.isna().any(): return 50.0
    train=f.iloc[start:end+1]; y=(c.shift(-horizon).iloc[start:end+1]>c.iloc[start:end+1]).astype(float)
    valid=train.notna().all(axis=1)&y.notna(); train=train.loc[valid]; y=y.loc[valid]
    if len(train)<min_samples: return 50.0
    med=train.median(); scale=(train.quantile(.75)-train.quantile(.25)).replace(0,np.nan)
    scale=scale.fillna(train.std()).replace(0,1).fillna(1)
    dist=np.log1p(np.abs((train-med)/scale-(cur-med)/scale)).sum(axis=1).to_numpy()
    k=min(neighbors,len(dist)); ix=np.argpartition(dist,k-1)[:k]; weights=1/np.maximum(dist[ix],1e-6)
    return float(100*np.dot(weights,y.iloc[ix].to_numpy())/weights.sum())

def triple_barrier_labels(df,horizon=5,volatility_window=20,pt_sl=1.5):
    """Volatility-scaled triple barriers; same-bar double touches resolve adversely."""
    x=_ohlcv(df); c=x.Close; sigma=np.log(c).diff().rolling(volatility_window,min_periods=volatility_window).std()
    labels=np.full(len(x),np.nan); ends=np.full(len(x),None,dtype=object); event_returns=np.full(len(x),np.nan)
    for i in range(len(x)-horizon):
        s=sigma.iloc[i]; entry=c.iloc[i]
        if not np.isfinite(s) or s<=0 or entry<=0: continue
        up=entry*np.exp(pt_sl*s*np.sqrt(horizon)); down=entry*np.exp(-pt_sl*s*np.sqrt(horizon))
        label=0; end=min(i+horizon,len(x)-1)
        exit_price = None
        for j in range(i+1,end+1):
            bar_open = float(x.Open.iloc[j])
            hit_up = x.High.iloc[j] >= up
            hit_down = x.Low.iloc[j] <= down

            # Daily OHLC cannot reveal the intraday path. If both barriers
            # trade during one bar, resolve adversely. If the session opens
            # through a barrier, use the opening price to reflect gap risk;
            # otherwise assume a limit/stop fill at the barrier.
            if bar_open >= up:
                label, end, exit_price = 1, j, bar_open
                break
            if bar_open <= down:
                label, end, exit_price = -1, j, bar_open
                break
            if hit_up or hit_down:
                label = -1 if hit_down else 1
                end = j
                exit_price = down if hit_down else up
                break
        if exit_price is None:
            exit_price = float(c.iloc[end])
        labels[i]=label; ends[i]=x.index[end]
        event_returns[i]=exit_price/entry-1.0
    return pd.DataFrame({"label":labels,"event_end":ends,"event_return":event_returns},index=x.index)

class PurgedWalkForwardSplit:
    """Expanding chronological folds; remove training events whose labels overlap test."""
    def __init__(self,n_splits=5,min_train_fraction=.5,embargo=0):
        if n_splits<2: raise ValueError("n_splits must be >= 2")
        self.n_splits=n_splits; self.min_train_fraction=min_train_fraction; self.embargo=max(0,int(embargo))
    def split(self,dates,event_end):
        dates=pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
        ends=pd.to_datetime(pd.Series(event_end)).reset_index(drop=True)
        unique=np.array(sorted(dates.dropna().unique()))
        if len(unique)<self.n_splits+2: return
        first=max(1,int(len(unique)*self.min_train_fraction))
        bounds=np.linspace(first,len(unique),self.n_splits+1,dtype=int)
        for f in range(self.n_splits):
            test_dates=unique[bounds[f]:bounds[f+1]]
            if not len(test_dates): continue
            start=pd.Timestamp(test_dates[0]); finish=pd.Timestamp(test_dates[-1])
            test=dates.isin(test_dates).to_numpy()
            train=(dates<start).to_numpy()&(ends<start).to_numpy()
            if self.embargo:
                after=finish+pd.tseries.offsets.BDay(self.embargo)
                train &= ~((dates>finish)&(dates<=after)).to_numpy()
            a=np.flatnonzero(train); b=np.flatnonzero(test)
            if len(a) and len(b): yield a,b

def evaluate_predictions(y_true, probability_up, returns=None, threshold=0.5, calibration_bins=10):
    """Evaluate binary forecasts with discrimination, calibration and optional returns."""
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

    raw_y = np.asarray(y_true, dtype=float)
    raw_p = np.asarray(probability_up, dtype=float)
    if raw_y.shape != raw_p.shape:
        raise ValueError("y_true and probability_up must have identical shapes")
    valid = np.isfinite(raw_y) & np.isfinite(raw_p)
    y = raw_y[valid].astype(int)
    p = np.clip(raw_p[valid], 1e-6, 1 - 1e-6)
    if len(y) == 0 or not np.isin(y, [0, 1]).all():
        raise ValueError("At least one finite observation with binary labels 0/1 is required")

    base_rate = float(np.mean(y))
    brier = float(brier_score_loss(y, p))
    baseline_brier = base_rate * (1.0 - base_rate)
    bins = []
    ece = 0.0
    edges = np.linspace(0.0, 1.0, max(2, int(calibration_bins)) + 1)
    for i in range(len(edges) - 1):
        mask = (p >= edges[i]) & (p < edges[i + 1] if i < len(edges) - 2 else p <= edges[i + 1])
        if not mask.any():
            continue
        observed = float(np.mean(y[mask]))
        predicted = float(np.mean(p[mask]))
        weight = float(mask.mean())
        ece += weight * abs(observed - predicted)
        bins.append({"lower": float(edges[i]), "upper": float(edges[i+1]),
                     "count": int(mask.sum()), "mean_probability": predicted,
                     "observed_frequency": observed})
    out = {
        "observations": int(len(y)),
        "base_rate": base_rate,
        "brier_score": brier,
        "brier_skill_score": float(1.0 - brier / baseline_brier) if baseline_brier > 0 else float("nan"),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "hit_rate_at_threshold": float(((p >= threshold) == y).mean()),
        "threshold": float(threshold),
        "expected_calibration_error": float(ece),
        "calibration_bins": bins,
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan"),
    }
    if returns is not None:
        raw_returns = np.asarray(returns, dtype=float)
        if raw_returns.shape != raw_p.shape:
            raise ValueError("returns must have the same shape as y_true")
        r = raw_returns[valid]
        finite_returns = np.isfinite(r)
        selected = (p >= threshold) & finite_returns
        strategy_returns = np.where(selected, r, 0.0)
        sd = float(np.std(strategy_returns, ddof=1)) if len(strategy_returns) > 1 else float("nan")
        out["mean_strategy_return"] = float(np.mean(strategy_returns))
        out["annualized_sharpe"] = float(np.mean(strategy_returns) / sd * np.sqrt(252)) if np.isfinite(sd) and sd > 0 else float("nan")
        wealth = np.cumprod(1.0 + strategy_returns)
        peak = np.maximum.accumulate(wealth)
        out["max_drawdown"] = float(np.min(wealth / np.maximum(peak, 1e-12) - 1.0))
    return out



def deflated_sharpe_ratio(returns, n_trials=1, risk_free=0.0):
    """Approximate Deflated Sharpe Ratio for one return series.

    Returns the probability that the observed (non-annualized) Sharpe exceeds
    the expected maximum Sharpe from n_trials under a zero-skill null. Use
    returns at a consistent frequency and count every strategy/parameter trial.
    This is a selection-bias diagnostic, not a substitute for untouched OOS data.
    """
    from scipy.stats import kurtosis, norm, skew

    values = np.asarray(returns, dtype=float)
    values = values[np.isfinite(values)] - float(risk_free)
    if len(values) < 3 or n_trials < 1:
        return {"error": "At least 3 returns and n_trials >= 1 are required."}
    sd = float(np.std(values, ddof=1))
    if not np.isfinite(sd) or sd <= 0:
        return {"error": "Return volatility must be positive."}

    sr = float(np.mean(values) / sd)
    sample_skew = float(skew(values, bias=False))
    sample_kurtosis = float(kurtosis(values, fisher=False, bias=False))
    variance_term = 1.0 - sample_skew * sr + ((sample_kurtosis - 1.0) / 4.0) * sr ** 2
    if not np.isfinite(variance_term) or variance_term <= 0:
        return {"error": "Invalid Sharpe sampling variance; inspect return distribution."}
    sr_se = float(np.sqrt(variance_term / (len(values) - 1)))

    # Euler-Mascheroni approximation to the expected maximum of n_trials
    # standard-normal variates, used to set the multiple-testing hurdle.
    if n_trials == 1:
        expected_max_z = 0.0
    else:
        gamma = 0.5772156649015329
        expected_max_z = (
            (1.0 - gamma) * norm.ppf(1.0 - 1.0 / n_trials)
            + gamma * norm.ppf(1.0 - 1.0 / (n_trials * np.e))
        )
    benchmark_sr = float(expected_max_z * sr_se)
    dsr = float(norm.cdf((sr - benchmark_sr) / sr_se))
    return {
        "observations": int(len(values)),
        "trials": int(n_trials),
        "sharpe_per_period": sr,
        "selection_adjusted_sharpe_benchmark": benchmark_sr,
        "deflated_sharpe_ratio": dsr,
        "skewness": sample_skew,
        "kurtosis_pearson": sample_kurtosis,
        "method": "expected_max_sharpe_approximation",
    }


def probability_of_backtest_overfitting(returns_matrix, n_blocks=8):
    """Estimate PBO using Combinatorially Symmetric Cross-Validation.

    Input is observations x candidate strategies. Each CSCV split selects the
    best in-sample Sharpe and measures its relative rank out of sample. PBO is
    the fraction of splits where the selected strategy ranks below the OOS
    median. This is a strategy-selection diagnostic; it does not replace
    chronological walk-forward validation.
    """
    from itertools import combinations
    from scipy.stats import rankdata

    matrix = np.asarray(returns_matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] < 2:
        return {"error": "returns_matrix must be observations x at least 2 strategies."}
    if n_blocks < 4 or n_blocks % 2:
        return {"error": "n_blocks must be an even integer >= 4."}
    if matrix.shape[0] < n_blocks or not np.isfinite(matrix).all():
        return {"error": "Need at least n_blocks complete observations; NaN/inf returns are not allowed."}

    blocks = [part for part in np.array_split(np.arange(matrix.shape[0]), n_blocks) if len(part)]
    n_strategies = matrix.shape[1]

    def sharpe(sample):
        vol = np.std(sample, axis=0, ddof=1)
        mean = np.mean(sample, axis=0)
        return np.divide(mean, vol, out=np.full(n_strategies, -np.inf), where=vol > 0)

    pbo_flags = []
    selected_oos_ranks = []
    for in_blocks in combinations(range(n_blocks), n_blocks // 2):
        in_set = set(in_blocks)
        is_idx = np.concatenate([blocks[i] for i in in_blocks])
        oos_idx = np.concatenate([blocks[i] for i in range(n_blocks) if i not in in_set])
        is_scores = sharpe(matrix[is_idx])
        winner = int(np.argmax(is_scores))
        oos_scores = sharpe(matrix[oos_idx])
        ranks = rankdata(oos_scores, method="average")
        relative_rank = float(ranks[winner] / (n_strategies + 1.0))
        selected_oos_ranks.append(relative_rank)
        pbo_flags.append(relative_rank < 0.5)

    return {
        "pbo": float(np.mean(pbo_flags)),
        "cscv_splits": int(len(pbo_flags)),
        "n_strategies": int(n_strategies),
        "n_observations": int(matrix.shape[0]),
        "median_selected_oos_rank_pct": float(np.median(selected_oos_ranks) * 100.0),
        "method": "combinatorially_symmetric_cross_validation",
    }


def build_panel(history_by_ticker, horizon=5, pt_sl=1.5):
    """Build a pooled point-in-time panel with causal features and triple-barrier outcomes."""
    blocks=[]
    for ticker, raw in history_by_ticker.items():
        if raw is None or len(raw)<160:
            continue
        try:
            x=_ohlcv(raw)
            features=factor_features(x)
            outcomes=triple_barrier_labels(x,horizon=horizon,pt_sl=pt_sl)
            block=features.join(outcomes).dropna(subset=list(FACTOR_COLUMNS)+["label","event_end","event_return"])
            if block.empty:
                continue
            block["ticker"]=str(ticker)
            block["date"]=block.index
            blocks.append(block.reset_index(drop=True))
        except (ValueError,KeyError,TypeError):
            continue
    if not blocks:
        return pd.DataFrame()
    return pd.concat(blocks,ignore_index=True).sort_values(["date","ticker"]).reset_index(drop=True)


def walk_forward_model_backtest(panel, n_splits=5, threshold=0.55, cost_bps=20):
    """Elastic-net logistic triple-barrier model with purged expanding-window evaluation."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import RobustScaler
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

    required=list(FACTOR_COLUMNS)+["label","event_end","event_return","date"]
    if panel is None or panel.empty or not set(required).issubset(panel.columns):
        return {"error":"Insufficient labelled panel"}
    data=panel.dropna(subset=required).copy().reset_index(drop=True)
    data["date"]=pd.to_datetime(data["date"])
    data["event_end"]=pd.to_datetime(data["event_end"])
    y=(data["label"].astype(int)==1).astype(int).to_numpy()
    splitter=PurgedWalkForwardSplit(n_splits=n_splits,min_train_fraction=0.5)
    observations=[]
    for train_idx,test_idx in splitter.split(data["date"],data["event_end"]):
        if len(np.unique(y[train_idx]))<2 or len(test_idx)==0:
            continue
        model=make_pipeline(
            RobustScaler(quantile_range=(10,90)),
            LogisticRegression(penalty="elasticnet",solver="saga",l1_ratio=0.15,
                               C=0.25,class_weight="balanced",max_iter=500,
                               random_state=42,tol=1e-3)
        )
        model.fit(data.iloc[train_idx][list(FACTOR_COLUMNS)],y[train_idx])
        probabilities=model.predict_proba(data.iloc[test_idx][list(FACTOR_COLUMNS)])[:,1]
        test=data.iloc[test_idx]
        for j,p in enumerate(probabilities):
            observations.append({
                "date":test.iloc[j]["date"],"y":int(y[test_idx[j]]),
                "probability":float(p),
                "net_return":float(test.iloc[j]["event_return"]-cost_bps/10000.0),
            })
    if not observations:
        return {"error":"No valid out-of-sample folds; increase history or universe size"}
    out=pd.DataFrame(observations)
    y_true=out["y"].to_numpy(); prob=out["probability"].to_numpy()
    take=prob>=threshold
    selected=out.loc[take].copy()
    cohorts=selected.groupby("date")["net_return"].mean() if len(selected) else pd.Series(dtype=float)
    precision=float(selected["y"].mean()) if len(selected) else float("nan")
    recall=float(((prob>=threshold)&(y_true==1)).sum()/max(1,(y_true==1).sum()))
    calibration = evaluate_predictions(y_true, prob, threshold=threshold)
    from scipy.stats import spearmanr
    daily_ics = []
    for _, cohort in out.groupby("date"):
        if len(cohort) >= 5 and cohort["probability"].nunique() > 1 and cohort["net_return"].nunique() > 1:
            ic = spearmanr(cohort["probability"], cohort["net_return"]).statistic
            if np.isfinite(ic):
                daily_ics.append(float(ic))
    mean_ic = float(np.mean(daily_ics)) if daily_ics else float("nan")
    ic_std = float(np.std(daily_ics, ddof=1)) if len(daily_ics) > 1 else float("nan")
    return {
        "model":"elastic_net_logistic_triple_barrier",
        "validation":"purged_expanding_walk_forward",
        "threshold":float(threshold),"round_trip_cost_bps":int(cost_bps),
        "observations":int(len(out)),"trades":int(len(selected)),
        "trade_fraction":float(take.mean()),"precision":precision,"recall":recall,
        "brier_score":calibration["brier_score"],
        "brier_skill_score":calibration["brier_skill_score"],
        "log_loss":calibration["log_loss"],
        "expected_calibration_error":calibration["expected_calibration_error"],
        "roc_auc":calibration["roc_auc"],
        "mean_daily_rank_ic":mean_ic,
        "daily_rank_ic_ir":float(mean_ic/ic_std*np.sqrt(252)) if np.isfinite(ic_std) and ic_std > 0 else float("nan"),
        "rank_ic_dates":int(len(daily_ics)),
        "mean_net_trade_return":float(selected["net_return"].mean()) if len(selected) else float("nan"),
        "median_net_trade_return":float(selected["net_return"].median()) if len(selected) else float("nan"),
        "trade_win_rate":float((selected["net_return"]>0).mean()) if len(selected) else float("nan"),
        "mean_signal_date_cohort_return":float(cohorts.mean()) if len(cohorts) else float("nan"),
        "signal_date_cohorts":int(len(cohorts)),
        "portfolio_sharpe_and_drawdown":"not_reported_overlapping_events_require_position_level_simulation",
    }
