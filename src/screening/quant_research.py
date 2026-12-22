"""Quant research utilities: factor ranks, Lorentzian KNN, triple barriers and purged CV."""
from __future__ import annotations
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd

FACTOR_COLUMNS = ("mom_21","mom_63","mom_126","reversal_5","trend_tstat","realized_vol_21","downside_vol_21","amihud_21")

def _ohlcv(df):
    cols=["Open","High","Low","Close","Volume"]
    if not set(cols).issubset(df.columns):
        raise ValueError("OHLCV columns are required")
    x=df[cols].apply(pd.to_numeric,errors="coerce").replace([np.inf,-np.inf],np.nan)
    x=x.dropna(subset=["High","Low","Close"])
    return x[(x.Close>0)&(x.High>=x.Low)]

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
    rows=[]; ids=[]
    for i,item in enumerate(results):
        d=item.get("quant_factors",{})
        if all(np.isfinite(d.get(k,np.nan)) for k in FACTOR_COLUMNS): rows.append(d); ids.append(i)
    for item in results:
        item.setdefault("quant_rank_score",None); item.setdefault("quant_rank_percentile",None)
    if len(rows)<2: return results
    frame=pd.DataFrame(rows,index=ids); rank=frame.rank(pct=True)
    score=(.18*rank.mom_21+.20*rank.mom_63+.16*rank.mom_126+.10*rank.reversal_5+
           .16*rank.trend_tstat+.10*(1-rank.realized_vol_21)+.06*(1-rank.downside_vol_21)+.04*(1-rank.amihud_21))*100
    pct=score.rank(pct=True)*100
    for i in ids:
        results[i]["quant_rank_score"]=round(float(score.loc[i]),2)
        results[i]["quant_rank_percentile"]=round(float(pct.loc[i]),1)
        results[i]["quant_factor_ranks"]={k:round(float(rank.loc[i,k]*100),1) for k in FACTOR_COLUMNS}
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
    labels=np.full(len(x),np.nan); ends=np.full(len(x),None,dtype=object)
    for i in range(len(x)-horizon):
        s=sigma.iloc[i]; entry=c.iloc[i]
        if not np.isfinite(s) or s<=0 or entry<=0: continue
        up=entry*np.exp(pt_sl*s*np.sqrt(horizon)); down=entry*np.exp(-pt_sl*s*np.sqrt(horizon))
        label=0; end=min(i+horizon,len(x)-1)
        for j in range(i+1,end+1):
            hit_up=x.High.iloc[j]>=up; hit_down=x.Low.iloc[j]<=down
            if hit_up or hit_down:
                label=-1 if hit_down else 1; end=j; break
        labels[i]=label; ends[i]=x.index[end]
    return pd.DataFrame({"label":labels,"event_end":ends},index=x.index)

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

def evaluate_predictions(y_true,probability_up,returns=None):
    """Classification/calibration and optional long-only portfolio diagnostics."""
    from sklearn.metrics import brier_score_loss,log_loss,roc_auc_score
    y=np.asarray(y_true,dtype=int); p=np.clip(np.asarray(probability_up,dtype=float),1e-6,1-1e-6)
    out={"observations":int(len(y)),"brier_score":float(brier_score_loss(y,p)),
         "log_loss":float(log_loss(y,p,labels=[0,1])),"hit_rate":float(((p>=.5)==y).mean())}
    out["roc_auc"]=float(roc_auc_score(y,p)) if len(np.unique(y))==2 else float("nan")
    if returns is not None:
        r=np.asarray(returns,dtype=float); strat=np.where(p>=.5,r,0.0)
        sd=np.nanstd(strat,ddof=1)
        out["mean_strategy_return"]=float(np.nanmean(strat))
        out["annualized_sharpe"]=float(np.nanmean(strat)/sd*np.sqrt(252)) if len(strat)>1 and sd>0 else float("nan")
        wealth=np.cumprod(1+np.nan_to_num(strat,nan=0)); peak=np.maximum.accumulate(wealth)
        out["max_drawdown"]=float(np.min(wealth/np.maximum(peak,1e-12)-1))
    return out
