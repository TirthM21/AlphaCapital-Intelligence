#!/usr/bin/env python3
"""Run a leakage-aware cross-sectional triple-barrier research backtest."""
import argparse
import json
import logging
from datetime import datetime
from pathlib import Path

from src.data.fetcher import YahooFinanceFetcher
from src.data.universe_fetcher import StockUniverseFetcher
from src.screening.quant_research import build_panel, walk_forward_model_backtest

logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
logger=logging.getLogger(__name__)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index",default="NIFTY 500")
    parser.add_argument("--full",action="store_true",help="Use the full NSE universe")
    parser.add_argument("--test",action="store_true",help="Use at most 30 tickers for a smoke test")
    parser.add_argument("--cost-bps",type=float,default=30.0,help="Assumed round-trip transaction cost in basis points")
    parser.add_argument("--threshold",type=float,default=0.55)
    parser.add_argument("--horizon",type=int,default=5)
    args=parser.parse_args()

    universe=StockUniverseFetcher()
    tickers=universe.fetch_universe() if args.full else universe.fetch_universe(index_name=args.index)
    if args.test: tickers=tickers[:30]
    tickers=[f"{t}.NS" if "." not in t else t for t in tickers]
    if not tickers: raise SystemExit("No tickers returned; cannot run research backtest.")

    fetcher=YahooFinanceFetcher()
    history={}
    chunk_size=200
    for start in range(0,len(tickers),chunk_size):
        chunk=tickers[start:start+chunk_size]
        logger.info("Downloading chunk %s/%s (%s symbols)",start//chunk_size+1,(len(tickers)+chunk_size-1)//chunk_size,len(chunk))
        history.update(fetcher.batch_download(chunk,period="2y"))

    panel=build_panel(history,horizon=args.horizon)
    if panel.empty: raise SystemExit("No valid labelled observations; check data coverage.")
    logger.info("Built %s labelled rows across %s tickers",len(panel),panel.ticker.nunique())
    metrics=walk_forward_model_backtest(panel,threshold=args.threshold,cost_bps=args.cost_bps)
    if "error" in metrics: raise SystemExit(metrics["error"])

    out=Path("data/reports/quant_research")
    out.mkdir(parents=True,exist_ok=True)
    stamp=datetime.now().strftime("%Y%m%d_%H%M%S")
    panel_path=out/f"triple_barrier_panel_{stamp}.csv"
    summary_path=out/f"walk_forward_metrics_{stamp}.json"
    panel.to_csv(panel_path,index=False)
    serializable={k:(v.to_dict() if hasattr(v,"to_dict") else v) for k,v in metrics.items()}
    if "daily_returns" in serializable:
        serializable["daily_returns"]={str(k):float(v) for k,v in serializable["daily_returns"].items()}
    serializable.update({"universe":args.index if not args.full else "ALL NSE","tickers":int(panel.ticker.nunique()),
                         "horizon_sessions":args.horizon,"assumed_round_trip_cost_bps":args.cost_bps,
                         "panel_csv":str(panel_path)})
    summary_path.write_text(json.dumps(serializable,indent=2,default=str))
    print(json.dumps({k:v for k,v in serializable.items() if k!="daily_returns"},indent=2,default=str))
    logger.info("Saved panel to %s and metrics to %s",panel_path,summary_path)


if __name__=="__main__":
    main()
