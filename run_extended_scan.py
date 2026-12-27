#!/usr/bin/env python3
"""Extended Market Scanner for NSE and Diverse signals.

Supports multiple indices, IPOs, and extended technical signals.
"""

import logging
import os
import sys
import argparse
import textwrap
import re
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from src.data.universe_fetcher import StockUniverseFetcher
from src.screening.extended_signals import score_extended_signals
from src.screening.quant_research import assign_cross_sectional_ranks, latest_factor_snapshot
from src.screening.piped_scanners import run_piped_scan
from src.notifications.telegram_notifier import TelegramNotifier
from src.analysis.backtest_engine import calculate_returns, format_performance_summary
from src.data.market_cache import MarketDataCache
from src.data.fetcher import YahooFinanceFetcher

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def generate_report(results: list, title: str):
    """Generate and display a report of the signals found."""
    now = datetime.now(ZoneInfo("Asia/Kolkata"))
    results = assign_cross_sectional_ranks(results)
    # Ensure reports directory exists
    report_dir = Path("./data/reports")
    report_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = now.strftime("%Y%m%d_%H%M%S")
    filename = report_dir / f"scan_{title.replace(' ', '_')}_{timestamp}.txt"
    json_filename = report_dir / f"scan_{title.replace(' ', '_')}_{timestamp}.json"
    
    report_lines = []
    report_lines.append("\n" + "="*80)
    report_lines.append(f"EXTENDED SCAN REPORT: {title}")
    report_lines.append(f"Generated at: {now.strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append("="*80)
    report_lines.append("TESTING STATUS: Automated regression tests are run in GitHub Actions on each push; latest run status is available in the repository Actions tab. Live-market validation remains pending.")
    report_lines.append("VALIDATION: No strategy win-rate or calibrated forecast probability is claimed. Validate the complete strategy out-of-sample before treating signals as trades.")
    report_lines.append("RISK LEVELS: For aligned bullish/bearish signals only, target and stop are 5-session volatility-scaled triple-barrier scenarios (1.5 x 20-session daily log-return volatility x sqrt(5)); they are not calibrated forecasts or trade instructions.")
    dated_results = []
    for item in results:
        raw_date = pd.to_datetime(item.get("date"), errors="coerce")
        if pd.notna(raw_date):
            dated_results.append(raw_date.normalize())
    if dated_results:
        latest_session = max(dated_results)
        older_count = sum(value < latest_session for value in dated_results)
        report_lines.append(f"DATA FRESHNESS: latest observed provider session = {latest_session.date()}; {older_count} tickers have older last-bar dates.")
    else:
        report_lines.append("DATA FRESHNESS: unavailable; no ticker supplied a valid market-data date.")
    error_count = sum(bool(item.get("error")) for item in results)
    no_signal_count = sum(not item.get("signals") and not item.get("error") for item in results)
    report_lines.append(f"UNIVERSE STATUS: {len(results)} results; {error_count} errors/data failures; {no_signal_count} successfully analysed with no signals.")
    
    if not any(r.get("signals") for r in results):
        report_lines.append("No signals found.")
    # Continue to persist an empty-but-valid report and JSON file.

    # Aggregate score-bearing KNN signals by direction rather than score.
    all_signals = {}
    for res in results:
        for sig in res.get('signals', []):
            summary_signal = re.sub(
                r"^(Lorentzian KNN \\((?:Bullish|Bearish)); score [^)]+\\)$",
                r"\1)",
                str(sig),
            )
            all_signals[summary_signal] = all_signals.get(summary_signal, 0) + 1

    signalled = [r for r in results if r.get("signals")]
    invalid_price_tickers = []
    for item in signalled:
        value = pd.to_numeric(pd.Series([item.get("price")]), errors="coerce").iloc[0]
        if pd.isna(value) or not np.isfinite(value) or value <= 0:
            invalid_price_tickers.append(item.get("ticker", "UNKNOWN"))
    report_lines.append(
        f"DATA QUALITY: {len(signalled) - len(invalid_price_tickers)}/{len(signalled)} "
        "signal-bearing stocks have a valid positive last price."
    )
    if invalid_price_tickers:
        report_lines.append("DATA QUALITY WARNING: invalid prices for " + ", ".join(invalid_price_tickers))
            
    report_lines.append("\nSIGNAL SUMMARY:")
    for sig, count in sorted(all_signals.items(), key=lambda x: x[1], reverse=True):
        report_lines.append(f"  • {sig}: {count} stocks")
    
    # The PDF is the full-universe deliverable: include every scanned stock,
    # including names with no signal or a data-quality error.
    limit = len(results)
    
    report_lines.append(f"\nDETAILED UNIVERSE RESULTS (all {len(results)} scanned stocks):")
    ordered_results = sorted(
        results,
        key=lambda x: (
            bool(x.get("signals")),
            x.get("quant_rank_score") is not None,
            x.get("quant_rank_score") or -1,
        ),
        reverse=True,
    )
    for res in ordered_results[:limit]:
        if not res.get("signals"):
            raw_price = pd.to_numeric(pd.Series([res.get("price")]), errors="coerce").iloc[0]
            price_text = f"{raw_price:.2f}" if pd.notna(raw_price) and np.isfinite(raw_price) and raw_price > 0 else "N/A"
            status_text = f" | ERROR: {res.get('error')}" if res.get("error") else " | NO SIGNALS"
            report_lines.append(f"{res.get('ticker', 'UNKNOWN'):<12} | {price_text:<10}{status_text}")
            continue

        if res.get('signals'):
            raw_price = pd.to_numeric(pd.Series([res.get('price')]), errors="coerce").iloc[0]
            price_text = f"{raw_price:<10.2f}" if pd.notna(raw_price) and np.isfinite(raw_price) and raw_price > 0 else f"{'N/A':<10}"
            raw_rsi = pd.to_numeric(pd.Series([res.get('rsi')]), errors="coerce").iloc[0]
            rsi_text = f"{raw_rsi:<6.1f}" if pd.notna(raw_rsi) and np.isfinite(raw_rsi) else "N/A   "
            technical_bias = res.get('directional_bias', 'neutral').upper()
            forecast_bias = res.get('forecast_bias', 'neutral').upper()
            combined_bias = res.get('combined_bias', 'neutral').upper()
            bias_status = res.get('bias_status', 'not_available').replace('_', ' ')
            forecast_strength = res.get('forecast_strength', 0)
            historical_probability = res.get("historical_probability")
            historical_samples = res.get("historical_samples", 0)
            probability_text = " | STRATEGY HIT RATE: NOT VALIDATED"

            # Do not invent stop-loss/target levels for this scanner. Display
            # only levels actually calculated by a strategy.
            levels = ""
            if res.get('stop') is not None and res.get('target') is not None:
                levels = f" | S: {res['stop']:<8.2f} T: {res['target']:<8.2f} ({res.get('risk_level_method', 'scenario')})"

            sigs_str = ", ".join(res['signals'][:3])
            rank_score = res.get("quant_rank_score")
            rank_text = f" | QUANT FACTOR RANK: {rank_score:.1f}/100" if rank_score is not None else ""
            row = (
                f"{res['ticker']:<12} | {price_text} | {rsi_text}{rank_text}"
                f" | FINAL: {combined_bias} ({bias_status})"
                f" | TECH: {technical_bias} | RULE-BASED VIEW: {forecast_bias}"
                f" ({forecast_strength}/100){probability_text}{levels} | {sigs_str}"
            )
            report_lines.append(row)
            

    # Output to console
    print("\n".join(report_lines))
    
    # Save to file
    with open(filename, 'w') as f:
        f.write("\n".join(report_lines))
    
    # Save to JSON
    import json
    with open(json_filename, 'w') as f:
        json.dump(results, f, indent=2, default=str)
        
    logger.info(f"Report saved to {filename}")
    # Build a portable PDF report containing the scan summary and generated charts.
    pdf_filename = report_dir / f"scan_{title.replace(' ', '_')}_{timestamp}.pdf"
    with PdfPages(pdf_filename) as pdf:
        page = plt.figure(figsize=(8.27, 11.69))
        page.text(0.07, 0.96, f"ALPHA CAPITAL INTELLIGENCE\\n{title}", 
                  fontsize=17, weight="bold", va="top")
        page.text(0.07, 0.91, f"Generated: {now.strftime('%Y-%m-%d %H:%M:%S')}",
                  fontsize=9, va="top")
        page.text(0.07, 0.875, f"Stocks with signals: {sum(bool(r.get('signals')) for r in results)}",
                  fontsize=10, va="top")
        y = 0.83
        for line in report_lines:
            wrapped = textwrap.wrap(str(line), width=105) or [""]
            for part in wrapped:
                if y < 0.055:
                    pdf.savefig(page, bbox_inches="tight")
                    plt.close(page)
                    page = plt.figure(figsize=(8.27, 11.69))
                    y = 0.95
                page.text(0.07, y, part, fontsize=7.2, family="monospace", va="top")
                y -= 0.018
        pdf.savefig(page, bbox_inches="tight")
        plt.close(page)

    logger.info(f"PDF report saved to {pdf_filename}")
    logger.info(f"Full data saved to {json_filename}")
    return str(pdf_filename)

def main():
    parser = argparse.ArgumentParser(description='Extended NSE Market Scanner')
    parser.add_argument('--index', type=str, default=None, 
                       help='Index to scan (e.g. NIFTY 500, NIFTY 50, NIFTY MIDCAP 100, etc.)')
    parser.add_argument('--full', action='store_true', help='Scan ALL NSE stocks')
    parser.add_argument('--ipo', action='store_true', help='Scan newly listed stocks (past 2 years)')
    parser.add_argument('--backtest', action='store_true', help='Perform historic backtest on results')
    parser.add_argument('--fno', action='store_true', help='Scan F&O stocks')
    parser.add_argument('--nasdaq', action='store_true', help='Scan NASDAQ 100 stocks')
    parser.add_argument('--midcap', action='store_true', help='Scan Nifty Midcap 100')
    parser.add_argument('--smallcap', action='store_true', help='Scan Nifty Smallcap 100')
    parser.add_argument('--nifty', action='store_true', help='Scan Nifty 50')
    parser.add_argument('--test', action='store_true', help='Test mode (limit to 10 stocks)')
    parser.add_argument('--pipe', type=int, choices=[1, 2, 3, 4], help='Run piped scanner (1-4)')
    parser.add_argument('--short', action='store_true', help='Summarize output (<100 lines)')
    args = parser.parse_args()
    
    logger.info(f"Starting Extended Scan...")
    
    universe_fetcher = StockUniverseFetcher()
    
    if args.full:
        tickers = universe_fetcher.fetch_universe()
        title = "ALL NSE EQUITIES"
    elif args.nasdaq:
        # For NASDAQ, we'll fetch some top 50 symbols for demo
        tickers = ["AAPL", "MSFT", "AMZN", "GOOGL", "META", "TSLA", "NVDA", "NFLX", "IBKR", "AMD"]
        title = "NASDAQ 100"
    elif args.midcap:
        tickers = universe_fetcher.fetch_universe(index_name='NIFTY MIDCAP 100')
        title = "NIFTY MIDCAP 100"
    elif args.smallcap:
        tickers = universe_fetcher.fetch_universe(index_name='NIFTY SMALLCAP 100')
        title = "NIFTY SMALLCAP 100"
    elif args.nifty:
        tickers = universe_fetcher.fetch_universe(index_name='NIFTY 50')
        title = "NIFTY 50"
    elif args.ipo:
        tickers = universe_fetcher.nse.get_ipos(type='past')
        title = "RECENT IPOs (PAST 2 YEARS)"
    elif args.fno:
        tickers = universe_fetcher.fetch_universe(index_name='SECURITIES IN F&O')
        title = "F&O STOCKS"
    elif args.index:
        tickers = universe_fetcher.fetch_universe(index_name=args.index)
        title = args.index
    else:
        # Default to full market if no specific flag OR index provided
        tickers = universe_fetcher.fetch_universe()
        title = "ALL NSE EQUITIES (FULL MARKET)"
        
    if args.test:
        tickers = tickers[:10]
        title += " (TEST)"
        
    if not tickers:
        logger.error("Universe is empty for %s; writing and sending a diagnostic report before aborting.", title)
        # Preserve and deliver an auditable diagnostic PDF even when universe retrieval fails.
        pdf_path = generate_report([], title + " - NO DATA")
        TelegramNotifier().send_signals([], title + " - NO DATA", pdf_path=pdf_path)
        raise SystemExit(1)

    logger.info(f"Scanning {len(tickers)} stocks...")

    # Ensure all tickers have a suffix (.NS default)
    tickers = [f"{t}.NS" if "." not in t else t for t in tickers]
    
    results = []
    cache = MarketDataCache()
    fetcher = YahooFinanceFetcher()
    # v7 forces fresh provider downloads; same-day cache timestamps can hide stale bars.
    strategy_cache_key = f"pipe_{args.pipe}_quant_v7" if args.pipe else "extended_quant_v7"
    
    # --- OPTIMIZED BATCH PROCESSING ---
    from concurrent.futures import ThreadPoolExecutor, as_completed
    
    # Always refresh provider data for every ticker; same-day cache timestamps
    # do not prove that cached OHLCV ends on the latest exchange session.
    remaining_tickers = list(tickers)
    logger.info("Refreshing provider data for all %s tickers; cached data is bypassed.", len(remaining_tickers))
    chunk_size = 500
    all_data = {}
    for i in range(0, len(remaining_tickers), chunk_size):
        chunk = remaining_tickers[i:i+chunk_size]
        logger.info("Downloading fresh chunk %s/%s...", i//chunk_size + 1, (len(remaining_tickers)-1)//chunk_size + 1)
        chunk_data = fetcher.batch_download(chunk, period="2y", force_refresh=True)
        for ticker, df in chunk_data.items():
            if not df.empty:
                cache.save_price_data(ticker, df)
        all_data.update(chunk_data)
    # Preserve tickers for which the data provider returned no row at all.
    missing_price_tickers = sorted(set(remaining_tickers) - set(all_data))
    for ticker in missing_price_tickers:
        results.append({
            "ticker": ticker,
            "signals": [],
            "error": "No market data returned by the price provider.",
        })

    # 3. Parallel Analysis
    def analyze_ticker(ticker, df):
        try:
            if df is None or df.empty:
                return {
                    "ticker": ticker,
                    "signals": [],
                    "error": "No market data returned by the price provider.",
                }
                
            # Cached files may pre-date OHLCV validation. Clean every
            # frame before indicators, factors, forecasts or charts run.
            df = fetcher._normalize_price_frame(df)
            if df.empty or len(df) < 200:
                logger.warning(
                    "Skipping %s: only %s complete, valid OHLCV bars remain after cleaning.",
                    ticker, len(df)
                )
                return {
                    "ticker": ticker,
                    "signals": [],
                    "error": f"Insufficient valid OHLCV bars after cleaning: {len(df)}; at least 200 required.",
                }
            cache.save_price_data(ticker, df)

            if args.pipe:
                res = run_piped_scan(ticker, df, args.pipe)
            else:
                res = score_extended_signals(ticker, df)
            res.setdefault("quant_factors", latest_factor_snapshot(df))
            # Store the actual last bar for every successfully analysed ticker.
            res["date"] = df.index[-1]
            res.setdefault("price", round(float(df["Close"].iloc[-1]), 2))
            
            if res.get('signals'):
                if args.backtest and len(df) > 60:
                    hist_res = score_extended_signals(ticker, df.iloc[:-30])
                    if hist_res.get('signals'):
                        perf = calculate_returns(df, len(df)-31, [1, 5, 10, 22, 30])
                        res.update(perf)
                cache.save_signal_result(ticker, res, strategy=strategy_cache_key)
                return res

            cache.save_signal_result(ticker, res, strategy=strategy_cache_key)
            return res
        except Exception as e:
            logger.error(f"Error analyzing {ticker}: {e}")
            return None

    max_workers = min(32, (os.cpu_count() or 8) * 2)
    logger.info(f"Analyzing {len(all_data)} stocks with {max_workers} workers...")
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_ticker = {
            executor.submit(analyze_ticker, t, d): t 
            for t, d in all_data.items()
        }
        
        for future in as_completed(future_to_ticker):
            ticker = future_to_ticker[future]
            try:
                res = future.result()
            except Exception as exc:
                logger.error("Analysis future failed for %s: %s", ticker, exc)
                res = None
            if res:
                results.append(res)
            else:
                results.append({
                    "ticker": ticker,
                    "signals": [],
                    "error": "Analysis failed; inspect scan logs.",
                })

    # --- END OPTIMIZED BATCH PROCESSING ---
            
    pdf_path = generate_report(results, title)
    
    if args.backtest and results:
        print("\n" + "="*80)
        print("HISTORIC BACKTEST RESULTS (Signals from 30 days ago)")
        print("="*80)
        print(format_performance_summary([r for r in results if r.get("signals")]))

    # Send the PDF even when the scan produces zero signals.
    telegram = TelegramNotifier()
    telegram.send_signals(
        [r for r in results if r.get("signals")],
        title,
        pdf_path=pdf_path,
    )

if __name__ == '__main__':
    main()
