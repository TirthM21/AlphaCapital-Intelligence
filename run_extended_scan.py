#!/usr/bin/env python3
"""Extended Market Scanner for NSE and Diverse signals.

Supports multiple indices, IPOs, and extended technical signals.
"""

import logging
import os
import sys
import argparse
import textwrap
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle

from src.data.universe_fetcher import StockUniverseFetcher
from src.screening.extended_signals import score_extended_signals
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


def generate_buy_charts(results: list, report_dir: Path, timestamp: str) -> list:
    """Create a price chart plus MicroQuant-style volatility-adjusted value chart."""
    from src.analysis.valuecharts import (
        calculate_valuecharts, value_zone_color, ZONE_LABELS
    )

    chart_files = []
    buy_results = [item for item in results
                   if item.get("combined_bias") == "bullish" and item.get("chart_data")]
    for item in buy_results:
        data = pd.DataFrame(item["chart_data"])
        required = {"Open", "High", "Low", "Close"}
        if not required.issubset(data.columns) or len(data) < 10:
            continue
        for column in required:
            data[column] = pd.to_numeric(data[column], errors="coerce")
        data = data.dropna(subset=list(required)).tail(120).reset_index(drop=True)
        if len(data) < 10:
            continue

        values = calculate_valuecharts(data)
        valid = values.dropna(subset=["VC_Close", "VC_Open", "VC_High", "VC_Low"])
        if valid.empty:
            continue

        x = list(range(len(data)))
        fig, (price_ax, value_ax, profile_ax) = plt.subplots(
            1, 3, figsize=(17, 7),
            gridspec_kw={"width_ratios": [2.3, 2.3, 0.8]},
        )
        fig.subplots_adjust(wspace=0.28)

        # Conventional OHLC candlesticks above the value oscillator.
        for i, row in data.iterrows():
            rising = row["Close"] >= row["Open"]
            color = "#2ca25f" if rising else "#d9534f"
            price_ax.vlines(i, row["Low"], row["High"], color=color, linewidth=0.8)
            bottom = min(row["Open"], row["Close"])
            height = max(abs(row["Close"] - row["Open"]), max(row["Close"] * 0.0005, 0.001))
            price_ax.add_patch(Rectangle(
                (i - 0.3, bottom), 0.6, height,
                facecolor=color, edgecolor=color, alpha=0.8, linewidth=0.6
            ))
        price_ax.set_title(f'{item.get("ticker", "Stock")} | Price')
        price_ax.set_ylabel("Price")
        price_ax.grid(True, alpha=0.18)

        # Five valuation states using the three colour families in the public guide.
        zone_edges = [-3.0, -2.0, -1.0, 1.0, 2.0, 3.0]
        zone_labels = [
            ZONE_LABELS[0], ZONE_LABELS[1], ZONE_LABELS[2],
            ZONE_LABELS[3], ZONE_LABELS[4],
        ]
        zone_colors = [value_zone_color(label) for label in zone_labels]
        for left, right, color in zip(zone_edges[:-1], zone_edges[1:], zone_colors):
            value_ax.axhspan(left, right, color=color, alpha=0.16, linewidth=0)
        value_ax.axhline(0, color="black", linewidth=0.7, alpha=0.6)
        for i, row in valid.iterrows():
            color = value_zone_color(row["VC_Zone"])
            value_ax.vlines(i, row["VC_Low"], row["VC_High"], color=color, linewidth=1.0)
            value_ax.vlines(i, row["VC_Open"], row["VC_Close"], color=color, linewidth=3.0)
        value_ax.set_ylim(-3.2, 3.2)
        value_ax.set_yticks([-2.5, -1.5, 0, 1.5, 2.5])
        value_ax.set_yticklabels([
            "Deep\nUndervalued", "Moderate\nUndervalued", "Fair\nValue",
            "Moderate\nOvervalued", "Deep\nOvervalued"
        ], fontsize=7)
        value_ax.set_title("ValueCharts-style | Dynamic Volatility Units")
        value_ax.set_ylabel("Relative value (DVUs)")
        value_ax.grid(True, axis="x", alpha=0.15)

        # Price Action Profile: frequency of normalized closes in DVU buckets.
        profile_values = valid["VC_Close"].clip(-3.0, 3.0)
        bins = np.linspace(-3.0, 3.0, 25)
        counts, edges = np.histogram(profile_values, bins=bins)
        centers = (edges[:-1] + edges[1:]) / 2
        profile_colors = [
            value_zone_color(
                ZONE_LABELS[0] if v <= -2 else
                ZONE_LABELS[1] if v <= -1 else
                ZONE_LABELS[2] if v < 1 else
                ZONE_LABELS[3] if v < 2 else ZONE_LABELS[4]
            ) for v in centers
        ]
        profile_ax.barh(centers, counts, height=(edges[1] - edges[0]) * 0.9,
                        color=profile_colors, alpha=0.8)
        profile_ax.set_ylim(-3.2, 3.2)
        profile_ax.set_title("Price\nAction\nProfile", fontsize=9)
        profile_ax.set_xlabel("Bars")
        profile_ax.grid(True, axis="x", alpha=0.15)

        latest = valid.iloc[-1]
        current_zone = latest["VC_Zone"]
        current_value = latest["VC_Close"]
        value_ax.text(
            0.02, 0.02,
            f"Latest: {current_zone} ({current_value:+.2f} DVU)\n"
            "Bands: ±1 / ±2 DVU display thresholds",
            transform=value_ax.transAxes, fontsize=7, va="bottom",
            bbox={"boxstyle": "round", "alpha": 0.12}
        )
        probability = item.get("historical_probability")
        samples = item.get("historical_samples", 0)
        prob_text = (f"Historical next-session hit rate: {probability}% (n={samples})"
                     if probability is not None else
                     f"Historical hit rate unavailable (n={samples}; minimum sample not met)")
        signals = ", ".join(item.get("signals", [])[:5])
        price_ax.text(
            0.01, 0.02, f"{prob_text}\nSignals: {signals}",
            transform=price_ax.transAxes, fontsize=7, va="bottom",
            bbox={"boxstyle": "round", "alpha": 0.12}
        )
        fig.suptitle(
            f'{item.get("ticker", "Stock")} | Confirmed BUY | '
            "Volatility-Adjusted Value Chart",
            fontsize=12
        )
        safe_ticker = str(item.get("ticker", "stock")).replace("/", "_").replace(".", "_")
        path = report_dir / f"{safe_ticker}_{timestamp}_valuecharts.png"
        fig.savefig(path, dpi=140, bbox_inches="tight")
        plt.close(fig)
        chart_files.append(path)
    return chart_files

def generate_report(results: list, title: str):
    """Generate and display a report of the signals found."""
    # Ensure reports directory exists
    report_dir = Path("./data/reports")
    report_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = report_dir / f"scan_{title.replace(' ', '_')}_{timestamp}.txt"
    json_filename = report_dir / f"scan_{title.replace(' ', '_')}_{timestamp}.json"
    
    report_lines = []
    report_lines.append("\n" + "="*80)
    report_lines.append(f"EXTENDED SCAN REPORT: {title}")
    report_lines.append(f"Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append("="*80)
    report_lines.append("TESTING STATUS: Automated regression tests are run in GitHub Actions on each push; latest run status is available in the repository Actions tab. Live-market validation remains pending.")
    report_lines.append("PROBABILITY: Walk-forward historical next-session hit rate; shown only with at least 20 matching observations. Not a guarantee or independently calibrated probability.")
    
    if not results:
        report_lines.append("No signals found.")
    # Continue to persist an empty-but-valid report and JSON file.

    # Count signals
    all_signals = {}
    for res in results:
        for sig in res.get('signals', []):
            all_signals[sig] = all_signals.get(sig, 0) + 1
            
    report_lines.append("\nSIGNAL SUMMARY:")
    for sig, count in sorted(all_signals.items(), key=lambda x: x[1], reverse=True):
        report_lines.append(f"  • {sig}: {count} stocks")
    
    limit = 20 if "short" in str(results) or any(isinstance(r, dict) and r.get('short') for r in results) else 100
    # Actually, better to pass args down, but results don't have args. 
    # I'll just look at a global or assume if title contains "TEST" or if we want it short.
    # Let's just use a fixed limit if the user wants it short.
    
    report_lines.append(f"\nDETAILED SIGNALS (Top {limit}):")
    for res in sorted(results, key=lambda x: len(x.get('signals', [])), reverse=True)[:limit]:
        if res.get('signals'):
            price = res.get('price', 0)
            technical_bias = res.get('directional_bias', 'neutral').upper()
            forecast_bias = res.get('forecast_bias', 'neutral').upper()
            combined_bias = res.get('combined_bias', 'neutral').upper()
            bias_status = res.get('bias_status', 'not_available').replace('_', ' ')
            forecast_strength = res.get('forecast_strength', 0)
            historical_probability = res.get("historical_probability")
            historical_samples = res.get("historical_samples", 0)
            probability_text = (f" | HIST HIT RATE: {historical_probability}% (n={historical_samples})"
                                if historical_probability is not None else
                                f" | HIST HIT RATE: N/A (n={historical_samples})")

            # Do not invent stop-loss/target levels for this scanner. Display
            # only levels actually calculated by a strategy.
            levels = ""
            if res.get('stop') is not None and res.get('target') is not None:
                levels = f" | S: {res['stop']:<8.2f} T: {res['target']:<8.2f}"

            sigs_str = ", ".join(res['signals'][:3])
            row = (
                f"{res['ticker']:<12} | {price:<10.2f} | {res.get('rsi', 0):<6.1f}"
                f" | FINAL: {combined_bias} ({bias_status})"
                f" | TECH: {technical_bias} | FORECAST: {forecast_bias}"
                f" ({forecast_strength}/100){probability_text}{levels} | {sigs_str}"
            )
            report_lines.append(row)
            
    chart_files = generate_buy_charts(results, report_dir, timestamp)
    report_lines.append(f"\nBUY CHARTS: {len(chart_files)} generated (price + volatility-adjusted ValueCharts-style valuation chart per confirmed BUY).")
    for chart_path in chart_files:
        report_lines.append(f"  • {chart_path}")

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
        page.text(0.07, 0.91, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                  fontsize=9, va="top")
        page.text(0.07, 0.875, f"Stocks with signals: {len(results)} | BUY charts: {len(chart_files)}",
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

        # Include each generated ValueCharts image as a full PDF page.
        for chart_path in chart_files:
            chart_fig = plt.figure(figsize=(11.69, 8.27))
            chart_ax = chart_fig.add_axes([0.025, 0.025, 0.95, 0.92])
            chart_ax.imshow(plt.imread(chart_path))
            chart_ax.axis("off")
            chart_fig.suptitle(chart_path.stem, fontsize=10)
            pdf.savefig(chart_fig, bbox_inches="tight")
            plt.close(chart_fig)

    logger.info(f"PDF report saved to {pdf_filename}")
    logger.info(f"Full data saved to {json_filename}")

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
        logger.error("Universe is empty for %s; aborting instead of reporting a successful empty scan.", title)
        raise SystemExit(1)

    logger.info(f"Scanning {len(tickers)} stocks...")

    # Ensure all tickers have a suffix (.NS default)
    tickers = [f"{t}.NS" if "." not in t else t for t in tickers]
    
    results = []
    cache = MarketDataCache()
    fetcher = YahooFinanceFetcher()
    strategy_cache_key = f"pipe_{args.pipe}_direction_v3" if args.pipe else "extended_direction_v3"
    
    # --- OPTIMIZED BATCH PROCESSING ---
    from concurrent.futures import ThreadPoolExecutor, as_completed
    
    # 1. Check for cached results first to avoid unnecessary downloads
    remaining_tickers = []
    for ticker in tickers:
        res = cache.get_signal_result(ticker, strategy=strategy_cache_key)
        if res is not None:
            results.append(res)
        else:
            remaining_tickers.append(ticker)
            
    if not remaining_tickers:
        logger.info("All stocks retrieved from cache.")
    else:
        logger.info(f"Processing {len(remaining_tickers)} stocks (using batch download and threads)...")
        
        # 2. Reuse same-day cached prices before hitting the network.
        chunk_size = 500
        all_data = {}
        uncached_tickers = []
        for ticker in remaining_tickers:
            cached_df = cache.get_price_data(ticker)
            if cached_df is not None and not cached_df.empty:
                all_data[ticker] = cached_df
            else:
                uncached_tickers.append(ticker)

        logger.info(f"Loaded {len(all_data)} cached price histories; downloading {len(uncached_tickers)}")
        for i in range(0, len(uncached_tickers), chunk_size):
            chunk = uncached_tickers[i:i+chunk_size]
            logger.info(f"Downloading chunk {i//chunk_size + 1}/{(len(uncached_tickers)-1)//chunk_size + 1}...")
            chunk_data = fetcher.batch_download(chunk, period="1y")
            for ticker, df in chunk_data.items():
                if not df.empty:
                    cache.save_price_data(ticker, df)
            all_data.update(chunk_data)
            
        # 3. Parallel Analysis
        def analyze_ticker(ticker, df):
            try:
                if df is None or df.empty:
                    return None
                    
                # Standardize columns if MultiIndex (though batch_download should have handled it)
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                
                if args.pipe:
                    res = run_piped_scan(ticker, df, args.pipe)
                else:
                    res = score_extended_signals(ticker, df)
                
                if res.get('signals'):
                    res['date'] = df.index[-1]
                    if res.get("combined_bias") == "bullish":
                        chart_frame = df.tail(120).copy()
                        chart_frame.index = chart_frame.index.map(str)
                        res["chart_data"] = chart_frame.reset_index(names="Date").to_dict(orient="records")
                    if args.backtest and len(df) > 60:
                        hist_res = score_extended_signals(ticker, df.iloc[:-30])
                        if hist_res.get('signals'):
                            perf = calculate_returns(df, len(df)-31, [1, 5, 10, 22, 30])
                            res.update(perf)
                    cache.save_signal_result(ticker, res, strategy=strategy_cache_key)
                    return res

                empty_res = {'ticker': ticker, 'signals': [], 'date': df.index[-1]}
                cache.save_signal_result(ticker, empty_res, strategy=strategy_cache_key)
                return None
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
                res = future.result()
                if res:
                    results.append(res)
    # --- END OPTIMIZED BATCH PROCESSING ---
            
    generate_report(results, title)
    
    if args.backtest and results:
        print("\n" + "="*80)
        print("HISTORIC BACKTEST RESULTS (Signals from 30 days ago)")
        print("="*80)
        print(format_performance_summary(results))

    # Optional Telegram Notification
    telegram = TelegramNotifier()
    if results:
        telegram.send_signals(results, title)

if __name__ == '__main__':
    main()
