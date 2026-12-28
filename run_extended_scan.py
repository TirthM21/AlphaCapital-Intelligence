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
from src.screening.market_quality import calculate_market_quality
from src.screening.conviction import select_top_conviction_picks
from src.notifications.telegram_notifier import TelegramNotifier
from src.analysis.backtest_engine import calculate_returns, format_performance_summary
from src.data.market_cache import MarketDataCache
from src.data.fetcher import YahooFinanceFetcher
from src.data.institutional_flows import fetch_fii_dii_context

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def generate_report(results: list, title: str):
    """Create a plain-English investor report plus full TXT/JSON research outputs."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, LongTable, KeepTogether
    from xml.sax.saxutils import escape
    import json

    now = datetime.now(ZoneInfo("Asia/Kolkata"))
    results = assign_cross_sectional_ranks(results)
    priority = select_top_conviction_picks(results)
    report_dir = Path("./data/reports")
    report_dir.mkdir(parents=True, exist_ok=True)
    timestamp = now.strftime("%Y%m%d_%H%M%S")
    safe_title = re.sub(r"[^A-Za-z0-9_-]+", "_", title).strip("_")
    filename = report_dir / f"scan_{safe_title}_{timestamp}.txt"
    json_filename = report_dir / f"scan_{safe_title}_{timestamp}.json"
    pdf_filename = report_dir / f"scan_{safe_title}_{timestamp}.pdf"

    signalled = [r for r in results if r.get("signals")]
    errors = [r for r in results if r.get("error")]
    no_signal = [r for r in results if not r.get("signals") and not r.get("error")]
    dated = []
    for item in results:
        dt = pd.to_datetime(item.get("date"), errors="coerce")
        if pd.notna(dt):
            dated.append(dt.normalize())
    latest_session = max(dated).date().isoformat() if dated else "Unavailable"
    older_count = sum(d.date().isoformat() < latest_session for d in dated) if dated else 0

    def number(value, digits=2):
        try:
            value = float(value)
            return f"{value:,.{digits}f}" if np.isfinite(value) else "N/A"
        except (TypeError, ValueError):
            return "N/A"

    def bias_label(value):
        value = str(value or "NEUTRAL").strip().upper()
        if value in ("BULLISH", "BUY", "LONG", "POSITIVE"):
            return "Bullish"
        if value in ("BEARISH", "SELL", "SHORT", "NEGATIVE"):
            return "Bearish"
        if value in ("MIXED", "CONFLICTING"):
            return "Mixed"
        return "No clear direction"

    def plain_signal(value):
        raw = str(value)
        replacements = {
            "RSI": "relative strength (RSI)",
            "CCI": "price momentum (CCI)",
            "MACD": "trend momentum (MACD)",
            "VCP": "volatility contraction setup",
            "SEPA": "trend template setup",
            "Lorentzian KNN": "machine-learning pattern match",
            "GMM": "market-regime grouping",
            "Markov": "market-state model",
            "TTM Squeeze": "volatility compression",
        }
        for technical, plain in replacements.items():
            raw = raw.replace(technical, plain)
        return raw

    ordered = sorted(results, key=lambda x: (
        bool(x.get("signals")),
        x.get("quant_rank_score") is not None,
        x.get("quant_rank_score") if x.get("quant_rank_score") is not None else -1
    ), reverse=True)

    # Human-readable text companion: key message first, technical detail later.
    lines = [
        "ALPHA CAPITAL INTELLIGENCE",
        "MARKET SCAN | PLAIN-ENGLISH SUMMARY",
        f"Market universe: {title}",
        f"Report generated: {now.strftime('%d %b %Y, %H:%M IST')}",
        "",
        "WHAT THIS SCAN FOUND",
        f"Stocks checked: {len(results)}",
        f"Stocks matching at least one screening rule: {len(signalled)}",
        f"Stocks with no matching setup: {len(no_signal)}",
        f"Stocks with data/analysis issues: {len(errors)}",
        f"Latest market-data date found: {latest_session}",
        "",
        "HOW TO READ THIS",
        "A match means a stock met one or more rules used by this scanner. It is a research lead, not a buy or sell recommendation.",
        "Bullish/Bearish describes the direction indicated by the scanner's combined rules; it does not predict what the share price will do.",
        "The screening score is a relative ranking measure, not a probability or expected return.",
        "",
        "STOCKS TO REVIEW",
    ]
    for item in priority:
        lines.append(
            f"{item.get('ticker','UNKNOWN')} | Price: INR {number(item.get('price'))} | "
            f"Screening view: {bias_label(item.get('combined_bias'))} | "
            f"Conviction score: {number(item.get('conviction_score'),1)}/100"
        )
        lines.append("  Why it appeared: " + "; ".join(plain_signal(x) for x in item.get("signals", [])[:5]))
    lines.extend([
        "", "FULL UNIVERSE DATA",
        "All scanned stocks—including neutral, weak and rejected signals plus data-quality records—are preserved in the accompanying JSON file.",
        "This investor summary intentionally displays only the ten strongest high-conviction candidates."
    ])
    lines.extend([
        "", "IMPORTANT LIMITATIONS",
        "This scan does not establish that a strategy is profitable. A screening match is not a validated forecast.",
        "Any target, stop or forecast-strength value is model-generated and should not be treated as a guaranteed outcome or trade instruction.",
        "Check current prices, company news, results, liquidity and your own risk tolerance before making an investment decision.",
        "For research and monitoring only; not investment advice."
    ])
    filename.write_text("\n".join(lines), encoding="utf-8")
    json_filename.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Brand", parent=styles["Title"], fontName="Helvetica-Bold",
        fontSize=21, leading=25, textColor=colors.HexColor("#102A43"), spaceAfter=4))
    styles.add(ParagraphStyle(name="Sub", parent=styles["Normal"], fontSize=8.5,
        textColor=colors.HexColor("#52606D"), leading=12))
    styles.add(ParagraphStyle(name="SectionPlain", parent=styles["Heading2"], fontSize=13,
        leading=16, textColor=colors.HexColor("#102A43"), spaceBefore=10, spaceAfter=6))
    styles.add(ParagraphStyle(name="BodyPlain", parent=styles["BodyText"], fontSize=9,
        leading=13, textColor=colors.HexColor("#243B53"), spaceAfter=4))
    styles.add(ParagraphStyle(name="TinyPlain", parent=styles["BodyText"], fontSize=7.2,
        leading=9, textColor=colors.HexColor("#52606D")))
    styles.add(ParagraphStyle(name="TablePlain", parent=styles["BodyText"], fontSize=7.5, leading=9))
    styles.add(ParagraphStyle(name="TableBoldPlain", parent=styles["BodyText"], fontName="Helvetica-Bold", fontSize=7.5, leading=9))

    story = [
        Paragraph("ALPHA CAPITAL INTELLIGENCE", styles["Brand"]),
        Paragraph("MARKET SCAN | INVESTOR SUMMARY", styles["Sub"]),
        Spacer(1, 4*mm),
        Paragraph(escape(title), styles["Heading1"]),
        Paragraph(f"Prepared {now.strftime('%d %B %Y, %H:%M IST')}  |  Prices shown in INR where available", styles["Sub"]),
        Spacer(1, 6*mm),
    ]
    flow_context = next((r.get("institutional_flow") for r in results if r.get("institutional_flow")), None)
    flow_text = "NSE FII/DII flow context unavailable for this run."
    if flow_context and flow_context.get("available"):
        latest_text = "; ".join(
            f"{row.get('category')}: net INR {float(row.get('net_value_cr', 0)):,.0f} crore"
            for row in flow_context.get("latest", [])
        )
        rolling_text = "; ".join(
            f"{category} five-session net INR {float(values.get('five_session_net_cr', 0)):,.0f} crore"
            for category, values in flow_context.get("rolling", {}).items()
        )
        flow_text = "NSE cash-market flows (" + str(flow_context.get("data_date", "date unavailable")) + "): " + latest_text
        if rolling_text:
            flow_text += ". " + rolling_text
        flow_text += ". Market-wide context only, not stock-level institutional trades."
    kpi = Table([[
        Paragraph(f"<b>{len(results):,}</b><br/><font size='7'>Stocks checked</font>", styles["BodyPlain"]),
        Paragraph(f"<b>{len(signalled):,}</b><br/><font size='7'>Matched a rule</font>", styles["BodyPlain"]),
        Paragraph(f"<b>{len(no_signal):,}</b><br/><font size='7'>No setup found</font>", styles["BodyPlain"]),
        Paragraph(f"<b>{len(errors):,}</b><br/><font size='7'>Data issues</font>", styles["BodyPlain"]),
    ]], colWidths=[42*mm]*4, rowHeights=[16*mm])
    kpi.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(-1,-1),colors.HexColor("#F0F4F8")),
        ("BOX",(0,0),(-1,-1),0.5,colors.HexColor("#BCCCDC")),
        ("INNERGRID",(0,0),(-1,-1),0.5,colors.white),
        ("VALIGN",(0,0),(-1,-1),"MIDDLE"),("LEFTPADDING",(0,0),(-1,-1),8)
    ]))
    story += [
        kpi,
        Paragraph(escape(flow_text), styles["BodyPlain"]),
        Paragraph("The takeaway", styles["SectionPlain"]),
        Paragraph(
            f"This scan checked <b>{len(results):,} stocks</b>. "
            f"<b>{len(signalled):,}</b> matched at least one of the scanner's research rules. "
            f"<b>{len(no_signal):,}</b> did not show a matching setup, and <b>{len(errors):,}</b> could not be assessed reliably because of a data or analysis issue.",
            styles["BodyPlain"]),
        Paragraph(
            "A match is a starting point for further research—not a recommendation to buy or sell. "
            "The scanner looks for patterns in market data; it does not assess every factor that can affect a company or its share price.",
            styles["BodyPlain"]),
        Paragraph("Top conviction picks", styles["SectionPlain"]),
        Paragraph(
            "Only aligned technical and forecast candidates with at least three directional votes, 75% directional consensus and forecast strength of 65/100 or higher are shown, capped at ten. The conviction score is a ranking heuristic, not a probability.",
            styles["BodyPlain"]),
    ]
    p_rows = [["Stock","Last price (INR)","Direction","Conviction score","Why it qualified"]]
    for item in priority:
        reasons = str(item.get("conviction_reason", "")) + "; " + "; ".join(plain_signal(x) for x in item.get("signals", [])[:3])
        p_rows.append([
            Paragraph(escape(str(item.get("ticker","UNKNOWN"))), styles["TableBoldPlain"]),
            number(item.get("price")),
            bias_label(item.get("combined_bias")),
            number(item.get("conviction_score"),1),
            Paragraph(escape(reasons), styles["TablePlain"]),
        ])
    if len(p_rows) == 1:
        p_rows.append(["No high-conviction picks passed the filters.", "", "", "", ""])
    pt = LongTable(p_rows, colWidths=[25*mm,27*mm,27*mm,24*mm,68*mm], repeatRows=1)
    pt.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#243B53")),
        ("TEXTCOLOR",(0,0),(-1,0),colors.white),
        ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),
        ("FONTSIZE",(0,0),(-1,-1),7.5),
        ("GRID",(0,0),(-1,-1),0.3,colors.HexColor("#D9E2EC")),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#F7F9FC")]),
        ("VALIGN",(0,0),(-1,-1),"TOP"),("PADDING",(0,0),(-1,-1),5)
    ]))
    story += [
        pt,
        Spacer(1, 4*mm),
        Paragraph(f"Data date: {latest_session}. {older_count:,} dated records are older than the latest date found in this scan.", styles["TinyPlain"]),
        PageBreak(),
        Paragraph("Full-universe research data", styles["SectionPlain"]),
        Paragraph("The accompanying JSON file preserves every scanned stock. This PDF is deliberately limited to the highest-conviction candidates.", styles["BodyPlain"])
    ]
    u_rows = [["Stock","Last price","Data date","Screening view","Result"]]
    for item in priority:
        dt = pd.to_datetime(item.get("date"), errors="coerce")
        status = ("Data/analysis issue: " + str(item.get("error"))) if item.get("error") else (
            "; ".join(plain_signal(x) for x in item.get("signals", [])[:3]) if item.get("signals") else "No setup matched"
        )
        u_rows.append([
            Paragraph(escape(str(item.get("ticker","UNKNOWN"))), styles["TableBoldPlain"]),
            number(item.get("price")),
            dt.date().isoformat() if pd.notna(dt) else "N/A",
            bias_label(item.get("combined_bias")),
            Paragraph(escape(status), styles["TablePlain"])
        ])
    if len(u_rows) == 1:
        u_rows.append(["No stocks in this scan.", "", "", "", ""])
    ut = LongTable(u_rows, colWidths=[27*mm,24*mm,25*mm,30*mm,65*mm], repeatRows=1)
    ut.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#243B53")),
        ("TEXTCOLOR",(0,0),(-1,0),colors.white),
        ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),
        ("FONTSIZE",(0,0),(-1,-1),7),
        ("GRID",(0,0),(-1,-1),0.25,colors.HexColor("#D9E2EC")),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#F7F9FC")]),
        ("VALIGN",(0,0),(-1,-1),"TOP"),("PADDING",(0,0),(-1,-1),4)
    ]))
    story += [
        ut, PageBreak(),
        Paragraph("A note on the numbers", styles["SectionPlain"]),
        Paragraph("The technical details below are included for transparency. You do not need to understand these indicators to read the investor summary.", styles["BodyPlain"])
    ]
    detail_rows = [["Stock","RSI","Forecast strength","Why it qualified"]]
    for item in priority:
        detail_rows.append([
            Paragraph(escape(str(item.get("ticker","UNKNOWN"))), styles["TableBoldPlain"]),
            number(item.get("rsi"),1),
            number(item.get("forecast_strength"),0),
            Paragraph(escape(str(item.get("conviction_reason", "")) + "; " + "; ".join(str(x) for x in item.get("signals",[])[:5])), styles["TablePlain"])
        ])
    if len(detail_rows) == 1:
        detail_rows.append(["No high-conviction candidates.", "", "", ""])
    dt = LongTable(detail_rows, colWidths=[27*mm,18*mm,27*mm,99*mm], repeatRows=1)
    dt.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#243B53")),
        ("TEXTCOLOR",(0,0),(-1,0),colors.white),
        ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),
        ("FONTSIZE",(0,0),(-1,-1),7),
        ("GRID",(0,0),(-1,-1),0.25,colors.HexColor("#D9E2EC")),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#F7F9FC")]),
        ("VALIGN",(0,0),(-1,-1),"TOP"),("PADDING",(0,0),(-1,-1),4)
    ]))
    story += [
        dt,
        Paragraph("Important information and risks", styles["SectionPlain"]),
        Paragraph("<b>Not a buy/sell call.</b> A stock appears because it matched one or more configured screening rules. This does not mean it is suitable for every investor.", styles["BodyPlain"]),
        Paragraph("<b>Scores are not probabilities.</b> The relative screening score ranks stocks within this scan. Forecast strength is a rule-based heuristic and has not been shown here to be a calibrated probability of a positive return.", styles["BodyPlain"]),
        Paragraph("<b>No proven returns are implied.</b> This report does not establish that the strategy will make money or that historical patterns will repeat.", styles["BodyPlain"]),
        Paragraph("<b>Targets and stops are scenarios.</b> Where generated, they are volatility-based estimates, not guaranteed price levels or instructions to trade.", styles["BodyPlain"]),
        Paragraph("<b>Do your own checks.</b> Review company announcements, financial results, valuation, liquidity, market conditions and your own risk tolerance before investing.", styles["BodyPlain"]),
        Paragraph("Prepared for research and monitoring only. Not investment advice.", styles["TinyPlain"])
    ]

    def footer(canvas, doc):
        canvas.saveState()
        w, h = A4
        canvas.setStrokeColor(colors.HexColor("#D9E2EC"))
        canvas.line(18*mm,14*mm,w-18*mm,14*mm)
        canvas.setFont("Helvetica",7)
        canvas.setFillColor(colors.HexColor("#627D98"))
        canvas.drawString(18*mm,9*mm,"ALPHA CAPITAL INTELLIGENCE | INVESTOR SUMMARY")
        canvas.drawRightString(w-18*mm,9*mm,f"Page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(str(pdf_filename), pagesize=A4, rightMargin=18*mm, leftMargin=18*mm,
        topMargin=17*mm, bottomMargin=20*mm, title=f"Alpha Capital Intelligence - {title}",
        author="Alpha Capital Intelligence")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    logger.info("Plain-English investor PDF saved to %s", pdf_filename)
    logger.info("Text report saved to %s", filename)
    logger.info("Full data saved to %s", json_filename)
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
            direction = str(res.get("combined_bias", "neutral")).lower()
            res.update(calculate_market_quality(df, direction))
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
            
    institutional_context = fetch_fii_dii_context()
    for item in results:
        item['institutional_flow'] = institutional_context
    priority = select_top_conviction_picks(assign_cross_sectional_ranks(results))
    logger.info("Selected %s high-conviction picks from %s scanned records.", len(priority), len(results))
    pdf_path = generate_report(results, title)
    
    if args.backtest and results:
        print("\n" + "="*80)
        print("HISTORIC BACKTEST RESULTS (Signals from 30 days ago)")
        print("="*80)
        print(format_performance_summary(priority))

    # Send the PDF even when the scan produces zero signals.
    telegram = TelegramNotifier()
    telegram.send_signals(
        priority,
        title,
        pdf_path=pdf_path,
    )

if __name__ == '__main__':
    main()
