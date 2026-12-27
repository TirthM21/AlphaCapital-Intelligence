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
    """Create an institutional-style, auditable PDF plus machine-readable TXT/JSON outputs."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, LongTable, KeepTogether
    from xml.sax.saxutils import escape
    import json

    now = datetime.now(ZoneInfo("Asia/Kolkata"))
    results = assign_cross_sectional_ranks(results)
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
    invalid_prices, dated = [], []
    for item in results:
        price = pd.to_numeric(pd.Series([item.get("price")]), errors="coerce").iloc[0]
        if item.get("signals") and (pd.isna(price) or not np.isfinite(price) or price <= 0):
            invalid_prices.append(item.get("ticker", "UNKNOWN"))
        dt = pd.to_datetime(item.get("date"), errors="coerce")
        if pd.notna(dt):
            dated.append(dt.normalize())
    latest_session = max(dated).date().isoformat() if dated else "Unavailable"
    older_count = sum(d.date().isoformat() < latest_session for d in dated) if dated else 0

    signal_counts = {}
    for item in results:
        for signal in item.get("signals", []):
            label = re.sub(r"^(Lorentzian KNN \\((?:Bullish|Bearish)); score [^)]+\\)$", r"\\1)", str(signal))
            signal_counts[label] = signal_counts.get(label, 0) + 1

    def number(value, digits=2):
        try:
            value = float(value)
            return f"{value:,.{digits}f}" if np.isfinite(value) else "N/A"
        except (TypeError, ValueError):
            return "N/A"

    def cell(value, style):
        return Paragraph(escape(str(value if value is not None else "N/A")), style)

    lines = [
        "ALPHA CAPITAL INTELLIGENCE | MARKET SCAN", f"Universe: {title}",
        f"Generated: {now.strftime('%d %b %Y, %H:%M:%S IST')}",
        f"Stocks analysed: {len(results)} | Signals: {len(signalled)} | No signal: {len(no_signal)} | Data errors: {len(errors)}",
        f"Latest observed provider session: {latest_session} | Older dated observations: {older_count}",
        "VALIDATION: Forecast strength is heuristic, not a calibrated probability. Strategy hit rate is not validated.",
        "RISK: Stop/target values, where present, are volatility-scaled scenarios, not calibrated forecasts or trade instructions.",
        "", "SIGNAL FREQUENCY"
    ]
    lines.extend(f"{name}: {count}" for name, count in sorted(signal_counts.items(), key=lambda x: (-x[1], x[0])))
    ordered = sorted(results, key=lambda x: (bool(x.get("signals")), x.get("quant_rank_score") is not None,
        x.get("quant_rank_score") if x.get("quant_rank_score") is not None else -1), reverse=True)
    lines.extend(["", "FULL UNIVERSE"])
    for item in ordered:
        status = ", ".join(item.get("signals", [])[:4]) if item.get("signals") else (
            "ERROR: " + str(item.get("error")) if item.get("error") else "NO SIGNAL")
        lines.append(f"{item.get('ticker','UNKNOWN')} | LTP {number(item.get('price'))} | "
            f"{str(item.get('combined_bias','NEUTRAL')).upper()} | Rank {number(item.get('quant_rank_score'),1)} | {status}")
    filename.write_text("\\n".join(lines), encoding="utf-8")
    json_filename.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="ReportTitle", parent=styles["Title"], fontName="Helvetica-Bold",
        fontSize=22, leading=26, textColor=colors.HexColor("#102A43"), spaceAfter=5))
    styles.add(ParagraphStyle(name="SubTitle", parent=styles["Normal"], fontSize=8.5,
        textColor=colors.HexColor("#52606D"), leading=12))
    styles.add(ParagraphStyle(name="Section", parent=styles["Heading2"], fontSize=13,
        leading=16, textColor=colors.HexColor("#102A43"), spaceBefore=9, spaceAfter=6))
    styles.add(ParagraphStyle(name="Cell", parent=styles["BodyText"], fontSize=6.7, leading=8.5))
    styles.add(ParagraphStyle(name="CellBold", parent=styles["BodyText"], fontName="Helvetica-Bold", fontSize=6.7, leading=8.5))
    styles.add(ParagraphStyle(name="Small", parent=styles["BodyText"], fontSize=8, leading=10, textColor=colors.HexColor("#334E68")))
    styles.add(ParagraphStyle(name="Footnote", parent=styles["BodyText"], fontSize=7, leading=9, textColor=colors.HexColor("#627D98")))
    story = [
        Paragraph("ALPHA CAPITAL INTELLIGENCE", styles["ReportTitle"]),
        Paragraph("EQUITY MARKET SCAN | RESEARCH &amp; SIGNAL MONITOR", styles["SubTitle"]),
        Spacer(1, 5*mm), Paragraph(escape(title), styles["Heading1"]),
        Paragraph(f"Generated {now.strftime('%d %B %Y, %H:%M IST')}  |  Reporting currency: INR", styles["SubTitle"]),
        Spacer(1, 7*mm)
    ]
    kpi = Table([[
        Paragraph(f"<b>{len(results):,}</b><br/><font size='7'>Stocks analysed</font>", styles["Small"]),
        Paragraph(f"<b>{len(signalled):,}</b><br/><font size='7'>Signal-bearing</font>", styles["Small"]),
        Paragraph(f"<b>{len(no_signal):,}</b><br/><font size='7'>No signal</font>", styles["Small"]),
        Paragraph(f"<b>{len(errors):,}</b><br/><font size='7'>Data errors</font>", styles["Small"])
    ]], colWidths=[42*mm]*4, rowHeights=[17*mm])
    kpi.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),colors.HexColor("#F0F4F8")),
        ("BOX",(0,0),(-1,-1),0.5,colors.HexColor("#BCCCDC")),("INNERGRID",(0,0),(-1,-1),0.5,colors.white),
        ("VALIGN",(0,0),(-1,-1),"MIDDLE"),("LEFTPADDING",(0,0),(-1,-1),8)]))
    story += [kpi, Paragraph("Executive summary", styles["Section"]),
        Paragraph(f"The scan processed <b>{len(results):,}</b> universe entries: <b>{len(signalled):,}</b> produced configured signals, "
        f"<b>{len(no_signal):,}</b> completed without a signal, and <b>{len(errors):,}</b> returned a data or analysis error. "
        f"The latest observed provider session is <b>{latest_session}</b>; <b>{older_count:,}</b> dated records precede it.", styles["Small"]),
        Paragraph("Data quality &amp; validation", styles["Section"])]
    quality = [["Control", "Observed result"],
        ["Signal-bearing stocks with valid positive last price", f"{len(signalled)-len(invalid_prices)} / {len(signalled)}"],
        ["Signal-bearing stocks with invalid/missing price", str(len(invalid_prices))],
        ["Latest observed provider session", latest_session],
        ["Dated records older than latest observed session", str(older_count)]]
    qt = Table(quality, colWidths=[105*mm,60*mm], repeatRows=1)
    qt.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#243B53")),
        ("TEXTCOLOR",(0,0),(-1,0),colors.white),("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),
        ("FONTSIZE",(0,0),(-1,-1),8),("GRID",(0,0),(-1,-1),0.35,colors.HexColor("#D9E2EC")),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#F7F9FC")]),
        ("VALIGN",(0,0),(-1,-1),"TOP"),("PADDING",(0,0),(-1,-1),6)]))
    story += [qt, Paragraph("Signal frequency", styles["Section"])]
    sig_rows = [["Signal definition", "Stocks"]] + [[cell(n,styles["Cell"]),str(c)] for n,c in sorted(signal_counts.items(),key=lambda x:(-x[1],x[0]))]
    if len(sig_rows)==1: sig_rows.append(["No configured signals were generated.","0"])
    sig_table=Table(sig_rows,colWidths=[135*mm,30*mm],repeatRows=1)
    sig_table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#243B53")),
        ("TEXTCOLOR",(0,0),(-1,0),colors.white),("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),
        ("GRID",(0,0),(-1,-1),0.35,colors.HexColor("#D9E2EC")),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#F7F9FC")]),
        ("ALIGN",(1,1),(1,-1),"RIGHT"),("PADDING",(0,0),(-1,-1),5)]))
    story += [sig_table, PageBreak(), Paragraph("Priority signal review",styles["Section"]),
        Paragraph("Signal-bearing stocks ordered by signal presence and cross-sectional quant rank. Screening output only; not an investment recommendation.",styles["Small"])]
    priority=[r for r in ordered if r.get("signals")]
    p_rows=[["Ticker","Last price","Final bias","Quant rank","RSI","Rule strength","Observed signals"]]
    for item in priority:
        p_rows.append([cell(item.get("ticker"),styles["CellBold"]),number(item.get("price")),
            str(item.get("combined_bias","NEUTRAL")).upper(),number(item.get("quant_rank_score"),1),
            number(item.get("rsi"),1),f"{number(item.get('forecast_strength'),0)}/100",
            cell(", ".join(item.get("signals",[])[:5]),styles["Cell"])])
    if len(p_rows)==1: p_rows.append(["No signal-bearing stocks","","","","","",""])
    pt=LongTable(p_rows,colWidths=[24*mm,21*mm,22*mm,19*mm,14*mm,25*mm,48*mm],repeatRows=1)
    pt.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#243B53")),
        ("TEXTCOLOR",(0,0),(-1,0),colors.white),("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),
        ("FONTSIZE",(0,0),(-1,-1),6.5),("GRID",(0,0),(-1,-1),0.3,colors.HexColor("#D9E2EC")),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#F7F9FC")]),
        ("VALIGN",(0,0),(-1,-1),"TOP"),("PADDING",(0,0),(-1,-1),4)]))
    story += [pt, PageBreak(), Paragraph("Appendix A | Full universe coverage",styles["Section"]),
        Paragraph("All requested tickers are retained, including names with no signal or provider/analysis errors.",styles["Small"])]
    u_rows=[["Ticker","Last price","Last bar date","Final bias","Quant rank","Status / signals"]]
    for item in ordered:
        dt=pd.to_datetime(item.get("date"),errors="coerce")
        status=("ERROR: "+str(item.get("error"))) if item.get("error") else (", ".join(item.get("signals",[])[:3]) if item.get("signals") else "No configured signal")
        u_rows.append([cell(item.get("ticker","UNKNOWN"),styles["CellBold"]),number(item.get("price")),
            dt.date().isoformat() if pd.notna(dt) else "N/A",str(item.get("combined_bias","NEUTRAL")).upper(),
            number(item.get("quant_rank_score"),1),cell(status,styles["Cell"])])
    if len(u_rows)==1: u_rows.append(["No records","","","","",""])
    ut=LongTable(u_rows,colWidths=[25*mm,22*mm,25*mm,22*mm,20*mm,59*mm],repeatRows=1)
    ut.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#243B53")),
        ("TEXTCOLOR",(0,0),(-1,0),colors.white),("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),
        ("FONTSIZE",(0,0),(-1,-1),6.3),("GRID",(0,0),(-1,-1),0.25,colors.HexColor("#D9E2EC")),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#F7F9FC")]),
        ("VALIGN",(0,0),(-1,-1),"TOP"),("PADDING",(0,0),(-1,-1),3)]))
    story += [ut, PageBreak(), Paragraph("Appendix B | Methodology, limitations &amp; risk disclosure",styles["Section"])]
    disclosures=[
        ("Signal interpretation","Signals are outputs of configured technical and quantitative screening rules. A signal is not a forecast guarantee or recommendation to transact."),
        ("Forecast strength","Rule-based forecast strength is a heuristic score, not a statistically calibrated probability of a positive return."),
        ("Historical performance","No strategy hit rate is presented as validated unless supported by a separately documented out-of-sample test. This scan does not establish predictive performance."),
        ("Risk levels","Where available, target and stop are 5-session volatility-scaled triple-barrier scenarios using 1.5 × 20-session daily log-return volatility × sqrt(5). They are not calibrated forecasts or trade instructions."),
        ("Data quality","Provider dates, missing prices and per-ticker errors are recorded. Successful retrieval does not prove every observation is complete or free from vendor revisions."),
        ("Use of this report","For research and monitoring only. Independently validate source data, assumptions, liquidity, corporate actions, execution costs and strategy performance before making investment decisions.")
    ]
    for heading,body in disclosures:
        story.append(KeepTogether([Paragraph(escape(heading),styles["Heading3"]),Paragraph(escape(body),styles["Small"]),Spacer(1,3*mm)]))

    def footer(canvas,doc):
        canvas.saveState()
        w,h=A4
        canvas.setStrokeColor(colors.HexColor("#D9E2EC")); canvas.line(18*mm,14*mm,w-18*mm,14*mm)
        canvas.setFont("Helvetica",7); canvas.setFillColor(colors.HexColor("#627D98"))
        canvas.drawString(18*mm,9*mm,"ALPHA CAPITAL INTELLIGENCE | RESEARCH MONITOR")
        canvas.drawRightString(w-18*mm,9*mm,f"Page {doc.page}")
        canvas.restoreState()
    doc=SimpleDocTemplate(str(pdf_filename),pagesize=A4,rightMargin=18*mm,leftMargin=18*mm,
        topMargin=17*mm,bottomMargin=20*mm,title=f"Alpha Capital Intelligence - {title}",author="Alpha Capital Intelligence")
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    logger.info("Professional PDF report saved to %s",pdf_filename)
    logger.info("Text report saved to %s",filename)
    logger.info("Full data saved to %s",json_filename)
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
