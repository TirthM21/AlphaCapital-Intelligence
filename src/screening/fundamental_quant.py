"""Quarterly cross-sectional fundamental ranking for NSE equities.

Uses publicly reported financial statements via yfinance. Missing inputs stay
missing (never silently treated as zero); scores are percentile ranks and are
research heuristics, not return forecasts. This module deliberately does not
modify Minervini/SEPA logic.
"""
from __future__ import annotations

import logging
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)


def _row(frame, names):
    if frame is None or frame.empty:
        return pd.Series(dtype=float)
    lookup = {str(x).strip().lower(): x for x in frame.index}
    for name in names:
        key = lookup.get(name.lower())
        if key is not None:
            s = pd.to_numeric(frame.loc[key], errors="coerce").dropna()
            if not s.empty:
                return s.sort_index()
    return pd.Series(dtype=float)


def _latest_pair(series):
    if len(series) < 2:
        return (np.nan, np.nan)
    return float(series.iloc[-1]), float(series.iloc[-2])


def _safe_div(a, b):
    try:
        a, b = float(a), float(b)
        if not np.isfinite(a) or not np.isfinite(b) or b == 0:
            return np.nan
        return a / b
    except (TypeError, ValueError):
        return np.nan


def _pct_change(current, previous):
    if not np.isfinite(current) or not np.isfinite(previous) or previous == 0:
        return np.nan
    return (current / abs(previous) - np.sign(previous)) * 100 if previous < 0 else (current / previous - 1) * 100


def _fscore(financials, balance, cashflow):
    """Piotroski-style nine signals, with missing signals excluded from denominator."""
    ni = _row(financials, ["Net Income", "Net Income Common Stockholders"])
    roa = _row(financials, ["Return On Assets"])
    assets = _row(balance, ["Total Assets"])
    cfo = _row(cashflow, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"])
    debt = _row(balance, ["Total Debt", "Long Term Debt"])
    current_assets = _row(balance, ["Current Assets"])
    current_liab = _row(balance, ["Current Liabilities"])
    gross_profit = _row(financials, ["Gross Profit"])
    revenue = _row(financials, ["Total Revenue", "Operating Revenue"])
    shares = _row(financials, ["Diluted Average Shares", "Basic Average Shares"])
    signals = []

    if len(ni) >= 2:
        signals.append(int(ni.iloc[-1] > 0))
    if len(roa) >= 2:
        signals.append(int(roa.iloc[-1] > roa.iloc[-2]))
    elif len(ni) >= 2 and len(assets) >= 2:
        signals.append(int(_safe_div(ni.iloc[-1], assets.iloc[-1]) > _safe_div(ni.iloc[-2], assets.iloc[-2])))
    if len(cfo) >= 1:
        signals.append(int(cfo.iloc[-1] > 0))
    if len(cfo) >= 1 and len(ni) >= 1:
        signals.append(int(cfo.iloc[-1] > ni.iloc[-1]))
    if len(debt) >= 2 and len(assets) >= 2:
        signals.append(int(_safe_div(debt.iloc[-1], assets.iloc[-1]) < _safe_div(debt.iloc[-2], assets.iloc[-2])))
    if len(current_assets) >= 2 and len(current_liab) >= 2:
        signals.append(int(_safe_div(current_assets.iloc[-1], current_liab.iloc[-1]) > _safe_div(current_assets.iloc[-2], current_liab.iloc[-2])))
    if len(gross_profit) >= 2 and len(revenue) >= 2 and len(assets) >= 2:
        gp_a_now = _safe_div(gross_profit.iloc[-1], revenue.iloc[-1])
        gp_a_prev = _safe_div(gross_profit.iloc[-2], revenue.iloc[-2])
        signals.append(int(gp_a_now > gp_a_prev))
    if len(revenue) >= 2 and len(assets) >= 2:
        turnover_now = _safe_div(revenue.iloc[-1], assets.iloc[-1])
        turnover_prev = _safe_div(revenue.iloc[-2], assets.iloc[-2])
        signals.append(int(turnover_now > turnover_prev))
    if len(shares) >= 2:
        signals.append(int(shares.iloc[-1] <= shares.iloc[-2]))
    return (float(sum(signals)) if signals else np.nan, len(signals))


def extract_fundamental_snapshot(ticker):
    """Fetch annual and quarterly statements; return point-in-time latest available values."""
    try:
        obj = yf.Ticker(ticker)
        info = obj.get_info() or {}
        qinc, qbal, qcf = obj.quarterly_income_stmt, obj.quarterly_balance_sheet, obj.quarterly_cashflow
        ainc, abal, acf = obj.income_stmt, obj.balance_sheet, obj.cashflow
        revenue = _row(qinc, ["Total Revenue", "Operating Revenue"])
        eps = _row(qinc, ["Diluted EPS", "Basic EPS"])
        op_income = _row(qinc, ["Operating Income"])
        gross_profit = _row(qinc, ["Gross Profit"])
        net_income = _row(qinc, ["Net Income", "Net Income Common Stockholders"])
        cashflow = _row(qcf, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"])
        capex = _row(qcf, ["Capital Expenditure", "Capital Expenditures"])
        assets = _row(qbal, ["Total Assets"])
        debt = _row(qbal, ["Total Debt", "Long Term Debt"])
        equity = _row(qbal, ["Stockholders Equity", "Total Stockholder Equity"])
        current_assets = _row(qbal, ["Current Assets"])
        current_liab = _row(qbal, ["Current Liabilities"])
        rev_now, rev_prev = _latest_pair(revenue)
        eps_now, eps_prev = _latest_pair(eps)
        op_now = float(op_income.iloc[-1]) if len(op_income) else np.nan
        gp_now = float(gross_profit.iloc[-1]) if len(gross_profit) else np.nan
        ni_now = float(net_income.iloc[-1]) if len(net_income) else np.nan
        cfo_now = float(cashflow.iloc[-1]) if len(cashflow) else np.nan
        capex_now = abs(float(capex.iloc[-1])) if len(capex) else np.nan
        asset_now = float(assets.iloc[-1]) if len(assets) else np.nan
        debt_now = float(debt.iloc[-1]) if len(debt) else np.nan
        equity_now = float(equity.iloc[-1]) if len(equity) else np.nan
        ca_now = float(current_assets.iloc[-1]) if len(current_assets) else np.nan
        cl_now = float(current_liab.iloc[-1]) if len(current_liab) else np.nan

        # Quarterly statements are reported in reverse chronology by Yahoo;
        # YoY growth uses the same quarter one year earlier only when present.
        rev_yoy = np.nan
        eps_yoy = np.nan
        if len(revenue) >= 5:
            rev_yoy = _pct_change(float(revenue.iloc[-1]), float(revenue.iloc[-5]))
        elif info.get("revenueGrowth") is not None:
            rev_yoy = float(info["revenueGrowth"]) * 100
        if len(eps) >= 5:
            eps_yoy = _pct_change(float(eps.iloc[-1]), float(eps.iloc[-5]))
        elif info.get("earningsQuarterlyGrowth") is not None:
            eps_yoy = float(info["earningsQuarterlyGrowth"]) * 100

        fscore, fscore_n = _fscore(ainc, abal, acf)
        annual_ni = _row(ainc, ["Net Income", "Net Income Common Stockholders"])
        annual_cfo = _row(acf, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"])
        annual_assets = _row(abal, ["Total Assets"])
        accrual_quality = np.nan
        if len(annual_ni) and len(annual_cfo) and len(annual_assets):
            accrual_quality = -_safe_div(float(annual_ni.iloc[-1]) - float(annual_cfo.iloc[-1]), float(annual_assets.iloc[-1]))
        sector = str(info.get("sector") or "Unknown")
        financial = any(x in sector.lower() for x in ["financial", "bank", "insurance"])
        market_cap = info.get("marketCap")
        price = info.get("currentPrice") or info.get("regularMarketPrice")
        pe = info.get("trailingPE")
        pb = info.get("priceToBook")
        ev_ebitda = info.get("enterpriseToEbitda")
        div_yield = info.get("dividendYield")
        shares_change = np.nan
        if len(_row(ainc, ["Diluted Average Shares", "Basic Average Shares"])) >= 2:
            sh = _row(ainc, ["Diluted Average Shares", "Basic Average Shares"])
            shares_change = _pct_change(float(sh.iloc[-1]), float(sh.iloc[-2]))

        return {
            "ticker": ticker, "company": info.get("longName") or ticker, "sector": sector,
            "market_cap": market_cap, "price": price, "pe": pe, "pb": pb,
            "ev_ebitda": ev_ebitda, "dividend_yield": div_yield,
            "quarterly_revenue_yoy": rev_yoy, "quarterly_eps_yoy": eps_yoy,
            "operating_margin": _safe_div(op_now, rev_now) * 100 if np.isfinite(rev_now) else np.nan,
            "gross_margin": _safe_div(gp_now, rev_now) * 100 if np.isfinite(rev_now) else np.nan,
            "gross_profit_to_assets": _safe_div(gp_now, asset_now),
            "cfo_to_net_income": _safe_div(cfo_now, ni_now),
            "accrual_quality": accrual_quality,
            "free_cash_flow": cfo_now - capex_now if np.isfinite(cfo_now) and np.isfinite(capex_now) else np.nan,
            "debt_to_equity": _safe_div(debt_now, equity_now) if not financial else np.nan,
            "current_ratio": _safe_div(ca_now, cl_now) if not financial else np.nan,
            "asset_growth": _pct_change(asset_now, float(assets.iloc[-2])) if len(assets) >= 2 else np.nan,
            "shares_change": shares_change,
            "f_score": fscore, "f_score_coverage": fscore_n,
            "financial_sector": financial,
            "data_asof": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as exc:
        logger.warning("Fundamental fetch failed for %s: %s", ticker, exc)
        return None


def _percentile(series, higher_is_better=True):
    values = pd.to_numeric(series, errors="coerce")
    ranked = values.rank(pct=True, method="average")
    return ranked if higher_is_better else 1.0 - ranked


def score_fundamental_universe(rows):
    """Sector-aware, cross-sectional percentile composite; does not impute missing values."""
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    score_cols = {
        "profitability": [("gross_profit_to_assets", True), ("gross_margin", True), ("operating_margin", True), ("cfo_to_net_income", True), ("accrual_quality", True)],
        "growth": [("quarterly_revenue_yoy", True), ("quarterly_eps_yoy", True)],
        "safety": [("debt_to_equity", False), ("current_ratio", True), ("asset_growth", False), ("shares_change", False)],
        "value": [("pe", False), ("pb", False), ("ev_ebitda", False), ("dividend_yield", True)],
        "fundamental_strength": [("f_score", True)],
    }
    for group, factors in score_cols.items():
        component_cols = []
        for col, higher in factors:
            if col not in df:
                continue
            valid = pd.to_numeric(df[col], errors="coerce")
            # Avoid nonsensical negative valuation multiples in value ranks.
            if col in {"pe", "pb", "ev_ebitda"}:
                valid = valid.where(valid > 0)
            rank_col = f"{col}_pct"
            global_rank = _percentile(valid, higher)
            if "sector" in df.columns:
                sector_rank = pd.Series(np.nan, index=df.index, dtype=float)
                for _, indices in df.groupby("sector", dropna=False).groups.items():
                    sector_values = valid.loc[indices]
                    if sector_values.notna().sum() >= 5:
                        sector_rank.loc[indices] = _percentile(sector_values, higher)
                    else:
                        sector_rank.loc[indices] = global_rank.loc[indices]
                df[rank_col] = sector_rank
            else:
                df[rank_col] = global_rank
            component_cols.append(rank_col)
        df[group + "_score"] = df[component_cols].mean(axis=1, skipna=True) * 100 if component_cols else np.nan
        df[group + "_coverage"] = df[component_cols].notna().sum(axis=1) if component_cols else 0

    weights = {"profitability_score": .25, "growth_score": .25, "safety_score": .20,
               "value_score": .15, "fundamental_strength_score": .15}
    weighted, weight_sum = 0.0, 0.0
    for col, weight in weights.items():
        valid = df[col].notna()
        weighted = weighted + df[col].fillna(0) * weight
        weight_sum = weight_sum + valid.astype(float) * weight
    df["fundamental_score"] = (weighted / weight_sum.replace(0, np.nan)).round(2)
    df["coverage_pct"] = (weight_sum * 100).round(1)
    # Require broad enough data coverage; no false precision from one available metric.
    df = df[df["coverage_pct"] >= 55].copy()
    df["rank"] = df["fundamental_score"].rank(ascending=False, method="min").astype(int)
    return df.sort_values(["fundamental_score", "coverage_pct"], ascending=False)


def run_quarterly_fundamental_scan(tickers, max_workers=8):
    rows = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(extract_fundamental_snapshot, t): t for t in tickers}
        for future in as_completed(futures):
            row = future.result()
            if row:
                rows.append(row)
    return score_fundamental_universe(rows)


def write_fundamental_report(ranked, out_dir="data/reports/fundamentals"):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, LongTable
    from xml.sax.saxutils import escape
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path, pdf_path = out / f"quarterly_fundamentals_{stamp}.csv", out / f"quarterly_fundamentals_{stamp}.pdf"
    json_path = out / f"quarterly_fundamentals_{stamp}.json"
    ranked.to_csv(csv_path, index=False)
    ranked.to_json(json_path, orient="records", indent=2)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="SmallCell", parent=styles["BodyText"], fontSize=7, leading=8))
    story = [Paragraph("ALPHA CAPITAL INTELLIGENCE", styles["Title"]),
             Paragraph("QUARTERLY FUNDAMENTAL QUANT SCREEN | NSE INDIA", styles["Heading2"]),
             Paragraph(f"Generated {datetime.now().strftime('%d %b %Y %H:%M')} | Top 30 shown | Ranking is cross-sectional, not a forecast.", styles["Normal"]),
             Spacer(1, 5*mm),
             Paragraph("Method", styles["Heading2"]),
             Paragraph("Composite: profitability 25%, growth 25%, safety 20%, value 15%, Piotroski-style fundamental strength 15%. Components are percentile-ranked across the available universe. Missing metrics are excluded from each row's denominator; stocks require at least 55% weighted coverage. Banks/insurers are not scored on industrial debt-to-equity/current-ratio measures. Financial statements are fetched from Yahoo Finance and may be incomplete or delayed; verify reported filings before acting.", styles["BodyText"]),
             Spacer(1, 4*mm)]
    cols = ["Rank","Ticker","Sector","Score","Coverage","F-score","Revenue YoY","EPS YoY","ROE proxy"]
    data = [cols]
    for _, r in ranked.head(30).iterrows():
        def fmt(v, suffix=""):
            try:
                return f"{float(v):.1f}{suffix}" if np.isfinite(float(v)) else "N/A"
            except (TypeError, ValueError):
                return "N/A"
        data.append([str(int(r["rank"])), str(r["ticker"]), str(r["sector"])[:18], fmt(r["fundamental_score"]),
                     fmt(r["coverage_pct"], "%"), fmt(r.get("f_score")), fmt(r.get("quarterly_revenue_yoy"), "%"),
                     fmt(r.get("quarterly_eps_yoy"), "%"), fmt(r.get("gross_margin"), "%")])
    table = LongTable(data, repeatRows=1, colWidths=[12*mm,25*mm,34*mm,16*mm,18*mm,16*mm,22*mm,22*mm,22*mm])
    table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#243B53")),
        ("TEXTCOLOR",(0,0),(-1,0),colors.white),("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),
        ("FONTSIZE",(0,0),(-1,-1),7),("GRID",(0,0),(-1,-1),.25,colors.lightgrey),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#F3F6F9")]),
        ("VALIGN",(0,0),(-1,-1),"MIDDLE"),("LEFTPADDING",(0,0),(-1,-1),4),("RIGHTPADDING",(0,0),(-1,-1),4)]))
    story.append(table)
    story += [Spacer(1,5*mm), Paragraph("Research limitations", styles["Heading2"]),
              Paragraph("This is a quarterly fundamental ranking, not a historical backtest. The available Yahoo Finance statement history and current company metadata are not a point-in-time institutional database; historical survivorship and look-ahead bias cannot be ruled out. The model should be paper-tracked and validated against a point-in-time source before capital allocation.", styles["BodyText"])]
    SimpleDocTemplate(str(pdf_path), pagesize=landscape(A4), rightMargin=12*mm, leftMargin=12*mm, topMargin=12*mm, bottomMargin=12*mm).build(story)
    return str(pdf_path), str(csv_path), str(json_path)
