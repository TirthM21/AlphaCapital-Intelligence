#!/usr/bin/env python3
"""Quarterly NSE fundamental quant screen; separate from and does not alter SEPA."""
import argparse
import logging
import os
from pathlib import Path

from src.data.universe_fetcher import StockUniverseFetcher
from src.screening.fundamental_quant import run_quarterly_fundamental_scan, write_fundamental_report
from src.notifications.telegram_notifier import TelegramNotifier

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Quarterly NSE fundamental quant screen")
    parser.add_argument("--index", default="NIFTY 500", help="Universe; default NIFTY 500")
    parser.add_argument("--test", action="store_true", help="Run only first 20 symbols")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    universe = StockUniverseFetcher().fetch_universe(index_name=args.index)
    tickers = [x if "." in x else f"{x}.NS" for x in universe]
    if args.test:
        tickers = tickers[:20]
    if not tickers:
        raise SystemExit(f"No tickers found for {args.index}")

    logger.info("Fetching quarterly/annual fundamentals for %s stocks (%s)", len(tickers), args.index)
    ranked = run_quarterly_fundamental_scan(tickers, max_workers=max(1, min(args.workers, 12)))
    if ranked.empty:
        logger.error("No stocks met the minimum fundamental data-coverage requirement.")
        return 2

    pdf_path, csv_path, json_path = write_fundamental_report(ranked)
    logger.info("Fundamental scan completed: %s ranked stocks; PDF=%s", len(ranked), pdf_path)
    top = ranked.head(10)
    lines = ["📊 *Quarterly Fundamental Quant Screen*", f"Universe: {args.index}", f"Stocks ranked: {len(ranked)}", "", "*Top candidates*"]
    for _, row in top.iterrows():
        lines.append(f"{int(row['rank'])}. {row['ticker']} — score {row['fundamental_score']:.1f}/100 | {row['sector']}")
    lines += ["", "Score is a relative research ranking, not a return probability or a trade recommendation."]
    notifier = TelegramNotifier()
    notifier.send_message("\n".join(lines))
    if not notifier.send_document(pdf_path, f"Quarterly NSE Fundamental Quant Report | {args.index} | {len(ranked)} ranked stocks"):
        logger.warning("Telegram PDF delivery not confirmed; check TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
