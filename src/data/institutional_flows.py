"""NSE cash-market FII/FPI and DII flow context (market-wide, not stock-specific)."""
import csv
import logging
import time
from pathlib import Path

import requests

logger = logging.getLogger(__name__)
HOME = "https://www.nseindia.com"
ENDPOINT = "https://www.nseindia.com/api/fiidiiTradeReact"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/124.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://www.nseindia.com/reports/fii-dii",
}


def fetch_fii_dii_context(history_path="data/market_context/fii_dii_history.csv"):
    """Fetch latest NSE daily FII/DII data and append it to a local history file."""
    session = requests.Session()
    session.headers.update(HEADERS)
    try:
        session.get(HOME, timeout=15)
        session.get(HOME + "/reports/fii-dii", timeout=15)
        response = session.get(ENDPOINT, timeout=20)
        response.raise_for_status()
        raw = response.json()
    except Exception as exc:
        logger.warning("NSE FII/DII data unavailable: %s", exc)
        return {"available": False, "source": "NSE", "note": str(exc)}

    rows = []
    for item in raw if isinstance(raw, list) else []:
        try:
            rows.append({
                "date": str(item.get("date", "")),
                "category": str(item.get("category", "")).strip().upper(),
                "buy_value_cr": float(item.get("buyValue") or 0),
                "sell_value_cr": float(item.get("sellValue") or 0),
                "net_value_cr": float(item.get("netValue") or 0),
            })
        except (TypeError, ValueError):
            continue
    if not rows:
        return {"available": False, "source": "NSE", "note": "NSE returned no parseable rows."}

    path = Path(history_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = set()
    if path.exists():
        with path.open(newline="", encoding="utf-8") as handle:
            existing = {(r["date"], r["category"]) for r in csv.DictReader(handle)}
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        if write_header:
            writer.writeheader()
        for row in rows:
            if (row["date"], row["category"]) not in existing:
                writer.writerow(row)

    latest_date = max(r["date"] for r in rows)
    latest = [r for r in rows if r["date"] == latest_date]
    history = []
    if path.exists():
        with path.open(newline="", encoding="utf-8") as handle:
            history = list(csv.DictReader(handle))
    by_category = {}
    for category in ("FII/FPI", "DII"):
        matched = [
            r for r in history
            if ("DII" in r["category"]) if category == "DII"
        ] if category == "DII" else [
            r for r in history if "FII" in r["category"] or "FPI" in r["category"]
        ]
        dates = sorted({r["date"] for r in matched})
        if dates:
            recent = dates[-5:]
            by_category[category] = {
                "latest_net_cr": sum(float(r["net_value_cr"]) for r in matched if r["date"] == dates[-1]),
                "five_session_net_cr": sum(float(r["net_value_cr"]) for r in matched if r["date"] in recent),
                "observations": len(recent),
            }
    return {
        "available": True, "source": "NSE India", "data_date": latest_date,
        "latest": latest, "rolling": by_category,
        "disclaimer": "Market-wide cash flows, not individual-stock institutional transactions; provisional and subject to revision.",
    }
