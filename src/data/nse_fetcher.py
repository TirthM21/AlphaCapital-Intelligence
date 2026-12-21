import logging
from io import StringIO
from pathlib import Path
from typing import Dict, List
from urllib.parse import quote

import pandas as pd
import requests
from nse import NSE

logger = logging.getLogger(__name__)


class NSEFetcher:
    """Fetch NSE equity universes using NSE's public market-data endpoints."""

    INDEX_API = "https://www.nseindia.com/api/equity-stockIndices"

    def __init__(self, download_folder: str = "./data/nse_downloads"):
        self.download_folder = Path(download_folder)
        self.download_folder.mkdir(parents=True, exist_ok=True)
        self.headers = {
            "User-Agent": (
                "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
            ),
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "en-US,en;q=0.9",
            "Referer": "https://www.nseindia.com/market-data/live-equity-market",
            "Connection": "keep-alive",
        }
        self.fallback = [
            "RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK",
            "SBIN", "BHARTIARTL", "ITC", "KOTAKBANK", "LT",
        ]

    def _fetch_index_symbols(self, index_name: str) -> List[str]:
        """Fetch constituents from NSE's current equity-stock-indices API."""
        session = requests.Session()
        session.headers.update(self.headers)
        try:
            # NSE requires a homepage request first so the session receives cookies.
            landing = session.get("https://www.nseindia.com", timeout=15)
            landing.raise_for_status()
            response = session.get(
                self.INDEX_API,
                params={"index": index_name},
                timeout=20,
            )
            response.raise_for_status()
            payload = response.json()
            rows = payload.get("data", []) if isinstance(payload, dict) else []
            symbols = []
            for row in rows:
                if not isinstance(row, dict):
                    continue
                symbol = str(row.get("symbol") or "").strip().upper()
                if symbol and symbol != index_name.strip().upper():
                    symbols.append(symbol)
            symbols = sorted(set(symbols))
            if not symbols:
                logger.warning("NSE returned no constituents for index %s", index_name)
            else:
                logger.info("Fetched %s constituents for %s from NSE API", len(symbols), index_name)
            return symbols
        except (requests.RequestException, ValueError, TypeError) as exc:
            logger.error("NSE index API failed for %s: %s", index_name, exc)
            return []
        finally:
            session.close()

    def get_all_equity_stocks(self) -> List[str]:
        """Fetch all equity symbols from NSE's security-wise CSV."""
        urls = (
            "https://archives.nseindia.com/content/equities/EQUITY_L.csv",
            "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
        )
        for url in urls:
            try:
                response = requests.get(url, headers=self.headers, timeout=20)
                response.raise_for_status()
                frame = pd.read_csv(StringIO(response.text))
                if "SYMBOL" not in frame.columns:
                    continue
                if " SERIES" in frame.columns:
                    frame = frame[frame[" SERIES"].astype(str).str.strip().eq("EQ")]
                symbols = (
                    frame["SYMBOL"].dropna().astype(str).str.strip().str.upper()
                    .loc[lambda values: values.ne("")]
                    .drop_duplicates().tolist()
                )
                if symbols:
                    logger.info("Fetched %s NSE equity symbols from CSV", len(symbols))
                    return symbols
            except (requests.RequestException, ValueError, pd.errors.ParserError) as exc:
                logger.warning("NSE equity CSV failed (%s): %s", url, exc)

        # The index API is a better fallback than the removed nse-python method.
        symbols = self._fetch_index_symbols("NIFTY 500")
        return symbols or self.fallback

    def get_index_stocks(self, index_name: str) -> List[str]:
        """Fetch symbols belonging to a specific NSE index."""
        return self._fetch_index_symbols(index_name)

    def get_etfs(self) -> List[str]:
        """Fetch NSE ETF symbols."""
        try:
            with NSE(str(self.download_folder)) as nse:
                data = nse.listEtf()
                if isinstance(data, dict) and "data" in data:
                    return [item["symbol"] for item in data["data"] if item.get("symbol")]
        except Exception as exc:
            logger.error("Error fetching ETFs: %s", exc)
        return ["NIFTYBEES", "BANKBEES", "GOLDBEES"]

    def get_ipos(self, type: str = "current") -> List[str]:
        """Fetch IPO information and return available symbols."""
        try:
            with NSE(str(self.download_folder)) as nse:
                if type == "current":
                    data = nse.listCurrentIPO()
                elif type == "upcoming":
                    data = nse.listUpcomingIPO()
                elif type == "past":
                    import datetime
                    fromdate = datetime.datetime.now() - datetime.timedelta(days=730)
                    data = nse.listPastIPO(from_date=fromdate, to_date=datetime.datetime.now())
                else:
                    return []
                symbols = []
                for item in data or []:
                    symbol = item.get("symbol") or item.get("issueSymbol")
                    if symbol:
                        symbols.append(str(symbol).strip().upper())
                return symbols
        except Exception as exc:
            logger.error("Error fetching IPOs: %s", exc)
        return []

    def get_fno_stocks(self) -> List[str]:
        """Fetch all F&O stocks from the NSE index constituents endpoint."""
        return self._fetch_index_symbols("SECURITIES IN F&O") or self.fallback

    def get_market_status(self) -> List[Dict]:
        """Fetch current market status."""
        try:
            with NSE(str(self.download_folder)) as nse:
                return nse.status()
        except Exception as exc:
            logger.error("Error fetching market status: %s", exc)
        return []

    def get_index_list(self) -> Dict:
        """Fetch list of all indices."""
        try:
            with NSE(str(self.download_folder)) as nse:
                return nse.listIndices()
        except Exception as exc:
            logger.error("Error fetching index list: %s", exc)
        return {}
