"""Data fetching module for retrieving stock data from Yahoo Finance.

This module provides a robust interface for fetching stock fundamentals and
price history with caching, error handling, and retry logic.
"""

import logging
import os
import pickle
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import pandas as pd
import yfinance as yf

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class YahooFinanceFetcher:
    """Fetches stock data from Yahoo Finance with caching and error handling.

    This class provides methods to fetch fundamental data and price history
    for stocks, with automatic caching to reduce API calls and retry logic
    for network failures.

    Attributes:
        cache_dir: Directory path for storing cached data files.
        cache_expiry_hours: Number of hours before cache expires (default: 24).
        max_retries: Maximum number of retry attempts for API calls (default: 3).
        retry_delay: Delay in seconds between retry attempts (default: 2).

    Example:
        >>> fetcher = YahooFinanceFetcher()
        >>> fundamentals = fetcher.fetch_fundamentals("AAPL")
        >>> prices = fetcher.fetch_price_history("AAPL", period="5y")
        >>> all_data = fetcher.fetch_multiple(["AAPL", "MSFT", "GOOGL"])
    """

    @staticmethod
    def _normalize_price_frame(data: Any) -> Any:
        """Normalize OHLCV data and remove incomplete/invalid market bars.

        Yahoo batch downloads can include a trailing, partially populated row.
        Keeping that row poisons rolling indicators and can emit signals with
        no valid spot price. Apply the same validation to fresh and cached data.
        """
        # This cache helper is also used for fundamentals dictionaries.
        # Only tabular price frames should enter OHLCV validation.
        if not isinstance(data, pd.DataFrame):
            return data
        if data.empty:
            return data.copy()

        frame = data.copy()
        required = {"Open", "High", "Low", "Close", "Volume"}
        if isinstance(frame.columns, pd.MultiIndex):
            for level in range(frame.columns.nlevels):
                labels = {str(value).strip().title() for value in frame.columns.get_level_values(level)}
                if required.issubset(labels):
                    frame.columns = frame.columns.get_level_values(level)
                    break

        frame.columns = [str(column).strip().title() for column in frame.columns]
        required_columns = ["Open", "High", "Low", "Close", "Volume"]
        if not set(required_columns).issubset(frame.columns):
            logger.warning("Rejecting price frame with missing OHLCV columns: %s", list(frame.columns))
            return pd.DataFrame()

        if isinstance(frame.index, pd.DatetimeIndex) and frame.index.tz is not None:
            frame.index = frame.index.tz_localize(None)

        for column in required_columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frame = frame.replace([float("inf"), float("-inf")], float("nan"))
        frame = frame.dropna(subset=required_columns)
        frame = frame[
            (frame["Open"] > 0) & (frame["High"] > 0) &
            (frame["Low"] > 0) & (frame["Close"] > 0) &
            (frame["Volume"] > 0) &
            (frame["High"] >= frame[["Open", "Close", "Low"]].max(axis=1)) &
            (frame["Low"] <= frame[["Open", "Close", "High"]].min(axis=1))
        ]
        if isinstance(frame.index, pd.DatetimeIndex):
            frame = frame.sort_index()
            frame = frame.loc[~frame.index.duplicated(keep="last")]
        return frame

    def __init__(
        self,
        cache_dir: str = "./data/cache",
        cache_expiry_hours: int = 24,
        max_retries: int = 3,
        retry_delay: int = 2
    ) -> None:
        """Initialize the YahooFinanceFetcher.

        Args:
            cache_dir: Directory path for caching data. Created if it doesn't exist.
            cache_expiry_hours: Hours before cached data expires.
            max_retries: Maximum retry attempts for failed API calls.
            retry_delay: Seconds to wait between retries.
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_expiry_hours = cache_expiry_hours
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        logger.info(f"YahooFinanceFetcher initialized with cache_dir: {cache_dir}")

    def _get_cache_path(self, ticker: str, data_type: str) -> Path:
        """Get the cache file path for a given ticker and data type.

        Args:
            ticker: Stock ticker symbol.
            data_type: Type of data ('fundamentals' or 'prices').

        Returns:
            Path object for the cache file.
        """
        return self.cache_dir / f"{ticker}_{data_type}.pkl"

    def _load_best_cached_price_history(self, ticker: str, interval: str = "1d") -> Optional[pd.DataFrame]:
        """Load the largest cached price history available for a ticker."""
        candidates = sorted(
            self.cache_dir.glob(f"{ticker}_prices_*_{interval}.pkl"),
            key=lambda path: path.stat().st_size,
            reverse=True,
        )
        for cache_path in candidates:
            cached_data = self._load_from_cache(cache_path)
            if isinstance(cached_data, pd.DataFrame) and not cached_data.empty:
                return cached_data
        return None

    def _is_cache_valid(self, cache_path: Path) -> bool:
        """Check if cached data is still valid.

        Args:
            cache_path: Path to the cache file.

        Returns:
            True if cache exists and hasn't expired, False otherwise.
        """
        if not cache_path.exists():
            return False

        file_modified = datetime.fromtimestamp(cache_path.stat().st_mtime)
        expiry_time = datetime.now() - timedelta(hours=self.cache_expiry_hours)

        is_valid = file_modified > expiry_time
        if is_valid:
            logger.debug(f"Cache valid for {cache_path.name}")
        else:
            logger.debug(f"Cache expired for {cache_path.name}")

        return is_valid

    def _load_from_cache(self, cache_path: Path) -> Optional[Any]:
        """Load data from cache file.

        Args:
            cache_path: Path to the cache file.

        Returns:
            Cached data if successful, None otherwise.
        """
        try:
            with open(cache_path, 'rb') as f:
                data = pickle.load(f)
            data = self._normalize_price_frame(data)
            logger.info(f"Loaded data from cache: {cache_path.name}")
            return data
        except Exception as e:
            logger.warning(f"Failed to load cache {cache_path.name}: {e}")
            return None

    def _save_to_cache(self, data: Any, cache_path: Path) -> None:
        """Save data to cache file.

        Args:
            data: Data to cache.
            cache_path: Path to save the cache file.
        """
        try:
            data = self._normalize_price_frame(data)
            with open(cache_path, 'wb') as f:
                pickle.dump(data, f)
            logger.info(f"Saved data to cache: {cache_path.name}")
        except Exception as e:
            logger.warning(f"Failed to save cache {cache_path.name}: {e}")

    def _fetch_with_retry(self, ticker: str) -> Optional[yf.Ticker]:
        """Fetch ticker data with retry logic.

        Args:
            ticker: Stock ticker symbol.

        Returns:
            yfinance Ticker object if successful, None otherwise.
        """
        for attempt in range(self.max_retries):
            try:
                stock = yf.Ticker(ticker)
                # Test if ticker is valid by accessing info
                _ = stock.info
                return stock
            except Exception as e:
                logger.warning(
                    f"Attempt {attempt + 1}/{self.max_retries} failed for {ticker}: {e}"
                )
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay)
                else:
                    logger.error(f"Failed to fetch {ticker} after {self.max_retries} attempts")
                    return None

    def fetch_fundamentals(self, ticker: str) -> Dict[str, Any]:
        """Fetch fundamental data for a stock.

        Retrieves key fundamental metrics including current price, 52-week high/low,
        P/E ratio, P/B ratio, debt-to-equity, and free cash flow.

        Args:
            ticker: Stock ticker symbol (e.g., 'AAPL').

        Returns:
            Dictionary containing fundamental metrics. Returns empty dict on failure.

        Example:
            >>> fetcher = YahooFinanceFetcher()
            >>> data = fetcher.fetch_fundamentals("AAPL")
            >>> print(data['pe_ratio'])
        """
        cache_path = self._get_cache_path(ticker, 'fundamentals')

        # Check cache first
        if self._is_cache_valid(cache_path):
            cached_data = self._load_from_cache(cache_path)
            if cached_data is not None:
                return cached_data

        # Fetch from API
        logger.info(f"Fetching fundamentals for {ticker}")
        stock = self._fetch_with_retry(ticker)

        if stock is None:
            logger.error(f"Could not fetch fundamentals for {ticker}")
            return {}

        try:
            info = stock.info

            # Extract fundamental metrics with safe defaults
            fundamentals = {
                'ticker': ticker,
                'name': info.get('longName', ticker),
                'sector': info.get('sector', 'Unknown'),
                'current_price': info.get('currentPrice') or info.get('regularMarketPrice'),
                'week_52_high': info.get('fiftyTwoWeekHigh'),
                'week_52_low': info.get('fiftyTwoWeekLow'),
                'pe_ratio': info.get('trailingPE') or info.get('forwardPE'),
                'pb_ratio': info.get('priceToBook'),
                'debt_to_equity': info.get('debtToEquity'),
                'free_cash_flow': info.get('freeCashflow'),
                'market_cap': info.get('marketCap'),
                'trailing_eps': info.get('trailingEps'),
                'forward_eps': info.get('forwardEps'),
                'dividend_yield': info.get('dividendYield'),
                'fetch_date': datetime.now().isoformat()
            }

            # Log warnings for missing data
            missing_fields = [k for k, v in fundamentals.items() if v is None and k not in ['ticker', 'name', 'sector', 'fetch_date']]
            if missing_fields:
                logger.warning(f"Missing data for {ticker}: {', '.join(missing_fields)}")

            # Cache the results
            self._save_to_cache(fundamentals, cache_path)

            logger.info(f"Successfully fetched fundamentals for {ticker}")
            return fundamentals

        except Exception as e:
            logger.error(f"Error extracting fundamentals for {ticker}: {e}")
            return {}

    def load_cached_fundamentals(self, ticker: str) -> Dict[str, Any]:
        """Load fundamentals from cache only, without any network calls."""
        cache_path = self._get_cache_path(ticker, 'fundamentals')
        cached_data = self._load_from_cache(cache_path) if cache_path.exists() else None
        return cached_data if isinstance(cached_data, dict) else {}

    def fetch_price_history(
        self,
        ticker: str,
        period: str = "5y",
        interval: str = "1d",
        cached_only: bool = False,
    ) -> pd.DataFrame:
        """Fetch historical price data for a stock.

        Retrieves OHLCV (Open, High, Low, Close, Volume) data for the specified period.

        Args:
            ticker: Stock ticker symbol (e.g., 'AAPL').
            period: Time period for historical data. Valid values: 1d, 5d, 1mo, 3mo,
                   6mo, 1y, 2y, 5y, 10y, ytd, max. Default is '5y'.
            interval: Data interval. Valid values: 1m, 2m, 5m, 15m, 30m, 60m, 90m,
                     1h, 1d, 5d, 1wk, 1mo, 3mo. Default is '1d'.

        Returns:
            DataFrame with columns: Date (index), Open, High, Low, Close, Volume.
            Returns empty DataFrame on failure.

        Example:
            >>> fetcher = YahooFinanceFetcher()
            >>> prices = fetcher.fetch_price_history("AAPL", period="1y")
            >>> print(prices.head())
        """
        cache_path = self._get_cache_path(ticker, f'prices_{period}_{interval}')

        # Check cache first
        if self._is_cache_valid(cache_path):
            cached_data = self._load_from_cache(cache_path)
            if cached_data is not None and isinstance(cached_data, pd.DataFrame):
                return cached_data
        elif cached_only and cache_path.exists():
            cached_data = self._load_from_cache(cache_path)
            if cached_data is not None and isinstance(cached_data, pd.DataFrame):
                return cached_data

        if cached_only:
            fallback = self._load_best_cached_price_history(ticker, interval=interval)
            return fallback if isinstance(fallback, pd.DataFrame) else pd.DataFrame()

        # Fetch from API
        logger.info(f"Fetching price history for {ticker} (period={period}, interval={interval})")
        stock = self._fetch_with_retry(ticker)

        if stock is None:
            logger.error(f"Could not fetch price history for {ticker}")
            return pd.DataFrame()

        try:
            # Fetch historical data
            hist = stock.history(period=period, interval=interval)

            if hist.empty:
                logger.warning(f"No price history data available for {ticker}")
                return pd.DataFrame()

            # Clean up the DataFrame - keep DatetimeIndex for consistency with git_fetcher
            # DO NOT reset_index() - we want to preserve the DatetimeIndex from yfinance
            hist.columns = [col.capitalize() for col in hist.columns]

            # Ensure index is DatetimeIndex (yfinance should provide this)
            if not isinstance(hist.index, pd.DatetimeIndex):
                logger.warning(f"{ticker}: yfinance returned non-DatetimeIndex: {type(hist.index)}")
                return pd.DataFrame()

            # Select only OHLCV columns (no 'Date' column - it's the index)
            available_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
            hist = hist[[col for col in available_cols if col in hist.columns]]

            # Cache the results
            self._save_to_cache(hist, cache_path)

            logger.info(f"Successfully fetched {len(hist)} price records for {ticker}")
            return hist

        except Exception as e:
            logger.error(f"Error fetching price history for {ticker}: {e}")
            return pd.DataFrame()

    def fetch_multiple(
        self,
        tickers: List[str],
        period: str = "5y"
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Fetch fundamentals and price history for multiple stocks.

        Args:
            tickers: List of stock ticker symbols.
            period: Time period for historical data (default: '5y').

        Returns:
            Tuple of (fundamentals_df, prices_df):
                - fundamentals_df: DataFrame with one row per ticker
                - prices_df: DataFrame with all price data, includes 'ticker' column

        Example:
            >>> fetcher = YahooFinanceFetcher()
            >>> fundamentals, prices = fetcher.fetch_multiple(["AAPL", "MSFT", "GOOGL"])
            >>> print(fundamentals[['ticker', 'pe_ratio', 'pb_ratio']])
        """
        logger.info(f"Fetching data for {len(tickers)} tickers")

        all_fundamentals = []
        all_prices = []

        for ticker in tickers:
            # Fetch fundamentals
            fundamentals = self.fetch_fundamentals(ticker)
            if fundamentals:
                all_fundamentals.append(fundamentals)

            # Fetch price history
            prices = self.fetch_price_history(ticker, period=period)
            if not prices.empty:
                prices['ticker'] = ticker
                all_prices.append(prices)

        # Combine all data
        fundamentals_df = pd.DataFrame(all_fundamentals) if all_fundamentals else pd.DataFrame()
        prices_df = pd.concat(all_prices) if all_prices else pd.DataFrame()

        logger.info(
            f"Fetched {len(all_fundamentals)}/{len(tickers)} fundamentals, "
            f"{len(all_prices)}/{len(tickers)} price histories"
        )

        return fundamentals_df, prices_df

    def batch_download(
        self,
        tickers: List[str],
        period: str = "2y",
        interval: str = "1d",
        group_by: str = 'ticker',
        threads: bool = True,
        cached_only: bool = False,
        force_refresh: bool = False,
    ) -> Dict[str, pd.DataFrame]:
        """Download price history for multiple tickers in one call.

        Args:
            tickers: List of tickers to download
            period: Data period (1y, 2y, 5y, max)
            interval: Data interval (1d)
            group_by: How to group results ('ticker' or 'column')
            threads: Whether to use threads for downloading
            cached_only: Use local cache only
            force_refresh: Bypass cached histories and request fresh provider data

        Returns:
            Dict mapping ticker to its price DataFrame
        """
        logger.info(f"Batch downloading {len(tickers)} tickers (period={period}, threads={threads})...")
        
        try:
            results: Dict[str, pd.DataFrame] = {}
            missing_tickers: List[str] = []

            for ticker in tickers:
                cache_path = self._get_cache_path(ticker, f'prices_{period}_{interval}')
                if not force_refresh and (self._is_cache_valid(cache_path) or (cached_only and cache_path.exists())):
                    cached_data = self._load_from_cache(cache_path)
                    if isinstance(cached_data, pd.DataFrame) and not cached_data.empty:
                        results[ticker] = cached_data
                        continue
                if cached_only and not force_refresh:
                    fallback = self._load_best_cached_price_history(ticker, interval=interval)
                    if isinstance(fallback, pd.DataFrame) and not fallback.empty:
                        results[ticker] = fallback
                        continue
                missing_tickers.append(ticker)

            if missing_tickers and not cached_only:
                data = pd.DataFrame()
                for attempt in range(self.max_retries):
                    try:
                        data = yf.download(
                            missing_tickers,
                            period=period,
                            interval=interval,
                            group_by=group_by,
                            threads=threads,
                            progress=False,
                            auto_adjust=True,
                            actions=False,
                        )
                        if isinstance(data, pd.DataFrame) and not data.empty:
                            break
                        logger.warning(
                            "Yahoo batch returned no rows for %s tickers (attempt %s/%s).",
                            len(missing_tickers), attempt + 1, self.max_retries,
                        )
                    except Exception as exc:
                        logger.warning(
                            "Yahoo batch download failed (attempt %s/%s): %s",
                            attempt + 1, self.max_retries, exc,
                        )
                    if attempt < self.max_retries - 1:
                        time.sleep(self.retry_delay * (attempt + 1))

                if data.empty:
                    logger.error("Yahoo returned no batch data after %s attempts for %s tickers.",
                                 self.max_retries, len(missing_tickers))

                if len(missing_tickers) == 1:
                    ticker = missing_tickers[0]
                    ticker_data = data.copy()
                    if not ticker_data.empty:
                        ticker_data.columns = [col.capitalize() for col in ticker_data.columns]
                        results[ticker] = ticker_data
                        self._save_to_cache(
                            ticker_data,
                            self._get_cache_path(ticker, f'prices_{period}_{interval}')
                        )
                else:
                    for ticker in missing_tickers:
                        try:
                            ticker_data = data[ticker].dropna(how='all')
                            if not ticker_data.empty:
                                ticker_data.columns = [col.capitalize() for col in ticker_data.columns]
                                results[ticker] = ticker_data
                                self._save_to_cache(
                                    ticker_data,
                                    self._get_cache_path(ticker, f'prices_{period}_{interval}')
                                )
                        except KeyError:
                            logger.warning(f"No data found for {ticker} in batch download")

            elif missing_tickers and cached_only:
                logger.info(
                    "Cached-only batch download skipped %s tickers with no local cache.",
                    len(missing_tickers),
                )

            cleaned_results = {}
            for ticker, frame in results.items():
                clean_frame = self._normalize_price_frame(frame)
                if not clean_frame.empty:
                    cleaned_results[ticker] = clean_frame
                else:
                    logger.warning("%s: no complete valid OHLCV bars after cleaning.", ticker)

            logger.info(
                f"Batch download complete. Successfully retrieved {len(cleaned_results)}/{len(tickers)} "
                f"tickers with complete OHLCV bars ({len(tickers) - len(missing_tickers)} initially from cache)."
            )
            return cleaned_results
            
        except Exception as e:
            logger.error(f"Error during batch download: {e}")
            return {}

    def clear_cache(self, ticker: Optional[str] = None) -> None:
        """Clear cached data.

        Args:
            ticker: If provided, clears cache only for this ticker.
                   If None, clears all cached data.

        Example:
            >>> fetcher = YahooFinanceFetcher()
            >>> fetcher.clear_cache("AAPL")  # Clear only AAPL cache
            >>> fetcher.clear_cache()  # Clear all cache
        """
        if ticker:
            # Clear cache for specific ticker
            pattern = f"{ticker}_*.pkl"
            removed = 0
            for cache_file in self.cache_dir.glob(pattern):
                try:
                    cache_file.unlink()
                    removed += 1
                except Exception as e:
                    logger.warning(f"Failed to remove cache file {cache_file}: {e}")
            logger.info(f"Cleared {removed} cache file(s) for {ticker}")
        else:
            # Clear all cache
            removed = 0
            for cache_file in self.cache_dir.glob("*.pkl"):
                try:
                    cache_file.unlink()
                    removed += 1
                except Exception as e:
                    logger.warning(f"Failed to remove cache file {cache_file}: {e}")
            logger.info(f"Cleared {removed} cache file(s)")
