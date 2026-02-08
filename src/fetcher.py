"""
ERCOT data fetcher with retry logic and caching.

Wraps the gridstatus library with error handling and logging.
"""

import time
from datetime import datetime, date, timedelta
from typing import Optional

import pandas as pd
import pytz
import gridstatus
from gridstatus.base import NoDataFoundException

# Add parent to path for imports
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import API_CONFIG, FETCH_CONFIG
from logger import get_logger, log_function_call

logger = get_logger(__name__)

# ERCOT timezone
CT = pytz.timezone('US/Central')


class ERCOTFetchError(Exception):
    """Custom exception for ERCOT data fetching errors."""
    pass


class ERCOTFetcher:
    """
    Fetches data from ERCOT via gridstatus library.

    Handles retries, rate limiting, and error logging.
    """

    def __init__(self):
        self.ercot = gridstatus.Ercot()
        self._last_request_time: Optional[float] = None
        logger.info("ERCOTFetcher initialized")

    def _rate_limit(self) -> None:
        """Enforce rate limiting between requests."""
        if self._last_request_time is not None:
            min_interval = 60.0 / API_CONFIG.requests_per_minute
            elapsed = time.time() - self._last_request_time
            if elapsed < min_interval:
                sleep_time = min_interval - elapsed
                logger.debug("Rate limiting: sleeping %.2f seconds", sleep_time)
                time.sleep(sleep_time)
        self._last_request_time = time.time()

    def _retry_with_backoff(self, func, *args, **kwargs):
        """
        Execute a function with exponential backoff retry.

        Retries on transient errors, fails fast on bad requests.
        """
        last_exception = None

        for attempt in range(API_CONFIG.max_retries):
            try:
                self._rate_limit()
                return func(*args, **kwargs)
            except NoDataFoundException:
                # No data available - don't retry
                raise
            except Exception as e:
                last_exception = e
                error_str = str(e).lower()

                # Don't retry on client errors (4xx equivalent)
                if 'invalid' in error_str or 'bad request' in error_str:
                    logger.error("Bad request, not retrying: %s", e)
                    raise ERCOTFetchError(f"Bad request: {e}") from e

                # Calculate backoff delay
                delay = min(
                    API_CONFIG.base_delay_seconds * (API_CONFIG.exponential_base ** attempt),
                    API_CONFIG.max_delay_seconds
                )

                logger.warning(
                    "Request failed (attempt %d/%d), retrying in %.1fs: %s",
                    attempt + 1, API_CONFIG.max_retries, delay, e
                )
                time.sleep(delay)

        logger.error("All retry attempts exhausted")
        raise ERCOTFetchError(f"Failed after {API_CONFIG.max_retries} attempts: {last_exception}")

    def get_grid_status(self) -> dict:
        """
        Get current grid status including alerts and reserves.

        Returns:
            Dictionary with status info:
            - status: Current grid condition (normal, weather, emergency, etc.)
            - reserves_mw: Operating reserves in MW
            - notes: Any active alerts or watches
            - timestamp: When this data was fetched
        """
        logger.info("Fetching grid status")

        try:
            status = self._retry_with_backoff(self.ercot.get_status, 'latest')

            result = {
                'status': status.status,
                'reserves_mw': status.reserves,
                'notes': status.notes if status.notes else [],
                'timestamp': status.time,
                'status_url': 'https://www.ercot.com/gridmktinfo/dashboards/gridconditions',
            }

            logger.info("Grid status: %s, Reserves: %s MW",
                       result['status'], result['reserves_mw'])
            return result

        except Exception as e:
            logger.error("Failed to fetch grid status: %s", e)
            raise

    def get_real_time_conditions(self) -> pd.DataFrame:
        """
        Get real-time system conditions.

        Returns:
            DataFrame with current frequency, demand, capacity, etc.
        """
        logger.info("Fetching real-time system conditions")

        try:
            conditions = self._retry_with_backoff(
                self.ercot.get_real_time_system_conditions
            )
            logger.info("Got %d condition records", len(conditions))
            return conditions

        except Exception as e:
            logger.error("Failed to fetch system conditions: %s", e)
            raise

    def get_fuel_mix(self, date_val: Optional[date] = None) -> pd.DataFrame:
        """
        Get generation fuel mix.

        Args:
            date_val: Date to fetch, or None for latest

        Returns:
            DataFrame with generation by fuel type
        """
        logger.info("Fetching fuel mix for %s", date_val or 'latest')

        try:
            if date_val:
                fuel = self._retry_with_backoff(self.ercot.get_fuel_mix, date=date_val)
            else:
                fuel = self._retry_with_backoff(self.ercot.get_fuel_mix, 'latest')

            logger.info("Got %d fuel mix records", len(fuel))
            return fuel

        except Exception as e:
            logger.error("Failed to fetch fuel mix: %s", e)
            raise

    def get_spp_prices(
        self,
        date_val: Optional[date] = None,
        market: str = 'REAL_TIME_15_MIN'
    ) -> pd.DataFrame:
        """
        Get Settlement Point Prices.

        Args:
            date_val: Date to fetch, defaults to today
            market: Market type ('REAL_TIME_15_MIN', 'REAL_TIME_5_MIN', 'DAY_AHEAD_HOURLY')

        Returns:
            DataFrame with SPP by location and time
        """
        if date_val is None:
            date_val = datetime.now(CT).date()

        logger.info("Fetching SPP prices for %s, market=%s", date_val, market)

        try:
            spp = self._retry_with_backoff(
                self.ercot.get_spp,
                date=date_val,
                market=market,
                verbose=False
            )

            logger.info("Got %d SPP records", len(spp))
            return spp

        except NoDataFoundException:
            logger.warning("No SPP data found for %s", date_val)
            return pd.DataFrame()
        except Exception as e:
            logger.error("Failed to fetch SPP prices: %s", e)
            raise

    def get_load(self, date_val: Optional[date] = None) -> pd.DataFrame:
        """
        Get system load data.

        Args:
            date_val: Date to fetch, defaults to today

        Returns:
            DataFrame with load by time
        """
        if date_val is None:
            date_val = datetime.now(CT).date()

        logger.info("Fetching load for %s", date_val)

        try:
            load = self._retry_with_backoff(self.ercot.get_load, date=date_val)
            logger.info("Got %d load records", len(load))
            return load

        except NoDataFoundException:
            logger.warning("No load data found for %s", date_val)
            return pd.DataFrame()
        except Exception as e:
            logger.error("Failed to fetch load: %s", e)
            raise

    def get_load_by_weather_zone(self, date_val: Optional[date] = None) -> pd.DataFrame:
        """
        Get load broken down by weather zone.

        Args:
            date_val: Date to fetch, defaults to today

        Returns:
            DataFrame with load by weather zone and time
        """
        if date_val is None:
            date_val = datetime.now(CT).date()

        logger.info("Fetching load by weather zone for %s", date_val)

        try:
            load = self._retry_with_backoff(
                self.ercot.get_load_by_weather_zone,
                date=date_val
            )
            logger.info("Got %d weather zone load records", len(load))
            return load

        except NoDataFoundException:
            logger.warning("No weather zone load data found for %s", date_val)
            return pd.DataFrame()
        except Exception as e:
            logger.error("Failed to fetch weather zone load: %s", e)
            raise

    def get_reserves_and_adders(self) -> pd.DataFrame:
        """
        Get real-time reserves and price adders.

        Returns:
            DataFrame with reserve levels and ORDC adders
        """
        logger.info("Fetching real-time reserves and adders")

        try:
            reserves = self._retry_with_backoff(
                self.ercot.get_real_time_adders_and_reserves
            )
            logger.info("Got %d reserve records", len(reserves))
            return reserves

        except Exception as e:
            logger.error("Failed to fetch reserves: %s", e)
            raise


# Convenience function for quick access
def get_fetcher() -> ERCOTFetcher:
    """Get a configured ERCOTFetcher instance."""
    return ERCOTFetcher()


if __name__ == "__main__":
    # Quick test
    fetcher = get_fetcher()

    print("\n=== Grid Status ===")
    status = fetcher.get_grid_status()
    print(f"Status: {status['status']}")
    print(f"Reserves: {status['reserves_mw']} MW")
    for note in status['notes']:
        print(f"Note: {note}")

    print("\n=== Real-Time Conditions ===")
    conditions = fetcher.get_real_time_conditions()
    print(conditions.iloc[0].to_string())
