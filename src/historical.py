"""
Historical data fetching and caching for ERCOT price analysis.

Downloads and caches multi-year historical SPP data for analysis.
"""

import sys
from pathlib import Path
from datetime import datetime, date
from typing import Optional, List

import pandas as pd
import pytz

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import RAW_DATA_DIR, PROCESSED_DATA_DIR
from logger import get_logger
from src.fetcher import ERCOTFetcher, ERCOTFetchError

logger = get_logger(__name__)

CT = pytz.timezone('US/Central')


class HistoricalDataManager:
    """
    Manages historical ERCOT price data with local caching.

    Fetches data from ERCOT and stores locally as Parquet files
    to avoid re-downloading.
    """

    def __init__(self):
        self.fetcher = ERCOTFetcher()
        self.cache_dir = PROCESSED_DATA_DIR / "historical"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        logger.info("HistoricalDataManager initialized, cache_dir=%s", self.cache_dir)

    def _get_cache_path(self, year: int) -> Path:
        """Get the cache file path for a given year."""
        return self.cache_dir / f"spp_{year}.parquet"

    def _is_cached(self, year: int) -> bool:
        """Check if data for a year is already cached."""
        return self._get_cache_path(year).exists()

    def fetch_year(self, year: int, force_refresh: bool = False) -> pd.DataFrame:
        """
        Fetch SPP data for a single year.

        Uses cached data if available, otherwise downloads from ERCOT.

        Args:
            year: Year to fetch (2011 onwards)
            force_refresh: If True, re-download even if cached

        Returns:
            DataFrame with SPP data for the year
        """
        cache_path = self._get_cache_path(year)

        # Check cache first
        if not force_refresh and cache_path.exists():
            logger.info("Loading cached data for %d", year)
            return pd.read_parquet(cache_path)

        # Fetch from ERCOT
        logger.info("Fetching data for %d from ERCOT (this may take a moment)...", year)

        try:
            data = self.fetcher.ercot.get_rtm_spp(year=year, verbose=False)

            # Ensure Time column is timezone-aware
            if data['Time'].dt.tz is None:
                data['Time'] = data['Time'].dt.tz_localize(CT)

            # Save to cache
            data.to_parquet(cache_path, index=False)
            logger.info("Cached %d records for %d", len(data), year)

            return data

        except Exception as e:
            logger.error("Failed to fetch data for %d: %s", year, e)
            raise ERCOTFetchError(f"Failed to fetch {year} data: {e}") from e

    def fetch_years(
        self,
        start_year: int,
        end_year: int,
        force_refresh: bool = False
    ) -> pd.DataFrame:
        """
        Fetch SPP data for multiple years.

        Args:
            start_year: First year to fetch
            end_year: Last year to fetch (inclusive)
            force_refresh: If True, re-download all years

        Returns:
            Combined DataFrame with all years' data
        """
        all_data = []

        for year in range(start_year, end_year + 1):
            try:
                data = self.fetch_year(year, force_refresh)
                all_data.append(data)
                logger.info("Loaded %d: %d records", year, len(data))
            except Exception as e:
                logger.warning("Could not load %d: %s", year, e)

        if not all_data:
            raise ERCOTFetchError("No data could be loaded for any year")

        combined = pd.concat(all_data, ignore_index=True)
        combined = combined.sort_values('Time').reset_index(drop=True)

        logger.info("Combined dataset: %d records from %s to %s",
                   len(combined),
                   combined['Time'].min(),
                   combined['Time'].max())

        return combined

    def get_load_zones_only(self, df: pd.DataFrame) -> pd.DataFrame:
        """Filter to only load zone data (LZ_*)."""
        return df[df['Location'].str.startswith('LZ_')].copy()

    def get_hubs_only(self, df: pd.DataFrame) -> pd.DataFrame:
        """Filter to only trading hub data (HB_*)."""
        return df[df['Location'].str.startswith('HB_')].copy()


def get_historical_manager() -> HistoricalDataManager:
    """Get a configured HistoricalDataManager instance."""
    return HistoricalDataManager()


if __name__ == "__main__":
    # Test fetching
    manager = get_historical_manager()

    print("Fetching 2024 data...")
    data = manager.fetch_year(2024)
    print(f"Got {len(data)} records")
    print(f"Locations: {data['Location'].unique().tolist()}")
