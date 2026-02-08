"""
Ancillary Services data fetching and analysis for ERCOT.

Fetches DAM AS clearing prices and procurement data via ERCOT Public API.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Dict, List, Tuple
from dataclasses import dataclass

from dotenv import load_dotenv

# Load .env file before importing ErcotAPI
env_path = Path(__file__).parent.parent / '.env'
load_dotenv(env_path)

from gridstatus.ercot_api.ercot_api import ErcotAPI

from logger import get_logger

logger = get_logger(__name__)

# AS product columns in the data
AS_PRODUCTS = {
    'ECRS': 'ERCOT Contingency Reserve Service',
    'RegUp': 'Regulation Up',
    'RegDown': 'Regulation Down',
    'RRS': 'Responsive Reserves',
    'NonSpin': 'Non-Spinning Reserves',
}

# ECRS started June 10, 2023
ECRS_START_DATE = pd.Timestamp('2023-06-10', tz='US/Central')


@dataclass
class ASPriceStats:
    """Statistics for an AS product."""
    product: str
    mean: float
    median: float
    std: float
    max: float
    p95: float
    p99: float
    count: int


class AncillaryServicesManager:
    """Manager for fetching and caching ancillary services data."""

    def __init__(self, cache_dir: str = 'data/processed/ancillary'):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        # Increase sleep time and retries to avoid rate limiting
        self.api = ErcotAPI(sleep_seconds=2.0, max_retries=5)

    def fetch_as_prices(
        self,
        start_date: str,
        end_date: str,
        use_cache: bool = True
    ) -> pd.DataFrame:
        """
        Fetch AS clearing prices for a date range.

        Args:
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            use_cache: Whether to use cached data

        Returns:
            DataFrame with hourly AS prices
        """
        cache_file = self.cache_dir / f'as_prices_{start_date}_{end_date}.parquet'

        if use_cache and cache_file.exists():
            logger.info(f"Loading cached AS prices from {cache_file}")
            return pd.read_parquet(cache_file)

        logger.info(f"Fetching AS prices from {start_date} to {end_date}")

        # Fetch in monthly chunks to avoid timeouts
        start = pd.Timestamp(start_date, tz='US/Central')
        end = pd.Timestamp(end_date, tz='US/Central')

        all_data = []
        current = start

        import time

        while current < end:
            chunk_end = min(current + pd.DateOffset(months=1), end)
            logger.info(f"  Fetching {current.date()} to {chunk_end.date()}...")

            try:
                df = self.api.get_as_prices(
                    date=current,
                    end=chunk_end,
                    verbose=False
                )
                if len(df) > 0:
                    all_data.append(df)
                    logger.info(f"    Got {len(df)} records")
            except Exception as e:
                logger.warning(f"    Error fetching {current.date()}: {e}")
                # On error, wait longer before next request
                logger.info("    Waiting 30 seconds before retry...")
                time.sleep(30)

            current = chunk_end
            # Add delay between chunks to avoid rate limiting
            time.sleep(3)

        if not all_data:
            raise ValueError("No AS price data retrieved")

        result = pd.concat(all_data, ignore_index=True)
        result = result.drop_duplicates(subset=['Interval Start'])
        result = result.sort_values('Interval Start').reset_index(drop=True)

        # Standardize column names
        result = self._standardize_columns(result)

        # Cache the result
        result.to_parquet(cache_file)
        logger.info(f"Cached {len(result)} records to {cache_file}")

        return result

    def _standardize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardize column names for easier analysis."""
        column_map = {
            'ERCOT Contingency Reserve Service': 'ECRS_Price',
            'Regulation Up': 'RegUp_Price',
            'Regulation Down': 'RegDown_Price',
            'Responsive Reserves': 'RRS_Price',
            'Non-Spinning Reserves': 'NonSpin_Price',
        }

        df = df.rename(columns=column_map)

        # Ensure datetime columns
        if 'Interval Start' in df.columns:
            df['Datetime'] = pd.to_datetime(df['Interval Start'])

        return df

    def fetch_as_plan(
        self,
        start_date: str,
        end_date: str,
        use_cache: bool = True
    ) -> pd.DataFrame:
        """
        Fetch AS procurement plan/requirements for a date range.

        Args:
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            use_cache: Whether to use cached data

        Returns:
            DataFrame with hourly AS requirements (MW)
        """
        cache_file = self.cache_dir / f'as_plan_{start_date}_{end_date}.parquet'

        if use_cache and cache_file.exists():
            logger.info(f"Loading cached AS plan from {cache_file}")
            return pd.read_parquet(cache_file)

        logger.info(f"Fetching AS plan from {start_date} to {end_date}")

        start = pd.Timestamp(start_date, tz='US/Central')
        end = pd.Timestamp(end_date, tz='US/Central')

        all_data = []
        current = start

        while current < end:
            chunk_end = min(current + pd.DateOffset(months=1), end)
            logger.info(f"  Fetching {current.date()} to {chunk_end.date()}...")

            try:
                df = self.api.get_as_plan(
                    date=current,
                    end=chunk_end,
                    verbose=False
                )
                if len(df) > 0:
                    all_data.append(df)
                    logger.info(f"    Got {len(df)} records")
            except Exception as e:
                logger.warning(f"    Error fetching {current.date()}: {e}")

            current = chunk_end

        if not all_data:
            logger.warning("No AS plan data retrieved")
            return pd.DataFrame()

        result = pd.concat(all_data, ignore_index=True)
        result = result.drop_duplicates(subset=['Interval Start'])
        result = result.sort_values('Interval Start').reset_index(drop=True)

        # Cache the result
        result.to_parquet(cache_file)
        logger.info(f"Cached {len(result)} records to {cache_file}")

        return result


def compute_price_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute summary statistics for each AS product.

    Args:
        df: DataFrame with AS prices

    Returns:
        DataFrame with statistics by product
    """
    price_cols = [c for c in df.columns if c.endswith('_Price')]

    stats = []
    for col in price_cols:
        product = col.replace('_Price', '')
        values = df[col].dropna()

        if len(values) == 0:
            continue

        stats.append({
            'Product': product,
            'Mean': values.mean(),
            'Median': values.median(),
            'Std': values.std(),
            'Max': values.max(),
            'Min': values.min(),
            'P95': values.quantile(0.95),
            'P99': values.quantile(0.99),
            'Count': len(values),
            'Zero_Pct': (values == 0).sum() / len(values) * 100,
        })

    return pd.DataFrame(stats)


def compute_price_by_hour(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute average AS prices by hour of day.

    Args:
        df: DataFrame with AS prices and Datetime column

    Returns:
        DataFrame with average prices by hour
    """
    df = df.copy()
    df['Hour'] = df['Datetime'].dt.hour

    price_cols = [c for c in df.columns if c.endswith('_Price')]

    hourly = df.groupby('Hour')[price_cols].agg(['mean', 'std', 'count'])

    # Flatten column names
    hourly.columns = ['_'.join(col).strip() for col in hourly.columns.values]

    return hourly.reset_index()


def compute_monthly_trends(df: pd.DataFrame, plan_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """
    Compute monthly average prices and volumes.

    Args:
        df: DataFrame with AS prices
        plan_df: Optional DataFrame with AS procurement volumes

    Returns:
        DataFrame with monthly trends
    """
    df = df.copy()
    df['YearMonth'] = df['Datetime'].dt.to_period('M')

    price_cols = [c for c in df.columns if c.endswith('_Price')]

    monthly = df.groupby('YearMonth')[price_cols].mean()
    monthly = monthly.reset_index()
    monthly['YearMonth'] = monthly['YearMonth'].astype(str)

    # Add volume data if available
    if plan_df is not None and len(plan_df) > 0:
        plan_df = plan_df.copy()
        if 'Interval Start' in plan_df.columns:
            plan_df['YearMonth'] = pd.to_datetime(plan_df['Interval Start']).dt.to_period('M')

        # Get volume columns (MW requirements)
        vol_cols = [c for c in plan_df.columns if c not in ['Interval Start', 'Interval End', 'Time', 'YearMonth']]

        if vol_cols:
            monthly_vol = plan_df.groupby('YearMonth')[vol_cols].mean()
            monthly_vol = monthly_vol.reset_index()
            monthly_vol['YearMonth'] = monthly_vol['YearMonth'].astype(str)

            # Rename volume columns
            monthly_vol.columns = [f'{c}_MW' if c != 'YearMonth' else c for c in monthly_vol.columns]

            monthly = monthly.merge(monthly_vol, on='YearMonth', how='left')

    return monthly


def compute_correlation_with_energy(
    as_df: pd.DataFrame,
    energy_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Compute correlation between AS prices and energy prices.

    Args:
        as_df: DataFrame with AS prices
        energy_df: DataFrame with energy prices (SPP data)

    Returns:
        DataFrame with correlation matrix
    """
    # Align timestamps
    as_df = as_df.copy()
    energy_df = energy_df.copy()

    # Ensure datetime index
    as_df['Datetime'] = pd.to_datetime(as_df['Datetime'])
    as_df = as_df.set_index('Datetime')

    # Get energy price column
    if 'SPP' in energy_df.columns:
        energy_col = 'SPP'
    elif 'LMP' in energy_df.columns:
        energy_col = 'LMP'
    else:
        # Try to find price column
        price_cols = [c for c in energy_df.columns if 'price' in c.lower() or 'spp' in c.lower()]
        if price_cols:
            energy_col = price_cols[0]
        else:
            logger.warning("Could not find energy price column")
            return pd.DataFrame()

    # Resample energy to hourly if needed
    if 'Interval Start' in energy_df.columns:
        energy_df['Datetime'] = pd.to_datetime(energy_df['Interval Start'])
        energy_df = energy_df.set_index('Datetime')

    # Use hub average for energy price
    if 'Location' in energy_df.columns:
        energy_df = energy_df[energy_df['Location'] == 'HB_BUSAVG']

    energy_hourly = energy_df[energy_col].resample('H').mean()

    # Get AS price columns
    price_cols = [c for c in as_df.columns if c.endswith('_Price')]

    # Merge on datetime
    merged = as_df[price_cols].join(energy_hourly, how='inner')
    merged = merged.rename(columns={energy_col: 'Energy_Price'})

    # Compute correlation matrix
    corr = merged.corr()

    return corr


def compute_bess_revenue_potential(
    df: pd.DataFrame,
    durations: List[int] = [1, 4]
) -> pd.DataFrame:
    """
    Estimate revenue potential for BESS in each AS market.

    Args:
        df: DataFrame with AS prices
        durations: BESS durations in hours to analyze

    Returns:
        DataFrame with revenue estimates by product and duration
    """
    results = []

    price_cols = [c for c in df.columns if c.endswith('_Price')]

    for col in price_cols:
        product = col.replace('_Price', '')
        prices = df[col].dropna()

        if len(prices) == 0:
            continue

        for duration in durations:
            # State of charge considerations by product
            # ECRS: Must maintain 60% SOC for 15-minute response
            # RegUp: Continuous regulation, ~50% SOC needed
            # RegDown: Continuous regulation, ~50% SOC needed
            # RRS: 10-minute response, can be at any SOC
            # NonSpin: 30-minute response, can be offline

            if product == 'ECRS':
                # ECRS requires sustained output, limited by duration
                effective_capacity = 0.6 if duration >= 1 else 0.3
                soc_note = "60% SOC required for 15-min sustained response"
            elif product in ['RegUp', 'RegDown']:
                # Regulation requires ~50% SOC to regulate both directions
                effective_capacity = 0.5
                soc_note = "50% SOC typical for bidirectional regulation"
            elif product == 'RRS':
                # RRS needs 10-min response capability
                effective_capacity = 0.8 if duration >= 1 else 0.5
                soc_note = "Can operate at various SOC levels"
            else:  # NonSpin
                # Non-spin has 30-minute response, very flexible
                effective_capacity = 0.9
                soc_note = "30-min response allows flexible operation"

            # Calculate potential revenue
            avg_price = prices.mean()
            hours_per_year = 8760

            # Revenue = Price * Capacity * Hours * Availability
            # Assume 95% availability
            availability = 0.95

            annual_revenue_per_mw = avg_price * effective_capacity * hours_per_year * availability

            results.append({
                'Product': product,
                'Duration_Hours': duration,
                'Avg_Price_$/MW': avg_price,
                'Effective_Capacity_Pct': effective_capacity * 100,
                'Annual_Revenue_$/MW': annual_revenue_per_mw,
                'Daily_Revenue_$/MW': annual_revenue_per_mw / 365,
                'Hourly_Revenue_$/MW': avg_price * effective_capacity,
                'SOC_Consideration': soc_note,
            })

    return pd.DataFrame(results)


def identify_locational_variations(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    Identify any locational price variations in AS markets.

    Note: Most AS products are system-wide, but RRS has had Houston-specific
    pricing in some periods.

    Args:
        df: DataFrame with AS prices

    Returns:
        Dict with any locational variation analysis
    """
    results = {}

    # Check for location column
    if 'Location' in df.columns:
        locations = df['Location'].unique()
        if len(locations) > 1:
            logger.info(f"Found {len(locations)} locations in AS data")

            price_cols = [c for c in df.columns if c.endswith('_Price')]

            location_stats = df.groupby('Location')[price_cols].agg(['mean', 'std', 'count'])
            results['location_stats'] = location_stats
    else:
        results['note'] = "AS prices are system-wide (no locational variation in this dataset)"

    return results
