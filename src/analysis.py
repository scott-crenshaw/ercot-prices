"""
Price analysis module for ERCOT data.

Computes metrics for BESS opportunity assessment:
- Hourly price summaries
- Daily spreads (peak vs off-peak)
- Price spike frequency and magnitude
- Seasonal volatility patterns
"""

import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

import pandas as pd
import numpy as np
import pytz

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import ANALYSIS_CONFIG
from logger import get_logger

logger = get_logger(__name__)

CT = pytz.timezone('US/Central')

# ERCOT peak hours (typically 6 AM - 10 PM for pricing purposes)
PEAK_HOURS = list(range(6, 22))  # 6 AM to 9 PM
OFF_PEAK_HOURS = [h for h in range(24) if h not in PEAK_HOURS]


@dataclass
class PriceSpikeThresholds:
    """Thresholds for categorizing price spikes."""
    moderate: float = 100.0      # > $100/MWh
    high: float = 500.0          # > $500/MWh
    very_high: float = 1000.0    # > $1,000/MWh
    extreme: float = 5000.0      # > $5,000/MWh


SPIKE_THRESHOLDS = PriceSpikeThresholds()


def compute_hourly_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute hourly price summary by location.

    Groups 15-minute data into hourly averages.

    Args:
        df: DataFrame with Time, Location, SPP columns

    Returns:
        DataFrame with hourly average prices by location
    """
    logger.info("Computing hourly summary from %d records", len(df))

    df = df.copy()

    # Extract date/hour components
    df['Date'] = df['Time'].dt.date
    df['Hour'] = df['Time'].dt.hour
    df['Year'] = df['Time'].dt.year
    df['Month'] = df['Time'].dt.month

    # Group by date, hour, and location
    hourly = df.groupby(['Date', 'Hour', 'Location']).agg({
        'SPP': ['mean', 'min', 'max', 'std'],
        'Year': 'first',
        'Month': 'first'
    }).reset_index()

    # Flatten column names
    hourly.columns = ['Date', 'Hour', 'Location', 'SPP_Mean', 'SPP_Min', 'SPP_Max', 'SPP_Std', 'Year', 'Month']

    logger.info("Created hourly summary with %d records", len(hourly))
    return hourly


def compute_daily_spreads(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute daily price spreads (peak vs off-peak).

    Peak hours: 6 AM - 10 PM
    Off-peak hours: 10 PM - 6 AM

    Args:
        df: DataFrame with Time, Location, SPP columns

    Returns:
        DataFrame with daily spread metrics by location
    """
    logger.info("Computing daily spreads from %d records", len(df))

    df = df.copy()
    df['Date'] = df['Time'].dt.date
    df['Hour'] = df['Time'].dt.hour
    df['IsPeak'] = df['Hour'].isin(PEAK_HOURS)

    # Compute peak and off-peak averages per day and location
    daily_stats = []

    for (date_val, location), group in df.groupby(['Date', 'Location']):
        peak_prices = group[group['IsPeak']]['SPP']
        offpeak_prices = group[~group['IsPeak']]['SPP']

        stats = {
            'Date': date_val,
            'Location': location,
            'Peak_Mean': peak_prices.mean() if len(peak_prices) > 0 else np.nan,
            'Peak_Max': peak_prices.max() if len(peak_prices) > 0 else np.nan,
            'Peak_Min': peak_prices.min() if len(peak_prices) > 0 else np.nan,
            'OffPeak_Mean': offpeak_prices.mean() if len(offpeak_prices) > 0 else np.nan,
            'OffPeak_Max': offpeak_prices.max() if len(offpeak_prices) > 0 else np.nan,
            'OffPeak_Min': offpeak_prices.min() if len(offpeak_prices) > 0 else np.nan,
            'Daily_Max': group['SPP'].max(),
            'Daily_Min': group['SPP'].min(),
            'Daily_Mean': group['SPP'].mean(),
            'Daily_Std': group['SPP'].std(),
        }

        # Compute spreads
        stats['Peak_OffPeak_Spread'] = stats['Peak_Mean'] - stats['OffPeak_Mean']
        stats['Daily_Spread'] = stats['Daily_Max'] - stats['Daily_Min']
        stats['Arbitrage_Potential'] = stats['Peak_Max'] - stats['OffPeak_Min']

        daily_stats.append(stats)

    result = pd.DataFrame(daily_stats)
    result['Date'] = pd.to_datetime(result['Date'])
    result['Year'] = result['Date'].dt.year
    result['Month'] = result['Date'].dt.month
    result['DayOfWeek'] = result['Date'].dt.dayofweek
    result['IsWeekend'] = result['DayOfWeek'] >= 5

    logger.info("Computed daily spreads: %d records", len(result))
    return result


def compute_spike_analysis(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    Analyze price spikes by frequency and magnitude.

    Categorizes spikes into:
    - Moderate: > $100/MWh
    - High: > $500/MWh
    - Very High: > $1,000/MWh
    - Extreme: > $5,000/MWh

    Args:
        df: DataFrame with Time, Location, SPP columns

    Returns:
        Dictionary with spike analysis DataFrames:
        - 'spikes': All individual spike events
        - 'summary_by_location': Spike counts by location
        - 'summary_by_month': Spike counts by month
        - 'summary_by_hour': Spike counts by hour
    """
    logger.info("Analyzing price spikes in %d records", len(df))

    df = df.copy()
    df['Date'] = df['Time'].dt.date
    df['Hour'] = df['Time'].dt.hour
    df['Month'] = df['Time'].dt.month
    df['Year'] = df['Time'].dt.year
    df['YearMonth'] = df['Time'].dt.to_period('M')

    # Categorize spikes
    df['Spike_Moderate'] = df['SPP'] > SPIKE_THRESHOLDS.moderate
    df['Spike_High'] = df['SPP'] > SPIKE_THRESHOLDS.high
    df['Spike_VeryHigh'] = df['SPP'] > SPIKE_THRESHOLDS.very_high
    df['Spike_Extreme'] = df['SPP'] > SPIKE_THRESHOLDS.extreme

    # Get all spike events
    spikes = df[df['Spike_Moderate']].copy()
    spikes['Spike_Category'] = 'Moderate'
    spikes.loc[spikes['SPP'] > SPIKE_THRESHOLDS.high, 'Spike_Category'] = 'High'
    spikes.loc[spikes['SPP'] > SPIKE_THRESHOLDS.very_high, 'Spike_Category'] = 'Very High'
    spikes.loc[spikes['SPP'] > SPIKE_THRESHOLDS.extreme, 'Spike_Category'] = 'Extreme'

    # Summary by location
    summary_by_location = df.groupby('Location').agg({
        'Spike_Moderate': 'sum',
        'Spike_High': 'sum',
        'Spike_VeryHigh': 'sum',
        'Spike_Extreme': 'sum',
        'SPP': ['max', 'mean', 'std', 'count']
    }).reset_index()
    summary_by_location.columns = [
        'Location',
        'Count_Over_100', 'Count_Over_500', 'Count_Over_1000', 'Count_Over_5000',
        'Max_Price', 'Mean_Price', 'Std_Price', 'Total_Intervals'
    ]
    summary_by_location['Pct_Over_100'] = summary_by_location['Count_Over_100'] / summary_by_location['Total_Intervals'] * 100
    summary_by_location['Pct_Over_1000'] = summary_by_location['Count_Over_1000'] / summary_by_location['Total_Intervals'] * 100

    # Summary by month
    summary_by_month = df.groupby(['Year', 'Month']).agg({
        'Spike_Moderate': 'sum',
        'Spike_High': 'sum',
        'Spike_VeryHigh': 'sum',
        'Spike_Extreme': 'sum',
        'SPP': ['max', 'mean']
    }).reset_index()
    summary_by_month.columns = [
        'Year', 'Month',
        'Count_Over_100', 'Count_Over_500', 'Count_Over_1000', 'Count_Over_5000',
        'Max_Price', 'Mean_Price'
    ]

    # Summary by hour
    summary_by_hour = df.groupby('Hour').agg({
        'Spike_Moderate': 'sum',
        'Spike_High': 'sum',
        'Spike_VeryHigh': 'sum',
        'Spike_Extreme': 'sum',
        'SPP': ['max', 'mean', 'count']
    }).reset_index()
    summary_by_hour.columns = [
        'Hour',
        'Count_Over_100', 'Count_Over_500', 'Count_Over_1000', 'Count_Over_5000',
        'Max_Price', 'Mean_Price', 'Total_Intervals'
    ]

    logger.info("Found %d total spike intervals (>$100)", len(spikes))
    logger.info("  >$1,000: %d intervals", df['Spike_VeryHigh'].sum())
    logger.info("  >$5,000: %d intervals", df['Spike_Extreme'].sum())

    return {
        'spikes': spikes,
        'summary_by_location': summary_by_location,
        'summary_by_month': summary_by_month,
        'summary_by_hour': summary_by_hour
    }


def compute_seasonal_volatility(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute seasonal volatility patterns.

    Analyzes price volatility by:
    - Month
    - Season (Winter, Spring, Summer, Fall)
    - Day of week

    Args:
        df: DataFrame with Time, Location, SPP columns

    Returns:
        DataFrame with seasonal volatility metrics
    """
    logger.info("Computing seasonal volatility from %d records", len(df))

    df = df.copy()
    df['Date'] = df['Time'].dt.date
    df['Month'] = df['Time'].dt.month
    df['Year'] = df['Time'].dt.year
    df['DayOfWeek'] = df['Time'].dt.dayofweek

    # Define seasons
    def get_season(month):
        if month in [12, 1, 2]:
            return 'Winter'
        elif month in [3, 4, 5]:
            return 'Spring'
        elif month in [6, 7, 8]:
            return 'Summer'
        else:
            return 'Fall'

    df['Season'] = df['Month'].apply(get_season)

    # Compute daily volatility first
    daily = df.groupby(['Date', 'Location']).agg({
        'SPP': ['mean', 'std', 'min', 'max'],
        'Month': 'first',
        'Year': 'first',
        'Season': 'first',
        'DayOfWeek': 'first'
    }).reset_index()
    daily.columns = ['Date', 'Location', 'Daily_Mean', 'Daily_Std', 'Daily_Min', 'Daily_Max',
                     'Month', 'Year', 'Season', 'DayOfWeek']
    daily['Daily_Spread'] = daily['Daily_Max'] - daily['Daily_Min']
    daily['Daily_CV'] = daily['Daily_Std'] / daily['Daily_Mean'].abs()  # Coefficient of variation

    # Aggregate by season and location
    seasonal = daily.groupby(['Season', 'Location']).agg({
        'Daily_Mean': 'mean',
        'Daily_Std': 'mean',
        'Daily_Spread': ['mean', 'std', 'max'],
        'Daily_CV': 'mean',
        'Daily_Max': 'max',
        'Daily_Min': 'min'
    }).reset_index()
    seasonal.columns = [
        'Season', 'Location',
        'Avg_Daily_Price', 'Avg_Daily_Volatility',
        'Avg_Daily_Spread', 'Spread_Std', 'Max_Daily_Spread',
        'Avg_CV', 'Max_Price', 'Min_Price'
    ]

    # Add season order for sorting
    season_order = {'Winter': 1, 'Spring': 2, 'Summer': 3, 'Fall': 4}
    seasonal['Season_Order'] = seasonal['Season'].map(season_order)
    seasonal = seasonal.sort_values(['Location', 'Season_Order'])

    # Monthly summary
    monthly = daily.groupby(['Year', 'Month', 'Location']).agg({
        'Daily_Mean': 'mean',
        'Daily_Std': 'mean',
        'Daily_Spread': ['mean', 'max'],
        'Daily_CV': 'mean'
    }).reset_index()
    monthly.columns = [
        'Year', 'Month', 'Location',
        'Avg_Price', 'Avg_Volatility', 'Avg_Spread', 'Max_Spread', 'Avg_CV'
    ]

    logger.info("Computed seasonal volatility: %d seasonal records, %d monthly records",
               len(seasonal), len(monthly))

    return {
        'seasonal': seasonal,
        'monthly': monthly,
        'daily': daily
    }


def compute_arbitrage_opportunities(daily_spreads: pd.DataFrame) -> pd.DataFrame:
    """
    Identify best arbitrage opportunities from daily spread data.

    Args:
        daily_spreads: DataFrame from compute_daily_spreads()

    Returns:
        DataFrame with arbitrage opportunity rankings
    """
    logger.info("Computing arbitrage opportunities")

    # Filter to load zones only
    lz = daily_spreads[daily_spreads['Location'].str.startswith('LZ_')].copy()

    # Compute metrics by location
    arb = lz.groupby('Location').agg({
        'Daily_Spread': ['mean', 'std', 'median', 'max'],
        'Arbitrage_Potential': ['mean', 'max'],
        'Peak_OffPeak_Spread': ['mean', 'std'],
        'Daily_Mean': 'mean',
        'Date': 'count'
    }).reset_index()

    arb.columns = [
        'Location',
        'Avg_Daily_Spread', 'Spread_Std', 'Median_Spread', 'Max_Spread',
        'Avg_Arbitrage', 'Max_Arbitrage',
        'Avg_PeakOffPeak', 'PeakOffPeak_Std',
        'Avg_Price', 'Days_Count'
    ]

    # Score locations (higher = better for BESS)
    arb['Spread_Score'] = (arb['Avg_Daily_Spread'] - arb['Avg_Daily_Spread'].min()) / \
                          (arb['Avg_Daily_Spread'].max() - arb['Avg_Daily_Spread'].min())
    arb['Consistency_Score'] = 1 - (arb['Spread_Std'] / arb['Avg_Daily_Spread'])
    arb['Opportunity_Score'] = (arb['Spread_Score'] * 0.6 + arb['Consistency_Score'] * 0.4) * 100

    arb = arb.sort_values('Opportunity_Score', ascending=False)

    logger.info("Ranked %d locations by arbitrage opportunity", len(arb))
    return arb


if __name__ == "__main__":
    # Test with sample data
    import numpy as np

    # Create sample data
    dates = pd.date_range('2024-01-01', '2024-01-07', freq='15min', tz=CT)
    locations = ['LZ_HOUSTON', 'LZ_NORTH', 'LZ_SOUTH', 'LZ_WEST']

    data = []
    for loc in locations:
        for dt in dates:
            # Simulate prices with peak/off-peak patterns
            base = 30 + np.random.normal(0, 10)
            if dt.hour in PEAK_HOURS:
                base += 20
            # Add some spikes
            if np.random.random() < 0.01:
                base += np.random.exponential(500)
            data.append({'Time': dt, 'Location': loc, 'SPP': max(0, base)})

    df = pd.DataFrame(data)

    print("Testing analysis functions...")
    hourly = compute_hourly_summary(df)
    print(f"Hourly summary: {len(hourly)} records")

    spreads = compute_daily_spreads(df)
    print(f"Daily spreads: {len(spreads)} records")

    spikes = compute_spike_analysis(df)
    print(f"Spike analysis: {len(spikes['spikes'])} spike intervals")

    volatility = compute_seasonal_volatility(df)
    print(f"Volatility: {len(volatility['daily'])} daily records")
