"""
Congestion analysis module for ERCOT price data.

Analyzes transmission congestion from SPP/LMP data:
- For zone-level analysis (3-year historical): Uses SPP data to compute inter-zonal congestion
- For nodal analysis (recent data): Uses LMP data for detailed node congestion

Key analyses:
a) Congestion components by location (zonal or nodal)
b) Transmission constraint frequency and duration
c) Implied shadow prices on binding constraints
d) Persistently congested locations identification
"""

import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd
import numpy as np
import pytz

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import PROCESSED_DATA_DIR
from logger import get_logger

logger = get_logger(__name__)

CT = pytz.timezone('US/Central')


@dataclass
class CongestionThresholds:
    """Thresholds for categorizing congestion severity."""
    mild: float = 10.0        # > $10/MWh deviation
    moderate: float = 25.0    # > $25/MWh deviation
    severe: float = 50.0      # > $50/MWh deviation
    extreme: float = 100.0    # > $100/MWh deviation


CONGESTION_THRESHOLDS = CongestionThresholds()


def compute_zonal_congestion(
    spp_df: pd.DataFrame,
    reference_location: str = 'HB_BUSAVG'
) -> pd.DataFrame:
    """
    Compute congestion for each zone relative to a reference (typically bus average hub).

    Congestion = Zone SPP - Reference SPP

    Args:
        spp_df: DataFrame with SPP data (Time, Location, Location Type, SPP columns)
        reference_location: Reference location for congestion calculation

    Returns:
        DataFrame with congestion components for each zone/hub
    """
    logger.info("Computing zonal congestion using %s as reference", reference_location)

    df = spp_df.copy()

    # Identify time column
    time_col = 'Time' if 'Time' in df.columns else 'Interval Start'

    # Get reference prices
    ref_prices = df[df['Location'] == reference_location][[time_col, 'SPP']].copy()
    ref_prices = ref_prices.rename(columns={'SPP': 'Reference_SPP'})

    # Filter to zones and hubs (excluding the reference)
    locations = df[df['Location'] != reference_location].copy()

    # Merge reference prices
    locations = locations.merge(ref_prices, on=time_col, how='left')

    # Compute congestion
    locations['Congestion_Component'] = locations['SPP'] - locations['Reference_SPP']

    # Categorize severity
    locations['Congestion_Severity'] = 'None'
    locations.loc[locations['Congestion_Component'].abs() > CONGESTION_THRESHOLDS.mild, 'Congestion_Severity'] = 'Mild'
    locations.loc[locations['Congestion_Component'].abs() > CONGESTION_THRESHOLDS.moderate, 'Congestion_Severity'] = 'Moderate'
    locations.loc[locations['Congestion_Component'].abs() > CONGESTION_THRESHOLDS.severe, 'Congestion_Severity'] = 'Severe'
    locations.loc[locations['Congestion_Component'].abs() > CONGESTION_THRESHOLDS.extreme, 'Congestion_Severity'] = 'Extreme'

    # Direction
    locations['Congestion_Direction'] = 'Neutral'
    locations.loc[locations['Congestion_Component'] > CONGESTION_THRESHOLDS.mild, 'Congestion_Direction'] = 'Import_Constrained'
    locations.loc[locations['Congestion_Component'] < -CONGESTION_THRESHOLDS.mild, 'Congestion_Direction'] = 'Export_Constrained'

    logger.info("Computed congestion for %d location-interval records", len(locations))
    return locations


def compute_bilateral_congestion(spp_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute bilateral congestion between all zone pairs.

    This identifies which transmission paths are congested.

    Args:
        spp_df: DataFrame with SPP data

    Returns:
        DataFrame with congestion for each zone pair at each interval
    """
    logger.info("Computing bilateral congestion between zones")

    df = spp_df.copy()
    time_col = 'Time' if 'Time' in df.columns else 'Interval Start'

    # Filter to load zones only
    zones = df[df['Location'].str.startswith('LZ_')].copy()

    # Pivot to get zones as columns
    pivot = zones.pivot_table(
        index=time_col,
        columns='Location',
        values='SPP',
        aggfunc='mean'
    )

    # Compute all pairwise differences
    zone_names = sorted(pivot.columns.tolist())
    bilateral_data = []

    for i, zone_from in enumerate(zone_names):
        for zone_to in zone_names[i+1:]:
            diff = pivot[zone_from] - pivot[zone_to]

            for ts, val in diff.items():
                bilateral_data.append({
                    time_col: ts,
                    'Zone_From': zone_from,
                    'Zone_To': zone_to,
                    'Price_Differential': val,
                    'Abs_Differential': abs(val)
                })

    result = pd.DataFrame(bilateral_data)

    # Add severity
    result['Congestion_Severity'] = 'None'
    result.loc[result['Abs_Differential'] > CONGESTION_THRESHOLDS.mild, 'Congestion_Severity'] = 'Mild'
    result.loc[result['Abs_Differential'] > CONGESTION_THRESHOLDS.moderate, 'Congestion_Severity'] = 'Moderate'
    result.loc[result['Abs_Differential'] > CONGESTION_THRESHOLDS.severe, 'Congestion_Severity'] = 'Severe'
    result.loc[result['Abs_Differential'] > CONGESTION_THRESHOLDS.extreme, 'Congestion_Severity'] = 'Extreme'

    logger.info("Computed bilateral congestion: %d records", len(result))
    return result


def analyze_location_congestion_summary(congestion_df: pd.DataFrame) -> pd.DataFrame:
    """
    Summarize congestion statistics by location.

    Args:
        congestion_df: DataFrame with congestion components

    Returns:
        DataFrame with congestion summary per location
    """
    logger.info("Analyzing congestion summary by location")

    summary = congestion_df.groupby('Location').agg({
        'Congestion_Component': ['mean', 'std', 'min', 'max', 'count'],
        'SPP': ['mean', 'std', 'max'],
        'Reference_SPP': 'mean'
    }).reset_index()

    summary.columns = [
        'Location',
        'Avg_Congestion', 'Congestion_Std', 'Min_Congestion', 'Max_Congestion', 'Interval_Count',
        'Avg_SPP', 'SPP_Std', 'Max_SPP',
        'Avg_Ref_SPP'
    ]

    # Compute congestion frequencies
    freq_data = []
    for loc in congestion_df['Location'].unique():
        loc_data = congestion_df[congestion_df['Location'] == loc]
        total = len(loc_data)
        congested = (loc_data['Congestion_Severity'] != 'None').sum()
        severe = loc_data['Congestion_Severity'].isin(['Severe', 'Extreme']).sum()
        extreme = (loc_data['Congestion_Severity'] == 'Extreme').sum()

        freq_data.append({
            'Location': loc,
            'Congested_Intervals': congested,
            'Severe_Intervals': severe,
            'Extreme_Intervals': extreme,
            'Congestion_Frequency_Pct': congested / total * 100 if total > 0 else 0,
            'Severe_Frequency_Pct': severe / total * 100 if total > 0 else 0,
            'Extreme_Frequency_Pct': extreme / total * 100 if total > 0 else 0
        })

    freq_df = pd.DataFrame(freq_data)
    summary = summary.merge(freq_df, on='Location')

    # Sort by absolute average congestion
    summary['Avg_Congestion_Abs'] = summary['Avg_Congestion'].abs()
    summary = summary.sort_values('Avg_Congestion_Abs', ascending=False)

    logger.info("Summarized congestion for %d locations", len(summary))
    return summary


def analyze_bilateral_summary(bilateral_df: pd.DataFrame) -> pd.DataFrame:
    """
    Summarize bilateral congestion between zone pairs.

    Args:
        bilateral_df: DataFrame from compute_bilateral_congestion()

    Returns:
        DataFrame with summary statistics per zone pair
    """
    logger.info("Analyzing bilateral congestion summary")

    time_col = [c for c in bilateral_df.columns if 'Time' in c or 'Interval' in c][0]

    summary = bilateral_df.groupby(['Zone_From', 'Zone_To']).agg({
        'Price_Differential': ['mean', 'std', 'min', 'max'],
        'Abs_Differential': ['mean', 'max'],
        time_col: 'count'
    }).reset_index()

    summary.columns = [
        'Zone_From', 'Zone_To',
        'Avg_Differential', 'Differential_Std', 'Min_Differential', 'Max_Differential',
        'Avg_Abs_Differential', 'Max_Abs_Differential',
        'Interval_Count'
    ]

    # Congestion frequency
    freq_data = []
    for _, row in summary.iterrows():
        pair_data = bilateral_df[
            (bilateral_df['Zone_From'] == row['Zone_From']) &
            (bilateral_df['Zone_To'] == row['Zone_To'])
        ]
        total = len(pair_data)
        congested = (pair_data['Congestion_Severity'] != 'None').sum()
        severe = pair_data['Congestion_Severity'].isin(['Severe', 'Extreme']).sum()

        freq_data.append({
            'Zone_From': row['Zone_From'],
            'Zone_To': row['Zone_To'],
            'Congested_Intervals': congested,
            'Severe_Intervals': severe,
            'Congestion_Pct': congested / total * 100 if total > 0 else 0,
            'Severe_Pct': severe / total * 100 if total > 0 else 0
        })

    freq_df = pd.DataFrame(freq_data)
    summary = summary.merge(freq_df, on=['Zone_From', 'Zone_To'])

    # Create readable path name
    summary['Path'] = summary['Zone_From'].str.replace('LZ_', '') + ' → ' + summary['Zone_To'].str.replace('LZ_', '')

    summary = summary.sort_values('Avg_Abs_Differential', ascending=False)

    logger.info("Summarized %d zone pairs", len(summary))
    return summary


def analyze_congestion_by_hour(congestion_df: pd.DataFrame) -> pd.DataFrame:
    """
    Analyze congestion patterns by hour of day.
    """
    logger.info("Analyzing congestion by hour")

    df = congestion_df.copy()
    time_col = [c for c in df.columns if 'Time' in c or 'Interval' in c][0]
    df['Hour'] = pd.to_datetime(df[time_col]).dt.hour

    # For location-based congestion
    if 'Congestion_Component' in df.columns:
        hourly = df.groupby('Hour').agg({
            'Congestion_Component': ['mean', 'std'],
            'SPP': 'mean',
            'Congestion_Severity': lambda x: (x != 'None').mean() * 100
        }).reset_index()
        hourly.columns = ['Hour', 'Avg_Congestion', 'Congestion_Std', 'Avg_SPP', 'Congestion_Pct']

        # Severe frequency
        severe_by_hour = df.groupby('Hour')['Congestion_Severity'].apply(
            lambda x: x.isin(['Severe', 'Extreme']).mean() * 100
        ).reset_index()
        severe_by_hour.columns = ['Hour', 'Severe_Pct']
        hourly = hourly.merge(severe_by_hour, on='Hour')

    # For bilateral congestion
    elif 'Price_Differential' in df.columns:
        hourly = df.groupby('Hour').agg({
            'Price_Differential': 'mean',
            'Abs_Differential': ['mean', 'std'],
            'Congestion_Severity': lambda x: (x != 'None').mean() * 100
        }).reset_index()
        hourly.columns = ['Hour', 'Avg_Differential', 'Avg_Abs_Differential', 'Differential_Std', 'Congestion_Pct']

        severe_by_hour = df.groupby('Hour')['Congestion_Severity'].apply(
            lambda x: x.isin(['Severe', 'Extreme']).mean() * 100
        ).reset_index()
        severe_by_hour.columns = ['Hour', 'Severe_Pct']
        hourly = hourly.merge(severe_by_hour, on='Hour')

    logger.info("Computed hourly congestion patterns")
    return hourly


def analyze_congestion_by_month(congestion_df: pd.DataFrame) -> pd.DataFrame:
    """
    Analyze congestion patterns by month.
    """
    logger.info("Analyzing congestion by month")

    df = congestion_df.copy()
    time_col = [c for c in df.columns if 'Time' in c or 'Interval' in c][0]
    df['Year'] = pd.to_datetime(df[time_col]).dt.year
    df['Month'] = pd.to_datetime(df[time_col]).dt.month
    df['YearMonth'] = df['Year'].astype(str) + '-' + df['Month'].astype(str).str.zfill(2)

    if 'Congestion_Component' in df.columns:
        monthly = df.groupby(['Year', 'Month', 'YearMonth']).agg({
            'Congestion_Component': ['mean', 'std'],
            'SPP': 'mean',
            'Congestion_Severity': lambda x: (x != 'None').mean() * 100
        }).reset_index()
        monthly.columns = ['Year', 'Month', 'YearMonth', 'Avg_Congestion', 'Congestion_Std', 'Avg_SPP', 'Congestion_Pct']

        severe = df.groupby(['Year', 'Month'])['Congestion_Severity'].apply(
            lambda x: x.isin(['Severe', 'Extreme']).mean() * 100
        ).reset_index()
        severe.columns = ['Year', 'Month', 'Severe_Pct']
        monthly = monthly.merge(severe, on=['Year', 'Month'])

    elif 'Price_Differential' in df.columns:
        monthly = df.groupby(['Year', 'Month', 'YearMonth']).agg({
            'Abs_Differential': ['mean', 'max'],
            'Congestion_Severity': lambda x: (x != 'None').mean() * 100
        }).reset_index()
        monthly.columns = ['Year', 'Month', 'YearMonth', 'Avg_Abs_Differential', 'Max_Abs_Differential', 'Congestion_Pct']

        severe = df.groupby(['Year', 'Month'])['Congestion_Severity'].apply(
            lambda x: x.isin(['Severe', 'Extreme']).mean() * 100
        ).reset_index()
        severe.columns = ['Year', 'Month', 'Severe_Pct']
        monthly = monthly.merge(severe, on=['Year', 'Month'])

    monthly = monthly.sort_values(['Year', 'Month'])
    logger.info("Computed monthly congestion patterns")
    return monthly


def analyze_congestion_by_season(congestion_df: pd.DataFrame) -> pd.DataFrame:
    """
    Analyze congestion patterns by season.
    """
    logger.info("Analyzing congestion by season")

    df = congestion_df.copy()
    time_col = [c for c in df.columns if 'Time' in c or 'Interval' in c][0]
    df['Month'] = pd.to_datetime(df[time_col]).dt.month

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

    if 'Congestion_Component' in df.columns:
        seasonal = df.groupby('Season').agg({
            'Congestion_Component': ['mean', 'std'],
            'SPP': 'mean',
            'Congestion_Severity': lambda x: (x != 'None').mean() * 100
        }).reset_index()
        seasonal.columns = ['Season', 'Avg_Congestion', 'Congestion_Std', 'Avg_SPP', 'Congestion_Pct']

        severe = df.groupby('Season')['Congestion_Severity'].apply(
            lambda x: x.isin(['Severe', 'Extreme']).mean() * 100
        ).reset_index()
        severe.columns = ['Season', 'Severe_Pct']
        seasonal = seasonal.merge(severe, on='Season')

    elif 'Price_Differential' in df.columns:
        seasonal = df.groupby('Season').agg({
            'Abs_Differential': ['mean', 'max'],
            'Congestion_Severity': lambda x: (x != 'None').mean() * 100
        }).reset_index()
        seasonal.columns = ['Season', 'Avg_Abs_Differential', 'Max_Abs_Differential', 'Congestion_Pct']

        severe = df.groupby('Season')['Congestion_Severity'].apply(
            lambda x: x.isin(['Severe', 'Extreme']).mean() * 100
        ).reset_index()
        severe.columns = ['Season', 'Severe_Pct']
        seasonal = seasonal.merge(severe, on='Season')

    # Order seasons
    season_order = {'Winter': 1, 'Spring': 2, 'Summer': 3, 'Fall': 4}
    seasonal['Order'] = seasonal['Season'].map(season_order)
    seasonal = seasonal.sort_values('Order').drop('Order', axis=1)

    logger.info("Computed seasonal congestion patterns")
    return seasonal


def identify_constraint_events(
    bilateral_df: pd.DataFrame,
    min_differential: float = 50.0,
    min_duration_intervals: int = 4
) -> pd.DataFrame:
    """
    Identify distinct congestion/constraint events.

    A constraint event is a period of sustained high price differential
    between zones.

    Args:
        bilateral_df: DataFrame from compute_bilateral_congestion()
        min_differential: Minimum differential to consider ($/MWh)
        min_duration_intervals: Minimum consecutive intervals

    Returns:
        DataFrame with identified constraint events
    """
    logger.info("Identifying constraint events (>$%.0f, >%d intervals)", min_differential, min_duration_intervals)

    time_col = [c for c in bilateral_df.columns if 'Time' in c or 'Interval' in c][0]
    events = []

    for (zone_from, zone_to), group in bilateral_df.groupby(['Zone_From', 'Zone_To']):
        group = group.sort_values(time_col).copy()
        group['Is_Congested'] = group['Abs_Differential'] > min_differential
        group['Event_Change'] = group['Is_Congested'] != group['Is_Congested'].shift()
        group['Event_ID'] = group['Event_Change'].cumsum()

        congested = group[group['Is_Congested']]
        if len(congested) == 0:
            continue

        for event_id, event_data in congested.groupby('Event_ID'):
            if len(event_data) < min_duration_intervals:
                continue

            events.append({
                'Zone_From': zone_from,
                'Zone_To': zone_to,
                'Path': zone_from.replace('LZ_', '') + ' → ' + zone_to.replace('LZ_', ''),
                'Start_Time': event_data[time_col].min(),
                'End_Time': event_data[time_col].max(),
                'Duration_Intervals': len(event_data),
                'Duration_Hours': len(event_data) * 0.25,  # 15-min intervals
                'Avg_Differential': event_data['Price_Differential'].mean(),
                'Max_Differential': event_data['Price_Differential'].abs().max(),
                'Direction': 'From→To Higher' if event_data['Price_Differential'].mean() > 0 else 'To→From Higher'
            })

    result = pd.DataFrame(events)
    if len(result) > 0:
        result = result.sort_values('Max_Differential', ascending=False)

    logger.info("Identified %d constraint events", len(result))
    return result


def compute_implied_shadow_prices(
    bilateral_df: pd.DataFrame,
    top_n: int = 20
) -> pd.DataFrame:
    """
    Estimate shadow prices based on price differentials.

    The price differential between zones during congestion approximates
    the shadow price of the binding transmission constraint.

    Args:
        bilateral_df: DataFrame from compute_bilateral_congestion()
        top_n: Number of top constraint paths to return

    Returns:
        DataFrame with implied shadow prices
    """
    logger.info("Computing implied shadow prices")

    # Get severe congestion only
    severe = bilateral_df[bilateral_df['Congestion_Severity'].isin(['Severe', 'Extreme'])].copy()

    if len(severe) == 0:
        logger.warning("No severe congestion found")
        return pd.DataFrame()

    summary = severe.groupby(['Zone_From', 'Zone_To']).agg({
        'Price_Differential': ['mean', 'std', 'count'],
        'Abs_Differential': ['mean', 'max']
    }).reset_index()

    summary.columns = [
        'Zone_From', 'Zone_To',
        'Avg_Shadow_Price', 'Shadow_Price_Std', 'Binding_Intervals',
        'Avg_Abs_Shadow', 'Max_Shadow_Price'
    ]

    summary['Path'] = summary['Zone_From'].str.replace('LZ_', '') + ' → ' + summary['Zone_To'].str.replace('LZ_', '')

    # Determine constraint direction
    summary['Constraint_Direction'] = summary.apply(
        lambda r: f"{r['Zone_From'].replace('LZ_','')} import limited" if r['Avg_Shadow_Price'] > 0
        else f"{r['Zone_To'].replace('LZ_','')} import limited",
        axis=1
    )

    summary = summary.sort_values('Max_Shadow_Price', ascending=False).head(top_n)

    logger.info("Computed shadow prices for %d constraint paths", len(summary))
    return summary


def identify_persistent_congestion(
    location_summary: pd.DataFrame,
    min_frequency_pct: float = 10.0,
    min_avg_congestion: float = 15.0
) -> pd.DataFrame:
    """
    Identify persistently congested locations.

    Args:
        location_summary: DataFrame from analyze_location_congestion_summary()
        min_frequency_pct: Minimum % of intervals with congestion
        min_avg_congestion: Minimum average congestion magnitude

    Returns:
        DataFrame with persistently congested locations
    """
    logger.info("Identifying persistently congested locations")

    persistent = location_summary[
        (location_summary['Congestion_Frequency_Pct'] >= min_frequency_pct) &
        (location_summary['Avg_Congestion_Abs'] >= min_avg_congestion)
    ].copy()

    # Classify type
    persistent['Congestion_Type'] = 'Mixed'
    persistent.loc[persistent['Avg_Congestion'] > min_avg_congestion, 'Congestion_Type'] = 'Import_Constrained'
    persistent.loc[persistent['Avg_Congestion'] < -min_avg_congestion, 'Congestion_Type'] = 'Export_Constrained'

    persistent = persistent.sort_values('Avg_Congestion_Abs', ascending=False)

    logger.info("Found %d persistently congested locations", len(persistent))
    return persistent
