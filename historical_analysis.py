#!/usr/bin/env python3
"""
ERCOT Historical Price Analysis

Generates comprehensive analysis of 3-year historical price data:
a) Hourly LMP data by load zone
b) Daily price spreads (peak vs off-peak)
c) Price spike frequency and magnitude (>$1,000, >$5,000)
d) Seasonal volatility patterns

Outputs: Tables (printed + CSV) and interactive charts (HTML)
"""

import sys
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from config import BASE_DIR, PROCESSED_DATA_DIR
from logger import get_logger, setup_logging
from src.historical import HistoricalDataManager
from src.analysis import (
    compute_hourly_summary,
    compute_daily_spreads,
    compute_spike_analysis,
    compute_seasonal_volatility,
    compute_arbitrage_opportunities,
    SPIKE_THRESHOLDS
)
from src.charts import (
    chart_hourly_prices_by_zone,
    chart_daily_spreads,
    chart_daily_spreads_heatmap,
    chart_spike_frequency,
    chart_spike_timeline,
    chart_spike_by_hour,
    chart_seasonal_volatility,
    chart_monthly_volatility_heatmap,
    chart_arbitrage_ranking,
    save_chart,
    CHARTS_DIR
)

logger = get_logger(__name__)

# Output directories
OUTPUT_DIR = BASE_DIR / "output"
TABLES_DIR = OUTPUT_DIR / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)


def print_section(title: str):
    """Print a section header."""
    print("\n" + "=" * 70)
    print(f" {title}")
    print("=" * 70)


def save_table(df: pd.DataFrame, name: str) -> Path:
    """Save DataFrame to CSV and return path."""
    path = TABLES_DIR / f"{name}.csv"
    df.to_csv(path, index=False)
    logger.info("Saved table to %s", path)
    return path


def format_currency(val):
    """Format value as currency."""
    if pd.isna(val):
        return "N/A"
    return f"${val:,.2f}"


def format_pct(val):
    """Format value as percentage."""
    if pd.isna(val):
        return "N/A"
    return f"{val:.2f}%"


def run_analysis(start_year: int = 2023, end_year: int = 2025):
    """
    Run complete historical analysis.

    Args:
        start_year: First year to analyze
        end_year: Last year to analyze
    """
    setup_logging()

    print("\n" + "=" * 70)
    print(" ERCOT HISTORICAL PRICE ANALYSIS")
    print(f" Analyzing {start_year} - {end_year}")
    print(f" Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    # =========================================================================
    # STEP 1: Fetch Historical Data
    # =========================================================================
    print_section("FETCHING HISTORICAL DATA")

    manager = HistoricalDataManager()

    print("This may take a few minutes for initial download...")
    print("(Data is cached locally after first fetch)")

    all_data = manager.fetch_years(start_year, end_year)

    # Filter to load zones and hubs for main analysis
    lz_data = manager.get_load_zones_only(all_data)

    print(f"\nData loaded:")
    print(f"  Total records: {len(all_data):,}")
    print(f"  Load zone records: {len(lz_data):,}")
    print(f"  Date range: {all_data['Time'].min()} to {all_data['Time'].max()}")
    print(f"  Locations: {all_data['Location'].nunique()}")

    # List load zones
    zones = sorted(lz_data['Location'].unique())
    print(f"\nLoad Zones ({len(zones)}):")
    for z in zones:
        print(f"    {z}")

    # =========================================================================
    # ANALYSIS A: Hourly LMP Data by Load Zone
    # =========================================================================
    print_section("A) HOURLY PRICE DATA BY LOAD ZONE")

    hourly = compute_hourly_summary(lz_data)

    # Summary statistics by zone
    hourly_stats = hourly.groupby('Location').agg({
        'SPP_Mean': ['mean', 'std', 'min', 'max'],
        'Date': 'nunique'
    }).round(2)
    hourly_stats.columns = ['Avg_Price', 'Price_Std', 'Min_Price', 'Max_Price', 'Days']
    hourly_stats = hourly_stats.reset_index()
    hourly_stats = hourly_stats.sort_values('Avg_Price', ascending=False)

    print("\nHourly Price Statistics by Zone:")
    print("-" * 70)
    print(f"{'Zone':<15} {'Avg Price':>12} {'Std Dev':>12} {'Min':>12} {'Max':>12} {'Days':>8}")
    print("-" * 70)
    for _, row in hourly_stats.iterrows():
        print(f"{row['Location']:<15} {format_currency(row['Avg_Price']):>12} "
              f"{format_currency(row['Price_Std']):>12} {format_currency(row['Min_Price']):>12} "
              f"{format_currency(row['Max_Price']):>12} {row['Days']:>8,.0f}")

    save_table(hourly_stats, "hourly_stats_by_zone")
    save_table(hourly, "hourly_prices_full")

    # Create hourly price chart
    fig = chart_hourly_prices_by_zone(hourly, title=f"Hourly Prices by Load Zone ({start_year}-{end_year})")
    save_chart(fig, "hourly_prices_by_zone")

    # =========================================================================
    # ANALYSIS B: Daily Price Spreads
    # =========================================================================
    print_section("B) DAILY PRICE SPREADS (PEAK VS OFF-PEAK)")

    spreads = compute_daily_spreads(lz_data)

    # Summary by zone
    spread_stats = spreads.groupby('Location').agg({
        'Daily_Spread': ['mean', 'std', 'median', 'max'],
        'Peak_OffPeak_Spread': ['mean', 'std'],
        'Arbitrage_Potential': ['mean', 'max']
    }).round(2)
    spread_stats.columns = ['Avg_Spread', 'Spread_Std', 'Median_Spread', 'Max_Spread',
                           'Avg_PeakOffPeak', 'PeakOffPeak_Std', 'Avg_Arbitrage', 'Max_Arbitrage']
    spread_stats = spread_stats.reset_index()
    spread_stats = spread_stats.sort_values('Avg_Spread', ascending=False)

    print("\nDaily Spread Statistics by Zone:")
    print("-" * 90)
    print(f"{'Zone':<15} {'Avg Spread':>12} {'Median':>12} {'Max Spread':>12} {'Peak-OffPeak':>14} {'Max Arbitrage':>14}")
    print("-" * 90)
    for _, row in spread_stats.iterrows():
        print(f"{row['Location']:<15} {format_currency(row['Avg_Spread']):>12} "
              f"{format_currency(row['Median_Spread']):>12} {format_currency(row['Max_Spread']):>12} "
              f"{format_currency(row['Avg_PeakOffPeak']):>14} {format_currency(row['Max_Arbitrage']):>14}")

    save_table(spread_stats, "daily_spread_stats_by_zone")
    save_table(spreads, "daily_spreads_full")

    # Charts
    fig = chart_daily_spreads(spreads, title=f"Daily Price Spreads ({start_year}-{end_year})")
    save_chart(fig, "daily_spreads")

    # Heatmaps for each major zone
    for zone in ['LZ_HOUSTON', 'LZ_NORTH', 'LZ_SOUTH', 'LZ_WEST']:
        if zone in spreads['Location'].values:
            fig = chart_daily_spreads_heatmap(spreads, location=zone)
            save_chart(fig, f"daily_spreads_heatmap_{zone.lower()}")

    # =========================================================================
    # ANALYSIS C: Price Spike Frequency and Magnitude
    # =========================================================================
    print_section("C) PRICE SPIKE ANALYSIS")

    spike_analysis = compute_spike_analysis(lz_data)

    print(f"\nSpike Thresholds:")
    print(f"  Moderate: > ${SPIKE_THRESHOLDS.moderate:,.0f}/MWh")
    print(f"  High: > ${SPIKE_THRESHOLDS.high:,.0f}/MWh")
    print(f"  Very High: > ${SPIKE_THRESHOLDS.very_high:,.0f}/MWh (highlighted)")
    print(f"  Extreme: > ${SPIKE_THRESHOLDS.extreme:,.0f}/MWh (highlighted)")

    # Summary by location
    spike_by_loc = spike_analysis['summary_by_location']
    spike_by_loc = spike_by_loc.sort_values('Count_Over_1000', ascending=False)

    print("\n\nSpike Frequency by Zone:")
    print("-" * 100)
    print(f"{'Zone':<15} {'>$100':>10} {'>$500':>10} {'>$1,000':>12} {'>$5,000':>12} {'Max Price':>14} {'% >$1K':>10}")
    print("-" * 100)
    for _, row in spike_by_loc.iterrows():
        highlight = " ***" if row['Count_Over_5000'] > 0 else ""
        print(f"{row['Location']:<15} {row['Count_Over_100']:>10,.0f} {row['Count_Over_500']:>10,.0f} "
              f"{row['Count_Over_1000']:>12,.0f} {row['Count_Over_5000']:>12,.0f} "
              f"{format_currency(row['Max_Price']):>14} {format_pct(row['Pct_Over_1000']):>10}{highlight}")

    # Total spikes
    total_over_1000 = spike_by_loc['Count_Over_1000'].sum()
    total_over_5000 = spike_by_loc['Count_Over_5000'].sum()
    print("-" * 100)
    print(f"{'TOTAL':<15} {spike_by_loc['Count_Over_100'].sum():>10,.0f} "
          f"{spike_by_loc['Count_Over_500'].sum():>10,.0f} {total_over_1000:>12,.0f} "
          f"{total_over_5000:>12,.0f}")

    # Highlight extreme spikes
    if total_over_5000 > 0:
        print(f"\n*** EXTREME SPIKES (>${SPIKE_THRESHOLDS.extreme:,.0f}/MWh) DETECTED ***")
        extreme_spikes = spike_analysis['spikes'][spike_analysis['spikes']['SPP'] > SPIKE_THRESHOLDS.extreme]
        extreme_spikes = extreme_spikes.sort_values('SPP', ascending=False)

        print(f"\nTop 10 Extreme Price Events:")
        print("-" * 80)
        print(f"{'Date/Time':<25} {'Zone':<15} {'Price':>15}")
        print("-" * 80)
        for _, row in extreme_spikes.head(10).iterrows():
            print(f"{str(row['Time']):<25} {row['Location']:<15} {format_currency(row['SPP']):>15}")

    save_table(spike_by_loc, "spike_frequency_by_zone")
    save_table(spike_analysis['summary_by_month'], "spike_frequency_by_month")
    save_table(spike_analysis['summary_by_hour'], "spike_frequency_by_hour")

    # Charts
    fig = chart_spike_frequency(spike_by_loc, title=f"Price Spike Frequency by Zone ({start_year}-{end_year})")
    save_chart(fig, "spike_frequency")

    fig = chart_spike_timeline(spike_analysis['spikes'], title=f"Price Spikes Over Time ({start_year}-{end_year})")
    save_chart(fig, "spike_timeline")

    fig = chart_spike_by_hour(spike_analysis['summary_by_hour'], title="Price Spikes by Hour of Day")
    save_chart(fig, "spike_by_hour")

    # =========================================================================
    # ANALYSIS D: Seasonal Volatility Patterns
    # =========================================================================
    print_section("D) SEASONAL VOLATILITY PATTERNS")

    volatility = compute_seasonal_volatility(lz_data)

    # Seasonal summary
    seasonal = volatility['seasonal']
    seasonal_pivot = seasonal.pivot_table(
        index='Location',
        columns='Season',
        values='Avg_Daily_Spread',
        aggfunc='mean'
    )[['Winter', 'Spring', 'Summer', 'Fall']]

    print("\nAverage Daily Spread by Season ($/MWh):")
    print("-" * 80)
    print(f"{'Zone':<15} {'Winter':>12} {'Spring':>12} {'Summer':>12} {'Fall':>12} {'Most Volatile':>16}")
    print("-" * 80)
    for zone in seasonal_pivot.index:
        row = seasonal_pivot.loc[zone]
        most_volatile = row.idxmax()
        print(f"{zone:<15} {format_currency(row['Winter']):>12} {format_currency(row['Spring']):>12} "
              f"{format_currency(row['Summer']):>12} {format_currency(row['Fall']):>12} {most_volatile:>16}")

    # Monthly trends
    monthly = volatility['monthly']
    monthly_avg = monthly.groupby(['Year', 'Month']).agg({
        'Avg_Spread': 'mean',
        'Max_Spread': 'max'
    }).reset_index()

    print("\n\nMonthly Average Spread (All Zones):")
    print("-" * 60)
    for year in sorted(monthly_avg['Year'].unique()):
        year_data = monthly_avg[monthly_avg['Year'] == year]
        print(f"\n{year}:")
        for _, row in year_data.iterrows():
            bar = "█" * int(row['Avg_Spread'] / 10)
            print(f"  Month {row['Month']:2}: {format_currency(row['Avg_Spread']):>10} {bar}")

    save_table(seasonal, "seasonal_volatility")
    save_table(monthly, "monthly_volatility")

    # Charts
    fig = chart_seasonal_volatility(seasonal, title=f"Seasonal Volatility by Zone ({start_year}-{end_year})")
    save_chart(fig, "seasonal_volatility")

    for zone in ['LZ_HOUSTON', 'LZ_NORTH', 'LZ_SOUTH', 'LZ_WEST']:
        if zone in monthly['Location'].values:
            fig = chart_monthly_volatility_heatmap(monthly, location=zone)
            save_chart(fig, f"monthly_volatility_heatmap_{zone.lower()}")

    # =========================================================================
    # BONUS: Arbitrage Opportunity Ranking
    # =========================================================================
    print_section("BESS ARBITRAGE OPPORTUNITY RANKING")

    arbitrage = compute_arbitrage_opportunities(spreads)

    print("\nTop Locations for BESS Deployment:")
    print("-" * 100)
    print(f"{'Rank':<6} {'Zone':<15} {'Score':>10} {'Avg Spread':>14} {'Max Spread':>14} {'Avg Arbitrage':>14}")
    print("-" * 100)
    for i, (_, row) in enumerate(arbitrage.head(10).iterrows(), 1):
        print(f"{i:<6} {row['Location']:<15} {row['Opportunity_Score']:>10.1f} "
              f"{format_currency(row['Avg_Daily_Spread']):>14} {format_currency(row['Max_Spread']):>14} "
              f"{format_currency(row['Avg_Arbitrage']):>14}")

    save_table(arbitrage, "arbitrage_rankings")

    fig = chart_arbitrage_ranking(arbitrage, title=f"BESS Arbitrage Opportunity Ranking ({start_year}-{end_year})")
    save_chart(fig, "arbitrage_ranking")

    # =========================================================================
    # SUMMARY
    # =========================================================================
    print_section("OUTPUT FILES GENERATED")

    print("\nTables (CSV):")
    for f in sorted(TABLES_DIR.glob("*.csv")):
        print(f"  {f.name}")

    print("\nCharts (HTML - interactive):")
    for f in sorted(CHARTS_DIR.glob("*.html")):
        print(f"  {f.name}")

    print("\nCharts (PNG - static):")
    for f in sorted(CHARTS_DIR.glob("*.png")):
        print(f"  {f.name}")

    print(f"\nOutput directory: {OUTPUT_DIR}")
    print("\nOpen the HTML files in a browser for interactive charts.")

    print("\n" + "=" * 70)
    print(" ANALYSIS COMPLETE")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="ERCOT Historical Price Analysis")
    parser.add_argument("--start-year", type=int, default=2023, help="Start year (default: 2023)")
    parser.add_argument("--end-year", type=int, default=2025, help="End year (default: 2025)")

    args = parser.parse_args()

    run_analysis(args.start_year, args.end_year)
