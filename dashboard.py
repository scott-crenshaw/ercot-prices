#!/usr/bin/env python3
"""
ERCOT Quick Dashboard - Grid Status & Prices

Shows current grid conditions, prices by zone, and key metrics.
Run this script to get an instant snapshot of ERCOT conditions.
"""

import sys
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd
import pytz

# Ensure imports work
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from config import FETCH_CONFIG, ANALYSIS_CONFIG, CHART_CONFIG
from logger import get_logger, setup_logging
from src.fetcher import ERCOTFetcher

logger = get_logger(__name__)

CT = pytz.timezone('US/Central')


def format_price(price: float) -> str:
    """Format price with color coding for terminal."""
    if price < 0:
        return f"\033[92m${price:,.2f}\033[0m"  # Green for negative
    elif price > ANALYSIS_CONFIG.very_high_price_threshold:
        return f"\033[91m${price:,.2f}\033[0m"  # Red for very high
    elif price > ANALYSIS_CONFIG.high_price_threshold:
        return f"\033[93m${price:,.2f}\033[0m"  # Yellow for high
    else:
        return f"${price:,.2f}"


def format_status(status: str) -> str:
    """Format grid status with color coding."""
    status_lower = status.lower()
    if 'emergency' in status_lower:
        return f"\033[91m{status.upper()}\033[0m"  # Red
    elif 'weather' in status_lower or 'watch' in status_lower:
        return f"\033[93m{status.upper()}\033[0m"  # Yellow
    elif 'normal' in status_lower:
        return f"\033[92m{status.upper()}\033[0m"  # Green
    else:
        return status.upper()


def print_header(title: str):
    """Print a section header."""
    width = 60
    print()
    print("=" * width)
    print(f" {title}")
    print("=" * width)


def display_grid_status(fetcher: ERCOTFetcher):
    """Display current grid status."""
    print_header("GRID STATUS")

    try:
        status = fetcher.get_grid_status()

        print(f"Status:    {format_status(status['status'])}")
        print(f"Reserves:  {status['reserves_mw']:,} MW")
        print(f"As of:     {status['timestamp']}")

        if status['notes']:
            print("\nAlerts:")
            for note in status['notes']:
                print(f"  - {note}")

    except Exception as e:
        logger.error("Failed to get grid status: %s", e)
        print(f"ERROR: Could not fetch grid status - {e}")


def display_system_conditions(fetcher: ERCOTFetcher):
    """Display real-time system conditions."""
    print_header("SYSTEM CONDITIONS")

    try:
        conditions = fetcher.get_real_time_conditions()

        if conditions.empty:
            print("No data available")
            return

        latest = conditions.iloc[-1]

        print(f"Timestamp:        {latest['Time']}")
        print(f"System Demand:    {latest['Actual System Demand']:,.0f} MW")
        print(f"System Capacity:  {latest['Total System Capacity excluding Ancillary Services']:,.0f} MW")
        print(f"Wind Output:      {latest['Total Wind Output']:,.0f} MW")
        print(f"Solar Output:     {latest['Total PVGR Output']:,.0f} MW")
        print(f"Frequency:        {latest['Current Frequency']:.3f} Hz")
        print(f"System Inertia:   {latest['Current System Inertia']:,.0f}")

        # Calculate headroom
        capacity = latest['Total System Capacity excluding Ancillary Services']
        demand = latest['Actual System Demand']
        headroom = capacity - demand
        headroom_pct = (headroom / capacity) * 100

        print(f"\nHeadroom:         {headroom:,.0f} MW ({headroom_pct:.1f}%)")

    except Exception as e:
        logger.error("Failed to get system conditions: %s", e)
        print(f"ERROR: Could not fetch system conditions - {e}")


def display_fuel_mix(fetcher: ERCOTFetcher):
    """Display current generation fuel mix."""
    print_header("GENERATION MIX")

    try:
        fuel = fetcher.get_fuel_mix()

        if fuel.empty:
            print("No data available")
            return

        # Get most recent reading
        latest = fuel.iloc[-1]

        # Calculate totals
        fuel_cols = ['Coal and Lignite', 'Natural Gas', 'Wind', 'Solar', 'Nuclear', 'Hydro', 'Power Storage', 'Other']
        total = sum(latest.get(col, 0) for col in fuel_cols if col in latest.index)

        print(f"Timestamp: {latest['Time']}")
        print(f"\n{'Source':<20} {'MW':>10} {'%':>8}")
        print("-" * 40)

        for col in fuel_cols:
            if col in latest.index:
                mw = latest[col]
                pct = (mw / total * 100) if total > 0 else 0
                if mw > 0:
                    print(f"{col:<20} {mw:>10,.0f} {pct:>7.1f}%")

        print("-" * 40)
        print(f"{'TOTAL':<20} {total:>10,.0f}")

    except Exception as e:
        logger.error("Failed to get fuel mix: %s", e)
        print(f"ERROR: Could not fetch fuel mix - {e}")


def display_prices(fetcher: ERCOTFetcher):
    """Display current prices by load zone and hub."""
    print_header("SETTLEMENT POINT PRICES ($/MWh)")

    try:
        spp = fetcher.get_spp_prices()

        if spp.empty:
            print("No price data available")
            return

        # Get the most recent time
        latest_time = spp['Time'].max()
        latest = spp[spp['Time'] == latest_time].copy()

        print(f"As of: {latest_time}")

        # Filter and display load zones
        load_zones = latest[latest['Location'].str.startswith('LZ_')].copy()
        if not load_zones.empty:
            load_zones = load_zones.sort_values('SPP', ascending=False)

            print(f"\n{'Load Zone':<15} {'Price':>15}")
            print("-" * 32)
            for _, row in load_zones.iterrows():
                zone = row['Location'].replace('LZ_', '')
                print(f"{zone:<15} {format_price(row['SPP']):>15}")

        # Filter and display trading hubs
        hubs = latest[latest['Location'].str.startswith('HB_')].copy()
        if not hubs.empty:
            hubs = hubs.sort_values('SPP', ascending=False)

            print(f"\n{'Trading Hub':<15} {'Price':>15}")
            print("-" * 32)
            for _, row in hubs.iterrows():
                hub = row['Location'].replace('HB_', '')
                print(f"{hub:<15} {format_price(row['SPP']):>15}")

        # Price statistics for today
        print_header("TODAY'S PRICE STATISTICS")

        # Load zones only for stats
        lz_data = spp[spp['Location'].str.startswith('LZ_')]

        if not lz_data.empty:
            stats = lz_data.groupby('Location')['SPP'].agg(['min', 'max', 'mean', 'std'])
            stats['spread'] = stats['max'] - stats['min']
            stats = stats.sort_values('spread', ascending=False)

            print(f"\n{'Zone':<10} {'Min':>10} {'Max':>10} {'Avg':>10} {'Spread':>10}")
            print("-" * 52)
            for zone, row in stats.iterrows():
                zone_short = zone.replace('LZ_', '')
                print(f"{zone_short:<10} ${row['min']:>8,.2f} ${row['max']:>8,.2f} ${row['mean']:>8,.2f} ${row['spread']:>8,.2f}")

            # Highlight arbitrage opportunities
            max_spread = stats['spread'].max()
            if max_spread >= ANALYSIS_CONFIG.min_profitable_spread:
                best_zone = stats['spread'].idxmax().replace('LZ_', '')
                print(f"\n\033[93mArbitrage Opportunity: {best_zone} has ${max_spread:,.2f}/MWh spread today\033[0m")

    except Exception as e:
        logger.error("Failed to get prices: %s", e)
        print(f"ERROR: Could not fetch prices - {e}")


def display_price_alerts(fetcher: ERCOTFetcher):
    """Check for price anomalies and display alerts."""
    print_header("PRICE ALERTS")

    try:
        spp = fetcher.get_spp_prices()

        if spp.empty:
            print("No data to analyze")
            return

        # Check for high prices
        high_prices = spp[spp['SPP'] > ANALYSIS_CONFIG.high_price_threshold]
        very_high = spp[spp['SPP'] > ANALYSIS_CONFIG.very_high_price_threshold]
        negative = spp[spp['SPP'] < ANALYSIS_CONFIG.negative_price_threshold]

        alerts = []

        if len(very_high) > 0:
            alerts.append(f"\033[91mVERY HIGH PRICES (>${ANALYSIS_CONFIG.very_high_price_threshold}): {len(very_high)} intervals\033[0m")
            # Show which zones/times
            for _, row in very_high.head(3).iterrows():
                alerts.append(f"  - {row['Location']} at {row['Time']}: ${row['SPP']:,.2f}")

        if len(high_prices) > 0:
            alerts.append(f"\033[93mHIGH PRICES (>${ANALYSIS_CONFIG.high_price_threshold}): {len(high_prices)} intervals\033[0m")

        if len(negative) > 0:
            alerts.append(f"\033[92mNEGATIVE PRICES: {len(negative)} intervals (charge batteries!)\033[0m")
            for _, row in negative.head(3).iterrows():
                alerts.append(f"  - {row['Location']} at {row['Time']}: ${row['SPP']:,.2f}")

        if alerts:
            for alert in alerts:
                print(alert)
        else:
            print("No price alerts - prices within normal range")

    except Exception as e:
        logger.error("Failed to check price alerts: %s", e)
        print(f"ERROR: Could not check alerts - {e}")


def main():
    """Run the dashboard."""
    setup_logging()

    print("\n" + "=" * 60)
    print(" ERCOT GRID DASHBOARD")
    print(f" Generated: {datetime.now(CT).strftime('%Y-%m-%d %H:%M:%S %Z')}")
    print("=" * 60)

    fetcher = ERCOTFetcher()

    # Display all sections
    display_grid_status(fetcher)
    display_system_conditions(fetcher)
    display_fuel_mix(fetcher)
    display_prices(fetcher)
    display_price_alerts(fetcher)

    print("\n" + "=" * 60)
    print(" Dashboard complete")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
