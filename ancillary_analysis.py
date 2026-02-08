#!/usr/bin/env python3
"""
ERCOT Ancillary Services Analysis for BESS Revenue Stacking

Analyzes 2023-2025 AS market data to identify revenue opportunities
for Battery Energy Storage Systems (BESS).

Outputs:
- as_prices_hourly.csv: Hourly prices for each AS product
- as_price_stats.csv: Summary statistics by AS product
- as_price_by_hour.csv: Average price by hour of day
- as_monthly_trends.csv: Monthly average prices and volumes
- as_correlation_with_energy.csv: Correlation with energy prices
- as_revenue_potential.csv: Estimated $/MW-hour for BESS
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.ancillary import (
    AncillaryServicesManager,
    compute_price_statistics,
    compute_price_by_hour,
    compute_monthly_trends,
    compute_correlation_with_energy,
    compute_bess_revenue_potential,
    identify_locational_variations,
    ECRS_START_DATE,
)
from src.historical import HistoricalDataManager
from src.charts import save_chart
from logger import get_logger
from config import BASE_DIR

# Output directory
OUTPUT_DIR = BASE_DIR / 'output'

logger = get_logger(__name__)


def create_as_price_chart(df: pd.DataFrame, output_dir: Path) -> None:
    """Create interactive chart of AS prices over time."""
    price_cols = [c for c in df.columns if c.endswith('_Price')]

    fig = go.Figure()

    for col in price_cols:
        product = col.replace('_Price', '')
        # Resample to daily for cleaner visualization
        daily = df.set_index('Datetime')[col].resample('D').mean()

        fig.add_trace(go.Scatter(
            x=daily.index,
            y=daily.values,
            name=product,
            mode='lines',
        ))

    fig.update_layout(
        title='ERCOT Ancillary Services Prices (Daily Average)',
        xaxis_title='Date',
        yaxis_title='Price ($/MW)',
        hovermode='x unified',
        legend=dict(orientation='h', yanchor='bottom', y=1.02),
    )

    save_chart(fig, output_dir / 'as_prices_timeline.html')


def create_hourly_pattern_chart(hourly_df: pd.DataFrame, output_dir: Path) -> None:
    """Create chart showing AS price patterns by hour of day."""
    fig = go.Figure()

    # Get mean columns
    mean_cols = [c for c in hourly_df.columns if c.endswith('_mean')]

    for col in mean_cols:
        product = col.replace('_Price_mean', '')
        fig.add_trace(go.Scatter(
            x=hourly_df['Hour'],
            y=hourly_df[col],
            name=product,
            mode='lines+markers',
        ))

    fig.update_layout(
        title='Average AS Prices by Hour of Day',
        xaxis_title='Hour (0-23)',
        yaxis_title='Average Price ($/MW)',
        xaxis=dict(tickmode='linear', dtick=2),
        hovermode='x unified',
    )

    save_chart(fig, output_dir / 'as_prices_by_hour.html')


def create_monthly_trends_chart(monthly_df: pd.DataFrame, output_dir: Path) -> None:
    """Create chart showing monthly AS price trends."""
    fig = go.Figure()

    price_cols = [c for c in monthly_df.columns if c.endswith('_Price')]

    for col in price_cols:
        product = col.replace('_Price', '')
        fig.add_trace(go.Scatter(
            x=monthly_df['YearMonth'],
            y=monthly_df[col],
            name=product,
            mode='lines+markers',
        ))

    fig.update_layout(
        title='Monthly Average AS Prices (2023-2025)',
        xaxis_title='Month',
        yaxis_title='Average Price ($/MW)',
        xaxis=dict(tickangle=45),
        hovermode='x unified',
    )

    save_chart(fig, output_dir / 'as_monthly_trends.html')


def create_correlation_heatmap(corr_df: pd.DataFrame, output_dir: Path) -> None:
    """Create correlation heatmap between AS and energy prices."""
    fig = px.imshow(
        corr_df,
        labels=dict(color='Correlation'),
        title='Correlation: AS Prices vs Energy Prices',
        color_continuous_scale='RdBu_r',
        zmin=-1, zmax=1,
    )

    fig.update_layout(
        xaxis_title='',
        yaxis_title='',
    )

    save_chart(fig, output_dir / 'as_energy_correlation.html')


def create_revenue_potential_chart(revenue_df: pd.DataFrame, output_dir: Path) -> None:
    """Create chart showing BESS revenue potential by AS product."""
    fig = px.bar(
        revenue_df,
        x='Product',
        y='Annual_Revenue_$/MW',
        color='Duration_Hours',
        barmode='group',
        title='Estimated Annual BESS Revenue by AS Product',
        labels={'Annual_Revenue_$/MW': 'Annual Revenue ($/MW)', 'Duration_Hours': 'Duration (hrs)'},
    )

    fig.update_layout(
        xaxis_title='AS Product',
        yaxis_title='Annual Revenue ($/MW)',
    )

    save_chart(fig, output_dir / 'as_revenue_potential.html')


def create_price_distribution_chart(df: pd.DataFrame, output_dir: Path) -> None:
    """Create box plot showing price distributions by AS product."""
    price_cols = [c for c in df.columns if c.endswith('_Price')]

    # Melt for plotting
    plot_data = df[['Datetime'] + price_cols].melt(
        id_vars=['Datetime'],
        var_name='Product',
        value_name='Price'
    )
    plot_data['Product'] = plot_data['Product'].str.replace('_Price', '')

    fig = px.box(
        plot_data,
        x='Product',
        y='Price',
        title='AS Price Distributions (2023-2025)',
        labels={'Price': 'Price ($/MW)'},
    )

    # Limit y-axis to show main distribution (exclude extreme outliers)
    fig.update_yaxes(range=[0, plot_data['Price'].quantile(0.99)])

    save_chart(fig, output_dir / 'as_price_distributions.html')


def main():
    """Run ancillary services analysis."""
    logger.info("=" * 60)
    logger.info("ERCOT Ancillary Services Analysis")
    logger.info("=" * 60)

    # Setup output directories
    output_dir = OUTPUT_DIR
    tables_dir = output_dir / 'tables'
    charts_dir = output_dir / 'charts'
    tables_dir.mkdir(parents=True, exist_ok=True)
    charts_dir.mkdir(parents=True, exist_ok=True)

    # Initialize managers
    as_manager = AncillaryServicesManager()
    hist_manager = HistoricalDataManager()

    # Date range for analysis
    start_date = '2023-01-01'
    end_date = '2025-01-25'

    # =========================================================================
    # 1. Fetch AS Prices
    # =========================================================================
    logger.info("\n1. Fetching AS clearing prices...")

    try:
        as_prices = as_manager.fetch_as_prices(start_date, end_date)
        logger.info(f"   Retrieved {len(as_prices)} hourly AS price records")
        logger.info(f"   Date range: {as_prices['Datetime'].min()} to {as_prices['Datetime'].max()}")

        # Check ECRS availability
        if 'ECRS_Price' in as_prices.columns:
            ecrs_data = as_prices[as_prices['ECRS_Price'].notna()]
            logger.info(f"   ECRS data available from: {ecrs_data['Datetime'].min()}")
            logger.info(f"   (ECRS started June 10, 2023)")

    except Exception as e:
        logger.error(f"Failed to fetch AS prices: {e}")
        raise

    # =========================================================================
    # 2. Fetch AS Plan (Procurement Volumes)
    # =========================================================================
    logger.info("\n2. Fetching AS procurement volumes...")

    try:
        as_plan = as_manager.fetch_as_plan(start_date, end_date)
        if len(as_plan) > 0:
            logger.info(f"   Retrieved {len(as_plan)} AS plan records")
        else:
            logger.warning("   No AS plan data retrieved")
            as_plan = None
    except Exception as e:
        logger.warning(f"   Could not fetch AS plan: {e}")
        as_plan = None

    # =========================================================================
    # 3. Save Hourly AS Prices
    # =========================================================================
    logger.info("\n3. Saving hourly AS prices...")

    # Select and order columns
    hourly_cols = ['Datetime', 'ECRS_Price', 'RegUp_Price', 'RegDown_Price', 'RRS_Price', 'NonSpin_Price']
    available_cols = [c for c in hourly_cols if c in as_prices.columns]
    as_prices_export = as_prices[available_cols].copy()

    as_prices_export.to_csv(tables_dir / 'as_prices_hourly.csv', index=False)
    logger.info(f"   Saved {len(as_prices_export)} records to as_prices_hourly.csv")

    # =========================================================================
    # 4. Compute and Save Price Statistics
    # =========================================================================
    logger.info("\n4. Computing price statistics...")

    price_stats = compute_price_statistics(as_prices)
    price_stats.to_csv(tables_dir / 'as_price_stats.csv', index=False)

    logger.info("   AS Price Statistics:")
    for _, row in price_stats.iterrows():
        logger.info(f"     {row['Product']}: Mean=${row['Mean']:.2f}, Max=${row['Max']:.2f}, "
                   f"P99=${row['P99']:.2f}, Zero%={row['Zero_Pct']:.1f}%")

    # =========================================================================
    # 5. Compute and Save Price by Hour
    # =========================================================================
    logger.info("\n5. Computing price patterns by hour of day...")

    hourly_patterns = compute_price_by_hour(as_prices)
    hourly_patterns.to_csv(tables_dir / 'as_price_by_hour.csv', index=False)

    # Find peak hours for each product
    mean_cols = [c for c in hourly_patterns.columns if c.endswith('_mean')]
    for col in mean_cols:
        product = col.replace('_Price_mean', '')
        peak_hour = hourly_patterns.loc[hourly_patterns[col].idxmax(), 'Hour']
        peak_price = hourly_patterns[col].max()
        logger.info(f"   {product}: Peak hour={int(peak_hour)}:00, Avg=${peak_price:.2f}")

    # =========================================================================
    # 6. Compute and Save Monthly Trends
    # =========================================================================
    logger.info("\n6. Computing monthly trends...")

    monthly_trends = compute_monthly_trends(as_prices, as_plan)
    monthly_trends.to_csv(tables_dir / 'as_monthly_trends.csv', index=False)
    logger.info(f"   Saved {len(monthly_trends)} months of trend data")

    # =========================================================================
    # 7. Compute Correlation with Energy Prices
    # =========================================================================
    logger.info("\n7. Computing correlation with energy prices...")

    try:
        # Load historical SPP data for correlation
        spp_data = hist_manager.fetch_historical_spp(2023, 2025)

        if len(spp_data) > 0:
            corr_matrix = compute_correlation_with_energy(as_prices, spp_data)

            if len(corr_matrix) > 0:
                corr_matrix.to_csv(tables_dir / 'as_correlation_with_energy.csv')
                logger.info("   Correlation with energy prices:")

                if 'Energy_Price' in corr_matrix.columns:
                    for idx in corr_matrix.index:
                        if idx != 'Energy_Price':
                            corr_val = corr_matrix.loc[idx, 'Energy_Price']
                            logger.info(f"     {idx} vs Energy: {corr_val:.3f}")
    except Exception as e:
        logger.warning(f"   Could not compute energy correlation: {e}")
        # Create empty correlation file
        pd.DataFrame({'Note': ['Energy correlation not computed']}).to_csv(
            tables_dir / 'as_correlation_with_energy.csv', index=False
        )

    # =========================================================================
    # 8. Compute BESS Revenue Potential
    # =========================================================================
    logger.info("\n8. Estimating BESS revenue potential...")

    revenue_potential = compute_bess_revenue_potential(as_prices, durations=[1, 4])
    revenue_potential.to_csv(tables_dir / 'as_revenue_potential.csv', index=False)

    logger.info("   Estimated Annual Revenue ($/MW):")
    for _, row in revenue_potential.iterrows():
        logger.info(f"     {row['Product']} ({row['Duration_Hours']}hr): "
                   f"${row['Annual_Revenue_$/MW']:,.0f}/yr "
                   f"(${row['Hourly_Revenue_$/MW']:.2f}/hr)")

    # =========================================================================
    # 9. Check for Locational Variations
    # =========================================================================
    logger.info("\n9. Checking for locational price variations...")

    loc_analysis = identify_locational_variations(as_prices)
    if 'note' in loc_analysis:
        logger.info(f"   {loc_analysis['note']}")
    else:
        logger.info("   Found locational variations - saving analysis")
        if 'location_stats' in loc_analysis:
            loc_analysis['location_stats'].to_csv(tables_dir / 'as_locational_variations.csv')

    # =========================================================================
    # 10. Generate Charts
    # =========================================================================
    logger.info("\n10. Generating charts...")

    try:
        create_as_price_chart(as_prices, charts_dir)
        logger.info("   Created as_prices_timeline.html")

        create_hourly_pattern_chart(hourly_patterns, charts_dir)
        logger.info("   Created as_prices_by_hour.html")

        create_monthly_trends_chart(monthly_trends, charts_dir)
        logger.info("   Created as_monthly_trends.html")

        if 'corr_matrix' in dir() and len(corr_matrix) > 0:
            create_correlation_heatmap(corr_matrix, charts_dir)
            logger.info("   Created as_energy_correlation.html")

        create_revenue_potential_chart(revenue_potential, charts_dir)
        logger.info("   Created as_revenue_potential.html")

        create_price_distribution_chart(as_prices, charts_dir)
        logger.info("   Created as_price_distributions.html")

    except Exception as e:
        logger.warning(f"   Chart generation error: {e}")

    # =========================================================================
    # Summary
    # =========================================================================
    logger.info("\n" + "=" * 60)
    logger.info("ANALYSIS COMPLETE")
    logger.info("=" * 60)

    logger.info(f"\nOutput files saved to: {output_dir}")
    logger.info("\nTables generated:")
    logger.info("  - as_prices_hourly.csv")
    logger.info("  - as_price_stats.csv")
    logger.info("  - as_price_by_hour.csv")
    logger.info("  - as_monthly_trends.csv")
    logger.info("  - as_correlation_with_energy.csv")
    logger.info("  - as_revenue_potential.csv")

    logger.info("\nCharts generated:")
    logger.info("  - as_prices_timeline.html")
    logger.info("  - as_prices_by_hour.html")
    logger.info("  - as_monthly_trends.html")
    logger.info("  - as_energy_correlation.html")
    logger.info("  - as_revenue_potential.html")
    logger.info("  - as_price_distributions.html")

    # Key findings summary
    logger.info("\n" + "-" * 60)
    logger.info("KEY FINDINGS")
    logger.info("-" * 60)

    # Highest value AS products
    if len(price_stats) > 0:
        top_product = price_stats.loc[price_stats['Mean'].idxmax()]
        logger.info(f"\nHighest avg price: {top_product['Product']} at ${top_product['Mean']:.2f}/MW")

    # Best BESS opportunity
    if len(revenue_potential) > 0:
        best_4hr = revenue_potential[revenue_potential['Duration_Hours'] == 4]
        if len(best_4hr) > 0:
            best = best_4hr.loc[best_4hr['Annual_Revenue_$/MW'].idxmax()]
            logger.info(f"Best 4hr BESS opportunity: {best['Product']} at ${best['Annual_Revenue_$/MW']:,.0f}/yr per MW")

    return as_prices, price_stats, revenue_potential


if __name__ == '__main__':
    main()
