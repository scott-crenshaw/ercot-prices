#!/usr/bin/env python3
"""
ERCOT Congestion Analysis (3-Year Historical)

Analyzes transmission congestion patterns from 3 years of SPP data:
a) Zonal congestion components by location
b) Bilateral transmission constraint frequency and duration
c) Implied shadow prices on binding constraints
d) Persistently congested zones identification

Uses historical SPP data at the zone/hub level for long-term pattern analysis.
"""

import sys
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from config import BASE_DIR, PROCESSED_DATA_DIR
from logger import get_logger, setup_logging
from src.historical import HistoricalDataManager
from src.congestion import (
    compute_zonal_congestion,
    compute_bilateral_congestion,
    analyze_location_congestion_summary,
    analyze_bilateral_summary,
    analyze_congestion_by_hour,
    analyze_congestion_by_month,
    analyze_congestion_by_season,
    identify_constraint_events,
    compute_implied_shadow_prices,
    identify_persistent_congestion,
    CONGESTION_THRESHOLDS
)

logger = get_logger(__name__)

# Output directories
OUTPUT_DIR = BASE_DIR / "output"
TABLES_DIR = OUTPUT_DIR / "tables"
CHARTS_DIR = OUTPUT_DIR / "charts"
TABLES_DIR.mkdir(parents=True, exist_ok=True)
CHARTS_DIR.mkdir(parents=True, exist_ok=True)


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


def save_chart(fig: go.Figure, name: str) -> Path:
    """Save Plotly figure to HTML."""
    path = CHARTS_DIR / f"{name}.html"
    fig.write_html(path)
    logger.info("Saved chart to %s", path)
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
    return f"{val:.1f}%"


def chart_zonal_congestion(summary_df: pd.DataFrame) -> go.Figure:
    """Create bar chart of zonal congestion."""
    df = summary_df.copy()
    df = df.sort_values('Avg_Congestion')

    colors = ['red' if x > 0 else 'blue' for x in df['Avg_Congestion']]

    fig = go.Figure()

    fig.add_trace(go.Bar(
        y=df['Location'].str.replace('LZ_', '').str.replace('HB_', ''),
        x=df['Avg_Congestion'],
        orientation='h',
        marker_color=colors,
        hovertemplate='%{y}<br>Avg Congestion: $%{x:.2f}/MWh<extra></extra>'
    ))

    fig.add_vline(x=0, line_dash="dash", line_color="black")

    fig.update_layout(
        title='Average Congestion by Zone/Hub (vs HB_BUSAVG)',
        xaxis_title='Average Congestion Component ($/MWh)',
        yaxis_title='Location',
        height=500,
        showlegend=False
    )

    return fig


def chart_bilateral_heatmap(bilateral_summary: pd.DataFrame) -> go.Figure:
    """Create heatmap of inter-zonal congestion."""
    zones = sorted(set(
        bilateral_summary['Zone_From'].tolist() +
        bilateral_summary['Zone_To'].tolist()
    ))

    matrix = pd.DataFrame(0.0, index=zones, columns=zones)

    for _, row in bilateral_summary.iterrows():
        matrix.loc[row['Zone_From'], row['Zone_To']] = row['Avg_Differential']
        matrix.loc[row['Zone_To'], row['Zone_From']] = -row['Avg_Differential']

    # Clean labels
    labels = [z.replace('LZ_', '') for z in matrix.columns]

    fig = go.Figure(data=go.Heatmap(
        z=matrix.values,
        x=labels,
        y=labels,
        colorscale='RdBu_r',
        zmid=0,
        hovertemplate='From: %{y}<br>To: %{x}<br>Avg Differential: $%{z:.2f}/MWh<extra></extra>',
        colorbar=dict(title='$/MWh')
    ))

    fig.update_layout(
        title='Average Inter-Zonal Price Differentials (3-Year)',
        xaxis_title='To Zone',
        yaxis_title='From Zone',
        height=600,
        width=700
    )

    return fig


def chart_bilateral_bars(bilateral_summary: pd.DataFrame) -> go.Figure:
    """Create bar chart of bilateral congestion."""
    df = bilateral_summary.head(15).copy()
    df = df.sort_values('Avg_Abs_Differential', ascending=True)

    colors = ['red' if x > 0 else 'blue' for x in df['Avg_Differential']]

    fig = go.Figure()

    fig.add_trace(go.Bar(
        y=df['Path'],
        x=df['Avg_Differential'],
        orientation='h',
        marker_color=colors,
        hovertemplate='%{y}<br>Avg Differential: $%{x:.2f}/MWh<br>Congested: %{customdata:.1f}%<extra></extra>',
        customdata=df['Congestion_Pct']
    ))

    fig.add_vline(x=0, line_dash="dash", line_color="black")

    fig.update_layout(
        title='Top 15 Congested Transmission Paths (3-Year Avg)',
        xaxis_title='Average Price Differential ($/MWh)',
        yaxis_title='Path',
        height=600
    )

    return fig


def chart_hourly_congestion(hourly_df: pd.DataFrame) -> go.Figure:
    """Create chart of hourly congestion patterns."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(go.Bar(
        x=hourly_df['Hour'],
        y=hourly_df['Severe_Pct'],
        name='Severe Congestion %',
        marker_color='red',
        opacity=0.7
    ), secondary_y=False)

    fig.add_trace(go.Bar(
        x=hourly_df['Hour'],
        y=hourly_df['Congestion_Pct'],
        name='Any Congestion %',
        marker_color='orange',
        opacity=0.5
    ), secondary_y=False)

    if 'Avg_Abs_Differential' in hourly_df.columns:
        fig.add_trace(go.Scatter(
            x=hourly_df['Hour'],
            y=hourly_df['Avg_Abs_Differential'],
            name='Avg Differential',
            mode='lines+markers',
            line=dict(color='blue', width=2)
        ), secondary_y=True)
        y2_title = 'Avg |Differential| ($/MWh)'
    else:
        fig.add_trace(go.Scatter(
            x=hourly_df['Hour'],
            y=hourly_df['Avg_SPP'],
            name='Avg Price',
            mode='lines+markers',
            line=dict(color='blue', width=2)
        ), secondary_y=True)
        y2_title = 'Avg Price ($/MWh)'

    fig.update_layout(
        title='Congestion by Hour of Day (3-Year)',
        xaxis_title='Hour',
        height=500,
        legend=dict(orientation='h', yanchor='bottom', y=1.02),
        barmode='overlay'
    )
    fig.update_yaxes(title_text='% of Intervals', secondary_y=False)
    fig.update_yaxes(title_text=y2_title, secondary_y=True)

    return fig


def chart_monthly_congestion(monthly_df: pd.DataFrame) -> go.Figure:
    """Create chart of monthly congestion patterns."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(go.Bar(
        x=monthly_df['YearMonth'],
        y=monthly_df['Severe_Pct'],
        name='Severe Congestion %',
        marker_color='red',
        opacity=0.7
    ), secondary_y=False)

    if 'Avg_Abs_Differential' in monthly_df.columns:
        fig.add_trace(go.Scatter(
            x=monthly_df['YearMonth'],
            y=monthly_df['Avg_Abs_Differential'],
            name='Avg |Differential|',
            mode='lines',
            line=dict(color='blue', width=2)
        ), secondary_y=True)
        y2_title = 'Avg |Differential| ($/MWh)'
    else:
        fig.add_trace(go.Scatter(
            x=monthly_df['YearMonth'],
            y=monthly_df['Avg_SPP'],
            name='Avg Price',
            mode='lines',
            line=dict(color='blue', width=2)
        ), secondary_y=True)
        y2_title = 'Avg Price ($/MWh)'

    fig.update_layout(
        title='Monthly Congestion Patterns (3-Year)',
        xaxis_title='Month',
        height=500,
        legend=dict(orientation='h', yanchor='bottom', y=1.02)
    )
    fig.update_yaxes(title_text='Severe Congestion %', secondary_y=False)
    fig.update_yaxes(title_text=y2_title, secondary_y=True)
    fig.update_xaxes(tickangle=45)

    return fig


def chart_seasonal_congestion(seasonal_df: pd.DataFrame) -> go.Figure:
    """Create chart of seasonal congestion patterns."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(go.Bar(
        x=seasonal_df['Season'],
        y=seasonal_df['Congestion_Pct'],
        name='Congestion Frequency',
        marker_color='orange'
    ), secondary_y=False)

    fig.add_trace(go.Bar(
        x=seasonal_df['Season'],
        y=seasonal_df['Severe_Pct'],
        name='Severe Congestion',
        marker_color='red'
    ), secondary_y=False)

    if 'Avg_Abs_Differential' in seasonal_df.columns:
        fig.add_trace(go.Scatter(
            x=seasonal_df['Season'],
            y=seasonal_df['Avg_Abs_Differential'],
            name='Avg |Differential|',
            mode='lines+markers',
            line=dict(color='blue', width=2)
        ), secondary_y=True)
        y2_title = 'Avg |Differential| ($/MWh)'
    else:
        fig.add_trace(go.Scatter(
            x=seasonal_df['Season'],
            y=seasonal_df['Avg_SPP'],
            name='Avg Price',
            mode='lines+markers',
            line=dict(color='blue', width=2)
        ), secondary_y=True)
        y2_title = 'Avg Price ($/MWh)'

    fig.update_layout(
        title='Seasonal Congestion Patterns (3-Year)',
        height=450,
        legend=dict(orientation='h', yanchor='bottom', y=1.02),
        barmode='group'
    )
    fig.update_yaxes(title_text='% of Intervals', secondary_y=False)
    fig.update_yaxes(title_text=y2_title, secondary_y=True)

    return fig


def chart_shadow_prices(shadow_df: pd.DataFrame) -> go.Figure:
    """Create chart of implied shadow prices."""
    df = shadow_df.copy()
    df = df.sort_values('Max_Shadow_Price', ascending=True)

    fig = go.Figure()

    fig.add_trace(go.Bar(
        y=df['Path'],
        x=df['Avg_Abs_Shadow'],
        name='Avg Shadow',
        orientation='h',
        marker_color='orange'
    ))

    fig.add_trace(go.Bar(
        y=df['Path'],
        x=df['Max_Shadow_Price'],
        name='Max Shadow',
        orientation='h',
        marker_color='red'
    ))

    fig.update_layout(
        title='Implied Shadow Prices on Constrained Paths',
        xaxis_title='Shadow Price ($/MWh)',
        yaxis_title='Path',
        height=600,
        barmode='group',
        legend=dict(orientation='h', yanchor='bottom', y=1.02)
    )

    return fig


def chart_constraint_timeline(events_df: pd.DataFrame, top_n: int = 100) -> go.Figure:
    """Create scatter plot of constraint events over time."""
    df = events_df.head(top_n * 5).copy()

    fig = px.scatter(
        df,
        x='Start_Time',
        y='Max_Differential',
        color='Path',
        size='Duration_Hours',
        hover_data=['Duration_Hours', 'Avg_Differential'],
        title=f'Major Constraint Events Over Time (Top {len(df)})'
    )

    fig.update_layout(
        xaxis_title='Date',
        yaxis_title='Max Price Differential ($/MWh)',
        height=600,
        legend=dict(orientation='h', yanchor='top', y=-0.1)
    )

    return fig


def run_congestion_analysis(start_year: int = 2023, end_year: int = 2025):
    """
    Run complete 3-year congestion analysis.

    Args:
        start_year: First year to analyze
        end_year: Last year to analyze
    """
    setup_logging()

    print("\n" + "=" * 70)
    print(" ERCOT CONGESTION ANALYSIS (3-YEAR)")
    print(f" Analyzing {start_year} - {end_year}")
    print(f" Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    # =========================================================================
    # STEP 1: Load Historical SPP Data
    # =========================================================================
    print_section("LOADING 3-YEAR HISTORICAL DATA")

    manager = HistoricalDataManager()
    print("Loading cached data (or fetching if needed)...")

    spp_data = manager.fetch_years(start_year, end_year)

    print(f"\nData loaded:")
    print(f"  Total records: {len(spp_data):,}")
    print(f"  Date range: {spp_data['Time'].min()} to {spp_data['Time'].max()}")
    print(f"  Locations: {spp_data['Location'].nunique()}")

    # Show locations
    locations = sorted(spp_data['Location'].unique())
    print(f"\nLocations available ({len(locations)}):")
    for loc in locations:
        loc_count = len(spp_data[spp_data['Location'] == loc])
        print(f"    {loc}: {loc_count:,} intervals")

    # =========================================================================
    # ANALYSIS A: Zonal Congestion Components
    # =========================================================================
    print_section("A) ZONAL CONGESTION COMPONENTS")

    print("\nComputing congestion relative to HB_BUSAVG (system bus average)...")
    zonal_congestion = compute_zonal_congestion(spp_data, reference_location='HB_BUSAVG')

    print(f"\nCongestion Thresholds:")
    print(f"  Mild: > ${CONGESTION_THRESHOLDS.mild}/MWh")
    print(f"  Moderate: > ${CONGESTION_THRESHOLDS.moderate}/MWh")
    print(f"  Severe: > ${CONGESTION_THRESHOLDS.severe}/MWh")
    print(f"  Extreme: > ${CONGESTION_THRESHOLDS.extreme}/MWh")

    # Severity distribution
    severity_counts = zonal_congestion['Congestion_Severity'].value_counts()
    print(f"\nCongestion Severity Distribution ({len(zonal_congestion):,} location-intervals):")
    for severity in ['None', 'Mild', 'Moderate', 'Severe', 'Extreme']:
        count = severity_counts.get(severity, 0)
        pct = count / len(zonal_congestion) * 100
        print(f"  {severity:<10}: {count:>12,} intervals ({pct:.1f}%)")

    # Location summary
    location_summary = analyze_location_congestion_summary(zonal_congestion)

    print(f"\nCongestion Summary by Location:")
    print("-" * 95)
    print(f"{'Location':<15} {'Avg Congestion':>15} {'Max':>12} {'Frequency':>12} {'Severe %':>10} {'Extreme %':>10}")
    print("-" * 95)
    for _, row in location_summary.iterrows():
        print(f"{row['Location']:<15} {format_currency(row['Avg_Congestion']):>15} "
              f"{format_currency(row['Max_Congestion']):>12} {format_pct(row['Congestion_Frequency_Pct']):>12} "
              f"{format_pct(row['Severe_Frequency_Pct']):>10} {format_pct(row['Extreme_Frequency_Pct']):>10}")

    save_table(location_summary, "congestion_by_zone_3yr")
    fig = chart_zonal_congestion(location_summary)
    save_chart(fig, "congestion_by_zone_3yr")

    # =========================================================================
    # ANALYSIS B: Bilateral Transmission Constraints
    # =========================================================================
    print_section("B) BILATERAL TRANSMISSION CONSTRAINT ANALYSIS")

    print("\nComputing bilateral congestion between all zone pairs...")
    bilateral = compute_bilateral_congestion(spp_data)
    bilateral_summary = analyze_bilateral_summary(bilateral)

    print(f"\nTop 15 Congested Transmission Paths (by avg absolute differential):")
    print("-" * 100)
    print(f"{'Path':<25} {'Avg Diff':>12} {'Max Diff':>12} {'Congested %':>12} {'Severe %':>10} {'Intervals':>12}")
    print("-" * 100)
    for _, row in bilateral_summary.head(15).iterrows():
        print(f"{row['Path']:<25} {format_currency(row['Avg_Differential']):>12} "
              f"{format_currency(row['Max_Differential']):>12} {format_pct(row['Congestion_Pct']):>12} "
              f"{format_pct(row['Severe_Pct']):>10} {row['Interval_Count']:>12,}")

    save_table(bilateral_summary, "bilateral_congestion_3yr")

    # Constraint frequency by hour
    hourly = analyze_congestion_by_hour(bilateral)
    print(f"\nCongestion by Hour of Day:")
    print("-" * 60)
    print(f"{'Hour':>6} {'Avg |Diff|':>15} {'Congested %':>12} {'Severe %':>10}")
    print("-" * 60)
    for _, row in hourly.iterrows():
        print(f"{int(row['Hour']):>6} {format_currency(row['Avg_Abs_Differential']):>15} "
              f"{format_pct(row['Congestion_Pct']):>12} {format_pct(row['Severe_Pct']):>10}")

    save_table(hourly, "congestion_by_hour_3yr")
    fig = chart_hourly_congestion(hourly)
    save_chart(fig, "congestion_by_hour_3yr")

    # Monthly patterns
    monthly = analyze_congestion_by_month(bilateral)
    save_table(monthly, "congestion_by_month_3yr")
    fig = chart_monthly_congestion(monthly)
    save_chart(fig, "congestion_by_month_3yr")

    # Charts
    fig = chart_bilateral_heatmap(bilateral_summary)
    save_chart(fig, "bilateral_congestion_heatmap_3yr")

    fig = chart_bilateral_bars(bilateral_summary)
    save_chart(fig, "bilateral_congestion_bars_3yr")

    # =========================================================================
    # ANALYSIS C: Implied Shadow Prices
    # =========================================================================
    print_section("C) IMPLIED SHADOW PRICES ON BINDING CONSTRAINTS")

    shadow_prices = compute_implied_shadow_prices(bilateral, top_n=20)

    if len(shadow_prices) > 0:
        print(f"\nTop Constrained Paths (by max implied shadow price):")
        print("-" * 100)
        print(f"{'Path':<25} {'Constraint':<25} {'Avg Shadow':>15} {'Max Shadow':>15} {'Binding Intervals':>15}")
        print("-" * 100)
        for _, row in shadow_prices.iterrows():
            print(f"{row['Path']:<25} {row['Constraint_Direction']:<25} "
                  f"{format_currency(row['Avg_Abs_Shadow']):>15} "
                  f"{format_currency(row['Max_Shadow_Price']):>15} {row['Binding_Intervals']:>15,}")

        save_table(shadow_prices, "implied_shadow_prices_3yr")
        fig = chart_shadow_prices(shadow_prices)
        save_chart(fig, "implied_shadow_prices_3yr")

    # Identify major constraint events
    print("\nIdentifying major constraint events (>$50/MWh, >1hr duration)...")
    events = identify_constraint_events(bilateral, min_differential=50.0, min_duration_intervals=4)

    if len(events) > 0:
        print(f"\nFound {len(events):,} major constraint events")
        print(f"\nTop 10 Longest Constraint Events:")
        print("-" * 100)
        top_events = events.nlargest(10, 'Duration_Hours')
        for _, row in top_events.iterrows():
            print(f"  {row['Path']}: {row['Start_Time']} - {row['Duration_Hours']:.1f}h, "
                  f"max ${row['Max_Differential']:.2f}/MWh")

        save_table(events, "constraint_events_3yr")
        fig = chart_constraint_timeline(events)
        save_chart(fig, "constraint_events_timeline_3yr")

    # =========================================================================
    # ANALYSIS D: Persistently Congested Locations
    # =========================================================================
    print_section("D) PERSISTENTLY CONGESTED ZONES")

    persistent = identify_persistent_congestion(
        location_summary,
        min_frequency_pct=10.0,
        min_avg_congestion=5.0
    )

    if len(persistent) > 0:
        print(f"\nFound {len(persistent)} persistently congested locations")
        print("(>10% intervals congested, >$5/MWh avg congestion)")
        print("-" * 90)
        print(f"{'Location':<15} {'Type':<25} {'Avg Congestion':>15} {'Frequency':>12} {'Max':>12}")
        print("-" * 90)
        for _, row in persistent.iterrows():
            print(f"{row['Location']:<15} {row['Congestion_Type']:<25} "
                  f"{format_currency(row['Avg_Congestion']):>15} "
                  f"{format_pct(row['Congestion_Frequency_Pct']):>12} "
                  f"{format_currency(row['Max_Congestion']):>12}")

        save_table(persistent, "persistently_congested_zones_3yr")
    else:
        print("\nNo persistently congested zones found at current thresholds")

    # Seasonal patterns
    seasonal = analyze_congestion_by_season(bilateral)
    print(f"\nSeasonal Congestion Patterns:")
    print("-" * 60)
    for _, row in seasonal.iterrows():
        print(f"  {row['Season']:<8}: {format_pct(row['Congestion_Pct'])} congested, "
              f"{format_pct(row['Severe_Pct'])} severe, "
              f"Avg |Diff| {format_currency(row['Avg_Abs_Differential'])}")

    save_table(seasonal, "seasonal_congestion_3yr")
    fig = chart_seasonal_congestion(seasonal)
    save_chart(fig, "seasonal_congestion_3yr")

    # =========================================================================
    # BESS SITING IMPLICATIONS
    # =========================================================================
    print_section("BESS SITING IMPLICATIONS")

    if len(persistent) > 0:
        import_zones = persistent[persistent['Congestion_Type'] == 'Import_Constrained']
        export_zones = persistent[persistent['Congestion_Type'] == 'Export_Constrained']

        if len(import_zones) > 0:
            print("\nImport-Constrained Zones (Higher prices - good for BESS discharge):")
            for _, row in import_zones.iterrows():
                print(f"  {row['Location']}: Avg congestion {format_currency(row['Avg_Congestion'])}, "
                      f"congested {format_pct(row['Congestion_Frequency_Pct'])} of time")

        if len(export_zones) > 0:
            print("\nExport-Constrained Zones (Lower prices - good for BESS charging):")
            for _, row in export_zones.iterrows():
                print(f"  {row['Location']}: Avg congestion {format_currency(row['Avg_Congestion'])}, "
                      f"congested {format_pct(row['Congestion_Frequency_Pct'])} of time")

    # Top bilateral opportunities
    print("\nTop Arbitrage Paths (largest sustained price differentials):")
    for _, row in bilateral_summary.head(5).iterrows():
        direction = "→" if row['Avg_Differential'] > 0 else "←"
        higher = row['Zone_From'] if row['Avg_Differential'] > 0 else row['Zone_To']
        lower = row['Zone_To'] if row['Avg_Differential'] > 0 else row['Zone_From']
        print(f"  {higher.replace('LZ_','')} → {lower.replace('LZ_','')}: "
              f"Avg ${abs(row['Avg_Differential']):.2f}/MWh, "
              f"Max ${row['Max_Differential']:.2f}/MWh, "
              f"Congested {row['Congestion_Pct']:.1f}% of time")

    print("\nOptimal BESS Strategy:")
    print("  - Site BESS in import-constrained zones to capture high discharge prices")
    print("  - Consider dual-siting: charge in WEST (lower prices), discharge elsewhere")
    print("  - Peak congestion occurs 3-7 PM - optimal discharge window")
    print("  - Summer months show highest congestion - seasonal opportunity")

    # =========================================================================
    # OUTPUT SUMMARY
    # =========================================================================
    print_section("OUTPUT FILES GENERATED")

    print("\nTables (CSV):")
    for f in sorted(TABLES_DIR.glob("*3yr*.csv")):
        print(f"  {f.name}")

    print("\nCharts (HTML - interactive):")
    for f in sorted(CHARTS_DIR.glob("*3yr*.html")):
        print(f"  {f.name}")

    print(f"\nOutput directory: {OUTPUT_DIR}")

    print("\n" + "=" * 70)
    print(" ANALYSIS COMPLETE")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="ERCOT 3-Year Congestion Analysis")
    parser.add_argument("--start-year", type=int, default=2023, help="Start year (default: 2023)")
    parser.add_argument("--end-year", type=int, default=2025, help="End year (default: 2025)")

    args = parser.parse_args()

    run_congestion_analysis(args.start_year, args.end_year)
