"""
Visualization module for ERCOT price analysis.

Creates interactive charts using Plotly.
"""

import sys
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import CHART_CONFIG, BASE_DIR
from logger import get_logger

logger = get_logger(__name__)

# Output directory for charts
CHARTS_DIR = BASE_DIR / "output" / "charts"
CHARTS_DIR.mkdir(parents=True, exist_ok=True)


def save_chart(fig: go.Figure, name: str, show: bool = False) -> Path:
    """
    Save a Plotly figure to HTML and optionally PNG.

    Args:
        fig: Plotly figure to save
        name: Base filename (without extension)
        show: If True, also display the chart

    Returns:
        Path to the saved HTML file
    """
    html_path = CHARTS_DIR / f"{name}.html"
    fig.write_html(html_path)
    logger.info("Saved chart to %s", html_path)

    # Also save static image
    try:
        png_path = CHARTS_DIR / f"{name}.png"
        fig.write_image(png_path, width=1400, height=800, scale=2)
        logger.info("Saved static image to %s", png_path)
    except Exception as e:
        logger.warning("Could not save PNG (kaleido may not be installed): %s", e)

    if show:
        fig.show()

    return html_path


def chart_hourly_prices_by_zone(
    hourly_df: pd.DataFrame,
    locations: Optional[List[str]] = None,
    title: str = "Hourly Prices by Load Zone"
) -> go.Figure:
    """
    Create an interactive chart of hourly prices over time.

    Args:
        hourly_df: DataFrame with Date, Hour, Location, SPP_Mean columns
        locations: List of locations to include (default: all LZ_*)
        title: Chart title

    Returns:
        Plotly figure
    """
    logger.info("Creating hourly price chart")

    df = hourly_df.copy()

    # Filter to specified locations or load zones
    if locations:
        df = df[df['Location'].isin(locations)]
    else:
        df = df[df['Location'].str.startswith('LZ_')]

    # Create datetime index
    df['DateTime'] = pd.to_datetime(df['Date'].astype(str)) + pd.to_timedelta(df['Hour'], unit='h')

    # Pivot for plotting
    pivot = df.pivot_table(index='DateTime', columns='Location', values='SPP_Mean', aggfunc='mean')

    fig = go.Figure()

    colors = list(CHART_CONFIG.zone_colors.values())
    for i, col in enumerate(pivot.columns):
        fig.add_trace(go.Scatter(
            x=pivot.index,
            y=pivot[col],
            mode='lines',
            name=col.replace('LZ_', ''),
            line=dict(color=colors[i % len(colors)], width=1),
            hovertemplate='%{x}<br>%{y:$.2f}/MWh<extra>%{fullData.name}</extra>'
        ))

    fig.update_layout(
        title=title,
        xaxis_title="Date/Time",
        yaxis_title="Price ($/MWh)",
        hovermode='x unified',
        legend=dict(orientation='h', yanchor='bottom', y=1.02),
        height=600
    )

    return fig


def chart_daily_spreads(
    daily_df: pd.DataFrame,
    locations: Optional[List[str]] = None,
    title: str = "Daily Price Spreads by Zone"
) -> go.Figure:
    """
    Create chart showing daily price spreads over time.

    Args:
        daily_df: DataFrame from compute_daily_spreads()
        locations: List of locations to include
        title: Chart title

    Returns:
        Plotly figure
    """
    logger.info("Creating daily spreads chart")

    df = daily_df.copy()

    if locations:
        df = df[df['Location'].isin(locations)]
    else:
        df = df[df['Location'].str.startswith('LZ_')]

    fig = go.Figure()

    colors = list(CHART_CONFIG.zone_colors.values())
    for i, loc in enumerate(df['Location'].unique()):
        loc_data = df[df['Location'] == loc].sort_values('Date')
        fig.add_trace(go.Scatter(
            x=loc_data['Date'],
            y=loc_data['Daily_Spread'],
            mode='lines',
            name=loc.replace('LZ_', ''),
            line=dict(color=colors[i % len(colors)], width=1),
            hovertemplate='%{x}<br>Spread: $%{y:,.2f}/MWh<extra>%{fullData.name}</extra>'
        ))

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Daily Spread ($/MWh)",
        hovermode='x unified',
        legend=dict(orientation='h', yanchor='bottom', y=1.02),
        height=600
    )

    return fig


def chart_daily_spreads_heatmap(
    daily_df: pd.DataFrame,
    location: str = 'LZ_HOUSTON',
    title: Optional[str] = None
) -> go.Figure:
    """
    Create a heatmap of daily spreads by month and day of week.

    Args:
        daily_df: DataFrame from compute_daily_spreads()
        location: Location to analyze
        title: Chart title

    Returns:
        Plotly figure
    """
    logger.info("Creating daily spreads heatmap for %s", location)

    df = daily_df[daily_df['Location'] == location].copy()

    # Create pivot for heatmap
    df['MonthYear'] = df['Date'].dt.to_period('M').astype(str)
    df['DayName'] = df['Date'].dt.day_name()

    # Order days correctly
    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']

    pivot = df.pivot_table(
        index='DayName',
        columns='MonthYear',
        values='Daily_Spread',
        aggfunc='mean'
    )
    pivot = pivot.reindex(day_order)

    fig = go.Figure(data=go.Heatmap(
        z=pivot.values,
        x=pivot.columns,
        y=pivot.index,
        colorscale='RdYlGn_r',
        hovertemplate='%{y}, %{x}<br>Avg Spread: $%{z:,.2f}/MWh<extra></extra>'
    ))

    fig.update_layout(
        title=title or f"Average Daily Spread by Day of Week - {location}",
        xaxis_title="Month",
        yaxis_title="Day of Week",
        height=400
    )

    return fig


def chart_spike_frequency(
    spike_summary: pd.DataFrame,
    title: str = "Price Spike Frequency by Location"
) -> go.Figure:
    """
    Create a bar chart showing spike frequency by location.

    Args:
        spike_summary: DataFrame with spike counts by location
        title: Chart title

    Returns:
        Plotly figure
    """
    logger.info("Creating spike frequency chart")

    df = spike_summary.copy()
    df = df[df['Location'].str.startswith('LZ_')]
    df = df.sort_values('Count_Over_1000', ascending=True)

    fig = go.Figure()

    fig.add_trace(go.Bar(
        y=df['Location'].str.replace('LZ_', ''),
        x=df['Count_Over_1000'],
        name='>$1,000',
        orientation='h',
        marker_color='orange',
        hovertemplate='%{y}: %{x} intervals >$1,000<extra></extra>'
    ))

    fig.add_trace(go.Bar(
        y=df['Location'].str.replace('LZ_', ''),
        x=df['Count_Over_5000'],
        name='>$5,000',
        orientation='h',
        marker_color='red',
        hovertemplate='%{y}: %{x} intervals >$5,000<extra></extra>'
    ))

    fig.update_layout(
        title=title,
        xaxis_title="Number of 15-min Intervals",
        yaxis_title="Load Zone",
        barmode='group',
        height=500,
        legend=dict(orientation='h', yanchor='bottom', y=1.02)
    )

    return fig


def chart_spike_timeline(
    spikes_df: pd.DataFrame,
    title: str = "Price Spikes Over Time"
) -> go.Figure:
    """
    Create a scatter plot showing all price spikes over time.

    Args:
        spikes_df: DataFrame with individual spike events
        title: Chart title

    Returns:
        Plotly figure
    """
    logger.info("Creating spike timeline chart")

    df = spikes_df.copy()

    # Color by category
    color_map = {
        'Moderate': 'yellow',
        'High': 'orange',
        'Very High': 'red',
        'Extreme': 'darkred'
    }

    fig = go.Figure()

    for category in ['Moderate', 'High', 'Very High', 'Extreme']:
        cat_data = df[df['Spike_Category'] == category]
        if len(cat_data) > 0:
            fig.add_trace(go.Scatter(
                x=cat_data['Time'],
                y=cat_data['SPP'],
                mode='markers',
                name=category,
                marker=dict(
                    color=color_map[category],
                    size=4 if category == 'Moderate' else (6 if category == 'High' else 8),
                    opacity=0.6
                ),
                hovertemplate='%{x}<br>$%{y:,.2f}/MWh<br>%{text}<extra>%{fullData.name}</extra>',
                text=cat_data['Location']
            ))

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Price ($/MWh)",
        yaxis_type='log',
        height=600,
        legend=dict(orientation='h', yanchor='bottom', y=1.02)
    )

    return fig


def chart_spike_by_hour(
    spike_by_hour: pd.DataFrame,
    title: str = "Price Spikes by Hour of Day"
) -> go.Figure:
    """
    Create a bar chart showing spike frequency by hour.

    Args:
        spike_by_hour: DataFrame with spike counts by hour
        title: Chart title

    Returns:
        Plotly figure
    """
    logger.info("Creating spike by hour chart")

    df = spike_by_hour.copy()

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(go.Bar(
        x=df['Hour'],
        y=df['Count_Over_1000'],
        name='Intervals >$1,000',
        marker_color='orange'
    ), secondary_y=False)

    fig.add_trace(go.Bar(
        x=df['Hour'],
        y=df['Count_Over_5000'],
        name='Intervals >$5,000',
        marker_color='red'
    ), secondary_y=False)

    fig.add_trace(go.Scatter(
        x=df['Hour'],
        y=df['Max_Price'],
        name='Max Price',
        mode='lines+markers',
        line=dict(color='purple', width=2)
    ), secondary_y=True)

    fig.update_layout(
        title=title,
        xaxis_title="Hour of Day",
        height=500,
        legend=dict(orientation='h', yanchor='bottom', y=1.02),
        barmode='group'
    )
    fig.update_yaxes(title_text="Number of Intervals", secondary_y=False)
    fig.update_yaxes(title_text="Max Price ($/MWh)", secondary_y=True)

    return fig


def chart_seasonal_volatility(
    seasonal_df: pd.DataFrame,
    title: str = "Seasonal Price Volatility by Zone"
) -> go.Figure:
    """
    Create a grouped bar chart of seasonal volatility.

    Args:
        seasonal_df: DataFrame with seasonal volatility metrics
        title: Chart title

    Returns:
        Plotly figure
    """
    logger.info("Creating seasonal volatility chart")

    df = seasonal_df.copy()
    df = df[df['Location'].str.startswith('LZ_')]

    fig = px.bar(
        df,
        x='Location',
        y='Avg_Daily_Spread',
        color='Season',
        barmode='group',
        title=title,
        labels={'Avg_Daily_Spread': 'Avg Daily Spread ($/MWh)', 'Location': 'Load Zone'},
        color_discrete_map={
            'Winter': '#2E86AB',
            'Spring': '#A5BE00',
            'Summer': '#FF6B35',
            'Fall': '#F4A261'
        }
    )

    fig.update_layout(
        height=500,
        legend=dict(orientation='h', yanchor='bottom', y=1.02)
    )

    # Clean up location names
    fig.update_xaxes(ticktext=[t.replace('LZ_', '') for t in df['Location'].unique()],
                     tickvals=df['Location'].unique())

    return fig


def chart_monthly_volatility_heatmap(
    monthly_df: pd.DataFrame,
    location: str = 'LZ_HOUSTON',
    title: Optional[str] = None
) -> go.Figure:
    """
    Create a heatmap of monthly volatility over years.

    Args:
        monthly_df: DataFrame with monthly volatility metrics
        location: Location to analyze
        title: Chart title

    Returns:
        Plotly figure
    """
    logger.info("Creating monthly volatility heatmap for %s", location)

    df = monthly_df[monthly_df['Location'] == location].copy()

    # Pivot for heatmap
    pivot = df.pivot_table(index='Month', columns='Year', values='Avg_Spread', aggfunc='mean')

    month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                   'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

    fig = go.Figure(data=go.Heatmap(
        z=pivot.values,
        x=pivot.columns.astype(str),
        y=[month_names[i-1] for i in pivot.index],
        colorscale='YlOrRd',
        hovertemplate='%{y} %{x}<br>Avg Spread: $%{z:,.2f}/MWh<extra></extra>'
    ))

    fig.update_layout(
        title=title or f"Monthly Average Daily Spread - {location}",
        xaxis_title="Year",
        yaxis_title="Month",
        height=500
    )

    return fig


def chart_arbitrage_ranking(
    arbitrage_df: pd.DataFrame,
    title: str = "BESS Arbitrage Opportunity Ranking"
) -> go.Figure:
    """
    Create a chart ranking locations by arbitrage opportunity.

    Args:
        arbitrage_df: DataFrame from compute_arbitrage_opportunities()
        title: Chart title

    Returns:
        Plotly figure
    """
    logger.info("Creating arbitrage ranking chart")

    df = arbitrage_df.head(10).copy()
    df = df.sort_values('Opportunity_Score', ascending=True)

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('Opportunity Score', 'Average Daily Spread'),
        horizontal_spacing=0.15
    )

    fig.add_trace(go.Bar(
        y=df['Location'].str.replace('LZ_', ''),
        x=df['Opportunity_Score'],
        orientation='h',
        marker_color='steelblue',
        name='Opportunity Score',
        hovertemplate='%{y}<br>Score: %{x:.1f}<extra></extra>'
    ), row=1, col=1)

    fig.add_trace(go.Bar(
        y=df['Location'].str.replace('LZ_', ''),
        x=df['Avg_Daily_Spread'],
        orientation='h',
        marker_color='coral',
        name='Avg Daily Spread',
        hovertemplate='%{y}<br>$%{x:,.2f}/MWh<extra></extra>'
    ), row=1, col=2)

    fig.update_layout(
        title=title,
        height=500,
        showlegend=False
    )
    fig.update_xaxes(title_text="Score (0-100)", row=1, col=1)
    fig.update_xaxes(title_text="$/MWh", row=1, col=2)

    return fig


def create_summary_dashboard(
    hourly_df: pd.DataFrame,
    daily_spreads: pd.DataFrame,
    spike_analysis: Dict,
    volatility: Dict,
    arbitrage: pd.DataFrame
) -> go.Figure:
    """
    Create a comprehensive summary dashboard.

    Args:
        hourly_df: Hourly price data
        daily_spreads: Daily spread data
        spike_analysis: Spike analysis results
        volatility: Volatility analysis results
        arbitrage: Arbitrage rankings

    Returns:
        Plotly figure with multiple subplots
    """
    logger.info("Creating summary dashboard")

    fig = make_subplots(
        rows=3, cols=2,
        subplot_titles=(
            'Daily Price Spreads Over Time',
            'Spike Frequency by Zone',
            'Seasonal Volatility',
            'Spikes by Hour',
            'Top Arbitrage Opportunities',
            'Monthly Volatility Trend'
        ),
        specs=[
            [{"type": "scatter"}, {"type": "bar"}],
            [{"type": "bar"}, {"type": "bar"}],
            [{"type": "bar"}, {"type": "scatter"}]
        ],
        vertical_spacing=0.1,
        horizontal_spacing=0.1
    )

    # This is a placeholder - in practice you'd add all the traces
    # For now, we'll create individual charts that can be combined

    fig.update_layout(
        height=1200,
        title_text="ERCOT Price Analysis Dashboard",
        showlegend=True
    )

    return fig
