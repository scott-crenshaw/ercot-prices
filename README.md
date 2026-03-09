# ERCOT Price Tracker

A price tracking and analysis system for the ERCOT (Electric Reliability Council of Texas) energy market. Identifies arbitrage opportunities for Battery Energy Storage Systems (BESS) through price spread analysis, congestion patterns, and ancillary service market data.

Built using Claude Code.

## What It Does

- **Price Monitoring** — Fetches Settlement Point Prices (SPP) and Locational Marginal Prices (LMP) at 15-minute and 5-minute intervals via the [gridstatus](https://github.com/gridstatus/gridstatus) library
- **Arbitrage Analysis** — Identifies daily price spreads, spike frequency, and charge/discharge windows for battery storage
- **Congestion Analysis** — Tracks congestion rent patterns across ~10,000+ settlement points to find location-dependent opportunities
- **Ancillary Services** — Analyzes regulation, reserve, and responsive service markets
- **Historical Analysis** — Price pattern detection over configurable time windows
- **Visualization** — Interactive Plotly charts for price heatmaps, volatility, and spread analysis

## Architecture

```
ercot-prices/
├── src/
│   ├── fetcher.py       — gridstatus wrapper with retry and rate limiting
│   ├── analysis.py      — Price spread and arbitrage calculations
│   ├── ancillary.py     — Ancillary service market analysis
│   ├── congestion.py    — Congestion rent and node-level analysis
│   ├── historical.py    — Historical pattern detection
│   └── charts.py        — Plotly visualizations
├── config.py            — Centralized configuration (paths, thresholds, intervals)
├── logger.py            — Structured logging
├── dashboard.py         — Dashboard entry point
├── ancillary_analysis.py
├── congestion_analysis.py
├── historical_analysis.py
└── DESIGN.md            — Full design document and decision log
```

**Storage:** SQLite for metadata and aggregates, Parquet for time series data.

## Data Sources

All data via [gridstatus](https://github.com/gridstatus/gridstatus) — free, no API keys required for basic access.

| Source | Data |
|--------|------|
| ERCOT SPP | Settlement point prices (15-min) |
| ERCOT LMP | Locational marginal prices (5-min) |
| ERCOT Grid | Load, fuel mix, system demand |
| ERCOT AS | Ancillary service prices and awards |

Optional: Direct ERCOT API access requires credentials (see `.env.example`).

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env  # Optional, for direct ERCOT API access
```

## Requirements

- Python 3.10+
- Dependencies in `requirements.txt` (gridstatus, pandas, plotly, etc.)

## Built With

Python, gridstatus, pandas, Plotly, and Claude Code.
