# ERCOT Price Tracker - Design Document

## Overview

A price tracking system for the ERCOT (Electric Reliability Council of Texas) energy market, designed to identify opportunities for Battery Energy Storage Systems (BESS) deployment through arbitrage and grid stabilization analysis.

## Goals

1. **Price Monitoring**: Fetch and store Settlement Point Prices (SPP) and Locational Marginal Prices (LMP) at the most granular geographic level available
2. **Arbitrage Analysis**: Identify price spreads and patterns that indicate profitable BESS opportunities
3. **Grid Status Monitoring**: Track real-time grid conditions, especially during stress events (weather, high demand)
4. **Visualization**: Provide charts and maps showing price patterns, volatility, and opportunities
5. **Location Analysis**: Help identify suitable geographic areas for BESS installation based on price patterns

## Data Sources

### Primary: gridstatus (Open Source Library)
- **Repository**: https://github.com/gridstatus/gridstatus
- **Why**: Free, no API limits, Python-native, actively maintained
- **Data available**:
  - Settlement Point Prices (SPP) - 15-minute intervals
  - Locational Marginal Prices (LMP) - 5-minute intervals
  - Load zones, resource nodes, trading hubs
  - Grid conditions, fuel mix, system demand
  - Historical data

### ERCOT Geographic Hierarchy
1. **ERCOT System** (entire Texas grid)
2. **Weather Zones** (8 zones: Coast, East, Far West, North, North Central, South, South Central, West)
3. **Load Zones** (LZ_HOUSTON, LZ_NORTH, LZ_SOUTH, LZ_WEST)
4. **Trading Hubs** (HB_HOUSTON, HB_NORTH, HB_SOUTH, HB_WEST, HB_PAN, HB_BUSAVG)
5. **Settlement Points** (~10,000+ resource nodes - most granular)

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        User Interface                            │
│                  (CLI / Jupyter Notebooks)                       │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                      Analysis Layer                              │
│         (analysis.py, grid_status.py, charts.py)                │
│  - Arbitrage calculations    - Volatility metrics               │
│  - Price pattern detection   - Location scoring                 │
│  - Grid stress indicators    - Visualization                    │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                      Storage Layer                               │
│                       (storage.py)                               │
│  - SQLite: metadata, queries, aggregates                        │
│  - Parquet: time series data (prices, load)                     │
│  - Cache: recent API responses                                  │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                      Data Fetching Layer                         │
│                       (fetcher.py)                               │
│  - gridstatus library wrapper                                   │
│  - Retry logic with exponential backoff                         │
│  - Rate limiting compliance                                     │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                     External Data Sources                        │
│                  (ERCOT via gridstatus)                         │
└─────────────────────────────────────────────────────────────────┘
```

## Key Concepts

### BESS Arbitrage
Battery storage profits from price differentials:
- **Charge** when prices are low (or negative - Texas has negative prices!)
- **Discharge** when prices spike
- **Key metric**: Daily price spread (max - min) and frequency of extremes

### Price Volatility Indicators
- Standard deviation of prices over rolling windows
- Frequency of prices exceeding thresholds (e.g., >$100/MWh, <$0/MWh)
- Price spike duration and magnitude

### Grid Stress Indicators
- Operating reserve levels dropping
- Physical Responsive Capability (PRC) declining
- Rapid changes in fuel mix (thermal ramping)
- Price spikes across all zones simultaneously

## Data Storage Strategy    

### SQLite (metadata and queries)
- Settlement point metadata (names, types, zones)
- Fetch history (what data we have, when fetched)
- Aggregated daily/hourly statistics
- Location scoring results

### Parquet (time series)
- Raw price data partitioned by date
- Efficient columnar storage for analytics
- Easy to load into pandas for analysis

### Cache (short-term)
- Recent API responses (15-minute TTL)
- Prevents redundant fetches during development

## Configuration

All configuration in `config.py`:
- Data paths (base directory, cache location)
- Fetch intervals and limits
- Analysis parameters (thresholds, windows)
- Logging levels

No hardcoded values in source files.

## Error Handling Strategy

1. **Transient failures** (network, rate limits): Retry with exponential backoff
2. **Bad requests** (invalid parameters): Fail fast with clear error message
3. **Missing data**: Log warning, continue with available data
4. **API changes**: Version check on startup, warn if mismatch

## Testing Strategy

- **Unit tests**: Data transformations, calculations
- **Integration tests**: Actual API calls (marked slow, skipped in CI)
- **Property tests**: Output shapes, value ranges, no NaN in critical fields
- **Statistical tests**: Price patterns over synthetic data

## Future Enhancements

1. **Alerts**: Notify when price spreads exceed thresholds
2. **Forecasting**: ML models for price prediction
3. **Optimization**: Optimal charge/discharge scheduling
4. **Geographic mapping**: Visual map of Texas with price overlays
5. **Weather integration**: Correlate prices with weather data

## Decision Log

| Date | Decision | Rationale |
|------|----------|-----------|
| 2025-01-25 | Use gridstatus library | Free, no limits, well-maintained |
| 2025-01-25 | SQLite + Parquet storage | Best of both: queries + time series |
| 2025-01-25 | Start with Load Zones | Manageable scope, expand to settlement points later |
| 2025-01-25 | 15-minute default fetch | Matches SPP update frequency |
