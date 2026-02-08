"""
Configuration for ERCOT Price Tracker.

All configurable values in one place. No hardcoded values in source files.
"""

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional


# =============================================================================
# Path Configuration
# =============================================================================

# Base project directory
BASE_DIR = Path(__file__).parent.resolve()

# Data directories
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
CACHE_DIR = DATA_DIR / "cache"

# Logs directory
LOGS_DIR = BASE_DIR / "logs"

# Ensure directories exist
for dir_path in [RAW_DATA_DIR, PROCESSED_DATA_DIR, CACHE_DIR, LOGS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)


# =============================================================================
# Database Configuration
# =============================================================================

# SQLite database for metadata and aggregates
SQLITE_DB_PATH = DATA_DIR / "ercot.db"


# =============================================================================
# API Configuration
# =============================================================================

@dataclass
class APIConfig:
    """Configuration for external API calls."""

    # Retry settings
    max_retries: int = 3
    base_delay_seconds: float = 1.0
    max_delay_seconds: float = 60.0
    exponential_base: float = 2.0

    # Rate limiting
    requests_per_minute: int = 30

    # Timeout
    request_timeout_seconds: int = 30

    # Cache TTL (seconds)
    cache_ttl_seconds: int = 900  # 15 minutes


API_CONFIG = APIConfig()


# =============================================================================
# Data Fetching Configuration
# =============================================================================

@dataclass
class FetchConfig:
    """Configuration for data fetching behavior."""

    # Default fetch interval (seconds)
    fetch_interval_seconds: int = 900  # 15 minutes (matches SPP updates)

    # How far back to fetch on initial load (days)
    initial_history_days: int = 7

    # Maximum days to fetch in a single request
    max_days_per_request: int = 1

    # ERCOT regions to track
    # Load zones are the primary trading regions
    load_zones: list = field(default_factory=lambda: [
        "LZ_HOUSTON",
        "LZ_NORTH",
        "LZ_SOUTH",
        "LZ_WEST",
    ])

    # Trading hubs
    trading_hubs: list = field(default_factory=lambda: [
        "HB_HOUSTON",
        "HB_NORTH",
        "HB_SOUTH",
        "HB_WEST",
        "HB_BUSAVG",  # Bus average (system-wide proxy)
    ])


FETCH_CONFIG = FetchConfig()


# =============================================================================
# Analysis Configuration
# =============================================================================

@dataclass
class AnalysisConfig:
    """Configuration for price analysis."""

    # Price thresholds ($/MWh)
    high_price_threshold: float = 100.0
    very_high_price_threshold: float = 500.0
    negative_price_threshold: float = 0.0

    # Volatility calculation windows (hours)
    volatility_window_hours: int = 24

    # Arbitrage analysis
    min_profitable_spread: float = 20.0  # Minimum $/MWh spread to flag

    # Rolling statistics windows
    rolling_windows_hours: list = field(default_factory=lambda: [1, 4, 24, 168])  # 1h, 4h, 1d, 1w


ANALYSIS_CONFIG = AnalysisConfig()


# =============================================================================
# Logging Configuration
# =============================================================================

@dataclass
class LogConfig:
    """Configuration for logging."""

    # Log levels
    console_level: str = "INFO"
    file_level: str = "DEBUG"

    # Log file settings
    log_file_name: str = "ercot_tracker.log"
    max_file_size_mb: int = 10
    backup_count: int = 5

    # Log format
    format_string: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    date_format: str = "%Y-%m-%d %H:%M:%S"

    @property
    def log_file_path(self) -> Path:
        return LOGS_DIR / self.log_file_name


LOG_CONFIG = LogConfig()


# =============================================================================
# Visualization Configuration
# =============================================================================

@dataclass
class ChartConfig:
    """Configuration for charts and visualizations."""

    # Default figure size (width, height in inches)
    figure_size: tuple = (12, 6)

    # Color scheme for zones
    zone_colors: dict = field(default_factory=lambda: {
        "LZ_HOUSTON": "#e41a1c",
        "LZ_NORTH": "#377eb8",
        "LZ_SOUTH": "#4daf4a",
        "LZ_WEST": "#984ea3",
        "HB_BUSAVG": "#ff7f00",
    })

    # Price color scale
    price_cmap: str = "RdYlGn_r"  # Red=high, Green=low

    # Output format
    default_format: str = "html"  # For plotly interactive charts
    static_format: str = "png"
    dpi: int = 150


CHART_CONFIG = ChartConfig()


# =============================================================================
# Environment Overrides
# =============================================================================

def _get_env_override(key: str, default: Optional[str] = None) -> Optional[str]:
    """Get environment variable with optional default."""
    return os.environ.get(f"ERCOT_{key}", default)


# Allow environment overrides for key settings
if _env_console_level := _get_env_override("LOG_LEVEL_CONSOLE"):
    LOG_CONFIG.console_level = _env_console_level

if _env_file_level := _get_env_override("LOG_LEVEL_FILE"):
    LOG_CONFIG.file_level = _env_file_level

if _env_fetch_interval := _get_env_override("FETCH_INTERVAL"):
    FETCH_CONFIG.fetch_interval_seconds = int(_env_fetch_interval)
