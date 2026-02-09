"""
Logging configuration for ERCOT Price Tracker.

Provides dual logging to console (INFO) and file (DEBUG).
Must be imported and initialized before any other modules.
"""
#adding a comment for git testing
#adding a second line later

import logging
import sys
from logging.handlers import RotatingFileHandler
from typing import Optional

from config import LOG_CONFIG, LOGS_DIR


# Module-level logger cache
_loggers: dict[str, logging.Logger] = {}
_initialized: bool = False


def setup_logging() -> None:
    """
    Initialize the logging system.

    Call this once at application startup, before any logging occurs.
    Sets up both console and file handlers with appropriate levels.
    """
    global _initialized

    if _initialized:
        return

    # Ensure logs directory exists
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    # Create root logger for our application
    root_logger = logging.getLogger("ercot")
    root_logger.setLevel(logging.DEBUG)  # Capture everything, handlers filter

    # Prevent propagation to root logger (avoid duplicate logs)
    root_logger.propagate = False

    # Clear any existing handlers
    root_logger.handlers.clear()

    # Create formatter
    formatter = logging.Formatter(
        fmt=LOG_CONFIG.format_string,
        datefmt=LOG_CONFIG.date_format
    )

    # Console handler - INFO and above
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, LOG_CONFIG.console_level))
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # File handler - DEBUG and above, with rotation
    file_handler = RotatingFileHandler(
        filename=LOG_CONFIG.log_file_path,
        maxBytes=LOG_CONFIG.max_file_size_mb * 1024 * 1024,
        backupCount=LOG_CONFIG.backup_count,
        encoding="utf-8"
    )
    file_handler.setLevel(getattr(logging, LOG_CONFIG.file_level))
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

    _initialized = True

    # Log that we've started
    root_logger.info("Logging initialized - console=%s, file=%s",
                     LOG_CONFIG.console_level, LOG_CONFIG.file_level)


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger instance for a module.

    Args:
        name: Module name, typically __name__

    Returns:
        Logger instance configured as child of ercot logger

    Example:
        from logger import get_logger
        logger = get_logger(__name__)
        logger.info("Starting data fetch")
    """
    # Ensure logging is set up
    if not _initialized:
        setup_logging()

    # Normalize name to be under ercot namespace
    if not name.startswith("ercot"):
        name = f"ercot.{name}"

    # Return cached logger or create new one
    if name not in _loggers:
        _loggers[name] = logging.getLogger(name)

    return _loggers[name]


class LogContext:
    """
    Context manager for adding temporary context to log messages.

    Example:
        with LogContext(logger, operation="fetch", zone="LZ_HOUSTON"):
            logger.info("Starting")  # Will include context in DEBUG
    """

    def __init__(self, logger: logging.Logger, **context):
        self.logger = logger
        self.context = context
        self._old_factory = None

    def __enter__(self):
        # Log context at DEBUG level
        self.logger.debug("Context: %s", self.context)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is not None:
            self.logger.error(
                "Error in context %s: %s",
                self.context,
                exc_val,
                exc_info=True
            )
        return False  # Don't suppress exceptions


def log_function_call(logger: logging.Logger):
    """
    Decorator to log function entry and exit.

    Logs at DEBUG level to avoid noise in console.

    Example:
        @log_function_call(logger)
        def fetch_prices(zone: str) -> pd.DataFrame:
            ...
    """
    def decorator(func):
        def wrapper(*args, **kwargs):
            func_name = func.__name__
            logger.debug("Entering %s(args=%s, kwargs=%s)", func_name, args, kwargs)
            try:
                result = func(*args, **kwargs)
                logger.debug("Exiting %s - success", func_name)
                return result
            except Exception as e:
                logger.error("Exiting %s - error: %s", func_name, e)
                raise
        wrapper.__name__ = func_name
        wrapper.__doc__ = func.__doc__
        return wrapper
    return decorator


# Auto-initialize when module is imported
setup_logging()


if __name__ == "__main__":
    # Test logging setup
    logger = get_logger("test")

    logger.debug("This is a DEBUG message (file only)")
    logger.info("This is an INFO message (console + file)")
    logger.warning("This is a WARNING message")
    logger.error("This is an ERROR message")

    with LogContext(logger, test_context="example"):
        logger.info("Inside context")

    print(f"\nLog file location: {LOG_CONFIG.log_file_path}")
