"""
shared/logger.py — Centralized colored console logger for HybridSense-V2X.
"""

import logging
import sys
from shared.config import LOG_LEVEL

# ANSI color codes
_RESET = "\033[0m"
_COLORS = {
    "DEBUG":    "\033[36m",   # cyan
    "INFO":     "\033[32m",   # green
    "WARNING":  "\033[33m",   # yellow
    "ERROR":    "\033[31m",   # red
    "CRITICAL": "\033[35m",   # magenta
}


class _ColorFormatter(logging.Formatter):
    """Logging formatter that adds ANSI color to the level name."""

    FMT = "%(asctime)s [%(levelname)-8s] %(name)s — %(message)s"
    DATE_FMT = "%H:%M:%S"

    def format(self, record: logging.LogRecord) -> str:
        """Format the log record with color."""
        color = _COLORS.get(record.levelname, _RESET)
        record.levelname = f"{color}{record.levelname}{_RESET}"
        formatter = logging.Formatter(self.FMT, datefmt=self.DATE_FMT)
        return formatter.format(record)


def get_logger(name: str) -> logging.Logger:
    """Return a named logger with colored console output."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger  # already configured
    logger.setLevel(getattr(logging, LOG_LEVEL.upper(), logging.INFO))
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(_ColorFormatter())
    logger.addHandler(handler)
    logger.propagate = False
    return logger
