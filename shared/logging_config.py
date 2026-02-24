"""Structured logging configuration for all services."""
import logging
import sys


def setup_logging(service_name: str, level: str = "INFO") -> logging.Logger:
    """Configure structured logging for a service.

    Args:
        service_name: Name of the service (e.g., 'ingestion', 'forecast')
        level: Log level string

    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(service_name)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(getattr(logging, level.upper(), logging.INFO))
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(name)-12s | %(levelname)-7s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger
