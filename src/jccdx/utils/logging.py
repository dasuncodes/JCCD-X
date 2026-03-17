"""
Structured logging setup for JCCD-X experiments.
Logs to both console (colored) and a file.
"""

import logging
import os
import sys
from datetime import datetime


def setup_logger(name: str = "jccdx", output_dir: str = "outputs",
                 level: int = logging.INFO) -> logging.Logger:
    """
    Set up a logger that writes to stdout and to a timestamped log file.

    Args:
        name:       Logger name
        output_dir: Directory to write experiment.log into
        level:      Logging level

    Returns:
        Configured logger instance.
    """
    os.makedirs(output_dir, exist_ok=True)
    log_path = os.path.join(output_dir, "experiment.log")

    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Avoid duplicate handlers if called multiple times
    if logger.handlers:
        return logger

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(level)
    ch.setFormatter(fmt)

    # File handler
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setLevel(level)
    fh.setFormatter(fmt)

    logger.addHandler(ch)
    logger.addHandler(fh)

    return logger


def log_section(logger: logging.Logger, title: str):
    """Log a prominent section header."""
    sep = "=" * 70
    logger.info(sep)
    logger.info(f"  {title}")
    logger.info(sep)


def log_metrics(logger: logging.Logger, metrics: dict, prefix: str = ""):
    """Log a metrics dict in a readable table format."""
    for key, val in metrics.items():
        if isinstance(val, float):
            logger.info(f"  {prefix}{key:30s}: {val:.4f}")
        else:
            logger.info(f"  {prefix}{key:30s}: {val}")
