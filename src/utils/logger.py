"""
Logger utility: console and file logging.
"""

import logging
import sys
from pathlib import Path
from typing import Optional


def get_logger(name: str = "HarmoPE", log_file: Optional[str] = None, level: int = logging.INFO) -> logging.Logger:
    """Create or retrieve a logger with console (and optional file) handler.

    Args:
        name: Logger name.
        log_file: Optional path to write log to disk.
        level: Logging level.

    Returns:
        Configured logger instance.
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger  # already configured

    logger.setLevel(level)
    fmt = logging.Formatter("[%(asctime)s] %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(level)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file)
        fh.setLevel(level)
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger
