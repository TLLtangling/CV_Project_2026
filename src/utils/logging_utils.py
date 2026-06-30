"""
Logging and progress utilities.
"""

import os
import sys
import logging
from datetime import datetime
from typing import Optional


def setup_logging(
    log_dir: str,
    log_level: str = "INFO",
    console: bool = True,
) -> logging.Logger:
    """
    Configure logging to both file and console.

    Args:
        log_dir: Directory for log files.
        log_level: Logging level.
        console: Whether to also log to console.

    Returns:
        Configured root logger.
    """
    os.makedirs(log_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"pipeline_{timestamp}.log")

    # Root logger
    logger = logging.getLogger("label_noise")
    logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))

    # Remove existing handlers
    logger.handlers.clear()

    # File handler
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    ))
    logger.addHandler(fh)

    # Console handler
    if console:
        ch = logging.StreamHandler(sys.stdout)
        ch.setLevel(logging.INFO)
        ch.setFormatter(logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(message)s",
            datefmt="%H:%M:%S",
        ))
        logger.addHandler(ch)

    logger.info(f"Logging to {log_file}")
    return logger


def log_system_info(logger: logging.Logger):
    """Log system and environment information."""
    import torch
    import platform

    logger.info(f"Python version: {platform.python_version()}")
    logger.info(f"Platform: {platform.platform()}")
    logger.info(f"PyTorch version: {torch.__version__}")
    logger.info(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        logger.info(f"CUDA version: {torch.version.cuda}")
        logger.info(f"GPU count: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            logger.info(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
            props = torch.cuda.get_device_properties(i)
            logger.info(f"    Memory: {props.total_memory / 1024**3:.1f} GB")
