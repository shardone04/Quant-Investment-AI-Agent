"""
Structured logger for Quant Agent pipeline.
Uses loguru with Rich formatting + file rotation.
"""
import sys
from pathlib import Path
from loguru import logger
from rich.logging import RichHandler
import logging

from config.settings import LOGS_DIR


def setup_logger(name: str = "quant_agent", level: str = "INFO") -> "logger":
    """Configure and return a named logger instance."""

    logger.remove()  # Remove default handler

    # ── Console (Rich) ────────────────────────────────────────────────────────
    logger.add(
        sys.stdout,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
               "<level>{level: <8}</level> | "
               "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
               "<level>{message}</level>",
        level=level,
        colorize=True,
    )

    # ── Rotating File ─────────────────────────────────────────────────────────
    log_file = LOGS_DIR / f"{name}.log"
    logger.add(
        str(log_file),
        rotation="100 MB",
        retention="30 days",
        compression="gz",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
        level="DEBUG",
        enqueue=True,   # Thread-safe
    )

    # ── Error-only file ───────────────────────────────────────────────────────
    error_file = LOGS_DIR / f"{name}_errors.log"
    logger.add(
        str(error_file),
        rotation="50 MB",
        retention="90 days",
        level="ERROR",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}\n{exception}",
    )

    logger.info(f"Logger initialized → {log_file}")
    return logger


# Module-level logger
log = setup_logger()
