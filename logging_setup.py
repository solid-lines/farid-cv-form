"""Shared logging setup for the RI offline reader."""

from __future__ import annotations

import logging
import os
from pathlib import Path

_CONFIGURED = False
PACKAGE_LOGGER = "evaluation"


def mask_secret(value: str | None) -> str:
    if not value:
        return "(unset)"
    if len(value) <= 8:
        return "***"
    return f"{value[:6]}…{value[-4:]}"


def setup_logging(name: str | None = None) -> logging.Logger:
    """Configure package logging once; return a named logger under ``evaluation``.

    Env:
      LOG_LEVEL — DEBUG, INFO (default), WARNING, ERROR
      LOG_FILE  — optional path; relative paths go under this package dir
    """
    global _CONFIGURED

    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)

    package = logging.getLogger(PACKAGE_LOGGER)
    if not _CONFIGURED:
        package.handlers.clear()
        package.setLevel(level)
        package.propagate = False

        formatter = logging.Formatter(
            fmt="%(asctime)s %(levelname)s [%(name)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        console = logging.StreamHandler()
        console.setFormatter(formatter)
        package.addHandler(console)

        log_file = os.getenv("LOG_FILE", "").strip()
        if log_file:
            path = Path(log_file)
            if not path.is_absolute():
                path = Path(__file__).resolve().parent / path
            path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(path, encoding="utf-8")
            file_handler.setFormatter(formatter)
            package.addHandler(file_handler)

        _CONFIGURED = True

    if not name:
        return package

    # Keep hierarchy under evaluation.* so package handlers apply.
    short = name.rsplit(".", 1)[-1]
    return logging.getLogger(f"{PACKAGE_LOGGER}.{short}")
