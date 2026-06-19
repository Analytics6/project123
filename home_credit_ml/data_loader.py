"""Data loading utilities for train and test CSV files."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from config import TEST_PATH, TRAIN_PATH

logger = logging.getLogger(__name__)


class DataLoadError(FileNotFoundError):
    """Raised when required CSV files are missing."""


def _load_csv(path: Path, label: str) -> pd.DataFrame:
    """Load a CSV file with validation."""
    if not path.exists():
        raise DataLoadError(f"{label} not found at: {path}")
    logger.info("Loading %s from %s", label, path)
    df = pd.read_csv(path)
    logger.info("%s shape: %s", label, df.shape)
    return df


def load_train_data(path: Path | None = None) -> pd.DataFrame:
    """Load the training dataset."""
    return _load_csv(path or TRAIN_PATH, "training data")


def load_test_data(path: Path | None = None) -> pd.DataFrame:
    """Load the test dataset."""
    return _load_csv(path or TEST_PATH, "test data")
