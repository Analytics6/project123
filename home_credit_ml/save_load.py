"""Save and load model artifacts."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
from sklearn.base import BaseEstimator

from config import (
    BEST_MODEL_FILENAME,
    METADATA_FILENAME,
    MODELS_DIR,
    PREPROCESSOR_FILENAME,
)
from preprocessing import FeaturePreprocessor

logger = logging.getLogger(__name__)


class ArtifactLoadError(FileNotFoundError):
    """Raised when model artifacts are missing."""


def _ensure_models_dir(models_dir: Path | None = None) -> Path:
    directory = models_dir or MODELS_DIR
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def save_model(
    model: BaseEstimator,
    filename: str,
    models_dir: Path | None = None,
) -> Path:
    """Save a fitted model with joblib."""
    directory = _ensure_models_dir(models_dir)
    path = directory / filename
    joblib.dump(model, path)
    logger.info("Saved model to %s", path)
    return path


def load_model(
    filename: str,
    models_dir: Path | None = None,
) -> BaseEstimator:
    """Load a fitted model from disk."""
    directory = models_dir or MODELS_DIR
    path = directory / filename
    if not path.exists():
        raise ArtifactLoadError(f"Model file not found: {path}")
    model = joblib.load(path)
    logger.info("Loaded model from %s", path)
    return model


def save_preprocessor(
    preprocessor: FeaturePreprocessor,
    models_dir: Path | None = None,
) -> Path:
    """Save fitted preprocessor."""
    return save_model(preprocessor, PREPROCESSOR_FILENAME, models_dir)


def load_preprocessor(models_dir: Path | None = None) -> FeaturePreprocessor:
    """Load fitted preprocessor."""
    loaded = load_model(PREPROCESSOR_FILENAME, models_dir)
    if not isinstance(loaded, FeaturePreprocessor):
        raise TypeError("Loaded artifact is not a FeaturePreprocessor")
    return loaded


def save_metadata(
    metadata: list[dict[str, Any]],
    models_dir: Path | None = None,
) -> Path:
    """Persist model metadata as JSON."""
    directory = _ensure_models_dir(models_dir)
    path = directory / METADATA_FILENAME
    with path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)
    logger.info("Saved metadata to %s", path)
    return path


def load_metadata(models_dir: Path | None = None) -> list[dict[str, Any]]:
    """Load model metadata JSON."""
    directory = models_dir or MODELS_DIR
    path = directory / METADATA_FILENAME
    if not path.exists():
        raise ArtifactLoadError(f"Metadata file not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        metadata = json.load(file)
    logger.info("Loaded metadata from %s", path)
    return metadata


def load_best_model(models_dir: Path | None = None) -> tuple[BaseEstimator, dict[str, Any]]:
    """Load best model and its metadata entry."""
    directory = models_dir or MODELS_DIR
    model = load_model(BEST_MODEL_FILENAME, directory)
    metadata = load_metadata(directory)
    best_meta = next((m for m in metadata if m.get("is_best")), metadata[0])
    return model, best_meta
