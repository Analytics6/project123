"""Inference pipeline for test predictions."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from config import ID_COLUMN, PREDICTIONS_DIR, PREDICTIONS_FILENAME, TARGET_COLUMN
from data_loader import load_test_data
from preprocessing import build_feature_matrix
from save_load import ArtifactLoadError, load_best_model, load_preprocessor

logger = logging.getLogger(__name__)


def run_prediction(
    output_path: Path | None = None,
) -> Path:
    """
    Load preprocessor and best model, predict on application_test.csv.

    Saves predictions with SK_ID_CURR to predictions/amtcredit_predictions.csv.
    """
    try:
        preprocessor = load_preprocessor()
        model, metadata = load_best_model()
    except ArtifactLoadError as exc:
        logger.error("Prediction failed: %s", exc)
        raise

    test_df = load_test_data()
    if ID_COLUMN not in test_df.columns:
        raise ValueError(f"Test data must contain '{ID_COLUMN}'")

    logger.info("Loaded best model: %s", metadata.get("model_name", "unknown"))

    X, _, _, _ = build_feature_matrix(test_df, preprocessor=preprocessor, fit=False)
    predictions = model.predict(X)

    output = pd.DataFrame(
        {
            ID_COLUMN: test_df[ID_COLUMN].values,
            TARGET_COLUMN: predictions,
        }
    )

    out_path = output_path or (PREDICTIONS_DIR / PREDICTIONS_FILENAME)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    output.to_csv(out_path, index=False)
    logger.info("Saved %d predictions to %s", len(output), out_path)
    return out_path
