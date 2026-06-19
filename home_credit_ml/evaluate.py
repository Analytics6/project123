"""Model evaluation metrics and comparison tables."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

logger = logging.getLogger(__name__)


def compute_metrics(y_true: Any, y_pred: Any) -> dict[str, float]:
    """Compute R², MAE, and RMSE."""
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {"r2": r2, "mae": mae, "rmse": rmse}


def evaluate_model(
    model: BaseEstimator,
    X_test: Any,
    y_test: Any,
) -> dict[str, float]:
    """Evaluate a fitted model on held-out data."""
    y_pred = model.predict(X_test)
    metrics = compute_metrics(y_test, y_pred)
    logger.info(
        "Evaluation -> R2: %.4f, MAE: %.2f, RMSE: %.2f",
        metrics["r2"],
        metrics["mae"],
        metrics["rmse"],
    )
    return metrics


def build_comparison_table(results: list[dict[str, Any]]) -> pd.DataFrame:
    """Build a comparison DataFrame sorted by R² descending."""
    df = pd.DataFrame(results)
    if df.empty:
        return df
    sort_cols = [c for c in ["R²", "r2"] if c in df.columns]
    key = sort_cols[0] if sort_cols else df.columns[0]
    ascending = False if key in {"R²", "r2"} else True
    df = df.sort_values(key, ascending=ascending).reset_index(drop=True)
    logger.info("Built comparison table with %d models", len(df))
    return df
