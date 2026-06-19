"""End-to-end training pipeline orchestration."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import (
    COMPARISON_FILENAME,
    CV_FOLDS,
    ID_COLUMN,
    MODEL_FILENAMES,
    MODELS_DIR,
    OUTPUTS_DIR,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)
from data_loader import load_train_data
from eda import run_full_eda
from evaluate import build_comparison_table, evaluate_model
from models import get_models
from preprocessing import build_feature_matrix
from save_load import save_metadata, save_model, save_preprocessor
from train import train_with_grid_search

logger = logging.getLogger(__name__)


def run_training_pipeline(run_eda: bool = False) -> dict[str, Any]:
    """
    Execute the full training workflow.

    Loads data, preprocesses features, trains all models with GridSearchCV,
    evaluates on a held-out test set, and saves artifacts.
    """
    df = load_train_data()

    if run_eda:
        run_full_eda(df, OUTPUTS_DIR)

    # Keep rows with non-null target; imputation handles feature missingness
    train_df = df.dropna(subset=[TARGET_COLUMN]).copy()
    logger.info("Training rows after dropping null target: %d", len(train_df))

    X, y, feature_names, preprocessor = build_feature_matrix(train_df, fit=True)
    if y is None:
        raise ValueError("Target vector is missing after preprocessing")

    valid_mask = ~np.isnan(y)
    X = X[valid_mask]
    y = y[valid_mask]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )
    logger.info("Train size: %d | Test size: %d", len(X_train), len(X_test))

    results: list[dict[str, Any]] = []
    fitted_models: dict[str, Any] = {}

    for name, (estimator, param_grid, _use_scaler) in get_models().items():
        logger.info("Training model: %s", name)
        best_model, best_params, cv_score = train_with_grid_search(
            estimator,
            X_train,
            y_train,
            param_grid,
            cv=CV_FOLDS,
        )
        metrics = evaluate_model(best_model, X_test, y_test)
        fitted_models[name] = best_model

        results.append(
            {
                "Model": name,
                "Best Params": best_params if best_params else "default (no tuning)",
                "CV Score (neg MSE)": cv_score,
                "R²": metrics["r2"],
                "MAE": metrics["mae"],
                "RMSE": metrics["rmse"],
            }
        )

    comparison_df = build_comparison_table(results)
    comparison_path = OUTPUTS_DIR / COMPARISON_FILENAME
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    comparison_df.to_csv(comparison_path, index=False)
    logger.info("Saved comparison table to %s", comparison_path)

    best_row = comparison_df.iloc[0]
    best_name = best_row["Model"]
    best_model = fitted_models[best_name]

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    save_preprocessor(preprocessor, MODELS_DIR)

    metadata: list[dict[str, Any]] = []
    for _, row in comparison_df.iterrows():
        model_name = row["Model"]
        params = row["Best Params"]
        entry = {
            "model_name": model_name,
            "filename": MODEL_FILENAMES[model_name],
            "best_hyperparameters": params,
            "r2": float(row["R²"]),
            "mae": float(row["MAE"]),
            "rmse": float(row["RMSE"]),
            "is_best": model_name == best_name,
            "feature_count": len(feature_names),
        }
        metadata.append(entry)
        save_model(fitted_models[model_name], MODEL_FILENAMES[model_name], MODELS_DIR)

    save_model(best_model, "best_model.joblib", MODELS_DIR)
    save_metadata(metadata, MODELS_DIR)

    summary = {
        "best_model_name": best_name,
        "best_metrics": {
            "r2": float(best_row["R²"]),
            "mae": float(best_row["MAE"]),
            "rmse": float(best_row["RMSE"]),
        },
        "comparison_path": str(comparison_path),
        "models_dir": str(MODELS_DIR),
        "feature_count": len(feature_names),
        "train_size": len(X_train),
        "test_size": len(X_test),
    }
    logger.info("Training pipeline complete. Best model: %s", best_name)
    return summary
