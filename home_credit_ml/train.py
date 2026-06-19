"""Training utilities with GridSearchCV."""

from __future__ import annotations

import logging
from typing import Any

from sklearn.base import BaseEstimator
from sklearn.model_selection import GridSearchCV

from config import CV_FOLDS, N_JOBS, RANDOM_STATE

logger = logging.getLogger(__name__)


def train_with_grid_search(
    model: BaseEstimator,
    X_train: Any,
    y_train: Any,
    param_grid: dict[str, Any],
    cv: int = CV_FOLDS,
) -> tuple[BaseEstimator, dict[str, Any], float]:
    """
    Train a model with GridSearchCV.

    Returns (best_estimator, best_params, best_cv_score).
    """
    if not param_grid:
        logger.info("No hyperparameters to tune; fitting model with defaults")
        model.fit(X_train, y_train)
        return model, {}, float("nan")

    logger.info("Starting GridSearchCV with cv=%d", cv)
    search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        cv=cv,
        scoring="neg_mean_squared_error",
        n_jobs=N_JOBS,
        refit=True,
    )
    search.fit(X_train, y_train)
    logger.info("Best params: %s", search.best_params_)
    logger.info("Best CV score (neg MSE): %.2f", search.best_score_)
    return search.best_estimator_, search.best_params_, search.best_score_
