"""Model factory returning estimators and hyperparameter grids."""

from __future__ import annotations

from typing import Any

from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from config import (
    CV_FOLDS,
    DECISION_TREE_PARAM_GRID,
    ELASTIC_NET_PARAM_GRID,
    GRADIENT_BOOSTING_PARAM_GRID,
    LASSO_PARAM_GRID,
    RANDOM_FOREST_PARAM_GRID,
    RANDOM_STATE,
    RIDGE_PARAM_GRID,
)


def get_models() -> dict[str, tuple[Any, dict[str, Any], bool]]:
    """
    Return model configurations.

    Each entry maps model name to (estimator, param_grid, use_scaler).
    Linear models use an internal StandardScaler pipeline when use_scaler=True.
    """
    return {
        "Linear Regression": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("model", LinearRegression()),
            ]),
            {},
            True,
        ),
        "Ridge": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("model", Ridge()),
            ]),
            RIDGE_PARAM_GRID,
            True,
        ),
        "Lasso": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("model", Lasso(max_iter=10000, random_state=RANDOM_STATE)),
            ]),
            LASSO_PARAM_GRID,
            True,
        ),
        "Elastic Net": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("model", ElasticNet(max_iter=10000, random_state=RANDOM_STATE)),
            ]),
            ELASTIC_NET_PARAM_GRID,
            True,
        ),
        "Decision Tree": (
            DecisionTreeRegressor(random_state=RANDOM_STATE),
            DECISION_TREE_PARAM_GRID,
            False,
        ),
        "Random Forest": (
            RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
            RANDOM_FOREST_PARAM_GRID,
            False,
        ),
        "Gradient Boosting": (
            GradientBoostingRegressor(random_state=RANDOM_STATE),
            GRADIENT_BOOSTING_PARAM_GRID,
            False,
        ),
    }


def default_cv_folds() -> int:
    """Return default cross-validation fold count."""
    return CV_FOLDS
