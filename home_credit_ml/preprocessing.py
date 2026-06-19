"""Feature engineering and preprocessing with fit/transform support."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from config import (
    CATEGORICAL_COLUMNS,
    DAYS_PER_YEAR,
    LEAKAGE_COLUMNS,
    MAX_CATEGORIES,
    TARGET_COLUMN,
    UNEMPLOYED_SENTINEL,
)

logger = logging.getLogger(__name__)


def _engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived numeric features without target leakage."""
    out = df.copy()

    if "DAYS_BIRTH" in out.columns:
        out["AGE_YEARS"] = -out["DAYS_BIRTH"] / DAYS_PER_YEAR

    if "DAYS_EMPLOYED" in out.columns:
        out["EMPLOYED_YEARS"] = np.where(
            out["DAYS_EMPLOYED"] == UNEMPLOYED_SENTINEL,
            0.0,
            -out["DAYS_EMPLOYED"] / DAYS_PER_YEAR,
        )

    if {"AMT_GOODS_PRICE", "AMT_INCOME_TOTAL"}.issubset(out.columns):
        out["GOODS_INCOME_RATIO"] = out["AMT_GOODS_PRICE"] / out["AMT_INCOME_TOTAL"].replace(0, np.nan)

    if {"AMT_ANNUITY", "AMT_INCOME_TOTAL"}.issubset(out.columns):
        out["ANNUITY_INCOME_RATIO"] = out["AMT_ANNUITY"] / out["AMT_INCOME_TOTAL"].replace(0, np.nan)

    if {"AMT_GOODS_PRICE", "AMT_ANNUITY"}.issubset(out.columns):
        out["GOODS_TO_ANNUITY_RATIO"] = out["AMT_GOODS_PRICE"] / out["AMT_ANNUITY"].replace(0, np.nan)

    ext_cols = [c for c in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"] if c in out.columns]
    if ext_cols:
        out["EXT_SOURCE_MEAN"] = out[ext_cols].mean(axis=1, skipna=True)
        out["EXT_SOURCE_MIN"] = out[ext_cols].min(axis=1, skipna=True)
        out["EXT_SOURCE_MAX"] = out[ext_cols].max(axis=1, skipna=True)

    if {"AMT_INCOME_TOTAL", "CNT_CHILDREN"}.issubset(out.columns):
        out["INCOME_PER_CHILD"] = out["AMT_INCOME_TOTAL"] / (out["CNT_CHILDREN"] + 1)

    return out


def _select_feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Select numeric and categorical feature columns, excluding leakage columns."""
    exclude = set(LEAKAGE_COLUMNS)
    candidate_cols = [c for c in df.columns if c not in exclude]

    numeric_cols = df[candidate_cols].select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [
        c for c in candidate_cols if c not in numeric_cols and df[c].dtype == "object"
    ]

    # Ensure configured categoricals are included when present
    for col in CATEGORICAL_COLUMNS:
        if col in df.columns and col not in categorical_cols and col not in numeric_cols:
            categorical_cols.append(col)

    logger.info(
        "Selected %d numeric and %d categorical features",
        len(numeric_cols),
        len(categorical_cols),
    )
    return numeric_cols, categorical_cols


class FeaturePreprocessor:
    """Fit/transform preprocessor for training and inference."""

    def __init__(self) -> None:
        self.numeric_cols: list[str] = []
        self.categorical_cols: list[str] = []
        self.feature_names: list[str] = []
        self.transformer: ColumnTransformer | None = None

    def _build_transformer(self) -> ColumnTransformer:
        numeric_pipeline = Pipeline(
            steps=[("imputer", SimpleImputer(strategy="median"))]
        )
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        max_categories=MAX_CATEGORIES,
                        sparse_output=False,
                    ),
                ),
            ]
        )
        return ColumnTransformer(
            transformers=[
                ("num", numeric_pipeline, self.numeric_cols),
                ("cat", categorical_pipeline, self.categorical_cols),
            ],
            remainder="drop",
        )

    def fit(self, df: pd.DataFrame) -> "FeaturePreprocessor":
        """Fit preprocessing transformers on training data."""
        engineered = _engineer_features(df)
        self.numeric_cols, self.categorical_cols = _select_feature_columns(engineered)
        self.transformer = self._build_transformer()
        self.transformer.fit(engineered[self.numeric_cols + self.categorical_cols])
        self.feature_names = self._extract_feature_names()
        logger.info("Preprocessor fitted with %d output features", len(self.feature_names))
        return self

    def _extract_feature_names(self) -> list[str]:
        if self.transformer is None:
            return []
        try:
            names = self.transformer.get_feature_names_out().tolist()
        except AttributeError:
            names = [f"feature_{i}" for i in range(self.transformer.transform(
                pd.DataFrame(columns=self.numeric_cols + self.categorical_cols)
            ).shape[1])]
        return names

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform data using the fitted preprocessor."""
        if self.transformer is None:
            raise RuntimeError("Preprocessor must be fitted before transform")
        engineered = _engineer_features(df)
        return self.transformer.transform(
            engineered[self.numeric_cols + self.categorical_cols]
        )

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        """Fit and transform training data."""
        self.fit(df)
        return self.transform(df)


def build_feature_matrix(
    df: pd.DataFrame,
    preprocessor: FeaturePreprocessor | None = None,
    fit: bool = True,
) -> tuple[np.ndarray, np.ndarray | None, list[str], FeaturePreprocessor]:
    """
    Build feature matrix X and optional target y.

    Returns (X, y, feature_names, preprocessor).
    """
    if TARGET_COLUMN not in df.columns and fit:
        raise ValueError(f"Training data must contain target column '{TARGET_COLUMN}'")

    y: np.ndarray | None = None
    if TARGET_COLUMN in df.columns:
        y = df[TARGET_COLUMN].to_numpy()

    if preprocessor is None:
        preprocessor = FeaturePreprocessor()

    if fit:
        X = preprocessor.fit_transform(df)
    else:
        if preprocessor.transformer is None:
            raise RuntimeError("Preprocessor must be fitted when fit=False")
        X = preprocessor.transform(df)

    feature_names = preprocessor.feature_names
    logger.info("Built feature matrix with shape %s", X.shape)
    return X, y, feature_names, preprocessor
