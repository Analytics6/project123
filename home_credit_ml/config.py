"""Central configuration for paths, constants, and hyperparameter grids."""

from pathlib import Path

# Directory layout
PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent

TRAIN_PATH = PROJECT_ROOT / "csv" / "application_train.csv"
TEST_PATH = PROJECT_ROOT / "csv" / "application_test.csv"

MODELS_DIR = PACKAGE_ROOT / "models"
PREDICTIONS_DIR = PACKAGE_ROOT / "predictions"
OUTPUTS_DIR = PACKAGE_ROOT / "outputs"

# Modeling constants
TARGET_COLUMN = "AMT_CREDIT"
ID_COLUMN = "SK_ID_CURR"
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 3
N_JOBS = -1

# Columns excluded from features (IDs, target, leakage)
LEAKAGE_COLUMNS = [
    ID_COLUMN,
    TARGET_COLUMN,
    "TARGET",
]

# Feature engineering
UNEMPLOYED_SENTINEL = 365243
DAYS_PER_YEAR = 365.25
MAX_CATEGORIES = 15

# High-cardinality categoricals capped during encoding
CATEGORICAL_COLUMNS = [
    "NAME_CONTRACT_TYPE",
    "CODE_GENDER",
    "NAME_TYPE_SUITE",
    "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE",
    "OCCUPATION_TYPE",
    "ORGANIZATION_TYPE",
    "WEEKDAY_APPR_PROCESS_START",
    "FONDKAPREMONT_MODE",
    "HOUSETYPE_MODE",
    "WALLSMATERIAL_MODE",
    "EMERGENCYSTATE_MODE",
]

# Saved artifact filenames
PREPROCESSOR_FILENAME = "preprocessor.joblib"
BEST_MODEL_FILENAME = "best_model.joblib"
METADATA_FILENAME = "model_metadata.json"
COMPARISON_FILENAME = "model_comparison.csv"
PREDICTIONS_FILENAME = "amtcredit_predictions.csv"

MODEL_FILENAMES = {
    "Linear Regression": "linear_regression.joblib",
    "Ridge": "ridge.joblib",
    "Lasso": "lasso.joblib",
    "Elastic Net": "elastic_net.joblib",
    "Decision Tree": "decision_tree.joblib",
    "Random Forest": "random_forest.joblib",
    "Gradient Boosting": "gradient_boosting.joblib",
}

# Hyperparameter grids for GridSearchCV
RIDGE_PARAM_GRID = {"model__alpha": [0.01, 0.1, 1, 10, 100]}
LASSO_PARAM_GRID = {"model__alpha": [0.001, 0.01, 0.1, 1, 10]}
ELASTIC_NET_PARAM_GRID = {
    "model__alpha": [0.001, 0.01, 0.1, 1, 10],
    "model__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9],
}
DECISION_TREE_PARAM_GRID = {
    "max_depth": [5, 10, 15, 20, None],
    "min_samples_split": [2, 5, 10, 20],
    "min_samples_leaf": [1, 2, 5, 10],
}
RANDOM_FOREST_PARAM_GRID = {
    "n_estimators": [50, 100, 150],
    "max_depth": [10, 15, 20, None],
    "min_samples_split": [2, 5, 10],
}
GRADIENT_BOOSTING_PARAM_GRID = {
    "n_estimators": [50, 100, 150],
    "learning_rate": [0.05, 0.1, 0.2],
    "max_depth": [3, 5, 7],
}
