# Home Credit ML Pipeline

Production-style Python pipeline for predicting **AMT_CREDIT** (loan amount) from Home Credit application data.

## Project layout

```
home_credit_ml/
├── config.py           # Paths, constants, hyperparameter grids
├── data_loader.py      # Load train/test CSV
├── eda.py              # EDA functions and plots
├── preprocessing.py    # Feature engineering and encoding
├── models.py           # Model factory
├── train.py            # GridSearchCV training
├── evaluate.py         # Metrics and comparison table
├── pipeline.py         # Full training orchestration
├── predict.py          # Test-set inference
├── save_load.py        # Joblib save/load helpers
├── main.py             # CLI entry point
├── models/             # Saved model artifacts
├── predictions/        # Prediction outputs
└── outputs/            # EDA plots and comparison CSV
```

## Setup

```bash
cd "c:\Users\Admin\Desktop\Home Credit\home_credit_ml"
pip install -r requirements.txt
```

## Usage

From the `home_credit_ml` directory:

```bash
python main.py eda       # EDA only (plots saved to outputs/)
python main.py train     # Train all models, save best
python main.py predict   # Load best model and predict test CSV
python main.py all       # EDA + train + predict
```

Alternative module invocation from the project root (`Home Credit`):

```bash
python -m home_credit_ml.main all
```

## Data paths

Configured in `config.py` relative to the parent project root:

- Train: `csv/application_train.csv`
- Test: `csv/application_test.csv`

## Outputs

- **Models**: `home_credit_ml/models/` (`best_model.joblib`, `preprocessor.joblib`, per-model files, `model_metadata.json`)
- **Predictions**: `home_credit_ml/predictions/amtcredit_predictions.csv`
- **EDA / metrics**: `home_credit_ml/outputs/`

## Models

Linear Regression, Ridge, Lasso, Elastic Net, Decision Tree, Random Forest, and Gradient Boosting are trained with `GridSearchCV` (cv=3) where applicable. The best model is selected by highest test **R²**.

## Notes

- Target: `AMT_CREDIT`
- `SK_ID_CURR` is excluded from features but included in prediction output
- `TARGET` and other leakage columns are excluded from features
- `random_state=42` for reproducibility
