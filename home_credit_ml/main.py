"""CLI entry point for the Home Credit ML pipeline."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Support `python main.py` from package directory and `python -m home_credit_ml.main`
PACKAGE_DIR = Path(__file__).resolve().parent
if str(PACKAGE_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGE_DIR))
if str(PACKAGE_DIR.parent) not in sys.path:
    sys.path.insert(0, str(PACKAGE_DIR.parent))

from config import MODELS_DIR, OUTPUTS_DIR, PREDICTIONS_DIR  # noqa: E402
from data_loader import DataLoadError, load_train_data  # noqa: E402
from eda import run_full_eda  # noqa: E402
from pipeline import run_training_pipeline  # noqa: E402
from predict import run_prediction  # noqa: E402


def configure_logging(verbose: bool = False) -> None:
    """Configure root logger."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def run_eda_mode() -> None:
    """Run exploratory data analysis only."""
    df = load_train_data()
    outputs = run_full_eda(df, OUTPUTS_DIR)
    logging.info("EDA outputs: %s", outputs)


def run_train_mode() -> dict:
    """Run training pipeline."""
    return run_training_pipeline(run_eda=False)


def run_predict_mode() -> Path:
    """Run prediction pipeline."""
    return run_prediction()


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Home Credit ML pipeline for AMT_CREDIT prediction",
    )
    parser.add_argument(
        "mode",
        choices=["eda", "train", "predict", "all"],
        help="Pipeline mode: eda, train, predict, or all",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable debug logging",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI main function."""
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.verbose)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    try:
        if args.mode == "eda":
            run_eda_mode()
        elif args.mode == "train":
            summary = run_train_mode()
            logging.info("Best model: %s", summary["best_model_name"])
            logging.info("Metrics: %s", summary["best_metrics"])
        elif args.mode == "predict":
            path = run_predict_mode()
            logging.info("Predictions saved to %s", path)
        elif args.mode == "all":
            run_eda_mode()
            summary = run_train_mode()
            path = run_predict_mode()
            logging.info("Best model: %s", summary["best_model_name"])
            logging.info("Metrics: %s", summary["best_metrics"])
            logging.info("Predictions saved to %s", path)
    except (DataLoadError, FileNotFoundError, ValueError, RuntimeError) as exc:
        logging.error("Pipeline failed: %s", exc)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
