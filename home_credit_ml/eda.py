"""Exploratory data analysis helpers."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import OUTPUTS_DIR, TARGET_COLUMN

logger = logging.getLogger(__name__)

CATEGORICAL_EDA_COLUMNS = [
    "NAME_CONTRACT_TYPE",
    "CODE_GENDER",
    "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE",
]

SCATTER_COLUMNS = [
    "AMT_INCOME_TOTAL",
    "AMT_GOODS_PRICE",
    "AMT_ANNUITY",
]


def _print_section(title: str) -> None:
    """Print a formatted section header to stdout."""
    line = "=" * 72
    print(f"\n{line}\n{title}\n{line}")


def analyze_missing_values(df: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
    """Summarize missing values per column."""
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    summary = (
        pd.DataFrame({"missing_count": missing, "missing_pct": missing_pct})
        .query("missing_count > 0")
        .sort_values("missing_pct", ascending=False)
        .head(top_n)
    )
    logger.info("Top %d columns by missing percentage computed", top_n)
    return summary


def print_dataset_overview(df: pd.DataFrame) -> None:
    """Print shape, dtypes, and head to stdout."""
    _print_section("DATASET OVERVIEW")
    print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"\nDtypes:\n{df.dtypes.value_counts().to_string()}")
    print(f"\nColumn dtype breakdown ({df.shape[1]} columns):")
    for dtype, count in df.dtypes.value_counts().items():
        print(f"  {dtype}: {count}")
    print(f"\nFirst 5 rows:\n{df.head().to_string()}")


def print_missing_analysis(df: pd.DataFrame, missing_summary: pd.DataFrame) -> None:
    """Print missing value statistics to stdout."""
    _print_section("MISSING VALUE ANALYSIS")
    total_cells = df.shape[0] * df.shape[1]
    total_missing = int(df.isnull().sum().sum())
    cols_with_missing = int((df.isnull().sum() > 0).sum())
    print(f"Total missing cells: {total_missing:,} / {total_cells:,} "
          f"({total_missing / total_cells * 100:.2f}%)")
    print(f"Columns with any missing: {cols_with_missing} / {df.shape[1]}")
    print(f"\nTop {len(missing_summary)} columns by missing %:\n")
    print(missing_summary.to_string())


def print_target_analysis(df: pd.DataFrame) -> dict[str, float]:
    """Print target variable descriptive stats and histogram summary."""
    _print_section(f"TARGET ANALYSIS: {TARGET_COLUMN}")
    target = df[TARGET_COLUMN].dropna()
    desc = target.describe()
    print(desc.to_string())
    stats = {
        "count": float(desc["count"]),
        "mean": float(desc["mean"]),
        "std": float(desc["std"]),
        "min": float(desc["min"]),
        "25%": float(desc["25%"]),
        "50%": float(desc["50%"]),
        "75%": float(desc["75%"]),
        "max": float(desc["max"]),
        "median": float(target.median()),
    }
    print(f"\nHistogram summary:")
    print(f"  Mean:   {stats['mean']:,.2f}")
    print(f"  Median: {stats['median']:,.2f}")
    print(f"  Std:    {stats['std']:,.2f}")
    print(f"  Min:    {stats['min']:,.2f}")
    print(f"  Max:    {stats['max']:,.2f}")
    return stats


def print_correlations(df: pd.DataFrame, top_n: int = 15) -> pd.Series:
    """Print top correlations with target to stdout."""
    _print_section(f"TOP {top_n} NUMERIC CORRELATIONS WITH {TARGET_COLUMN}")
    numeric_df = df.select_dtypes(include=[np.number])
    if TARGET_COLUMN not in numeric_df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found in numeric data")

    correlations = (
        numeric_df.corr(numeric_only=True)[TARGET_COLUMN]
        .drop(TARGET_COLUMN, errors="ignore")
        .sort_values(key=abs, ascending=False)
        .head(top_n)
    )
    print(correlations.to_string())
    return correlations


def print_categorical_breakdowns(df: pd.DataFrame) -> None:
    """Print value counts for key categorical columns."""
    _print_section("CATEGORICAL BREAKDOWNS")
    for col in CATEGORICAL_EDA_COLUMNS:
        if col not in df.columns:
            print(f"\n{col}: NOT FOUND in dataset")
            continue
        print(f"\n--- {col} ---")
        counts = df[col].value_counts(dropna=False)
        pcts = (counts / len(df) * 100).round(2)
        breakdown = pd.DataFrame({"count": counts, "pct": pcts})
        print(breakdown.to_string())


def summarize_outliers(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Summarize IQR-based outliers for numeric columns."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if TARGET_COLUMN in numeric_cols:
        numeric_cols.remove(TARGET_COLUMN)

    if columns:
        numeric_cols = [c for c in columns if c in numeric_cols]

    rows = []
    for col in numeric_cols:
        series = df[col].dropna()
        if series.empty:
            continue
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_mask = (series < lower) | (series > upper)
        n_outliers = int(outlier_mask.sum())
        rows.append(
            {
                "column": col,
                "q1": round(q1, 2),
                "q3": round(q3, 2),
                "iqr": round(iqr, 2),
                "lower_fence": round(lower, 2),
                "upper_fence": round(upper, 2),
                "outlier_count": n_outliers,
                "outlier_pct": round(n_outliers / len(series) * 100, 2),
            }
        )

    summary = pd.DataFrame(rows).sort_values("outlier_pct", ascending=False)
    return summary


def print_outlier_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Print outlier summary for key numeric columns."""
    _print_section("OUTLIER SUMMARY (IQR method, 1.5x fence)")
    key_cols = [TARGET_COLUMN, *SCATTER_COLUMNS]
    summary = summarize_outliers(df, columns=key_cols)
    print("Key columns:\n")
    print(summary.to_string(index=False))
    print("\nTop 15 numeric columns by outlier %:\n")
    full_summary = summarize_outliers(df)
    print(full_summary.head(15).to_string(index=False))
    return full_summary


def plot_target_distribution(
    df: pd.DataFrame,
    output_dir: Path | None = None,
    filename: str = "target_distribution.png",
) -> Path:
    """Plot and save the target variable distribution."""
    out_dir = output_dir or OUTPUTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    output_path = out_dir / filename

    plt.figure(figsize=(10, 5))
    sns.histplot(df[TARGET_COLUMN].dropna(), kde=True, bins=50)
    plt.title(f"Distribution of {TARGET_COLUMN}")
    plt.xlabel(TARGET_COLUMN)
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    plt.close()
    logger.info("Saved target distribution plot to %s", output_path)
    return output_path


def plot_correlations(
    df: pd.DataFrame,
    output_dir: Path | None = None,
    filename: str = "correlation_heatmap.png",
    top_n: int = 25,
) -> Path:
    """Plot correlation heatmap for numeric columns most correlated with target."""
    out_dir = output_dir or OUTPUTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    output_path = out_dir / filename

    numeric_df = df.select_dtypes(include=[np.number])
    if TARGET_COLUMN not in numeric_df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found in numeric data")

    correlations = (
        numeric_df.corr(numeric_only=True)[TARGET_COLUMN]
        .drop(TARGET_COLUMN, errors="ignore")
        .abs()
        .sort_values(ascending=False)
        .head(top_n)
    )
    cols = [TARGET_COLUMN, *correlations.index.tolist()]
    corr_matrix = numeric_df[cols].corr()

    plt.figure(figsize=(12, 10))
    sns.heatmap(corr_matrix, annot=False, cmap="coolwarm", center=0)
    plt.title(f"Correlation heatmap (top {top_n} features vs target)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    plt.close()
    logger.info("Saved correlation heatmap to %s", output_path)
    return output_path


def plot_missing_values(
    missing_summary: pd.DataFrame,
    output_dir: Path | None = None,
    filename: str = "missing_values.png",
) -> Path:
    """Plot missing value percentages."""
    out_dir = output_dir or OUTPUTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    output_path = out_dir / filename

    plt.figure(figsize=(10, 6))
    sns.barplot(
        x=missing_summary["missing_pct"],
        y=missing_summary.index,
        orient="h",
    )
    plt.title("Top columns by missing percentage")
    plt.xlabel("Missing %")
    plt.ylabel("Column")
    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    plt.close()
    logger.info("Saved missing values plot to %s", output_path)
    return output_path


def plot_scatter_relationships(
    df: pd.DataFrame,
    output_dir: Path | None = None,
    filename: str = "scatter_vs_amt_credit.png",
) -> Path:
    """Plot scatter relationships of key features vs target."""
    out_dir = output_dir or OUTPUTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    output_path = out_dir / filename

    available = [c for c in SCATTER_COLUMNS if c in df.columns]
    if not available:
        logger.warning("No scatter columns found in dataset")
        return output_path

    n_cols = len(available)
    fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 5))
    if n_cols == 1:
        axes = [axes]

    for ax, col in zip(axes, available):
        sample = df[[col, TARGET_COLUMN]].dropna()
        if len(sample) > 5000:
            sample = sample.sample(5000, random_state=42)
        ax.scatter(sample[col], sample[TARGET_COLUMN], alpha=0.3, s=8)
        corr = df[[col, TARGET_COLUMN]].corr(numeric_only=True).iloc[0, 1]
        ax.set_xlabel(col)
        ax.set_ylabel(TARGET_COLUMN)
        ax.set_title(f"{col} vs {TARGET_COLUMN}\n(r={corr:.3f})")

    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    plt.close()
    logger.info("Saved scatter plot to %s", output_path)
    return output_path


def plot_categorical_breakdowns(
    df: pd.DataFrame,
    output_dir: Path | None = None,
) -> Path:
    """Plot categorical value counts."""
    out_dir = output_dir or OUTPUTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    output_path = out_dir / "categorical_breakdowns.png"

    available = [c for c in CATEGORICAL_EDA_COLUMNS if c in df.columns]
    if not available:
        return output_path

    n = len(available)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes_flat = axes.flatten()

    for ax, col in zip(axes_flat, available):
        counts = df[col].value_counts().head(10)
        sns.barplot(x=counts.values, y=counts.index, ax=ax, orient="h")
        ax.set_title(col)
        ax.set_xlabel("Count")

    for ax in axes_flat[n:]:
        ax.set_visible(False)

    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    plt.close()
    logger.info("Saved categorical breakdown plot to %s", output_path)
    return output_path


def run_full_eda(df: pd.DataFrame, output_dir: Path | None = None) -> dict[str, Path]:
    """Run full EDA workflow, print all key outputs, and save plots."""
    out_dir = output_dir or OUTPUTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Running full EDA")

    print_dataset_overview(df)

    missing_summary = analyze_missing_values(df)
    print_missing_analysis(df, missing_summary)

    print_target_analysis(df)
    print_correlations(df, top_n=15)
    print_categorical_breakdowns(df)
    outlier_summary = print_outlier_summary(df)

    missing_csv = out_dir / "missing_values_summary.csv"
    missing_summary.to_csv(missing_csv)
    outlier_csv = out_dir / "outlier_summary.csv"
    outlier_summary.to_csv(outlier_csv, index=False)
    logger.info("Saved missing values summary to %s", missing_csv)
    logger.info("Saved outlier summary to %s", outlier_csv)

    _print_section("SAVING PLOTS")
    outputs = {
        "missing_summary_csv": missing_csv,
        "outlier_summary_csv": outlier_csv,
        "target_distribution": plot_target_distribution(df, out_dir),
        "correlation_heatmap": plot_correlations(df, out_dir),
        "missing_values_plot": plot_missing_values(missing_summary, out_dir),
        "scatter_vs_amt_credit": plot_scatter_relationships(df, out_dir),
        "categorical_breakdowns": plot_categorical_breakdowns(df, out_dir),
    }
    for name, path in outputs.items():
        print(f"  {name}: {path}")

    _print_section("EDA COMPLETE")
    logger.info("EDA complete")
    return outputs
