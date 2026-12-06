"""Exploratory Data Analysis for tabular classification."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def run_eda(df: pd.DataFrame, target_col: str, figures_dir: Path) -> dict:
    figures_dir.mkdir(parents=True, exist_ok=True)
    numeric_cols = [c for c in df.select_dtypes(include="number").columns if c != target_col]

    # Figure 1: Class balance
    fig, ax = plt.subplots(figsize=(7, 4.5))
    counts = df[target_col].value_counts().sort_index()
    counts.plot(kind="bar", ax=ax, color="#2563eb")
    ax.set_title(f"Class Distribution: {target_col}")
    ax.set_xlabel("Class")
    ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(figures_dir / "eda_class_distribution.png", dpi=150)
    plt.close(fig)

    # Figure 2: Correlation heatmap (up to 10 numeric features)
    if numeric_cols:
        sample_cols = numeric_cols[:10]
        corr = df[sample_cols].corr(numeric_only=True)
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(corr, annot=len(sample_cols) <= 8, fmt=".2f", cmap="coolwarm", ax=ax)
        ax.set_title("Feature Correlation Matrix (Top Features)")
        fig.tight_layout()
        fig.savefig(figures_dir / "eda_correlation_heatmap.png", dpi=150)
        plt.close(fig)

    return {
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "n_classes": int(df[target_col].nunique()),
        "missing_values": int(df.isna().sum().sum()),
        "class_distribution": {str(k): int(v) for k, v in counts.items()},
    }
