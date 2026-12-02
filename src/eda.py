"""Exploratory Data Analysis (EDA) module for AttritionAI (Project ID: 104).

Generates statistical summaries and publication-quality visualizations for
the IBM HR Analytics dataset, saving outputs to ``reports/figures/eda/``,
``reports/eda_summary.json``, and ``reports/eda_report.md``.

Methodology Note:
    Full-dataset descriptive statistics are clearly separated from training-split
    exploratory analyses so that modeling and feature-engineering choices never
    peek at the held-out test partition.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency

import config
from src.data_loader import load_dataset_with_metadata
from src.data_validator import validate_dataset
from src.preprocessing import create_stratified_split

UNIVARIATE_FEATURES = (
    "Age",
    "MonthlyIncome",
    "TotalWorkingYears",
    "YearsAtCompany",
    "DistanceFromHome",
    "JobSatisfaction",
    "EnvironmentSatisfaction",
    "WorkLifeBalance",
    "JobLevel",
    "OverTime",
)

BIVARIATE_CATEGORICAL_FEATURES = (
    "Department",
    "JobRole",
    "OverTime",
    "BusinessTravel",
    "JobSatisfaction",
    "WorkLifeBalance",
    "MaritalStatus",
    "Education",
    "StockOptionLevel",
)

SMALL_GROUP_THRESHOLD = 30


def _configure_plot_style() -> None:
    """Set a clean, high-contrast visual style for saved EDA figures."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#F8FAFC",
            "axes.edgecolor": "#CBD5E1",
            "axes.labelcolor": "#0F172A",
            "text.color": "#0F172A",
            "xtick.color": "#1E293B",
            "ytick.color": "#1E293B",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
        }
    )


def compute_univariate_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute univariate summary statistics for key numerical and categorical features."""
    numeric_cols = [
        "Age",
        "MonthlyIncome",
        "TotalWorkingYears",
        "YearsAtCompany",
        "DistanceFromHome",
        "JobSatisfaction",
        "EnvironmentSatisfaction",
        "WorkLifeBalance",
        "JobLevel",
    ]
    numeric_stats: dict[str, dict[str, float]] = {}
    for col in numeric_cols:
        series = df[col].dropna()
        numeric_stats[col] = {
            "count": int(len(series)),
            "mean": round(float(series.mean()), 2),
            "std": round(float(series.std()), 2),
            "min": round(float(series.min()), 2),
            "q25": round(float(series.quantile(0.25)), 2),
            "median": round(float(series.median()), 2),
            "q75": round(float(series.quantile(0.75)), 2),
            "max": round(float(series.max()), 2),
            "skewness": round(float(series.skew()), 3),
        }

    overtime_counts = df["OverTime"].value_counts().to_dict()
    overtime_pct = {
        str(k): round(float(v / len(df) * 100), 2)
        for k, v in overtime_counts.items()
    }
    return {
        "numeric_summary": numeric_stats,
        "overtime_distribution": {
            "counts": {str(k): int(v) for k, v in overtime_counts.items()},
            "percentages": overtime_pct,
        },
    }


def _compute_group_attrition_table(
    df: pd.DataFrame,
    group_col: str,
) -> list[dict[str, Any]]:
    """Compute sample size, attrition count, and attrition rate (%) per category."""
    target_bin = (df[config.TARGET_COLUMN] == config.POSITIVE_CLASS).astype(int)
    temp = pd.DataFrame({"group": df[group_col].astype(str), "attrited": target_bin})
    grouped = (
        temp.groupby("group", observed=False)["attrited"]
        .agg(sample_size="count", attrition_count="sum", attrition_rate="mean")
        .reset_index()
    )
    grouped["attrition_rate_pct"] = (grouped["attrition_rate"] * 100).round(2)
    grouped["small_sample_warning"] = grouped["sample_size"] < SMALL_GROUP_THRESHOLD
    grouped = grouped.sort_values("attrition_rate_pct", ascending=False)

    rows: list[dict[str, Any]] = []
    for _, rec in grouped.iterrows():
        rows.append(
            {
                "group": str(rec["group"]),
                "sample_size": int(rec["sample_size"]),
                "attrition_count": int(rec["attrition_count"]),
                "attrition_rate_pct": float(rec["attrition_rate_pct"]),
                "small_sample_warning": bool(rec["small_sample_warning"]),
            }
        )
    return rows


def add_binned_analysis_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Create interpretable categorical bands purely for descriptive EDA tables/charts."""
    out = df.copy()
    out["AgeGroup"] = pd.cut(
        out["Age"],
        bins=[17, 29, 39, 49, 100],
        labels=["18-29", "30-39", "40-49", "50+"],
    ).astype(str)
    out["IncomeGroup"] = pd.cut(
        out["MonthlyIncome"],
        bins=[0, 2999, 5999, 9999, 100000],
        labels=["<3,000", "3,000-5,999", "6,000-9,999", "10,000+"],
    ).astype(str)
    out["TenureGroup"] = pd.cut(
        out["YearsAtCompany"],
        bins=[-1, 1, 4, 9, 100],
        labels=["0-1 yrs", "2-4 yrs", "5-9 yrs", "10+ yrs"],
    ).astype(str)
    out["PromotionGapGroup"] = pd.cut(
        out["YearsSinceLastPromotion"],
        bins=[-1, 0, 2, 5, 100],
        labels=["0 yrs", "1-2 yrs", "3-5 yrs", "6+ yrs"],
    ).astype(str)
    return out


def compute_cramers_v(df: pd.DataFrame, col: str) -> dict[str, Any]:
    """Compute Pearson Chi-square test and Cramér's V association with Attrition."""
    contingency = pd.crosstab(df[col].astype(str), df[config.TARGET_COLUMN])
    chi2, p_value, dof, _ = chi2_contingency(contingency)
    n = int(contingency.to_numpy().sum())
    min_dim = min(contingency.shape) - 1
    cramers_v = float(np.sqrt(chi2 / (n * min_dim))) if (n > 0 and min_dim > 0) else 0.0
    return {
        "feature": col,
        "chi2": round(float(chi2), 3),
        "p_value": round(float(p_value), 6),
        "dof": int(dof),
        "cramers_v": round(cramers_v, 4),
    }


def compute_bivariate_and_multivariate(train_df: pd.DataFrame) -> dict[str, Any]:
    """Compute bivariate attrition rates and multivariate correlations on training data."""
    binned = add_binned_analysis_columns(train_df)
    bivariate_cols = list(BIVARIATE_CATEGORICAL_FEATURES) + [
        "AgeGroup",
        "IncomeGroup",
        "TenureGroup",
        "PromotionGapGroup",
    ]

    bivariate_tables = {
        col: _compute_group_attrition_table(binned, col) for col in bivariate_cols
    }

    chi_square_cols = [
        "OverTime",
        "Department",
        "JobRole",
        "BusinessTravel",
        "MaritalStatus",
        "JobSatisfaction",
        "WorkLifeBalance",
        "StockOptionLevel",
    ]
    associations = [compute_cramers_v(binned, col) for col in chi_square_cols]
    associations.sort(key=lambda item: item["cramers_v"], reverse=True)

    # Retained vs Attrited numerical comparison (training split)
    numeric_compare_cols = [
        "Age",
        "MonthlyIncome",
        "TotalWorkingYears",
        "YearsAtCompany",
        "YearsInCurrentRole",
        "YearsWithCurrManager",
        "DistanceFromHome",
        "JobSatisfaction",
    ]
    group_comparison: dict[str, dict[str, Any]] = {}
    for col in numeric_compare_cols:
        yes_vals = train_df.loc[
            train_df[config.TARGET_COLUMN] == config.POSITIVE_CLASS, col
        ]
        no_vals = train_df.loc[
            train_df[config.TARGET_COLUMN] == config.NEGATIVE_CLASS, col
        ]
        group_comparison[col] = {
            "attrited_mean": round(float(yes_vals.mean()), 2),
            "attrited_median": round(float(yes_vals.median()), 2),
            "retained_mean": round(float(no_vals.mean()), 2),
            "retained_median": round(float(no_vals.median()), 2),
        }

    # Correlation with binary target and pairwise numerical correlations
    corr_df = train_df.select_dtypes(include=[np.number]).copy()
    constant_cols = [c for c in corr_df.columns if corr_df[c].nunique() <= 1]
    corr_df = corr_df.drop(columns=constant_cols + ["EmployeeNumber"], errors="ignore")
    corr_df["AttritionBinary"] = (
        train_df[config.TARGET_COLUMN] == config.POSITIVE_CLASS
    ).astype(int)
    corr_matrix = corr_df.corr(numeric_only=True)
    target_corrs = (
        corr_matrix["AttritionBinary"]
        .drop(labels=["AttritionBinary"])
        .sort_values(key=lambda s: s.abs(), ascending=False)
    )
    top_target_corrs = {
        str(k): round(float(v), 4) for k, v in target_corrs.head(10).items()
    }

    # Detect high pairwise predictor collinearity (|r| >= 0.70)
    pred_corr = corr_matrix.drop(index="AttritionBinary", columns="AttritionBinary")
    high_corr_pairs: list[dict[str, Any]] = []
    cols = list(pred_corr.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = float(pred_corr.iloc[i, j])
            if abs(val) >= 0.70:
                high_corr_pairs.append(
                    {
                        "feature_a": cols[i],
                        "feature_b": cols[j],
                        "pearson_r": round(val, 4),
                    }
                )
    high_corr_pairs.sort(key=lambda item: abs(item["pearson_r"]), reverse=True)

    return {
        "bivariate_tables": bivariate_tables,
        "categorical_associations": associations,
        "retained_vs_attrited_numeric": group_comparison,
        "top_target_correlations": top_target_corrs,
        "high_collinearity_pairs": high_corr_pairs,
    }


def _save_eda_figures(
    full_df: pd.DataFrame,
    train_df: pd.DataFrame,
    bivariate_tables: dict[str, list[dict[str, Any]]],
    figures_dir: Path,
) -> list[str]:
    """Generate and save all EDA charts cleanly to ``figures_dir``."""
    _configure_plot_style()
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved_files: list[str] = []

    # 1. Target distribution (full dataset overview)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    counts = full_df[config.TARGET_COLUMN].value_counts().reindex(["No", "Yes"])
    colors = ["#4F46E5", "#E11D48"]
    bars = ax.bar(counts.index, counts.values, color=colors, width=0.5)
    total = len(full_df)
    for bar, val in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + total * 0.015,
            f"{val:,}\n({val / total * 100:.2f}%)",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    ax.set_title("Full Dataset Attrition Distribution (n = 1,470)")
    ax.set_ylabel("Employee Count")
    ax.set_ylim(0, max(counts.values) * 1.18)
    fig.tight_layout()
    p1 = figures_dir / "01_target_distribution.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved_files.append(p1.name)

    # 2. Univariate numerical distributions (training split)
    num_cols = ["Age", "MonthlyIncome", "TotalWorkingYears", "YearsAtCompany", "DistanceFromHome"]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.5))
    axes_flat = axes.ravel()
    for idx, col in enumerate(num_cols):
        sns.histplot(train_df[col], bins=24, kde=True, color="#4F46E5", ax=axes_flat[idx])
        axes_flat[idx].set_title(f"{col} (Train n={len(train_df)})")
    axes_flat[-1].axis("off")
    fig.suptitle("Univariate Distributions of Key Numerical Features (Training Partition)", y=1.01)
    fig.tight_layout()
    p2 = figures_dir / "02_univariate_numerical_distributions.png"
    fig.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(p2.name)

    # 3. Univariate ordinal & OverTime counts (training split)
    ord_cols = ["JobSatisfaction", "EnvironmentSatisfaction", "WorkLifeBalance", "JobLevel", "OverTime"]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.5))
    axes_flat = axes.ravel()
    for idx, col in enumerate(ord_cols):
        vc = train_df[col].value_counts().sort_index()
        sns.barplot(x=vc.index.astype(str), y=vc.values, color="#6366F1", ax=axes_flat[idx])
        axes_flat[idx].set_title(f"{col} Counts (Train)")
        axes_flat[idx].set_ylabel("Count")
    axes_flat[-1].axis("off")
    fig.suptitle("Univariate Distributions of Ordinal & OverTime Features (Training Partition)", y=1.01)
    fig.tight_layout()
    p3 = figures_dir / "03_univariate_ordinal_and_overtime.png"
    fig.savefig(p3, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(p3.name)

    # 4. Bivariate attrition rates: Workplace & Job factors (with sample sizes)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))
    workplace_cols = ["OverTime", "Department", "BusinessTravel", "JobRole"]
    for ax, col in zip(axes.ravel(), workplace_cols):
        table = pd.DataFrame(bivariate_tables[col]).sort_values("attrition_rate_pct", ascending=True)
        bar_colors = [
            "#F59E0B" if small else "#E11D48"
            for small in table["small_sample_warning"]
        ]
        bars = ax.barh(table["group"], table["attrition_rate_pct"], color=bar_colors)
        for bar, (_, row) in zip(bars, table.iterrows()):
            flag = " *" if row["small_sample_warning"] else ""
            ax.text(
                bar.get_width() + 0.8,
                bar.get_y() + bar.get_height() / 2,
                f"{row['attrition_rate_pct']:.1f}% (n={row['sample_size']}){flag}",
                va="center",
                fontsize=8.5,
            )
        ax.set_title(f"Attrition Rate (%) by {col} [Train]")
        ax.set_xlabel("Attrition Rate (%)")
        ax.set_xlim(0, max(table["attrition_rate_pct"].max() * 1.38, 15))
    fig.suptitle(
        "Bivariate Attrition Rates — Workplace Factors (* indicates n < 30)",
        y=1.01,
    )
    fig.tight_layout()
    p4 = figures_dir / "04_bivariate_attrition_rates_workplace.png"
    fig.savefig(p4, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(p4.name)

    # 5. Bivariate attrition rates: Satisfaction, Bands & Demographics
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    band_cols = [
        "JobSatisfaction",
        "WorkLifeBalance",
        "StockOptionLevel",
        "AgeGroup",
        "IncomeGroup",
        "TenureGroup",
    ]
    for ax, col in zip(axes.ravel(), band_cols):
        table = pd.DataFrame(bivariate_tables[col])
        bars = ax.bar(table["group"], table["attrition_rate_pct"], color="#4F46E5")
        for bar, (_, row) in zip(bars, table.iterrows()):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.6,
                f"{row['attrition_rate_pct']:.1f}%\n(n={row['sample_size']})",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        ax.set_title(f"Attrition Rate (%) by {col} [Train]")
        ax.set_ylabel("Attrition Rate (%)")
        ax.set_ylim(0, max(table["attrition_rate_pct"].max() * 1.28, 15))
        ax.tick_params(axis="x", rotation=20)
    fig.suptitle("Bivariate Attrition Rates — Satisfaction, Tenure, Income & Age Bands", y=1.01)
    fig.tight_layout()
    p5 = figures_dir / "05_bivariate_attrition_rates_bands.png"
    fig.savefig(p5, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(p5.name)

    # 6. Retained vs Attrited Boxplots
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, col in zip(axes, ["MonthlyIncome", "YearsAtCompany", "TotalWorkingYears"]):
        sns.boxplot(
            data=train_df,
            x=config.TARGET_COLUMN,
            y=col,
            hue=config.TARGET_COLUMN,
            palette={"No": "#4F46E5", "Yes": "#E11D48"},
            legend=False,
            ax=ax,
        )
        ax.set_title(f"{col} by Attrition [Train]")
    fig.tight_layout()
    p6 = figures_dir / "06_retained_vs_attrited_boxplots.png"
    fig.savefig(p6, dpi=150)
    plt.close(fig)
    saved_files.append(p6.name)

    # 7. Numerical Correlation Heatmap (training split)
    corr_df = train_df.select_dtypes(include=[np.number]).drop(
        columns=["EmployeeCount", "StandardHours", "EmployeeNumber"],
        errors="ignore",
    ).copy()
    corr_df["AttritionBinary"] = (
        train_df[config.TARGET_COLUMN] == config.POSITIVE_CLASS
    ).astype(int)
    corr_matrix = corr_df.corr(numeric_only=True)

    fig, ax = plt.subplots(figsize=(14, 11))
    sns.heatmap(
        corr_matrix,
        cmap="coolwarm",
        center=0,
        annot=False,
        linewidths=0.4,
        ax=ax,
    )
    ax.set_title("Numerical Feature Correlation Matrix (Training Partition, n = 1,176)")
    fig.tight_layout()
    p7 = figures_dir / "07_numerical_correlation_heatmap.png"
    fig.savefig(p7, dpi=150)
    plt.close(fig)
    saved_files.append(p7.name)

    return saved_files


def _render_eda_markdown(summary: dict[str, Any]) -> str:
    """Format genuine EDA statistics and limitations into Markdown."""
    ov = summary["full_dataset_overview"]
    train_ov = summary["training_partition_overview"]
    biv = summary["training_bivariate_and_multivariate"]

    lines = [
        "# Exploratory Data Analysis (EDA) Report — AttritionAI (Project ID: 104)",
        "",
        f"- **Generated (UTC):** `{summary['generated_at_utc']}`",
        f"- **Dataset SHA-256:** `{ov['sha256']}`",
        "",
        "> **Methodological Separation:** Full-dataset counts are reported strictly for high-level dataset verification. "
        "All univariate, bivariate, correlation, and feature-discovery analyses below are computed exclusively on the "
        f"**training partition (`n = {train_ov['train_records']}`, random_state={train_ov['random_state']})** so that the "
        f"held-out test partition (`n = {train_ov['test_records']}`) remains completely uninspected for modeling decisions.",
        "",
        "## 1. Full Dataset Overview",
        "",
        f"- **Records:** `{ov['total_records']:,}` | **Columns:** `{ov['total_columns']}`",
        f"- **Missing Cells:** `{ov['total_missing_cells']}` | **Duplicate Rows:** `{ov['duplicate_rows']}`",
        f"- **Constant Columns:** `{ov['constant_columns']}`",
        f"- **Target (`Attrition`):** `Yes = {ov['yes_count']}` (`{ov['attrition_rate_pct']:.2f}%`), "
        f"`No = {ov['no_count']}` (`{ov['retained_rate_pct']:.2f}%`), Imbalance Ratio = `{ov['imbalance_ratio']}:1`",
        "",
        "## 2. Training-Split Univariate Summary (Selected Key Features)",
        "",
        "| Feature | Mean | Std | Min | Median | Max | Skewness |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for col, stats in summary["training_univariate"]["numeric_summary"].items():
        lines.append(
            f"| `{col}` | {stats['mean']} | {stats['std']} | {stats['min']} | "
            f"{stats['median']} | {stats['max']} | {stats['skewness']} |"
        )

    lines.extend(
        [
            "",
            "## 3. Training-Split Bivariate Attrition Rates (% with Sample Size)",
            "",
            "### OverTime",
            "| Group | Sample Size (n) | Attrited | Attrition Rate (%) |",
            "|---|---:|---:|---:|",
        ]
    )
    for row in biv["bivariate_tables"]["OverTime"]:
        lines.append(
            f"| {row['group']} | {row['sample_size']} | {row['attrition_count']} | {row['attrition_rate_pct']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "### Department",
            "| Department | Sample Size (n) | Attrited | Attrition Rate (%) |",
            "|---|---:|---:|---:|",
        ]
    )
    for row in biv["bivariate_tables"]["Department"]:
        lines.append(
            f"| {row['group']} | {row['sample_size']} | {row['attrition_count']} | {row['attrition_rate_pct']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "### JobRole",
            "| JobRole | Sample Size (n) | Attrited | Attrition Rate (%) | Small Group (<30) |",
            "|---|---:|---:|---:|---|",
        ]
    )
    for row in biv["bivariate_tables"]["JobRole"]:
        lines.append(
            f"| {row['group']} | {row['sample_size']} | {row['attrition_count']} | "
            f"{row['attrition_rate_pct']:.2f}% | {'Yes' if row['small_sample_warning'] else 'No'} |"
        )

    lines.extend(
        [
            "",
            "### Tenure & Income Bands",
            "| Factor | Group | n | Attrition Rate (%) |",
            "|---|---|---:|---:|",
        ]
    )
    for factor in ("TenureGroup", "IncomeGroup", "AgeGroup"):
        for row in biv["bivariate_tables"][factor]:
            lines.append(
                f"| `{factor}` | {row['group']} | {row['sample_size']} | {row['attrition_rate_pct']:.2f}% |"
            )

    lines.extend(
        [
            "",
            "## 4. Multivariate Associations & Collinearity (Training Partition)",
            "",
            "### Top Categorical Associations with Attrition (Chi-Square & Cramér's V)",
            "| Feature | Chi-Square | p-value | Cramér's V |",
            "|---|---:|---:|---:|",
        ]
    )
    for item in biv["categorical_associations"]:
        lines.append(
            f"| `{item['feature']}` | {item['chi2']} | {item['p_value']} | {item['cramers_v']} |"
        )

    lines.extend(
        [
            "",
            "### High Numerical Pairwise Collinearity (`|r| >= 0.70`)",
            "| Feature A | Feature B | Pearson r |",
            "|---|---|---:|",
        ]
    )
    if biv["high_collinearity_pairs"]:
        for pair in biv["high_collinearity_pairs"]:
            lines.append(
                f"| `{pair['feature_a']}` | `{pair['feature_b']}` | {pair['pearson_r']} |"
            )
    else:
        lines.append("| None | None | — |")

    lines.extend(
        [
            "",
            "## 5. Saved EDA Figures",
            "",
        ]
    )
    for fname in summary["saved_figures"]:
        lines.append(f"- `reports/figures/eda/{fname}`")

    lines.extend(
        [
            "",
            "## 6. Statistical & Causal Limitations",
            "",
            "- **Correlation is not causation:** Observed associations (such as higher attrition among employees working overtime) indicate statistical patterns in historical data, not proof that a variable directly causes resignation.",
            "- **Small subgroup caution:** Subgroups with `n < 30` (such as `Human Resources` JobRole in the training split) exhibit wider sampling variance and must not be over-interpreted.",
            "- **Fictional single-company snapshot:** Results reflect the IBM synthetic/benchmark HR dataset (`n = 1,470`) and may not generalize to real organizations.",
        ]
    )
    return "\n".join(lines)


def run_eda(
    dataset_path: str | Path | None = None,
    figures_dir: Path = config.EDA_FIGURES_DIR,
    summary_json_path: Path = config.EDA_SUMMARY_JSON_PATH,
    report_md_path: Path = config.EDA_REPORT_PATH,
) -> dict[str, Any]:
    """Execute full Phase 2 EDA pipeline and save figures and structured reports."""
    full_df, meta = load_dataset_with_metadata(dataset_path)
    validation = validate_dataset(full_df, meta)
    train_df, test_df, split_manifest = create_stratified_split(
        full_df,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
    )

    univariate = compute_univariate_summary(train_df)
    bivariate_multivar = compute_bivariate_and_multivariate(train_df)
    saved_figures = _save_eda_figures(
        full_df=full_df,
        train_df=train_df,
        bivariate_tables=bivariate_multivar["bivariate_tables"],
        figures_dir=figures_dir,
    )

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "full_dataset_overview": {
            "filename": meta["filename"],
            "sha256": meta["sha256"],
            "total_records": validation["dimensions"]["total_records"],
            "total_columns": validation["dimensions"]["total_columns"],
            "total_missing_cells": validation["data_quality"]["total_missing_cells"],
            "duplicate_rows": validation["data_quality"]["duplicate_rows"],
            "constant_columns": [
                c["column"] for c in validation["data_quality"]["constant_columns"]
            ],
            "yes_count": validation["target_distribution"]["yes_count"],
            "no_count": validation["target_distribution"]["no_count"],
            "attrition_rate_pct": validation["target_distribution"]["attrition_rate_pct"],
            "retained_rate_pct": validation["target_distribution"]["retained_rate_pct"],
            "imbalance_ratio": validation["target_distribution"][
                "imbalance_ratio_majority_to_minority"
            ],
        },
        "training_partition_overview": {
            "random_state": split_manifest["random_state"],
            "train_records": split_manifest["train_records"],
            "test_records": split_manifest["test_records"],
            "train_distribution": split_manifest["train_distribution"],
        },
        "training_univariate": univariate,
        "training_bivariate_and_multivariate": bivariate_multivar,
        "saved_figures": saved_figures,
    }

    summary_json_path.parent.mkdir(parents=True, exist_ok=True)
    report_md_path.parent.mkdir(parents=True, exist_ok=True)
    summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report_md_path.write_text(_render_eda_markdown(summary), encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = run_eda()
    print(
        f"EDA complete: {len(result['saved_figures'])} figures saved to "
        f"{config.EDA_FIGURES_DIR}"
    )
