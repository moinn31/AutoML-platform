"""
insights.py — Generates human-readable, AI-style markdown commentary
              for every EDA section, mirroring what a senior data scientist
              would write manually.
"""

from __future__ import annotations

import pandas as pd
import numpy as np
from typing import Optional


# ─── Section markdown blocks ─────────────────────────────────────────────────

def intro_markdown(filename: str, summary: dict) -> str:
    return f"""
## 1 — Introduction

**Dataset:** `{filename}`

This notebook presents a complete Exploratory Data Analysis (EDA) of the dataset.
The analysis was generated automatically by the **AI Universal EDA Generator** and follows
the same rigorous steps a senior data scientist would perform manually.

| Property | Value |
|---|---|
| Rows | {summary['n_rows']:,} |
| Columns | {summary['n_cols']} |
| Memory | {summary['memory_mb']} MB |
| Missing values | {summary['missing_pct']}% |
| Duplicate rows | {summary['duplicate_pct']}% |
| Suspected target | `{summary['target_column'] or 'Not detected'}` |

### Column Roles Detected
- **Numeric (continuous):** {len(summary['role_counts'].get('numeric_continuous', []))} columns
- **Numeric (discrete):** {len(summary['role_counts'].get('numeric_discrete', []))} columns
- **Categorical:** {len(summary['role_counts'].get('categorical', []))} columns
- **Boolean:** {len(summary['role_counts'].get('boolean', []))} columns
- **Datetime:** {len(summary['role_counts'].get('datetime', []))} columns
- **ID-like:** {len(summary['role_counts'].get('id', []))} columns
- **Text:** {len(summary['role_counts'].get('text', []))} columns
- **Constant:** {len(summary['role_counts'].get('constant', []))} columns

> ℹ️  ID columns should be excluded from modelling.
> Constant columns carry no predictive value and should be dropped.
""".strip()


def missing_markdown(miss_df: pd.DataFrame) -> str:
    if miss_df.empty:
        return "## 6 — Missing Value Analysis\n\n✅ **No missing values detected.** The dataset is complete."

    worst = miss_df.index[0]
    worst_pct = miss_df["missing_pct"].iloc[0]
    n_affected = len(miss_df)

    return f"""
## 6 — Missing Value Analysis

This dataset contains **{n_affected} column(s)** with missing values.

The column with the highest proportion of missing data is **`{worst}`** at **{worst_pct:.1f}%**.

### Recommendations
{miss_df[['missing_pct', 'recommendation']].to_markdown()}

> ⚠️  Columns with >50% missing values are typically dropped before modelling.
> For skewed numeric distributions, **median imputation** is preferred over mean imputation
> because it is robust to the influence of extreme values.
""".strip()


def duplicate_markdown(dup_result: dict) -> str:
    total = dup_result["total_duplicates"]
    pct   = dup_result["duplicate_pct"]
    if total == 0:
        return "## 7 — Duplicate Analysis\n\n✅ **No duplicate rows found.**"

    return f"""
## 7 — Duplicate Analysis

**{total:,} duplicate rows** were detected ({pct:.1f}% of the dataset).

Duplicate records can arise from:
- Data pipeline errors (double ingestion)
- Sensor / logging repeats
- Merge/join errors

**Recommendation:** Remove duplicates before training any model to avoid data leakage
and inflated performance metrics.  Use `df.drop_duplicates(inplace=True)`.
""".strip()


def univariate_markdown(numeric_stats: pd.DataFrame) -> str:
    if numeric_stats.empty:
        return "## 8 — Univariate Analysis\n\nNo numeric columns found for univariate analysis."

    highly_skewed = numeric_stats[abs(numeric_stats["skewness"]) > 1].index.tolist()
    normal_like   = numeric_stats[abs(numeric_stats["skewness"]) <= 0.5].index.tolist()

    text = "## 8 — Univariate Analysis\n\n"
    text += "Each numeric column is analysed with a **Histogram + KDE**, **Box Plot**, and **Q-Q Plot**.\n\n"

    if highly_skewed:
        text += f"**Highly skewed columns (|skew| > 1):** {', '.join(highly_skewed[:8])}  \n"
        text += "→ These may benefit from a log or Box-Cox transform before modelling.\n\n"
    if normal_like:
        text += f"**Approximately normal columns:** {', '.join(normal_like[:8])}\n\n"

    text += "> The Q-Q plot compares observed quantiles against a theoretical normal distribution.\n"
    text += "> Points lying on the red diagonal indicate normality.\n"
    return text.strip()


def correlation_markdown(corr_result: dict) -> str:
    high_pairs = corr_result.get("high_pairs", [])
    text = "## 11 — Correlation Analysis\n\n"
    text += ("Pearson, Spearman, and Kendall correlation matrices were computed.\n"
             "The heatmap below shows the **Pearson** correlations (lower triangle).\n\n")

    if high_pairs:
        text += "### Highly Correlated Pairs (|r| ≥ threshold)\n\n"
        text += "| Feature A | Feature B | Pearson r |\n|---|---|---|\n"
        for a, b, r in high_pairs[:10]:
            direction = "positive" if r > 0 else "negative"
            text += f"| {a} | {b} | {r} ({direction}) |\n"
        text += "\n> ⚠️  High correlation between predictors indicates multicollinearity. "
        text += "Consider removing redundant features or applying PCA.\n"
    else:
        text += "✅ No pairs of features exceed the high-correlation threshold.\n"
    return text.strip()


def outlier_markdown(outlier_result: dict) -> str:
    per_col = outlier_result.get("per_column", {})
    iso     = outlier_result.get("isolation_forest", {})

    text = "## 12 — Outlier Detection\n\n"
    text += ("Outliers were detected using two complementary methods:\n"
             "1. **IQR Method** — flags values outside [Q1 − 1.5×IQR, Q3 + 1.5×IQR]\n"
             "2. **Z-Score Method** — flags values with |z| > 3.0\n\n")

    high_iqr = {c: v for c, v in per_col.items() if v.get("iqr_pct", 0) > 10}
    if high_iqr:
        text += "### Columns with >10% IQR Outliers\n\n"
        for col, v in list(high_iqr.items())[:8]:
            text += f"- **{col}**: {v['iqr_pct']:.1f}% IQR | {v['zscore_pct']:.1f}% Z-score\n"
        text += "\n"

    if iso:
        text += f"**Isolation Forest** flagged **{iso.get('isolation_forest_outliers', 0):,}** rows "
        text += f"({iso.get('isolation_forest_pct', 0):.1f}%) as global outliers.\n\n"

    text += ("> **Recommendation:** Do not remove outliers blindly. "
             "Investigate whether they are data errors or genuine extreme events. "
             "For tree-based models, outliers are less problematic than for linear models.\n")
    return text.strip()


def statistical_tests_markdown(stat_results: dict) -> str:
    normality = stat_results.get("normality", {})
    chi2_list = stat_results.get("chi_square", [])
    anova_list = stat_results.get("anova_kruskal", [])

    text = "## 13 — Statistical Tests\n\n"

    if normality:
        text += "### Normality Tests\n\n"
        text += "| Feature | Test | Statistic | p-value | Normal? |\n|---|---|---|---|---|\n"
        for col, res in list(normality.items())[:12]:
            normal = "✅ Yes" if res["is_normal"] else "❌ No"
            text += f"| {col} | {res['test']} | {res['statistic']} | {res['p_value']} | {normal} |\n"
        text += "\n> α = 0.05. A p-value < 0.05 rejects the null hypothesis of normality.\n\n"

    if chi2_list:
        text += "### Chi-Square Tests (Categorical Independence)\n\n"
        text += "| Col A | Col B | χ² | p-value | Significant? |\n|---|---|---|---|---|\n"
        for r in chi2_list[:8]:
            sig = "✅ Yes" if r["significant"] else "No"
            text += f"| {r['col1']} | {r['col2']} | {r['chi2']} | {r['p_value']} | {sig} |\n"
        text += "\n"

    if anova_list:
        text += "### ANOVA / Kruskal-Wallis (Feature vs Target)\n\n"
        text += "| Feature | Test | Statistic | p-value | Significant? |\n|---|---|---|---|---|\n"
        for r in anova_list[:8]:
            sig = "✅ Yes" if r["significant"] else "No"
            text += f"| {r['feature']} | {r['test']} | {r['statistic']} | {r['p_value']} | {sig} |\n"

    return text.strip()


def feature_engineering_markdown(suggestions: list[str]) -> str:
    text = "## 14 — Feature Engineering Suggestions\n\n"
    if not suggestions:
        return text + "No specific feature engineering recommendations at this time."
    for s in suggestions:
        text += f"- {s}\n"
    return text.strip()


def business_insights_markdown(insights: list[str]) -> str:
    text = "## 15 — Business Insights & Data Quality Flags\n\n"
    if not insights:
        return text + "✅ No critical issues found."
    for ins in insights:
        text += f"{ins}\n\n"
    return text.strip()


def final_summary_markdown(summary: dict, suggestions: list[str], insights: list[str]) -> str:
    return f"""
## 16 — Final Summary

| Aspect | Finding |
|---|---|
| Rows | {summary['n_rows']:,} |
| Columns | {summary['n_cols']} |
| Missing | {summary['missing_pct']}% |
| Duplicates | {summary['duplicate_pct']}% |
| Target | `{summary['target_column'] or 'Not detected'}` |
| ID columns | {len(summary['id_cols'])} — exclude from modelling |
| Constant columns | {len(summary['constant_cols'])} — drop |
| High-cardinality | {len(summary['high_cardinality_cols'])} — encode carefully |

### Recommended Pre-Processing Pipeline

1. Drop constant and near-constant columns
2. Remove duplicate rows
3. Impute missing values (median for numeric, mode/`'Unknown'` for categorical)
4. Apply feature engineering suggestions above
5. Encode categorical variables
6. Scale numeric features
7. Validate VIF < 10 after encoding
8. Train-test split BEFORE any further transformations to prevent data leakage

## 17 — Conclusion

This EDA has revealed the key characteristics, quality issues, and structural patterns
in the dataset. The insights above should guide the feature engineering and modelling
phases. Always revisit EDA after feature engineering to confirm assumptions hold on
the transformed data.
""".strip()
