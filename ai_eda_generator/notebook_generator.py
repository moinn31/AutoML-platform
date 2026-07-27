"""
notebook_generator.py — Assembles the EDA Jupyter Notebook (.ipynb).
Uses nbformat to build cells programmatically.
All code cells contain self-contained, runnable Python — not placeholder snippets.
"""

from __future__ import annotations

import os
import textwrap
import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell
from typing import Optional

import config


def _md(text: str) -> nbformat.NotebookNode:
    return new_markdown_cell(textwrap.dedent(text).strip())


def _code(text: str) -> nbformat.NotebookNode:
    return new_code_cell(textwrap.dedent(text).strip())


def build_notebook(
    filename: str,
    summary: dict,
    miss_df,
    dup_result: dict,
    num_stats,
    cat_stats: dict,
    corr_result: dict,
    outlier_result: dict,
    stat_results: dict,
    vif_df,
    fe_suggestions: list[str],
    biz_insights: list[str],
    graphs_dir: str,
    # markdown blocks (pre-rendered by insights.py)
    md_intro: str,
    md_missing: str,
    md_duplicates: str,
    md_univariate: str,
    md_correlation: str,
    md_outliers: str,
    md_stat_tests: str,
    md_fe: str,
    md_biz: str,
    md_summary: str,
) -> nbformat.NotebookNode:

    nb = new_notebook()
    nb.metadata.kernelspec = {
        "display_name": "Python 3",
        "language": config.NOTEBOOK_LANGUAGE,
        "name": config.NOTEBOOK_KERNEL,
    }
    nb.metadata.language_info = {"name": config.NOTEBOOK_LANGUAGE}

    cells = []

    # ── 1. Introduction ───────────────────────────────────────────────────────
    cells.append(_md(md_intro))

    # ── 2. Import Libraries ───────────────────────────────────────────────────
    cells.append(_md("## 2 — Import Libraries"))
    cells.append(_code("""
        import warnings
        warnings.filterwarnings('ignore')

        import os, re
        import numpy as np
        import pandas as pd
        import matplotlib.pyplot as plt
        import matplotlib.ticker as mticker
        import seaborn as sns
        import plotly.express as px
        import plotly.graph_objects as go
        from scipy import stats
        from sklearn.ensemble import IsolationForest
        from sklearn.preprocessing import StandardScaler
        import statsmodels.api as sm
        from statsmodels.stats.outliers_influence import variance_inflation_factor
        import missingno as msno
        import nbformat

        sns.set_theme(style='whitegrid', palette='Set2')
        pd.set_option('display.max_columns', None)
        pd.set_option('display.float_format', '{:.4f}'.format)
        print("✅ Libraries loaded")
    """))

    # ── 3. Load Dataset ───────────────────────────────────────────────────────
    cells.append(_md("## 3 — Load Dataset"))
    ext = os.path.splitext(filename)[1].lower()
    if ext in (".xlsx", ".xls"):
        load_code = f"df = pd.read_excel(r'{filename}')"
    else:
        load_code = f"df = pd.read_csv(r'{filename}')"

    cells.append(_code(f"""
        {load_code}
        print(f"Dataset loaded: {{df.shape[0]:,}} rows × {{df.shape[1]}} columns")
        df.head()
    """))

    # ── 4. Dataset Overview ───────────────────────────────────────────────────
    cells.append(_md("## 4 — Dataset Overview"))
    cells.append(_code("""
        print("=== Shape ===")
        print(df.shape)
        print("\\n=== Data Types ===")
        print(df.dtypes)
        print("\\n=== Memory Usage ===")
        print(f"{df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        print("\\n=== Descriptive Statistics ===")
        df.describe(include='all').T
    """))

    # ── 5. Data Types ─────────────────────────────────────────────────────────
    cells.append(_md("## 5 — Data Types & Column Roles"))
    cells.append(_code("""
        dtype_df = pd.DataFrame({
            'dtype': df.dtypes,
            'n_unique': df.nunique(),
            'missing_pct': (df.isnull().mean() * 100).round(2),
            'sample': [df[c].dropna().iloc[0] if df[c].notna().any() else None for c in df.columns]
        })
        dtype_df
    """))

    # ── 6. Missing Values ─────────────────────────────────────────────────────
    cells.append(_md(md_missing))
    cells.append(_code("""
        import missingno as msno
        miss = df.isnull().mean() * 100
        miss = miss[miss > 0].sort_values(ascending=False)

        if miss.empty:
            print("✅ No missing values")
        else:
            fig, axes = plt.subplots(1, 2, figsize=(16, 5))
            # Bar chart
            axes[0].bar(miss.index, miss.values, color=sns.color_palette('Set2', len(miss)))
            axes[0].axhline(50, color='red', linestyle='--', label='50% threshold')
            axes[0].set_xticklabels(miss.index, rotation=45, ha='right')
            axes[0].set_title('Missing Values (%)', fontweight='bold')
            axes[0].set_ylabel('Missing %'); axes[0].legend()

            # Heatmap via missingno
            msno.heatmap(df, ax=axes[1], cmap='YlOrRd', fontsize=8)
            axes[1].set_title('Missing Correlation Heatmap', fontweight='bold')

            plt.tight_layout(); plt.show()
            print(miss.to_frame())
    """))

    # ── 7. Duplicate Analysis ─────────────────────────────────────────────────
    cells.append(_md(md_duplicates))
    cells.append(_code("""
        n_dups = df.duplicated().sum()
        print(f"Duplicate rows: {n_dups:,} ({n_dups/len(df)*100:.2f}%)")
        if n_dups > 0:
            display(df[df.duplicated(keep=False)].head(10))
            # Uncomment to remove:
            # df.drop_duplicates(inplace=True)
            # print(f"After removal: {df.shape}")
    """))

    # ── 8. Univariate Analysis ────────────────────────────────────────────────
    cells.append(_md(md_univariate))
    num_cols_repr = repr(summary["numeric_cols"][:20])
    cells.append(_code(f"""
        numeric_cols = {num_cols_repr}
        numeric_cols = [c for c in numeric_cols if c in df.columns]

        for col in numeric_cols:
            series = df[col].dropna()
            if len(series) < 5:
                continue
            fig, axes = plt.subplots(1, 3, figsize=(15, 4))

            # Histogram + KDE
            axes[0].hist(series, bins='auto', color='#4C72B0', edgecolor='white',
                         alpha=0.85, density=True)
            series.plot.kde(ax=axes[0], color='red', linewidth=1.5)
            axes[0].set_title(f'{{col}} — Histogram & KDE', fontweight='bold')
            axes[0].grid(True, alpha=0.3)

            # Box plot
            axes[1].boxplot(series, vert=True, patch_artist=True,
                            boxprops=dict(facecolor='#4C72B0', alpha=0.7))
            axes[1].set_title(f'{{col}} — Box Plot', fontweight='bold')
            axes[1].grid(True, alpha=0.3)

            # Q-Q plot
            (osm, osr), (slope, intercept, r) = stats.probplot(series, dist='norm')
            axes[2].scatter(osm, osr, alpha=0.5, s=10, color='#4C72B0')
            axes[2].plot(osm, slope * np.array(osm) + intercept, 'r--', linewidth=1.5)
            axes[2].set_title(f'{{col}} — Q-Q Plot (r={{r:.3f}})', fontweight='bold')
            axes[2].set_xlabel('Theoretical Quantiles')
            axes[2].set_ylabel('Sample Quantiles')
            axes[2].grid(True, alpha=0.3)

            skew = series.skew()
            kurt = series.kurt()
            fig.suptitle(f'Distribution: {{col}}  |  skew={{skew:.2f}}, kurt={{kurt:.2f}}',
                         fontsize=12, fontweight='bold', y=1.02)
            plt.tight_layout(); plt.show()
    """))

    # ── 9. Bivariate Analysis ─────────────────────────────────────────────────
    cells.append(_md("## 9 — Bivariate Analysis"))
    cat_cols_repr = repr(summary["categorical_cols"][:15])
    target_repr = repr(summary["target_column"])
    cells.append(_code(f"""
        cat_cols = {cat_cols_repr}
        cat_cols = [c for c in cat_cols if c in df.columns]
        target = {target_repr}

        # Categorical counts
        for col in cat_cols:
            if df[col].nunique() > 30:
                continue
            fig, axes = plt.subplots(1, 2, figsize=(14, 4))
            order = df[col].value_counts().index
            sns.countplot(data=df, x=col, order=order, ax=axes[0], palette='Set2')
            axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=45, ha='right')
            axes[0].set_title(f'{{col}} — Count Plot', fontweight='bold')
            vc = df[col].value_counts()
            axes[1].pie(vc.values[:10], labels=vc.index[:10],
                        autopct='%1.1f%%', startangle=140,
                        colors=sns.color_palette('Set2', min(10, len(vc))))
            axes[1].set_title(f'{{col}} — Proportion', fontweight='bold')
            plt.tight_layout(); plt.show()
    """))

    # ── 10. Multivariate Analysis ─────────────────────────────────────────────
    cells.append(_md("## 10 — Multivariate Analysis"))
    cells.append(_code(f"""
        numeric_cols = {num_cols_repr}
        numeric_cols = [c for c in numeric_cols if c in df.columns][:6]
        target = {target_repr}

        sample_df = df.sample(min(5000, len(df)), random_state=42)
        hue = target if target and target in sample_df.columns and sample_df[target].nunique() <= 8 else None

        if len(numeric_cols) >= 2:
            pair = sns.pairplot(sample_df[numeric_cols + ([hue] if hue and hue not in numeric_cols else [])],
                                hue=hue, diag_kind='kde', plot_kws={{'alpha': 0.5, 's': 15}},
                                palette='Set2')
            pair.figure.suptitle('Pairplot — Numeric Feature Relationships', y=1.02,
                                 fontsize=13, fontweight='bold')
            plt.show()
    """))

    # ── 11. Correlation ───────────────────────────────────────────────────────
    cells.append(_md(md_correlation))
    cells.append(_code(f"""
        numeric_cols = {num_cols_repr}
        numeric_cols = [c for c in numeric_cols if c in df.columns]

        if len(numeric_cols) >= 2:
            pearson = df[numeric_cols].corr(method='pearson')
            n = len(numeric_cols)
            size = max(8, n * 0.7)
            fig, ax = plt.subplots(figsize=(size, size * 0.8))
            mask = np.triu(np.ones_like(pearson, dtype=bool))
            sns.heatmap(pearson, mask=mask, ax=ax, annot=(n <= 20), fmt='.2f',
                        cmap='coolwarm', vmin=-1, vmax=1,
                        square=True, linewidths=0.5)
            ax.set_title('Pearson Correlation Heatmap', fontsize=13, fontweight='bold')
            plt.tight_layout(); plt.show()
    """))

    # ── 12. Outlier Detection ─────────────────────────────────────────────────
    cells.append(_md(md_outliers))
    cells.append(_code(f"""
        numeric_cols = {num_cols_repr}
        numeric_cols = [c for c in numeric_cols if c in df.columns]
        sub = df[numeric_cols].select_dtypes(include='number')

        # Box plots (normalised)
        fig, ax = plt.subplots(figsize=(max(10, len(numeric_cols)), 6))
        sub_norm = (sub - sub.min()) / (sub.max() - sub.min() + 1e-9)
        sub_norm.boxplot(ax=ax, patch_artist=True,
                         medianprops=dict(color='red', linewidth=2))
        ax.set_title('Box Plot — Outlier Overview (min-max normalised)', fontweight='bold')
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
        plt.tight_layout(); plt.show()

        # Violin plots (up to 8 columns)
        if len(numeric_cols) >= 2:
            sub8 = sub[numeric_cols[:8]].melt(var_name='Feature', value_name='Value')
            fig, ax = plt.subplots(figsize=(max(10, len(numeric_cols[:8])), 6))
            sns.violinplot(data=sub8, x='Feature', y='Value', ax=ax,
                           palette='Set2', inner='quartile')
            ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
            ax.set_title('Violin Plot', fontweight='bold')
            plt.tight_layout(); plt.show()

        # IQR outlier table
        iqr_results = []
        for col in numeric_cols:
            s = sub[col].dropna()
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = q3 - q1
            mask = (s < q1 - 1.5*iqr) | (s > q3 + 1.5*iqr)
            iqr_results.append({{'column': col, 'IQR_outliers': int(mask.sum()),
                                 'IQR_pct': round(mask.mean()*100, 2)}})
        print(pd.DataFrame(iqr_results).sort_values('IQR_pct', ascending=False).to_string(index=False))
    """))

    # ── 13. Statistical Tests ─────────────────────────────────────────────────
    cells.append(_md(md_stat_tests))
    cells.append(_code(f"""
        numeric_cols = {num_cols_repr}
        numeric_cols = [c for c in numeric_cols if c in df.columns]
        ALPHA = 0.05

        print("=== Normality Tests ===")
        normality = []
        for col in numeric_cols:
            s = df[col].dropna()
            if len(s) < 3:
                continue
            sample = s.sample(min(5000, len(s)), random_state=42)
            if len(sample) <= 5000:
                stat, p = stats.shapiro(sample)
                test = 'Shapiro-Wilk'
            else:
                stat, p = stats.kstest(sample, 'norm', args=(sample.mean(), sample.std()))
                test = 'KS'
            normality.append({{'feature': col, 'test': test,
                               'statistic': round(float(stat), 5),
                               'p_value': round(float(p), 5),
                               'normal': p > ALPHA}})
        print(pd.DataFrame(normality).to_string(index=False))
    """))

    # ── 14. Feature Engineering ───────────────────────────────────────────────
    cells.append(_md(md_fe))
    cells.append(_code("""
        # Example: Log-transform skewed columns
        # numeric_cols_to_log = ['col1', 'col2']  # fill in from suggestions
        # for col in numeric_cols_to_log:
        #     df[f'{col}_log'] = np.log1p(df[col])

        # Example: One-hot encode
        # df = pd.get_dummies(df, columns=['cat_col'], drop_first=True)

        # Example: Extract datetime parts
        # df['year']   = pd.to_datetime(df['date_col']).dt.year
        # df['month']  = pd.to_datetime(df['date_col']).dt.month
        # df['dow']    = pd.to_datetime(df['date_col']).dt.dayofweek

        print("Feature engineering code blocks above — uncomment and adapt as needed.")
    """))

    # ── 15. Business Insights ─────────────────────────────────────────────────
    cells.append(_md(md_biz))

    # ── 16 & 17. Summary & Conclusion ────────────────────────────────────────
    cells.append(_md(md_summary))

    # ── Clean dataset export ──────────────────────────────────────────────────
    cells.append(_md("## Appendix — Export Cleaned Dataset"))
    drop_cols_repr = repr(summary["constant_cols"])
    cells.append(_code(f"""
        clean_df = df.copy()

        # 1. Drop constant columns
        drop_cols = {drop_cols_repr}
        clean_df.drop(columns=[c for c in drop_cols if c in clean_df.columns], inplace=True)

        # 2. Drop duplicate rows
        clean_df.drop_duplicates(inplace=True)

        # 3. Impute missing values
        for col in clean_df.columns:
            if clean_df[col].isnull().any():
                if pd.api.types.is_numeric_dtype(clean_df[col]):
                    clean_df[col].fillna(clean_df[col].median(), inplace=True)
                else:
                    mode = clean_df[col].mode()
                    if not mode.empty:
                        clean_df[col].fillna(mode.iloc[0], inplace=True)

        clean_df.to_excel('Cleaned_Data.xlsx', index=False)
        print(f"✅ Cleaned dataset saved: {{clean_df.shape[0]:,}} rows × {{clean_df.shape[1]}} columns")
    """))

    nb.cells = cells
    return nb


def save_notebook(nb: nbformat.NotebookNode, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)
