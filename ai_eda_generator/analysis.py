"""
analysis.py — Core EDA computation engine.
All heavy Pandas / SciPy / Sklearn logic lives here.
Returns plain Python dicts / DataFrames consumed by visualization.py and notebook_generator.py.
"""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from scipy import stats
from typing import Optional

warnings.filterwarnings("ignore")


# ── Dataset summary ───────────────────────────────────────────────────────────

def dataset_summary(df: pd.DataFrame) -> dict:
    from utils.helpers import memory_usage_mb, infer_column_roles, guess_target_column, detect_duplicate_columns
    roles = infer_column_roles(df)
    target = guess_target_column(df, roles)
    dup_cols = detect_duplicate_columns(df)

    role_counts: dict[str, list] = {}
    for col, role in roles.items():
        role_counts.setdefault(role, []).append(col)

    summary = {
        "n_rows": len(df),
        "n_cols": len(df.columns),
        "memory_mb": round(memory_usage_mb(df), 2),
        "missing_total": int(df.isnull().sum().sum()),
        "missing_pct": round(df.isnull().sum().sum() / df.size * 100, 2),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_pct": round(df.duplicated().mean() * 100, 2),
        "duplicate_cols": dup_cols,
        "roles": roles,
        "role_counts": role_counts,
        "target_column": target,
        "numeric_cols": role_counts.get("numeric_continuous", []) + role_counts.get("numeric_discrete", []),
        "categorical_cols": role_counts.get("categorical", []) + role_counts.get("boolean", []),
        "datetime_cols": role_counts.get("datetime", []),
        "id_cols": role_counts.get("id", []),
        "text_cols": role_counts.get("text", []),
        "constant_cols": role_counts.get("constant", []),
        "near_constant_cols": role_counts.get("near_constant", []),
        "high_cardinality_cols": role_counts.get("high_cardinality", []),
    }
    return summary


# ── Missing values ────────────────────────────────────────────────────────────

def missing_analysis(df: pd.DataFrame) -> pd.DataFrame:
    miss = df.isnull().sum().rename("missing_count")
    miss_pct = (df.isnull().mean() * 100).rename("missing_pct")
    dtype = df.dtypes.astype(str).rename("dtype")
    result = pd.concat([miss, miss_pct, dtype], axis=1)
    result = result[result["missing_count"] > 0].sort_values("missing_pct", ascending=False)
    result["recommendation"] = result.apply(_impute_recommendation, axis=1, args=(df,))
    return result


def _impute_recommendation(row, df):
    col = row.name
    pct = row["missing_pct"]
    if pct > 50:
        return "Consider dropping (>50% missing)"
    if str(row["dtype"]) in ("object", "category", "string"):
        return "Mode imputation or 'Unknown' category"
    series = df[col].dropna()
    # Guard: only compute skew on numeric series
    if not pd.api.types.is_numeric_dtype(series):
        return "Mode imputation or 'Unknown' category"
    sk = abs(series.skew()) if len(series) > 5 else 0
    return "Median imputation (skewed)" if sk > 1 else "Mean imputation (normal-ish)"


# ── Duplicate rows ───────────────────────────────────────────────────────────

def duplicate_analysis(df: pd.DataFrame) -> dict:
    dup_mask = df.duplicated(keep=False)
    return {
        "total_duplicates": int(df.duplicated().sum()),
        "duplicate_pct": round(df.duplicated().mean() * 100, 2),
        "duplicate_preview": df[dup_mask].head(10),
    }


# ── Numeric descriptive stats ─────────────────────────────────────────────────

def numeric_stats(df: pd.DataFrame, numeric_cols: list) -> pd.DataFrame:
    if not numeric_cols:
        return pd.DataFrame()
    sub = df[numeric_cols].select_dtypes(include="number")
    desc = sub.describe(percentiles=[.05, .25, .5, .75, .95]).T
    desc["skewness"] = sub.skew()
    desc["kurtosis"] = sub.kurt()
    desc["cv"] = (sub.std() / sub.mean().replace(0, np.nan) * 100).round(2)
    desc["range"] = sub.max() - sub.min()
    desc["iqr"] = sub.quantile(0.75) - sub.quantile(0.25)
    return desc.round(4)


# ── Categorical frequency ─────────────────────────────────────────────────────

def categorical_stats(df: pd.DataFrame, cat_cols: list) -> dict:
    result = {}
    for col in cat_cols:
        vc = df[col].value_counts(dropna=False)
        result[col] = {
            "freq_table": vc.reset_index().rename(columns={col: "value", "count": "count"}),
            "n_unique": df[col].nunique(),
            "top_value": vc.index[0] if len(vc) else None,
            "top_freq_pct": round(vc.iloc[0] / len(df) * 100, 1) if len(vc) else 0,
            "rare_categories": vc[vc / len(df) < 0.01].index.tolist(),
        }
    return result


def detailed_column_profile(df: pd.DataFrame, summary: dict) -> pd.DataFrame:
    """Return a compact but detailed per-column EDA profile."""
    rows = []
    roles = summary.get("roles", {})
    n_rows = max(len(df), 1)
    for col in df.columns:
        s = df[col]
        non_null = s.dropna()
        row = {
            "column": col,
            "role": roles.get(col, "unknown"),
            "dtype": str(s.dtype),
            "missing_count": int(s.isna().sum()),
            "missing_pct": round(float(s.isna().mean() * 100), 2),
            "unique_count": int(non_null.nunique()),
            "unique_pct": round(float(non_null.nunique() / n_rows * 100), 2),
            "sample_values": ", ".join(map(str, non_null.astype(str).unique()[:5])),
        }
        if pd.api.types.is_numeric_dtype(s):
            row.update({
                "min": round(float(non_null.min()), 4) if len(non_null) else None,
                "max": round(float(non_null.max()), 4) if len(non_null) else None,
                "mean": round(float(non_null.mean()), 4) if len(non_null) else None,
                "median": round(float(non_null.median()), 4) if len(non_null) else None,
                "std": round(float(non_null.std()), 4) if len(non_null) > 1 else None,
                "skewness": round(float(non_null.skew()), 4) if len(non_null) > 2 else None,
                "zero_count": int((s == 0).sum()),
                "negative_count": int((s < 0).sum()),
            })
        else:
            top = non_null.value_counts().head(1)
            row.update({
                "top_value": str(top.index[0]) if len(top) else None,
                "top_freq_pct": round(float(top.iloc[0] / n_rows * 100), 2) if len(top) else None,
            })
        rows.append(row)
    return pd.DataFrame(rows)


# ── Outlier detection ─────────────────────────────────────────────────────────

def outlier_analysis(df: pd.DataFrame, numeric_cols: list) -> dict:
    from config import OUTLIER_ZSCORE_THRESHOLD
    results = {}
    sub = df[numeric_cols].select_dtypes(include="number")

    for col in sub.columns:
        series = sub[col].dropna()
        # IQR
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        iqr_mask = (series < q1 - 1.5 * iqr) | (series > q3 + 1.5 * iqr)
        # Z-score
        z = np.abs(stats.zscore(series, nan_policy="omit"))
        z_mask = z > OUTLIER_ZSCORE_THRESHOLD
        results[col] = {
            "iqr_outliers": int(iqr_mask.sum()),
            "iqr_pct": round(iqr_mask.mean() * 100, 2),
            "zscore_outliers": int(z_mask.sum()),
            "zscore_pct": round(z_mask.mean() * 100, 2),
            "lower_bound": round(float(q1 - 1.5 * iqr), 4),
            "upper_bound": round(float(q3 + 1.5 * iqr), 4),
        }

    # Isolation Forest on full numeric block (if feasible)
    iso_result = {}
    if len(sub) >= 50 and len(sub.columns) >= 1:
        try:
            from sklearn.ensemble import IsolationForest
            X = sub.fillna(sub.median())
            clf = IsolationForest(contamination=0.05, random_state=42, n_jobs=-1)
            preds = clf.fit_predict(X)
            iso_result["isolation_forest_outliers"] = int((preds == -1).sum())
            iso_result["isolation_forest_pct"] = round((preds == -1).mean() * 100, 2)
        except Exception:
            pass

    return {"per_column": results, "isolation_forest": iso_result}


# ── Correlation ───────────────────────────────────────────────────────────────

def correlation_analysis(df: pd.DataFrame, numeric_cols: list) -> dict:
    from config import CORRELATION_HIGH_THRESHOLD
    sub = df[numeric_cols].select_dtypes(include="number")
    if sub.shape[1] < 2:
        return {}

    pearson  = sub.corr(method="pearson")
    spearman = sub.corr(method="spearman")
    kendall  = sub.corr(method="kendall")

    # Pairs with high absolute Pearson correlation (excluding diagonal)
    high_pairs = []
    cols = pearson.columns.tolist()
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = pearson.iloc[i, j]
            if abs(r) >= CORRELATION_HIGH_THRESHOLD:
                high_pairs.append((cols[i], cols[j], round(r, 4)))

    return {
        "pearson":   pearson,
        "spearman":  spearman,
        "kendall":   kendall,
        "high_pairs": sorted(high_pairs, key=lambda x: abs(x[2]), reverse=True),
    }


# ── Statistical tests ─────────────────────────────────────────────────────────

def statistical_tests(df: pd.DataFrame, summary: dict) -> dict:
    from config import ALPHA
    results = {}
    numeric_cols = summary["numeric_cols"]
    cat_cols     = summary["categorical_cols"]
    target       = summary["target_column"]

    sub = df[numeric_cols].select_dtypes(include="number")

    # Normality tests (Shapiro up to 5 000 rows, else KS)
    normality = {}
    for col in sub.columns:
        series = sub[col].dropna()
        if len(series) < 3:
            continue
        if len(series) <= 5000:
            stat, p = stats.shapiro(series.sample(min(5000, len(series)), random_state=42))
            test_name = "Shapiro-Wilk"
        else:
            stat, p = stats.kstest(series, "norm",
                                   args=(series.mean(), series.std()))
            test_name = "Kolmogorov-Smirnov"
        normality[col] = {
            "test": test_name,
            "statistic": round(float(stat), 5),
            "p_value": round(float(p), 5),
            "is_normal": p > ALPHA,
        }
    results["normality"] = normality

    # Chi-square between pairs of categoricals (up to 5 columns)
    chi_results = []
    cat_subset = [c for c in cat_cols if c in df.columns][:5]
    for i in range(len(cat_subset)):
        for j in range(i + 1, len(cat_subset)):
            try:
                ct = pd.crosstab(df[cat_subset[i]], df[cat_subset[j]])
                chi2, p, dof, _ = stats.chi2_contingency(ct)
                chi_results.append({
                    "col1": cat_subset[i], "col2": cat_subset[j],
                    "chi2": round(float(chi2), 4), "p_value": round(float(p), 5),
                    "dof": dof, "significant": p < ALPHA,
                })
            except Exception:
                pass
    results["chi_square"] = chi_results

    # ANOVA / Kruskal-Wallis: numeric vs target (if target is categorical)
    anova_results = []
    if target and target in df.columns and target in cat_cols:
        groups_col = df[target].dropna()
        for col in sub.columns[:8]:
            try:
                groups = [df.loc[groups_col == g, col].dropna() for g in groups_col.unique()]
                groups = [g for g in groups if len(g) >= 5]
                if len(groups) < 2:
                    continue
                # Levene test for equal variances
                lev_stat, lev_p = stats.levene(*groups)
                if lev_p > 0.05:
                    f_stat, f_p = stats.f_oneway(*groups)
                    anova_results.append({
                        "feature": col, "target": target,
                        "test": "One-way ANOVA",
                        "statistic": round(float(f_stat), 4),
                        "p_value": round(float(f_p), 5),
                        "significant": f_p < ALPHA,
                    })
                else:
                    h_stat, h_p = stats.kruskal(*groups)
                    anova_results.append({
                        "feature": col, "target": target,
                        "test": "Kruskal-Wallis",
                        "statistic": round(float(h_stat), 4),
                        "p_value": round(float(h_p), 5),
                        "significant": h_p < ALPHA,
                    })
            except Exception:
                pass
    results["anova_kruskal"] = anova_results

    return results


# ── VIF multicollinearity ─────────────────────────────────────────────────────

def vif_analysis(df: pd.DataFrame, numeric_cols: list) -> pd.DataFrame:
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    sub = df[numeric_cols].select_dtypes(include="number").dropna()
    if sub.shape[1] < 2 or len(sub) < 10:
        return pd.DataFrame()
    try:
        vif_data = pd.DataFrame()
        vif_data["feature"] = sub.columns
        vif_data["VIF"] = [variance_inflation_factor(sub.values, i)
                           for i in range(sub.shape[1])]
        vif_data["VIF"] = vif_data["VIF"].round(2)
        vif_data = vif_data.sort_values("VIF", ascending=False)
        return vif_data
    except Exception:
        return pd.DataFrame()


# ── Feature engineering suggestions ──────────────────────────────────────────

def feature_engineering_suggestions(df: pd.DataFrame, summary: dict,
                                     corr_result: dict, outlier_result: dict) -> list[str]:
    from config import CORRELATION_HIGH_THRESHOLD
    suggestions = []
    roles = summary["roles"]

    # Encoding suggestions
    for col in summary["categorical_cols"]:
        n_u = df[col].nunique()
        if n_u == 2:
            suggestions.append(f"**{col}**: Binary — apply Label Encoding or map to 0/1.")
        elif n_u <= 10:
            suggestions.append(f"**{col}**: Low-cardinality ({n_u} unique) — use One-Hot Encoding.")
        else:
            suggestions.append(f"**{col}**: High-cardinality ({n_u} unique) — consider Target Encoding or frequency encoding.")

    # Scaling
    num_cols = [c for c in summary["numeric_cols"] if c in df.columns]
    if num_cols:
        skewed = [c for c in num_cols if abs(df[c].skew()) > 1 and df[c].min() > 0]
        if skewed:
            suggestions.append(f"**Log Transform** recommended for: {', '.join(skewed[:5])} (right-skewed, positive values).")
        suggestions.append("Apply **StandardScaler** or **MinMaxScaler** to all numeric features before feeding into distance-based models.")

    # Datetime
    for col in summary["datetime_cols"]:
        suggestions.append(f"**{col}**: Extract Year, Month, Day, DayOfWeek, Hour, IsWeekend as new features.")

    # High correlation → interaction
    high_pairs = corr_result.get("high_pairs", [])
    if high_pairs:
        a, b, r = high_pairs[0]
        suggestions.append(f"**{a} × {b}** (r={r}): Highly correlated — consider creating interaction feature or dropping one.")

    # Polynomial
    if len(num_cols) >= 2:
        suggestions.append("Consider **Polynomial Features** (degree=2) for top numeric predictors if using linear models.")

    # Missing-derived binary flags
    miss_df = df.isnull().sum()
    miss_cols = miss_df[miss_df > 0].index.tolist()
    if miss_cols:
        suggestions.append(f"Create **missingness indicator** binary columns for: {', '.join(miss_cols[:5])} — missingness itself may carry signal.")

    return suggestions


# ── Business insights ─────────────────────────────────────────────────────────

def business_insights(df: pd.DataFrame, summary: dict, corr_result: dict,
                       outlier_result: dict, vif_df: pd.DataFrame) -> list[str]:
    from config import MISSING_CRITICAL_THRESHOLD, VIF_HIGH_THRESHOLD
    insights = []

    # Missing
    miss_ser = df.isnull().mean()
    critical_missing = miss_ser[miss_ser > MISSING_CRITICAL_THRESHOLD]
    for col, pct in critical_missing.items():
        insights.append(f"⚠️  **{col}** has {pct*100:.1f}% missing values — consider dropping this column.")

    # ID columns
    for col in summary["id_cols"]:
        insights.append(f"🔑 **{col}** appears to be an identifier column and should NOT be used as a predictor.")

    # Constant / near-constant
    for col in summary["constant_cols"]:
        insights.append(f"🚫 **{col}** is constant — provides no information. Drop it.")
    for col in summary["near_constant_cols"]:
        insights.append(f"⚠️  **{col}** is near-constant — likely low variance predictor.")

    # High correlation
    high_pairs = corr_result.get("high_pairs", [])
    for a, b, r in high_pairs[:3]:
        insights.append(f"🔗 **{a}** and **{b}** are highly correlated (r={r}) — potential multicollinearity. Consider dropping one.")

    # VIF
    if not vif_df.empty:
        high_vif = vif_df[vif_df["VIF"] > VIF_HIGH_THRESHOLD]
        for _, row in high_vif.iterrows():
            insights.append(f"📊 **{row['feature']}** has VIF={row['VIF']} — severe multicollinearity detected.")

    # Class imbalance (if target is categorical)
    target = summary["target_column"]
    if target and target in df.columns and target in summary["categorical_cols"]:
        vc = df[target].value_counts(normalize=True)
        if vc.iloc[0] > 0.80:
            insights.append(f"⚖️  Target **{target}** is imbalanced (dominant class: {vc.index[0]} = {vc.iloc[0]*100:.1f}%). Consider SMOTE or class_weight='balanced'.")

    # Duplicate rows
    if summary["duplicate_pct"] > 5:
        insights.append(f"🗂  **{summary['duplicate_pct']:.1f}%** duplicate rows detected. Removing them is strongly recommended before modelling.")

    # Outliers
    per_col = outlier_result.get("per_column", {})
    heavy_outlier_cols = [c for c, v in per_col.items() if v.get("iqr_pct", 0) > 10]
    if heavy_outlier_cols:
        insights.append(f"📉 Columns with >10% IQR outliers: {', '.join(heavy_outlier_cols[:5])}. Investigate before modelling.")

    if not insights:
        insights.append("✅ No critical data quality issues detected. Dataset appears clean and ready for modelling.")

    return insights


# ── Clean dataset ─────────────────────────────────────────────────────────────

def generate_clean_dataset(df: pd.DataFrame, summary: dict) -> pd.DataFrame:
    """
    Apply conservative automatic cleaning:
    - Drop constant columns
    - Drop duplicate rows
    - Impute missing values (median for numeric, mode for categorical)
    """
    clean = df.copy()

    # Drop constants
    drop_cols = summary["constant_cols"] + summary["duplicate_cols"]
    clean.drop(columns=[c for c in drop_cols if c in clean.columns], inplace=True)

    # Drop duplicate rows
    clean.drop_duplicates(inplace=True)

    # Impute
    for col in clean.columns:
        if clean[col].isnull().any():
            if pd.api.types.is_numeric_dtype(clean[col]):
                clean[col].fillna(clean[col].median(), inplace=True)
            else:
                mode_val = clean[col].mode()
                if not mode_val.empty:
                    clean[col].fillna(mode_val.iloc[0], inplace=True)

    return clean
