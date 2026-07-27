"""
feature_engineering.py — Phase 3: Automatic Feature Engineering
Detects column roles and applies appropriate transformations.
Returns (engineered_df, feature_pipeline, feature_report).
"""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
import joblib
import os
from typing import Optional

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    StandardScaler, MinMaxScaler, LabelEncoder,
    OneHotEncoder, FunctionTransformer, OrdinalEncoder
)
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold

warnings.filterwarnings("ignore")


# ── Column role detection ─────────────────────────────────────────────────────

def detect_column_roles(df: pd.DataFrame, target_col: Optional[str] = None) -> dict:
    """Categorise all non-target columns into engineering roles."""
    roles = {
        "numeric": [],
        "categorical_low": [],   # <= 10 unique
        "categorical_high": [],  # > 10 unique
        "binary": [],
        "datetime": [],
        "text": [],
        "id": [],
        "target": [],
        "drop": [],
    }
    for col in df.columns:
        if col == target_col:
            roles["target"].append(col)
            continue
        series = df[col].dropna()
        n_unique = series.nunique()
        dtype = df[col].dtype

        # ID heuristic
        col_lower = str(col).lower()
        col_key = "".join(ch for ch in col_lower if ch.isalnum())
        if (col_key == "id" or col_key.endswith("id")
                or any(kw in col_lower for kw in ["uuid", "index"])):
            if n_unique / max(len(df), 1) > 0.9:
                roles["id"].append(col)
                continue

        # Constant
        if n_unique <= 1:
            roles["drop"].append(col)
            continue

        # Datetime
        if pd.api.types.is_datetime64_any_dtype(dtype):
            roles["datetime"].append(col)
            continue

        # Numeric
        if pd.api.types.is_numeric_dtype(dtype):
            if n_unique == 2:
                roles["binary"].append(col)
            else:
                roles["numeric"].append(col)
            continue

        # Object/string
        if (pd.api.types.is_object_dtype(dtype)
                or pd.api.types.is_string_dtype(dtype)
                or isinstance(dtype, pd.CategoricalDtype)):
            avg_len = series.astype(str).str.len().mean()
            if avg_len > 50:
                roles["text"].append(col)
            elif set(series.unique()) <= {0, 1, "0", "1", True, False,
                                          "yes", "no", "Yes", "No", "Y", "N",
                                          "true", "false", "True", "False"}:
                roles["binary"].append(col)
            elif n_unique <= 10:
                roles["categorical_low"].append(col)
            elif n_unique <= 50:
                roles["categorical_high"].append(col)
            else:
                roles["categorical_high"].append(col)
    return roles


# ── Numeric transformations ────────────────────────────────────────────────────

def engineer_numeric(df: pd.DataFrame, cols: list[str], target_col: Optional[str]) -> tuple[pd.DataFrame, list[str]]:
    """Apply log transform to right-skewed positive columns."""
    new_features = []
    for col in cols:
        if col not in df.columns:
            continue
        series = df[col].dropna()
        if len(series) < 5:
            continue
        skew = series.skew()
        if skew > 1 and series.min() >= 0:
            df[f"{col}_log"] = np.log1p(df[col])
            new_features.append(f"{col}_log")
        elif skew < -1:
            # Reflect and log for left-skewed
            max_val = series.max()
            df[f"{col}_reflect_log"] = np.log1p(max_val - df[col])
            new_features.append(f"{col}_reflect_log")
    return df, new_features


def engineer_datetime(df: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Extract temporal features from datetime columns."""
    new_features = []
    for col in cols:
        if col not in df.columns:
            continue
        try:
            dt = pd.to_datetime(df[col], errors="coerce")
            prefix = f"{col}"
            df[f"{prefix}_year"] = dt.dt.year
            df[f"{prefix}_month"] = dt.dt.month
            df[f"{prefix}_day"] = dt.dt.day
            df[f"{prefix}_dayofweek"] = dt.dt.dayofweek
            df[f"{prefix}_quarter"] = dt.dt.quarter
            df[f"{prefix}_is_weekend"] = (dt.dt.dayofweek >= 5).astype(int)
            if dt.dt.hour.notna().any():
                df[f"{prefix}_hour"] = dt.dt.hour
                new_features.append(f"{prefix}_hour")
            new_cols = [f"{prefix}_year", f"{prefix}_month", f"{prefix}_day",
                        f"{prefix}_dayofweek", f"{prefix}_quarter", f"{prefix}_is_weekend"]
            new_features.extend(new_cols)
            df = df.drop(columns=[col], errors="ignore")
        except Exception:
            pass
    return df, new_features


def engineer_binary(df: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Map binary columns to 0/1."""
    TRUE_VALS = {"1", "yes", "y", "true", "t", 1, True}
    FALSE_VALS = {"0", "no", "n", "false", "f", 0, False}
    true_text = {str(v).lower() for v in TRUE_VALS}
    false_text = {str(v).lower() for v in FALSE_VALS}
    for col in cols:
        if col not in df.columns:
            continue
        def encode(value):
            if pd.isna(value):
                return np.nan
            normalised = str(value).lower().strip()
            if normalised in true_text:
                return 1.0
            if normalised in false_text:
                return 0.0
            return np.nan
        df[col] = df[col].apply(encode)
    return df, []


# ── Sklearn pipeline builder ──────────────────────────────────────────────────

def build_sklearn_pipeline(
    numeric_cols: list[str],
    cat_low_cols: list[str],
    cat_high_cols: list[str],
    scale_method: str = "standard",
) -> tuple[ColumnTransformer, dict]:
    """
    Build a ColumnTransformer pipeline:
    - Numeric: impute median → scale
    - Low-cardinality categorical: impute mode → OHE
    - High-cardinality categorical: impute mode → OrdinalEncoder
    """
    transformers = []

    if numeric_cols:
        scaler = StandardScaler() if scale_method == "standard" else MinMaxScaler()
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", scaler),
        ])
        transformers.append(("num", num_pipe, numeric_cols))

    if cat_low_cols:
        cat_low_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        transformers.append(("cat_low", cat_low_pipe, cat_low_cols))

    if cat_high_cols:
        cat_high_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ])
        transformers.append(("cat_high", cat_high_pipe, cat_high_cols))

    ct = ColumnTransformer(transformers=transformers, remainder="drop")
    meta = {
        "numeric_cols": numeric_cols,
        "cat_low_cols": cat_low_cols,
        "cat_high_cols": cat_high_cols,
        "scale_method": scale_method,
    }
    return ct, meta


# ── Main feature engineering entry point ──────────────────────────────────────

def run_feature_engineering(
    df: pd.DataFrame,
    target_col: Optional[str] = None,
    scale_method: str = "standard",
    apply_log: bool = True,
    apply_datetime: bool = True,
    apply_low_variance_removal: bool = True,
    variance_threshold: float = 0.01,
    output_dir: str = "eda_output",
) -> dict:
    """
    Full feature engineering pipeline.
    Returns:
        engineered_df: DataFrame after all transforms
        X_transformed: numpy array ready for ML
        pipeline: fitted ColumnTransformer
        feature_names: list of feature names after transform
        roles: detected column roles
        new_features: list of engineered column names
        report: text summary
    """
    os.makedirs(output_dir, exist_ok=True)
    df = df.copy()
    new_features_all = []
    report_lines = []
    numeric_transform_specs = []

    # 1. Detect roles
    roles = detect_column_roles(df, target_col)
    report_lines.append(f"Detected roles: {roles}")

    # 2. Drop ID + constant + text + high-card cols
    drop_cols = roles["id"] + roles["drop"] + roles["text"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")
    report_lines.append(f"Dropped {len(drop_cols)} uninformative columns: {drop_cols}")

    # 3. Binary encoding
    df, nf = engineer_binary(df, roles["binary"])
    # binary cols are now numeric

    # 4. Datetime features
    if apply_datetime and roles["datetime"]:
        df, nf = engineer_datetime(df, roles["datetime"])
        new_features_all += nf
        report_lines.append(f"Datetime features created: {nf}")

    # 5. Log transform skewed numerics
    if apply_log and roles["numeric"]:
        for col in roles["numeric"]:
            if col not in df.columns:
                continue
            series = df[col].dropna()
            if len(series) < 5:
                continue
            skew = series.skew()
            if skew > 1 and series.min() >= 0:
                numeric_transform_specs.append({
                    "source": col,
                    "feature": f"{col}_log",
                    "kind": "log1p",
                })
            elif skew < -1:
                numeric_transform_specs.append({
                    "source": col,
                    "feature": f"{col}_reflect_log",
                    "kind": "reflect_log1p",
                    "max_value": float(series.max()),
                })
        df, nf = engineer_numeric(df, roles["numeric"], target_col)
        new_features_all += nf
        report_lines.append(f"Log-transformed features: {nf}")

    # 6. Re-detect column types for pipeline
    if target_col and target_col in df.columns:
        target_series = df[target_col].copy()
        df_features = df.drop(columns=[target_col])
    else:
        target_series = None
        df_features = df.copy()

    # After engineering, re-detect roles for pipeline
    roles2 = detect_column_roles(df_features, target_col=None)
    num_cols_final = roles2["numeric"] + roles2["binary"]
    cat_low_final = roles2["categorical_low"]
    cat_high_final = roles2["categorical_high"]

    # 7. Build & fit sklearn pipeline
    pipeline, meta = build_sklearn_pipeline(num_cols_final, cat_low_final, cat_high_final, scale_method)

    X = df_features
    if len(X) > 0 and (num_cols_final or cat_low_final or cat_high_final):
        try:
            X_transformed = pipeline.fit_transform(X)
        except Exception as e:
            report_lines.append(f"Pipeline fit failed: {e}")
            X_transformed = None
    else:
        X_transformed = None

    if X_transformed is None:
        fallback_num = df_features.select_dtypes(include="number").columns.tolist()
        if fallback_num:
            fallback_df = df_features[fallback_num].copy()
            fallback_df = fallback_df.replace([np.inf, -np.inf], np.nan)
            fallback_df = fallback_df.fillna(fallback_df.median(numeric_only=True))
            X_transformed = fallback_df.values
            feature_names = fallback_num.copy()
            meta["fallback_numeric_cols"] = fallback_num
            report_lines.append(
                f"Used raw numeric fallback with {len(fallback_num)} columns because the transformer produced no matrix."
            )

    # Some source columns can be entirely missing or contain infinities. A
    # transformer may therefore still emit NaN/inf despite its imputers.
    # Learn deterministic per-feature fill values and persist them for the
    # prediction path so every estimator receives a finite matrix.
    if X_transformed is not None:
        X_transformed = np.asarray(X_transformed, dtype=float)
        X_transformed[~np.isfinite(X_transformed)] = np.nan
        finite_fill_values = []
        for col_idx in range(X_transformed.shape[1]):
            column = X_transformed[:, col_idx]
            finite = column[np.isfinite(column)]
            fill_value = float(np.median(finite)) if finite.size else 0.0
            column[np.isnan(column)] = fill_value
            finite_fill_values.append(fill_value)
        meta["non_finite_fill_values"] = finite_fill_values
        report_lines.append("Sanitised transformed features so no NaN or infinite values remain.")

    # 8. Feature names
    if "feature_names" not in locals():
        feature_names = []
        try:
            feature_names = list(pipeline.get_feature_names_out())
        except Exception:
            try:
                for name, trans, cols in pipeline.transformers_:
                    if hasattr(trans, "get_feature_names_out"):
                        feature_names += list(trans.get_feature_names_out())
                    else:
                        feature_names += list(cols)
            except Exception:
                feature_names = [f"feature_{i}" for i in range(
                    X_transformed.shape[1] if X_transformed is not None else 0)]

    # Clean feature names
    feature_names = [str(n).replace("num__", "").replace("cat_low__", "").replace("cat_high__", "") for n in feature_names]

    # 9. Low-variance removal (on transformed array)
    removed_low_var = []
    low_variance_selector = None
    if apply_low_variance_removal and X_transformed is not None and X_transformed.shape[1] > 1:
        try:
            sel = VarianceThreshold(threshold=variance_threshold)
            X_transformed = sel.fit_transform(X_transformed)
            low_variance_selector = sel
            mask = sel.get_support()
            removed_low_var = [feature_names[i] for i, keep in enumerate(mask) if not keep]
            feature_names = [feature_names[i] for i, keep in enumerate(mask) if keep]
            if removed_low_var:
                report_lines.append(f"Removed {len(removed_low_var)} low-variance features: {removed_low_var}")
        except Exception:
            pass

    # 10. Save pipeline
    pipeline_path = os.path.join(output_dir, "feature_pipeline.pkl")
    meta.update({
        "drop_cols": drop_cols,
        "binary_cols": roles["binary"],
        "datetime_cols": roles["datetime"],
        "numeric_transform_specs": numeric_transform_specs,
        "apply_low_variance_removal": low_variance_selector is not None,
        "variance_threshold": variance_threshold,
    })
    joblib.dump({
        "pipeline": pipeline,
        "low_variance_selector": low_variance_selector,
        "meta": meta,
        "feature_names": feature_names,
        "target_col": target_col,
    }, pipeline_path)

    # 11. Create engineered DataFrame (from transformed array)
    engineered_df = df_features  # raw (pre-pipeline) for display
    if X_transformed is not None and len(feature_names) == X_transformed.shape[1]:
        engineered_df_scaled = pd.DataFrame(X_transformed, columns=feature_names)
        if target_series is not None:
            engineered_df_scaled[target_col] = target_series.values
    else:
        engineered_df_scaled = engineered_df

    report = "\n".join(report_lines)
    return {
        "engineered_df": engineered_df,
        "engineered_df_scaled": engineered_df_scaled if X_transformed is not None else engineered_df,
        "X_transformed": X_transformed,
        "y": target_series,
        "pipeline": pipeline,
        "meta": meta,
        "feature_names": feature_names,
        "target_col": target_col,
        "low_variance_selector": low_variance_selector,
        "roles": roles,
        "new_features": new_features_all,
        "removed_low_var": removed_low_var,
        "pipeline_path": pipeline_path,
        "report": report,
    }
