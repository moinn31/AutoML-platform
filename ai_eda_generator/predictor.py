"""
predictor.py — Phase 12: One-Click Prediction Interface
Loads best_model.pkl + feature_pipeline.pkl, applies same transforms,
returns predictions with confidence scores.
"""

from __future__ import annotations

import os
import io
import json
import warnings
import numpy as np
import pandas as pd
import joblib
from typing import Optional

from utils.data_loading import read_csv_bytes

warnings.filterwarnings("ignore")


def load_model_artifacts(output_dir: str = "eda_output") -> dict:
    """
    Load saved model, pipeline, and metadata from output directory.
    Returns dict with all artifacts or raises FileNotFoundError.
    """
    model_path    = os.path.join(output_dir, "best_model.pkl")
    pipeline_path = os.path.join(output_dir, "feature_pipeline.pkl")
    meta_path     = os.path.join(output_dir, "model_meta.json")
    metrics_path  = os.path.join(output_dir, "model_metrics.json")

    artifacts = {}
    artifacts["artifact_warnings"] = []

    if os.path.exists(model_path):
        artifacts["model"] = joblib.load(model_path)
    else:
        raise FileNotFoundError(f"best_model.pkl not found in {output_dir}. Run the ML pipeline first.")

    if os.path.exists(pipeline_path):
        pipeline_bundle = joblib.load(pipeline_path)
        artifacts["pipeline"]      = pipeline_bundle.get("pipeline")
        artifacts["low_variance_selector"] = pipeline_bundle.get("low_variance_selector")
        artifacts["feature_names"] = pipeline_bundle.get("feature_names", [])
        artifacts["pipeline_meta"] = pipeline_bundle.get("meta", {})
        artifacts["target_col"]    = pipeline_bundle.get("target_col")
    else:
        artifacts["pipeline"] = None
        artifacts["low_variance_selector"] = None
        artifacts["feature_names"] = []
        artifacts["pipeline_meta"] = {}
        artifacts["target_col"] = None

    if os.path.exists(meta_path):
        try:
            with open(meta_path, encoding="utf-8") as f:
                meta = json.load(f)
            artifacts["model_name"]    = meta.get("model_name", "Unknown")
            artifacts["problem_type"]  = meta.get("problem_type", "unknown")
            artifacts["target_col"]    = meta.get("target_col") or artifacts.get("target_col")
            artifacts["label_map"]     = meta.get("label_map")
            artifacts["best_params"]   = meta.get("best_params")
            artifacts["target_metadata"] = meta.get("target_metadata", {})
        except json.JSONDecodeError as e:
            artifacts["artifact_warnings"].append(
                f"model_meta.json is corrupted ({e}). Re-save the best model from Phase 8-9."
            )
            artifacts["model_name"]   = "Unknown"
            artifacts["problem_type"] = "unknown"
            artifacts["label_map"]    = None
            artifacts["best_params"]  = None
            artifacts["target_metadata"] = {}
    else:
        artifacts["model_name"]   = "Unknown"
        artifacts["problem_type"] = "unknown"
        artifacts["label_map"]    = None
        artifacts["best_params"]  = None
        artifacts["target_metadata"] = {}

    if os.path.exists(metrics_path):
        try:
            with open(metrics_path, encoding="utf-8") as f:
                artifacts["saved_metrics"] = json.load(f)
        except json.JSONDecodeError as e:
            artifacts["artifact_warnings"].append(
                f"model_metrics.json is corrupted ({e}). Re-save the best model from Phase 8-9."
            )
            artifacts["saved_metrics"] = {}
    else:
        artifacts["saved_metrics"] = {}

    return artifacts


def preprocess_new_data(
    df: pd.DataFrame,
    artifacts: dict,
) -> tuple[np.ndarray, list[str], list[str]]:
    """
    Apply cleaning + feature pipeline to new data.
    Returns (X_transformed, feature_names, warnings_list).
    """
    from cleaning import clean_dataset
    from feature_engineering import engineer_datetime, engineer_binary, detect_column_roles

    warnings_list = []
    df = df.copy()
    pipeline = artifacts.get("pipeline")
    low_variance_selector = artifacts.get("low_variance_selector")
    target_col = artifacts.get("target_col")
    pipeline_meta = artifacts.get("pipeline_meta", {})

    # Remove target column if present in new data
    if target_col and target_col in df.columns:
        df = df.drop(columns=[target_col])
        warnings_list.append(f"ℹ️ Target column '{target_col}' found in new data — excluded from features.")

    # Light cleaning (no target-dependent steps)
    try:
        df, _ = clean_dataset(
            df,
            fix_null_str=True, fix_whitespace=True,
            fix_dup_rows=False, fix_dup_cols=False,
            fix_constants=False, fix_dtypes=True,
            fix_mixed=True, fix_dates=True,
            fix_inf=True, fix_missing=False,
            fix_out=False, fix_rare=False,
        )
    except Exception as e:
        warnings_list.append(f"⚠️ Cleaning error: {e}")

    # Apply the same feature engineering decisions saved during training.
    # Fall back to fresh role detection only for older artifact bundles.
    roles = detect_column_roles(df, target_col=None)

    # Drop same uninformative cols
    saved_drop_cols = pipeline_meta.get("drop_cols")
    drop_cols = saved_drop_cols if saved_drop_cols is not None else (
        roles.get("id", []) + roles.get("drop", []) + roles.get("text", [])
    )
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

    # Binary encoding
    binary_cols = pipeline_meta.get("binary_cols", roles.get("binary", []))
    df, _ = engineer_binary(df, binary_cols)

    # Datetime features
    datetime_cols = pipeline_meta.get("datetime_cols", roles.get("datetime", []))
    if datetime_cols:
        df, _ = engineer_datetime(df, datetime_cols)

    # Log/reflect transforms learned during training. New data should provide
    # original columns, not engineered columns such as ZN_log.
    transform_specs = pipeline_meta.get("numeric_transform_specs", [])
    if transform_specs:
        for spec in transform_specs:
            source = spec.get("source")
            feature = spec.get("feature")
            kind = spec.get("kind")
            if not source or not feature:
                continue
            if source not in df.columns:
                warnings_list.append(
                    f"âš ï¸ Source column '{source}' missing; cannot create '{feature}'."
                )
                continue
            if kind == "log1p":
                df[feature] = np.log1p(df[source].clip(lower=0))
            elif kind == "reflect_log1p":
                max_value = spec.get("max_value")
                if max_value is None:
                    max_value = df[source].max()
                df[feature] = np.log1p(np.maximum(float(max_value) - df[source], 0))
    else:
        for col in roles.get("numeric", []):
            if col in df.columns:
                series = df[col].dropna()
                if len(series) > 0 and series.skew() > 1 and series.min() >= 0:
                    df[f"{col}_log"] = np.log1p(df[col])

    # Apply pipeline
    fallback_numeric_cols = pipeline_meta.get("fallback_numeric_cols", [])
    if fallback_numeric_cols:
        for c in fallback_numeric_cols:
            if c not in df.columns:
                df[c] = 0.0
                warnings_list.append(f"Warning: column '{c}' missing in new data; filled with 0.")
        X = df[fallback_numeric_cols].replace([np.inf, -np.inf], np.nan)
        X = X.fillna(X.median(numeric_only=True)).values
        return X, fallback_numeric_cols, warnings_list

    if pipeline is not None:
        try:
            # Select only cols the pipeline expects
            num_cols   = pipeline_meta.get("numeric_cols", [])
            cat_low    = pipeline_meta.get("cat_low_cols", [])
            cat_high   = pipeline_meta.get("cat_high_cols", [])
            needed     = num_cols + cat_low + cat_high

            # Fill missing columns with 0 / 'Unknown'
            for c in needed:
                if c not in df.columns:
                    if c in num_cols:
                        df[c] = 0.0
                        warnings_list.append(f"⚠️ Column '{c}' missing in new data — filled with 0.")
                    else:
                        df[c] = "Unknown"
                        warnings_list.append(f"⚠️ Column '{c}' missing in new data — filled with 'Unknown'.")

            X = pipeline.transform(df[needed])
            X = np.asarray(X, dtype=float)
            X[~np.isfinite(X)] = np.nan
            fill_values = pipeline_meta.get("non_finite_fill_values", [])
            for col_idx in range(X.shape[1]):
                configured = fill_values[col_idx] if col_idx < len(fill_values) else 0.0
                X[np.isnan(X[:, col_idx]), col_idx] = configured
            if low_variance_selector is not None:
                X = low_variance_selector.transform(X)
            feature_names = artifacts.get("feature_names", [])
        except Exception as e:
            warnings_list.append(f"⚠️ Pipeline transform error: {e} — falling back to raw numeric columns.")
            raise ValueError(
                f"Saved feature pipeline could not transform this file: {e}. "
                "Prediction was stopped to avoid incompatible features."
            ) from e
    else:
        raise ValueError(
            "No saved feature pipeline is available. Re-run Feature Engineering, "
            "Training, and Leaderboard before prediction."
        )

    return X, feature_names, warnings_list


def predict(
    new_df: pd.DataFrame,
    artifacts: dict,
    include_confidence: bool = True,
    preprocessed: Optional[tuple[np.ndarray, list[str], list[str]]] = None,
) -> pd.DataFrame:
    """
    Run predictions on new_df using loaded artifacts.
    Returns DataFrame with prediction columns appended.
    """
    model = artifacts["model"]
    problem_type = artifacts.get("problem_type", "classification")
    label_map = artifacts.get("label_map")

    if preprocessed is None:
        X, feature_names, warn = preprocess_new_data(new_df, artifacts)
    else:
        X, feature_names, warn = preprocessed
    result_df = new_df.copy()
    result_df["_warnings"] = "; ".join(warn) if warn else ""

    expected_features = getattr(model, "n_features_in_", None)
    if expected_features is not None and X.shape[1] != expected_features:
        raise ValueError(
            f"Model expects {expected_features} features but preprocessing produced {X.shape[1]}. "
            "The model and feature-pipeline artifacts do not match."
        )
    predictions = model.predict(X)

    if problem_type == "classification":
        # Decode labels
        if label_map:
            inv_map = {v: k for k, v in label_map.items()}
            decoded = [inv_map.get(int(p), str(p)) for p in predictions]
        else:
            decoded = [str(p) for p in predictions]
        result_df["prediction"] = decoded

        # Confidence / probability
        if include_confidence and hasattr(model, "predict_proba"):
            try:
                probs = model.predict_proba(X)
                result_df["confidence"] = probs.max(axis=1).round(4)
                # All class probabilities for binary
                if probs.shape[1] == 2:
                    classes = list(label_map.keys()) if label_map else [0, 1]
                    result_df[f"prob_{classes[0]}"] = probs[:, 0].round(4)
                    result_df[f"prob_{classes[1]}"] = probs[:, 1].round(4)
            except Exception:
                pass

    else:  # regression
        result_df["prediction"] = np.round(predictions, 4)
        currency_units = artifacts.get("target_metadata", {}).get("currency_units", [])
        if len(currency_units) == 1:
            result_df["prediction_unit"] = currency_units[0]

    return result_df


def batch_predict_from_file(
    file_bytes: bytes,
    filename: str,
    artifacts: dict,
    sheet_name: Optional[str] = None,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Load new data file, run predictions, return (result_df, warnings).
    """
    ext = os.path.splitext(filename)[1].lower()
    if ext in (".xlsx", ".xls"):
        df = pd.read_excel(io.BytesIO(file_bytes), sheet_name=sheet_name or 0)
    else:
        df = read_csv_bytes(file_bytes)

    preprocessed = preprocess_new_data(df, artifacts)
    result_df = predict(df, artifacts, preprocessed=preprocessed)
    preproc_warnings = preprocessed[2]
    return result_df, preproc_warnings
