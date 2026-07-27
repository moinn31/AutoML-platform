"""
model_selection.py — Phase 8 & 9: Leaderboard + Best Model Selection
"""

from __future__ import annotations

import os
import json
import joblib
import numpy as np
import pandas as pd
from typing import Optional


def _json_safe(value):
    """Convert numpy/pandas values into JSON-safe built-in Python values."""
    if isinstance(value, dict):
        return {str(_json_safe(k)): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    return value


def _write_json_atomic(path: str, data: dict):
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(_json_safe(data), f, indent=2)
    os.replace(tmp_path, path)


# ── Leaderboard ───────────────────────────────────────────────────────────────

CLASSIFICATION_COLS = ["model_name", "accuracy", "precision", "recall", "f1", "auc",
                        "cv_mean", "cv_std", "training_time", "tuned"]
REGRESSION_COLS = ["model_name", "r2", "rmse", "mae", "cv_mean", "cv_std",
                   "training_time", "tuned"]
CLUSTERING_COLS = ["model_name", "silhouette", "n_clusters", "training_time"]


def build_leaderboard(results: list[dict], problem_type: str) -> pd.DataFrame:
    """Convert raw results list to a display-ready leaderboard DataFrame."""
    if problem_type == "classification":
        cols = CLASSIFICATION_COLS
        sort_col = "f1"
    elif problem_type == "regression":
        cols = REGRESSION_COLS
        sort_col = "r2"
    else:
        cols = CLUSTERING_COLS
        sort_col = "silhouette"

    rows = []
    for r in results:
        if r.get("error"):
            rows.append({"model_name": r["model_name"], "error": r["error"]})
            continue
        row = {c: r.get(c) for c in cols}
        row["tuned"] = "✓" if r.get("tuned") else ""
        rows.append(row)

    df = pd.DataFrame(rows)
    # Drop rows that have a non-null "error" value; keep all successful rows
    if "error" in df.columns:
        df = df[df["error"].isna()].copy()
        df = df.drop(columns=["error"], errors="ignore")

    # Keep only the cols that exist
    existing_cols = [c for c in cols if c in df.columns]
    df = df[existing_cols].copy()

    # Sort
    if sort_col in df.columns:
        df = df.sort_values(sort_col, ascending=(sort_col == "rmse")).reset_index(drop=True)

    # Add rank medals
    medals = ["🥇", "🥈", "🥉"] + [str(i + 4) for i in range(len(df))]
    df.insert(0, "rank", medals[:len(df)])

    # Round all numeric cols
    for col in df.select_dtypes(include="number").columns:
        df[col] = df[col].round(4)

    return df


def select_best_model(
    results: list[dict],
    problem_type: str,
    is_binary: bool = True,
    is_imbalanced: bool = False,
) -> dict:
    """
    Select the best model according to the appropriate metric.
    Returns the winning result dict.
    """
    valid = [r for r in results if r.get("error") is None and r.get("model") is not None]
    if not valid:
        raise ValueError("No valid models to select from")

    if problem_type == "classification":
        if is_imbalanced or not is_binary:
            key = "f1"
        elif is_binary:
            key = "auc"
        else:
            key = "accuracy"
    elif problem_type == "regression":
        key = "r2"
    else:
        key = "silhouette"

    def metric_value(result):
        value = result.get(key)
        try:
            return -999 if value is None or not np.isfinite(float(value)) else float(value)
        except (TypeError, ValueError):
            return -999

    best = max(valid, key=metric_value)
    return best


def save_best_model(
    best_result: dict,
    feature_names: list[str],
    problem_type: str,
    label_map: Optional[dict],
    target_col: Optional[str] = None,
    target_metadata: Optional[dict] = None,
    output_dir: str = "eda_output",
) -> dict:
    """
    Save best model + metadata for Phase 12 prediction.
    """
    os.makedirs(output_dir, exist_ok=True)

    model = best_result["model"]
    model_path = os.path.join(output_dir, "best_model.pkl")
    joblib.dump(model, model_path)

    # Feature importance
    fi_df = _extract_feature_importance(model, feature_names)
    fi_path = os.path.join(output_dir, "feature_importance.csv")
    if fi_df is not None:
        fi_df.to_csv(fi_path, index=False)

    # Metrics
    metrics = {k: v for k, v in best_result.items()
               if k not in ("model", "model_path", "error")}
    metrics_path = os.path.join(output_dir, "model_metrics.json")
    _write_json_atomic(metrics_path, metrics)

    # Model metadata
    meta = {
        "model_name": best_result["model_name"],
        "problem_type": problem_type,
        "target_col": target_col,
        "feature_names": feature_names,
        "label_map": label_map,
        "best_params": best_result.get("best_params"),
        "target_metadata": target_metadata or {},
    }
    meta_path = os.path.join(output_dir, "model_meta.json")
    _write_json_atomic(meta_path, meta)

    return {
        "model_path": model_path,
        "metrics_path": metrics_path,
        "fi_path": fi_path,
        "meta_path": meta_path,
        "feature_importance": fi_df,
    }


def _extract_feature_importance(model, feature_names: list[str]) -> Optional[pd.DataFrame]:
    try:
        if hasattr(model, "feature_importances_"):
            fi = model.feature_importances_
        elif hasattr(model, "coef_"):
            coefficients = np.asarray(model.coef_)
            fi = (np.mean(np.abs(coefficients), axis=0)
                  if coefficients.ndim > 1 else np.abs(coefficients))
        else:
            return None

        n = min(len(fi), len(feature_names))
        df = pd.DataFrame({
            "feature": feature_names[:n],
            "importance": fi[:n],
        })
        df = df.sort_values("importance", ascending=False).reset_index(drop=True)
        df["importance"] = df["importance"].round(6)
        return df
    except Exception:
        return None
