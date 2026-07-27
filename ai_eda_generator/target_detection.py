"""
target_detection.py — Phase 4 & 5: Target column detection + ML problem type detection
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Optional


TARGET_KEYWORDS = [
    "target", "label", "churn", "fraud", "default", "outcome", "class",
    "output", "result", "prediction", "response", "survived", "approved",
    "conversion", "status", "y", "failure", "quality", "sale_price",
    "saleprice", "price", "revenue", "profit", "score", "rating",
    "demand", "is_", "has_", "will_",
]


def coerce_numeric_like(series: pd.Series) -> tuple[pd.Series, float]:
    """Parse numbers stored as formatted text, including currency amounts.

    Currency symbols, mojibake prefixes, spaces, and thousands separators are
    removed while decimal points and signs are retained. The returned ratio is
    the share of non-missing source values that parsed successfully.
    """
    source = series.copy()
    non_missing = source.notna()
    text = source.astype("string").str.strip()
    negative = text.str.match(r"^\(.*\)$", na=False)
    cleaned = text.str.replace(",", "", regex=False)
    cleaned = cleaned.str.replace(r"[^0-9.+-]", "", regex=True)
    cleaned = cleaned.mask(negative, "-" + cleaned.str.replace(r"[()]", "", regex=True))
    numeric = pd.to_numeric(cleaned, errors="coerce")
    denominator = int(non_missing.sum())
    parse_rate = float(numeric[non_missing].notna().mean()) if denominator else 0.0
    return numeric, parse_rate


def detect_currency_units(series: pd.Series) -> list[str]:
    """Detect explicit currency markers without guessing conversion rates."""
    text = series.dropna().astype(str).str.strip()
    units = set()
    if text.str.contains(r"\$", regex=True).any():
        units.add("USD ($)")
    if text.str.contains("£", regex=False).any() or text.str.contains("Â£", regex=False).any():
        units.add("GBP (£)")
    if text.str.contains("₹", regex=False).any():
        units.add("INR (₹)")
    if text.str.contains("₦", regex=False).any():
        units.add("NGN (₦)")
    # A leading '?' in this dataset is a damaged/unknown symbol. Never assume
    # that it means INR, NGN, or another currency.
    if text.str.match(r"^\s*\?", na=False).any():
        units.add("UNKNOWN (?)")
    return sorted(units)


def suggest_target_columns(df: pd.DataFrame) -> list[dict]:
    """
    Score all columns as target candidates.
    Returns list sorted by score descending.
    """
    candidates = []
    n = len(df)

    for col in df.columns:
        score = 0
        reasons = []
        series = df[col].dropna()
        n_unique = series.nunique()
        col_lower = str(col).lower()

        # Keyword match
        for kw in TARGET_KEYWORDS:
            if kw in col_lower:
                score += 20
                reasons.append(f"name contains '{kw}'")
                break

        # Binary → great classification target
        if n_unique == 2:
            score += 15
            reasons.append("binary (2 classes)")

        # Small number of categories → good classification target
        elif 2 < n_unique <= 10:
            score += 10
            reasons.append(f"{n_unique} classes")

        # Continuous numeric → regression
        elif pd.api.types.is_numeric_dtype(df[col]) and n_unique > 20:
            score += 8
            reasons.append("continuous numeric")

        # Last column heuristic (common in tabular datasets)
        if col == df.columns[-1]:
            score += 5
            reasons.append("last column")

        # Penalise IDs
        if any(kw in col_lower for kw in ["_id", "id_", "uuid", "index"]) and n_unique / max(n, 1) > 0.9:
            score -= 30
            reasons.append("likely ID column")

        # Penalise high cardinality object
        if (pd.api.types.is_object_dtype(df[col].dtype)
                or pd.api.types.is_string_dtype(df[col].dtype)) and n_unique > 50:
            score -= 20
            reasons.append("high cardinality text")

        candidates.append({
            "column": col,
            "score": score,
            "dtype": str(df[col].dtype),
            "n_unique": n_unique,
            "missing_pct": round(df[col].isnull().mean() * 100, 1),
            "reasons": ", ".join(reasons) if reasons else "—",
        })

    return sorted(candidates, key=lambda x: x["score"], reverse=True)


def detect_problem_type(df: pd.DataFrame, target_col: str) -> dict:
    """
    Given the target column, determine the ML problem type.
    Returns problem dict with type, metric, and rationale.
    """
    if target_col not in df.columns:
        return {"type": "unknown", "metric": None, "rationale": "Target column not found"}

    series = df[target_col].dropna()
    n_unique = series.nunique()
    dtype = df[target_col].dtype
    n = len(series)

    if n == 0:
        return {
            "type": "unknown", "metric": None,
            "rationale": "Target has no non-missing values",
            "n_classes": 0, "class_distribution": None,
        }
    if n_unique < 2:
        return {
            "type": "unknown", "metric": None,
            "rationale": "Target must contain at least two distinct values",
            "n_classes": int(n_unique), "class_distribution": None,
        }

    numeric_like, numeric_parse_rate = coerce_numeric_like(df[target_col])
    numeric_like_unique = numeric_like.dropna().nunique()
    currency_units = detect_currency_units(df[target_col])

    # Check for datetime target → time series
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return {
            "type": "time_series",
            "metric": "RMSE",
            "rationale": "Target is a datetime column",
            "n_classes": None,
            "class_distribution": None,
        }

    # Formatted numeric/currency text is a regression target, not dozens of
    # categorical labels such as "$1200" and "£20,000".
    if (not pd.api.types.is_numeric_dtype(dtype)
            and numeric_parse_rate >= 0.80 and numeric_like_unique > 20):
        return {
            "type": "regression",
            "metric": "rmse",
            "rationale": (
                f"Numeric-like formatted target ({numeric_like_unique} unique values, "
                f"{numeric_parse_rate:.0%} parsed) — regression"
            ),
            "n_classes": None,
            "class_distribution": None,
            "numeric_parse_rate": numeric_parse_rate,
            "currency_units": currency_units,
            "mixed_currency": len(currency_units) > 1,
        }

    # Classification: categorical or low-unique numeric
    if (pd.api.types.is_object_dtype(dtype)
            or pd.api.types.is_string_dtype(dtype)
            or isinstance(dtype, pd.CategoricalDtype)
            or n_unique <= 20):
        vc = series.value_counts(normalize=True)
        imbalanced = vc.iloc[0] > 0.80 if len(vc) > 1 else False
        primary_metric = "f1_weighted" if imbalanced else "accuracy"
        if n_unique == 2:
            primary_metric = "roc_auc"
        return {
            "type": "classification",
            "metric": primary_metric,
            "rationale": f"{n_unique} unique classes — classification",
            "n_classes": n_unique,
            "class_distribution": vc.round(4).to_dict(),
            "is_binary": n_unique == 2,
            "is_imbalanced": imbalanced,
        }

    # Regression: numeric with many unique values
    if pd.api.types.is_numeric_dtype(dtype) and n_unique > 20:
        return {
            "type": "regression",
            "metric": "rmse",
            "rationale": f"Continuous numeric target ({n_unique} unique values) — regression",
            "n_classes": None,
            "class_distribution": None,
        }

    # Fallback: classification
    return {
        "type": "classification",
        "metric": "accuracy",
        "rationale": "Fallback: treated as classification",
        "n_classes": n_unique,
        "class_distribution": series.value_counts(normalize=True).round(4).to_dict(),
    }


def prepare_Xy(
    df: pd.DataFrame,
    target_col: str,
    problem_type: str,
) -> tuple:
    """
    Prepare X and y for sklearn.
    For classification: encode y to integers.
    For regression: y stays numeric.
    """
    df = df.copy()
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found")

    if problem_type == "regression":
        if pd.api.types.is_numeric_dtype(df[target_col]):
            numeric_target = pd.to_numeric(df[target_col], errors="coerce")
        else:
            numeric_target, parse_rate = coerce_numeric_like(df[target_col])
            if parse_rate < 0.80:
                raise ValueError(
                    f"Target '{target_col}' is not reliably numeric ({parse_rate:.0%} parsed)."
                )
        target_mask = numeric_target.notna() & np.isfinite(numeric_target.astype(float))
        df = df.loc[target_mask].copy()
        y = numeric_target.loc[target_mask].astype(float)
    else:
        target_mask = df[target_col].notna()
        df = df.loc[target_mask].copy()
        y = df[target_col].copy()

    X = df.drop(columns=[target_col])

    # Encode classification target
    label_map = None
    if problem_type == "classification":
        if (pd.api.types.is_object_dtype(y.dtype)
                or pd.api.types.is_string_dtype(y.dtype)
                or isinstance(y.dtype, pd.CategoricalDtype)):
            from sklearn.preprocessing import LabelEncoder
            le = LabelEncoder()
            y_enc = le.fit_transform(y.astype(str))
            label_map = {cls: int(i) for i, cls in enumerate(le.classes_)}
            y = pd.Series(y_enc, name=target_col)
        else:
            # Numeric classes — map to 0..N-1
            uniq = sorted(y.dropna().unique())
            label_map = {v: i for i, v in enumerate(uniq)}
            y = y.map(label_map)

    # Drop remaining object/datetime columns from X (not yet encoded)
    X = X.select_dtypes(include=["number"])

    return X.values, y.values, list(X.columns), label_map
