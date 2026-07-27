"""
utils/helpers.py — Shared utility functions used across modules.
"""

import re
import pandas as pd
import numpy as np
from typing import Optional


def safe_sample(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Return a sample of df if it is larger than n rows, else return df."""
    if len(df) > n:
        return df.sample(n=n, random_state=42)
    return df


def memory_usage_mb(df: pd.DataFrame) -> float:
    """Return memory usage of DataFrame in MB."""
    return df.memory_usage(deep=True).sum() / 1024 ** 2


def infer_column_roles(df: pd.DataFrame) -> dict:
    """
    Heuristically classify each column into roles:
    id | datetime | boolean | numeric_continuous | numeric_discrete |
    categorical | text | constant | near_constant | high_cardinality | unknown
    """
    from config import HIGH_CARDINALITY_THRESHOLD, NEAR_CONSTANT_THRESHOLD

    roles = {}
    n = len(df)

    for col in df.columns:
        series = df[col].dropna()
        n_unique = series.nunique()
        dtype = df[col].dtype

        # Constant
        if n_unique <= 1:
            roles[col] = "constant"
            continue

        # Near-constant
        top_freq = series.value_counts(normalize=True).iloc[0]
        if top_freq >= NEAR_CONSTANT_THRESHOLD:
            roles[col] = "near_constant"
            continue

        # Boolean
        if set(series.unique()) <= {0, 1, True, False, "True", "False", "true", "false",
                                     "yes", "no", "Yes", "No", "Y", "N"}:
            roles[col] = "boolean"
            continue

        # Datetime
        if pd.api.types.is_datetime64_any_dtype(dtype):
            roles[col] = "datetime"
            continue
        if (pd.api.types.is_object_dtype(dtype)
                or pd.api.types.is_string_dtype(dtype)
                or isinstance(dtype, pd.CategoricalDtype)):
            try:
                sample = series.head(200).astype("string").str.strip()
                date_like = sample.str.contains(
                    r"(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|"
                    r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b)",
                    case=False, regex=True, na=False,
                )
                parsed = (pd.to_datetime(sample, format="mixed", errors="coerce")
                          if date_like.mean() > 0.8 else None)
                if parsed is not None and parsed.notna().mean() > 0.8:
                    roles[col] = "datetime"
                    continue
            except Exception:
                pass

        # ID column heuristics
        col_lower = str(col).lower()
        col_key = re.sub(r"[^a-z0-9]", "", col_lower)
        if (col_key == "id" or col_key.endswith("id")
                or any(kw in col_lower for kw in ["uuid", "key", "code", "index"])):
            if n_unique / max(n, 1) > 0.9:
                roles[col] = "id"
                continue

        # Numeric
        if pd.api.types.is_numeric_dtype(dtype):
            if n_unique <= 20:
                roles[col] = "numeric_discrete"
            else:
                roles[col] = "numeric_continuous"
            continue

        # Object / string
        if (pd.api.types.is_object_dtype(dtype)
                or pd.api.types.is_string_dtype(dtype)
                or isinstance(dtype, pd.CategoricalDtype)):
            avg_len = series.astype(str).str.len().mean()
            if avg_len > 50:
                roles[col] = "text"
                continue
            if n_unique > HIGH_CARDINALITY_THRESHOLD:
                roles[col] = "high_cardinality"
                continue
            roles[col] = "categorical"
            continue

        roles[col] = "unknown"

    return roles


def guess_target_column(df: pd.DataFrame, roles: dict) -> Optional[str]:
    """
    Try to guess the target column using common naming patterns and role heuristics.
    Returns column name or None.
    """
    target_keywords = [
        "target", "label", "churn", "fraud", "default", "outcome", "class",
        "y", "output", "result", "prediction", "response", "survived",
        "approved", "conversion", "status",
    ]
    cols_lower = {str(c).lower(): c for c in df.columns}

    for kw in target_keywords:
        if kw in cols_lower:
            return cols_lower[kw]

    # Fallback: last numeric or categorical column that is not an ID
    candidates = [
        c for c, r in roles.items()
        if r in ("numeric_continuous", "numeric_discrete", "categorical", "boolean")
        and r != "id"
    ]
    if candidates:
        return candidates[-1]
    return None


def detect_duplicate_columns(df: pd.DataFrame) -> list[str]:
    """Return list of column names that are exact duplicates of an earlier column."""
    seen = {}
    dupes = []
    for col in df.columns:
        key = tuple(df[col].values)
        if key in seen:
            dupes.append(col)
        else:
            seen[key] = col
    return dupes


def format_number(n: float) -> str:
    """Format large numbers with K/M suffix."""
    if abs(n) >= 1_000_000:
        return f"{n/1_000_000:.2f}M"
    if abs(n) >= 1_000:
        return f"{n/1_000:.1f}K"
    return str(int(n))


def slugify(text: str) -> str:
    """Convert text to a safe filename slug."""
    text = re.sub(r"[^\w\s-]", "", text).strip().lower()
    return re.sub(r"[\s_-]+", "_", text)
