"""
cleaning.py — Phase 2: Intelligent Data Cleaning
Detects and fixes 12 categories of data quality issues.
Returns cleaned DataFrame + detailed audit trail.
"""

from __future__ import annotations

import re
import warnings
import numpy as np
import pandas as pd
from typing import Any

warnings.filterwarnings("ignore")


def _text_columns(df: pd.DataFrame) -> list[str]:
    """Return classic object, pandas string/Arrow string, and category columns."""
    return [
        col for col in df.columns
        if (pd.api.types.is_object_dtype(df[col].dtype)
            or pd.api.types.is_string_dtype(df[col].dtype)
            or isinstance(df[col].dtype, pd.CategoricalDtype))
    ]


# ── Audit trail entry ─────────────────────────────────────────────────────────

def _audit(issue: str, column: str, action: str, rows_affected: int, detail: str = "") -> dict:
    return {
        "issue": issue,
        "column": column,
        "action": action,
        "rows_affected": rows_affected,
        "detail": detail,
    }


# ── Individual fixers ─────────────────────────────────────────────────────────

def fix_null_strings(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Replace common null-string placeholders with NaN."""
    NULL_STRINGS = {
        "na", "n/a", "n.a.", "na.", "none", "null", "nil", "nan",
        "-", "--", "---", "?", "unknown", "unk", "missing", "miss",
        "not available", "not applicable", "#n/a", "#null!", "void", "",
    }
    audit = []
    for col in _text_columns(df):
        mask = df[col].astype(str).str.strip().str.lower().isin(NULL_STRINGS)
        n = int(mask.sum())
        if n:
            df[col] = df[col].where(~mask, other=np.nan)
            audit.append(_audit("Null strings", col, "Replaced with NaN", n,
                                f"Matched {n} placeholder values"))
    return df, audit


def fix_extra_whitespace(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Strip leading/trailing whitespace and collapse internal spaces."""
    audit = []
    original_columns = list(df.columns)
    cleaned_columns = [re.sub(r"\s+", " ", str(col)).strip() for col in df.columns]
    if cleaned_columns != original_columns:
        df.columns = cleaned_columns
        audit.append(_audit("Column whitespace", "HEADERS", "Stripped & normalised",
                            sum(a != b for a, b in zip(original_columns, cleaned_columns)), ""))
    for col in _text_columns(df):
        original = df[col].copy()
        df[col] = df[col].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
        df[col] = df[col].where(original.notna(), other=np.nan)
        changed = (df[col] != original).sum()
        if changed:
            audit.append(_audit("Extra whitespace", col, "Stripped & normalised", int(changed), ""))
    return df, audit


def fix_delimited_rows(
    df: pd.DataFrame, delimiter: str | None = None
) -> tuple[pd.DataFrame, list[dict]]:
    """Expand records accidentally packed into one or more cells.

    A row such as ``101 | Ethan | Miller | ...`` is split across the existing
    columns only when the number of extracted fields exactly matches the
    DataFrame width. Exact matching avoids shifting or corrupting partial rows.
    Cells that are already separate are retained and participate in the count,
    so both ``A=<whole record>`` and ``A=101, B=<remaining record>`` work.
    """
    if df.empty or len(df.columns) < 2:
        return df, []

    result = df.copy()
    fixed_rows = 0
    skipped_rows = 0
    detected_delimiters: set[str] = set()
    candidate_delimiters = (delimiter,) if delimiter else ("|", ";", "\t")

    for row_index, row in result.iterrows():
        values = []
        contains_delimiter = False
        complete_records: list[list[str]] = []
        row_delimiter = None
        nonempty_count = sum(
            not pd.isna(value) and (not isinstance(value, str) or bool(value.strip()))
            for value in row.tolist()
        )

        # Prefer a delimiter that independently produces one complete record.
        for value in row.tolist():
            if pd.isna(value):
                continue
            text = str(value).strip()
            for candidate in candidate_delimiters:
                if candidate in text and len(text.split(candidate)) == len(result.columns):
                    row_delimiter = candidate
                    break
            if row_delimiter is not None:
                break

        # Otherwise use the most frequent supported delimiter in the row.
        if row_delimiter is None:
            counts = {
                candidate: sum(str(value).count(candidate) for value in row.tolist() if not pd.isna(value))
                for candidate in candidate_delimiters
            }
            row_delimiter = max(counts, key=counts.get) if counts and max(counts.values()) else None

        for value in row.tolist():
            if pd.isna(value) or (isinstance(value, str) and not value.strip()):
                continue
            text = str(value).strip()
            if row_delimiter and row_delimiter in text:
                contains_delimiter = True
                # Preserve empty fields, including leading/trailing ones. An
                # empty item can be meaningful (for example a missing ID or
                # last name) and removing it shifts every subsequent field.
                parts = [part.strip() for part in text.split(row_delimiter)]
                # A complete packed record is authoritative. This is
                # especially important when an earlier cleaning pass copied
                # that record into another column and imputed the remaining
                # cells with unrelated values.
                if len(parts) == len(result.columns):
                    complete_records.append(parts)
                values.extend(parts)
            else:
                values.append(value)

        if not contains_delimiter:
            continue

        repeated_complete_record = any(
            sum(candidate == other for other in complete_records) >= 2
            for candidate in complete_records
        )
        if complete_records and (nonempty_count <= 2 or repeated_complete_record):
            result.loc[row_index, :] = complete_records[0]
            detected_delimiters.add(row_delimiter)
            fixed_rows += 1
            continue

        if len(values) != len(result.columns):
            skipped_rows += 1
            continue

        result.loc[row_index, :] = values
        detected_delimiters.add(row_delimiter)
        fixed_rows += 1

    audit = []
    if fixed_rows:
        names = ["TAB" if item == "\t" else item for item in sorted(detected_delimiters)]
        detail = f"Split on {', '.join(names)} into {len(result.columns)} existing columns"
        if skipped_rows:
            detail += f"; {skipped_rows} ambiguous row(s) left unchanged"
        audit.append(_audit("Merged delimited rows", "ALL", "Split into columns",
                            fixed_rows, detail))
    elif skipped_rows:
        audit.append(_audit("Merged delimited rows", "ALL", "Skipped ambiguous rows",
                            skipped_rows, "Extracted field count did not match column count"))
    return result, audit


def _normalise_column_name(name: Any) -> str:
    """Return a comparison-safe column name without changing the DataFrame."""
    return re.sub(r"[^a-z0-9]", "", str(name).strip().lower())


def fix_shifted_semantic_fields(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Repair common shifts using detected semantic roles, not one schema.

    Rules activate independently for recognised identifier/name and age/gender
    groups. Unrelated datasets and unrecognised columns remain untouched.
    """
    aliases = {_normalise_column_name(col): col for col in df.columns}

    def alias(*names: str) -> str | None:
        return next((aliases[name] for name in names if name in aliases), None)

    id_col = next(
        (col for key, col in aliases.items()
         if key == "id" or key.endswith("id") or key in {"identifier", "recordnumber"}),
        None,
    )
    first_col = alias("firstname", "givenname", "forename")
    last_col = alias("lastname", "surname", "familyname")
    age_col = alias("age", "ageyears", "yearsold")
    gender_col = alias("gender", "sex")
    course_col = alias("course", "coursename", "program", "programme")

    has_name_group = id_col is not None and first_col is not None and last_col is not None
    has_age_gender_group = age_col is not None and gender_col is not None
    if not has_name_group and not has_age_gender_group and course_col is None:
        return df, []

    result = df.copy()
    # Pandas may load CSV text columns as Arrow-backed ``string`` dtype, which
    # rejects assigning recovered integers (for example age 25). Use flexible
    # object storage during structural repair; the later dtype-fixing stage
    # converts numeric columns back to their appropriate numeric dtype.
    repair_columns = [
        col for col in (id_col, first_col, last_col, age_col, gender_col, course_col)
        if col is not None
    ]
    for column in repair_columns:
        result[column] = result[column].astype(object)
    counters = {
        "duplicate_name_id": 0,
        "full_name": 0,
        "combined_gender_age": 0,
        "swapped_gender_age": 0,
        "dirty_age": 0,
        "gender_case": 0,
        "course_typo": 0,
        "invalid_course": 0,
    }

    def blank(value: Any) -> bool:
        return pd.isna(value) or (isinstance(value, str) and not value.strip())

    def clean_text(value: Any) -> str:
        return "" if blank(value) else str(value).strip()

    for idx in result.index:
        student_id = clean_text(result.at[idx, id_col]) if id_col is not None else ""
        first_name = clean_text(result.at[idx, first_col]) if first_col is not None else ""
        last_name = clean_text(result.at[idx, last_col]) if last_col is not None else ""
        age = clean_text(result.at[idx, age_col]) if age_col is not None else ""
        gender = clean_text(result.at[idx, gender_col]) if gender_col is not None else ""

        # Many malformed CSV rows repeat the person's name in both the ID and
        # first-name cells. Clear only exact non-numeric duplicates.
        if (has_name_group and student_id and first_name
                and student_id.casefold() == first_name.casefold()
                and not re.fullmatch(r"\d+(?:\.0+)?", student_id)):
            result.at[idx, id_col] = np.nan
            counters["duplicate_name_id"] += 1

        # If a full name is stored in First_Name and Last_Name is empty, split
        # at the final space. This supports multi-word first names.
        if has_name_group and first_name and not last_name:
            name_parts = first_name.split()
            if len(name_parts) >= 2 and all(re.search(r"[A-Za-z]", p) for p in name_parts):
                result.at[idx, first_col] = " ".join(name_parts[:-1])
                result.at[idx, last_col] = name_parts[-1]
                counters["full_name"] += 1

        # Gender may contain both values, e.g. "M 25" or "F24".
        combined = re.fullmatch(r"\s*([MF])\s*[-/ ]?\s*(\d{1,3})\s*", gender,
                                flags=re.IGNORECASE)
        if has_age_gender_group and combined:
            result.at[idx, gender_col] = combined.group(1).upper()
            if not age:
                result.at[idx, age_col] = int(combined.group(2))
            counters["combined_gender_age"] += 1

        # Some rows put Gender in Age and Age in Gender.
        if (has_age_gender_group and re.fullmatch(r"[MF]", age, flags=re.IGNORECASE)
                and re.fullmatch(r"\d{1,3}", gender)):
            result.at[idx, age_col] = int(gender)
            result.at[idx, gender_col] = age.upper()
            counters["swapped_gender_age"] += 1

        # Remove obvious footnote markers from ages such as "78*".
        dirty_age = re.fullmatch(r"\s*(\d{1,3})\s*[*#]+\s*", age)
        if has_age_gender_group and dirty_age:
            result.at[idx, age_col] = int(dirty_age.group(1))
            counters["dirty_age"] += 1

        if has_age_gender_group and re.fullmatch(r"[mf]", gender):
            upper_gender = gender.upper()
            if gender != upper_gender:
                result.at[idx, gender_col] = upper_gender
                counters["gender_case"] += 1

        if course_col is not None:
            course = clean_text(result.at[idx, course_col])
            course_key = re.sub(r"[^a-z]", "", course.lower())
            course_corrections = {
                "machinelearnin": "Machine Learning",
                "webdevelopmen": "Web Development",
                "webdevelopmet": "Web Development",
                "webdevelpment": "Web Development",
            }
            if course_key in course_corrections:
                result.at[idx, course_col] = course_corrections[course_key]
                counters["course_typo"] += 1
            elif course and re.fullmatch(r"[\d.]+", course):
                result.at[idx, course_col] = np.nan
                counters["invalid_course"] += 1

    audit = []
    actions = [
        ("duplicate_name_id", id_col or "ID", "Cleared duplicated name from ID"),
        ("full_name", first_col or "First name", "Split full name into first/last name"),
        ("combined_gender_age", gender_col or "Gender", "Separated combined gender and age"),
        ("swapped_gender_age", age_col or "Age", "Swapped reversed age and gender"),
        ("dirty_age", age_col or "Age", "Removed age footnote markers"),
        ("gender_case", gender_col or "Gender", "Standardised gender case"),
        ("course_typo", course_col or "Course", "Corrected known course typo"),
        ("invalid_course", course_col or "Course", "Replaced invalid numeric course with missing"),
    ]
    for key, column, action in actions:
        if counters[key]:
            audit.append(_audit("Shifted/malformed fields", column, action,
                                counters[key], "Schema-aware repair"))
    return result, audit


# Backward-compatible name for callers created before the generic semantic
# repair was introduced.
fix_shifted_student_fields = fix_shifted_semantic_fields


def fix_duplicate_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Remove exact duplicate rows."""
    n_before = len(df)
    df = df.drop_duplicates()
    removed = n_before - len(df)
    audit = []
    if removed:
        audit.append(_audit("Duplicate rows", "ALL", "Dropped", removed,
                            f"{removed} exact duplicate rows removed"))
    return df.reset_index(drop=True), audit


def fix_duplicate_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Drop columns whose values are identical to an earlier column."""
    audit = []
    seen: dict[tuple, str] = {}
    to_drop = []
    for col in df.columns:
        key = tuple(df[col].values)
        if key in seen:
            to_drop.append(col)
            audit.append(_audit("Duplicate column", col, "Dropped",
                                len(df), f"Identical to '{seen[key]}'"))
        else:
            seen[key] = col
    df = df.drop(columns=to_drop)
    return df, audit


def fix_constant_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Drop columns with zero variance (all same value or all NaN)."""
    audit = []
    to_drop = []
    for col in df.columns:
        if df[col].nunique(dropna=False) <= 1:
            to_drop.append(col)
            audit.append(_audit("Constant column", col, "Dropped", len(df),
                                f"Only 1 unique value: {df[col].iloc[0]!r}"))
    df = df.drop(columns=to_drop)
    return df, audit


def fix_wrong_dtypes(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """
    Attempt to infer better dtypes:
    - object cols that are all numeric → numeric
    - object cols that parse as datetime → datetime
    """
    audit = []
    for col in _text_columns(df):
        series = df[col].dropna()
        if len(series) == 0:
            continue
        # Try numeric
        converted = pd.to_numeric(df[col], errors="coerce")
        if converted.notna().mean() > 0.90:
            df[col] = converted
            audit.append(_audit("Wrong dtype", col, "Cast to numeric",
                                int(converted.notna().sum()), "Was object, now float64"))
            continue
        # Try datetime only when the values actually look date-like.  Calling
        # ``to_datetime`` on arbitrary names/categories is both noisy and can
        # produce surprising false positives.
        try:
            sample = series.head(200).astype("string").str.strip()
            date_like = sample.str.contains(
                r"(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|"
                r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b)",
                case=False, regex=True, na=False,
            )
            if date_like.mean() <= 0.85:
                continue
            dt = pd.to_datetime(sample, format="mixed", errors="coerce")
            if dt.notna().mean() > 0.85:
                df[col] = pd.to_datetime(df[col], format="mixed", errors="coerce")
                audit.append(_audit("Wrong dtype", col, "Cast to datetime",
                                    int(df[col].notna().sum()), "Was object, now datetime64"))
        except Exception:
            pass
    return df, audit


def fix_mixed_dtypes(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """For numeric-ish columns, coerce non-numeric entries to NaN."""
    audit = []
    for col in _text_columns(df):
        sample = df[col].dropna().head(200)
        numeric_rate = pd.to_numeric(sample, errors="coerce").notna().mean()
        if 0.5 < numeric_rate < 0.9:
            before_miss = df[col].isnull().sum()
            df[col] = pd.to_numeric(df[col], errors="coerce")
            after_miss = df[col].isnull().sum()
            coerced = int(after_miss - before_miss)
            if coerced > 0:
                audit.append(_audit("Mixed dtypes", col, "Non-numeric coerced to NaN",
                                    coerced, f"{numeric_rate*100:.0f}% numeric rate"))
    return df, audit


def fix_date_formatting(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Standardise datetime columns to ISO 8601 strings (YYYY-MM-DD)."""
    audit = []
    for col in df.select_dtypes(include=["datetime", "datetime64"]).columns:
        df[col] = df[col].dt.strftime("%Y-%m-%d")
        audit.append(_audit("Date formatting", col, "Standardised to YYYY-MM-DD",
                            int(df[col].notna().sum()), ""))
    return df, audit


def fix_infinite_values(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Replace ±inf with NaN in numeric columns."""
    audit = []
    num_cols = df.select_dtypes(include="number").columns
    for col in num_cols:
        mask = np.isinf(df[col])
        n = int(mask.sum())
        if n:
            df[col] = df[col].replace([np.inf, -np.inf], np.nan)
            audit.append(_audit("Infinite values", col, "Replaced with NaN", n, ""))
    return df, audit


def fix_missing_values(df: pd.DataFrame, strategy: str = "auto") -> tuple[pd.DataFrame, list[dict]]:
    """
    Impute missing values:
    - numeric: median (robust to skew) or mean
    - categorical: mode or 'Unknown'
    - datetime: forward fill
    """
    audit = []
    for col in df.columns:
        n_miss = int(df[col].isnull().sum())
        if n_miss == 0:
            continue
        normalised_name = _normalise_column_name(col)
        if normalised_name == "id" or normalised_name.endswith("id"):
            audit.append(_audit("Missing values", col, "Preserved missing identifier",
                                n_miss, "Identifiers must never be fabricated"))
            continue
        miss_pct = n_miss / len(df)
        if miss_pct > 0.5:
            audit.append(_audit("Missing values", col, "Skipped (>50% missing)",
                                n_miss, "Consider dropping this column"))
            continue

        if pd.api.types.is_numeric_dtype(df[col]):
            skew = abs(df[col].skew()) if df[col].notna().sum() > 5 else 0
            fill_val = df[col].median() if skew > 1 else df[col].mean()
            method = "median" if skew > 1 else "mean"
            df[col] = df[col].fillna(fill_val)
            audit.append(_audit("Missing values", col, f"Imputed with {method}",
                                n_miss, f"fill_value={fill_val:.4g}"))

        elif pd.api.types.is_datetime64_any_dtype(df[col]):
            df[col] = df[col].ffill().bfill()
            audit.append(_audit("Missing values", col, "Forward/backward filled",
                                n_miss, "Datetime column"))

        else:
            mode_vals = df[col].mode()
            if len(mode_vals) and mode_vals.iloc[0] not in (np.nan, None, ""):
                df[col] = df[col].fillna(mode_vals.iloc[0])
                audit.append(_audit("Missing values", col, "Imputed with mode",
                                    n_miss, f"fill_value={mode_vals.iloc[0]!r}"))
            else:
                df[col] = df[col].fillna("Unknown")
                audit.append(_audit("Missing values", col, "Filled with 'Unknown'",
                                    n_miss, "No clear mode found"))
    return df, audit


def fix_outliers(df: pd.DataFrame, method: str = "cap") -> tuple[pd.DataFrame, list[dict]]:
    """
    Cap outliers at IQR fences (Winsorization) for numeric columns.
    method: 'cap' (default) or 'remove'
    """
    audit = []
    for col in df.select_dtypes(include="number").columns:
        normalised_name = _normalise_column_name(col)
        if normalised_name == "id" or normalised_name.endswith("id"):
            continue
        series = df[col].dropna()
        if len(series) < 10:
            continue
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        mask = (df[col] < lo) | (df[col] > hi)
        n = int(mask.sum())
        if n == 0:
            continue
        if method == "cap":
            df[col] = df[col].clip(lower=lo, upper=hi)
            audit.append(_audit("Outliers", col, "Capped (Winsorized)",
                                n, f"Bounds: [{lo:.4g}, {hi:.4g}]"))
        else:
            df = df[~mask]
            audit.append(_audit("Outliers", col, "Rows removed",
                                n, f"Bounds: [{lo:.4g}, {hi:.4g}]"))
    return df, audit


def fix_rare_categories(df: pd.DataFrame, threshold: float = 0.01) -> tuple[pd.DataFrame, list[dict]]:
    """Group rare values only in genuinely categorical columns.

    Free-form names, identifiers, and other high-cardinality text must retain
    their original values rather than being incorrectly replaced by 'Other'.
    """
    audit = []
    for col in _text_columns(df):
        non_null_count = int(df[col].notna().sum())
        unique_count = int(df[col].nunique(dropna=True))
        if non_null_count == 0 or unique_count / non_null_count > 0.20:
            continue
        freq = df[col].value_counts(normalize=True)
        rare = freq[freq < threshold].index.tolist()
        if rare:
            n = int(df[col].isin(rare).sum())
            df[col] = df[col].apply(lambda x: "Other" if x in rare else x)
            audit.append(_audit("Rare categories", col, "Grouped into 'Other'",
                                n, f"{len(rare)} rare categories merged"))
    return df, audit


# ── Main cleaning pipeline ────────────────────────────────────────────────────

def clean_dataset(
    df: pd.DataFrame,
    fix_delimited: bool = True,
    fix_shifted_fields: bool = True,
    fix_null_str: bool = True,
    fix_whitespace: bool = True,
    fix_dup_rows: bool = True,
    fix_dup_cols: bool = True,
    fix_constants: bool = True,
    fix_dtypes: bool = True,
    fix_mixed: bool = True,
    fix_dates: bool = True,
    fix_inf: bool = True,
    fix_missing: bool = True,
    fix_out: bool = True,
    fix_rare: bool = True,
    outlier_method: str = "cap",
    rare_threshold: float = 0.01,
) -> tuple[pd.DataFrame, list[dict]]:
    """
    Apply all cleaning steps in correct order.
    Returns (cleaned_df, audit_trail).
    """
    df = df.copy()
    audit: list[dict] = []

    if fix_delimited:
        df, a = fix_delimited_rows(df); audit += a
    if fix_null_str:
        df, a = fix_null_strings(df); audit += a
    if fix_whitespace:
        df, a = fix_extra_whitespace(df); audit += a
    if fix_shifted_fields:
        df, a = fix_shifted_semantic_fields(df); audit += a
    if fix_dup_rows:
        df, a = fix_duplicate_rows(df); audit += a
    if fix_dup_cols:
        df, a = fix_duplicate_columns(df); audit += a
    if fix_constants:
        df, a = fix_constant_columns(df); audit += a
    if fix_inf:
        df, a = fix_infinite_values(df); audit += a
    if fix_mixed:
        df, a = fix_mixed_dtypes(df); audit += a
    if fix_dtypes:
        df, a = fix_wrong_dtypes(df); audit += a
    if fix_dates:
        df, a = fix_date_formatting(df); audit += a
    if fix_missing:
        df, a = fix_missing_values(df); audit += a
    if fix_out:
        df, a = fix_outliers(df, method=outlier_method); audit += a
    if fix_rare:
        df, a = fix_rare_categories(df, threshold=rare_threshold); audit += a

    return df.reset_index(drop=True), audit


def audit_to_dataframe(audit: list[dict]) -> pd.DataFrame:
    if not audit:
        return pd.DataFrame(columns=["issue", "column", "action", "rows_affected", "detail"])
    return pd.DataFrame(audit)


def cleaning_summary(original_df: pd.DataFrame, cleaned_df: pd.DataFrame, audit: list[dict]) -> dict:
    return {
        "original_shape": original_df.shape,
        "cleaned_shape": cleaned_df.shape,
        "rows_removed": original_df.shape[0] - cleaned_df.shape[0],
        "cols_removed": original_df.shape[1] - cleaned_df.shape[1],
        "total_actions": len(audit),
        "issues_by_type": pd.DataFrame(audit)["issue"].value_counts().to_dict() if audit else {},
        "missing_before": int(original_df.isnull().sum().sum()),
        "missing_after": int(cleaned_df.isnull().sum().sum()),
    }
