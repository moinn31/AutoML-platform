"""
config.py — Central configuration for AI Universal EDA Generator
"""

import os

# ── Output directories ──────────────────────────────────────────────────────
OUTPUT_DIR = "eda_output"
GRAPHS_DIR = os.path.join(OUTPUT_DIR, "graphs")

# ── Thresholds ───────────────────────────────────────────────────────────────
HIGH_CARDINALITY_THRESHOLD = 50          # unique values above which a col is "high-cardinality"
NEAR_CONSTANT_THRESHOLD    = 0.98        # fraction of same value to flag near-constant
MISSING_CRITICAL_THRESHOLD = 0.50        # missing % above which to recommend dropping
CORRELATION_HIGH_THRESHOLD = 0.85        # absolute Pearson r above which cols are "highly correlated"
OUTLIER_ZSCORE_THRESHOLD   = 3.0
VIF_HIGH_THRESHOLD         = 10.0
LARGE_DATASET_ROWS         = 500_000     # rows above which sampling is used for heavy plots
SAMPLE_SIZE                = 50_000      # rows to sample for large-dataset plots

# ── Plot aesthetics ──────────────────────────────────────────────────────────
FIGURE_DPI   = 150
FIGURE_SIZE  = (12, 6)
PALETTE      = "Set2"
HEATMAP_CMAP = "coolwarm"

THEMES = {
    "Light":     {"bg": "#FFFFFF", "text": "#212121", "accent": "#1976D2"},
    "Dark":      {"bg": "#1E1E1E", "text": "#F5F5F5", "accent": "#64B5F6"},
    "Corporate": {"bg": "#F4F6F8", "text": "#263238", "accent": "#0D47A1"},
}

# ── Notebook metadata ────────────────────────────────────────────────────────
NOTEBOOK_KERNEL = "python3"
NOTEBOOK_LANGUAGE = "python"

# ── Statistical test significance level ─────────────────────────────────────
ALPHA = 0.05

# ── Section order used in both notebook and report ───────────────────────────
SECTIONS = [
    "Introduction",
    "Import Libraries",
    "Load Dataset",
    "Dataset Overview",
    "Data Types",
    "Missing Value Analysis",
    "Duplicate Analysis",
    "Univariate Analysis",
    "Bivariate Analysis",
    "Multivariate Analysis",
    "Correlation Analysis",
    "Outlier Detection",
    "Statistical Tests",
    "Feature Engineering Suggestions",
    "Business Insights",
    "Final Summary",
    "Conclusion",
]
