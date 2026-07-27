"""
visualization.py — Professional chart generation engine.
All figures are saved to disk (PNG + SVG) AND returned as base64 strings
so they can be embedded in the Streamlit UI without extra file I/O.
"""

from __future__ import annotations

import io
import os
import base64
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from scipy import stats
from typing import Optional

import config

warnings.filterwarnings("ignore")

sns.set_theme(style="whitegrid", palette=config.PALETTE)


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _safe_name(name: str) -> str:
    """Strip characters that are illegal in Windows filenames: / \\ : * ? \" < > |"""
    import re
    return re.sub(r'[\\/:*?"<>|]', "_", name)


def _save(fig: plt.Figure, name: str, graphs_dir: str) -> str:
    """Save figure to PNG and SVG; return base64-encoded PNG."""
    name = _safe_name(name)          # ← sanitize before building path
    os.makedirs(graphs_dir, exist_ok=True)
    png_path = os.path.join(graphs_dir, f"{name}.png")
    svg_path = os.path.join(graphs_dir, f"{name}.svg")
    fig.savefig(png_path, dpi=config.FIGURE_DPI, bbox_inches="tight")
    fig.savefig(svg_path, format="svg",  bbox_inches="tight")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=config.FIGURE_DPI, bbox_inches="tight")
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return b64


def _fig(w: float = 12, h: float = 6) -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=(w, h))
    return fig, ax


def _style_ax(ax: plt.Axes, title: str, xlabel: str = "", ylabel: str = ""):
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.tick_params(labelsize=9)


def _sample(df: pd.DataFrame) -> pd.DataFrame:
    from utils.helpers import safe_sample
    return safe_sample(df, config.SAMPLE_SIZE)


# ─── Missing value visuals ───────────────────────────────────────────────────

def plot_missing_bar(df: pd.DataFrame, graphs_dir: str) -> str:
    miss = df.isnull().mean() * 100
    miss = miss[miss > 0].sort_values(ascending=False)
    if miss.empty:
        return ""
    fig, ax = _fig(max(10, len(miss) * 0.5 + 2), 5)
    bars = ax.bar(miss.index, miss.values, color=sns.color_palette(config.PALETTE, len(miss)))
    ax.axhline(50, color="red", linestyle="--", linewidth=1.2, label="50% threshold")
    for bar, val in zip(bars, miss.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{val:.1f}%", ha="center", va="bottom", fontsize=8)
    _style_ax(ax, "Missing Values per Column (%)", "Column", "Missing %")
    ax.set_xticklabels(miss.index, rotation=45, ha="right")
    ax.legend()
    fig.tight_layout()
    return _save(fig, "missing_bar", graphs_dir)


def plot_missing_heatmap(df: pd.DataFrame, graphs_dir: str) -> str:
    miss_cols = df.columns[df.isnull().any()].tolist()
    if not miss_cols:
        return ""
    sub = _sample(df)[miss_cols].isnull().astype(int)
    fig, ax = _fig(max(10, len(miss_cols) * 0.5 + 2), 5)
    sns.heatmap(sub.T, ax=ax, cbar=False, cmap="YlOrRd", yticklabels=True, xticklabels=False)
    _style_ax(ax, "Missing Value Pattern Heatmap", "Rows (sample)", "Columns")
    fig.tight_layout()
    return _save(fig, "missing_heatmap", graphs_dir)


# ─── Distribution visuals ─────────────────────────────────────────────────────

def plot_histograms(df: pd.DataFrame, numeric_cols: list, graphs_dir: str) -> dict[str, str]:
    out = {}
    for col in numeric_cols[:20]:  # cap at 20 to keep runtime reasonable
        series = df[col].dropna()
        if len(series) < 5:
            continue
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))

        # Histogram + KDE
        axes[0].hist(series, bins="auto", color="#4C72B0", edgecolor="white", alpha=0.85, density=True)
        series.plot.kde(ax=axes[0], color="red", linewidth=1.5)
        axes[0].set_title(f"{col} — Histogram & KDE", fontweight="bold")
        axes[0].set_xlabel(col); axes[0].grid(True, alpha=0.3)

        # Box plot
        axes[1].boxplot(series, vert=True, patch_artist=True,
                        boxprops=dict(facecolor="#4C72B0", alpha=0.7))
        axes[1].set_title(f"{col} — Box Plot", fontweight="bold")
        axes[1].set_xlabel(col); axes[1].grid(True, alpha=0.3)

        # QQ plot
        (osm, osr), (slope, intercept, r) = stats.probplot(series, dist="norm")
        axes[2].scatter(osm, osr, alpha=0.5, s=10, color="#4C72B0")
        axes[2].plot(osm, slope * np.array(osm) + intercept, "r--", linewidth=1.5)
        axes[2].set_title(f"{col} — Q-Q Plot (r={r:.3f})", fontweight="bold")
        axes[2].set_xlabel("Theoretical Quantiles"); axes[2].set_ylabel("Sample Quantiles")
        axes[2].grid(True, alpha=0.3)

        fig.suptitle(f"Distribution Analysis: {col}", fontsize=13, fontweight="bold", y=1.02)
        fig.tight_layout()
        out[col] = _save(fig, f"dist_{col}", graphs_dir)
    return out


# ─── Categorical visuals ──────────────────────────────────────────────────────

def plot_countplots(df: pd.DataFrame, cat_cols: list, graphs_dir: str) -> dict[str, str]:
    out = {}
    for col in cat_cols[:15]:
        n_unique = df[col].nunique()
        if n_unique > 30:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        order = df[col].value_counts().index
        sns.countplot(data=df, x=col, order=order, ax=axes[0],
                      palette=config.PALETTE, edgecolor="white")
        axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=45, ha="right")
        _style_ax(axes[0], f"{col} — Count Plot", col, "Count")

        vc = df[col].value_counts()
        axes[1].pie(vc.values[:10], labels=vc.index[:10], autopct="%1.1f%%",
                    colors=sns.color_palette(config.PALETTE, min(10, len(vc))),
                    startangle=140)
        axes[1].set_title(f"{col} — Proportion", fontweight="bold")

        fig.tight_layout()
        out[col] = _save(fig, f"cat_{col}", graphs_dir)
    return out


# ─── Correlation heatmap ──────────────────────────────────────────────────────

def plot_correlation_heatmap(pearson: pd.DataFrame, graphs_dir: str) -> str:
    if pearson.empty or pearson.shape[1] < 2:
        return ""
    n = pearson.shape[1]
    size = max(8, n * 0.7)
    fig, ax = _fig(size, size * 0.8)
    mask = np.triu(np.ones_like(pearson, dtype=bool))
    sns.heatmap(pearson, mask=mask, ax=ax, annot=(n <= 20), fmt=".2f",
                cmap=config.HEATMAP_CMAP, vmin=-1, vmax=1,
                square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
    _style_ax(ax, "Pearson Correlation Heatmap (lower triangle)")
    fig.tight_layout()
    return _save(fig, "correlation_heatmap", graphs_dir)


# ─── Pairplot ─────────────────────────────────────────────────────────────────

def plot_pairplot(df: pd.DataFrame, numeric_cols: list, target: Optional[str],
                  graphs_dir: str) -> str:
    cols = numeric_cols[:6]  # limit to 6 for readability
    if len(cols) < 2:
        return ""
    sub = _sample(df)[cols + ([target] if target and target in df.columns and target not in cols else [])]
    hue = target if target and target in sub.columns and sub[target].nunique() <= 8 else None
    try:
        pair = sns.pairplot(sub, hue=hue, diag_kind="kde",
                            plot_kws={"alpha": 0.5, "s": 20},
                            palette=config.PALETTE)
        pair.figure.suptitle("Pairplot — Numeric Feature Relationships", y=1.02,
                             fontsize=13, fontweight="bold")
        return _save(pair.figure, "pairplot", graphs_dir)
    except Exception:
        return ""


# ─── Outlier visuals ──────────────────────────────────────────────────────────

def plot_outlier_box(df: pd.DataFrame, numeric_cols: list, graphs_dir: str) -> str:
    cols = [c for c in numeric_cols if c in df.columns][:12]
    if not cols:
        return ""
    sub = df[cols].select_dtypes(include="number")
    fig, ax = _fig(max(10, len(cols) * 0.8 + 2), 6)
    sub_norm = (sub - sub.min()) / (sub.max() - sub.min() + 1e-9)  # normalise for comparability
    sub_norm.boxplot(ax=ax, patch_artist=True,
                     medianprops=dict(color="red", linewidth=2))
    _style_ax(ax, "Box Plot — Outlier Overview (min-max normalised)", "Feature", "Normalised Value")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    return _save(fig, "outlier_boxplot", graphs_dir)


def plot_violin(df: pd.DataFrame, numeric_cols: list, graphs_dir: str) -> str:
    cols = [c for c in numeric_cols if c in df.columns][:8]
    if not cols:
        return ""
    sub = _sample(df)[cols].select_dtypes(include="number")
    melted = sub.melt(var_name="Feature", value_name="Value")
    fig, ax = _fig(max(10, len(cols) * 1.5), 6)
    sns.violinplot(data=melted, x="Feature", y="Value", ax=ax,
                   palette=config.PALETTE, inner="quartile")
    _style_ax(ax, "Violin Plot — Distribution Shape & Outliers", "Feature", "Value")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    return _save(fig, "violin_plot", graphs_dir)


# ─── Time series ──────────────────────────────────────────────────────────────

def plot_time_series(df: pd.DataFrame, datetime_cols: list,
                     numeric_cols: list, graphs_dir: str) -> dict[str, str]:
    out = {}
    if not datetime_cols or not numeric_cols:
        return out
    dt_col = datetime_cols[0]
    num_col = numeric_cols[0]
    try:
        ts = df[[dt_col, num_col]].dropna().sort_values(dt_col)
        ts[dt_col] = pd.to_datetime(ts[dt_col])
        ts = ts.set_index(dt_col)[num_col]

        fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
        ts.plot(ax=axes[0], color="#4C72B0", linewidth=1)
        _style_ax(axes[0], f"{num_col} over Time", "", num_col)

        rolling = ts.rolling(window=max(7, len(ts)//30)).mean()
        ts.plot(ax=axes[1], alpha=0.4, color="#4C72B0", linewidth=0.8)
        rolling.plot(ax=axes[1], color="red", linewidth=2, label="Rolling Mean")
        _style_ax(axes[1], "Rolling Average (trend)", dt_col, num_col)
        axes[1].legend()

        fig.tight_layout()
        out["time_series"] = _save(fig, "time_series", graphs_dir)
    except Exception:
        pass
    return out


# ─── Target analysis ──────────────────────────────────────────────────────────

def plot_target_distribution(df: pd.DataFrame, target: str, roles: dict,
                              graphs_dir: str) -> str:
    if not target or target not in df.columns:
        return ""
    role = roles.get(target, "")
    fig, ax = _fig(8, 5)

    if role in ("categorical", "boolean", "numeric_discrete"):
        vc = df[target].value_counts()
        sns.barplot(x=vc.index.astype(str), y=vc.values, ax=ax, palette=config.PALETTE)
        for p in ax.patches:
            ax.annotate(f"{p.get_height()/len(df)*100:.1f}%",
                        (p.get_x() + p.get_width()/2, p.get_height()),
                        ha="center", va="bottom", fontsize=9)
        _style_ax(ax, f"Target Distribution: {target}", target, "Count")
    else:
        df[target].dropna().hist(ax=ax, bins="auto", color="#4C72B0",
                                 edgecolor="white", alpha=0.85, density=True)
        df[target].dropna().plot.kde(ax=ax, color="red", linewidth=1.5)
        _style_ax(ax, f"Target Distribution: {target}", target, "Density")

    fig.tight_layout()
    return _save(fig, "target_distribution", graphs_dir)