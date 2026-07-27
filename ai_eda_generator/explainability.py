"""
explainability.py — Phase 10: Model Explainability
SHAP values, permutation importance, evaluation plots.
All functions return base64-encoded PNG strings.
"""

from __future__ import annotations

import io
import base64
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional

warnings.filterwarnings("ignore")

sns.set_theme(style="whitegrid")


def _b64(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode()
    plt.close(fig)
    return b64


# ── Feature Importance ────────────────────────────────────────────────────────

def plot_feature_importance(fi_df: pd.DataFrame, top_n: int = 20) -> str:
    if fi_df is None or fi_df.empty:
        return ""
    top = fi_df.head(top_n)
    fig, ax = plt.subplots(figsize=(10, max(4, len(top) * 0.35)))
    colors = sns.color_palette("Blues_d", len(top))
    bars = ax.barh(top["feature"][::-1], top["importance"][::-1], color=colors[::-1])
    ax.set_title(f"Feature Importance (top {min(top_n, len(top))})", fontweight="bold", fontsize=13)
    ax.set_xlabel("Importance")
    ax.grid(True, alpha=0.3, axis="x")
    fig.tight_layout()
    return _b64(fig)


# ── SHAP ──────────────────────────────────────────────────────────────────────

def compute_shap_values(model, X: np.ndarray, feature_names: list[str],
                        max_samples: int = 200) -> Optional[object]:
    try:
        import shap
        X_sample = X[:max_samples]

        # TreeExplainer for tree-based models
        model_cls = type(model).__name__
        if any(k in model_cls for k in ["Forest", "Tree", "Boost", "LGBM", "XGB", "CatBoost", "Extra"]):
            explainer = shap.TreeExplainer(model)
            shap_vals = explainer.shap_values(X_sample)
        else:
            # KernelExplainer fallback (slower)
            X_bg = shap.sample(X_sample, min(50, len(X_sample)))
            explainer = shap.KernelExplainer(model.predict, X_bg)
            shap_vals = explainer.shap_values(X_sample, nsamples=50)

        return shap_vals, X_sample, explainer
    except Exception as e:
        return None


def plot_shap_summary(shap_vals, X_sample: np.ndarray,
                      feature_names: list[str], problem_type: str) -> str:
    try:
        import shap
        fig, ax = plt.subplots(figsize=(10, 6))

        if isinstance(shap_vals, list):
            vals = shap_vals[1] if len(shap_vals) > 1 else shap_vals[0]
        else:
            vals = shap_vals

        if vals.ndim == 1:
            vals = vals.reshape(-1, 1)

        n_feat = min(15, vals.shape[1] if vals.ndim > 1 else 1)
        df = pd.DataFrame(
            np.abs(vals[:, :n_feat] if vals.ndim > 1 else vals),
            columns=feature_names[:n_feat]
        )
        mean_shap = df.mean().sort_values(ascending=True)
        colors = sns.color_palette("Reds_d", len(mean_shap))
        ax.barh(mean_shap.index, mean_shap.values, color=colors)
        ax.set_title("SHAP Feature Importance (mean |SHAP value|)", fontweight="bold")
        ax.set_xlabel("|SHAP value|")
        ax.grid(True, alpha=0.3, axis="x")
        fig.tight_layout()
        return _b64(fig)
    except Exception:
        return ""


# ── Permutation Importance ────────────────────────────────────────────────────

def plot_permutation_importance(model, X: np.ndarray, y: np.ndarray,
                                 feature_names: list[str], problem_type: str) -> str:
    try:
        from sklearn.inspection import permutation_importance
        scoring = "f1_weighted" if problem_type == "classification" else "r2"
        result = permutation_importance(model, X[:500], y[:500],
                                        n_repeats=5, random_state=42,
                                        scoring=scoring, n_jobs=-1)
        idx = np.argsort(result.importances_mean)[-15:]
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.barh([feature_names[i] for i in idx],
                result.importances_mean[idx],
                xerr=result.importances_std[idx],
                color=sns.color_palette("Greens_d", len(idx)))
        ax.set_title("Permutation Feature Importance", fontweight="bold")
        ax.set_xlabel("Mean decrease in score")
        ax.grid(True, alpha=0.3, axis="x")
        fig.tight_layout()
        return _b64(fig)
    except Exception:
        return ""


# ── Confusion Matrix ──────────────────────────────────────────────────────────

def plot_confusion_matrix(model, X_test: np.ndarray, y_test: np.ndarray,
                           label_map: Optional[dict] = None) -> str:
    try:
        from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
        y_pred = model.predict(X_test)
        labels = list(label_map.keys()) if label_map else None
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(max(5, cm.shape[0]), max(4, cm.shape[0] * 0.8)))
        disp = ConfusionMatrixDisplay(cm, display_labels=labels)
        disp.plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title("Confusion Matrix", fontweight="bold")
        fig.tight_layout()
        return _b64(fig)
    except Exception:
        return ""


# ── ROC Curve ─────────────────────────────────────────────────────────────────

def plot_roc_curve(model, X_test: np.ndarray, y_test: np.ndarray, is_binary: bool) -> str:
    try:
        from sklearn.metrics import roc_curve, auc
        if not hasattr(model, "predict_proba"):
            return ""
        y_prob = model.predict_proba(X_test)

        fig, ax = plt.subplots(figsize=(7, 5))
        if is_binary:
            fpr, tpr, _ = roc_curve(y_test, y_prob[:, 1])
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, color="#1976D2", lw=2, label=f"AUC = {roc_auc:.3f}")
        else:
            n_classes = y_prob.shape[1]
            for i in range(min(n_classes, 5)):
                y_bin = (y_test == i).astype(int)
                fpr, tpr, _ = roc_curve(y_bin, y_prob[:, i])
                roc_auc = auc(fpr, tpr)
                ax.plot(fpr, tpr, lw=1.5, label=f"Class {i} AUC={roc_auc:.3f}")

        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set_title("ROC Curve", fontweight="bold")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        return _b64(fig)
    except Exception:
        return ""


# ── Precision-Recall Curve ────────────────────────────────────────────────────

def plot_precision_recall(model, X_test: np.ndarray, y_test: np.ndarray) -> str:
    try:
        from sklearn.metrics import precision_recall_curve, average_precision_score
        if not hasattr(model, "predict_proba"):
            return ""
        y_prob = model.predict_proba(X_test)
        if y_prob.shape[1] != 2:
            return ""
        prec, rec, _ = precision_recall_curve(y_test, y_prob[:, 1])
        ap = average_precision_score(y_test, y_prob[:, 1])
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.step(rec, prec, where="post", color="#388E3C", lw=2, label=f"AP = {ap:.3f}")
        ax.set_title("Precision-Recall Curve", fontweight="bold")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        return _b64(fig)
    except Exception:
        return ""


# ── Learning Curve ────────────────────────────────────────────────────────────

def plot_learning_curve(model, X: np.ndarray, y: np.ndarray, problem_type: str) -> str:
    try:
        from sklearn.model_selection import learning_curve
        scoring = "f1_weighted" if problem_type == "classification" else "r2"
        train_sizes = np.linspace(0.1, 1.0, 6)
        sizes, train_scores, val_scores = learning_curve(
            model, X, y, cv=4, scoring=scoring,
            train_sizes=train_sizes, n_jobs=-1
        )
        train_mean = train_scores.mean(axis=1)
        val_mean = val_scores.mean(axis=1)
        train_std = train_scores.std(axis=1)
        val_std = val_scores.std(axis=1)

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(sizes, train_mean, label="Training score", color="#1976D2", lw=2)
        ax.fill_between(sizes, train_mean - train_std, train_mean + train_std, alpha=0.1, color="#1976D2")
        ax.plot(sizes, val_mean, label="Validation score", color="#E53935", lw=2)
        ax.fill_between(sizes, val_mean - val_std, val_mean + val_std, alpha=0.1, color="#E53935")
        ax.set_title("Learning Curve", fontweight="bold")
        ax.set_xlabel("Training samples")
        ax.set_ylabel(scoring)
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        return _b64(fig)
    except Exception:
        return ""


# ── Residual Plot (Regression) ────────────────────────────────────────────────

def plot_residuals(model, X_test: np.ndarray, y_test: np.ndarray) -> str:
    try:
        y_pred = model.predict(X_test)
        residuals = y_test - y_pred
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        axes[0].scatter(y_pred, residuals, alpha=0.5, s=20, color="#1976D2")
        axes[0].axhline(0, color="red", lw=1.5, linestyle="--")
        axes[0].set_title("Residuals vs Predicted", fontweight="bold")
        axes[0].set_xlabel("Predicted")
        axes[0].set_ylabel("Residuals")
        axes[0].grid(True, alpha=0.3)

        axes[1].scatter(y_test, y_pred, alpha=0.5, s=20, color="#388E3C")
        lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
        axes[1].plot(lims, lims, "r--", lw=1.5)
        axes[1].set_title("Actual vs Predicted", fontweight="bold")
        axes[1].set_xlabel("Actual")
        axes[1].set_ylabel("Predicted")
        axes[1].grid(True, alpha=0.3)

        fig.tight_layout()
        return _b64(fig)
    except Exception:
        return ""


# ── Orchestrator ──────────────────────────────────────────────────────────────

def generate_all_xai(
    model,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    problem_type: str,
    is_binary: bool,
    label_map: Optional[dict],
    fi_df: Optional[pd.DataFrame],
    output_dir: str = "eda_output",
) -> dict:
    """Generate all XAI plots. Returns dict of {name: base64_png}."""
    from sklearn.model_selection import train_test_split
    stratify = None
    if problem_type == "classification":
        classes, counts = np.unique(y, return_counts=True)
        n_test = max(1, int(np.ceil(len(y) * 0.2)))
        if counts.min() >= 2 and n_test >= len(classes) and len(y) - n_test >= len(classes):
            stratify = y
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42,
        stratify=stratify
    )

    graphs = {}

    graphs["feature_importance"] = plot_feature_importance(fi_df)

    shap_result = compute_shap_values(model, X_te, feature_names)
    if shap_result:
        sv, X_samp, _ = shap_result
        graphs["shap_summary"] = plot_shap_summary(sv, X_samp, feature_names, problem_type)

    graphs["permutation_importance"] = plot_permutation_importance(
        model, X_te, y_te, feature_names, problem_type)

    graphs["learning_curve"] = plot_learning_curve(model, X, y, problem_type)

    if problem_type == "classification":
        graphs["confusion_matrix"] = plot_confusion_matrix(model, X_te, y_te, label_map)
        graphs["roc_curve"] = plot_roc_curve(model, X_te, y_te, is_binary)
        if is_binary:
            graphs["precision_recall"] = plot_precision_recall(model, X_te, y_te)
    else:
        graphs["residuals"] = plot_residuals(model, X_te, y_te)

    return graphs
