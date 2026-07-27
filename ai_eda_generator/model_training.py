"""
model_training.py — Phase 6 & 7: Train multiple ML models + hyperparameter tuning
Supports Classification, Regression, and Clustering.
"""

from __future__ import annotations

import time
import warnings
import traceback
import numpy as np
import pandas as pd
import joblib
import os
from typing import Optional, Callable

from sklearn.model_selection import (
    train_test_split, cross_val_score, StratifiedKFold, KFold
)
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, precision_score, recall_score,
    mean_squared_error, mean_absolute_error, r2_score,
    silhouette_score
)
from sklearn.preprocessing import label_binarize
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore")


def ensure_finite_features(X: np.ndarray) -> np.ndarray:
    """Return a numeric feature matrix with all NaN/inf values filled."""
    matrix = np.asarray(X, dtype=float).copy()
    if matrix.ndim != 2:
        raise ValueError("Feature matrix must be two-dimensional")
    matrix[~np.isfinite(matrix)] = np.nan
    for col_idx in range(matrix.shape[1]):
        column = matrix[:, col_idx]
        finite = column[np.isfinite(column)]
        fill_value = float(np.median(finite)) if finite.size else 0.0
        column[np.isnan(column)] = fill_value
    if not np.isfinite(matrix).all():
        raise ValueError("Feature matrix still contains non-finite values after sanitization")
    return matrix


# ── Model registries ──────────────────────────────────────────────────────────

def get_classification_models() -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import (
        RandomForestClassifier, ExtraTreesClassifier,
        GradientBoostingClassifier
    )
    from sklearn.naive_bayes import GaussianNB
    from sklearn.svm import SVC
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree":       DecisionTreeClassifier(random_state=42),
        "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        "Extra Trees":         ExtraTreesClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        "Gradient Boosting":   GradientBoostingClassifier(random_state=42),
        "XGBoost":             XGBClassifier(eval_metric="logloss", random_state=42,
                                             verbosity=0, n_jobs=-1),
        "LightGBM":            LGBMClassifier(random_state=42, verbosity=-1, n_jobs=-1),
        "Naive Bayes":         GaussianNB(),
        "SVM":                 SVC(probability=True, random_state=42),
        "KNN":                 KNeighborsClassifier(n_jobs=-1),
        "MLP":                 MLPClassifier(max_iter=300, random_state=42),
    }
    # Add CatBoost if available
    try:
        from catboost import CatBoostClassifier
        models["CatBoost"] = CatBoostClassifier(verbose=0, random_state=42)
    except ImportError:
        pass
    return models


def get_regression_models() -> dict:
    from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
    from sklearn.tree import DecisionTreeRegressor
    from sklearn.ensemble import (
        RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
    )
    from sklearn.svm import SVR
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.neural_network import MLPRegressor
    from xgboost import XGBRegressor
    from lightgbm import LGBMRegressor

    models = {
        "Linear Regression":  LinearRegression(),
        "Ridge":              Ridge(random_state=42),
        "Lasso":              Lasso(random_state=42, max_iter=2000),
        "ElasticNet":         ElasticNet(random_state=42, max_iter=2000),
        "Decision Tree":      DecisionTreeRegressor(random_state=42),
        "Random Forest":      RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        "Extra Trees":        ExtraTreesRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        "Gradient Boosting":  GradientBoostingRegressor(random_state=42),
        "XGBoost":            XGBRegressor(random_state=42, verbosity=0, n_jobs=-1),
        "LightGBM":           LGBMRegressor(random_state=42, verbosity=-1, n_jobs=-1),
        "SVR":                SVR(),
        "KNN Regressor":      KNeighborsRegressor(n_jobs=-1),
        "MLP Regressor":      MLPRegressor(max_iter=300, random_state=42),
    }
    try:
        from catboost import CatBoostRegressor
        models["CatBoost"] = CatBoostRegressor(verbose=0, random_state=42)
    except ImportError:
        pass
    return models


def get_clustering_models() -> dict:
    from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
    from sklearn.mixture import GaussianMixture
    return {
        "KMeans":             KMeans(n_clusters=3, random_state=42, n_init=10),
        "AgglomerativeClustering": AgglomerativeClustering(n_clusters=3),
        "GaussianMixture":    GaussianMixture(n_components=3, random_state=42),
        # DBSCAN handled separately (no predict method)
    }


# ── Metric helpers ────────────────────────────────────────────────────────────

def eval_classification(model, X_test, y_test, is_binary: bool) -> dict:
    y_pred = model.predict(X_test)
    metrics = {
        "accuracy":  round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, average="weighted", zero_division=0), 4),
        "recall":    round(recall_score(y_test, y_pred, average="weighted", zero_division=0), 4),
        "f1":        round(f1_score(y_test, y_pred, average="weighted", zero_division=0), 4),
    }
    try:
        y_prob = model.predict_proba(X_test)
        if is_binary:
            metrics["auc"] = round(roc_auc_score(y_test, y_prob[:, 1]), 4)
        else:
            n_classes = len(np.unique(y_test))
            if y_prob.shape[1] == n_classes:
                metrics["auc"] = round(roc_auc_score(
                    y_test, y_prob, multi_class="ovr", average="weighted"), 4)
    except Exception:
        metrics["auc"] = None
    return metrics


def eval_regression(model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    return {
        "rmse": round(rmse, 4),
        "mae":  round(float(mean_absolute_error(y_test, y_pred)), 4),
        "r2":   round(float(r2_score(y_test, y_pred)), 4),
    }


# ── Training loop ─────────────────────────────────────────────────────────────

def train_all_models(
    X: np.ndarray,
    y: np.ndarray,
    problem_type: str,
    is_binary: bool = True,
    test_size: float = 0.2,
    cv_folds: int = 5,
    progress_cb: Optional[Callable] = None,
    output_dir: str = "eda_output",
) -> list[dict]:
    """
    Train all models for the given problem type.
    Returns list of result dicts sorted by primary metric.
    """
    os.makedirs(os.path.join(output_dir, "models"), exist_ok=True)
    X = ensure_finite_features(X)
    y = np.asarray(y)
    if X.shape[0] != len(y):
        raise ValueError(f"Feature/target row mismatch: X has {X.shape[0]} rows, y has {len(y)}")
    if X.shape[1] == 0:
        raise ValueError("No usable feature columns remain after preprocessing")
    if len(y) < 5:
        raise ValueError("At least 5 valid rows are required for model training")
    if problem_type == "classification" and len(np.unique(y)) < 2:
        raise ValueError("Classification requires at least two target classes")

    if problem_type == "classification":
        models = get_classification_models()
        _, class_counts = np.unique(y, return_counts=True)
        effective_folds = max(2, min(cv_folds, int(class_counts.min())))
        cv = StratifiedKFold(n_splits=effective_folds, shuffle=True, random_state=42)
    elif problem_type == "regression":
        models = get_regression_models()
        effective_folds = max(2, min(cv_folds, len(y)))
        cv = KFold(n_splits=effective_folds, shuffle=True, random_state=42)
    elif problem_type == "clustering":
        return _train_clustering(X, output_dir)
    else:
        raise ValueError(f"Unsupported training problem type: {problem_type}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42,
        stratify=y if problem_type == "classification" else None
    )

    results = []
    total = len(models)
    for idx, (name, model) in enumerate(models.items()):
        if progress_cb:
            progress_cb(idx, total, name)
        try:
            t0 = time.time()
            model.fit(X_train, y_train)
            elapsed = round(time.time() - t0, 2)

            if problem_type == "classification":
                metrics = eval_classification(model, X_test, y_test, is_binary)
            else:
                metrics = eval_regression(model, X_test, y_test)

            # CV score
            cv_scoring = "f1_weighted" if problem_type == "classification" else "r2"
            try:
                cv_scores = cross_val_score(model, X_train, y_train,
                                            cv=cv, scoring=cv_scoring, n_jobs=-1)
                metrics["cv_mean"] = round(float(cv_scores.mean()), 4)
                metrics["cv_std"] = round(float(cv_scores.std()), 4)
            except Exception:
                metrics["cv_mean"] = None
                metrics["cv_std"] = None

            # Save model
            model_path = os.path.join(output_dir, "models", f"{name.replace(' ', '_')}.pkl")
            joblib.dump(model, model_path)

            results.append({
                "model_name": name,
                "model": model,
                "model_path": model_path,
                "training_time": elapsed,
                **metrics,
                "error": None,
            })
        except Exception as e:
            results.append({
                "model_name": name,
                "model": None,
                "model_path": None,
                "training_time": None,
                "error": str(e),
            })

    # Sort by primary metric
    sort_key = "auc" if (problem_type == "classification" and is_binary) else \
               "f1" if problem_type == "classification" else "r2"
    def result_score(result):
        value = result.get(sort_key)
        return -999 if value is None or not np.isfinite(value) else float(value)
    results.sort(key=result_score, reverse=True)
    return results


def _train_clustering(X: np.ndarray, output_dir: str) -> list[dict]:
    X = ensure_finite_features(X)
    models = get_clustering_models()
    results = []
    for name, model in models.items():
        try:
            t0 = time.time()
            labels = model.fit_predict(X)
            elapsed = round(time.time() - t0, 2)
            sil = silhouette_score(X, labels) if len(np.unique(labels)) > 1 else None
            model_path = os.path.join(output_dir, "models", f"{name.replace(' ', '_')}.pkl")
            joblib.dump(model, model_path)
            results.append({
                "model_name": name, "model": model, "model_path": model_path,
                "training_time": elapsed, "silhouette": round(float(sil), 4) if sil else None,
                "n_clusters": len(np.unique(labels)), "error": None,
            })
        except Exception as e:
            results.append({"model_name": name, "model": None, "model_path": None,
                             "training_time": None, "error": str(e)})
    return sorted(
        results,
        key=lambda r: (-999 if r.get("silhouette") is None else float(r["silhouette"])),
        reverse=True,
    )


# ── Phase 7: Hyperparameter tuning ───────────────────────────────────────────

def tune_best_models(
    X: np.ndarray,
    y: np.ndarray,
    results: list[dict],
    problem_type: str,
    is_binary: bool = True,
    n_top: int = 3,
    n_trials: int = 20,
    timeout: int = 120,
    progress_cb: Optional[Callable] = None,
    output_dir: str = "eda_output",
) -> list[dict]:
    """
    Use Optuna to tune the top n_top models.
    Returns updated results list with tuned models replacing originals.
    """
    import optuna
    X = ensure_finite_features(X)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    tunable = [r for r in results if r["error"] is None][:n_top]
    tuned_names = set()

    for rank, result in enumerate(tunable):
        name = result["model_name"]
        if progress_cb:
            progress_cb(rank, n_top, f"Tuning {name}")

        search_space = _get_search_space(name, problem_type)
        if not search_space:
            continue

        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42,
            stratify=y if problem_type == "classification" else None
        )
        scoring = "f1_weighted" if problem_type == "classification" else "r2"

        def objective(trial):
            params = {k: _sample_param(trial, k, v) for k, v in search_space.items()}
            model = _build_model(name, params, problem_type)
            if model is None:
                return -999
            try:
                model.fit(X_train, y_train)
                if problem_type == "classification":
                    y_pred = model.predict(X_val)
                    return f1_score(y_val, y_pred, average="weighted", zero_division=0)
                else:
                    return r2_score(y_val, model.predict(X_val))
            except Exception:
                return -999

        try:
            study = optuna.create_study(direction="maximize")
            study.optimize(objective, n_trials=n_trials, timeout=timeout,
                           show_progress_bar=False)
            best_params = study.best_params
            best_model = _build_model(name, best_params, problem_type)
            if best_model is None:
                continue
            best_model.fit(X_train, y_train)

            # Re-evaluate
            X_tr2, X_te2, y_tr2, y_te2 = train_test_split(
                X, y, test_size=0.2, random_state=42,
                stratify=y if problem_type == "classification" else None
            )
            best_model.fit(X_tr2, y_tr2)
            if problem_type == "classification":
                new_metrics = eval_classification(best_model, X_te2, y_te2, is_binary)
            else:
                new_metrics = eval_regression(best_model, X_te2, y_te2)

            # Save tuned model
            model_path = os.path.join(output_dir, "models", f"{name.replace(' ', '_')}_tuned.pkl")
            joblib.dump(best_model, model_path)

            # Update result
            for r in results:
                if r["model_name"] == name:
                    r.update(new_metrics)
                    r["model"] = best_model
                    r["model_path"] = model_path
                    r["best_params"] = best_params
                    r["tuned"] = True
                    break
            tuned_names.add(name)
        except Exception as e:
            pass  # Keep original model if tuning fails

    return results


def _get_search_space(model_name: str, problem_type: str) -> dict:
    spaces = {
        "Random Forest": {
            "n_estimators": ("int", 50, 300),
            "max_depth": ("int_none", 3, 20),
            "min_samples_split": ("int", 2, 20),
            "min_samples_leaf": ("int", 1, 10),
        },
        "XGBoost": {
            "n_estimators": ("int", 50, 300),
            "max_depth": ("int", 2, 8),
            "learning_rate": ("float_log", 0.01, 0.3),
            "subsample": ("float", 0.6, 1.0),
            "colsample_bytree": ("float", 0.6, 1.0),
        },
        "LightGBM": {
            "n_estimators": ("int", 50, 300),
            "max_depth": ("int", 2, 8),
            "learning_rate": ("float_log", 0.01, 0.3),
            "num_leaves": ("int", 15, 100),
            "subsample": ("float", 0.6, 1.0),
        },
        "Gradient Boosting": {
            "n_estimators": ("int", 50, 200),
            "max_depth": ("int", 2, 6),
            "learning_rate": ("float_log", 0.01, 0.3),
            "subsample": ("float", 0.6, 1.0),
        },
        "Extra Trees": {
            "n_estimators": ("int", 50, 300),
            "max_depth": ("int_none", 3, 20),
            "min_samples_split": ("int", 2, 20),
        },
        "Logistic Regression": {
            "C": ("float_log", 0.001, 100),
        },
        "Ridge": {
            "alpha": ("float_log", 0.001, 100),
        },
        "Lasso": {
            "alpha": ("float_log", 0.0001, 10),
        },
        "ElasticNet": {
            "alpha": ("float_log", 0.0001, 10),
            "l1_ratio": ("float", 0.0, 1.0),
        },
        "KNN": {"n_neighbors": ("int", 2, 20)},
        "KNN Regressor": {"n_neighbors": ("int", 2, 20)},
    }
    return spaces.get(model_name, {})


def _sample_param(trial, name: str, spec: tuple):
    kind = spec[0]
    if kind == "int":
        return trial.suggest_int(name, spec[1], spec[2])
    elif kind == "int_none":
        v = trial.suggest_int(name, spec[1], spec[2] + 1)
        return None if v > spec[2] else v
    elif kind == "float":
        return trial.suggest_float(name, spec[1], spec[2])
    elif kind == "float_log":
        return trial.suggest_float(name, spec[1], spec[2], log=True)
    elif kind == "categorical":
        return trial.suggest_categorical(name, spec[1])
    return spec[1]


def _build_model(name: str, params: dict, problem_type: str):
    try:
        if name == "Random Forest":
            from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
            Cls = RandomForestClassifier if problem_type == "classification" else RandomForestRegressor
            return Cls(**params, random_state=42, n_jobs=-1)
        elif name == "Extra Trees":
            from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
            Cls = ExtraTreesClassifier if problem_type == "classification" else ExtraTreesRegressor
            return Cls(**params, random_state=42, n_jobs=-1)
        elif name == "Gradient Boosting":
            from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
            Cls = GradientBoostingClassifier if problem_type == "classification" else GradientBoostingRegressor
            return Cls(**params, random_state=42)
        elif name == "XGBoost":
            from xgboost import XGBClassifier, XGBRegressor
            Cls = XGBClassifier if problem_type == "classification" else XGBRegressor
            return Cls(**params, random_state=42, verbosity=0, n_jobs=-1,
                       eval_metric="logloss" if problem_type == "classification" else "rmse")
        elif name == "LightGBM":
            from lightgbm import LGBMClassifier, LGBMRegressor
            Cls = LGBMClassifier if problem_type == "classification" else LGBMRegressor
            return Cls(**params, random_state=42, verbosity=-1, n_jobs=-1)
        elif name == "Logistic Regression":
            from sklearn.linear_model import LogisticRegression
            return LogisticRegression(**params, max_iter=1000, random_state=42)
        elif name == "Ridge":
            from sklearn.linear_model import Ridge
            return Ridge(**params, random_state=42)
        elif name == "Lasso":
            from sklearn.linear_model import Lasso
            return Lasso(**params, max_iter=2000, random_state=42)
        elif name == "ElasticNet":
            from sklearn.linear_model import ElasticNet
            return ElasticNet(**params, max_iter=2000, random_state=42)
        elif name in ("KNN", "KNN Regressor"):
            from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
            Cls = KNeighborsClassifier if problem_type == "classification" else KNeighborsRegressor
            return Cls(**params, n_jobs=-1)
    except Exception:
        return None
    return None
