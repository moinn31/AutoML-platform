"""Regression tests for ingestion, cleaning, feature, and prediction reliability."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


PROJECT_PACKAGE = Path(__file__).resolve().parents[1] / "ai_eda_generator"
sys.path.insert(0, str(PROJECT_PACKAGE))

from cleaning import clean_dataset, fix_delimited_rows, fix_shifted_semantic_fields
from feature_engineering import run_feature_engineering
from model_selection import save_best_model
from model_training import ensure_finite_features
from predictor import batch_predict_from_file, load_model_artifacts
from target_detection import detect_problem_type, prepare_Xy
from utils.data_loading import read_csv_bytes


class CorePipelineTests(unittest.TestCase):
    def test_encoding_and_delimiter_detection(self):
        csv_bytes = "id;item;price\n1;Tyre;£25\n".encode("cp1252")
        frame = read_csv_bytes(csv_bytes)
        self.assertEqual(frame.shape, (1, 3))
        self.assertEqual(frame.loc[0, "price"], "£25")

    def test_packed_rows_preserve_empty_fields_and_free_text(self):
        packed = pd.DataFrame(
            [["1 | Alice | | 31", None, None, None]],
            columns=["id", "name", "surname", "age"],
        )
        fixed, _ = fix_delimited_rows(packed)
        self.assertEqual(fixed.iloc[0].tolist(), ["1", "Alice", "", "31"])

        prose = pd.DataFrame(
            [[1, "Alice", "fast;reliable;kind"]],
            columns=["id", "name", "comment"],
        )
        untouched, _ = fix_delimited_rows(prose)
        pd.testing.assert_frame_equal(untouched, prose)

    def test_arrow_semantic_repair(self):
        frame = pd.DataFrame(
            [["Asha", "Asha", None, None, "F 31"]],
            columns=["employee_id", "given_name", "surname", "age", "sex"],
        ).convert_dtypes(dtype_backend="pyarrow")
        repaired, _ = fix_shifted_semantic_fields(frame)
        self.assertTrue(pd.isna(repaired.loc[0, "employee_id"]))
        self.assertEqual(repaired.loc[0, "age"], 31)
        self.assertEqual(repaired.loc[0, "sex"], "F")

    def test_formatted_numeric_target_is_regression(self):
        values = [f"${value:,}" for value in range(100, 3100, 100)]
        frame = pd.DataFrame({"feature": range(len(values)), "amount": values})
        info = detect_problem_type(frame, "amount")
        self.assertEqual(info["type"], "regression")
        _, target, _, _ = prepare_Xy(frame, "amount", "regression")
        self.assertTrue(np.isfinite(target).all())

    def test_non_finite_features_are_sanitized(self):
        matrix = np.array([[1.0, np.nan], [np.inf, 2.0], [3.0, 4.0]])
        self.assertTrue(np.isfinite(ensure_finite_features(matrix)).all())

    def test_saved_pipeline_prediction_lifecycle(self):
        rng = np.random.default_rng(42)
        rows = 40
        frame = pd.DataFrame({
            "account_id": range(rows),
            "age": rng.integers(18, 70, rows).astype(float),
            "region": rng.choice(["N", "S", "E"], rows),
            "target": rng.choice(["stay", "leave"], rows),
        })
        frame.loc[2, "age"] = np.nan
        cleaned, _ = clean_dataset(frame, fix_missing=False, fix_rare=False, fix_out=False)

        with tempfile.TemporaryDirectory() as output_dir:
            features = run_feature_engineering(cleaned, "target", output_dir=output_dir)
            _, target, _, label_map = prepare_Xy(cleaned, "target", "classification")
            model = LogisticRegression(max_iter=300).fit(features["X_transformed"], target)
            best = {
                "model_name": "Logistic Regression", "model": model,
                "accuracy": 0.5, "f1": 0.5, "auc": 0.5, "error": None,
            }
            save_best_model(
                best, features["feature_names"], "classification", label_map,
                target_col="target", output_dir=output_dir,
            )
            artifacts = load_model_artifacts(output_dir)
            incoming = cleaned.drop(columns=["target"]).head(4)
            result, warnings = batch_predict_from_file(
                incoming.to_csv(index=False).encode(), "incoming.csv", artifacts,
            )
            self.assertEqual(len(result), 4)
            self.assertTrue(result["prediction"].notna().all())
            self.assertEqual(warnings, [])


if __name__ == "__main__":
    unittest.main()
