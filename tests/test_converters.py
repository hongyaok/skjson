"""Tests for joblib and ONNX converter functions."""

from __future__ import annotations

import json
import os
import tempfile

import numpy as np
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.linear_model import LinearRegression, Ridge, LogisticRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

import skjson


# ──────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────

def _make_regression_data(n_features=3, random_state=42):
    X, y = make_regression(n_samples=30, n_features=n_features, random_state=random_state)
    return X, y


def _make_classification_data(n_classes=2, n_features=3, random_state=42):
    X, y = make_classification(
        n_samples=30, n_features=n_features, n_classes=n_classes,
        n_informative=min(n_features, n_classes + 1),
        n_redundant=0, random_state=random_state,
    )
    return X, y


def _export_to_onnx(model, n_features, onnx_path):
    """Export a fitted sklearn model to ONNX using skl2onnx."""
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType

    initial_type = [("float_input", FloatTensorType([None, n_features]))]
    onnx_model = convert_sklearn(model, initial_types=initial_type)
    with open(onnx_path, "wb") as f:
        f.write(onnx_model.SerializeToString())


# ──────────────────────────────────────────────────────────────────────
# joblib_to_json Tests
# ──────────────────────────────────────────────────────────────────────

class TestJoblibToJson:
    """Tests for joblib_to_json converter."""

    def test_linear_regression(self, tmp_path):
        """Train LinearRegression, save as joblib, convert to JSON, verify predictions."""
        import joblib

        X, y = _make_regression_data()
        model = LinearRegression().fit(X, y)

        joblib_path = str(tmp_path / "lr_model.joblib")
        joblib.dump(model, joblib_path)

        json_path = skjson.joblib_to_json(joblib_path)
        assert json_path == str(tmp_path / "lr_model.json")
        assert os.path.isfile(json_path)

        # Load and compare predictions
        predictor = skjson.load(json_path)
        np.testing.assert_allclose(predictor.predict(X), model.predict(X), atol=1e-5)

    def test_random_forest_classifier(self, tmp_path):
        """Train RandomForestClassifier, save as joblib, convert, verify."""
        import joblib

        X, y = _make_classification_data(n_classes=3, n_features=4)
        model = RandomForestClassifier(n_estimators=5, random_state=42).fit(X, y)

        joblib_path = str(tmp_path / "rfc_model.joblib")
        joblib.dump(model, joblib_path)

        json_path = skjson.joblib_to_json(joblib_path)
        assert os.path.isfile(json_path)

        predictor = skjson.load(json_path)
        np.testing.assert_array_equal(predictor.predict(X), model.predict(X))

    def test_custom_output_path(self, tmp_path):
        """Verify custom output path works."""
        import joblib

        X, y = _make_regression_data()
        model = LinearRegression().fit(X, y)

        joblib_path = str(tmp_path / "model.joblib")
        custom_output = str(tmp_path / "custom_output.json")
        joblib.dump(model, joblib_path)

        json_path = skjson.joblib_to_json(joblib_path, output_path=custom_output)
        assert json_path == custom_output
        assert os.path.isfile(custom_output)

    def test_default_output_path(self, tmp_path):
        """Verify default .json extension swap."""
        import joblib

        X, y = _make_regression_data()
        model = LinearRegression().fit(X, y)

        joblib_path = str(tmp_path / "my_model.joblib")
        joblib.dump(model, joblib_path)

        json_path = skjson.joblib_to_json(joblib_path)
        assert json_path.endswith(".json")
        assert "my_model.json" in json_path

    def test_with_feature_names(self, tmp_path):
        """Verify feature names are preserved in JSON."""
        import joblib

        X, y = _make_regression_data(n_features=3)
        model = LinearRegression().fit(X, y)
        feature_names = ["feat_a", "feat_b", "feat_c"]

        joblib_path = str(tmp_path / "model.joblib")
        joblib.dump(model, joblib_path)

        json_path = skjson.joblib_to_json(joblib_path, feature_names=feature_names)

        with open(json_path, "r") as f:
            data = json.load(f)

        assert data["meta"]["feature_names"] == feature_names

    def test_invalid_path_raises(self):
        """Verify error on non-existent file."""
        with pytest.raises(FileNotFoundError, match="Joblib file not found"):
            skjson.joblib_to_json("/nonexistent/path/model.joblib")

    def test_ridge_regression(self, tmp_path):
        """Train Ridge, save as joblib, convert to JSON, verify predictions."""
        import joblib

        X, y = _make_regression_data()
        model = Ridge().fit(X, y)

        joblib_path = str(tmp_path / "ridge_model.joblib")
        joblib.dump(model, joblib_path)

        json_path = skjson.joblib_to_json(joblib_path)
        assert os.path.isfile(json_path)

        predictor = skjson.load(json_path)
        np.testing.assert_allclose(predictor.predict(X), model.predict(X), atol=1e-5)

    def test_decision_tree_classifier(self, tmp_path):
        """Train DecisionTreeClassifier, save as joblib, convert, verify."""
        import joblib

        X, y = _make_classification_data()
        model = DecisionTreeClassifier(random_state=42).fit(X, y)

        joblib_path = str(tmp_path / "dtc_model.joblib")
        joblib.dump(model, joblib_path)

        json_path = skjson.joblib_to_json(joblib_path)
        assert os.path.isfile(json_path)

        predictor = skjson.load(json_path)
        np.testing.assert_array_equal(predictor.predict(X), model.predict(X))

    def test_logistic_regression(self, tmp_path):
        """Train LogisticRegression, save as joblib, convert, verify."""
        import joblib

        X, y = _make_classification_data()
        model = LogisticRegression().fit(X, y)

        joblib_path = str(tmp_path / "logreg_model.joblib")
        joblib.dump(model, joblib_path)

        json_path = skjson.joblib_to_json(joblib_path)
        assert os.path.isfile(json_path)

        predictor = skjson.load(json_path)
        np.testing.assert_allclose(predictor.predict_proba(X), model.predict_proba(X), atol=1e-5)
        np.testing.assert_array_equal(predictor.predict(X), model.predict(X))


# ──────────────────────────────────────────────────────────────────────
# onnx_to_json Tests
# ──────────────────────────────────────────────────────────────────────

class TestOnnxToJson:
    """Tests for onnx_to_json converter."""

    def test_linear_regression(self, tmp_path):
        """Train LinearRegression, export to ONNX, convert to JSON, verify."""
        X, y = _make_regression_data()
        model = LinearRegression().fit(X, y)

        onnx_path = str(tmp_path / "lr_model.onnx")
        _export_to_onnx(model, n_features=X.shape[1], onnx_path=onnx_path)

        json_path = skjson.onnx_to_json(onnx_path)
        assert json_path == str(tmp_path / "lr_model.json")
        assert os.path.isfile(json_path)

        # Verify the JSON is valid skjson format
        with open(json_path, "r") as f:
            data = json.load(f)
        assert data["meta"]["library"] == "skjson"
        assert data["meta"]["task"] == "regression"
        assert "coef" in data["params"]
        assert "intercept" in data["params"]

        # Verify predictions match
        predictor = skjson.load(json_path)
        np.testing.assert_allclose(predictor.predict(X), model.predict(X), atol=1e-4)

    def test_logistic_regression_binary(self, tmp_path):
        """Train binary LogisticRegression, export to ONNX, convert, verify."""
        X, y = _make_classification_data(n_classes=2)
        model = LogisticRegression().fit(X, y)

        onnx_path = str(tmp_path / "logreg_binary.onnx")
        _export_to_onnx(model, n_features=X.shape[1], onnx_path=onnx_path)

        json_path = skjson.onnx_to_json(onnx_path)
        assert os.path.isfile(json_path)

        with open(json_path, "r") as f:
            data = json.load(f)
        assert data["meta"]["task"] == "classification"

        predictor = skjson.load(json_path)
        np.testing.assert_allclose(
            predictor.predict_proba(X), model.predict_proba(X), atol=1e-4
        )
        np.testing.assert_array_equal(predictor.predict(X), model.predict(X))

    def test_logistic_regression_multiclass(self, tmp_path):
        """Train multiclass LogisticRegression, export to ONNX, convert, verify."""
        X, y = _make_classification_data(n_classes=3, n_features=4)
        model = LogisticRegression(max_iter=200).fit(X, y)

        onnx_path = str(tmp_path / "logreg_multi.onnx")
        _export_to_onnx(model, n_features=X.shape[1], onnx_path=onnx_path)

        json_path = skjson.onnx_to_json(onnx_path)
        assert os.path.isfile(json_path)

        predictor = skjson.load(json_path)
        np.testing.assert_allclose(
            predictor.predict_proba(X), model.predict_proba(X), atol=1e-4
        )
        np.testing.assert_array_equal(predictor.predict(X), model.predict(X))

    def test_decision_tree_classifier(self, tmp_path):
        """Train DecisionTreeClassifier, export to ONNX, convert, verify."""
        X, y = _make_classification_data(n_classes=2)
        model = DecisionTreeClassifier(max_depth=3, random_state=42).fit(X, y)

        onnx_path = str(tmp_path / "dtc_model.onnx")
        _export_to_onnx(model, n_features=X.shape[1], onnx_path=onnx_path)

        json_path = skjson.onnx_to_json(onnx_path)
        assert os.path.isfile(json_path)

        predictor = skjson.load(json_path)
        np.testing.assert_array_equal(predictor.predict(X), model.predict(X))

    def test_decision_tree_regressor(self, tmp_path):
        """Train DecisionTreeRegressor, export to ONNX, convert, verify."""
        X, y = _make_regression_data()
        model = DecisionTreeRegressor(max_depth=3, random_state=42).fit(X, y)

        onnx_path = str(tmp_path / "dtr_model.onnx")
        _export_to_onnx(model, n_features=X.shape[1], onnx_path=onnx_path)

        json_path = skjson.onnx_to_json(onnx_path)
        assert os.path.isfile(json_path)

        predictor = skjson.load(json_path)
        np.testing.assert_allclose(predictor.predict(X), model.predict(X), atol=1e-4)

    def test_random_forest_classifier(self, tmp_path):
        """Train RandomForestClassifier, export to ONNX, convert, verify."""
        X, y = _make_classification_data(n_classes=2)
        model = RandomForestClassifier(n_estimators=3, max_depth=3, random_state=42).fit(X, y)

        onnx_path = str(tmp_path / "rfc_model.onnx")
        _export_to_onnx(model, n_features=X.shape[1], onnx_path=onnx_path)

        json_path = skjson.onnx_to_json(onnx_path)
        assert os.path.isfile(json_path)

        predictor = skjson.load(json_path)
        np.testing.assert_array_equal(predictor.predict(X), model.predict(X))

    def test_random_forest_regressor(self, tmp_path):
        """Train RandomForestRegressor, export to ONNX, convert, verify."""
        X, y = _make_regression_data()
        model = RandomForestRegressor(n_estimators=3, max_depth=3, random_state=42).fit(X, y)

        onnx_path = str(tmp_path / "rfr_model.onnx")
        _export_to_onnx(model, n_features=X.shape[1], onnx_path=onnx_path)

        json_path = skjson.onnx_to_json(onnx_path)
        assert os.path.isfile(json_path)

        predictor = skjson.load(json_path)
        np.testing.assert_allclose(predictor.predict(X), model.predict(X), atol=1e-4)

    def test_default_output_path(self, tmp_path):
        """Verify default extension swap."""
        X, y = _make_regression_data()
        model = LinearRegression().fit(X, y)

        onnx_path = str(tmp_path / "my_model.onnx")
        _export_to_onnx(model, n_features=X.shape[1], onnx_path=onnx_path)

        json_path = skjson.onnx_to_json(onnx_path)
        assert json_path.endswith(".json")
        assert "my_model.json" in json_path

    def test_custom_output_path(self, tmp_path):
        """Verify custom output path works."""
        X, y = _make_regression_data()
        model = LinearRegression().fit(X, y)

        onnx_path = str(tmp_path / "model.onnx")
        custom_output = str(tmp_path / "custom_output.json")
        _export_to_onnx(model, n_features=X.shape[1], onnx_path=onnx_path)

        json_path = skjson.onnx_to_json(onnx_path, output_path=custom_output)
        assert json_path == custom_output
        assert os.path.isfile(custom_output)

    def test_invalid_path_raises(self):
        """Verify error on non-existent file."""
        with pytest.raises(FileNotFoundError, match="ONNX file not found"):
            skjson.onnx_to_json("/nonexistent/path/model.onnx")

    def test_with_feature_names(self, tmp_path):
        """Verify feature names are preserved in the JSON output."""
        X, y = _make_regression_data(n_features=3)
        model = LinearRegression().fit(X, y)
        feature_names = ["feat_a", "feat_b", "feat_c"]

        onnx_path = str(tmp_path / "model.onnx")
        _export_to_onnx(model, n_features=X.shape[1], onnx_path=onnx_path)

        json_path = skjson.onnx_to_json(onnx_path, feature_names=feature_names)

        with open(json_path, "r") as f:
            data = json.load(f)

        assert data["meta"]["feature_names"] == feature_names


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
