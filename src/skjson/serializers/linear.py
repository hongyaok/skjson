"""Serializers for sklearn linear models: LinearRegression, Ridge, Lasso, LogisticRegression."""

from __future__ import annotations

import numpy as np

from skjson.serialize import register_serializer
from skjson.deserialize import register_deserializer
from skjson.utils import to_native


# ──────────────────────────────────────────────────────────────────────
# Inference Wrappers
# ──────────────────────────────────────────────────────────────────────

class LinearRegressionPredictor:
    """Pure-Python/numpy inference wrapper for linear regression models."""

    def __init__(self, coef, intercept):
        self.coef = np.array(coef)
        self.intercept = np.array(intercept)

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        if self.coef.ndim == 1:
            return X @ self.coef + self.intercept
        else:
            return X @ self.coef.T + self.intercept


class LogisticRegressionPredictor:
    """Pure-Python/numpy inference wrapper for logistic regression."""

    def __init__(self, coef, intercept, classes):
        self.coef = np.array(coef, dtype=np.float64)
        self.intercept = np.array(intercept, dtype=np.float64)
        self.classes = np.array(classes)

    def predict(self, X):
        proba = self.predict_proba(X)
        indices = np.argmax(proba, axis=1)
        return self.classes[indices]

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        raw = X @ self.coef.T + self.intercept

        if self.coef.shape[0] == 1:
            # Binary classification: sigmoid
            p1 = 1.0 / (1.0 + np.exp(-raw.ravel()))
            return np.column_stack([1.0 - p1, p1])
        else:
            # Multiclass: softmax
            raw_shifted = raw - np.max(raw, axis=1, keepdims=True)
            exp_raw = np.exp(raw_shifted)
            return exp_raw / exp_raw.sum(axis=1, keepdims=True)


# ──────────────────────────────────────────────────────────────────────
# Serializers
# ──────────────────────────────────────────────────────────────────────

def _serialize_linear(model):
    """Serialize LinearRegression / Ridge / Lasso."""
    return {
        "coef": to_native(model.coef_),
        "intercept": to_native(model.intercept_),
    }


def _serialize_logistic(model):
    """Serialize LogisticRegression."""
    return {
        "coef": to_native(model.coef_),
        "intercept": to_native(model.intercept_),
        "classes": to_native(model.classes_),
    }


# ──────────────────────────────────────────────────────────────────────
# Deserializers
# ──────────────────────────────────────────────────────────────────────

def _deserialize_linear(data):
    return LinearRegressionPredictor(
        coef=data["params"]["coef"],
        intercept=data["params"]["intercept"],
    )


def _deserialize_logistic(data):
    return LogisticRegressionPredictor(
        coef=data["params"]["coef"],
        intercept=data["params"]["intercept"],
        classes=data["params"]["classes"],
    )


# ──────────────────────────────────────────────────────────────────────
# Registration
# ──────────────────────────────────────────────────────────────────────

for _name in ("LinearRegression", "Ridge", "Lasso", "ElasticNet"):
    register_serializer(_name, _serialize_linear)
    register_deserializer(_name, _deserialize_linear)

register_serializer("LogisticRegression", _serialize_logistic)
register_deserializer("LogisticRegression", _deserialize_logistic)
