"""Serializers for sklearn SVM models (linear kernel only).

Supports: SVC (linear kernel), SVR (linear kernel), LinearSVC.
"""

from __future__ import annotations

import numpy as np

from skjson.serialize import register_serializer
from skjson.deserialize import register_deserializer
from skjson.utils import to_native


# ──────────────────────────────────────────────────────────────────────
# Inference Wrappers
# ──────────────────────────────────────────────────────────────────────

class SVCPredictor:
    """Inference wrapper for linear SVC (binary and multiclass via OvR)."""

    def __init__(self, coef, intercept, classes):
        self.coef = np.array(coef, dtype=np.float64)
        self.intercept = np.array(intercept, dtype=np.float64)
        self.classes = np.array(classes)

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        decision = X @ self.coef.T + self.intercept

        if len(self.classes) == 2:
            # Binary: sign of decision function
            indices = (decision.ravel() > 0).astype(int)
        else:
            # Multiclass OvR: class with highest decision value
            indices = np.argmax(decision, axis=1)

        return self.classes[indices]


class SVRPredictor:
    """Inference wrapper for linear SVR."""

    def __init__(self, coef, intercept):
        self.coef = np.array(coef, dtype=np.float64)
        self.intercept = np.array(intercept, dtype=np.float64)

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        return (X @ self.coef.T + self.intercept).ravel()


# ──────────────────────────────────────────────────────────────────────
# Serializers
# ──────────────────────────────────────────────────────────────────────

def _serialize_svc(model):
    if not hasattr(model, "coef_"):
        raise ValueError(
            "SVC serialization requires a linear kernel (kernel='linear') "
            "so that coef_ is available. Got kernel=%r." % getattr(model, "kernel", "?")
        )
    if len(model.classes_) > 2:
        raise NotImplementedError(
            "Multiclass SVC (OvO) is not supported. Please use LinearSVC for multiclass classification."
        )
    return {
        "coef": to_native(model.coef_),
        "intercept": to_native(model.intercept_),
        "classes": to_native(model.classes_),
    }


def _serialize_svr(model):
    if not hasattr(model, "coef_"):
        raise ValueError(
            "SVR serialization requires a linear kernel (kernel='linear') "
            "so that coef_ is available. Got kernel=%r." % getattr(model, "kernel", "?")
        )
    return {
        "coef": to_native(model.coef_),
        "intercept": to_native(model.intercept_),
    }


def _serialize_linear_svc(model):
    return {
        "coef": to_native(model.coef_),
        "intercept": to_native(model.intercept_),
        "classes": to_native(model.classes_),
    }


# ──────────────────────────────────────────────────────────────────────
# Deserializers
# ──────────────────────────────────────────────────────────────────────

def _deserialize_svc(data):
    p = data["params"]
    return SVCPredictor(coef=p["coef"], intercept=p["intercept"], classes=p["classes"])


def _deserialize_svr(data):
    p = data["params"]
    return SVRPredictor(coef=p["coef"], intercept=p["intercept"])


def _deserialize_linear_svc(data):
    p = data["params"]
    return SVCPredictor(coef=p["coef"], intercept=p["intercept"], classes=p["classes"])


# ──────────────────────────────────────────────────────────────────────
# Registration
# ──────────────────────────────────────────────────────────────────────

register_serializer("SVC", _serialize_svc)
register_deserializer("SVC", _deserialize_svc)

register_serializer("SVR", _serialize_svr)
register_deserializer("SVR", _deserialize_svr)

register_serializer("LinearSVC", _serialize_linear_svc)
register_deserializer("LinearSVC", _deserialize_linear_svc)
