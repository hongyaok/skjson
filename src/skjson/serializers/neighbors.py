"""Serializers for sklearn KNN models.

Supports: KNeighborsClassifier, KNeighborsRegressor.

Note: KNN is a lazy learner, so the full training dataset is stored in JSON.
"""

from __future__ import annotations

import numpy as np

from skjson.serialize import register_serializer
from skjson.deserialize import register_deserializer
from skjson.utils import to_native


# ──────────────────────────────────────────────────────────────────────
# Inference Wrappers
# ──────────────────────────────────────────────────────────────────────

def _compute_distances(X, training_data, metric="euclidean"):
    """Compute pairwise distances between X and training_data.

    Returns shape (n_samples, n_training).
    """
    if metric in ("euclidean", "minkowski"):
        # Euclidean distance (minkowski p=2)
        # ||a - b||^2 = ||a||^2 + ||b||^2 - 2*a.b
        X_sq = np.sum(X ** 2, axis=1, keepdims=True)
        T_sq = np.sum(training_data ** 2, axis=1)
        dist_sq = X_sq + T_sq - 2.0 * X @ training_data.T
        dist_sq = np.maximum(dist_sq, 0.0)  # numerical safety
        return np.sqrt(dist_sq)
    else:
        raise ValueError(f"Unsupported metric: {metric!r}. Only 'euclidean' is supported.")


class KNeighborsClassifierPredictor:
    def __init__(self, training_data, training_labels, n_neighbors, metric, classes):
        self.training_data = np.array(training_data, dtype=np.float64)
        self.training_labels = np.array(training_labels)
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.classes = np.array(classes)

    def predict(self, X):
        proba = self.predict_proba(X)
        indices = np.argmax(proba, axis=1)
        return self.classes[indices]

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        distances = _compute_distances(X, self.training_data, self.metric)
        n_samples = X.shape[0]
        n_classes = len(self.classes)
        class_to_idx = {c: i for i, c in enumerate(self.classes)}

        proba = np.zeros((n_samples, n_classes))
        for i in range(n_samples):
            nearest_idx = np.argsort(distances[i])[:self.n_neighbors]
            for idx in nearest_idx:
                label = self.training_labels[idx]
                # Handle both scalar and array labels
                if hasattr(label, '__len__'):
                    label = label[0] if len(label) == 1 else label
                cls_idx = class_to_idx.get(label, class_to_idx.get(int(label), 0))
                proba[i, cls_idx] += 1.0
            proba[i] /= self.n_neighbors

        return proba


class KNeighborsRegressorPredictor:
    def __init__(self, training_data, training_labels, n_neighbors, metric):
        self.training_data = np.array(training_data, dtype=np.float64)
        self.training_labels = np.array(training_labels, dtype=np.float64)
        self.n_neighbors = n_neighbors
        self.metric = metric

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        distances = _compute_distances(X, self.training_data, self.metric)
        n_samples = X.shape[0]

        preds = np.zeros(n_samples)
        for i in range(n_samples):
            nearest_idx = np.argsort(distances[i])[:self.n_neighbors]
            preds[i] = self.training_labels[nearest_idx].mean()

        return preds


# ──────────────────────────────────────────────────────────────────────
# Serializers
# ──────────────────────────────────────────────────────────────────────

def _serialize_knc(model):
    return {
        "training_data": to_native(model._fit_X),
        "training_labels": to_native(model._y),
        "n_neighbors": int(model.n_neighbors),
        "metric": str(model.effective_metric_),
        "classes": to_native(model.classes_),
    }


def _serialize_knr(model):
    return {
        "training_data": to_native(model._fit_X),
        "training_labels": to_native(model._y),
        "n_neighbors": int(model.n_neighbors),
        "metric": str(model.effective_metric_),
    }


# ──────────────────────────────────────────────────────────────────────
# Deserializers
# ──────────────────────────────────────────────────────────────────────

def _deserialize_knc(data):
    p = data["params"]
    return KNeighborsClassifierPredictor(
        training_data=p["training_data"],
        training_labels=p["training_labels"],
        n_neighbors=p["n_neighbors"],
        metric=p["metric"],
        classes=p["classes"],
    )


def _deserialize_knr(data):
    p = data["params"]
    return KNeighborsRegressorPredictor(
        training_data=p["training_data"],
        training_labels=p["training_labels"],
        n_neighbors=p["n_neighbors"],
        metric=p["metric"],
    )


# ──────────────────────────────────────────────────────────────────────
# Registration
# ──────────────────────────────────────────────────────────────────────

register_serializer("KNeighborsClassifier", _serialize_knc)
register_deserializer("KNeighborsClassifier", _deserialize_knc)

register_serializer("KNeighborsRegressor", _serialize_knr)
register_deserializer("KNeighborsRegressor", _deserialize_knr)
