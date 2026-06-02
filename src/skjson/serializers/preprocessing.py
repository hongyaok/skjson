"""Serializers for sklearn preprocessing transformers.

Supports: StandardScaler, MinMaxScaler, LabelEncoder.
"""

from __future__ import annotations

import numpy as np

from skjson.serialize import register_serializer
from skjson.deserialize import register_deserializer
from skjson.utils import to_native


# ──────────────────────────────────────────────────────────────────────
# Inference Wrappers
# ──────────────────────────────────────────────────────────────────────

class StandardScalerTransformer:
    """transform(X) = (X - mean) / scale"""

    def __init__(self, mean, scale, with_mean, with_std):
        self.mean = np.array(mean, dtype=np.float64) if mean is not None else None
        self.scale = np.array(scale, dtype=np.float64) if scale is not None else None
        self.with_mean = with_mean
        self.with_std = with_std

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64).copy()
        if self.with_mean and self.mean is not None:
            X -= self.mean
        if self.with_std and self.scale is not None:
            X /= self.scale
        return X


class MinMaxScalerTransformer:
    """transform(X) = X * scale + min_adjustment"""

    def __init__(self, scale, min_adj, data_min, data_range):
        self.scale = np.array(scale, dtype=np.float64)
        self.min_adj = np.array(min_adj, dtype=np.float64)
        self.data_min = np.array(data_min, dtype=np.float64)
        self.data_range = np.array(data_range, dtype=np.float64)

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        return X * self.scale + self.min_adj


class LabelEncoderTransformer:
    """transform(y) = integer index of each label."""

    def __init__(self, classes):
        self.classes = np.array(classes)
        self._label_to_idx = {label: i for i, label in enumerate(self.classes)}

    def transform(self, y):
        return np.array([self._label_to_idx[label] for label in y])

    def inverse_transform(self, y):
        return self.classes[np.asarray(y, dtype=int)]


# ──────────────────────────────────────────────────────────────────────
# Serializers
# ──────────────────────────────────────────────────────────────────────

def _serialize_standard_scaler(model):
    return {
        "mean": to_native(model.mean_) if model.with_mean else None,
        "scale": to_native(model.scale_) if model.with_std else None,
        "with_mean": bool(model.with_mean),
        "with_std": bool(model.with_std),
    }


def _serialize_minmax_scaler(model):
    return {
        "scale": to_native(model.scale_),
        "min": to_native(model.min_),
        "data_min": to_native(model.data_min_),
        "data_range": to_native(model.data_range_),
    }


def _serialize_label_encoder(model):
    return {
        "classes": to_native(model.classes_),
    }


# ──────────────────────────────────────────────────────────────────────
# Deserializers
# ──────────────────────────────────────────────────────────────────────

def _deserialize_standard_scaler(data):
    p = data["params"]
    return StandardScalerTransformer(
        mean=p["mean"],
        scale=p["scale"],
        with_mean=p["with_mean"],
        with_std=p["with_std"],
    )


def _deserialize_minmax_scaler(data):
    p = data["params"]
    return MinMaxScalerTransformer(
        scale=p["scale"],
        min_adj=p["min"],
        data_min=p["data_min"],
        data_range=p["data_range"],
    )


def _deserialize_label_encoder(data):
    return LabelEncoderTransformer(classes=data["params"]["classes"])


# ──────────────────────────────────────────────────────────────────────
# Registration
# ──────────────────────────────────────────────────────────────────────

register_serializer("StandardScaler", _serialize_standard_scaler)
register_deserializer("StandardScaler", _deserialize_standard_scaler)

register_serializer("MinMaxScaler", _serialize_minmax_scaler)
register_deserializer("MinMaxScaler", _deserialize_minmax_scaler)

register_serializer("LabelEncoder", _serialize_label_encoder)
register_deserializer("LabelEncoder", _deserialize_label_encoder)
