"""Serializer for sklearn Gaussian Naive Bayes."""

from __future__ import annotations

import numpy as np

from skjson.serialize import register_serializer
from skjson.deserialize import register_deserializer
from skjson.utils import to_native


# ──────────────────────────────────────────────────────────────────────
# Inference Wrapper
# ──────────────────────────────────────────────────────────────────────

class GaussianNBPredictor:
    """Pure-numpy inference for Gaussian Naive Bayes.

    P(class_k | X) ~ P(class_k) * prod_j N(x_j; theta_kj, var_kj)
    """

    def __init__(self, theta, var, class_prior, classes):
        self.theta = np.array(theta, dtype=np.float64)       # (n_classes, n_features)
        self.var = np.array(var, dtype=np.float64)             # (n_classes, n_features)
        self.class_prior = np.array(class_prior, dtype=np.float64)  # (n_classes,)
        self.classes = np.array(classes)

    def predict(self, X):
        proba = self.predict_proba(X)
        indices = np.argmax(proba, axis=1)
        return self.classes[indices]

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        log_proba = self._joint_log_likelihood(X)

        # Normalize to get probabilities (log-sum-exp trick)
        log_max = np.max(log_proba, axis=1, keepdims=True)
        log_proba_shifted = log_proba - log_max
        proba = np.exp(log_proba_shifted)
        proba /= proba.sum(axis=1, keepdims=True)
        return proba

    def _joint_log_likelihood(self, X):
        """Compute log P(class_k) + log P(X | class_k) for each class."""
        n_samples = X.shape[0]
        n_classes = len(self.classes)
        log_likelihood = np.zeros((n_samples, n_classes))

        for k in range(n_classes):
            # log P(class_k)
            log_prior = np.log(self.class_prior[k])

            # log P(X | class_k) = sum_j log N(x_j; theta_kj, var_kj)
            # = sum_j [-0.5 * log(2*pi*var_kj) - 0.5 * (x_j - theta_kj)^2 / var_kj]
            diff = X - self.theta[k]
            log_pdf = -0.5 * np.log(2.0 * np.pi * self.var[k]) - 0.5 * (diff ** 2) / self.var[k]
            log_likelihood[:, k] = log_prior + log_pdf.sum(axis=1)

        return log_likelihood


# ──────────────────────────────────────────────────────────────────────
# Serializer / Deserializer
# ──────────────────────────────────────────────────────────────────────

def _serialize_gnb(model):
    return {
        "theta": to_native(model.theta_),
        "var": to_native(model.var_),
        "class_prior": to_native(model.class_prior_),
        "classes": to_native(model.classes_),
    }


def _deserialize_gnb(data):
    p = data["params"]
    return GaussianNBPredictor(
        theta=p["theta"],
        var=p["var"],
        class_prior=p["class_prior"],
        classes=p["classes"],
    )


register_serializer("GaussianNB", _serialize_gnb)
register_deserializer("GaussianNB", _deserialize_gnb)
