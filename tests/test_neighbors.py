"""Tests for neighbors serialization."""

import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
import skjson

def test_kneighbors_classifier():
    X = np.random.rand(30, 3)
    y = np.random.randint(0, 3, 30)
    model = KNeighborsClassifier(n_neighbors=3).fit(X, y)
    predictor = skjson.from_dict(skjson.serialize_model(model))
    np.testing.assert_allclose(predictor.predict_proba(X), model.predict_proba(X), atol=1e-5)
    np.testing.assert_array_equal(predictor.predict(X), model.predict(X))

def test_kneighbors_regressor():
    X = np.random.rand(30, 3)
    y = np.random.rand(30)
    model = KNeighborsRegressor(n_neighbors=3).fit(X, y)
    predictor = skjson.from_dict(skjson.serialize_model(model))
    np.testing.assert_allclose(predictor.predict(X), model.predict(X), atol=1e-5)
