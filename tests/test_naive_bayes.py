"""Tests for naive bayes serialization."""

import numpy as np
import pytest
from sklearn.naive_bayes import GaussianNB
import skjson

def test_gaussian_nb():
    X = np.random.rand(20, 3)
    y = np.random.randint(0, 3, 20)
    model = GaussianNB().fit(X, y)
    predictor = skjson.from_dict(skjson.serialize_model(model))
    np.testing.assert_allclose(predictor.predict_proba(X), model.predict_proba(X), atol=1e-5)
    np.testing.assert_array_equal(predictor.predict(X), model.predict(X))
