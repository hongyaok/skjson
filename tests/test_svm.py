"""Tests for SVM serialization."""

import numpy as np
import pytest
from sklearn.svm import SVC, SVR, LinearSVC
import skjson

def test_svc_binary():
    X = np.random.rand(20, 3)
    y = np.random.randint(0, 2, 20)
    model = SVC(kernel='linear').fit(X, y)
    predictor = skjson.from_dict(skjson.serialize_model(model))
    np.testing.assert_array_equal(predictor.predict(X), model.predict(X))

def test_svc_multiclass():
    X = np.random.rand(30, 3)
    y = np.random.randint(0, 3, 30)
    model = SVC(kernel='linear').fit(X, y)
    with pytest.raises(NotImplementedError, match="Multiclass SVC"):
        skjson.serialize_model(model)

def test_svr():
    X = np.random.rand(20, 3)
    y = np.random.rand(20)
    model = SVR(kernel='linear').fit(X, y)
    predictor = skjson.from_dict(skjson.serialize_model(model))
    np.testing.assert_allclose(predictor.predict(X), model.predict(X), atol=1e-5)

def test_linear_svc():
    X = np.random.rand(30, 3)
    y = np.random.randint(0, 3, 30)
    model = LinearSVC(dual=False).fit(X, y)
    predictor = skjson.from_dict(skjson.serialize_model(model))
    np.testing.assert_array_equal(predictor.predict(X), model.predict(X))
