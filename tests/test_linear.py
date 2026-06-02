"""Tests for linear models serialization."""

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LogisticRegression
import skjson

def test_linear_regression():
    X = np.random.rand(10, 3)
    y = np.random.rand(10)
    model = LinearRegression().fit(X, y)
    
    data = skjson.serialize_model(model)
    predictor = skjson.from_dict(data)
    
    np.testing.assert_allclose(predictor.predict(X), model.predict(X), atol=1e-5)

def test_ridge():
    X = np.random.rand(10, 3)
    y = np.random.rand(10)
    model = Ridge().fit(X, y)
    
    data = skjson.serialize_model(model)
    predictor = skjson.from_dict(data)
    
    np.testing.assert_allclose(predictor.predict(X), model.predict(X), atol=1e-5)

def test_lasso():
    X = np.random.rand(10, 3)
    y = np.random.rand(10)
    model = Lasso().fit(X, y)
    
    data = skjson.serialize_model(model)
    predictor = skjson.from_dict(data)
    
    np.testing.assert_allclose(predictor.predict(X), model.predict(X), atol=1e-5)

def test_logistic_regression_binary():
    X = np.random.rand(10, 3)
    y = np.random.randint(0, 2, 10)
    model = LogisticRegression().fit(X, y)
    
    data = skjson.serialize_model(model)
    predictor = skjson.from_dict(data)
    
    np.testing.assert_allclose(predictor.predict_proba(X), model.predict_proba(X), atol=1e-5)
    np.testing.assert_array_equal(predictor.predict(X), model.predict(X))

def test_logistic_regression_multiclass():
    X = np.random.rand(20, 3)
    y = np.random.randint(0, 3, 20)
    model = LogisticRegression().fit(X, y)
    
    data = skjson.serialize_model(model)
    predictor = skjson.from_dict(data)
    
    np.testing.assert_allclose(predictor.predict_proba(X), model.predict_proba(X), atol=1e-5)
    np.testing.assert_array_equal(predictor.predict(X), model.predict(X))
