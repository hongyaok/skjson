"""Tests for tree models serialization."""

import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
import skjson

def test_decision_tree_classifier():
    X = np.random.rand(20, 3)
    y = np.random.randint(0, 3, 20)
    model = DecisionTreeClassifier(max_depth=3).fit(X, y)
    predictor = skjson.from_dict(skjson.serialize_model(model))
    np.testing.assert_allclose(predictor.predict_proba(X), model.predict_proba(X), atol=1e-5)
    np.testing.assert_array_equal(predictor.predict(X), model.predict(X))

def test_decision_tree_regressor():
    X = np.random.rand(20, 3)
    y = np.random.rand(20)
    model = DecisionTreeRegressor(max_depth=3).fit(X, y)
    predictor = skjson.from_dict(skjson.serialize_model(model))
    np.testing.assert_allclose(predictor.predict(X), model.predict(X), atol=1e-5)

def test_random_forest_classifier():
    X = np.random.rand(20, 3)
    y = np.random.randint(0, 3, 20)
    model = RandomForestClassifier(n_estimators=5, max_depth=3).fit(X, y)
    predictor = skjson.from_dict(skjson.serialize_model(model))
    np.testing.assert_allclose(predictor.predict_proba(X), model.predict_proba(X), atol=1e-5)
    np.testing.assert_array_equal(predictor.predict(X), model.predict(X))

def test_random_forest_regressor():
    X = np.random.rand(20, 3)
    y = np.random.rand(20)
    model = RandomForestRegressor(n_estimators=5, max_depth=3).fit(X, y)
    predictor = skjson.from_dict(skjson.serialize_model(model))
    np.testing.assert_allclose(predictor.predict(X), model.predict(X), atol=1e-5)

def test_gradient_boosting_classifier_binary():
    X = np.random.rand(20, 3)
    y = np.random.randint(0, 2, 20)
    model = GradientBoostingClassifier(n_estimators=5, max_depth=3).fit(X, y)
    predictor = skjson.from_dict(skjson.serialize_model(model))
    np.testing.assert_allclose(predictor.predict_proba(X), model.predict_proba(X), atol=1e-4)
    np.testing.assert_array_equal(predictor.predict(X), model.predict(X))

def test_gradient_boosting_classifier_multiclass():
    X = np.random.rand(30, 3)
    y = np.random.randint(0, 3, 30)
    model = GradientBoostingClassifier(n_estimators=5, max_depth=3).fit(X, y)
    predictor = skjson.from_dict(skjson.serialize_model(model))
    np.testing.assert_allclose(predictor.predict_proba(X), model.predict_proba(X), atol=1e-4)
    np.testing.assert_array_equal(predictor.predict(X), model.predict(X))

def test_gradient_boosting_regressor():
    X = np.random.rand(20, 3)
    y = np.random.rand(20)
    model = GradientBoostingRegressor(n_estimators=5, max_depth=3).fit(X, y)
    predictor = skjson.from_dict(skjson.serialize_model(model))
    np.testing.assert_allclose(predictor.predict(X), model.predict(X), atol=1e-4)
