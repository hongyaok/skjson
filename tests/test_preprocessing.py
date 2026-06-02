"""Tests for preprocessing serialization."""

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
import skjson

def test_standard_scaler():
    X = np.random.rand(20, 3) * 10
    model = StandardScaler().fit(X)
    transformer = skjson.from_dict(skjson.serialize_model(model))
    np.testing.assert_allclose(transformer.transform(X), model.transform(X), atol=1e-5)

def test_minmax_scaler():
    X = np.random.rand(20, 3) * 10
    model = MinMaxScaler().fit(X)
    transformer = skjson.from_dict(skjson.serialize_model(model))
    np.testing.assert_allclose(transformer.transform(X), model.transform(X), atol=1e-5)

def test_label_encoder():
    y = np.array(['cat', 'dog', 'fish', 'dog', 'cat'])
    model = LabelEncoder().fit(y)
    transformer = skjson.from_dict(skjson.serialize_model(model))
    np.testing.assert_array_equal(transformer.transform(y), model.transform(y))
    # inverse transform
    encoded = transformer.transform(y)
    np.testing.assert_array_equal(transformer.inverse_transform(encoded), model.inverse_transform(encoded))
