"""Tests for Phase 1 core infrastructure: utils, schema, serialize/deserialize dispatch."""

from __future__ import annotations

import json
import numpy as np
import pytest

from skjson.utils import to_native, get_model_class_name, get_task_type
from skjson.schema import build_meta, build_envelope, validate_schema
from skjson.serialize import (
    register_serializer,
    get_serializer,
    serialize_model,
    to_json,
    _SERIALIZERS,
)
from skjson.deserialize import (
    register_deserializer,
    get_deserializer,
    from_json,
    from_dict,
    _DESERIALIZERS,
)


# ──────────────────────────────────────────────────────────────────────
# utils.to_native
# ──────────────────────────────────────────────────────────────────────

class TestToNative:
    """Tests for numpy -> Python native conversion."""

    def test_int_types(self):
        for dtype in [np.int8, np.int16, np.int32, np.int64]:
            result = to_native(dtype(42))
            print(f"  to_native({dtype.__name__}(42)) = {result!r}  (type: {type(result).__name__})")
            assert result == 42
            assert isinstance(result, int)

    def test_float_types(self):
        for dtype in [np.float32, np.float64]:
            result = to_native(dtype(3.14))
            print(f"  to_native({dtype.__name__}(3.14)) = {result!r}  (type: {type(result).__name__})")
            assert isinstance(result, float)
            assert abs(result - 3.14) < 1e-5

    def test_bool(self):
        result_t = to_native(np.bool_(True))
        result_f = to_native(np.bool_(False))
        print(f"  to_native(np.bool_(True))  = {result_t!r}  (type: {type(result_t).__name__})")
        print(f"  to_native(np.bool_(False)) = {result_f!r}  (type: {type(result_f).__name__})")
        assert result_t is True
        assert result_f is False
        assert isinstance(result_t, bool)

    def test_1d_array(self):
        arr = np.array([1, 2, 3])
        result = to_native(arr)
        print(f"  to_native(np.array([1,2,3])) = {result!r}")
        assert result == [1, 2, 3]
        assert all(isinstance(x, int) for x in result)

    def test_2d_array(self):
        arr = np.array([[1.0, 2.0], [3.0, 4.0]])
        result = to_native(arr)
        print(f"  to_native(2d array) = {result!r}")
        assert result == [[1.0, 2.0], [3.0, 4.0]]

    def test_0d_array(self):
        arr = np.array(42)
        result = to_native(arr)
        print(f"  to_native(np.array(42)) = {result!r}  (type: {type(result).__name__})")
        assert result == 42
        assert isinstance(result, int)

    def test_nested_dict(self):
        data = {"a": np.int64(1), "b": np.array([1.0, 2.0])}
        result = to_native(data)
        print(f"  Input:  {data}")
        print(f"  Output: {result!r}")
        assert result == {"a": 1, "b": [1.0, 2.0]}
        assert isinstance(result["a"], int)

    def test_nested_list(self):
        data = [np.float64(1.0), np.int32(2), [np.bool_(True)]]
        result = to_native(data)
        print(f"  Input:  {data}")
        print(f"  Output: {result!r}")
        assert result == [1.0, 2, [True]]

    def test_none_passthrough(self):
        result = to_native(None)
        print(f"  to_native(None) = {result!r}")
        assert result is None

    def test_native_passthrough(self):
        for val in [42, 3.14, "hello", True]:
            result = to_native(val)
            print(f"  to_native({val!r}) = {result!r}  (passthrough)")
            assert result == val

    def test_unsupported_type_raises(self):
        print("  to_native(object()) -> expects TypeError")
        with pytest.raises(TypeError, match="Cannot convert"):
            to_native(object())
        print("  [OK] TypeError raised correctly")

    def test_result_is_json_serializable(self):
        """The whole point: output must be JSON-safe."""
        data = {
            "ints": np.array([1, 2, 3]),
            "floats": np.array([1.1, 2.2]),
            "scalar": np.float64(3.14),
            "nested": {"val": np.int64(99)},
        }
        result = to_native(data)
        json_str = json.dumps(result)
        print(f"  JSON output: {json_str}")
        assert isinstance(json_str, str)


# ──────────────────────────────────────────────────────────────────────
# utils helpers
# ──────────────────────────────────────────────────────────────────────

class TestUtilHelpers:
    def test_get_model_class_name(self):
        from sklearn.linear_model import LinearRegression
        model = LinearRegression()
        name = get_model_class_name(model)
        print(f"  get_model_class_name(LinearRegression()) = {name!r}")
        assert name == "LinearRegression"

    def test_get_task_type_classifier(self):
        from sklearn.linear_model import LogisticRegression
        model = LogisticRegression()
        task = get_task_type(model)
        print(f"  get_task_type(LogisticRegression()) = {task!r}")
        assert task == "classification"

    def test_get_task_type_regressor(self):
        from sklearn.linear_model import LinearRegression
        model = LinearRegression()
        task = get_task_type(model)
        print(f"  get_task_type(LinearRegression()) = {task!r}")
        assert task == "regression"

    def test_get_task_type_transformer(self):
        from sklearn.preprocessing import StandardScaler
        model = StandardScaler()
        task = get_task_type(model)
        print(f"  get_task_type(StandardScaler()) = {task!r}")
        assert task == "transform"


# ──────────────────────────────────────────────────────────────────────
# schema
# ──────────────────────────────────────────────────────────────────────

class TestSchema:
    """Tests for meta envelope building and validation."""

    @pytest.fixture
    def fitted_lr(self):
        from sklearn.linear_model import LinearRegression
        model = LinearRegression()
        X = np.array([[1, 2], [3, 4], [5, 6]])
        y = np.array([1, 2, 3])
        model.fit(X, y)
        return model

    @pytest.fixture
    def fitted_clf(self):
        from sklearn.linear_model import LogisticRegression
        model = LogisticRegression()
        X = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
        y = np.array([0, 1, 0, 1])
        model.fit(X, y)
        return model

    def test_build_meta_regression(self, fitted_lr):
        meta = build_meta(fitted_lr, feature_names=["x1", "x2"])
        print(f"  Meta envelope:\n{json.dumps(meta, indent=4)}")
        assert meta["library"] == "skjson"
        assert meta["model_type"] == "LinearRegression"
        assert meta["task"] == "regression"
        assert meta["n_features"] == 2
        assert meta["feature_names"] == ["x1", "x2"]
        assert meta["classes"] is None
        assert "serialized_at" in meta

    def test_build_meta_classification(self, fitted_clf):
        meta = build_meta(fitted_clf)
        print(f"  Meta envelope:\n{json.dumps(meta, indent=4)}")
        assert meta["task"] == "classification"
        assert meta["classes"] == [0, 1]

    def test_build_envelope(self, fitted_lr):
        params = {"coef": [0.5, 0.5], "intercept": 0.0}
        envelope = build_envelope(fitted_lr, params, feature_names=["a", "b"])
        print(f"  Envelope keys: {list(envelope.keys())}")
        print(f"  Params: {envelope['params']}")
        assert "meta" in envelope
        assert "params" in envelope
        assert envelope["params"] == params

    def test_validate_schema_valid(self):
        data = {
            "meta": {
                "library": "skjson",
                "version": "0.1.0",
                "model_type": "LinearRegression",
                "task": "regression",
                "n_features": 2,
            },
            "params": {"coef": [1, 2], "intercept": 0},
        }
        validate_schema(data)
        print("  [OK] Valid schema accepted")

    def test_validate_schema_missing_meta(self):
        print("  validate_schema({'params': {}}) -> expects ValueError")
        with pytest.raises(ValueError, match="Missing required top-level keys"):
            validate_schema({"params": {}})
        print("  [OK] ValueError raised correctly")

    def test_validate_schema_missing_params(self):
        print("  validate_schema({'meta': {}}) -> expects ValueError")
        with pytest.raises(ValueError, match="Missing required top-level keys"):
            validate_schema({"meta": {}})
        print("  [OK] ValueError raised correctly")

    def test_validate_schema_wrong_library(self):
        data = {
            "meta": {
                "library": "other",
                "version": "1.0",
                "model_type": "X",
                "task": "regression",
                "n_features": 1,
            },
            "params": {},
        }
        print(f"  Testing with library={data['meta']['library']!r}")
        with pytest.raises(ValueError, match="Unrecognized library"):
            validate_schema(data)
        print("  [OK] ValueError raised correctly")

    def test_validate_schema_not_dict(self):
        print("  validate_schema('not a dict') -> expects ValueError")
        with pytest.raises(ValueError, match="Expected a dict"):
            validate_schema("not a dict")
        print("  [OK] ValueError raised correctly")

    def test_meta_is_json_serializable(self, fitted_lr):
        meta = build_meta(fitted_lr)
        json_str = json.dumps(meta)
        print(f"  Serialized meta: {json_str[:120]}...")
        assert isinstance(json_str, str)


# ──────────────────────────────────────────────────────────────────────
# serialize dispatcher
# ──────────────────────────────────────────────────────────────────────

class TestSerializeDispatcher:
    """Tests for serializer registration and dispatch."""

    def setup_method(self):
        """Save and restore registry to avoid test pollution."""
        self._backup = dict(_SERIALIZERS)

    def teardown_method(self):
        _SERIALIZERS.clear()
        _SERIALIZERS.update(self._backup)

    def test_register_and_get_serializer(self):
        def dummy_serializer(model):
            return {"dummy": True}

        register_serializer("DummyModel", dummy_serializer)
        retrieved = get_serializer(type("DummyModel", (), {})())
        print(f"  Registered 'DummyModel' -> retrieved same fn: {retrieved is dummy_serializer}")
        assert retrieved is dummy_serializer

    def test_get_serializer_unknown_raises(self):
        print("  get_serializer(UnknownModel) -> expects TypeError")
        with pytest.raises(TypeError, match="No serializer registered"):
            get_serializer(type("UnknownModel", (), {})())
        print("  [OK] TypeError raised correctly")

    def test_serialize_model_dispatches(self):
        """Register a mock serializer and verify end-to-end dispatch."""
        from sklearn.linear_model import LinearRegression

        def mock_lr_serializer(model):
            return {"coef": to_native(model.coef_), "intercept": to_native(model.intercept_)}

        register_serializer("LinearRegression", mock_lr_serializer)

        model = LinearRegression()
        X = np.array([[1, 2], [3, 4], [5, 6]])
        y = np.array([1, 2, 3])
        model.fit(X, y)

        result = serialize_model(model, feature_names=["a", "b"])
        print(f"  model_type: {result['meta']['model_type']}")
        print(f"  n_features: {result['meta']['n_features']}")
        print(f"  params: {result['params']}")

        assert result["meta"]["model_type"] == "LinearRegression"
        assert result["meta"]["n_features"] == 2
        assert "coef" in result["params"]
        assert "intercept" in result["params"]

    def test_to_json_returns_valid_json(self):
        """to_json should return a parseable JSON string."""
        from sklearn.linear_model import LinearRegression

        def mock_serializer(model):
            return {"coef": to_native(model.coef_), "intercept": to_native(model.intercept_)}

        register_serializer("LinearRegression", mock_serializer)

        model = LinearRegression().fit(
            np.array([[1], [2], [3]]), np.array([1, 2, 3])
        )

        json_str = to_json(model)
        data = json.loads(json_str)
        print(f"  JSON output:\n{json_str}")
        assert data["meta"]["library"] == "skjson"
        assert isinstance(data["params"]["coef"], list)


# ──────────────────────────────────────────────────────────────────────
# deserialize dispatcher
# ──────────────────────────────────────────────────────────────────────

class TestDeserializeDispatcher:
    """Tests for deserializer registration and dispatch."""

    def setup_method(self):
        self._backup = dict(_DESERIALIZERS)

    def teardown_method(self):
        _DESERIALIZERS.clear()
        _DESERIALIZERS.update(self._backup)

    def test_register_and_get_deserializer(self):
        def dummy_deser(data):
            return "dummy_wrapper"

        register_deserializer("DummyModel", dummy_deser)
        retrieved = get_deserializer("DummyModel")
        print(f"  Registered 'DummyModel' -> retrieved same fn: {retrieved is dummy_deser}")
        assert retrieved is dummy_deser

    def test_get_deserializer_unknown_raises(self):
        print("  get_deserializer('UnknownModel') -> expects TypeError")
        with pytest.raises(TypeError, match="No deserializer registered"):
            get_deserializer("UnknownModel")
        print("  [OK] TypeError raised correctly")

    def test_from_dict_dispatches(self):
        """Register a mock deserializer and verify from_dict works."""

        class MockPredictor:
            def predict(self, X):
                return [0] * len(X)

        def mock_deser(data):
            return MockPredictor()

        register_deserializer("MockModel", mock_deser)

        data = {
            "meta": {
                "library": "skjson",
                "version": "0.1.0",
                "model_type": "MockModel",
                "task": "classification",
                "n_features": 2,
            },
            "params": {"dummy": True},
        }

        predictor = from_dict(data)
        preds = predictor.predict([[1, 2]])
        print(f"  predictor.predict([[1, 2]]) = {preds}")
        assert hasattr(predictor, "predict")
        assert preds == [0]

    def test_from_json_roundtrip(self):
        """Test that from_json parses and dispatches correctly."""

        def mock_deser(data):
            return data["params"]

        register_deserializer("TestModel", mock_deser)

        json_str = json.dumps({
            "meta": {
                "library": "skjson",
                "version": "0.1.0",
                "model_type": "TestModel",
                "task": "regression",
                "n_features": 1,
            },
            "params": {"value": 42},
        })

        result = from_json(json_str)
        print(f"  from_json(...) = {result!r}")
        assert result == {"value": 42}

    def test_from_dict_validates_schema(self):
        """from_dict should reject malformed data."""
        print("  from_dict({'bad': 'data'}) -> expects ValueError")
        with pytest.raises(ValueError):
            from_dict({"bad": "data"})
        print("  [OK] ValueError raised correctly")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
