"""Core serialization dispatcher: routes sklearn models to the correct serializer."""

from __future__ import annotations

import json
from typing import Any, Callable

from .schema import build_envelope
from .utils import get_model_class_name

# Global registry: model class name → serializer function
# Each serializer function has the signature: (model) -> dict[str, Any]
_SERIALIZERS: dict[str, Callable] = {}


def register_serializer(model_class_name: str, serializer_fn: Callable) -> None:
    """Register a serializer function for a given sklearn model class name.

    Args:
        model_class_name: The class name string, e.g. 'LinearRegression'.
        serializer_fn: A callable that takes a fitted model and returns
                       a dict of its inference-relevant parameters.
    """
    _SERIALIZERS[model_class_name] = serializer_fn


def get_serializer(model) -> Callable:
    """Look up the serializer for a given model instance.

    Args:
        model: A fitted scikit-learn estimator.

    Returns:
        The registered serializer function.

    Raises:
        TypeError: If no serializer is registered for this model type.
    """
    class_name = get_model_class_name(model)
    if class_name not in _SERIALIZERS:
        supported = ", ".join(sorted(_SERIALIZERS.keys())) or "(none)"
        raise TypeError(
            f"No serializer registered for model type '{class_name}'. "
            f"Supported types: {supported}"
        )
    return _SERIALIZERS[class_name]


def serialize_model(
    model,
    feature_names: list[str] | None = None,
) -> dict[str, Any]:
    """Serialize a fitted sklearn model to a skjson dict.

    Args:
        model: A fitted scikit-learn estimator.
        feature_names: Optional list of feature names.

    Returns:
        A complete skjson document as a dict.
    """
    serializer_fn = get_serializer(model)
    params = serializer_fn(model)
    return build_envelope(model, params, feature_names)


def to_json(
    model,
    feature_names: list[str] | None = None,
    indent: int = 2,
) -> str:
    """Serialize a fitted sklearn model to a JSON string.

    Args:
        model: A fitted scikit-learn estimator.
        feature_names: Optional list of feature names.
        indent: JSON indentation level.

    Returns:
        A JSON string.
    """
    data = serialize_model(model, feature_names)
    return json.dumps(data, indent=indent)


def save(
    model,
    path: str,
    feature_names: list[str] | None = None,
    indent: int = 2,
) -> None:
    """Serialize a fitted sklearn model and write to a JSON file.

    Args:
        model: A fitted scikit-learn estimator.
        path: File path to write the JSON to.
        feature_names: Optional list of feature names.
        indent: JSON indentation level.
    """
    data = serialize_model(model, feature_names)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent)
