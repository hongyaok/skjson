"""Core deserialization dispatcher: loads skjson JSON and returns inference wrappers."""

from __future__ import annotations

import json
from typing import Any, Callable

from .schema import validate_schema

# Global registry: model_type string → deserializer function
# Each deserializer returns an inference wrapper with .predict() / .predict_proba()
_DESERIALIZERS: dict[str, Callable] = {}


def register_deserializer(model_type: str, deserializer_fn: Callable) -> None:
    """Register a deserializer function for a given model type string.

    Args:
        model_type: The model type string as stored in meta.model_type,
                    e.g. 'LinearRegression'.
        deserializer_fn: A callable that takes the full skjson dict and
                         returns an inference wrapper object.
    """
    _DESERIALIZERS[model_type] = deserializer_fn


def get_deserializer(model_type: str) -> Callable:
    """Look up the deserializer for a given model type string.

    Args:
        model_type: The model type name.

    Returns:
        The registered deserializer function.

    Raises:
        TypeError: If no deserializer is registered for this model type.
    """
    if model_type not in _DESERIALIZERS:
        supported = ", ".join(sorted(_DESERIALIZERS.keys())) or "(none)"
        raise TypeError(
            f"No deserializer registered for model type '{model_type}'. "
            f"Supported types: {supported}"
        )
    return _DESERIALIZERS[model_type]


def load(path: str) -> Any:
    """Load a skjson JSON file and return an inference wrapper.

    Args:
        path: Path to the JSON file.

    Returns:
        An inference wrapper with .predict() and optionally .predict_proba().
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return from_dict(data)


def from_json(json_str: str) -> Any:
    """Parse a skjson JSON string and return an inference wrapper.

    Args:
        json_str: A JSON string.

    Returns:
        An inference wrapper with .predict() and optionally .predict_proba().
    """
    data = json.loads(json_str)
    return from_dict(data)


def from_dict(data: dict[str, Any]) -> Any:
    """Convert a skjson dict to an inference wrapper.

    Args:
        data: A complete skjson document as a dict.

    Returns:
        An inference wrapper with .predict() and optionally .predict_proba().
    """
    validate_schema(data)
    model_type = data["meta"]["model_type"]
    deserializer_fn = get_deserializer(model_type)
    return deserializer_fn(data)
