"""skjson — Export scikit-learn models to JSON for cross-language inference.

Usage:
    import skjson

    # Export
    json_str = skjson.to_json(model, feature_names=["x1", "x2"])
    skjson.save(model, "model.json", feature_names=["x1", "x2"])

    # Import
    predictor = skjson.load("model.json")
    predictions = predictor.predict(X)
"""

from __future__ import annotations

from ._version import __version__

# Import serializers sub-package to trigger auto-registration
from . import serializers as _serializers  # noqa: F401

# Public API — serialization
from .serialize import to_json, save, serialize_model

# Public API — deserialization
from .deserialize import load, from_json, from_dict

# Public API — schema
from .schema import validate_schema

__all__ = [
    "__version__",
    "to_json",
    "save",
    "serialize_model",
    "load",
    "from_json",
    "from_dict",
    "validate_schema",
]
