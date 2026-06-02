"""Meta envelope builder and schema validator for skjson JSON format."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import sklearn

from ._version import __version__
from .utils import get_model_class_name, get_task_type, to_native

# Required top-level keys in a valid skjson document
_REQUIRED_KEYS = {"meta", "params"}
_REQUIRED_META_KEYS = {"library", "version", "model_type", "task", "n_features"}


def build_meta(
    model,
    feature_names: list[str] | None = None,
) -> dict[str, Any]:
    """Build the meta envelope for a fitted sklearn model.

    Args:
        model: A fitted scikit-learn estimator.
        feature_names: Optional list of feature names.

    Returns:
        A dict containing the meta block.
    """
    model_type = get_model_class_name(model)
    task = get_task_type(model)

    # Determine n_features
    n_features = getattr(model, "n_features_in_", None)
    if n_features is not None:
        n_features = int(n_features)

    # Determine class labels (classification only)
    classes = None
    if task == "classification" and hasattr(model, "classes_"):
        classes = to_native(model.classes_)

    meta = {
        "library": "skjson",
        "version": __version__,
        "sklearn_version": sklearn.__version__,
        "model_type": model_type,
        "task": task,
        "n_features": n_features,
        "feature_names": feature_names,
        "classes": classes,
        "serialized_at": datetime.now(timezone.utc).isoformat(),
    }

    return meta


def build_envelope(
    model,
    params: dict[str, Any],
    feature_names: list[str] | None = None,
) -> dict[str, Any]:
    """Build the full JSON envelope (meta + params).

    Args:
        model: A fitted scikit-learn estimator.
        params: The model-specific serialized parameters.
        feature_names: Optional list of feature names.

    Returns:
        A complete skjson document as a dict.
    """
    return {
        "meta": build_meta(model, feature_names),
        "params": params,
    }


def validate_schema(data: dict[str, Any]) -> None:
    """Validate that a loaded dict conforms to the skjson schema.

    Args:
        data: A dict loaded from a skjson JSON file.

    Raises:
        ValueError: If required keys are missing or meta is malformed.
    """
    if not isinstance(data, dict):
        raise ValueError(f"Expected a dict, got {type(data).__name__}")

    missing_top = _REQUIRED_KEYS - data.keys()
    if missing_top:
        raise ValueError(f"Missing required top-level keys: {missing_top}")

    meta = data["meta"]
    if not isinstance(meta, dict):
        raise ValueError(f"'meta' must be a dict, got {type(meta).__name__}")

    missing_meta = _REQUIRED_META_KEYS - meta.keys()
    if missing_meta:
        raise ValueError(f"Missing required meta keys: {missing_meta}")

    if meta.get("library") != "skjson":
        raise ValueError(
            f"Unrecognized library: {meta.get('library')!r}. Expected 'skjson'."
        )
