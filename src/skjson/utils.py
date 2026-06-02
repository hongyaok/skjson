"""Utility functions for converting numpy types to JSON-safe Python natives."""

from __future__ import annotations

import numpy as np


def to_native(obj):
    """Recursively convert numpy types to Python native types.

    Handles:
    - numpy scalars (int64, float64, bool_, etc.) → int, float, bool
    - numpy ndarrays → nested Python lists
    - dicts → dicts with converted values
    - lists/tuples → lists with converted elements
    - None, str, int, float, bool → pass-through
    """
    if obj is None:
        return None

    # numpy ndarray → nested list
    if isinstance(obj, np.ndarray):
        return _ndarray_to_list(obj)

    # numpy integer types
    if isinstance(obj, (np.integer,)):
        return int(obj)

    # numpy floating types
    if isinstance(obj, (np.floating,)):
        return float(obj)

    # numpy boolean
    if isinstance(obj, (np.bool_,)):
        return bool(obj)

    # numpy bytes/string
    if isinstance(obj, (np.bytes_, np.str_)):
        return str(obj)

    # dict → recurse into values
    if isinstance(obj, dict):
        return {k: to_native(v) for k, v in obj.items()}

    # list or tuple → recurse into elements
    if isinstance(obj, (list, tuple)):
        return [to_native(item) for item in obj]

    # Python native types → pass-through
    if isinstance(obj, (int, float, bool, str)):
        return obj

    raise TypeError(
        f"Cannot convert object of type {type(obj).__name__} to a JSON-safe type. "
        f"Value: {obj!r}"
    )


def _ndarray_to_list(arr: np.ndarray) -> list:
    """Convert a numpy ndarray to a nested Python list with native types."""
    if arr.ndim == 0:
        # 0-d array → scalar
        return to_native(arr.item())
    return [to_native(item) for item in arr.tolist()]


def get_model_class_name(model) -> str:
    """Return the fully qualified class name of a model, e.g. 'LinearRegression'."""
    return type(model).__name__


def get_task_type(model) -> str:
    """Infer the task type from a fitted sklearn model.

    Returns:
        'classification', 'regression', or 'transform'
    """
    from sklearn.base import ClassifierMixin, RegressorMixin, TransformerMixin

    if isinstance(model, ClassifierMixin):
        return "classification"
    elif isinstance(model, RegressorMixin):
        return "regression"
    elif isinstance(model, TransformerMixin):
        return "transform"
    else:
        return "unknown"
