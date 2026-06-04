"""Converters for loading serialized sklearn models and saving as skjson JSON.

Provides:
- joblib_to_json: Convert a joblib-serialized sklearn model to skjson JSON.
- onnx_to_json: Convert an ONNX model (exported from sklearn) to skjson JSON.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def joblib_to_json(
    joblib_path: str,
    output_path: str | None = None,
    feature_names: list[str] | None = None,
    indent: int = 2,
) -> str:
    """Load a joblib-serialized sklearn model and save as skjson JSON.

    Args:
        joblib_path: Path to the .joblib file.
        output_path: Output JSON path. Defaults to same name with .json extension.
        feature_names: Optional list of feature names to include in the meta.
        indent: JSON indentation level.

    Returns:
        The output file path.

    Raises:
        FileNotFoundError: If the joblib file does not exist.
    """
    import joblib

    joblib_path = str(joblib_path)
    if not os.path.isfile(joblib_path):
        raise FileNotFoundError(f"Joblib file not found: {joblib_path}")

    # Default output path: swap extension to .json
    if output_path is None:
        output_path = str(Path(joblib_path).with_suffix(".json"))

    # Load the sklearn model from joblib
    model = joblib.load(joblib_path)

    # Use skjson's existing serialization pipeline
    from .serialize import save
    save(model, output_path, feature_names=feature_names, indent=indent)

    return output_path


def onnx_to_json(
    onnx_path: str,
    output_path: str | None = None,
    feature_names: list[str] | None = None,
    indent: int = 2,
) -> str:
    """Load an ONNX model (exported from sklearn via skl2onnx) and save as skjson JSON.

    Parses the ONNX graph to identify the sklearn model type from operator nodes,
    extracts model parameters from ONNX attributes, and produces a skjson JSON file.

    Args:
        onnx_path: Path to the .onnx file.
        output_path: Output JSON path. Defaults to same name with .json extension.
        feature_names: Optional list of feature names to include in the meta.
        indent: JSON indentation level.

    Returns:
        The output file path.

    Raises:
        FileNotFoundError: If the ONNX file does not exist.
        ValueError: If the ONNX model type is not supported by skjson.
    """
    import onnx

    onnx_path = str(onnx_path)
    if not os.path.isfile(onnx_path):
        raise FileNotFoundError(f"ONNX file not found: {onnx_path}")

    # Default output path: swap extension to .json
    if output_path is None:
        output_path = str(Path(onnx_path).with_suffix(".json"))

    # Load the ONNX model
    onnx_model = onnx.load(onnx_path)

    # Parse the ONNX graph and build skjson document
    from .onnx_parsers import parse_onnx_model
    skjson_data = parse_onnx_model(onnx_model, feature_names=feature_names)

    # Write JSON
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(skjson_data, f, indent=indent)

    return output_path
