"""Parse ONNX models exported from sklearn (via skl2onnx) into skjson format.

This module maps ONNX operator nodes (op_type) to skjson parameter dicts,
enabling direct conversion of ONNX files to skjson JSON without needing
the original sklearn model object.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np

from ._version import __version__


# ──────────────────────────────────────────────────────────────────────
# ONNX Attribute Helpers
# ──────────────────────────────────────────────────────────────────────

def _get_attr(node, name, default=None):
    """Extract a named attribute from an ONNX node."""
    for attr in node.attribute:
        if attr.name == name:
            # Determine attribute type from the proto
            from onnx import AttributeProto
            if attr.type == AttributeProto.FLOAT:
                return float(attr.f)
            elif attr.type == AttributeProto.INT:
                return int(attr.i)
            elif attr.type == AttributeProto.STRING:
                return attr.s.decode("utf-8") if isinstance(attr.s, bytes) else str(attr.s)
            elif attr.type == AttributeProto.FLOATS:
                return list(attr.floats)
            elif attr.type == AttributeProto.INTS:
                return [int(x) for x in attr.ints]
            elif attr.type == AttributeProto.STRINGS:
                return [s.decode("utf-8") if isinstance(s, bytes) else str(s) for s in attr.strings]
            else:
                return default
    return default


def _find_nodes_by_op_type(graph, op_type: str) -> list:
    """Find all nodes in an ONNX graph with the given op_type."""
    return [node for node in graph.node if node.op_type == op_type]


def _find_node_by_op_type(graph, op_type: str):
    """Find the first node in an ONNX graph with the given op_type, or None."""
    nodes = _find_nodes_by_op_type(graph, op_type)
    return nodes[0] if nodes else None


# ──────────────────────────────────────────────────────────────────────
# ONNX op_type → skjson model_type Mapping
# ──────────────────────────────────────────────────────────────────────

# Mapping from ONNX op_type to a parser function.
# Each parser takes (graph, node, onnx_model) and returns (model_type, task, params, meta_extras).
_ONNX_PARSERS: dict[str, Any] = {}


def _register_onnx_parser(op_type: str, parser_fn):
    """Register an ONNX op_type parser."""
    _ONNX_PARSERS[op_type] = parser_fn


# ──────────────────────────────────────────────────────────────────────
# Main Entry Point
# ──────────────────────────────────────────────────────────────────────

def parse_onnx_model(
    onnx_model,
    feature_names: list[str] | None = None,
) -> dict[str, Any]:
    """Parse an ONNX model into a complete skjson document (dict).

    Args:
        onnx_model: A loaded ONNX ModelProto.
        feature_names: Optional feature names for the meta block.

    Returns:
        A dict conforming to the skjson schema.

    Raises:
        ValueError: If no supported ONNX op_type is found in the graph.
    """
    graph = onnx_model.graph

    # Try to identify the sklearn model type from ONNX operator nodes
    model_type = None
    task = None
    params = None
    meta_extras = {}

    for op_type, parser_fn in _ONNX_PARSERS.items():
        node = _find_node_by_op_type(graph, op_type)
        if node is not None:
            model_type, task, params, meta_extras = parser_fn(graph, node, onnx_model)
            break

    if model_type is None:
        op_types = sorted(set(n.op_type for n in graph.node))
        raise ValueError(
            f"No supported sklearn model type found in ONNX graph. "
            f"Found op_types: {op_types}. "
            f"Supported: {sorted(_ONNX_PARSERS.keys())}"
        )

    # Determine n_features from the ONNX model input
    n_features = None
    if graph.input:
        input_shape = graph.input[0].type.tensor_type.shape
        if input_shape and len(input_shape.dim) >= 2:
            dim_val = input_shape.dim[1].dim_value
            if dim_val > 0:
                n_features = int(dim_val)

    # Try to extract sklearn model type from ONNX metadata
    sklearn_model_type = _extract_sklearn_model_type(onnx_model)
    if sklearn_model_type:
        model_type = sklearn_model_type

    # Build meta
    meta = {
        "library": "skjson",
        "version": __version__,
        "sklearn_version": _extract_sklearn_version(onnx_model),
        "model_type": model_type,
        "task": task,
        "n_features": n_features,
        "feature_names": feature_names,
        "classes": meta_extras.get("classes"),
        "serialized_at": datetime.now(timezone.utc).isoformat(),
    }

    return {
        "meta": meta,
        "params": params,
    }


def _extract_sklearn_version(onnx_model) -> str | None:
    """Try to extract the sklearn version from ONNX model metadata."""
    for prop in onnx_model.metadata_props:
        if prop.key == "sklearn_version":
            return prop.value
    return None


def _extract_sklearn_model_type(onnx_model) -> str | None:
    """Try to extract the sklearn model class name from ONNX model metadata.

    skl2onnx stores the original class name in the doc_string or metadata.
    """
    # Check metadata properties
    for prop in onnx_model.metadata_props:
        if prop.key == "skl2onnx_model_type":
            return prop.value

    # Try to extract from the graph doc_string which skl2onnx sometimes sets
    doc = onnx_model.graph.doc_string or ""
    # Common pattern: doc_string contains the class name
    _sklearn_class_map = {
        "LinearRegression": "LinearRegression",
        "Ridge": "Ridge",
        "Lasso": "Lasso",
        "ElasticNet": "ElasticNet",
        "LogisticRegression": "LogisticRegression",
        "DecisionTreeClassifier": "DecisionTreeClassifier",
        "DecisionTreeRegressor": "DecisionTreeRegressor",
        "RandomForestClassifier": "RandomForestClassifier",
        "RandomForestRegressor": "RandomForestRegressor",
        "GradientBoostingClassifier": "GradientBoostingClassifier",
        "GradientBoostingRegressor": "GradientBoostingRegressor",
        "SVC": "SVC",
        "SVR": "SVR",
        "LinearSVC": "LinearSVC",
        "GaussianNB": "GaussianNB",
        "KNeighborsClassifier": "KNeighborsClassifier",
        "KNeighborsRegressor": "KNeighborsRegressor",
        "StandardScaler": "StandardScaler",
        "MinMaxScaler": "MinMaxScaler",
    }
    for class_name in _sklearn_class_map:
        if class_name in doc:
            return _sklearn_class_map[class_name]

    return None


# ──────────────────────────────────────────────────────────────────────
# Linear Model Parsers
# ──────────────────────────────────────────────────────────────────────

def _parse_linear_regressor(graph, node, onnx_model):
    """Parse ONNX LinearRegressor node → skjson linear model params."""
    coef_flat = _get_attr(node, "coefficients", [])
    intercept = _get_attr(node, "intercepts", [0.0])
    targets = _get_attr(node, "targets", 1)

    n_targets = targets if isinstance(targets, int) else 1

    if n_targets == 1:
        coef = coef_flat
        intercept_val = intercept[0] if isinstance(intercept, list) else float(intercept)
    else:
        # Multi-output: reshape coefficients
        n_features = len(coef_flat) // n_targets
        coef = [coef_flat[i * n_features:(i + 1) * n_features] for i in range(n_targets)]
        intercept_val = list(intercept)

    model_type = "LinearRegression"
    return model_type, "regression", {
        "coef": coef,
        "intercept": intercept_val,
    }, {}


def _parse_linear_classifier(graph, node, onnx_model):
    """Parse ONNX LinearClassifier node → skjson logistic regression params."""
    coef_flat = _get_attr(node, "coefficients", [])
    intercept = _get_attr(node, "intercepts", [0.0])
    class_labels_int = _get_attr(node, "classlabels_ints", None)
    class_labels_str = _get_attr(node, "classlabels_strings", None)

    classes = class_labels_int if class_labels_int is not None else class_labels_str
    if classes is None:
        classes = [0, 1]

    n_classes = len(classes)

    if n_classes == 2:
        # Binary classification: ONNX stores 2 rows [negated_coef, actual_coef].
        # sklearn stores 1 row (the second ONNX row).
        n_features = len(coef_flat) // 2
        # Use second row directly — it matches sklearn's coef_
        coef = [coef_flat[n_features:]]
        intercept_val = [intercept[1]] if len(intercept) >= 2 else intercept
    else:
        # Multiclass: reshape to (n_classes, n_features)
        n_features = len(coef_flat) // n_classes
        coef = [coef_flat[i * n_features:(i + 1) * n_features] for i in range(n_classes)]
        intercept_val = list(intercept)

    model_type = "LogisticRegression"
    return model_type, "classification", {
        "coef": coef,
        "intercept": intercept_val,
        "classes": classes,
    }, {"classes": classes}


# ──────────────────────────────────────────────────────────────────────
# Tree Model Parsers
# ──────────────────────────────────────────────────────────────────────

def _reconstruct_tree_nodes_from_onnx(node, is_classifier: bool, n_classes: int = 1,
                                      n_trees: int = 1):
    """Reconstruct skjson tree node dicts from ONNX TreeEnsemble attributes.

    ONNX stores trees in a flat representation with parallel arrays for
    node IDs, feature IDs, thresholds, modes, tree IDs, etc.

    For classifiers, ONNX stores normalized probabilities per class (sparse).
    We convert these to values that skjson's predictor can normalize correctly.

    For regressors in random forests, ONNX pre-averages leaf values (divides
    by n_trees). We multiply back by n_trees so skjson's predictor can
    re-average correctly.
    """
    nodes_treeids = _get_attr(node, "nodes_treeids", [])
    nodes_nodeids = _get_attr(node, "nodes_nodeids", [])
    nodes_featureids = _get_attr(node, "nodes_featureids", [])
    nodes_values = _get_attr(node, "nodes_values", [])
    nodes_modes = _get_attr(node, "nodes_modes", [])
    nodes_true_nodeids = _get_attr(node, "nodes_truenodeids", [])
    nodes_false_nodeids = _get_attr(node, "nodes_falsenodeids", [])

    # Leaf value arrays
    if is_classifier:
        target_ids = _get_attr(node, "class_ids", [])
        target_nodeids = _get_attr(node, "class_nodeids", [])
        target_treeids = _get_attr(node, "class_treeids", [])
        target_weights = _get_attr(node, "class_weights", [])
    else:
        target_ids = _get_attr(node, "target_ids", [])
        target_nodeids = _get_attr(node, "target_nodeids", [])
        target_treeids = _get_attr(node, "target_treeids", [])
        target_weights = _get_attr(node, "target_weights", [])

    # Group by tree ID
    tree_ids = sorted(set(nodes_treeids))
    trees = {}

    for tree_id in tree_ids:
        # Get indices for this tree
        tree_node_indices = [i for i, tid in enumerate(nodes_treeids) if tid == tree_id]

        # Build a mapping from ONNX node_id → index in the tree_node_indices
        node_id_to_idx = {}
        for idx in tree_node_indices:
            nid = nodes_nodeids[idx]
            node_id_to_idx[nid] = idx

        # Get leaf values for this tree
        leaf_values = {}
        for i, (tid, nid) in enumerate(zip(target_treeids, target_nodeids)):
            if tid == tree_id:
                if nid not in leaf_values:
                    leaf_values[nid] = {}
                target_id = target_ids[i]
                leaf_values[nid][target_id] = target_weights[i]

        # Build skjson node list
        # First, create a sequential ID mapping
        sorted_node_ids = sorted(node_id_to_idx.keys())
        sequential_id = {nid: seq_id for seq_id, nid in enumerate(sorted_node_ids)}

        nodes = []
        for seq_id, orig_nid in enumerate(sorted_node_ids):
            idx = node_id_to_idx[orig_nid]
            mode = nodes_modes[idx] if idx < len(nodes_modes) else "LEAF"

            if mode == "LEAF":
                # Leaf node
                if is_classifier:
                    # ONNX stores leaf weights (sparse by class_id).
                    # For ensembles, ONNX pre-averages weights by dividing
                    # by n_trees. We multiply back so skjson's predictor
                    # can re-average correctly.
                    #
                    # For binary classifiers, ONNX stores only class_id=0 entries
                    # where the weight represents P(class_1), not P(class_0).
                    # The ONNX runtime computes score[0]=-weight, score[1]=+weight,
                    # so weight=1.0 → predict class 1, weight=0.0 → predict class 0.
                    #
                    # For multiclass, weights are stored per-class directly.
                    value = [0.0] * n_classes
                    if orig_nid in leaf_values:
                        unique_class_ids = set(target_ids)
                        if n_classes == 2 and len(unique_class_ids) == 1 and 0 in unique_class_ids:
                            # Binary classifier: class_ids=[0,...] means weight = P(class_1)
                            # Undo ONNX pre-averaging by multiplying by n_trees
                            w = leaf_values[orig_nid].get(0, 0.0) * n_trees
                            value[0] = 1.0 - w  # P(class_0)
                            value[1] = w         # P(class_1)
                        else:
                            # Multiclass or explicit per-class weights
                            for class_id, weight in leaf_values[orig_nid].items():
                                if class_id < n_classes:
                                    value[class_id] = weight * n_trees
                            # Fill in missing classes for probability normalization
                            stored_sum = sum(value)
                            if stored_sum < n_trees:
                                n_missing = sum(1 for k in range(n_classes) if k not in leaf_values[orig_nid])
                                if n_missing > 0:
                                    fill_val = (n_trees - stored_sum) / n_missing
                                    for k in range(n_classes):
                                        if k not in leaf_values[orig_nid]:
                                            value[k] = fill_val
                else:
                    if orig_nid in leaf_values:
                        # Multiply by n_trees to undo ONNX pre-averaging
                        raw_val = list(leaf_values[orig_nid].values())[0]
                        value = [raw_val * n_trees]
                    else:
                        value = [0.0]

                nodes.append({
                    "id": seq_id,
                    "feature": -2,
                    "threshold": -2.0,
                    "left": -1,
                    "right": -1,
                    "value": value,
                })
            else:
                # Internal/branch node
                true_nid = nodes_true_nodeids[idx]
                false_nid = nodes_false_nodeids[idx]

                # In ONNX, BRANCH_LEQ: true branch is <=, false branch is >
                # In sklearn: left is <=, right is >
                left = sequential_id.get(true_nid, -1)
                right = sequential_id.get(false_nid, -1)

                nodes.append({
                    "id": seq_id,
                    "feature": nodes_featureids[idx],
                    "threshold": nodes_values[idx],
                    "left": left,
                    "right": right,
                    "value": [0.0] * (n_classes if is_classifier else 1),
                })

        trees[tree_id] = nodes

    return trees


def _parse_tree_ensemble_classifier(graph, node, onnx_model):
    """Parse ONNX TreeEnsembleClassifier → skjson tree params."""
    class_labels_int = _get_attr(node, "classlabels_int64s", None)
    if class_labels_int is None:
        class_labels_int = _get_attr(node, "classlabels_ints", None)
    class_labels_str = _get_attr(node, "classlabels_strings", None)
    classes = class_labels_int if class_labels_int is not None else class_labels_str
    if classes is None:
        classes = [0, 1]

    n_classes = len(classes)

    # Count trees to pass to reconstructor
    nodes_treeids = _get_attr(node, "nodes_treeids", [])
    n_total_trees = len(set(nodes_treeids))

    trees_dict = _reconstruct_tree_nodes_from_onnx(
        node, is_classifier=True, n_classes=n_classes, n_trees=n_total_trees
    )
    tree_ids = sorted(trees_dict.keys())

    if len(tree_ids) == 1:
        # Single tree: DecisionTreeClassifier
        model_type = "DecisionTreeClassifier"
        params = {
            "nodes": trees_dict[tree_ids[0]],
            "classes": classes,
        }
    else:
        # Multiple trees: RandomForestClassifier
        # Check if it might be GradientBoosting by looking at the post_transform
        post_transform = _get_attr(node, "post_transform", "NONE")

        if post_transform in ("LOGISTIC", "SOFTMAX"):
            # GradientBoosting uses LOGISTIC/SOFTMAX post_transform
            model_type = "GradientBoostingClassifier"
            base_values = _get_attr(node, "base_values", None)

            if n_classes == 2:
                n_tree_outputs = 1
                tree_stages = []
                for tid in tree_ids:
                    tree_stages.append([trees_dict[tid]])
                init_raw = [base_values[0]] if base_values else [0.0]
            else:
                n_tree_outputs = n_classes
                n_stages = len(tree_ids) // n_classes
                tree_stages = []
                for s in range(n_stages):
                    stage = []
                    for k in range(n_classes):
                        tid = tree_ids[s * n_classes + k]
                        stage.append(trees_dict[tid])
                    tree_stages.append(stage)
                init_raw = list(base_values) if base_values else [0.0] * n_classes

            params = {
                "trees": tree_stages,
                "learning_rate": 0.1,
                "init_raw_predictions": init_raw,
                "classes": classes,
                "n_tree_outputs": n_tree_outputs,
            }
        else:
            # RandomForest: NONE post_transform
            model_type = "RandomForestClassifier"
            params = {
                "trees": [trees_dict[tid] for tid in tree_ids],
                "classes": classes,
            }

    return model_type, "classification", params, {"classes": classes}


def _parse_tree_ensemble_regressor(graph, node, onnx_model):
    """Parse ONNX TreeEnsembleRegressor → skjson tree params."""
    # Count trees to handle ONNX pre-averaging
    nodes_treeids = _get_attr(node, "nodes_treeids", [])
    n_total_trees = len(set(nodes_treeids))

    trees_dict = _reconstruct_tree_nodes_from_onnx(
        node, is_classifier=False, n_classes=1, n_trees=n_total_trees
    )
    tree_ids = sorted(trees_dict.keys())

    if len(tree_ids) == 1:
        model_type = "DecisionTreeRegressor"
        params = {
            "nodes": trees_dict[tree_ids[0]],
        }
    else:
        # Check for GradientBoosting patterns
        base_values = _get_attr(node, "base_values", None)
        n_targets = _get_attr(node, "n_targets", 1)
        aggregate_function = _get_attr(node, "aggregate_function", "SUM")

        if base_values is not None and aggregate_function == "SUM":
            # GradientBoostingRegressor: uses SUM aggregation, not AVERAGE
            model_type = "GradientBoostingRegressor"
            # For GBR, ONNX doesn't pre-average, so undo our n_trees multiplication
            # by dividing leaf values back
            for tid in tree_ids:
                for node_dict in trees_dict[tid]:
                    if node_dict["left"] == -1:  # leaf
                        node_dict["value"] = [v / n_total_trees for v in node_dict["value"]]

            tree_stages = []
            for tid in tree_ids:
                tree_stages.append([trees_dict[tid]])

            params = {
                "trees": tree_stages,
                "learning_rate": 0.1,
                "init_raw_predictions": list(base_values),
            }
        else:
            # RandomForestRegressor: AVERAGE aggregation
            # Leaf values already multiplied by n_trees in _reconstruct_tree_nodes_from_onnx
            model_type = "RandomForestRegressor"
            params = {
                "trees": [trees_dict[tid] for tid in tree_ids],
            }

    return model_type, "regression", params, {}


# ──────────────────────────────────────────────────────────────────────
# SVM Parsers
# ──────────────────────────────────────────────────────────────────────

def _parse_svm_classifier(graph, node, onnx_model):
    """Parse ONNX SVMClassifier → skjson SVC/LinearSVC params."""
    coef_flat = _get_attr(node, "coefficients", [])
    intercept = _get_attr(node, "rho", [0.0])
    class_labels_int = _get_attr(node, "classlabels_ints", None)
    class_labels_str = _get_attr(node, "classlabels_strings", None)
    classes = class_labels_int if class_labels_int is not None else class_labels_str
    if classes is None:
        classes = [0, 1]

    kernel_type = _get_attr(node, "kernel_type", "LINEAR")
    n_classes = len(classes)

    # For linear SVM, coefficients represent the weight vector
    support_vectors = _get_attr(node, "support_vectors", None)

    if support_vectors is None or kernel_type == "LINEAR":
        # LinearSVC / linear SVC
        # Derive coef from the support vectors and dual coefficients
        # For linear kernel, ONNX LinearClassifier is used instead
        # SVMClassifier with linear kernel stores direct weights
        n_features_guess = len(coef_flat) // max(n_classes - 1, 1) if coef_flat else 0

        if n_classes == 2:
            coef = [coef_flat[:n_features_guess]] if n_features_guess > 0 else [coef_flat]
            intercept_val = [-intercept[0]] if intercept else [0.0]
        else:
            n_features_guess = len(coef_flat) // n_classes if n_classes > 0 else len(coef_flat)
            coef = [coef_flat[i * n_features_guess:(i + 1) * n_features_guess] for i in range(n_classes)]
            intercept_val = [-r for r in intercept]

        model_type = "LinearSVC"
        return model_type, "classification", {
            "coef": coef,
            "intercept": intercept_val,
            "classes": classes,
        }, {"classes": classes}

    raise ValueError(
        f"Only linear kernel SVMs are supported for ONNX conversion. "
        f"Got kernel_type={kernel_type!r}."
    )


def _parse_svm_regressor(graph, node, onnx_model):
    """Parse ONNX SVMRegressor → skjson SVR params."""
    coef_flat = _get_attr(node, "coefficients", [])
    intercept = _get_attr(node, "rho", [0.0])

    # For linear SVR, build coef and intercept
    model_type = "SVR"
    return model_type, "regression", {
        "coef": [coef_flat],
        "intercept": [-intercept[0]] if intercept else [0.0],
    }, {}


# ──────────────────────────────────────────────────────────────────────
# Registration
# ──────────────────────────────────────────────────────────────────────

_register_onnx_parser("LinearRegressor", _parse_linear_regressor)
_register_onnx_parser("LinearClassifier", _parse_linear_classifier)
_register_onnx_parser("TreeEnsembleClassifier", _parse_tree_ensemble_classifier)
_register_onnx_parser("TreeEnsembleRegressor", _parse_tree_ensemble_regressor)
_register_onnx_parser("SVMClassifier", _parse_svm_classifier)
_register_onnx_parser("SVMRegressor", _parse_svm_regressor)
