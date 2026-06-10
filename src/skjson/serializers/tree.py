"""Serializers for sklearn tree-based models.

Supports:
- DecisionTreeClassifier / DecisionTreeRegressor
- RandomForestClassifier / RandomForestRegressor
- GradientBoostingClassifier / GradientBoostingRegressor
"""

from __future__ import annotations

import numpy as np

from skjson.serialize import register_serializer
from skjson.deserialize import register_deserializer
from skjson.utils import to_native


# ──────────────────────────────────────────────────────────────────────
# Tree Helpers
# ──────────────────────────────────────────────────────────────────────

TREE_LEAF = -1  # sklearn's sentinel for leaf nodes


def _serialize_tree_nodes(tree_obj):
    """Flatten a sklearn tree_ Cython object into a list of node dicts.

    Each node dict has: id, feature, threshold, left, right, value.
    Leaf nodes have left == right == -1.
    """
    nodes = []
    has_missing_go_to_left = hasattr(tree_obj, "missing_go_to_left")
    for i in range(tree_obj.node_count):
        node = {
            "id": i,
            "feature": int(tree_obj.feature[i]),
            "threshold": float(tree_obj.threshold[i]),
            "left": int(tree_obj.children_left[i]),
            "right": int(tree_obj.children_right[i]),
            "value": tree_obj.value[i].flatten().tolist(),
        }
        if has_missing_go_to_left:
            node["missing_go_to_left"] = bool(tree_obj.missing_go_to_left[i])
        nodes.append(node)
    return nodes


def _traverse_tree(nodes, sample):
    """Traverse a serialized tree and return the leaf node's value array.

    Args:
        nodes: List of node dicts from _serialize_tree_nodes.
        sample: 1D array-like of feature values.

    Returns:
        The value array at the leaf node.
    """
    node = nodes[0]  # root
    while node["left"] != TREE_LEAF:
        val = sample[node["feature"]]
        # Handling missing values (NaNs)
        if np.isnan(val):
            if node.get("missing_go_to_left", False):
                node = nodes[node["left"]]
            else:
                node = nodes[node["right"]]
        elif val <= node["threshold"]:
            node = nodes[node["left"]]
        else:
            node = nodes[node["right"]]
    return node["value"]


# ──────────────────────────────────────────────────────────────────────
# Inference Wrappers
# ──────────────────────────────────────────────────────────────────────

class DecisionTreeClassifierPredictor:
    def __init__(self, nodes, classes):
        self.nodes = nodes
        self.classes = np.array(classes)

    def predict(self, X):
        proba = self.predict_proba(X)
        indices = np.argmax(proba, axis=1)
        return self.classes[indices]

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        probas = []
        for sample in X:
            value = np.array(_traverse_tree(self.nodes, sample))
            total = value.sum()
            probas.append(value / total if total > 0 else value)
        return np.array(probas)


class DecisionTreeRegressorPredictor:
    def __init__(self, nodes):
        self.nodes = nodes

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        preds = []
        for sample in X:
            value = _traverse_tree(self.nodes, sample)
            preds.append(value[0])
        return np.array(preds)


class RandomForestClassifierPredictor:
    def __init__(self, trees, classes):
        self.trees = trees  # list of node-lists
        self.classes = np.array(classes)

    def predict(self, X):
        proba = self.predict_proba(X)
        indices = np.argmax(proba, axis=1)
        return self.classes[indices]

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        n_samples = X.shape[0]
        n_classes = len(self.classes)

        # Average probabilities across all trees
        avg_proba = np.zeros((n_samples, n_classes))
        for tree_nodes in self.trees:
            for i, sample in enumerate(X):
                value = np.array(_traverse_tree(tree_nodes, sample))
                total = value.sum()
                avg_proba[i] += (value / total if total > 0 else value)
        avg_proba /= len(self.trees)
        return avg_proba


class RandomForestRegressorPredictor:
    def __init__(self, trees):
        self.trees = trees

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        n_samples = X.shape[0]

        avg_pred = np.zeros(n_samples)
        for tree_nodes in self.trees:
            for i, sample in enumerate(X):
                value = _traverse_tree(tree_nodes, sample)
                avg_pred[i] += value[0]
        avg_pred /= len(self.trees)
        return avg_pred


class GradientBoostingClassifierPredictor:
    def __init__(self, trees, learning_rate, init_raw, classes, n_tree_outputs):
        self.trees = trees  # list of stages, each stage is a list of tree-node-lists
        self.learning_rate = learning_rate
        self.init_raw = np.array(init_raw)
        self.classes = np.array(classes)
        self.n_tree_outputs = n_tree_outputs

    def predict(self, X):
        proba = self.predict_proba(X)
        indices = np.argmax(proba, axis=1)
        return self.classes[indices]

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        n_samples = X.shape[0]

        # Start with initial raw predictions
        raw = np.tile(self.init_raw, (n_samples, 1))

        # Add tree contributions for each stage
        for stage_trees in self.trees:
            for k, tree_nodes in enumerate(stage_trees):
                for i, sample in enumerate(X):
                    leaf_value = _traverse_tree(tree_nodes, sample)
                    raw[i, k] += self.learning_rate * leaf_value[0]

        if self.n_tree_outputs == 1:
            # Binary classification: sigmoid
            p1 = 1.0 / (1.0 + np.exp(-raw.ravel()))
            return np.column_stack([1.0 - p1, p1])
        else:
            # Multiclass: softmax
            raw_shifted = raw - np.max(raw, axis=1, keepdims=True)
            exp_raw = np.exp(raw_shifted)
            return exp_raw / exp_raw.sum(axis=1, keepdims=True)


class GradientBoostingRegressorPredictor:
    def __init__(self, trees, learning_rate, init_raw):
        self.trees = trees
        self.learning_rate = learning_rate
        self.init_raw = np.array(init_raw)

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        n_samples = X.shape[0]

        raw = np.tile(self.init_raw, (n_samples, 1))
        for stage_trees in self.trees:
            for k, tree_nodes in enumerate(stage_trees):
                for i, sample in enumerate(X):
                    leaf_value = _traverse_tree(tree_nodes, sample)
                    raw[i, k] += self.learning_rate * leaf_value[0]

        return raw.ravel()


# ──────────────────────────────────────────────────────────────────────
# Serializers
# ──────────────────────────────────────────────────────────────────────

def _serialize_dtc(model):
    return {
        "nodes": _serialize_tree_nodes(model.tree_),
        "classes": to_native(model.classes_),
    }


def _serialize_dtr(model):
    return {
        "nodes": _serialize_tree_nodes(model.tree_),
    }


def _serialize_rfc(model):
    return {
        "trees": [_serialize_tree_nodes(est.tree_) for est in model.estimators_],
        "classes": to_native(model.classes_),
    }


def _serialize_rfr(model):
    return {
        "trees": [_serialize_tree_nodes(est.tree_) for est in model.estimators_],
    }


def _serialize_gbc(model):
    n_stages = model.n_estimators_
    n_tree_outputs = model.estimators_.shape[1]

    trees = []
    for i in range(n_stages):
        stage = []
        for k in range(n_tree_outputs):
            stage.append(_serialize_tree_nodes(model.estimators_[i, k].tree_))
        trees.append(stage)

    # Get initial raw predictions (baseline before boosting)
    X_probe = np.zeros((1, model.n_features_in_))
    init_raw = model._raw_predict_init(X_probe).flatten()

    return {
        "trees": trees,
        "learning_rate": float(model.learning_rate),
        "init_raw_predictions": to_native(init_raw),
        "classes": to_native(model.classes_),
        "n_tree_outputs": n_tree_outputs,
    }


def _serialize_gbr(model):
    n_stages = model.n_estimators_
    n_tree_outputs = model.estimators_.shape[1]

    trees = []
    for i in range(n_stages):
        stage = []
        for k in range(n_tree_outputs):
            stage.append(_serialize_tree_nodes(model.estimators_[i, k].tree_))
        trees.append(stage)

    X_probe = np.zeros((1, model.n_features_in_))
    init_raw = model._raw_predict_init(X_probe).flatten()

    return {
        "trees": trees,
        "learning_rate": float(model.learning_rate),
        "init_raw_predictions": to_native(init_raw),
    }


# ──────────────────────────────────────────────────────────────────────
# Deserializers
# ──────────────────────────────────────────────────────────────────────

def _deserialize_dtc(data):
    p = data["params"]
    return DecisionTreeClassifierPredictor(nodes=p["nodes"], classes=p["classes"])


def _deserialize_dtr(data):
    return DecisionTreeRegressorPredictor(nodes=data["params"]["nodes"])


def _deserialize_rfc(data):
    p = data["params"]
    return RandomForestClassifierPredictor(trees=p["trees"], classes=p["classes"])


def _deserialize_rfr(data):
    return RandomForestRegressorPredictor(trees=data["params"]["trees"])


def _deserialize_gbc(data):
    p = data["params"]
    return GradientBoostingClassifierPredictor(
        trees=p["trees"],
        learning_rate=p["learning_rate"],
        init_raw=p["init_raw_predictions"],
        classes=p["classes"],
        n_tree_outputs=p["n_tree_outputs"],
    )


def _deserialize_gbr(data):
    p = data["params"]
    return GradientBoostingRegressorPredictor(
        trees=p["trees"],
        learning_rate=p["learning_rate"],
        init_raw=p["init_raw_predictions"],
    )


# ──────────────────────────────────────────────────────────────────────
# Registration
# ──────────────────────────────────────────────────────────────────────

register_serializer("DecisionTreeClassifier", _serialize_dtc)
register_deserializer("DecisionTreeClassifier", _deserialize_dtc)

register_serializer("DecisionTreeRegressor", _serialize_dtr)
register_deserializer("DecisionTreeRegressor", _deserialize_dtr)

register_serializer("RandomForestClassifier", _serialize_rfc)
register_deserializer("RandomForestClassifier", _deserialize_rfc)

register_serializer("RandomForestRegressor", _serialize_rfr)
register_deserializer("RandomForestRegressor", _deserialize_rfr)

register_serializer("GradientBoostingClassifier", _serialize_gbc)
register_deserializer("GradientBoostingClassifier", _deserialize_gbc)

register_serializer("GradientBoostingRegressor", _serialize_gbr)
register_deserializer("GradientBoostingRegressor", _deserialize_gbr)
