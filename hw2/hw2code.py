import numpy as np
from collections import Counter


def find_best_split(feature_vector, target_vector):
    """Return valid thresholds, Gini values, and the best split."""
    x, y = np.asarray(feature_vector, dtype=float), np.asarray(target_vector)
    if len(x) != len(y):
        raise ValueError("feature_vector and target_vector must have equal length")
    order = np.argsort(x, kind="mergesort")
    xs, ys = x[order], y[order]
    boundaries = np.flatnonzero(xs[:-1] != xs[1:])
    thresholds = (xs[boundaries] + xs[boundaries + 1]) / 2
    if not len(boundaries):
        return np.array([]), np.array([]), None, None
    n = len(y)
    left_n = boundaries + 1
    right_n = n - left_n
    positive = np.unique(y)[-1]
    left_pos = np.cumsum(ys == positive)[boundaries]
    total_pos = np.sum(ys == positive)
    right_pos = total_pos - left_pos
    left_h = 1 - (left_pos / left_n) ** 2 - ((left_n - left_pos) / left_n) ** 2
    right_h = 1 - (right_pos / right_n) ** 2 - ((right_n - right_pos) / right_n) ** 2
    ginis = -(left_n / n * left_h + right_n / n * right_h)
    best = int(np.argmax(ginis))
    return thresholds, ginis, thresholds[best], ginis[best]


class DecisionTree:
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        if any(t not in ("real", "categorical") for t in feature_types):
            raise ValueError("There is unknown feature type")
        self._feature_types = list(feature_types)
        self._max_depth = max_depth
        self._min_samples_split = 2 if min_samples_split is None else min_samples_split
        self._min_samples_leaf = 1 if min_samples_leaf is None else min_samples_leaf
        self._tree = {}

    @staticmethod
    def _majority(y):
        return Counter(y.tolist()).most_common(1)[0][0]

    def _fit_node(self, X, y, node, depth=0):
        node["class"] = self._majority(y)
        if len(np.unique(y)) == 1 or len(y) < self._min_samples_split or (self._max_depth is not None and depth >= self._max_depth):
            node["type"] = "terminal"
            return
        best = None
        for feature, kind in enumerate(self._feature_types):
            raw = X[:, feature]
            categories = None
            if kind == "real":
                vector = raw.astype(float)
            else:
                cats = np.unique(raw)
                rates = {cat: np.mean(y[raw == cat] == 1) for cat in cats}
                ordered = sorted(cats, key=lambda cat: (rates[cat], str(cat)))
                mapping = {cat: i for i, cat in enumerate(ordered)}
                vector = np.array([mapping[v] for v in raw], dtype=float)
            _, _, threshold, gini = find_best_split(vector, y)
            if threshold is None:
                continue
            split = vector < threshold
            if split.sum() < self._min_samples_leaf or (~split).sum() < self._min_samples_leaf:
                continue
            if kind == "categorical":
                categories = [cat for cat in ordered if mapping[cat] < threshold]
            if best is None or gini > best[0]:
                best = (gini, feature, threshold, split, categories)
        if best is None:
            node["type"] = "terminal"
            return
        _, feature, threshold, split, categories = best
        node.update(type="nonterminal", feature_split=feature)
        if self._feature_types[feature] == "real":
            node["threshold"] = threshold
        else:
            node["categories_split"] = categories
        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(X[split], y[split], node["left_child"], depth + 1)
        self._fit_node(X[~split], y[~split], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        if node["type"] == "terminal":
            return node["class"]
        feature = node["feature_split"]
        if self._feature_types[feature] == "real":
            left = float(x[feature]) < node["threshold"]
        else:
            left = x[feature] in node["categories_split"]
        return self._predict_node(x, node["left_child"] if left else node["right_child"])

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        if X.ndim != 2 or X.shape[1] != len(self._feature_types):
            raise ValueError("X columns must match feature_types")
        self._tree = {}
        self._fit_node(X, y, self._tree)
        return self

    def predict(self, X):
        return np.asarray([self._predict_node(x, self._tree) for x in np.asarray(X)])
