"""
probe.py - compact ensemble probe for hallucination detection.

The model is deliberately different from public CatBoost forks:
  * no copied feature-selection lists,
  * no CatBoost dependency,
  * train-fold supervised projection directions are combined with all
    engineered statistics from aggregation.py,
  * predictions are averaged from three small sklearn models.
"""

from __future__ import annotations

import os

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

from aggregation import HIDDEN_DIM, REPRESENTATION_LAYERS, engineered_feature_names

_N_LAYERS = len(REPRESENTATION_LAYERS)
_N_EMBED = _N_LAYERS * HIDDEN_DIM
_ENGINEERED_NAMES = engineered_feature_names()


class HallucinationProbe:
    """Binary classifier over hidden-state features.

    The first feature block contains selected last-token embeddings.  During
    ``fit`` the probe learns class-separating directions from the training fold
    only, then converts embeddings into compact tabular projection features.
    """

    def __init__(self) -> None:
        self._directions: np.ndarray | None = None
        self._centroids: np.ndarray | None = None
        self._threshold: float = 0.5
        self._linear = None
        self._trees = None
        self._hist = None

    def _compute_reference_geometry(self, X_emb: np.ndarray, y: np.ndarray) -> None:
        embs = X_emb.reshape(len(X_emb), _N_LAYERS, HIDDEN_DIM).astype(np.float32)
        directions = np.zeros((_N_LAYERS, HIDDEN_DIM), dtype=np.float32)
        centroids = np.zeros((2, _N_LAYERS, HIDDEN_DIM), dtype=np.float32)

        for i in range(_N_LAYERS):
            layer = embs[:, i, :]
            c0 = layer[y == 0].mean(axis=0)
            c1 = layer[y == 1].mean(axis=0)
            scale = layer.std(axis=0) + 1e-4
            direction = (c1 - c0) / scale
            norm = np.linalg.norm(direction)
            if norm > 1e-8:
                direction = direction / norm
            directions[i] = direction
            centroids[0, i] = c0 / (np.linalg.norm(c0) + 1e-8)
            centroids[1, i] = c1 / (np.linalg.norm(c1) + 1e-8)

        self._directions = directions
        self._centroids = centroids

    def _tabularize(self, X: np.ndarray) -> np.ndarray:
        if self._directions is None or self._centroids is None:
            raise RuntimeError("Call fit() before predict().")

        n = len(X)
        embs = X[:, :_N_EMBED].reshape(n, _N_LAYERS, HIDDEN_DIM).astype(np.float32)
        engineered = X[:, _N_EMBED:].astype(np.float32)

        projections = (embs * self._directions[None, :, :]).sum(axis=-1)
        norms = np.linalg.norm(embs, axis=-1)
        adjacent_projection_delta = np.diff(projections, axis=1)
        adjacent_norm_delta = np.diff(norms, axis=1)

        normalized = embs / (np.linalg.norm(embs, axis=-1, keepdims=True) + 1e-8)
        cos_truth = (normalized * self._centroids[0][None, :, :]).sum(axis=-1)
        cos_hallu = (normalized * self._centroids[1][None, :, :]).sum(axis=-1)
        centroid_margin = cos_hallu - cos_truth

        layer_summary = np.column_stack(
            [
                projections.mean(axis=1),
                projections.std(axis=1),
                projections.max(axis=1),
                projections.min(axis=1),
                norms.mean(axis=1),
                norms.std(axis=1),
                centroid_margin.mean(axis=1),
                centroid_margin.max(axis=1),
                adjacent_projection_delta.mean(axis=1),
                adjacent_norm_delta.mean(axis=1),
            ]
        )

        return np.nan_to_num(
            np.column_stack(
                [
                    projections,
                    norms,
                    adjacent_projection_delta,
                    adjacent_norm_delta,
                    centroid_margin,
                    layer_summary,
                    engineered,
                ]
            ),
            nan=0.0,
            posinf=1e6,
            neginf=-1e6,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "HallucinationProbe":
        y = y.astype(int)
        self._compute_reference_geometry(X[:, :_N_EMBED], y)
        X_tab = self._tabularize(X)

        self._linear = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(
                C=0.45,
                class_weight="balanced",
                max_iter=3000,
                solver="lbfgs",
                random_state=17,
            ),
        )
        self._trees = make_pipeline(
            SimpleImputer(strategy="median"),
            ExtraTreesClassifier(
                n_estimators=520,
                max_depth=5,
                min_samples_leaf=7,
                max_features=0.55,
                class_weight="balanced_subsample",
                bootstrap=True,
                random_state=29,
                n_jobs=1,
            ),
        )
        self._hist = make_pipeline(
            SimpleImputer(strategy="median"),
            RobustScaler(),
            HistGradientBoostingClassifier(
                max_iter=170,
                learning_rate=0.035,
                max_leaf_nodes=9,
                min_samples_leaf=18,
                l2_regularization=0.35,
                random_state=41,
            ),
        )

        self._linear.fit(X_tab, y)
        self._trees.fit(X_tab, y)
        self._hist.fit(X_tab, y)
        return self

    def _positive_probability(self, X: np.ndarray) -> np.ndarray:
        X_tab = self._tabularize(X)
        p_linear = self._linear.predict_proba(X_tab)[:, 1]
        p_trees = self._trees.predict_proba(X_tab)[:, 1]
        p_hist = self._hist.predict_proba(X_tab)[:, 1]
        return 0.30 * p_linear + 0.45 * p_trees + 0.25 * p_hist

    def fit_hyperparameters(
        self, X_val: np.ndarray, y_val: np.ndarray
    ) -> "HallucinationProbe":
        probs = self._positive_probability(X_val)
        candidates = np.unique(np.concatenate([probs, np.linspace(0.25, 0.75, 101)]))

        best_threshold = 0.5
        best_key = (-1.0, -1.0)
        for threshold in candidates:
            pred = (probs >= threshold).astype(int)
            key = (
                accuracy_score(y_val, pred),
                f1_score(y_val, pred, zero_division=0),
            )
            if key > best_key:
                best_key = key
                best_threshold = float(threshold)

        self._threshold = best_threshold
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self._positive_probability(X) >= self._threshold).astype(int)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        probs = self._positive_probability(X)
        return np.stack([1.0 - probs, probs], axis=1)
