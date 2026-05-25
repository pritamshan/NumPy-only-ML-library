"""K-means clustering with k-means++ seeding and Lloyd updates."""

from __future__ import annotations

from typing import Self

import numpy as np


def _squared_distances(features: np.ndarray, centres: np.ndarray) -> np.ndarray:
    """Compute ||a-b||²=||a||²+||b||²-2a·b for every row-centre pair."""
    distances = (
        np.sum(features**2, axis=1, keepdims=True)
        + np.sum(centres**2, axis=1)
        - 2.0 * features @ centres.T
    )
    return np.maximum(distances, 0.0)


def _initialise_centres(
    features: np.ndarray,
    n_clusters: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Choose one random centre, then sample proportional to nearest distance²."""
    first = int(rng.integers(features.shape[0]))
    centres = [features[first].copy()]
    for _ in range(1, n_clusters):
        nearest = np.min(_squared_distances(features, np.asarray(centres)), axis=1)
        total = float(nearest.sum())
        if total == 0.0:
            index = int(rng.integers(features.shape[0]))
        else:
            index = int(rng.choice(features.shape[0], p=nearest / total))
        centres.append(features[index].copy())
    return np.asarray(centres)


def _updated_centres(
    features: np.ndarray,
    labels: np.ndarray,
    centres: np.ndarray,
) -> np.ndarray:
    """Return cluster means, retaining an old centre for an empty cluster."""
    sums = np.zeros_like(centres)
    np.add.at(sums, labels, features)
    counts = np.bincount(labels, minlength=centres.shape[0])
    updated = centres.copy()
    non_empty = counts > 0
    updated[non_empty] = sums[non_empty] / counts[non_empty, None]
    return updated


def _run_lloyd(
    features: np.ndarray,
    centres: np.ndarray,
    max_iter: int,
    tol: float,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Alternate assignment and centroid minimisation until shift is small."""
    history: list[float] = []
    for _ in range(max_iter):
        labels = np.argmin(_squared_distances(features, centres), axis=1)
        updated = _updated_centres(features, labels, centres)
        shift = float(np.linalg.norm(updated - centres))
        centres = updated
        distances = _squared_distances(features, centres)
        labels = np.argmin(distances, axis=1)
        history.append(float(distances[np.arange(len(features)), labels].sum()))
        if shift < tol:
            break
    return centres, labels, history


class KMeans:
    """Partition samples by repeatedly reducing within-cluster inertia."""

    def __init__(
        self,
        n_clusters: int = 8,
        max_iter: int = 300,
        tol: float = 1e-4,
        seed: int = 0,
        n_init: int = 10,
    ) -> None:
        """Configure cluster count, convergence threshold and seeded restarts."""
        if n_clusters < 1 or max_iter < 1 or n_init < 1 or tol < 0.0:
            raise ValueError("counts must be positive and tol cannot be negative")
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.seed = seed
        self.n_init = n_init

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> Self:
        """Run k-means++ and Lloyd's algorithm, retaining the best restart."""
        del y
        features = np.asarray(X, dtype=np.float64)
        if features.ndim != 2 or features.shape[0] < self.n_clusters:
            raise ValueError("X must be 2D with at least n_clusters rows")
        rng = np.random.default_rng(self.seed)
        best: tuple[np.ndarray, np.ndarray, list[float]] | None = None
        for _ in range(self.n_init):
            initial = _initialise_centres(features, self.n_clusters, rng)
            candidate = _run_lloyd(features, initial, self.max_iter, self.tol)
            if best is None or candidate[2][-1] < best[2][-1]:
                best = candidate
        if best is None:
            raise RuntimeError("k-means failed to produce a candidate")
        self.cluster_centers_, self.labels_, self.inertia_history_ = best
        self.inertia_ = self.inertia_history_[-1]
        self.n_iter_ = len(self.inertia_history_)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Assign each sample to its nearest fitted cluster centre."""
        if not hasattr(self, "cluster_centers_"):
            raise RuntimeError("fit must be called before predict")
        features = np.asarray(X, dtype=np.float64)
        if features.ndim != 2 or features.shape[1] != self.cluster_centers_.shape[1]:
            raise ValueError("X has an incompatible shape")
        return np.argmin(_squared_distances(features, self.cluster_centers_), axis=1)
