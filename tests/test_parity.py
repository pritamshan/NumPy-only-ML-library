"""Parity tests comparing bareml estimators with scikit-learn references."""

import numpy as np
import pytest
from sklearn.cluster import KMeans as SklearnKMeans
from sklearn.linear_model import LinearRegression as SklearnLinearRegression
from sklearn.linear_model import LogisticRegression as SklearnLogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import log_loss as sklearn_log_loss
from sklearn.metrics import mean_squared_error, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier

from bareml.kmeans import KMeans
from bareml.knn import KNNClassifier
from bareml.linear import LinearRegression
from bareml.logistic import LogisticRegression
from bareml.metrics import accuracy, log_loss, mse, roc_auc


@pytest.fixture(scope="module")
def linear_data() -> tuple[np.ndarray, np.ndarray]:
    """Return Gaussian regression data with known coefficients and noise."""
    rng = np.random.default_rng(42)
    features = rng.normal(size=(200, 5))
    weights = np.array([1.5, -2.0, 0.25, 3.0, -0.75])
    targets = features @ weights + 0.8 + rng.normal(0.0, 0.05, 200)
    return features, targets


@pytest.fixture(scope="module")
def logistic_data() -> tuple[np.ndarray, np.ndarray]:
    """Return a shuffled, linearly separable two-blob dataset."""
    rng = np.random.default_rng(42)
    negative = rng.normal((-2.0, -2.0), 0.7, size=(200, 2))
    positive = rng.normal((2.0, 2.0), 0.7, size=(200, 2))
    features = np.vstack((negative, positive))
    targets = np.r_[np.zeros(200, dtype=int), np.ones(200, dtype=int)]
    order = rng.permutation(len(targets))
    return features[order], targets[order]


@pytest.fixture(scope="module")
def multiclass_data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return separated three-class training and query blobs."""
    rng = np.random.default_rng(42)
    centres = np.array([[-4.0, -3.0], [0.0, 4.5], [4.5, -2.0]])
    training = np.vstack(
        [rng.normal(centre, 0.65, size=(80, 2)) for centre in centres]
    )
    targets = np.repeat(np.arange(3), 80)
    queries = np.vstack(
        [rng.normal(centre, 0.65, size=(20, 2)) for centre in centres]
    )
    return training, targets, queries


@pytest.fixture(scope="module")
def clustering_data() -> np.ndarray:
    """Return four compact blobs for seeded KMeans comparison."""
    rng = np.random.default_rng(42)
    centres = np.array([[-5.0, -4.0], [-3.0, 4.0], [3.0, 4.5], [5.0, -3.0]])
    return np.vstack(
        [rng.normal(centre, 0.6, size=(75, 2)) for centre in centres]
    )


@pytest.fixture(scope="module")
def metric_data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return random labels and deliberately tied probability scores."""
    rng = np.random.default_rng(42)
    truth = rng.integers(0, 2, size=200)
    scores = np.round(rng.random(200), decimals=1)
    predictions = (scores >= 0.5).astype(int)
    return truth, scores, predictions


def test_closed_form_linear_matches_sklearn(
    linear_data: tuple[np.ndarray, np.ndarray],
) -> None:
    """Match sklearn's ordinary least-squares coefficients."""
    features, targets = linear_data
    model = LinearRegression(solver="closed_form").fit(features, targets)
    reference = SklearnLinearRegression().fit(features, targets)
    assert np.allclose(model.coef_, reference.coef_, atol=1e-6)
    assert model.intercept_ == pytest.approx(reference.intercept_, abs=1e-6)


def test_gradient_descent_linear_r2_matches_sklearn(
    linear_data: tuple[np.ndarray, np.ndarray],
) -> None:
    """Reach sklearn's coefficient of determination within 0.01."""
    features, targets = linear_data
    model = LinearRegression(solver="gd").fit(features, targets)
    reference = SklearnLinearRegression().fit(features, targets)
    residual = np.sum((targets - model.predict(features)) ** 2)
    total = np.sum((targets - targets.mean()) ** 2)
    bareml_r2 = 1.0 - residual / total
    assert bareml_r2 == pytest.approx(reference.score(features, targets), abs=0.01)


def test_logistic_predictions_and_auc_match_sklearn(
    logistic_data: tuple[np.ndarray, np.ndarray],
) -> None:
    """Match unpenalised sklearn logistic decisions and ranking quality."""
    features, targets = logistic_data
    model = LogisticRegression(lr=0.1, n_iters=5_000).fit(features, targets)
    reference = SklearnLogisticRegression(
        penalty=None,
        max_iter=5_000,
    ).fit(features, targets)
    agreement = np.mean(model.predict(features) == reference.predict(features))
    bareml_probability = model.predict_proba(features)[:, 1]
    reference_probability = reference.predict_proba(features)[:, 1]
    assert agreement >= 0.98
    assert roc_auc(targets, bareml_probability) == pytest.approx(
        roc_auc(targets, reference_probability),
        abs=0.02,
    )


def test_knn_predictions_match_sklearn_exactly(
    multiclass_data: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    """Match Euclidean five-neighbour predictions on separated blobs."""
    features, targets, queries = multiclass_data
    model = KNNClassifier(n_neighbors=5).fit(features, targets)
    reference = KNeighborsClassifier(n_neighbors=5, metric="euclidean").fit(
        features,
        targets,
    )
    # Distinct centres make distance/vote ties unlikely; tie policies can differ.
    assert np.array_equal(model.predict(queries), reference.predict(queries))


def test_kmeans_inertia_matches_sklearn(clustering_data: np.ndarray) -> None:
    """Reach within five per cent of sklearn's best seeded inertia."""
    model = KMeans(n_clusters=4, n_init=10, seed=42).fit(clustering_data)
    reference = SklearnKMeans(
        n_clusters=4,
        n_init=10,
        random_state=42,
    ).fit(clustering_data)
    relative_error = abs(model.inertia_ - reference.inertia_) / reference.inertia_
    assert relative_error <= 0.05


def test_metrics_match_sklearn(
    metric_data: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    """Match sklearn metrics, including average ranks for tied scores."""
    truth, scores, predictions = metric_data
    eps = np.finfo(np.float64).eps
    clipped = np.clip(scores, eps, 1.0 - eps)
    assert accuracy(truth, predictions) == pytest.approx(
        accuracy_score(truth, predictions),
        abs=1e-12,
    )
    assert mse(truth, scores) == pytest.approx(
        mean_squared_error(truth, scores),
        abs=1e-12,
    )
    assert log_loss(truth, scores, eps=eps) == pytest.approx(
        sklearn_log_loss(truth, clipped),
        abs=1e-9,
    )
    assert roc_auc(truth, scores) == pytest.approx(
        roc_auc_score(truth, scores),
        abs=1e-12,
    )
