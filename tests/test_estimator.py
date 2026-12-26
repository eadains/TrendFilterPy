from collections.abc import Callable

import numpy as np
import pytest
from sklearn.base import BaseEstimator
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.estimator_checks import parametrize_with_checks

from trendfilterpy import TrendFilterRegressor


def make_gamma_data(n: int = 400, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate gamma outcomes from an additive model with two informative features.

    Feature 0 gets a piecewise linear effect, feature 1 a smooth one, and feature 2 is noise.

    Parameters
    ----------
    n : int
        Number of samples
    seed : int
        Seed for the random generator

    Returns
    -------
    X : np.ndarray
        Input data of shape (n, 3)
    y : np.ndarray
        Sampled outcome values
    mu : np.ndarray
        Noiseless mean response
    """
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2, 2, size=(n, 3))
    f1 = np.abs(X[:, 0])  # piecewise linear with a knot at zero
    f2 = 0.5 * np.sin(2 * X[:, 1])
    mu = np.exp(0.5 + f1 + f2)
    shape = 20.0
    y = rng.gamma(shape=shape, scale=mu / shape)
    return X, y, mu


@parametrize_with_checks([TrendFilterRegressor(max_iter=20)])
def test_sklearn_compatible_estimator(estimator: BaseEstimator, check: Callable) -> None:
    """Run scikit-learn's estimator compliance suite."""
    check(estimator)


def test_recovers_additive_components() -> None:
    """The fit tracks the true mean response and the component shapes that generated it."""
    X, y, mu = make_gamma_data()
    model = TrendFilterRegressor(k=1, lam=0.01).fit(X, y)

    preds = model.predict(X)
    assert preds.shape == y.shape
    assert np.all(preds > 0)
    # Explained variance against the noiseless signal, which is what the model can actually recover
    assert 1 - np.var(preds - mu) / np.var(mu) > 0.8

    components = model.predict_components(X)
    assert components.shape == X.shape
    # gsam centers each component, so compare shapes against the centered truth
    f1 = np.abs(X[:, 0])
    assert np.corrcoef(components[:, 0], f1 - f1.mean())[0, 1] > 0.9
    f2 = 0.5 * np.sin(2 * X[:, 1])
    assert np.corrcoef(components[:, 1], f2 - f2.mean())[0, 1] > 0.9
    # The noise feature should carry far less signal than the informative ones
    norms = np.linalg.norm(components, axis=0)
    assert norms[2] < 0.5 * norms[:2].min()


def test_predict_linear_matches_components() -> None:
    """The linear predictor is the intercept plus the components, and predict exponentiates it."""
    X, y, _ = make_gamma_data(n=200, seed=1)
    model = TrendFilterRegressor(k=1, lam=0.05).fit(X, y)

    eta = model.predict_linear(X)
    np.testing.assert_allclose(eta, model.intercept_ + model.predict_components(X).sum(axis=1))
    np.testing.assert_allclose(model.predict(X), np.exp(eta))


def test_predict_reproduces_training_fit() -> None:
    """Evaluating the basis at the training points returns the values the solver fit."""
    X, y, _ = make_gamma_data(n=200, seed=2)
    model = TrendFilterRegressor(k=1, lam=0.05).fit(X, y)

    for j, component in enumerate(model.components_):
        np.testing.assert_allclose(component.predict(X[:, j]), component.fitted_vals, atol=1e-8)


@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_supported_orders_fit(k: int) -> None:
    """Every supported trend filter order produces a finite fit."""
    X, y, _ = make_gamma_data(n=200, seed=3)
    model = TrendFilterRegressor(k=k, lam=0.05).fit(X, y)
    assert np.all(np.isfinite(model.predict(X)))


def test_large_lam_zeros_all_components() -> None:
    """The group penalty drives entire components to zero, leaving an intercept only model."""
    X, y, _ = make_gamma_data(n=200, seed=4)
    model = TrendFilterRegressor(k=1, lam=10.0).fit(X, y)

    components = model.predict_components(X)
    np.testing.assert_allclose(components, 0.0, atol=1e-10)
    np.testing.assert_allclose(model.predict(X), np.exp(model.intercept_))


def test_predicts_outside_training_range() -> None:
    """The falling factorial basis extrapolates to points beyond the training data."""
    X, y, _ = make_gamma_data(n=200, seed=5)
    model = TrendFilterRegressor(k=1, lam=0.05).fit(X, y)

    X_new = np.full((5, X.shape[1]), 10.0)
    X_new[:, 0] = -10.0
    preds = model.predict(X_new)
    assert preds.shape == (5,)
    assert np.all(np.isfinite(preds))


def test_works_in_pipeline_and_search() -> None:
    """The estimator clones and reports parameters correctly inside sklearn meta estimators."""
    X, y, _ = make_gamma_data(n=200, seed=6)
    pipeline = make_pipeline(StandardScaler(), TrendFilterRegressor(k=1, max_iter=25))

    search = GridSearchCV(pipeline, {"trendfilterregressor__lam": [0.01, 1.0]}, cv=3)
    search.fit(X, y)
    assert search.best_params_["trendfilterregressor__lam"] in (0.01, 1.0)
    assert np.all(np.isfinite(search.predict(X)))


def test_rejects_non_positive_y() -> None:
    """The gamma likelihood is undefined for non positive outcomes."""
    X, y, _ = make_gamma_data(n=100, seed=7)
    y[3] = 0.0
    with pytest.raises(ValueError, match="requires strictly positive y"):
        TrendFilterRegressor().fit(X, y)


def test_rejects_feature_with_too_few_unique_values() -> None:
    """A column needs at least k + 2 distinct values for the difference matrices to exist."""
    X, y, _ = make_gamma_data(n=100, seed=8)
    X[:, 1] = np.where(X[:, 1] > 0, 1.0, 0.0)
    with pytest.raises(ValueError, match="Feature 1 has 2 distinct values"):
        TrendFilterRegressor(k=1).fit(X, y)


def test_rejects_invalid_params() -> None:
    """Parameter constraints are enforced at fit time."""
    X, y, _ = make_gamma_data(n=100, seed=9)
    with pytest.raises(ValueError, match="lam"):
        TrendFilterRegressor(lam=0.0).fit(X, y)
    with pytest.raises(ValueError, match="loss"):
        TrendFilterRegressor(loss="poisson").fit(X, y)  # type: ignore


def test_tags_tolerate_unhashable_loss() -> None:
    """Inspecting estimator tags before fit does not fail on invalid unhashable loss values."""
    est = TrendFilterRegressor(loss=[])  # type: ignore
    tags = est.__sklearn_tags__()
    assert not tags.target_tags.positive_only


def test_predict_before_fit_raises() -> None:
    """Prediction methods require a fitted estimator."""
    X, _, _ = make_gamma_data(n=50, seed=10)
    model = TrendFilterRegressor()
    for method in (model.predict, model.predict_linear, model.predict_components):
        with pytest.raises(NotFittedError):
            method(X)
