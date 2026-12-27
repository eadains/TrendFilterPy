from collections.abc import Callable
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.estimator_checks import parametrize_with_checks

from trendfilterpy import FittedData, MarginalEffect, TrendFilterRegressor, TrendFilterRegressorCV, VariableData


def make_gamma_data(n: int = 300, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate gamma outcomes from an additive model with two informative features and one noise feature."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2.0, 2.0, size=(n, 3))
    mu = np.exp(0.5 + np.abs(X[:, 0]) + 0.5 * np.sin(2.0 * X[:, 1]))
    shape = 20.0
    y = rng.gamma(shape=shape, scale=mu / shape)
    return X, y, mu


@parametrize_with_checks(
    [TrendFilterRegressor(k=0, lam=0.05, max_iter=20), TrendFilterRegressorCV(k=0, n_lams=3, cv=3, max_iter=20)]
)
def test_sklearn_compatible_estimator(estimator: BaseEstimator, check: Callable) -> None:
    """Run scikit-learn's official estimator compliance suite on both estimators."""
    check(estimator)


def test_regressor_fit_predict_and_extrapolation() -> None:
    """TrendFilterRegressor recovers additive components, reproduces training fits, and extrapolates."""
    X, y, mu = make_gamma_data(n=350, seed=0)
    model = TrendFilterRegressor(k=1, lam=0.01).fit(X, y)

    preds = model.predict(X)
    eta = model.predict_linear(X)
    components = model.predict_components(X)

    assert preds.shape == y.shape
    assert components.shape == X.shape
    assert np.all(preds > 0)
    np.testing.assert_allclose(eta, model.intercept_ + components.sum(axis=1))
    np.testing.assert_allclose(preds, np.exp(eta))
    assert 1.0 - np.var(preds - mu) / np.var(mu) > 0.8

    # Component shape recovery and noise suppression
    f1 = np.abs(X[:, 0])
    f2 = 0.5 * np.sin(2.0 * X[:, 1])
    assert np.corrcoef(components[:, 0], f1 - f1.mean())[0, 1] > 0.9
    assert np.corrcoef(components[:, 1], f2 - f2.mean())[0, 1] > 0.9
    norms = np.linalg.norm(components, axis=0)
    assert norms[2] < 0.5 * norms[:2].min()

    # Basis evaluation reproduces training fitted_vals and extrapolates outside training support
    for j, component in enumerate(model.components_):
        np.testing.assert_allclose(component.predict(X[:, j]), component.fitted_vals, atol=1e-8)

    X_extrap = np.full((5, X.shape[1]), 10.0)
    X_extrap[:, 0] = -10.0
    preds_extrap = model.predict(X_extrap)
    assert preds_extrap.shape == (5,)
    assert np.all(np.isfinite(preds_extrap))


@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_supported_orders_fit(k: int) -> None:
    """Every supported trend filter order produces a finite fit."""
    rng = np.random.default_rng(3 + k)
    n = 80
    base = np.linspace(-2.0, 2.0, n)
    X = np.column_stack([rng.permutation(base) for _ in range(3)])
    mu = np.exp(0.5 + np.abs(X[:, 0]) + 0.5 * np.sin(2.0 * X[:, 1]))
    y = rng.gamma(shape=20.0, scale=mu / 20.0)

    model = TrendFilterRegressor(k=k, lam=0.05).fit(X, y)
    assert np.all(np.isfinite(model.predict(X)))


def test_works_in_pipeline_and_grid_search() -> None:
    """Estimator clones and exposes hyperparameters cleanly inside sklearn Pipelines and GridSearchCV."""
    X, y, _ = make_gamma_data(n=120, seed=6)
    pipeline = make_pipeline(StandardScaler(), TrendFilterRegressor(k=1, max_iter=100))

    search = GridSearchCV(pipeline, {"trendfilterregressor__lam": [0.05, 1.0]}, cv=3)
    search.fit(X, y)
    assert search.best_params_["trendfilterregressor__lam"] in (0.05, 1.0)
    assert np.all(np.isfinite(search.predict(X)))


def test_regressor_validation_and_unfitted_errors() -> None:
    """Invalid parameters, domain violations, insufficient unique values, and unfitted calls raise clear errors."""
    X, y, _ = make_gamma_data(n=60, seed=7)

    # Unfitted calls raise NotFittedError
    est = TrendFilterRegressor()
    for method in (est.predict, est.predict_linear, est.predict_components):
        with pytest.raises(NotFittedError):
            method(X)
    for est_any in (TrendFilterRegressor(), TrendFilterRegressorCV()):
        with pytest.raises(NotFittedError):
            est_any.get_knots()
        with pytest.raises(NotFittedError):
            est_any.marginal_effects()
    with pytest.raises(NotFittedError):
        TrendFilterRegressorCV().cv_loss_curve()

    # Non-positive y rejected for Gamma
    y_bad = y.copy()
    y_bad[3] = 0.0
    with pytest.raises(ValueError, match="requires strictly positive y"):
        TrendFilterRegressor().fit(X, y_bad)

    # Feature with fewer than k + 2 distinct values rejected
    X_few = X.copy()
    X_few[:, 1] = np.where(X_few[:, 1] > 0, 1.0, 0.0)
    with pytest.raises(ValueError, match="Feature 1 has 2 distinct values"):
        TrendFilterRegressor(k=1).fit(X_few, y)

    # Invalid hyperparameters rejected at fit time, and unhashable loss tolerated by __sklearn_tags__
    with pytest.raises(ValueError, match="lam"):
        TrendFilterRegressor(lam=0.0).fit(X, y)
    with pytest.raises(ValueError, match="loss"):
        TrendFilterRegressor(loss=cast(Any, "invalid")).fit(X, y)
    assert not TrendFilterRegressor(loss=cast(Any, [])).__sklearn_tags__().target_tags.positive_only


def test_cv_selection_rules_and_loss_curve() -> None:
    """TrendFilterRegressorCV builds descending grids, recovers signal, applies min/1se rules, and exposes loss curves."""
    X, y, mu = make_gamma_data(n=180, seed=14)
    cv_auto = TrendFilterRegressorCV(k=1, n_lams=5, eps=1e-2, cv=3, max_iter=80).fit(X, y)

    assert cv_auto.lams_.shape == (5,)
    assert np.all(np.diff(cv_auto.lams_) < 0)
    assert cv_auto.cv_scores_.shape == (3, 5)
    assert cv_auto.lam_ in cv_auto.lams_
    preds = cv_auto.predict(X)
    assert np.all(preds > 0)
    assert 1.0 - np.var(preds - mu) / np.var(mu) > 0.8

    # Explicit unsorted lams, min vs 1se rule, and cv_loss_curve
    X2, y2, _ = make_gamma_data(n=120, seed=15)
    lams = [0.02, 0.5, 0.1, 0.05]
    kf = KFold(n_splits=3, shuffle=True, random_state=0)

    model_min = TrendFilterRegressorCV(k=1, lams=lams, cv=kf, selection_rule="min", max_iter=80).fit(X2, y2)
    model_1se = TrendFilterRegressorCV(k=1, lams=lams, cv=kf, selection_rule="1se", max_iter=80).fit(X2, y2)

    np.testing.assert_allclose(model_min.lams_, [0.5, 0.1, 0.05, 0.02])
    assert model_1se.lam_ >= model_min.lam_

    curve = model_1se.cv_loss_curve()
    np.testing.assert_allclose(curve.lams, [0.02, 0.05, 0.1, 0.5])
    assert curve.fold_losses.shape == (3, 4)
    np.testing.assert_allclose(curve.fold_losses, -model_1se.cv_scores_[:, ::-1])
    np.testing.assert_allclose(curve.mean_loss, curve.fold_losses.mean(axis=0))
    np.testing.assert_allclose(curve.std_error, curve.fold_losses.std(axis=0, ddof=1) / np.sqrt(3))
    assert curve.lam_1se >= curve.lam_min
    assert curve.lam_selected == model_1se.lam_ == curve.lam_1se


def test_cv_custom_scoring_parallel_pipeline_and_validation() -> None:
    """TrendFilterRegressorCV supports custom scoring, n_jobs, Pipelines, and rejects invalid lams/folds."""
    X, y, _ = make_gamma_data(n=120, seed=16)
    pipe = make_pipeline(
        StandardScaler(),
        TrendFilterRegressorCV(k=0, lams=[0.5, 0.05], cv=3, scoring="neg_mean_squared_error", n_jobs=2),
    )
    pipe.fit(X, y)
    preds = pipe.predict(X)
    assert preds.shape == y.shape
    assert np.all(np.isfinite(preds))

    with pytest.raises(ValueError, match="non-empty 1D"):
        TrendFilterRegressorCV(lams=[]).fit(X, y)
    with pytest.raises(ValueError, match="strictly positive"):
        TrendFilterRegressorCV(lams=[0.1, 0.0]).fit(X, y)
    with pytest.raises(ValueError, match="non-empty 1D"):
        TrendFilterRegressorCV(lams=[[0.1, 0.2]]).fit(X, y)

    # Fold 0 training split sees only 2 unique values for feature 0 (< k + 2 = 3)
    X_sparse = X[:90].copy()
    X_sparse[:, 0] = 0.0
    X_sparse[:30, 0] = 1.0
    X_sparse[30:60, 0] = 2.0
    with pytest.raises(ValueError, match="in CV fold 0"):
        TrendFilterRegressorCV(k=1, lams=[0.1], cv=3).fit(X_sparse, y[:90])


def test_get_knots() -> None:
    """get_knots validates tol, recovers exact synthetic knots, shrinks monotonically with tol, and works on CV."""
    # Exact synthetic knot locations for k=0 (step) and k=1 (hinge vs pure linear)
    x = np.array([0.0, 0.5, 1.0, 2.0, 3.5, 5.0])
    vd = VariableData.from_vals(x)

    m_k1 = TrendFilterRegressor(k=1)
    m_k1.components_ = [
        FittedData.from_vals(k=1, var_data=vd, fitted_vals=np.maximum(x - 2.0, 0.0)),
        FittedData.from_vals(k=1, var_data=vd, fitted_vals=3.0 * x - 1.0),
    ]
    m_k1.intercept_, m_k1.n_features_in_ = 0.0, 2
    for bad_tol in (-1e-3, np.nan, np.inf):
        with pytest.raises(ValueError, match="tol must be finite and non-negative"):
            m_k1.get_knots(tol=bad_tol)
    knots_k1 = m_k1.get_knots(tol=1e-12)
    np.testing.assert_allclose(knots_k1[0], [2.0])
    assert knots_k1[1].size == 0

    m_k0 = TrendFilterRegressor(k=0)
    m_k0.components_ = [FittedData.from_vals(k=0, var_data=vd, fitted_vals=np.where(x > 1.0, 2.0, 0.0))]
    m_k0.intercept_, m_k0.n_features_in_ = 0.0, 1
    np.testing.assert_allclose(m_k0.get_knots(tol=1e-12)[0], [1.0])

    # Zeroed components yield empty float64 arrays
    X, y, _ = make_gamma_data(n=150, seed=19)
    null_model = TrendFilterRegressor(k=1, lam=10.0).fit(X, y)
    for fk in null_model.get_knots():
        assert fk.shape == (0,) and fk.dtype == np.float64

    # Fitted tolerance monotonicity (k=0, 1, 2) and CV inheritance near the |x| hinge at 0
    for k in (0, 1, 2):
        m = TrendFilterRegressor(k=k, lam=0.02).fit(X, y)
        kl_list, kt_list = m.get_knots(tol=1e-4), m.get_knots(tol=1e-2)
        for j, (kl, kt) in enumerate(zip(kl_list, kt_list, strict=True)):
            u = m.components_[j].var_data.unique_vals
            assert np.all(np.diff(kl) > 0)
            assert np.all(np.isin(kl, u[k : len(u) - 1]))
            assert np.all(np.isin(kt, kl)) and len(kt) <= len(kl)

    cv_knots = TrendFilterRegressorCV(k=1, lams=[0.2, 0.02], cv=3).fit(X, y).get_knots()
    assert len(cv_knots) == X.shape[1] and len(cv_knots[0]) > 0
    assert np.min(np.abs(cv_knots[0])) < 0.5


def test_marginal_effects() -> None:
    """marginal_effects returns deduplicated sorted x, centered components, responses, names, and safe copies."""
    rng = np.random.default_rng(30)
    X = np.column_stack(
        [
            rng.choice(np.linspace(-2.0, 2.0, 25), size=160),
            rng.choice(np.linspace(-1.5, 1.5, 20), size=160),
            rng.uniform(-1.0, 1.0, size=160),
        ]
    )
    mu = np.exp(0.4 + np.abs(X[:, 0]) + 0.5 * np.sin(2.0 * X[:, 1]))
    y = rng.gamma(shape=20.0, scale=mu / 20.0)

    # Array input -> feature_name is None
    model = TrendFilterRegressor(k=1, lam=0.02).fit(X, y)
    effects = model.marginal_effects()
    assert len(effects) == X.shape[1]
    for j, (eff, comp) in enumerate(zip(effects, model.components_, strict=True)):
        assert isinstance(eff, MarginalEffect) and eff.feature_name is None
        np.testing.assert_allclose(eff.x, np.unique(X[:, j]))
        assert np.all(np.diff(eff.x) > 0)
        np.testing.assert_allclose(eff.component, comp.predict(eff.x), atol=1e-8)
        np.testing.assert_allclose(eff.response, np.exp(model.intercept_ + eff.component))
        np.testing.assert_allclose(np.average(eff.component, weights=comp.var_data.counts), 0.0, atol=1e-10)

    # Mutating returned arrays does not alter internal estimator state
    orig_x0 = model.components_[0].var_data.unique_vals[0]
    effects[0].x[0] = -999.0
    assert model.components_[0].var_data.unique_vals[0] == orig_x0

    # DataFrame feature names on CV estimator + single-feature marginal response equals predict
    df = pd.DataFrame(X, columns=pd.Index(["alpha", "beta", "noise"]))
    cv_model = TrendFilterRegressorCV(k=1, lams=[10.0, 0.05], cv=3).fit(df, y)
    cv_effects = cv_model.marginal_effects()
    assert [eff.feature_name for eff in cv_effects] == ["alpha", "beta", "noise"]
    for eff in cv_effects:
        np.testing.assert_allclose(eff.response, np.exp(cv_model.intercept_ + eff.component))

    single = TrendFilterRegressor(k=1, lam=0.05).fit(X[:, :1], y)
    (eff0,) = single.marginal_effects()
    np.testing.assert_allclose(eff0.response, single.predict(eff0.x[:, None]), atol=1e-8)


@pytest.mark.parametrize("k", [0, 1, 2])
def test_sample_weight_scaling_and_replication_invariance(k: int) -> None:
    """Constant weight scaling matches unweighted fits, and integer weights match row replication."""
    X, y, _ = make_gamma_data(n=100, seed=40 + k)
    base = TrendFilterRegressor(k=k, lam=0.05).fit(X, y)

    for sw in (np.ones(len(y)), 5.0, np.full(len(y), 1e-6), np.full(len(y), 1e6)):
        weighted = TrendFilterRegressor(k=k, lam=0.05).fit(X, y, sample_weight=sw)
        np.testing.assert_allclose(weighted.intercept_, base.intercept_, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(weighted.predict(X), base.predict(X), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(weighted.predict_components(X), base.predict_components(X), rtol=1e-6, atol=1e-6)

    if k <= 1:
        rng = np.random.default_rng(45 + k)
        sw_int = rng.integers(0, 4, size=len(y))
        sw_int[:10] = np.maximum(sw_int[:10], 1)
        m_w = TrendFilterRegressor(k=k, lam=0.05, max_iter=400).fit(X, y, sample_weight=sw_int)
        m_r = TrendFilterRegressor(k=k, lam=0.05, max_iter=400).fit(np.repeat(X, sw_int, axis=0), np.repeat(y, sw_int))
        np.testing.assert_allclose(m_w.intercept_, m_r.intercept_, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(m_w.predict(X), m_r.predict(X), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(m_w.predict_components(X), m_r.predict_components(X), rtol=1e-6, atol=1e-6)


def test_sample_weight_zero_exclusion_and_reweighting() -> None:
    """Zero-weight samples are excluded from fitting, while non-uniform weights shift and weight-center the fit."""
    X, y, _ = make_gamma_data(n=120, seed=50)
    sw = np.ones(len(y), dtype=np.float64)
    y_corrupt = y.copy()
    sw[:15] = 0.0
    y_corrupt[:15] = 1e6

    m_zero = TrendFilterRegressor(k=1, lam=0.05).fit(X, y_corrupt, sample_weight=sw)
    m_drop = TrendFilterRegressor(k=1, lam=0.05).fit(X[15:], y[15:])
    np.testing.assert_allclose(m_zero.intercept_, m_drop.intercept_, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(m_zero.predict(X), m_drop.predict(X), rtol=1e-10, atol=1e-10)

    # Non-uniform weights shift intercept toward upweighted regime and maintain weighted centering
    rng = np.random.default_rng(51)
    X_rw = rng.uniform(-2.0, 2.0, size=(120, 2))
    y_rw = np.where(np.arange(120) < 60, 10.0 * np.exp(0.5 * X_rw[:, 0]), 1.0 * np.exp(-0.5 * X_rw[:, 0]))
    w_high = np.where(np.arange(120) < 60, 20.0, 1.0)
    w_low = np.where(np.arange(120) < 60, 1.0, 20.0)

    m_high = TrendFilterRegressor(k=1, lam=0.05, max_iter=400).fit(X_rw, y_rw, sample_weight=w_high)
    m_low = TrendFilterRegressor(k=1, lam=0.05, max_iter=400).fit(X_rw, y_rw, sample_weight=w_low)
    assert m_high.intercept_ > m_low.intercept_ + 1.0
    for eff, comp in zip(m_high.marginal_effects(), m_high.components_, strict=True):
        np.testing.assert_allclose(np.average(eff.component, weights=comp.var_data.unique_weights), 0.0, atol=1e-10)


def test_sample_weight_cv_and_pipeline() -> None:
    """Weights propagate through TrendFilterRegressorCV (default & custom scorers) and sklearn Pipelines."""
    rng = np.random.default_rng(52)
    X, y, _ = make_gamma_data(n=120, seed=52)
    w = rng.uniform(0.1, 5.0, size=len(y))
    kf = KFold(n_splits=3, shuffle=True, random_state=0)

    cv_base = TrendFilterRegressorCV(k=1, lams=[0.5, 0.05], cv=kf, max_iter=50).fit(X, y)
    cv_scaled = TrendFilterRegressorCV(k=1, lams=[0.5, 0.05], cv=kf, max_iter=50).fit(X, y, sample_weight=3.5)
    np.testing.assert_allclose(cv_scaled.cv_scores_, cv_base.cv_scores_, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(cv_scaled.predict(X), cv_base.predict(X), rtol=1e-6, atol=1e-6)

    cv_weighted = TrendFilterRegressorCV(
        k=1, lams=[0.5, 0.05], cv=kf, scoring="neg_mean_squared_error", max_iter=50
    ).fit(X, y, sample_weight=w)
    assert np.all(np.isfinite(cv_weighted.predict(X)))

    pipe = make_pipeline(StandardScaler(), TrendFilterRegressor(k=1, lam=0.05))
    pipe.fit(X, y, trendfilterregressor__sample_weight=w)
    assert np.all(np.isfinite(pipe.predict(X)))


def test_sample_weight_validation_errors() -> None:
    """Invalid sample_weight inputs raise clear ValueError exceptions."""
    X, y, _ = make_gamma_data(n=60, seed=53)

    w_neg = np.ones(len(y))
    w_neg[0] = -1.0
    with pytest.raises(ValueError, match="Negative values"):
        TrendFilterRegressor().fit(X, y, sample_weight=w_neg)

    with pytest.raises(ValueError, match="strictly positive sum"):
        TrendFilterRegressor().fit(X, y, sample_weight=np.zeros(len(y)))

    w_nan = np.ones(len(y))
    w_nan[0] = np.nan
    with pytest.raises(ValueError):
        TrendFilterRegressor().fit(X, y, sample_weight=w_nan)
    with pytest.raises(ValueError, match="finite"):
        TrendFilterRegressor().fit(X, y, sample_weight=np.inf)

    with pytest.raises(ValueError):
        TrendFilterRegressor().fit(X, y, sample_weight=np.ones(len(y) + 1))
    with pytest.raises(ValueError):
        TrendFilterRegressor().fit(X, y, sample_weight=np.ones((len(y), 2)))

    w_few = np.zeros(len(y))
    w_few[:2] = 1.0
    with pytest.raises(ValueError, match="samples with positive weight"):
        TrendFilterRegressor(k=1).fit(X, y, sample_weight=w_few)

    w_zero_fold = np.ones(len(y))
    w_zero_fold[:20] = 0.0
    with pytest.raises(ValueError, match="zero total validation weight"):
        TrendFilterRegressorCV(k=1, lams=[0.1], cv=3).fit(X, y, sample_weight=w_zero_fold)
