import warnings
from collections.abc import Callable

import numpy as np
import pytest
from sklearn.base import BaseEstimator
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.estimator_checks import parametrize_with_checks

from trendfilterpy import (
    FittedData,
    GammaLogLink,
    MarginalEffect,
    TrendFilterRegressor,
    TrendFilterRegressorCV,
    VariableData,
)
from trendfilterpy.solvers import ADMMWorkspace, admm, compute_lam_max, gsam, gsam_path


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


def _expected_failed_checks(estimator: BaseEstimator) -> dict[str, str]:
    """Return sklearn checks whose hardcoded toy inputs violate k + 2 distinct values per column."""
    if getattr(estimator, "k", 0) < 1:
        return {}
    reason = "sklearn check uses a toy feature column with only 2 distinct values, while k=1 requires k + 2 = 3"
    failed = {"check_sample_weights_shape": reason, "check_sample_weights_not_overwritten": reason}
    if isinstance(estimator, TrendFilterRegressorCV):
        fold_reason = "sklearn check uses a 3-value block-sorted column leaving only 2 distinct values in CV fold 0"
        failed["check_sample_weights_pandas_series"] = fold_reason
        failed["check_sample_weights_not_an_array"] = fold_reason
    return failed


@parametrize_with_checks(
    [
        TrendFilterRegressor(k=0, max_iter=20),
        TrendFilterRegressor(max_iter=20),
        TrendFilterRegressorCV(max_iter=20, n_lams=3, cv=3),
    ],
    expected_failed_checks=_expected_failed_checks,
)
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
        TrendFilterRegressor(loss="invalid").fit(X, y)  # type: ignore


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


@pytest.mark.parametrize("k", [1, 2, 3])
def test_admm_workspace_matches_uncached(k: int) -> None:
    """Precomputed ADMMWorkspace reproduces the uncached ADMM solution identically."""
    rng = np.random.default_rng(11 + k)
    x = np.sort(rng.uniform(-2, 2, size=40))
    y = np.sin(x) + rng.normal(0, 0.1, size=40)
    w = rng.integers(1, 5, size=40).astype(np.float64)

    ws = ADMMWorkspace.from_data(x, k=k, w=w)
    uncached = admm(x, y, k=k, lam=0.05, w=w)
    cached = admm(x, y, k=k, lam=0.05, w=w, workspace=ws)
    np.testing.assert_allclose(cached, uncached, atol=1e-12)


def test_gsam_path_warm_start_equivalence_and_speedup() -> None:
    """Warm-started gsam_path matches cold gsam solutions while using fewer total iterations."""
    X, y, _ = make_gamma_data(n=200, seed=12)
    loss = GammaLogLink()
    var_data = [VariableData.from_vals(X[:, j]) for j in range(X.shape[1])]
    lams = np.geomspace(1.0, 0.01, 6)

    warm_results = gsam_path(var_data, y, k=1, lams=lams, loss=loss, max_iter=200, tol=1e-6)
    cold_results = [gsam(var_data, y, k=1, lam=float(lam), loss=loss, max_iter=200, tol=1e-6) for lam in lams]

    warm_iters = sum(r[2] for r in warm_results)
    cold_iters = sum(r[2] for r in cold_results)
    assert warm_iters < cold_iters

    for (beta_w, comps_w, _, _), (beta_c, comps_c, _, _) in zip(warm_results, cold_results, strict=True):
        eta_w = beta_w + sum(c.fitted_vals for c in comps_w)
        eta_c = beta_c + sum(c.fitted_vals for c in comps_c)
        np.testing.assert_allclose(eta_w, eta_c, rtol=1e-3, atol=1e-3)


def test_compute_lam_max_zeros_all_components() -> None:
    """compute_lam_max gives an intercept-only fit and handles constant targets safely."""
    X, y, _ = make_gamma_data(n=200, seed=13)
    loss = GammaLogLink()
    var_data = [VariableData.from_vals(X[:, j]) for j in range(X.shape[1])]

    lam_max = compute_lam_max(var_data, y, loss)
    assert lam_max > 0
    model = TrendFilterRegressor(k=1, lam=lam_max).fit(X, y)
    np.testing.assert_allclose(model.predict_components(X), 0.0, atol=1e-10)

    # Constant target yields zero null gradient; fallback must remain strictly positive
    lam_const = compute_lam_max(var_data, np.ones_like(y), loss)
    assert lam_const == 1.0


def test_cv_recovers_additive_components() -> None:
    """TrendFilterRegressorCV selects a good lambda and recovers the additive signal."""
    X, y, mu = make_gamma_data(n=300, seed=14)
    cv_model = TrendFilterRegressorCV(k=1, n_lams=8, cv=3).fit(X, y)

    assert cv_model.lams_.shape == (8,)
    assert np.all(np.diff(cv_model.lams_) < 0)
    assert cv_model.cv_scores_.shape == (3, 8)
    assert cv_model.lam_ in cv_model.lams_

    preds = cv_model.predict(X)
    assert preds.shape == y.shape
    assert np.all(preds > 0)
    assert 1 - np.var(preds - mu) / np.var(mu) > 0.8


def test_cv_explicit_unsorted_lams_and_1se_rule() -> None:
    """Explicit lams are sorted descending and the 1se rule picks a lambda >= the min rule."""
    X, y, _ = make_gamma_data(n=200, seed=15)
    lams = [0.005, 0.5, 0.02, 0.1]
    kf = KFold(n_splits=3, shuffle=True, random_state=0)

    model_min = TrendFilterRegressorCV(k=1, lams=lams, cv=kf, selection_rule="min").fit(X, y)
    model_1se = TrendFilterRegressorCV(k=1, lams=lams, cv=kf, selection_rule="1se").fit(X, y)

    np.testing.assert_allclose(model_min.lams_, [0.5, 0.1, 0.02, 0.005])
    assert model_1se.lam_ >= model_min.lam_


def test_cv_custom_scoring_parallel_and_pipeline() -> None:
    """TrendFilterRegressorCV supports custom scoring, parallel folds, k=0, and Pipelines."""
    X, y, _ = make_gamma_data(n=150, seed=16)
    pipe = make_pipeline(
        StandardScaler(),
        TrendFilterRegressorCV(k=0, lams=[0.5, 0.05], cv=3, scoring="neg_mean_squared_error", n_jobs=2, max_iter=30),
    )
    pipe.fit(X, y)
    preds = pipe.predict(X)
    assert preds.shape == y.shape
    assert np.all(np.isfinite(preds))


def test_cv_rejects_invalid_lams_and_fold_uniqueness() -> None:
    """Invalid lams grids and folds with too few distinct feature values raise ValueError."""
    X, y, _ = make_gamma_data(n=90, seed=17)

    with pytest.raises(ValueError, match="non-empty 1D"):
        TrendFilterRegressorCV(lams=[]).fit(X, y)
    with pytest.raises(ValueError, match="strictly positive"):
        TrendFilterRegressorCV(lams=[0.1, 0.0]).fit(X, y)
    with pytest.raises(ValueError, match="non-empty 1D"):
        TrendFilterRegressorCV(lams=[[0.1, 0.2]]).fit(X, y)

    # Feature 0 has 3 unique values overall (valid for k=1), but fold 0's training split sees only 2
    X_sparse = X.copy()
    X_sparse[:, 0] = 0.0
    X_sparse[:30, 0] = 1.0
    X_sparse[30:60, 0] = 2.0
    # With 3-fold sequential KFold, fold 0 validates on [0:30] (all 1.0) so its train split has only {0.0, 2.0}
    with pytest.raises(ValueError, match="in CV fold 0"):
        TrendFilterRegressorCV(k=1, lams=[0.1], cv=3).fit(X_sparse, y)


def test_cv_loss_curve() -> None:
    """cv_loss_curve returns ascending lams, negated CV losses, standard errors, and selected lambdas."""
    with pytest.raises(NotFittedError):
        TrendFilterRegressorCV().cv_loss_curve()

    X, y, _ = make_gamma_data(n=150, seed=18)
    model = TrendFilterRegressorCV(k=1, lams=[0.5, 0.1, 0.02, 0.005], cv=3, selection_rule="1se").fit(X, y)
    curve = model.cv_loss_curve()

    np.testing.assert_allclose(curve.lams, [0.005, 0.02, 0.1, 0.5])
    assert curve.fold_losses.shape == (3, 4)
    np.testing.assert_allclose(curve.fold_losses, -model.cv_scores_[:, ::-1])
    np.testing.assert_allclose(curve.mean_loss, curve.fold_losses.mean(axis=0))
    np.testing.assert_allclose(curve.std_error, curve.fold_losses.std(axis=0, ddof=1) / np.sqrt(3))
    assert curve.lam_1se >= curve.lam_min
    assert curve.lam_selected == model.lam_ == curve.lam_1se


def test_get_knots_validation_and_empty_components() -> None:
    """get_knots checks fitted state, validates tol, and returns empty arrays for zeroed components."""
    for est in (TrendFilterRegressor(), TrendFilterRegressorCV()):
        with pytest.raises(NotFittedError):
            est.get_knots()

    X, y, _ = make_gamma_data(n=150, seed=19)
    model = TrendFilterRegressor(k=1, lam=10.0).fit(X, y)

    for bad_tol in (-1e-3, np.nan, np.inf):
        with pytest.raises(ValueError, match="tol must be finite and non-negative"):
            model.get_knots(tol=bad_tol)

    knots = model.get_knots()
    assert len(knots) == X.shape[1]
    for feature_knots in knots:
        assert feature_knots.shape == (0,)
        assert feature_knots.dtype == np.float64


@pytest.mark.parametrize("k", [0, 1, 2])
def test_get_knots_orders_and_tolerance_monotonicity(k: int) -> None:
    """get_knots returns sorted subsets of unique_vals and shrinks monotonically with tol."""
    X, y, _ = make_gamma_data(n=250, seed=20 + k)
    model = TrendFilterRegressor(k=k, lam=0.02).fit(X, y)

    knots_loose = model.get_knots(tol=1e-4)
    knots_tight = model.get_knots(tol=1e-2)
    assert len(knots_loose) == len(knots_tight) == X.shape[1]

    for j, (kl, kt) in enumerate(zip(knots_loose, knots_tight, strict=True)):
        u = model.components_[j].var_data.unique_vals
        assert np.all(np.diff(kl) > 0)
        assert np.all(np.isin(kl, u[k : len(u) - 1]))
        assert np.all(np.isin(kt, kl))
        assert len(kt) <= len(kl)


def test_get_knots_exact_locations_and_cv_inheritance() -> None:
    """get_knots identifies exact knot locations for piecewise polynomials and works on CV estimator."""
    X, y, _ = make_gamma_data(n=200, seed=25)
    cv_model = TrendFilterRegressorCV(k=1, lams=[0.2, 0.02], cv=3, max_iter=30).fit(X, y)
    cv_knots = cv_model.get_knots()
    assert len(cv_knots) == X.shape[1]
    # Feature 0 is |x| with a true knot at 0; at least one selected knot should lie near 0
    assert len(cv_knots[0]) > 0
    assert np.min(np.abs(cv_knots[0])) < 0.5

    # Exact synthetic verification of knot indexing for k=0 (step) and k=1 (hinge)
    x = np.array([0.0, 0.5, 1.0, 2.0, 3.5, 5.0])
    vd = VariableData.from_vals(x)

    # k=1: hinge at x[3] = 2.0 on col 0, pure linear on col 1
    model_k1 = TrendFilterRegressor(k=1)
    model_k1.components_ = [
        FittedData.from_vals(k=1, var_data=vd, fitted_vals=np.maximum(x - 2.0, 0.0)),
        FittedData.from_vals(k=1, var_data=vd, fitted_vals=3.0 * x - 1.0),
    ]
    model_k1.intercept_ = 0.0
    model_k1.n_features_in_ = 2
    knots_k1 = model_k1.get_knots(tol=1e-12)
    np.testing.assert_allclose(knots_k1[0], [2.0])
    assert knots_k1[1].size == 0

    # k=0: step after x[2] = 1.0 (h_{l}(x) = 1{x > x[2]})
    model_k0 = TrendFilterRegressor(k=0)
    model_k0.components_ = [FittedData.from_vals(k=0, var_data=vd, fitted_vals=np.where(x > 1.0, 2.0, 0.0))]
    model_k0.intercept_ = 0.0
    model_k0.n_features_in_ = 1
    knots_k0 = model_k0.get_knots(tol=1e-12)
    np.testing.assert_allclose(knots_k0[0], [1.0])


def test_marginal_effects_validation_and_values() -> None:
    """marginal_effects returns unique x, link-scale components, responses, and names."""
    for est in (TrendFilterRegressor(), TrendFilterRegressorCV()):
        with pytest.raises(NotFittedError):
            est.marginal_effects()

    # Include repeated x values in unsorted order to verify deduplication and sorting
    rng = np.random.default_rng(30)
    grid0 = np.linspace(-2.0, 2.0, 25)
    grid1 = np.linspace(-1.5, 1.5, 20)
    X = np.column_stack([rng.choice(grid0, size=200), rng.choice(grid1, size=200), rng.uniform(-1, 1, size=200)])
    mu = np.exp(0.4 + np.abs(X[:, 0]) + 0.5 * np.sin(2 * X[:, 1]))
    y = rng.gamma(shape=20.0, scale=mu / 20.0)

    model = TrendFilterRegressor(k=1, lam=0.02).fit(X, y)

    effects = model.marginal_effects()
    assert len(effects) == X.shape[1]

    for j, (eff, comp) in enumerate(zip(effects, model.components_, strict=True)):
        assert isinstance(eff, MarginalEffect)
        assert eff.feature_name is None
        np.testing.assert_allclose(eff.x, np.unique(X[:, j]))
        assert np.all(np.diff(eff.x) > 0)
        assert eff.component.shape == eff.x.shape
        assert eff.response.shape == eff.x.shape
        np.testing.assert_allclose(eff.component, comp.predict(eff.x), atol=1e-8)
        np.testing.assert_allclose(eff.response, np.exp(model.intercept_ + eff.component))
        # Training-weighted mean of each centered component is zero
        np.testing.assert_allclose(np.average(eff.component, weights=comp.var_data.counts), 0.0, atol=1e-10)

    # Mutating returned arrays must not alter internal estimator state
    orig_x0 = model.components_[0].var_data.unique_vals[0]
    effects[0].x[0] = -999.0
    assert model.components_[0].var_data.unique_vals[0] == orig_x0


def test_marginal_effects_feature_names_and_cv() -> None:
    """marginal_effects carries DataFrame feature names and works on TrendFilterRegressorCV."""
    import pandas as pd

    X, y, _ = make_gamma_data(n=180, seed=31)
    df = pd.DataFrame(X, columns=pd.Index(["alpha", "beta", "noise"]))
    cv_model = TrendFilterRegressorCV(k=1, lams=[10.0, 0.05], cv=3, max_iter=30).fit(df, y)

    effects = cv_model.marginal_effects()
    assert [eff.feature_name for eff in effects] == ["alpha", "beta", "noise"]
    for eff in effects:
        np.testing.assert_allclose(eff.response, np.exp(cv_model.intercept_ + eff.component))

    # For a single-feature model, marginal response equals predict evaluated on unique x
    single = TrendFilterRegressor(k=1, lam=0.05).fit(X[:, :1], y)
    (eff0,) = single.marginal_effects()
    np.testing.assert_allclose(eff0.response, single.predict(eff0.x[:, None]), atol=1e-8)


@pytest.mark.parametrize("k", [0, 1, 2])
def test_sample_weight_unit_and_constant_scaling_invariance(k: int) -> None:
    """Unit weights and arbitrary positive constant weight scaling reproduce the unweighted fit."""
    X, y, _ = make_gamma_data(n=160, seed=40 + k)
    base = TrendFilterRegressor(k=k, lam=0.05).fit(X, y)

    for sw in (np.ones(len(y)), 5.0, np.full(len(y), 1e-6), np.full(len(y), 1e6)):
        weighted = TrendFilterRegressor(k=k, lam=0.05).fit(X, y, sample_weight=sw)
        np.testing.assert_allclose(weighted.intercept_, base.intercept_, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(weighted.predict(X), base.predict(X), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(weighted.predict_components(X), base.predict_components(X), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("k", [0, 1])
def test_sample_weight_integer_replication_equivalence(k: int) -> None:
    """Integer weights (including zeros) match fitting on correspondingly repeated/dropped rows."""
    rng = np.random.default_rng(45 + k)
    X, y, _ = make_gamma_data(n=80, seed=45 + k)
    sw = rng.integers(0, 5, size=len(y))
    # Guarantee enough positively weighted rows
    sw[:10] = np.maximum(sw[:10], 1)

    X_rep = np.repeat(X, sw, axis=0)
    y_rep = np.repeat(y, sw)

    m_weighted = TrendFilterRegressor(k=k, lam=0.05).fit(X, y, sample_weight=sw)
    m_repeated = TrendFilterRegressor(k=k, lam=0.05).fit(X_rep, y_rep)

    np.testing.assert_allclose(m_weighted.intercept_, m_repeated.intercept_, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(m_weighted.predict(X), m_repeated.predict(X), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(m_weighted.predict_components(X), m_repeated.predict_components(X), rtol=1e-6, atol=1e-6)


def test_sample_weight_zero_excludes_samples() -> None:
    """Zero-weight samples do not affect the fit and can still be predicted via the basis."""
    X, y, _ = make_gamma_data(n=150, seed=50)
    sw = np.ones(len(y), dtype=np.float64)
    # Give extreme outliers zero weight so any leakage would visibly corrupt the fit
    y_corrupt = y.copy()
    sw[:15] = 0.0
    y_corrupt[:15] = 1e6

    m_zero = TrendFilterRegressor(k=1, lam=0.05).fit(X, y_corrupt, sample_weight=sw)
    m_drop = TrendFilterRegressor(k=1, lam=0.05).fit(X[15:], y[15:])

    np.testing.assert_allclose(m_zero.intercept_, m_drop.intercept_, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(m_zero.predict(X), m_drop.predict(X), rtol=1e-10, atol=1e-10)


def test_sample_weight_shifts_fit_and_centers_by_weight() -> None:
    """Non-uniform weights pull the fit toward upweighted observations and preserve weighted centering."""
    rng = np.random.default_rng(51)
    n = 200
    X = rng.uniform(-2.0, 2.0, size=(n, 2))
    # First half has higher mean response than second half
    y = np.where(np.arange(n) < n // 2, 10.0 * np.exp(0.5 * X[:, 0]), 1.0 * np.exp(-0.5 * X[:, 0]))

    w_high = np.where(np.arange(n) < n // 2, 20.0, 1.0)
    w_low = np.where(np.arange(n) < n // 2, 1.0, 20.0)

    m_high = TrendFilterRegressor(k=1, lam=0.05).fit(X, y, sample_weight=w_high)
    m_low = TrendFilterRegressor(k=1, lam=0.05).fit(X, y, sample_weight=w_low)

    assert m_high.intercept_ > m_low.intercept_ + 1.0
    for eff, comp in zip(m_high.marginal_effects(), m_high.components_, strict=True):
        np.testing.assert_allclose(np.average(eff.component, weights=comp.var_data.unique_weights), 0.0, atol=1e-10)


def test_sample_weight_compute_lam_max_cv_and_pipeline() -> None:
    """Weights propagate through compute_lam_max, TrendFilterRegressorCV, and sklearn Pipelines."""
    rng = np.random.default_rng(52)
    X, y, _ = make_gamma_data(n=180, seed=52)
    w = rng.uniform(0.1, 5.0, size=len(y))

    loss = GammaLogLink()
    var_data = [VariableData.from_vals(X[:, j], w=w) for j in range(X.shape[1])]
    lam_max = compute_lam_max(var_data, y, loss)
    null_model = TrendFilterRegressor(k=1, lam=lam_max).fit(X, y, sample_weight=w)
    np.testing.assert_allclose(null_model.predict_components(X), 0.0, atol=1e-10)
    np.testing.assert_allclose(null_model.intercept_, np.log(np.average(y, weights=w)), rtol=1e-5)

    # Constant weight scaling invariance on TrendFilterRegressorCV
    kf = KFold(n_splits=3, shuffle=True, random_state=0)
    cv_base = TrendFilterRegressorCV(k=1, lams=[0.5, 0.05], cv=kf, max_iter=30).fit(X, y)
    cv_scaled = TrendFilterRegressorCV(k=1, lams=[0.5, 0.05], cv=kf, max_iter=30).fit(X, y, sample_weight=3.5)
    np.testing.assert_allclose(cv_scaled.cv_scores_, cv_base.cv_scores_, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(cv_scaled.predict(X), cv_base.predict(X), rtol=1e-6, atol=1e-6)

    # Non-uniform weights with string scorer and Pipeline
    cv_weighted = TrendFilterRegressorCV(
        k=1, lams=[0.5, 0.05], cv=kf, scoring="neg_mean_squared_error", max_iter=30
    ).fit(X, y, sample_weight=w)
    assert np.all(np.isfinite(cv_weighted.predict(X)))

    pipe = make_pipeline(StandardScaler(), TrendFilterRegressor(k=1, lam=0.05, max_iter=30))
    pipe.fit(X, y, trendfilterregressor__sample_weight=w)
    assert np.all(np.isfinite(pipe.predict(X)))


def test_sample_weight_validation_errors() -> None:
    """Invalid sample_weight inputs raise clear ValueError exceptions."""
    X, y, _ = make_gamma_data(n=60, seed=53)

    # Negative weights
    w_neg = np.ones(len(y))
    w_neg[0] = -1.0
    with pytest.raises(ValueError, match="Negative values"):
        TrendFilterRegressor().fit(X, y, sample_weight=w_neg)

    # All-zero weights
    with pytest.raises(ValueError, match="strictly positive sum"):
        TrendFilterRegressor().fit(X, y, sample_weight=np.zeros(len(y)))

    # Non-finite weights (array and scalar)
    w_nan = np.ones(len(y))
    w_nan[0] = np.nan
    with pytest.raises(ValueError):
        TrendFilterRegressor().fit(X, y, sample_weight=w_nan)
    with pytest.raises(ValueError, match="finite"):
        TrendFilterRegressor().fit(X, y, sample_weight=np.inf)

    # Shape mismatches
    with pytest.raises(ValueError):
        TrendFilterRegressor().fit(X, y, sample_weight=np.ones(len(y) + 1))
    with pytest.raises(ValueError):
        TrendFilterRegressor().fit(X, y, sample_weight=np.ones((len(y), 2)))

    # Too few positively weighted samples
    w_few = np.zeros(len(y))
    w_few[:2] = 1.0
    with pytest.raises(ValueError, match="samples with positive weight"):
        TrendFilterRegressor(k=1).fit(X, y, sample_weight=w_few)

    # CV fold with zero validation weight
    w_zero_fold = np.ones(len(y))
    w_zero_fold[:20] = 0.0
    with pytest.raises(ValueError, match="zero total validation weight"):
        TrendFilterRegressorCV(k=1, lams=[0.1], cv=3).fit(X, y, sample_weight=w_zero_fold)


def test_ill_conditioned_admm_warns_once_per_workspace() -> None:
    """Closely spaced x values trigger an ill-conditioning UserWarning at most once per workspace."""
    x = np.linspace(0.0, 1.0, 100)
    h = x[1] - x[0]
    y = np.sin(2.0 * np.pi * x)

    # Well-spaced inputs should not warn
    ws_ok = ADMMWorkspace.from_data(x, k=1)
    with pytest.warns(UserWarning, match="ill-conditioned") as _:
        # Use a tightly spaced copy to verify the warning fires, after checking well-spaced is clean
        x_bad = x.copy()
        x_bad[50] = x_bad[49] + 1e-7 * h
        ws_bad = ADMMWorkspace.from_data(x_bad, k=1)
        admm(x_bad, y, k=1, lam=0.5, workspace=ws_bad)

    # Well-spaced workspace stays silent
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        admm(x, y, k=1, lam=0.5, workspace=ws_ok)
    assert not [w for w in caught if "ill-conditioned" in str(w.message)]

    # Subsequent solves on the same ill-conditioned workspace (even at new rho) do not spam warnings
    with warnings.catch_warnings(record=True) as caught_repeat:
        warnings.simplefilter("always")
        admm(x_bad, y, k=1, lam=1.0, workspace=ws_bad)
    assert not [w for w in caught_repeat if "ill-conditioned" in str(w.message)]

    # End-to-end TrendFilterRegressor also surfaces the warning on closely spaced inputs
    X = np.column_stack([x_bad, np.linspace(0.0, 1.0, 100)])
    with pytest.warns(UserWarning, match="ill-conditioned"):
        TrendFilterRegressor(k=1, lam=0.05, loss="gaussian", max_iter=20).fit(X, y)
