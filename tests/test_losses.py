import warnings

import numpy as np
import pytest
from sklearn.base import clone

from trendfilterpy import (
    LOSSES,
    BinomialLogitLink,
    GammaLogLink,
    GaussianIdentityLink,
    LossFunction,
    NegativeBinomialLogLink,
    PoissonLogLink,
    TrendFilterRegressor,
    TrendFilterRegressorCV,
    TweedieLogLink,
)


def _all_loss_cases() -> list[tuple[LossFunction, np.ndarray, np.ndarray]]:
    """Return representative (loss, y, theta) test cases for every loss family."""
    rng = np.random.default_rng(0)
    theta = rng.uniform(-1.5, 1.5, size=25)
    return [
        (GaussianIdentityLink(), rng.normal(0.0, 2.0, size=25), theta),
        (PoissonLogLink(), rng.poisson(lam=np.exp(0.5 + 0.3 * theta)).astype(np.float64), theta),
        (BinomialLogitLink(), rng.uniform(0.0, 1.0, size=25), theta),
        (BinomialLogitLink(), rng.integers(0, 2, size=25).astype(np.float64), theta),
        (GammaLogLink(nu=1.0), rng.gamma(shape=5.0, scale=0.4, size=25), theta),
        (GammaLogLink(nu=2.5), rng.gamma(shape=5.0, scale=0.4, size=25), theta),
        (NegativeBinomialLogLink(alpha=1.0), rng.integers(0, 10, size=25).astype(np.float64), theta),
        (NegativeBinomialLogLink(alpha=0.25), rng.integers(0, 10, size=25).astype(np.float64), theta),
        (TweedieLogLink(power=1.5), np.where(rng.uniform(size=25) < 0.3, 0.0, rng.gamma(2.0, 1.0, size=25)), theta),
        (TweedieLogLink(power=1.2), np.where(rng.uniform(size=25) < 0.3, 0.0, rng.gamma(2.0, 1.0, size=25)), theta),
        (TweedieLogLink(power=1.8), np.where(rng.uniform(size=25) < 0.3, 0.0, rng.gamma(2.0, 1.0, size=25)), theta),
    ]


@pytest.mark.parametrize(("loss", "y", "theta"), _all_loss_cases())
def test_grad_matches_finite_differences_and_is_convex(loss: LossFunction, y: np.ndarray, theta: np.ndarray) -> None:
    """Analytical grad matches central differences of neg_loglik and second derivative is positive."""
    rng = np.random.default_rng(1)
    weights = rng.uniform(0.2, 3.0, size=len(y))
    eps = 1e-6

    grad = loss.grad(y, theta)
    assert grad.shape == theta.shape
    assert np.all(np.isfinite(grad))

    for w in (None, weights):
        w_norm = np.full(len(y), 1.0 / len(y)) if w is None else w / np.sum(w)
        num_grad = np.empty_like(theta)
        num_hess_diag = np.empty_like(theta)
        f0 = loss.neg_loglik(y, theta, sample_weight=w)
        for i in range(len(theta)):
            tp = theta.copy()
            tm = theta.copy()
            tp[i] += eps
            tm[i] -= eps
            fp = loss.neg_loglik(y, tp, sample_weight=w)
            fm = loss.neg_loglik(y, tm, sample_weight=w)
            num_grad[i] = (fp - fm) / (2.0 * eps)
            num_hess_diag[i] = (fp - 2.0 * f0 + fm) / (eps**2)

        np.testing.assert_allclose(w_norm * grad, num_grad, rtol=1e-5, atol=1e-6)
        assert np.all(num_hess_diag > 0.0)


@pytest.mark.parametrize(("loss", "y", "_theta"), _all_loss_cases())
def test_null_intercept_matches_numeric_minimizer(loss: LossFunction, y: np.ndarray, _theta: np.ndarray) -> None:
    """Closed-form null_intercept agrees with the generic scalar minimizer and zeros the gradient."""
    rng = np.random.default_rng(2)
    weights = rng.uniform(0.5, 4.0, size=len(y))

    for w in (None, weights):
        b_closed = loss.null_intercept(y, sample_weight=w)
        b_numeric = LossFunction.null_intercept(loss, y, sample_weight=w)
        np.testing.assert_allclose(b_closed, b_numeric, rtol=1e-5, atol=1e-5)

        r0 = loss.grad(y, np.full(len(y), b_closed, dtype=np.float64))
        weighted_grad = float(np.mean(r0)) if w is None else float(np.average(r0, weights=w))
        np.testing.assert_allclose(weighted_grad, 0.0, atol=1e-8)


def test_null_intercept_boundary_targets_stay_finite() -> None:
    """Boundary targets (all-zero counts or pure binary labels) yield finite null intercepts."""
    zeros = np.zeros(10, dtype=np.float64)
    ones = np.ones(10, dtype=np.float64)

    for loss in (PoissonLogLink(), NegativeBinomialLogLink(), TweedieLogLink()):
        b0 = loss.null_intercept(zeros)
        assert np.isfinite(b0)
        assert loss.mu(np.array([b0]))[0] < 1e-10

    binom = BinomialLogitLink()
    b_zero = binom.null_intercept(zeros)
    b_one = binom.null_intercept(ones)
    assert np.isfinite(b_zero) and b_zero < -20.0
    assert np.isfinite(b_one) and b_one > 20.0


def test_numerical_stability_extreme_theta() -> None:
    """Overflow-safe losses stay finite and warning-free at extreme linear predictors."""
    extreme_theta = np.array([-1000.0, -50.0, 0.0, 50.0, 1000.0])

    binom = BinomialLogitLink()
    y_bin = np.array([0.0, 1.0, 0.5, 0.0, 1.0])
    assert np.isfinite(binom.neg_loglik(y_bin, extreme_theta))
    assert np.all(np.isfinite(binom.grad(y_bin, extreme_theta)))
    assert np.all(np.isfinite(binom.mu(extreme_theta)))

    nb = NegativeBinomialLogLink(alpha=0.5)
    y_cnt = np.array([0.0, 3.0, 1.0, 0.0, 5.0])
    assert np.isfinite(nb.neg_loglik(y_cnt, extreme_theta))
    assert np.all(np.isfinite(nb.grad(y_cnt, extreme_theta)))

    # Tweedie with y = 0 at very negative theta must not trigger 0 * inf -> NaN
    tweedie = TweedieLogLink(power=1.5)
    y_zero = np.zeros(3, dtype=np.float64)
    neg_theta = np.array([-2000.0, -500.0, -10.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        val = tweedie.neg_loglik(y_zero, neg_theta)
        grad = tweedie.grad(y_zero, neg_theta)
    assert np.isfinite(val)
    assert np.all(np.isfinite(grad))


def test_loss_parameter_and_domain_validation() -> None:
    """Loss constructors validate hyperparameters and validate_y enforces target domains."""
    for bad in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="nu"):
            GammaLogLink(nu=bad)
        with pytest.raises(ValueError, match="alpha"):
            NegativeBinomialLogLink(alpha=bad)

    for bad_power in (0.0, 0.5, 1.0, 2.0, 3.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="power"):
            TweedieLogLink(power=bad_power)

    # Gaussian accepts any real y
    GaussianIdentityLink().validate_y(np.array([-10.0, 0.0, 5.5]))

    # Gamma requires strictly positive y
    GammaLogLink().validate_y(np.array([1e-6, 2.0]))
    with pytest.raises(ValueError, match="requires strictly positive y"):
        GammaLogLink().validate_y(np.array([0.0, 1.0]))

    # Poisson, NegativeBinomial, Tweedie allow y == 0 and reject y < 0
    for loss in (PoissonLogLink(), NegativeBinomialLogLink(), TweedieLogLink()):
        loss.validate_y(np.array([0.0, 1.5, 4.0]))
        with pytest.raises(ValueError, match="requires non-negative y"):
            loss.validate_y(np.array([-0.1, 1.0]))

    # Binomial requires y in [0, 1]
    BinomialLogitLink().validate_y(np.array([0.0, 0.25, 1.0]))
    with pytest.raises(ValueError, match=r"requires y in \[0, 1\]"):
        BinomialLogitLink().validate_y(np.array([-0.01, 0.5]))
    with pytest.raises(ValueError, match=r"requires y in \[0, 1\]"):
        BinomialLogitLink().validate_y(np.array([0.5, 1.01]))


def test_estimator_tags_and_custom_loss_cloning() -> None:
    """Sklearn tags reflect each loss's domain and custom LossFunction instances clone cleanly."""
    assert not TrendFilterRegressor(loss="gaussian").__sklearn_tags__().target_tags.positive_only
    assert not TrendFilterRegressor(loss="binomial").__sklearn_tags__().target_tags.positive_only
    for name in ("gamma", "poisson", "negative_binomial", "tweedie"):
        assert TrendFilterRegressor(loss=name).__sklearn_tags__().target_tags.positive_only

    custom_tweedie = TweedieLogLink(power=1.3)
    est = TrendFilterRegressor(loss=custom_tweedie)
    assert est.__sklearn_tags__().target_tags.positive_only
    cloned = clone(est)
    assert isinstance(cloned.loss, TweedieLogLink)
    assert cloned.loss.power == 1.3
    assert cloned.loss is not custom_tweedie


def test_all_registered_losses_exported() -> None:
    """Every registered loss family in LOSSES is instantiated cleanly with default parameters."""
    expected = {"gaussian", "poisson", "binomial", "gamma", "negative_binomial", "tweedie"}
    assert set(LOSSES) == expected
    for cls in LOSSES.values():
        assert isinstance(cls(), LossFunction)


def test_fit_gaussian_recovers_additive_signal() -> None:
    """Gaussian identity-link model recovers unconstrained additive signal including negative y."""
    rng = np.random.default_rng(100)
    X = rng.uniform(-2.0, 2.0, size=(300, 3))
    mu = -1.5 + 2.0 * np.abs(X[:, 0]) + np.sin(2.0 * X[:, 1])
    y = mu + rng.normal(0.0, 0.3, size=len(X))

    model = TrendFilterRegressor(k=1, lam=0.05, loss="gaussian").fit(X, y)
    preds = model.predict(X)
    np.testing.assert_allclose(preds, model.predict_linear(X))
    assert 1.0 - np.var(preds - mu) / np.var(mu) > 0.9

    norms = np.linalg.norm(model.predict_components(X), axis=0)
    assert norms[2] < 0.3 * norms[:2].min()


def test_fit_poisson_recovers_count_signal() -> None:
    """Poisson log-link model fits count data (including zeros) and recovers true rate."""
    rng = np.random.default_rng(101)
    X = rng.uniform(-2.0, 2.0, size=(350, 3))
    mu = np.exp(0.3 + 0.7 * np.abs(X[:, 0]) + 0.5 * np.sin(2.0 * X[:, 1]))
    y = rng.poisson(mu).astype(np.float64)
    assert np.any(y == 0)

    model = TrendFilterRegressor(k=1, lam=0.05, loss="poisson").fit(X, y)
    preds = model.predict(X)
    assert np.all(preds > 0)
    assert 1.0 - np.var(preds - mu) / np.var(mu) > 0.85


def test_fit_binomial_binary_and_weighted_proportions() -> None:
    """Binomial logit-link model handles both binary labels and weighted trial proportions."""
    rng = np.random.default_rng(102)
    X = rng.uniform(-2.0, 2.0, size=(400, 3))
    eta = -0.3 + 1.5 * np.abs(X[:, 0]) - 1.2 * np.sin(1.5 * X[:, 1])
    p = 1.0 / (1.0 + np.exp(-eta))
    y_bin = rng.binomial(1, p).astype(np.float64)

    model_bin = TrendFilterRegressor(k=1, lam=0.02, loss="binomial").fit(X, y_bin)
    preds_bin = model_bin.predict(X)
    assert np.all((preds_bin > 0.0) & (preds_bin < 1.0))
    assert np.corrcoef(preds_bin, p)[0, 1] > 0.85

    # Grouped binomial: k successes out of n_trials passed via sample_weight
    n_trials = rng.integers(5, 30, size=len(X)).astype(np.float64)
    y_prop = rng.binomial(n_trials.astype(int), p) / n_trials
    model_prop = TrendFilterRegressor(k=1, lam=0.02, loss="binomial").fit(X, y_prop, sample_weight=n_trials)
    preds_prop = model_prop.predict(X)
    assert 1.0 - np.var(preds_prop - p) / np.var(p) > 0.85


def test_fit_negative_binomial_recovers_overdispersed_counts() -> None:
    """Negative binomial log-link model fits overdispersed counts by name and custom alpha."""
    rng = np.random.default_rng(103)
    X = rng.uniform(-2.0, 2.0, size=(350, 3))
    mu = np.exp(0.4 + 0.8 * np.abs(X[:, 0]) + 0.5 * np.sin(2.0 * X[:, 1]))
    alpha = 0.5
    r = 1.0 / alpha
    # Gamma-Poisson mixture representation of NB2(mu, alpha)
    rate = rng.gamma(shape=r, scale=mu / r)
    y = rng.poisson(rate).astype(np.float64)
    assert np.any(y == 0)

    model_default = TrendFilterRegressor(k=1, lam=0.05, loss="negative_binomial").fit(X, y)
    assert np.corrcoef(model_default.predict(X), mu)[0, 1] > 0.85

    model_custom = TrendFilterRegressor(k=1, lam=0.05, loss=NegativeBinomialLogLink(alpha=alpha)).fit(X, y)
    assert 1.0 - np.var(model_custom.predict(X) - mu) / np.var(mu) > 0.8


def test_fit_tweedie_recovers_compound_poisson_gamma() -> None:
    """Tweedie log-link model fits zero-inflated continuous outcomes by name and custom power."""
    rng = np.random.default_rng(104)
    X = rng.uniform(-2.0, 2.0, size=(400, 3))
    mu = np.exp(0.5 + 0.7 * np.abs(X[:, 0]) + 0.5 * np.sin(2.0 * X[:, 1]))
    power = 1.5
    phi = 0.5
    # Compound Poisson-Gamma simulation: N ~ Poisson(lam_p), Y = sum_{i=1}^N Gamma(alpha_g, beta_g)
    lam_p = mu ** (2.0 - power) / (phi * (2.0 - power))
    alpha_g = (2.0 - power) / (power - 1.0)
    scale_g = phi * (power - 1.0) * (mu ** (power - 1.0))
    n_claims = rng.poisson(lam_p)
    y = np.array([rng.gamma(alpha_g * n_c, scale_g[i]) if n_c > 0 else 0.0 for i, n_c in enumerate(n_claims)])
    assert np.any(y == 0)

    model = TrendFilterRegressor(k=1, lam=0.05, loss="tweedie").fit(X, y)
    assert np.corrcoef(model.predict(X), mu)[0, 1] > 0.85

    model_custom = TrendFilterRegressor(k=1, lam=0.05, loss=TweedieLogLink(power=1.3)).fit(X, y)
    assert np.all(np.isfinite(model_custom.predict(X)))
    assert np.all(model_custom.predict(X) > 0)


def test_cv_supports_new_losses_and_custom_instances() -> None:
    """TrendFilterRegressorCV works with both new string loss names and custom LossFunction instances."""
    rng = np.random.default_rng(105)
    X = rng.uniform(-2.0, 2.0, size=(200, 2))
    mu = -1.0 + np.abs(X[:, 0]) + 0.5 * X[:, 1]
    y = mu + rng.normal(0.0, 0.2, size=len(X))

    cv_gauss = TrendFilterRegressorCV(k=1, n_lams=5, cv=3, loss="gaussian", max_iter=50).fit(X, y)
    assert 1.0 - np.var(cv_gauss.predict(X) - mu) / np.var(mu) > 0.85

    y_pos = np.exp(0.2 + 0.5 * np.abs(X[:, 0])) * rng.gamma(shape=10.0, scale=0.1, size=len(X))
    cv_tweedie = TrendFilterRegressorCV(k=1, n_lams=4, cv=3, loss=TweedieLogLink(power=1.4), max_iter=30).fit(X, y_pos)
    assert np.all(np.isfinite(cv_tweedie.predict(X)))
    assert np.all(cv_tweedie.predict(X) > 0)
