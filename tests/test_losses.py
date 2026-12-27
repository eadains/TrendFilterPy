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
            tp, tm = theta.copy(), theta.copy()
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


def test_numerical_stability_and_boundary_targets() -> None:
    """Boundary targets yield finite null intercepts and extreme linear predictors stay finite/warning-free."""
    zeros = np.zeros(10, dtype=np.float64)
    ones = np.ones(10, dtype=np.float64)

    for loss in (PoissonLogLink(), NegativeBinomialLogLink(), TweedieLogLink()):
        b0 = loss.null_intercept(zeros)
        assert np.isfinite(b0) and loss.mu(np.array([b0]))[0] < 1e-10

    binom = BinomialLogitLink()
    assert np.isfinite(binom.null_intercept(zeros)) and binom.null_intercept(zeros) < -20.0
    assert np.isfinite(binom.null_intercept(ones)) and binom.null_intercept(ones) > 20.0

    extreme_theta = np.array([-1000.0, -50.0, 0.0, 50.0, 1000.0])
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
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        val = tweedie.neg_loglik(np.zeros(3), np.array([-2000.0, -500.0, -10.0]))
        grad = tweedie.grad(np.zeros(3), np.array([-2000.0, -500.0, -10.0]))
    assert np.isfinite(val) and np.all(np.isfinite(grad))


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

    GaussianIdentityLink().validate_y(np.array([-10.0, 0.0, 5.5]))
    GammaLogLink().validate_y(np.array([1e-6, 2.0]))
    with pytest.raises(ValueError, match="requires strictly positive y"):
        GammaLogLink().validate_y(np.array([0.0, 1.0]))

    for loss in (PoissonLogLink(), NegativeBinomialLogLink(), TweedieLogLink()):
        loss.validate_y(np.array([0.0, 1.5, 4.0]))
        with pytest.raises(ValueError, match="requires non-negative y"):
            loss.validate_y(np.array([-0.1, 1.0]))

    BinomialLogitLink().validate_y(np.array([0.0, 0.25, 1.0]))
    for bad_y in (np.array([-0.01, 0.5]), np.array([0.5, 1.01])):
        with pytest.raises(ValueError, match=r"requires y in \[0, 1\]"):
            BinomialLogitLink().validate_y(bad_y)


def test_registry_tags_and_custom_loss_cloning() -> None:
    """LOSSES registry, sklearn target tags, and custom LossFunction cloning behave as expected."""
    expected = {"gaussian", "poisson", "binomial", "gamma", "negative_binomial", "tweedie"}
    assert set(LOSSES) == expected
    for cls in LOSSES.values():
        assert isinstance(cls(), LossFunction)

    assert not TrendFilterRegressor(loss="gaussian").__sklearn_tags__().target_tags.positive_only
    assert not TrendFilterRegressor(loss="binomial").__sklearn_tags__().target_tags.positive_only
    for name in ("gamma", "poisson", "negative_binomial", "tweedie"):
        assert TrendFilterRegressor(loss=name).__sklearn_tags__().target_tags.positive_only

    custom_tweedie = TweedieLogLink(power=1.3)
    est = TrendFilterRegressor(loss=custom_tweedie)
    assert est.__sklearn_tags__().target_tags.positive_only
    cloned = clone(est)
    assert isinstance(cloned.loss, TweedieLogLink) and cloned.loss.power == 1.3 and cloned.loss is not custom_tweedie


def test_fit_non_gamma_families() -> None:
    """End-to-end signal recovery for Gaussian, Poisson, Binomial (binary & grouped), NB2, and Tweedie."""
    rng = np.random.default_rng(100)
    X = rng.uniform(-2.0, 2.0, size=(250, 3))
    f0 = np.abs(X[:, 0])
    f1 = np.sin(2.0 * X[:, 1])

    # Gaussian (unconstrained including negative y)
    mu_g = -1.5 + 2.0 * f0 + f1
    y_g = mu_g + rng.normal(0.0, 0.3, size=len(X))
    m_g = TrendFilterRegressor(k=1, lam=0.05, loss="gaussian").fit(X, y_g)
    np.testing.assert_allclose(m_g.predict(X), m_g.predict_linear(X))
    assert 1.0 - np.var(m_g.predict(X) - mu_g) / np.var(mu_g) > 0.9

    # Poisson (counts including zeros)
    mu_p = np.exp(0.3 + 0.7 * f0 + 0.5 * f1)
    y_p = rng.poisson(mu_p).astype(np.float64)
    assert np.any(y_p == 0)
    m_p = TrendFilterRegressor(k=1, lam=0.05, loss="poisson", max_iter=300).fit(X, y_p)
    assert np.all(m_p.predict(X) > 0) and 1.0 - np.var(m_p.predict(X) - mu_p) / np.var(mu_p) > 0.85

    # Binomial (binary labels + weighted trial proportions)
    p = 1.0 / (1.0 + np.exp(-(-0.3 + 1.5 * f0 - 1.2 * np.sin(1.5 * X[:, 1]))))
    y_bin = rng.binomial(1, p).astype(np.float64)
    m_bin = TrendFilterRegressor(k=1, lam=0.02, loss="binomial").fit(X, y_bin)
    preds_bin = m_bin.predict(X)
    assert np.all((preds_bin > 0.0) & (preds_bin < 1.0)) and np.corrcoef(preds_bin, p)[0, 1] > 0.8

    n_trials = rng.integers(5, 30, size=len(X)).astype(np.float64)
    y_prop = rng.binomial(n_trials.astype(int), p) / n_trials
    m_prop = TrendFilterRegressor(k=1, lam=0.02, loss="binomial").fit(X, y_prop, sample_weight=n_trials)
    assert 1.0 - np.var(m_prop.predict(X) - p) / np.var(p) > 0.85

    # Negative Binomial (overdispersed counts by name and custom alpha)
    mu_nb = np.exp(0.4 + 0.8 * f0 + 0.5 * f1)
    alpha = 0.5
    y_nb = rng.poisson(rng.gamma(shape=1.0 / alpha, scale=mu_nb * alpha)).astype(np.float64)
    assert np.any(y_nb == 0)
    m_nb = TrendFilterRegressor(k=1, lam=0.05, loss="negative_binomial").fit(X, y_nb)
    m_nb_custom = TrendFilterRegressor(k=1, lam=0.05, loss=NegativeBinomialLogLink(alpha=alpha)).fit(X, y_nb)
    assert np.corrcoef(m_nb.predict(X), mu_nb)[0, 1] > 0.85
    assert 1.0 - np.var(m_nb_custom.predict(X) - mu_nb) / np.var(mu_nb) > 0.75

    # Tweedie (zero-inflated continuous outcomes by name and custom power)
    mu_tw = np.exp(0.5 + 0.7 * f0 + 0.5 * f1)
    power, phi = 1.5, 0.5
    n_claims = rng.poisson(mu_tw ** (2.0 - power) / (phi * (2.0 - power)))
    alpha_g = (2.0 - power) / (power - 1.0)
    scale_g = phi * (power - 1.0) * (mu_tw ** (power - 1.0))
    y_tw = np.array([rng.gamma(alpha_g * nc, scale_g[i]) if nc > 0 else 0.0 for i, nc in enumerate(n_claims)])
    assert np.any(y_tw == 0)
    m_tw = TrendFilterRegressor(k=1, lam=0.05, loss="tweedie").fit(X, y_tw)
    m_tw_custom = TrendFilterRegressor(k=1, lam=0.05, loss=TweedieLogLink(power=1.3)).fit(X, y_tw)
    assert np.corrcoef(m_tw.predict(X), mu_tw)[0, 1] > 0.8
    assert np.all(np.isfinite(m_tw_custom.predict(X))) and np.all(m_tw_custom.predict(X) > 0)


def test_cv_supports_string_and_custom_loss_instances() -> None:
    """TrendFilterRegressorCV works with both non-default string loss names and custom LossFunction instances."""
    rng = np.random.default_rng(105)
    X = rng.uniform(-2.0, 2.0, size=(120, 2))
    mu = -1.0 + np.abs(X[:, 0]) + 0.5 * X[:, 1]
    y = mu + rng.normal(0.0, 0.2, size=len(X))

    cv_gauss = TrendFilterRegressorCV(k=1, n_lams=4, eps=1e-2, cv=3, loss="gaussian", max_iter=60).fit(X, y)
    assert 1.0 - np.var(cv_gauss.predict(X) - mu) / np.var(mu) > 0.85

    y_pos = np.exp(0.2 + 0.5 * np.abs(X[:, 0])) * rng.gamma(shape=10.0, scale=0.1, size=len(X))
    cv_tweedie = TrendFilterRegressorCV(k=1, n_lams=3, eps=1e-2, cv=3, loss=TweedieLogLink(power=1.4), max_iter=60).fit(
        X, y_pos
    )
    assert np.all(np.isfinite(cv_tweedie.predict(X))) and np.all(cv_tweedie.predict(X) > 0)
