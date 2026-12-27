from abc import ABC, abstractmethod

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit

_BOUNDARY_EPS = 1e-12


def _weighted_mean(values: npt.NDArray, sample_weight: npt.NDArray | None = None) -> float:
    """Compute the unweighted or weighted mean of ``values`` as a Python float."""
    if sample_weight is None:
        return float(np.mean(values))
    return float(np.average(values, weights=sample_weight))


class LossFunction(ABC):
    """Abstract base class for convex, differentiable GLM negative log-likelihoods.

    Subclasses define an exponential family distribution paired with a link function whose
    negative log-likelihood is convex and differentiable over unconstrained linear predictors
    ``theta in R``.
    """

    #: Whether the likelihood is only defined for strictly positive outcome values (y > 0)
    requires_positive_y: bool = False
    #: Whether the likelihood is only defined for non-negative outcome values (y >= 0)
    requires_non_negative_y: bool = False

    @abstractmethod
    def mu(self, theta: npt.NDArray) -> npt.NDArray:
        """Apply the inverse link function to map linear predictors to mean responses.

        Parameters
        ----------
        theta : npt.NDArray
            Linear predictor values on the link scale

        Returns
        -------
        npt.NDArray
            Predicted mean responses on the outcome scale
        """

    @abstractmethod
    def neg_loglik(self, y: npt.NDArray, theta: npt.NDArray, sample_weight: npt.NDArray | None = None) -> float:
        """Evaluate the (weighted) mean negative log-likelihood up to constants independent of ``theta``.

        Parameters
        ----------
        y : npt.NDArray
            Observed outcome values
        theta : npt.NDArray
            Linear predictor values
        sample_weight : npt.NDArray | None, default=None
            Optional non-negative observation weights

        Returns
        -------
        float
            Mean negative log-likelihood
        """

    @abstractmethod
    def grad(self, y: npt.NDArray, theta: npt.NDArray) -> npt.NDArray:
        """Evaluate the elementwise gradient of the per-sample negative log-likelihood with respect to ``theta``.

        Parameters
        ----------
        y : npt.NDArray
            Observed outcome values
        theta : npt.NDArray
            Linear predictor values

        Returns
        -------
        npt.NDArray
            Elementwise gradient ``d(-l(y_i, theta_i)) / d(theta_i)``
        """

    def validate_y(self, y: npt.NDArray) -> None:
        """Validate that target values lie in the valid domain of the likelihood.

        Parameters
        ----------
        y : npt.NDArray
            Target values

        Raises
        ------
        ValueError
            If any value in ``y`` lies outside the domain of the likelihood
        """
        if self.requires_positive_y and np.any(y <= 0):
            raise ValueError(
                f"{type(self).__name__} requires strictly positive y, but y ranges from {np.min(y)} to {np.max(y)}."
            )
        if self.requires_non_negative_y and np.any(y < 0):
            raise ValueError(
                f"{type(self).__name__} requires non-negative y, but y ranges from {np.min(y)} to {np.max(y)}."
            )

    def null_intercept(self, y: npt.NDArray, sample_weight: npt.NDArray | None = None) -> float:
        """Compute the intercept minimizing the loss for an intercept-only model.

        Parameters
        ----------
        y : npt.NDArray
            Target values
        sample_weight : npt.NDArray | None, default=None
            Optional non-negative observation weights

        Returns
        -------
        float
            Optimal intercept on the linear predictor scale
        """
        n = len(y)
        res = minimize_scalar(lambda b: float(self.neg_loglik(y, np.full(n, b), sample_weight=sample_weight)))
        return float(res.x)


class GaussianIdentityLink(LossFunction):
    """Gaussian (normal) family with the canonical identity link.

    Suitable for unconstrained continuous outcomes ``y in R``. Minimizes half the mean squared
    error ``0.5 * (y - theta) ** 2``.
    """

    def mu(self, theta: npt.NDArray) -> npt.NDArray:
        """Return the identity inverse link ``mu = theta``."""
        return np.asarray(theta, dtype=np.float64)

    def neg_loglik(self, y: npt.NDArray, theta: npt.NDArray, sample_weight: npt.NDArray | None = None) -> float:
        """Compute half the (weighted) mean squared error ``0.5 * mean((y - theta) ** 2)``."""
        losses = 0.5 * (y - theta) ** 2
        return _weighted_mean(losses, sample_weight)

    def grad(self, y: npt.NDArray, theta: npt.NDArray) -> npt.NDArray:
        """Compute the gradient ``theta - y``."""
        return np.asarray(theta - y, dtype=np.float64)

    def null_intercept(self, y: npt.NDArray, sample_weight: npt.NDArray | None = None) -> float:
        """Compute the closed-form intercept ``weighted_mean(y)``."""
        return _weighted_mean(y, sample_weight)


class PoissonLogLink(LossFunction):
    """Poisson family with the canonical log link.

    Suitable for non-negative count or rate outcomes ``y >= 0``. Minimizes the mean negative
    log-likelihood ``exp(theta) - y * theta`` (up to constants independent of ``theta``).
    """

    requires_non_negative_y = True

    def mu(self, theta: npt.NDArray) -> npt.NDArray:
        """Return the inverse log link ``mu = exp(theta)``."""
        return np.exp(theta)

    def neg_loglik(self, y: npt.NDArray, theta: npt.NDArray, sample_weight: npt.NDArray | None = None) -> float:
        """Compute the (weighted) mean Poisson negative log-likelihood ``mean(exp(theta) - y * theta)``."""
        with np.errstate(over="ignore"):
            losses = np.exp(theta) - y * theta
        return _weighted_mean(losses, sample_weight)

    def grad(self, y: npt.NDArray, theta: npt.NDArray) -> npt.NDArray:
        """Compute the gradient ``exp(theta) - y``."""
        return np.exp(theta) - y

    def null_intercept(self, y: npt.NDArray, sample_weight: npt.NDArray | None = None) -> float:
        """Compute the closed-form intercept ``log(weighted_mean(y))``."""
        y_bar = _weighted_mean(y, sample_weight)
        return float(np.log(max(y_bar, _BOUNDARY_EPS)))


class BinomialLogitLink(LossFunction):
    """Binomial / Bernoulli family with the canonical logit link.

    Suitable for binary outcomes ``y in {0, 1}`` or observed proportions ``y in [0, 1]`` (with
    trial counts passed via ``sample_weight``). Minimizes the mean logistic negative
    log-likelihood ``log(1 + exp(theta)) - y * theta``.
    """

    def validate_y(self, y: npt.NDArray) -> None:
        """Validate that all target values lie in ``[0, 1]``."""
        if np.any((y < 0) | (y > 1)):
            raise ValueError(
                f"{type(self).__name__} requires y in [0, 1], but y ranges from {np.min(y)} to {np.max(y)}."
            )

    def mu(self, theta: npt.NDArray) -> npt.NDArray:
        """Return the inverse logit (sigmoid) link ``mu = 1 / (1 + exp(-theta))``."""
        return np.asarray(expit(theta), dtype=np.float64)

    def neg_loglik(self, y: npt.NDArray, theta: npt.NDArray, sample_weight: npt.NDArray | None = None) -> float:
        """Compute the (weighted) mean logistic negative log-likelihood."""
        losses = np.logaddexp(0.0, theta) - y * theta
        return _weighted_mean(losses, sample_weight)

    def grad(self, y: npt.NDArray, theta: npt.NDArray) -> npt.NDArray:
        """Compute the gradient ``expit(theta) - y``."""
        return np.asarray(expit(theta) - y, dtype=np.float64)

    def null_intercept(self, y: npt.NDArray, sample_weight: npt.NDArray | None = None) -> float:
        """Compute the closed-form intercept ``logit(weighted_mean(y))``."""
        y_bar = float(np.clip(_weighted_mean(y, sample_weight), _BOUNDARY_EPS, 1.0 - _BOUNDARY_EPS))
        return float(logit(y_bar))


class GammaLogLink(LossFunction):
    """Gamma family with log link.

    Suitable for strictly positive continuous outcomes ``y > 0``. Setting ``nu = 1.0`` corresponds
    to the exponential distribution.

    Parameters
    ----------
    nu : float, default=1.0
        Positive shape parameter (acts as a constant scale factor on the loss and gradient).
    """

    requires_positive_y = True

    def __init__(self, nu: float = 1.0) -> None:
        if not np.isfinite(nu) or nu <= 0.0:
            raise ValueError(f"nu must be finite and strictly positive, got {nu}.")
        self.nu = float(nu)

    def mu(self, theta: npt.NDArray) -> npt.NDArray:
        """Return the inverse log link ``mu = exp(theta)``."""
        return np.exp(theta)

    def neg_loglik(self, y: npt.NDArray, theta: npt.NDArray, sample_weight: npt.NDArray | None = None) -> float:
        """Compute the (weighted) mean Gamma negative log-likelihood ``nu * mean(theta + y * exp(-theta))``."""
        with np.errstate(over="ignore"):
            losses = theta + y * np.exp(-theta)
        return self.nu * _weighted_mean(losses, sample_weight)

    def grad(self, y: npt.NDArray, theta: npt.NDArray) -> npt.NDArray:
        """Compute the gradient ``nu * (1 - y * exp(-theta))``."""
        return self.nu * (1.0 - y * np.exp(-theta))

    def null_intercept(self, y: npt.NDArray, sample_weight: npt.NDArray | None = None) -> float:
        """Compute the closed-form intercept ``log(weighted_mean(y))``."""
        return float(np.log(_weighted_mean(y, sample_weight)))


class NegativeBinomialLogLink(LossFunction):
    """Negative binomial (NB2) family with log link and fixed dispersion parameter.

    Suitable for overdispersed non-negative count outcomes ``y >= 0`` with variance function
    ``Var(y) = mu + alpha * mu ** 2``. Setting ``alpha = 1.0`` corresponds to the geometric
    distribution, and ``alpha -> 0+`` recovers the Poisson log-link likelihood.

    Parameters
    ----------
    alpha : float, default=1.0
        Strictly positive overdispersion parameter ``alpha = 1 / r``.
    """

    requires_non_negative_y = True

    def __init__(self, alpha: float = 1.0) -> None:
        if not np.isfinite(alpha) or alpha <= 0.0:
            raise ValueError(f"alpha must be finite and strictly positive, got {alpha}.")
        self.alpha = float(alpha)

    def mu(self, theta: npt.NDArray) -> npt.NDArray:
        """Return the inverse log link ``mu = exp(theta)``."""
        return np.exp(theta)

    def neg_loglik(self, y: npt.NDArray, theta: npt.NDArray, sample_weight: npt.NDArray | None = None) -> float:
        """Compute the (weighted) mean negative binomial negative log-likelihood."""
        z = theta + np.log(self.alpha)
        losses = (y + 1.0 / self.alpha) * np.logaddexp(0.0, z) - y * theta
        return _weighted_mean(losses, sample_weight)

    def grad(self, y: npt.NDArray, theta: npt.NDArray) -> npt.NDArray:
        """Compute the gradient ``(exp(theta) - y) / (1 + alpha * exp(theta))`` in overflow-safe form."""
        z = theta + np.log(self.alpha)
        return np.asarray((1.0 / self.alpha) * expit(z) - y * expit(-z), dtype=np.float64)

    def null_intercept(self, y: npt.NDArray, sample_weight: npt.NDArray | None = None) -> float:
        """Compute the closed-form intercept ``log(weighted_mean(y))``."""
        y_bar = _weighted_mean(y, sample_weight)
        return float(np.log(max(y_bar, _BOUNDARY_EPS)))


class TweedieLogLink(LossFunction):
    """Compound Poisson-Gamma Tweedie family with log link.

    Suitable for zero-inflated non-negative continuous outcomes ``y >= 0`` with variance function
    ``Var(y) = phi * mu ** power``. Restricts ``power`` to ``(1, 2)``, the open interval on which
    the Tweedie log-link negative log-likelihood is strictly convex in ``theta`` (use
    :class:`PoissonLogLink` for ``power = 1`` and :class:`GammaLogLink` for ``power = 2``).

    Parameters
    ----------
    power : float, default=1.5
        Tweedie variance power strictly between 1 and 2.
    """

    requires_non_negative_y = True

    def __init__(self, power: float = 1.5) -> None:
        if not np.isfinite(power) or not (1.0 < power < 2.0):
            raise ValueError(
                f"power must be strictly between 1 and 2 for a convex Tweedie log-link loss, got {power}. "
                "Use PoissonLogLink for power=1 or GammaLogLink for power=2."
            )
        self.power = float(power)

    def mu(self, theta: npt.NDArray) -> npt.NDArray:
        """Return the inverse log link ``mu = exp(theta)``."""
        return np.exp(theta)

    def neg_loglik(self, y: npt.NDArray, theta: npt.NDArray, sample_weight: npt.NDArray | None = None) -> float:
        """Compute the (weighted) mean Tweedie negative log-likelihood."""
        theta_arr = np.asarray(theta, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        term1 = np.zeros_like(theta_arr)
        pos = y_arr > 0
        with np.errstate(over="ignore"):
            if np.any(pos):
                term1[pos] = y_arr[pos] * np.exp((1.0 - self.power) * theta_arr[pos]) / (self.power - 1.0)
            losses = term1 + np.exp((2.0 - self.power) * theta_arr) / (2.0 - self.power)
        return _weighted_mean(losses, sample_weight)

    def grad(self, y: npt.NDArray, theta: npt.NDArray) -> npt.NDArray:
        """Compute the gradient ``exp((2 - power) * theta) - y * exp((1 - power) * theta)``."""
        theta_arr = np.asarray(theta, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        grad = np.exp((2.0 - self.power) * theta_arr)
        pos = y_arr > 0
        if np.any(pos):
            grad[pos] -= y_arr[pos] * np.exp((1.0 - self.power) * theta_arr[pos])
        return grad

    def null_intercept(self, y: npt.NDArray, sample_weight: npt.NDArray | None = None) -> float:
        """Compute the closed-form intercept ``log(weighted_mean(y))``."""
        y_bar = _weighted_mean(y, sample_weight)
        return float(np.log(max(y_bar, _BOUNDARY_EPS)))


__all__ = [
    "BinomialLogitLink",
    "GammaLogLink",
    "GaussianIdentityLink",
    "LossFunction",
    "NegativeBinomialLogLink",
    "PoissonLogLink",
    "TweedieLogLink",
]
