from abc import ABC, abstractmethod

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize_scalar


class LossFunction(ABC):
    #: Whether the likelihood is only defined for strictly positive outcome values
    requires_positive_y: bool = False

    @abstractmethod
    def mu(self, theta: npt.NDArray) -> npt.NDArray:
        pass

    @abstractmethod
    def neg_loglik(self, y: npt.NDArray, theta: npt.NDArray, sample_weight: npt.NDArray | None = None) -> npt.NDArray:
        pass

    @abstractmethod
    def grad(self, y: npt.NDArray, theta: npt.NDArray) -> npt.NDArray:
        pass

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


class GammaLogLink(LossFunction):
    """Gamma family, log link.  Requires y > 0.  nu = shape (constant scale on loss)."""

    requires_positive_y = True

    def __init__(self, nu: float = 1.0) -> None:
        self.nu = nu

    def mu(self, theta: npt.NDArray) -> npt.NDArray:  # mu = exp(theta)
        return np.exp(theta)

    def neg_loglik(
        self, y: npt.NDArray, theta: npt.NDArray, sample_weight: npt.NDArray | None = None
    ) -> npt.NDArray:  # (1/W) sum w_i * (-l(y_i, theta_i))
        losses = theta + y * np.exp(-theta)
        if sample_weight is None:
            return self.nu * np.mean(losses)
        return self.nu * np.average(losses, weights=sample_weight)

    def grad(self, y: npt.NDArray, theta: npt.NDArray) -> npt.NDArray:  # r_i = -l_dot(y_i, theta_i)
        return self.nu * (1.0 - y * np.exp(-theta))

    def null_intercept(self, y: npt.NDArray, sample_weight: npt.NDArray | None = None) -> float:
        """Compute the closed-form intercept log(weighted_mean(y)) for the gamma log-link model."""
        if sample_weight is None:
            return float(np.log(np.mean(y)))
        return float(np.log(np.average(y, weights=sample_weight)))
