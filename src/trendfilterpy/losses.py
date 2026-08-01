from abc import ABC, abstractmethod

import numpy as np
import numpy.typing as npt


class LossFunction(ABC):
    #: Whether the likelihood is only defined for strictly positive outcome values
    requires_positive_y: bool = False

    @abstractmethod
    def mu(self, theta: npt.NDArray) -> npt.NDArray:
        pass

    @abstractmethod
    def neg_loglik(self, y: npt.NDArray, theta: npt.NDArray) -> npt.NDArray:
        pass

    @abstractmethod
    def grad(self, y: npt.NDArray, theta: npt.NDArray) -> npt.NDArray:
        pass


class GammaLogLink(LossFunction):
    """Gamma family, log link.  Requires y > 0.  nu = shape (constant scale on loss)."""

    requires_positive_y = True

    def __init__(self, nu=1.0):
        self.nu = nu

    def mu(self, theta):  # mu = exp(theta)
        return np.exp(theta)

    def neg_loglik(self, y, theta):  # (1/n) sum -l(y_i, theta_i), up to constants
        return self.nu * np.mean(theta + y * np.exp(-theta))

    def grad(self, y, theta):  # r_i = -l_dot(y_i, theta_i)
        return self.nu * (1.0 - y * np.exp(-theta))
