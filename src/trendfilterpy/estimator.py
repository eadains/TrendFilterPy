import warnings
from numbers import Integral, Real
from typing import Literal, Self

import numpy as np
import numpy.typing as npt
from sklearn.base import BaseEstimator, RegressorMixin, _fit_context
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils import Tags
from sklearn.utils._param_validation import Interval, StrOptions
from sklearn.utils.validation import check_is_fitted, validate_data

from trendfilterpy.losses import GammaLogLink, LossFunction
from trendfilterpy.solvers import gsam
from trendfilterpy.structs import FittedData, VariableData

LossName = Literal["gamma"]

LOSSES: dict[str, type[LossFunction]] = {"gamma": GammaLogLink}


class TrendFilterRegressor(RegressorMixin, BaseEstimator):
    """Additive trend filtering regressor.

    Fits an additive model where each input variable contributes a univariate trend filtered
    component, so the linear predictor is the sum of an intercept and one piecewise polynomial
    function per feature. Components are fit jointly under the chosen likelihood by the block
    proximal gradient algorithm of "Generalized Sparse Additive Models" Haris, Simon, Shojaie (2019),
    with each univariate fit solved by the ADMM trend filtering algorithm of "Fast and Flexible ADMM
    Algorithms for Trend Filtering" Ramdas, Tibshirani (2016).

    The regularization is a group penalty, so large enough values of ``lam`` shrink whole components
    to exactly zero and the model performs variable selection.

    Parameters
    ----------
    k : int, default=1
        Order of the trend filter. 0 gives piecewise constant components, 1 piecewise linear, 2
        piecewise quadratic, etc. Must be >= 0.
    lam : float, default=0.1
        Regularization parameter. Must be > 0.
    loss : {"gamma"}, default="gamma"
        Likelihood under which the model is fit. "gamma" is the gamma family with a log link and
        requires strictly positive ``y``.
    max_iter : int, default=200
        Maximum number of block proximal gradient iterations.
    tol : float, default=1e-6
        Convergence tolerance on the root mean squared change in the fitted values between
        iterations.
    t0 : float, default=1.0
        Initial step size for each iteration's line search.

    Attributes
    ----------
    intercept_ : float
        Fitted intercept term of the linear predictor.
    components_ : list[FittedData]
        Fitted component for each input feature, in column order.
    loss_ : LossFunction
        Loss function instance resolved from the ``loss`` parameter.
    n_iter_ : int
        Number of iterations run by the solver.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when the input has string feature names.

    Examples
    --------
    >>> import numpy as np
    >>> from trendfilterpy import TrendFilterRegressor
    >>> rng = np.random.default_rng(0)
    >>> X = rng.uniform(-2, 2, size=(200, 2))
    >>> y = rng.gamma(shape=10, scale=np.exp(np.sin(X[:, 0]) + 0.5 * X[:, 1]) / 10)
    >>> model = TrendFilterRegressor(k=1, lam=0.01).fit(X, y)
    >>> preds = model.predict(X)
    """

    intercept_: float
    components_: list[FittedData]
    loss_: LossFunction
    n_iter_: int
    n_features_in_: int
    feature_names_in_: npt.NDArray[np.str_]

    _parameter_constraints: dict = {
        "k": [Interval(Integral, 0, None, closed="left")],
        # lam = 0 makes the ADMM penalty parameter zero, which the fused lasso solve cannot handle
        "lam": [Interval(Real, 0, None, closed="neither")],
        "loss": [StrOptions(set(LOSSES))],
        "max_iter": [Interval(Integral, 1, None, closed="left")],
        "tol": [Interval(Real, 0, None, closed="neither")],
        "t0": [Interval(Real, 0, None, closed="neither")],
    }

    def __init__(
        self,
        k: int = 1,
        lam: float = 0.1,
        loss: LossName = "gamma",
        max_iter: int = 200,
        tol: float = 1e-6,
        t0: float = 1.0,
    ) -> None:
        self.k = k
        self.lam = lam
        self.loss = loss
        self.max_iter = max_iter
        self.tol = tol
        self.t0 = t0

    def __sklearn_tags__(self) -> Tags:
        """Declare estimator capabilities to scikit-learn.

        Returns
        -------
        sklearn.utils.Tags
            Tags describing the estimator's input and target requirements
        """
        tags = super().__sklearn_tags__()
        # Tags are read on unfitted instances and before parameter validation, so an unrecognized
        # loss name must not raise here. Invalid values are rejected by fit instead.
        loss_cls = LOSSES.get(self.loss) if isinstance(self.loss, str) else None
        tags.target_tags.positive_only = loss_cls is not None and loss_cls.requires_positive_y
        tags.input_tags.sparse = False
        return tags

    @_fit_context(prefer_skip_nested_validation=True)
    def fit(self, X: npt.ArrayLike, y: npt.ArrayLike) -> Self:
        """Fit the additive trend filtering model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data. Each column is fit with its own trend filtered component and must hold
            at least k + 2 distinct values.
        y : array-like of shape (n_samples,)
            Target values. Must be strictly positive for likelihoods that require it, such as the
            gamma loss.

        Returns
        -------
        TrendFilterRegressor
            Fitted estimator
        """
        # The kth order difference matrices need at least k + 2 points to have any rows
        X, y = validate_data(self, X, y, dtype=np.float64, y_numeric=True, ensure_min_samples=self.k + 2)

        loss = LOSSES[self.loss]()
        if loss.requires_positive_y and np.any(y <= 0):
            raise ValueError(
                f"The {self.loss} loss requires strictly positive y, but y ranges from {np.min(y)} to {np.max(y)}."
            )

        var_data = []
        for j in range(X.shape[1]):
            data = VariableData.from_vals(X[:, j])
            n_unique = len(data.unique_vals)
            if n_unique < self.k + 2:
                feature_label = (
                    f"Feature {j} ({self.feature_names_in_[j]!r})"
                    if hasattr(self, "feature_names_in_")
                    else f"Feature {j}"
                )
                raise ValueError(
                    f"{feature_label} has {n_unique} distinct values but an order {self.k} trend filter "
                    f"requires at least {self.k + 2}. Drop the feature or lower k."
                )
            var_data.append(data)

        self.intercept_, self.components_, self.n_iter_, converged = gsam(
            var_data, y, k=self.k, lam=self.lam, loss=loss, max_iter=self.max_iter, tol=self.tol, t0=self.t0
        )
        self.loss_ = loss

        if not converged:
            warnings.warn(
                f"Solver did not converge within max_iter={self.max_iter}. Increase max_iter or loosen tol.",
                ConvergenceWarning,
                stacklevel=2,
            )
        return self

    def predict_components(self, X: npt.ArrayLike) -> npt.NDArray:
        """Evaluate each fitted component separately.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Points to evaluate at

        Returns
        -------
        npt.NDArray
            Array of shape (n_samples, n_features) whose column j holds the fitted component for
            feature j evaluated at every row of X. Components sum to zero over the training data,
            so a column that is identically zero was dropped by the regularization.
        """
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        return np.column_stack([component.predict(X[:, j]) for j, component in enumerate(self.components_)])

    def predict_linear(self, X: npt.ArrayLike) -> npt.NDArray:
        """Evaluate the linear predictor, the additive fit on the link scale.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Points to evaluate at

        Returns
        -------
        npt.NDArray
            Array of shape (n_samples,) holding the intercept plus the sum of every component
        """
        # Checked here too because the fitted attributes below are dereferenced before the
        # validation inside predict_components would run
        check_is_fitted(self)
        return self.intercept_ + self.predict_components(X).sum(axis=1)

    def predict(self, X: npt.ArrayLike) -> npt.NDArray:
        """Predict the mean response.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Points to predict at

        Returns
        -------
        npt.NDArray
            Array of shape (n_samples,) holding the mean response, which for the gamma loss is the
            exponential of the linear predictor
        """
        check_is_fitted(self)
        return self.loss_.mu(self.predict_linear(X))


__all__ = ["LOSSES", "LossName", "TrendFilterRegressor"]
