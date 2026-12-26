import warnings
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Literal, Self

import numpy as np
import numpy.typing as npt
from sklearn.base import BaseEstimator, RegressorMixin, _fit_context
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import check_scoring
from sklearn.model_selection import BaseCrossValidator, check_cv
from sklearn.utils import Tags
from sklearn.utils._param_validation import Interval, StrOptions
from sklearn.utils.parallel import Parallel, delayed
from sklearn.utils.validation import _check_sample_weight, check_is_fitted, validate_data

from trendfilterpy.losses import (
    BinomialLogitLink,
    GammaLogLink,
    GaussianIdentityLink,
    LossFunction,
    NegativeBinomialLogLink,
    PoissonLogLink,
    TweedieLogLink,
)
from trendfilterpy.solvers import compute_lam_max, gsam, gsam_path
from trendfilterpy.structs import Dk, FittedData, VariableData

LossName = Literal["gaussian", "poisson", "binomial", "gamma", "negative_binomial", "tweedie"]
SelectionRule = Literal["min", "1se"]

LOSSES: dict[str, type[LossFunction]] = {
    "gaussian": GaussianIdentityLink,
    "poisson": PoissonLogLink,
    "binomial": BinomialLogitLink,
    "gamma": GammaLogLink,
    "negative_binomial": NegativeBinomialLogLink,
    "tweedie": TweedieLogLink,
}


@dataclass(frozen=True)
class CVLossCurve:
    """Data for plotting the cross-validation loss curve across ``lam`` values.

    All arrays are ordered by ascending ``lam``. Losses are negated CV scores (``-cv_scores_``),
    so for the default negative log-likelihood scorer ``mean_loss`` is the out-of-sample negative
    log-likelihood.

    Attributes
    ----------
    lams : npt.NDArray[np.float64]
        Candidate regularization values in ascending order, shape ``(n_lams,)``
    mean_loss : npt.NDArray[np.float64]
        Mean validation loss across CV folds, shape ``(n_lams,)``
    std_error : npt.NDArray[np.float64]
        Standard error of the validation loss across CV folds, shape ``(n_lams,)``
    fold_losses : npt.NDArray[np.float64]
        Per-fold validation losses, shape ``(n_splits, n_lams)``
    lam_min : float
        Regularization value minimizing ``mean_loss``
    lam_1se : float
        Largest ``lam`` whose ``mean_loss`` is within one standard error of ``min(mean_loss)``
    lam_selected : float
        Regularization value selected by the estimator's ``selection_rule`` (equals ``lam_``)
    """

    lams: npt.NDArray[np.float64]
    mean_loss: npt.NDArray[np.float64]
    std_error: npt.NDArray[np.float64]
    fold_losses: npt.NDArray[np.float64]
    lam_min: float
    lam_1se: float
    lam_selected: float


@dataclass(frozen=True)
class MarginalEffect:
    """Data for plotting the marginal fitted relationship for a single input variable.

    Evaluated at the sorted unique training values observed for the feature.

    Attributes
    ----------
    x : npt.NDArray[np.float64]
        Sorted unique observed values of the feature, shape ``(n_unique,)``
    component : npt.NDArray[np.float64]
        Fitted additive component on the link scale (centered over the training data),
        shape ``(n_unique,)``
    response : npt.NDArray[np.float64]
        Marginal predicted mean response ``loss_.mu(intercept_ + component)`` on the output scale,
        holding all other components at their zero mean, shape ``(n_unique,)``
    feature_name : str | None
        Name of the feature if fitted with feature names, otherwise ``None``
    """

    x: npt.NDArray[np.float64]
    component: npt.NDArray[np.float64]
    response: npt.NDArray[np.float64]
    feature_name: str | None = None


def _validate_sample_weight(
    sample_weight: npt.ArrayLike | float | None, X: npt.NDArray, k: int
) -> npt.NDArray[np.float64]:
    """Validate and normalize ``sample_weight`` to a 1D float64 array of non-negative weights."""
    sw = np.asarray(
        _check_sample_weight(sample_weight, X, dtype=np.float64, ensure_non_negative=True), dtype=np.float64
    )
    if not np.all(np.isfinite(sw)):
        raise ValueError("sample_weight must contain only finite values.")
    n_pos = int(np.count_nonzero(sw > 0))
    if n_pos == 0:
        raise ValueError("sample_weight must have a strictly positive sum.")
    if n_pos < k + 2:
        raise ValueError(
            f"Found {n_pos} samples with positive weight, but an order {k} trend filter requires at least {k + 2}."
        )
    return sw


def _validate_sample_weight(
    sample_weight: npt.ArrayLike | float | None, X: npt.NDArray, k: int
) -> npt.NDArray[np.float64]:
    """Validate and normalize ``sample_weight`` to a 1D float64 array of non-negative weights."""
    sw = np.asarray(
        _check_sample_weight(sample_weight, X, dtype=np.float64, ensure_non_negative=True), dtype=np.float64
    )
    if not np.all(np.isfinite(sw)):
        raise ValueError("sample_weight must contain only finite values.")
    n_pos = int(np.count_nonzero(sw > 0))
    if n_pos == 0:
        raise ValueError("sample_weight must have a strictly positive sum.")
    if n_pos < k + 2:
        raise ValueError(
            f"Found {n_pos} samples with positive weight, but an order {k} trend filter requires at least {k + 2}."
        )
    return sw


def _build_var_data(
    X: npt.NDArray,
    k: int,
    w: npt.NDArray | None = None,
    feature_names: npt.NDArray[np.str_] | None = None,
    context: str = "",
) -> list[VariableData]:
    """Construct ``VariableData`` for every column of ``X`` and validate uniqueness."""
    var_data: list[VariableData] = []
    for j in range(X.shape[1]):
        data = VariableData.from_vals(X[:, j], w=w)
        n_unique = len(data.unique_vals)
        if n_unique < k + 2:
            feature_label = f"Feature {j} ({feature_names[j]!r})" if feature_names is not None else f"Feature {j}"
            raise ValueError(
                f"{feature_label} has {n_unique} distinct values{context} but an order {k} trend filter "
                f"requires at least {k + 2}. Drop the feature or lower k."
            )
        var_data.append(data)
    return var_data


class _BaseTrendFilterRegressor(RegressorMixin, BaseEstimator):
    """Shared prediction, tagging, and validation logic for trend filtering regressors."""

    k: int
    loss: LossName | LossFunction
    intercept_: float
    components_: list[FittedData]
    loss_: LossFunction
    n_iter_: int
    n_features_in_: int
    feature_names_in_: npt.NDArray[np.str_]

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
        if isinstance(self.loss, LossFunction):
            tags.target_tags.positive_only = self.loss.requires_positive_y or self.loss.requires_non_negative_y
        elif isinstance(self.loss, str) and self.loss in LOSSES:
            loss_cls = LOSSES[self.loss]
            tags.target_tags.positive_only = loss_cls.requires_positive_y or loss_cls.requires_non_negative_y
        else:
            tags.target_tags.positive_only = False
        tags.input_tags.sparse = False
        return tags

    def _resolve_loss(self, y: npt.NDArray) -> LossFunction:
        """Instantiate the configured loss and validate target domain constraints."""
        loss = self.loss if isinstance(self.loss, LossFunction) else LOSSES[self.loss]()
        loss.validate_y(y)
        return loss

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

    def get_knots(self, tol: float = 1e-3) -> list[npt.NDArray[np.float64]]:
        """Return the adaptively selected knot points for each input variable.

        For an order-``k`` trend filter, a component exhibits a knot at the ``(l + k)``-th sorted
        unique input value whenever the ``l``-th entry of ``D^{(x, k+1)} @ theta`` is non-zero
        (Equation (15) of Sadhanala & Tibshirani, 2019). Because the ADMM solver stops at finite
        precision for ``k >= 1``, differences with magnitude at most ``tol`` are treated as zero.

        Parameters
        ----------
        tol : float, default=1e-3
            Non-negative threshold on ``|D^{(x, k+1)} @ theta|`` above which a difference is
            counted as a knot.

        Returns
        -------
        list[npt.NDArray[np.float64]]
            List of length ``n_features_in_`` in column order, where entry ``j`` is a sorted 1D
            array of the selected knot locations for feature ``j`` (empty if the component is a
            pure polynomial or shrunk to zero).
        """
        check_is_fitted(self)
        if tol < 0 or not np.isfinite(tol):
            raise ValueError(f"tol must be finite and non-negative, got {tol}.")

        knots: list[npt.NDArray[np.float64]] = []
        for component in self.components_:
            unique_vals = component.var_data.unique_vals
            theta = component.fitted_vals[component.var_data.unique_idxs]
            diffs = Dk(unique_vals, component.k + 1) @ theta
            knot_idxs = np.flatnonzero(np.abs(diffs) > tol) + component.k
            knots.append(np.asarray(unique_vals[knot_idxs], dtype=np.float64))
        return knots

    def marginal_effects(self) -> list[MarginalEffect]:
        """Return data for plotting the marginal fitted relationship for each variable.

        Evaluates each fitted component at the sorted unique training values observed for that
        variable, returning both the centered link-scale component and the marginal mean response
        obtained by adding the intercept and applying the inverse link while holding all other
        components at their zero mean.

        Returns
        -------
        list[MarginalEffect]
            List of length ``n_features_in_`` in column order, each holding ``x``, ``component``,
            ``response``, and ``feature_name``.
        """
        check_is_fitted(self)
        feature_names = getattr(self, "feature_names_in_", None)

        effects: list[MarginalEffect] = []
        for j, component in enumerate(self.components_):
            x = np.asarray(component.var_data.unique_vals, dtype=np.float64).copy()
            comp_vals = np.asarray(component.fitted_vals[component.var_data.unique_idxs], dtype=np.float64).copy()
            response = np.asarray(self.loss_.mu(self.intercept_ + comp_vals), dtype=np.float64)
            feature_name = str(feature_names[j]) if feature_names is not None else None
            effects.append(MarginalEffect(x=x, component=comp_vals, response=response, feature_name=feature_name))
        return effects


class TrendFilterRegressor(_BaseTrendFilterRegressor):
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
    loss : {"gaussian", "poisson", "binomial", "gamma", "negative_binomial", "tweedie"} or LossFunction, default="gamma"
        Likelihood under which the model is fit. May be a registered family name or a
        :class:`~trendfilterpy.losses.LossFunction` instance (e.g., ``TweedieLogLink(power=1.3)``
        or ``NegativeBinomialLogLink(alpha=0.5)``).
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

    _parameter_constraints: dict = {
        "k": [Interval(Integral, 0, None, closed="left")],
        # lam = 0 makes the ADMM penalty parameter zero, which the fused lasso solve cannot handle
        "lam": [Interval(Real, 0, None, closed="neither")],
        "loss": [StrOptions(set(LOSSES)), LossFunction],
        "max_iter": [Interval(Integral, 1, None, closed="left")],
        "tol": [Interval(Real, 0, None, closed="neither")],
        "t0": [Interval(Real, 0, None, closed="neither")],
    }

    def __init__(
        self,
        k: int = 1,
        lam: float = 0.1,
        loss: LossName | LossFunction = "gamma",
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

    @_fit_context(prefer_skip_nested_validation=True)
    def fit(self, X: npt.ArrayLike, y: npt.ArrayLike, sample_weight: npt.ArrayLike | float | None = None) -> Self:
        """Fit the additive trend filtering model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data. Each column is fit with its own trend filtered component and must hold
            at least k + 2 distinct values among positively weighted samples.
        y : array-like of shape (n_samples,)
            Target values. Must be strictly positive for likelihoods that require it, such as the
            gamma loss.
        sample_weight : array-like of shape (n_samples,), float, or None, default=None
            Individual non-negative weights for each sample. If ``None``, all samples are given
            unit weight. Samples with zero weight are excluded from fitting.

        Returns
        -------
        TrendFilterRegressor
            Fitted estimator
        """
        # The kth order difference matrices need at least k + 2 points to have any rows
        X, y = validate_data(self, X, y, dtype=np.float64, y_numeric=True, ensure_min_samples=self.k + 2)
        loss = self._resolve_loss(y)
        sw = _validate_sample_weight(sample_weight, X, k=self.k)
        pos_mask = sw > 0
        X_fit, y_fit, sw_fit = (X[pos_mask], y[pos_mask], sw[pos_mask]) if not np.all(pos_mask) else (X, y, sw)
        feature_names = getattr(self, "feature_names_in_", None)
        var_data = _build_var_data(X_fit, k=self.k, w=sw_fit, feature_names=feature_names)

        self.intercept_, self.components_, self.n_iter_, converged = gsam(
            var_data, y_fit, k=self.k, lam=self.lam, loss=loss, max_iter=self.max_iter, tol=self.tol, t0=self.t0
        )
        self.loss_ = loss

        if not converged:
            warnings.warn(
                f"Solver did not converge within max_iter={self.max_iter}. Increase max_iter or loosen tol.",
                ConvergenceWarning,
                stacklevel=2,
            )
        return self


def _fit_and_score_fold(
    fold_idx: int,
    train_idx: npt.NDArray,
    val_idx: npt.NDArray,
    X: npt.NDArray,
    y: npt.NDArray,
    sample_weight: npt.NDArray,
    use_sample_weight: bool,
    k: int,
    lams_grid: npt.NDArray,
    loss_name: LossName | LossFunction,
    loss: LossFunction,
    scorer: Callable | None,
    max_iter: int,
    tol: float,
    t0: float,
    feature_names: npt.NDArray[np.str_] | None,
) -> tuple[npt.NDArray, list[tuple[float, list[FittedData]]]]:
    """Fit a warm-started regularization path on one CV fold and score on its validation split."""
    train_sw = sample_weight[train_idx]
    train_pos = train_sw > 0
    X_train = X[train_idx][train_pos]
    y_train = y[train_idx][train_pos]
    w_train = train_sw[train_pos]

    if len(y_train) < k + 2:
        raise ValueError(
            f"CV fold {fold_idx} has {len(y_train)} training samples with positive weight but an order {k} "
            f"trend filter requires at least {k + 2}."
        )

    X_val, y_val, w_val = X[val_idx], y[val_idx], sample_weight[val_idx]
    if float(np.sum(w_val)) <= 0.0:
        raise ValueError(f"CV fold {fold_idx} has zero total validation weight.")

    train_var_data = _build_var_data(
        X_train, k=k, w=w_train, feature_names=feature_names, context=f" in CV fold {fold_idx}"
    )
    path_results = gsam_path(train_var_data, y_train, k=k, lams=lams_grid, loss=loss, max_iter=max_iter, tol=tol, t0=t0)

    scores = np.empty(len(lams_grid), dtype=np.float64)
    models: list[tuple[float, list[FittedData]]] = []
    shell: TrendFilterRegressor | None = None
    if scorer is not None:
        shell = TrendFilterRegressor(k=k, loss=loss_name, max_iter=max_iter, tol=tol, t0=t0)
        shell.loss_ = loss
        shell.n_features_in_ = X.shape[1]

    for idx, (beta, components, _n_iter, _converged) in enumerate(path_results):
        if scorer is None:
            eta_val = np.full(len(y_val), beta, dtype=np.float64) + np.column_stack(
                [comp.predict(X_val[:, j]) for j, comp in enumerate(components)]
            ).sum(axis=1)
            scores[idx] = -float(loss.neg_loglik(y_val, eta_val, sample_weight=w_val))
        else:
            assert shell is not None
            shell.intercept_ = beta
            shell.components_ = components
            if use_sample_weight:
                scores[idx] = float(scorer(shell, X_val, y_val, sample_weight=w_val))
            else:
                scores[idx] = float(scorer(shell, X_val, y_val))
        models.append((beta, components))

    return scores, models


class TrendFilterRegressorCV(_BaseTrendFilterRegressor):
    """Additive trend filtering regressor with built-in cross-validation over ``lam``.

    Sweeps candidate regularization values in descending order inside each CV fold to exploit
    multi-level warm starts (reusing ADMM sparse operator workspaces, ADMM primal/dual variables,
    and outer GSAM iterates across the regularization path), then refits on the full dataset at
    the selected ``lam_``.

    Parameters
    ----------
    k : int, default=1
        Order of the trend filter. 0 gives piecewise constant components, 1 piecewise linear, 2
        piecewise quadratic, etc. Must be >= 0.
    lams : array-like of shape (n_lams,) or None, default=None
        Candidate positive regularization parameters. If ``None``, a log-spaced grid of length
        ``n_lams`` is automatically constructed from ``lam_max`` down to ``eps * lam_max``.
    n_lams : int, default=20
        Number of regularization values in the auto-generated grid when ``lams`` is ``None``.
    eps : float, default=1e-3
        Ratio ``lam_min / lam_max`` for the auto-generated grid when ``lams`` is ``None``.
        Must be in ``(0, 1)``.
    loss : {"gaussian", "poisson", "binomial", "gamma", "negative_binomial", "tweedie"} or LossFunction, default="gamma"
        Likelihood under which the model is fit. May be a registered family name or a
        :class:`~trendfilterpy.losses.LossFunction` instance (e.g., ``TweedieLogLink(power=1.3)``
        or ``NegativeBinomialLogLink(alpha=0.5)``).
    cv : int, cross-validation generator, iterable, or None, default=None
        Determines the cross-validation splitting strategy. ``None`` uses 5-fold cross-validation.
    scoring : str, callable, or None, default=None
        Scoring metric used to evaluate validation folds (higher is better). When ``None``,
        defaults to the negative out-of-sample negative log-likelihood ``-loss.neg_loglik``.
    selection_rule : {"min", "1se"}, default="min"
        Rule for choosing ``lam_`` from the CV curve. ``"min"`` selects the ``lam`` maximizing the
        mean validation score (minimizing validation loss); ``"1se"`` selects the largest ``lam``
        within one standard error of the best mean score.
    max_iter : int, default=200
        Maximum number of block proximal gradient iterations per ``lam`` fit.
    tol : float, default=1e-6
        Convergence tolerance on the root mean squared change in the fitted values between
        iterations.
    t0 : float, default=1.0
        Initial step size for each iteration's line search.
    n_jobs : int or None, default=None
        Number of parallel jobs used across CV folds. ``None`` means 1; ``-1`` uses all processors.

    Attributes
    ----------
    lam_ : float
        Regularization parameter selected by cross-validation.
    lams_ : ndarray of shape (n_lams,)
        Candidate regularization parameters evaluated, in descending order.
    cv_scores_ : ndarray of shape (n_splits, n_lams)
        Validation scores for each CV split and candidate ``lam`` (aligned with ``lams_``).
    intercept_ : float
        Fitted intercept term from the full-data refit at ``lam_``.
    components_ : list[FittedData]
        Fitted component for each input feature from the full-data refit at ``lam_``.
    loss_ : LossFunction
        Loss function instance resolved from the ``loss`` parameter.
    n_iter_ : int
        Number of iterations run by the solver during the final refit at ``lam_``.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when the input has string feature names.
    """

    lam_: float
    lams_: npt.NDArray[np.float64]
    cv_scores_: npt.NDArray[np.float64]

    _parameter_constraints: dict = {
        "k": [Interval(Integral, 0, None, closed="left")],
        "lams": [None, "array-like"],
        "n_lams": [Interval(Integral, 1, None, closed="left")],
        "eps": [Interval(Real, 0, 1, closed="neither")],
        "loss": [StrOptions(set(LOSSES)), LossFunction],
        "cv": ["cv_object"],
        "scoring": [None, str, callable],
        "selection_rule": [StrOptions({"min", "1se"})],
        "max_iter": [Interval(Integral, 1, None, closed="left")],
        "tol": [Interval(Real, 0, None, closed="neither")],
        "t0": [Interval(Real, 0, None, closed="neither")],
        "n_jobs": [None, Integral],
    }

    def __init__(
        self,
        k: int = 1,
        lams: npt.ArrayLike | None = None,
        n_lams: int = 20,
        eps: float = 1e-3,
        loss: LossName | LossFunction = "gamma",
        cv: int | BaseCrossValidator | Iterable | None = None,
        scoring: str | Callable | None = None,
        selection_rule: SelectionRule = "min",
        max_iter: int = 200,
        tol: float = 1e-6,
        t0: float = 1.0,
        n_jobs: int | None = None,
    ) -> None:
        self.k = k
        self.lams = lams
        self.n_lams = n_lams
        self.eps = eps
        self.loss = loss
        self.cv = cv
        self.scoring = scoring
        self.selection_rule = selection_rule
        self.max_iter = max_iter
        self.tol = tol
        self.t0 = t0
        self.n_jobs = n_jobs

    def _resolve_lams(
        self, var_data: list[VariableData], y: npt.NDArray, loss: LossFunction
    ) -> npt.NDArray[np.float64]:
        """Resolve and validate the descending candidate lambda grid."""
        if self.lams is None:
            lam_max = compute_lam_max(var_data, y, loss)
            return np.geomspace(lam_max, self.eps * lam_max, self.n_lams)

        lams_grid = np.asarray(self.lams, dtype=np.float64)
        if lams_grid.ndim != 1 or lams_grid.size == 0:
            raise ValueError(f"lams must be a non-empty 1D array-like of positive values, got shape {lams_grid.shape}.")
        if not np.all(np.isfinite(lams_grid)) or np.any(lams_grid <= 0):
            raise ValueError("All values in lams must be finite and strictly positive.")
        return np.sort(lams_grid)[::-1]

    @_fit_context(prefer_skip_nested_validation=True)
    def fit(self, X: npt.ArrayLike, y: npt.ArrayLike, sample_weight: npt.ArrayLike | float | None = None) -> Self:
        """Select ``lam`` by cross-validation and refit on the full dataset.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data. Each column must hold at least ``k + 2`` distinct values among
            positively weighted samples on the full dataset and within every CV training fold.
        y : array-like of shape (n_samples,)
            Target values. Must be strictly positive for likelihoods that require it, such as the
            gamma loss.
        sample_weight : array-like of shape (n_samples,), float, or None, default=None
            Individual non-negative weights for each sample. If ``None``, all samples are given
            unit weight. Weights are propagated to fold fitting, validation scoring, and the final
            full-data refit.

        Returns
        -------
        TrendFilterRegressorCV
            Fitted estimator
        """
        X, y = validate_data(self, X, y, dtype=np.float64, y_numeric=True, ensure_min_samples=self.k + 2)
        loss = self._resolve_loss(y)
        sw = _validate_sample_weight(sample_weight, X, k=self.k)
        pos_mask = sw > 0
        X_fit, y_fit, sw_fit = (X[pos_mask], y[pos_mask], sw[pos_mask]) if not np.all(pos_mask) else (X, y, sw)
        feature_names = getattr(self, "feature_names_in_", None)
        var_data = _build_var_data(X_fit, k=self.k, w=sw_fit, feature_names=feature_names)
        lams_grid = self._resolve_lams(var_data, y_fit, loss)

        cv_splitter = check_cv(self.cv, y, classifier=False)
        splits = list(cv_splitter.split(X, y))
        scorer = None if self.scoring is None else check_scoring(self, scoring=self.scoring)
        use_sample_weight = sample_weight is not None

        fold_outputs = Parallel(n_jobs=self.n_jobs)(
            delayed(_fit_and_score_fold)(
                fold_idx=fold_idx,
                train_idx=train_idx,
                val_idx=val_idx,
                X=X,
                y=y,
                sample_weight=sw,
                use_sample_weight=use_sample_weight,
                k=self.k,
                lams_grid=lams_grid,
                loss_name=self.loss,
                loss=loss,
                scorer=scorer,
                max_iter=self.max_iter,
                tol=self.tol,
                t0=self.t0,
                feature_names=feature_names,
            )
            for fold_idx, (train_idx, val_idx) in enumerate(splits)
        )

        self.cv_scores_ = np.vstack([scores for scores, _ in fold_outputs])
        mean_scores = self.cv_scores_.mean(axis=0)
        best_idx = int(np.argmax(mean_scores))
        if self.selection_rule == "1se" and len(splits) > 1:
            se = self.cv_scores_.std(axis=0, ddof=1) / np.sqrt(len(splits))
            threshold = mean_scores[best_idx] - se[best_idx]
            # lams_grid is descending, so the smallest index meeting the threshold is the largest lam
            best_idx = int(np.flatnonzero(mean_scores >= threshold)[0])

        self.lams_ = lams_grid
        self.lam_ = float(lams_grid[best_idx])

        # Warm-start the final full-data refit by averaging the folds' fitted models at lam_,
        # guarded by an objective check against the null model in case of extreme extrapolation.
        best_fold_models = [models[best_idx] for _, models in fold_outputs]
        beta_warm = float(np.mean([beta_f for beta_f, _ in best_fold_models]))
        F_warm = np.column_stack(
            [
                np.mean([comps_f[j].predict(X_fit[:, j]) for _, comps_f in best_fold_models], axis=0)
                for j in range(X_fit.shape[1])
            ]
        )
        F_warm -= np.average(F_warm, axis=0, weights=sw_fit)

        beta_null = loss.null_intercept(y_fit, sample_weight=sw_fit)
        theta_warm = beta_warm + F_warm.sum(axis=1)
        use_warm = np.all(np.isfinite(theta_warm)) and float(
            loss.neg_loglik(y_fit, theta_warm, sample_weight=sw_fit)
        ) < float(loss.neg_loglik(y_fit, np.full(len(y_fit), beta_null, dtype=np.float64), sample_weight=sw_fit))

        self.intercept_, self.components_, self.n_iter_, converged = gsam(
            var_data,
            y_fit,
            k=self.k,
            lam=self.lam_,
            loss=loss,
            max_iter=self.max_iter,
            tol=self.tol,
            t0=self.t0,
            beta_init=beta_warm if use_warm else beta_null,
            F_init=F_warm if use_warm else None,
        )
        self.loss_ = loss

        if not converged:
            warnings.warn(
                f"Solver did not converge within max_iter={self.max_iter} during final refit at lam={self.lam_}. "
                "Increase max_iter or loosen tol.",
                ConvergenceWarning,
                stacklevel=2,
            )
        return self

    def cv_loss_curve(self) -> CVLossCurve:
        """Return cross-validation loss summary data for plotting the ``lam`` curve.

        Returns
        -------
        CVLossCurve
            Dataclass containing ascending ``lams``, ``mean_loss``, ``std_error``,
            ``fold_losses``, ``lam_min``, ``lam_1se``, and ``lam_selected``.
        """
        check_is_fitted(self)
        # Reverse from internal descending warm-start order to ascending lam order for plotting
        lams = self.lams_[::-1].copy()
        fold_losses = (-self.cv_scores_[:, ::-1]).copy()
        n_splits = fold_losses.shape[0]

        mean_loss = fold_losses.mean(axis=0)
        std_error = fold_losses.std(axis=0, ddof=1) / np.sqrt(n_splits) if n_splits > 1 else np.zeros_like(mean_loss)

        # Break any ties toward larger lam to stay consistent with fit() on descending lams_
        min_idx = len(lams) - 1 - int(np.argmin(mean_loss[::-1]))
        lam_min = float(lams[min_idx])
        if n_splits > 1:
            threshold = mean_loss[min_idx] + std_error[min_idx]
            lam_1se = float(lams[int(np.flatnonzero(mean_loss <= threshold)[-1])])
        else:
            lam_1se = lam_min

        return CVLossCurve(
            lams=lams,
            mean_loss=mean_loss,
            std_error=std_error,
            fold_losses=fold_losses,
            lam_min=lam_min,
            lam_1se=lam_1se,
            lam_selected=self.lam_,
        )


__all__ = [
    "CVLossCurve",
    "LOSSES",
    "LossName",
    "MarginalEffect",
    "SelectionRule",
    "TrendFilterRegressor",
    "TrendFilterRegressorCV",
]
