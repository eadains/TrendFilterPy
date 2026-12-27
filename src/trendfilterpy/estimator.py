import warnings
from collections.abc import Callable, Iterable, Sequence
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
from trendfilterpy.structs import Dk, FittedData, UnknownCategoryPolicy, VariableData, _is_missing_value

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
    x : npt.NDArray
        Sorted unique observed values of the feature (numeric values for continuous features,
        category labels for categorical features), shape ``(n_unique,)``
    component : npt.NDArray[np.float64]
        Fitted additive component on the link scale (centered over the training data),
        shape ``(n_unique,)``
    response : npt.NDArray[np.float64]
        Marginal predicted mean response ``loss_.mu(intercept_ + component)`` on the output scale,
        holding all other components at their zero mean, shape ``(n_unique,)``
    feature_name : str | None
        Name of the feature if fitted with feature names, otherwise ``None``
    """

    x: npt.NDArray
    component: npt.NDArray[np.float64]
    response: npt.NDArray[np.float64]
    feature_name: str | None = None


def _validate_sample_weight(
    sample_weight: npt.ArrayLike | float | None, X: npt.NDArray, min_samples: int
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
    if n_pos < min_samples:
        raise ValueError(f"Found {n_pos} samples with positive weight, but at least {min_samples} are required.")
    return sw


def _resolve_categorical_features(categorical_features: Sequence[int] | None, n_features: int) -> npt.NDArray[np.bool_]:
    """Validate integer column indices for ``categorical_features`` and return a boolean mask."""
    is_cat = np.zeros(n_features, dtype=bool)
    if categorical_features is None:
        return is_cat
    if isinstance(categorical_features, (str, bytes)):
        raise ValueError(
            "categorical_features must be a sequence of integer column indices or None, "
            f"got {type(categorical_features).__name__}."
        )
    seen: set[int] = set()
    for raw_idx in categorical_features:
        if isinstance(raw_idx, bool) or not isinstance(raw_idx, Integral):
            raise ValueError(
                "categorical_features must contain only integer column indices, "
                f"got {raw_idx!r} ({type(raw_idx).__name__})."
            )
        idx = int(raw_idx)
        if idx < 0 or idx >= n_features:
            raise ValueError(f"categorical_features index {idx} is out of bounds for input with {n_features} features.")
        if idx in seen:
            raise ValueError(f"categorical_features contains duplicate index {idx}.")
        seen.add(idx)
        is_cat[idx] = True
    return is_cat


def _validate_columns(
    X_arr: npt.NDArray, is_categorical: npt.NDArray[np.bool_], feature_names: npt.NDArray[np.str_] | None = None
) -> list[npt.NDArray]:
    """Extract and validate per-column arrays for mixed numeric/categorical inputs."""
    cols: list[npt.NDArray] = []
    for j in range(X_arr.shape[1]):
        feature_label = f"Feature {j} ({feature_names[j]!r})" if feature_names is not None else f"Feature {j}"
        raw_col = X_arr[:, j]
        if is_categorical[j]:
            if np.issubdtype(raw_col.dtype, np.floating):
                if np.any(np.isnan(raw_col)):
                    raise ValueError(f"{feature_label} contains missing (NaN) values.")
            elif raw_col.dtype == object and any(_is_missing_value(v) for v in raw_col):
                raise ValueError(f"{feature_label} contains missing (None/NaN) values.")
            cols.append(raw_col)
        else:
            try:
                num_col = np.asarray(raw_col, dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"{feature_label} could not be converted to float64. "
                    "Pass its column index in categorical_features if it is categorical."
                ) from exc
            if not np.all(np.isfinite(num_col)):
                raise ValueError(f"{feature_label} contains NaN or infinite values.")
            cols.append(num_col)
    return cols


def _build_var_data(
    cols: list[npt.NDArray],
    k: int,
    w: npt.NDArray | None = None,
    is_categorical: npt.NDArray[np.bool_] | None = None,
    feature_names: npt.NDArray[np.str_] | None = None,
    context: str = "",
) -> list[VariableData]:
    """Construct ``VariableData`` for every column and validate distinct value counts."""
    var_data: list[VariableData] = []
    for j, col in enumerate(cols):
        is_cat = bool(is_categorical[j]) if is_categorical is not None else False
        data = VariableData.from_vals(col, w=w, is_categorical=is_cat)
        n_unique = len(data.unique_vals)
        feature_label = f"Feature {j} ({feature_names[j]!r})" if feature_names is not None else f"Feature {j}"
        if is_cat:
            if n_unique < 2:
                raise ValueError(
                    f"{feature_label} has {n_unique} distinct value{context} but a categorical feature "
                    "requires at least 2. Drop the feature."
                )
        elif n_unique < k + 2:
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
    categorical_features: Sequence[int] | None
    unknown_categories: UnknownCategoryPolicy
    intercept_: float
    components_: list[FittedData]
    is_categorical_: npt.NDArray[np.bool_]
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

    def _validate_fit_inputs(
        self, X: npt.ArrayLike, y: npt.ArrayLike
    ) -> tuple[npt.NDArray, list[npt.NDArray], npt.NDArray, npt.NDArray[np.bool_], int]:
        """Validate ``(X, y)`` for fitting, supporting mixed numeric/categorical columns."""
        if self.categorical_features is None:
            # Fast path for all-numeric inputs; preserves exact sklearn validation behavior
            X_arr, y_arr = validate_data(self, X, y, dtype=np.float64, y_numeric=True, ensure_min_samples=self.k + 2)
            is_categorical = np.zeros(X_arr.shape[1], dtype=bool)
            cols = [X_arr[:, j] for j in range(X_arr.shape[1])]
            return X_arr, cols, y_arr, is_categorical, self.k + 2

        X_arr, y_arr = validate_data(
            self, X, y, dtype=None, ensure_all_finite=False, y_numeric=True, ensure_min_samples=2
        )
        y_arr = np.asarray(y_arr, dtype=np.float64)
        if not np.all(np.isfinite(y_arr)):
            raise ValueError("Input y contains NaN or infinite values.")

        is_categorical = _resolve_categorical_features(self.categorical_features, X_arr.shape[1])
        min_samples = 2 if bool(np.all(is_categorical)) else self.k + 2
        if X_arr.shape[0] < min_samples:
            raise ValueError(
                f"Found array with {X_arr.shape[0]} sample(s) (shape={X_arr.shape}) "
                f"while a minimum of {min_samples} is required."
            )
        feature_names = getattr(self, "feature_names_in_", None)
        cols = _validate_columns(X_arr, is_categorical, feature_names=feature_names)
        return X_arr, cols, y_arr, is_categorical, min_samples

    def _validate_predict_columns(self, X: npt.ArrayLike) -> list[npt.NDArray]:
        """Validate ``X`` for prediction and return per-column 1D arrays."""
        if not bool(np.any(self.is_categorical_)):
            X_arr = validate_data(self, X, reset=False, dtype=np.float64)
            return [X_arr[:, j] for j in range(X_arr.shape[1])]
        X_arr = validate_data(self, X, reset=False, dtype=None, ensure_all_finite=False)
        feature_names = getattr(self, "feature_names_in_", None)
        return _validate_columns(X_arr, self.is_categorical_, feature_names=feature_names)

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
        cols = self._validate_predict_columns(X)
        return np.column_stack([component.predict(cols[j]) for j, component in enumerate(self.components_)])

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
            if component.var_data.is_categorical:
                knots.append(np.array([], dtype=np.float64))
                continue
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
            x = (
                np.asarray(component.var_data.unique_vals).copy()
                if component.var_data.is_categorical
                else np.asarray(component.var_data.unique_vals, dtype=np.float64).copy()
            )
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
    categorical_features : sequence of int or None, default=None
        Integer column indices of unordered categorical features. Categorical features are fit
        with a pure group-lasso penalty (no smoothness/difference penalty) and centered category
        effects. If ``None``, all features are treated as continuous numeric variables.
    unknown_categories : {"zero", "error"}, default="zero"
        How to handle unseen categories in categorical columns during prediction. ``"zero"``
        evaluates unseen categories to ``0.0`` (the centered baseline); ``"error"`` raises a
        ``ValueError``.

    Attributes
    ----------
    intercept_ : float
        Fitted intercept term of the linear predictor.
    components_ : list[FittedData]
        Fitted component for each input feature, in column order.
    is_categorical_ : ndarray of shape (n_features_in_,)
        Boolean mask indicating which input features were treated as categorical.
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
        "categorical_features": [None, "array-like"],
        "unknown_categories": [StrOptions({"zero", "error"})],
    }

    def __init__(
        self,
        k: int = 1,
        lam: float = 0.1,
        loss: LossName | LossFunction = "gamma",
        max_iter: int = 200,
        tol: float = 1e-6,
        t0: float = 1.0,
        categorical_features: Sequence[int] | None = None,
        unknown_categories: UnknownCategoryPolicy = "zero",
    ) -> None:
        self.k = k
        self.lam = lam
        self.loss = loss
        self.max_iter = max_iter
        self.tol = tol
        self.t0 = t0
        self.categorical_features = categorical_features
        self.unknown_categories = unknown_categories

    @_fit_context(prefer_skip_nested_validation=True)
    def fit(self, X: npt.ArrayLike, y: npt.ArrayLike, sample_weight: npt.ArrayLike | float | None = None) -> Self:
        """Fit the additive trend filtering model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data. Each numeric column is fit with its own trend filtered component and
            must hold at least k + 2 distinct values among positively weighted samples. Each
            categorical column must hold at least 2 distinct categories.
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
        X_arr, cols, y_arr, is_categorical, min_samples = self._validate_fit_inputs(X, y)
        loss = self._resolve_loss(y_arr)
        sw = _validate_sample_weight(sample_weight, X_arr, min_samples=min_samples)
        pos_mask = sw > 0
        if not np.all(pos_mask):
            fit_cols = [col[pos_mask] for col in cols]
            y_fit, sw_fit = y_arr[pos_mask], sw[pos_mask]
        else:
            fit_cols, y_fit, sw_fit = cols, y_arr, sw
        feature_names = getattr(self, "feature_names_in_", None)
        var_data = _build_var_data(
            fit_cols, k=self.k, w=sw_fit, is_categorical=is_categorical, feature_names=feature_names
        )

        self.intercept_, self.components_, self.n_iter_, converged = gsam(
            var_data,
            y_fit,
            k=self.k,
            lam=self.lam,
            loss=loss,
            max_iter=self.max_iter,
            tol=self.tol,
            t0=self.t0,
            unknown_categories=self.unknown_categories,
        )
        self.is_categorical_ = is_categorical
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
    X_arr: npt.NDArray,
    cols: list[npt.NDArray],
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
    is_categorical: npt.NDArray[np.bool_],
    categorical_features: Sequence[int] | None,
    unknown_categories: UnknownCategoryPolicy,
    min_samples: int,
    feature_names: npt.NDArray[np.str_] | None,
) -> tuple[npt.NDArray, list[tuple[float, list[FittedData]]]]:
    """Fit a warm-started regularization path on one CV fold and score on its validation split."""
    train_sw = sample_weight[train_idx]
    train_pos = train_sw > 0
    train_cols = [col[train_idx][train_pos] for col in cols]
    y_train = y[train_idx][train_pos]
    w_train = train_sw[train_pos]

    if len(y_train) < min_samples:
        raise ValueError(
            f"CV fold {fold_idx} has {len(y_train)} training samples with positive weight "
            f"but at least {min_samples} are required."
        )

    val_cols = [col[val_idx] for col in cols]
    y_val, w_val = y[val_idx], sample_weight[val_idx]
    if float(np.sum(w_val)) <= 0.0:
        raise ValueError(f"CV fold {fold_idx} has zero total validation weight.")

    train_var_data = _build_var_data(
        train_cols,
        k=k,
        w=w_train,
        is_categorical=is_categorical,
        feature_names=feature_names,
        context=f" in CV fold {fold_idx}",
    )
    path_results = gsam_path(
        train_var_data,
        y_train,
        k=k,
        lams=lams_grid,
        loss=loss,
        max_iter=max_iter,
        tol=tol,
        t0=t0,
        unknown_categories=unknown_categories,
    )

    scores = np.empty(len(lams_grid), dtype=np.float64)
    models: list[tuple[float, list[FittedData]]] = []
    shell: TrendFilterRegressor | None = None
    X_val = X_arr[val_idx]
    if scorer is not None:
        shell = TrendFilterRegressor(
            k=k,
            loss=loss_name,
            max_iter=max_iter,
            tol=tol,
            t0=t0,
            categorical_features=categorical_features,
            unknown_categories=unknown_categories,
        )
        shell.loss_ = loss
        shell.is_categorical_ = is_categorical
        shell.n_features_in_ = len(cols)

    for idx, (beta, components, _n_iter, _converged) in enumerate(path_results):
        if scorer is None:
            eta_val = np.full(len(y_val), beta, dtype=np.float64) + np.column_stack(
                [comp.predict(val_cols[j]) for j, comp in enumerate(components)]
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
    categorical_features : sequence of int or None, default=None
        Integer column indices of unordered categorical features. Categorical features are fit
        with a pure group-lasso penalty (no smoothness/difference penalty) and centered category
        effects. If ``None``, all features are treated as continuous numeric variables.
    unknown_categories : {"zero", "error"}, default="zero"
        How to handle unseen categories in categorical columns during prediction. ``"zero"``
        evaluates unseen categories to ``0.0`` (the centered baseline); ``"error"`` raises a
        ``ValueError``.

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
    is_categorical_ : ndarray of shape (n_features_in_,)
        Boolean mask indicating which input features were treated as categorical.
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
        "categorical_features": [None, "array-like"],
        "unknown_categories": [StrOptions({"zero", "error"})],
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
        categorical_features: Sequence[int] | None = None,
        unknown_categories: UnknownCategoryPolicy = "zero",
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
        self.categorical_features = categorical_features
        self.unknown_categories = unknown_categories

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
        X_arr, cols, y_arr, is_categorical, min_samples = self._validate_fit_inputs(X, y)
        loss = self._resolve_loss(y_arr)
        sw = _validate_sample_weight(sample_weight, X_arr, min_samples=min_samples)
        pos_mask = sw > 0
        if not np.all(pos_mask):
            fit_cols = [col[pos_mask] for col in cols]
            y_fit, sw_fit = y_arr[pos_mask], sw[pos_mask]
        else:
            fit_cols, y_fit, sw_fit = cols, y_arr, sw
        feature_names = getattr(self, "feature_names_in_", None)
        var_data = _build_var_data(
            fit_cols, k=self.k, w=sw_fit, is_categorical=is_categorical, feature_names=feature_names
        )
        lams_grid = self._resolve_lams(var_data, y_fit, loss)

        cv_splitter = check_cv(self.cv, y_arr, classifier=False)
        splits = list(cv_splitter.split(X_arr, y_arr))
        scorer = None if self.scoring is None else check_scoring(self, scoring=self.scoring)
        use_sample_weight = sample_weight is not None

        fold_outputs = Parallel(n_jobs=self.n_jobs)(
            delayed(_fit_and_score_fold)(
                fold_idx=fold_idx,
                train_idx=train_idx,
                val_idx=val_idx,
                X_arr=X_arr,
                cols=cols,
                y=y_arr,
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
                is_categorical=is_categorical,
                categorical_features=self.categorical_features,
                unknown_categories=self.unknown_categories,
                min_samples=min_samples,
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
                np.mean([comps_f[j].predict(fit_cols[j]) for _, comps_f in best_fold_models], axis=0)
                for j in range(len(fit_cols))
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
            unknown_categories=self.unknown_categories,
        )
        self.is_categorical_ = is_categorical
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
